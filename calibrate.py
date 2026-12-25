#!/usr/bin/env python3
"""Browser-based calibration tool for watermeter_ocr.

Runs a local HTTP server on 127.0.0.1:8765 that serves an interactive page
where you drag rectangles over a live ESP32 frame to define digit/dial/anchor
ROIs, then save the result back to ~/watermeter/config.yaml. See
docs/CONFIGURATION.md for the end-to-end meter-swap procedure.

Usage:
    python3 calibrate.py [--config PATH] [--host ADDR] [--port N] [--no-browser]

Every request needs the per-run session token: open the exact URL printed at
startup (`.../?token=...`). The token blocks other LAN hosts and cross-site
pages from rewriting config.yaml. Bodies are capped at 64 KiB and a stalled
client is dropped after 15 s.

"Live" mode (for aiming the camera) keeps the flash on and re-fetches a frame
every couple of seconds. Pass --host 0.0.0.0 to reach the page from a phone
on the LAN while standing at the meter (open the printed URL with the Mac's
LAN address); stop the tool when the calibration session is done.

"Test current config" runs the service's real pipeline on the last fetched
frame: dial reading for mechanical meters; capture decode, alignment, per-digit
/ line OCR, parsing and validation for digital ones. Nothing is published and
the live service's files are not touched.

No new dependencies — uses only the existing venv (yaml, requests, cv2, numpy).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hmac
import http.server
import ipaddress
import json
import logging
import os
import re
import secrets
import socketserver
import stat
import sys
import tempfile
import threading
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import watermeter  # noqa: E402

DEFAULT_CONFIG = str(Path.home() / "watermeter" / "config.yaml")
DEFAULT_PORT = 8765
DIAL_COUNT = 4
ANCHOR_COUNT = 3
MIN_ROI_DIM = 0.005  # reject rectangles smaller than 0.5% in either dimension

# HTTP hardening. Every route needs the per-run session token (header or
# ?token=), request bodies are capped, and a stalled client is dropped.
TOKEN_HEADER = "X-Calibrate-Token"
MAX_BODY_BYTES = 64 * 1024     # a full digital payload is ~3 KB
REQUEST_TIMEOUT_SEC = 15.0

# Per-digit cell slots the UI offers when the parser's counts can't be derived.
FALLBACK_DIGIT_SLOTS = {"total_int": 6, "total_frac": 4, "flow": 6}
DIGIT_LIST_KEYS = ("total_int_digits", "total_frac_digits", "flow_digits")

# One writer at a time: the read-merge-write in POST /config is not atomic.
_SAVE_LOCK = threading.Lock()

# dials[0] MUST be the tenths wheel (factor 0.1) — see AGENTS.md invariants.
DIAL_FACTORS = [0.1, 0.01, 0.001, 0.0001]
DIAL_NAMES = ["dial_0_1", "dial_0_01", "dial_0_001", "dial_0_0001"]

# Digital meter (LCD, e.g. Qalcosonic W1): two line ROIs for the two text lines
# the display shows — total consumption and instantaneous flow.
DIGITAL_ROI_NAMES = ["total", "flow"]


def detect_meter_type(doc: dict) -> str:
    """Return "digital" if the config declares meter.type: digital, else "mechanical"."""
    m = (doc.get("meter") or {}).get("type")
    return "digital" if str(m or "mechanical").lower() == "digital" else "mechanical"


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------

def load_yaml_doc(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def extract_rois(doc: dict) -> dict:
    """Return the subset of config keys the calibrator cares about, shaped for
    the frontend. Fills missing sections with sensible defaults so a fresh
    install still yields a valid starting state.
    """
    rois = doc.get("rois", {}) or {}
    dials_cfg = rois.get("dials") or []
    dials_out = []
    for i in range(DIAL_COUNT):
        if i < len(dials_cfg):
            d = dials_cfg[i]
            dials_out.append({
                "name": d.get("name", DIAL_NAMES[i]),
                "roi": d.get("roi"),
                "factor": d.get("factor", DIAL_FACTORS[i]),
                "rotation": d.get("rotation", "cw"),
                "zero_angle_deg": d.get("zero_angle_deg", -90.0),
            })
        else:
            dials_out.append({
                "name": DIAL_NAMES[i],
                "roi": None,
                "factor": DIAL_FACTORS[i],
                "rotation": "cw",
                "zero_angle_deg": -90.0,
            })

    anchors = (doc.get("alignment", {}) or {}).get("anchor_rois") or []
    anchors_out = list(anchors[:ANCHOR_COUNT])
    while len(anchors_out) < ANCHOR_COUNT:
        anchors_out.append(None)

    return {
        "digits": rois.get("digits"),
        "dials": dials_out,
        "anchors": anchors_out,
    }


def merge_rois(doc: dict, new_rois: dict) -> dict:
    """Deep-copy doc; replace ROI / dial / anchor sections. Other keys intact."""
    out = copy.deepcopy(doc)
    out.setdefault("rois", {})
    out["rois"]["digits"] = list(new_rois["digits"])
    out["rois"]["dials"] = [
        {
            "name": d["name"],
            "roi": list(d["roi"]),
            "factor": float(d["factor"]),
            "rotation": d["rotation"],
            "zero_angle_deg": float(d["zero_angle_deg"]),
        }
        for d in new_rois["dials"]
    ]
    anchors = [list(a) for a in new_rois["anchors"] if a is not None]
    out.setdefault("alignment", {})
    out["alignment"]["anchor_rois"] = anchors
    return out


# ---------------------------------------------------------------------------
# Digital-meter variants (meter.type: digital)
# ---------------------------------------------------------------------------

def extract_digital_rois(doc: dict) -> dict:
    """Like extract_rois but for a digital LCD meter.

    Surfaces the single-ROI keys (`total`, `total_int`, `total_frac`,
    `flow`) plus the per-digit lists (`total_int_digits`,
    `total_frac_digits`, `flow_digits`) that let the user calibrate each
    digit's bounding box independently — necessary when digits aren't
    evenly spaced in an enclosing ROI.
    """
    rois = doc.get("rois", {}) or {}
    digital = rois.get("digital", {}) or {}
    anchors = (doc.get("alignment", {}) or {}).get("anchor_rois") or []
    anchors_out = list(anchors[:ANCHOR_COUNT])
    while len(anchors_out) < ANCHOR_COUNT:
        anchors_out.append(None)
    return {
        "total": digital.get("total"),
        "total_int": digital.get("total_int"),
        "total_frac": digital.get("total_frac"),
        "flow": digital.get("flow"),
        "total_int_digits": digital.get("total_int_digits") or [],
        "total_frac_digits": digital.get("total_frac_digits") or [],
        "flow_digits": digital.get("flow_digits") or [],
        "anchors": anchors_out,
    }


def merge_digital_rois(doc: dict, new_rois: dict) -> dict:
    """Deep-copy doc; replace rois.digital.{total,total_int,total_frac,flow}
    and alignment.anchor_rois. Mechanical ROI keys (rois.digits, rois.dials)
    are left untouched so a user can swap back to mechanical mode without
    losing their dial calibration.

    Only the single-ROI `total` is mandatory. `total_int`/`total_frac`
    are the split-ROI pair (both must be set together to activate split
    mode) and `flow` is optional — any of these that the user didn't draw
    are removed from the saved config so the pipeline sees a clean state.
    """
    out = copy.deepcopy(doc)
    out.setdefault("rois", {})
    out["rois"].setdefault("digital", {})
    # Single-ROI keys: drawn → write, null/missing → remove any stale
    # entry so the runtime sees a clean state.
    for key in ("total", "total_int", "total_frac", "flow"):
        val = new_rois.get(key)
        if val:
            out["rois"]["digital"][key] = list(val)
        else:
            out["rois"]["digital"].pop(key, None)
    # Per-digit list keys: non-empty list → write, empty/missing → remove.
    for list_key in ("total_int_digits", "total_frac_digits", "flow_digits"):
        val = new_rois.get(list_key) or []
        cleaned = [list(r) for r in val if r]
        if cleaned:
            out["rois"]["digital"][list_key] = cleaned
        else:
            out["rois"]["digital"].pop(list_key, None)
    anchors = [list(a) for a in new_rois["anchors"] if a is not None]
    out.setdefault("alignment", {})
    out["alignment"]["anchor_rois"] = anchors
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _valid_roi(roi: Any) -> Optional[str]:
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return "ROI must be a 4-element [x, y, w, h] list"
    x, y, w, h = roi
    for v, name in zip((x, y, w, h), ("x", "y", "w", "h")):
        if not isinstance(v, (int, float)):
            return f"ROI {name} must be a number"
        if not (0.0 <= v <= 1.0):
            return f"ROI {name}={v} out of [0,1]"
    if w < MIN_ROI_DIM or h < MIN_ROI_DIM:
        return f"ROI too small (w={w}, h={h}); min dim is {MIN_ROI_DIM}"
    if x + w > 1.0 + 1e-9 or y + h > 1.0 + 1e-9:
        return f"ROI extends past image bounds (x+w={x+w}, y+h={y+h})"
    return None


def validate_payload(payload: dict) -> Optional[str]:
    if not isinstance(payload, dict):
        return "payload must be a JSON object"

    digits = payload.get("digits")
    if digits is None:
        return "missing digits ROI"
    err = _valid_roi(digits)
    if err:
        return f"digits: {err}"

    dials = payload.get("dials")
    if not isinstance(dials, list) or len(dials) != DIAL_COUNT:
        return f"dials must be a list of exactly {DIAL_COUNT} entries"

    for i, d in enumerate(dials):
        if not isinstance(d, dict):
            return f"dials[{i}] must be an object"
        err = _valid_roi(d.get("roi"))
        if err:
            return f"dials[{i}]: {err}"
        if d.get("rotation") not in ("cw", "ccw"):
            return f"dials[{i}].rotation must be 'cw' or 'ccw'"
        try:
            zad = float(d.get("zero_angle_deg"))
        except (TypeError, ValueError):
            return f"dials[{i}].zero_angle_deg must be a number"
        if not (-360.0 <= zad <= 360.0):
            return f"dials[{i}].zero_angle_deg={zad} outside [-360, 360]"
        try:
            factor = float(d.get("factor"))
        except (TypeError, ValueError):
            return f"dials[{i}].factor must be a number"
        if i == 0 and not (0.09 < factor < 0.11):
            return "dials[0].factor must be 0.1 (the tenths wheel — see AGENTS.md invariants)"

    anchors = payload.get("anchors", [])
    if not isinstance(anchors, list) or len(anchors) > ANCHOR_COUNT:
        return f"anchors must be a list of at most {ANCHOR_COUNT} entries"
    for i, a in enumerate(anchors):
        if a is None:
            continue
        err = _valid_roi(a)
        if err:
            return f"anchors[{i}]: {err}"

    return None


def trim_cells(list_key: str, cells: list) -> tuple[list, Optional[str]]:
    """Drop trailing undrawn (None) cells; reject a gap before a drawn cell.

    Cell i is digit i, so a gap would shift every later digit one place left
    and the saved list would read a different number than the display shows.
    """
    out = list(cells)
    while out and out[-1] is None:
        out.pop()
    for i, r in enumerate(out):
        if r is None:
            last = len(out)
            return out, (f"{list_key}: cell {i + 1} is empty but cell {last} is drawn; "
                         f"draw cell {i + 1} or clear the cells after it")
    return out, None


def _regexes_from_doc(doc: dict) -> tuple["re.Pattern", "re.Pattern"]:
    """The total/flow regexes the runtime would use for `doc` (defaults if unset/invalid)."""
    dig = (doc or {}).get("digital") or {}
    out = []
    for key, default in (("total_regex", watermeter._DEFAULT_DIGITAL_TOTAL_REGEX),
                         ("flow_regex", watermeter._DEFAULT_DIGITAL_FLOW_REGEX)):
        try:
            out.append(re.compile(dig.get(key) or default))
        except (re.error, TypeError):
            out.append(re.compile(default))  # load_config reports the bad regex on save
    return out[0], out[1]


def digit_slots_for(doc: dict) -> dict:
    """How many cells the UI shows per region: the largest count the parser accepts."""
    total_re, flow_re = _regexes_from_doc(doc)
    pairs = watermeter.valid_total_digit_counts(total_re)
    flows = watermeter.valid_flow_digit_counts(flow_re)
    return {
        "total_int": max((i for i, _ in pairs), default=FALLBACK_DIGIT_SLOTS["total_int"]),
        "total_frac": max((f for _, f in pairs), default=FALLBACK_DIGIT_SLOTS["total_frac"]),
        "flow": max(flows, default=FALLBACK_DIGIT_SLOTS["flow"]),
    }


def validate_digital_payload(payload: dict, total_regex=None, flow_regex=None) -> Optional[str]:
    """Digital-mode payload validation.

    {total: [x,y,w,h]?, total_int: [...]?, total_frac: [...]?, flow: [...]?,
     total_int_digits: [roi|null, ...]?, total_frac_digits: [...]?,
     flow_digits: [...]?, anchors: [...]}

    The reading needs a source: the single-ROI `total`, or an integer +
    fractional pair, each side being a per-digit list (`*_digits`) or a split
    ROI (`total_int` / `total_frac`). One side without the other is rejected:
    the runtime would silently ignore it and fall back to `total`.

    Per-digit lists are positional (null = undrawn cell). Trailing nulls are
    trimmed; a null before a drawn cell is rejected. When both sides are
    per-digit lists, their lengths must make a reading `total_regex` parses
    (6 + 3 with the default regex); `flow_digits` must suit `flow_regex`.
    `flow` is optional — some installs sacrifice the flow line to keep the
    total line free of flash glare.

    Trimmed lists are written back into `payload` so the merge sees them.
    """
    if not isinstance(payload, dict):
        return "payload must be a JSON object"
    total_regex = total_regex or re.compile(watermeter._DEFAULT_DIGITAL_TOTAL_REGEX)
    flow_regex = flow_regex or re.compile(watermeter._DEFAULT_DIGITAL_FLOW_REGEX)
    for key in ("total", "total_int", "total_frac", "flow"):
        val = payload.get(key)
        if val is not None:
            err = _valid_roi(val)
            if err:
                return f"{key}: {err}"
    lists = {}
    for list_key in DIGIT_LIST_KEYS:
        cells = payload.get(list_key) or []
        if not isinstance(cells, list):
            return f"{list_key} must be a list"
        cells, err = trim_cells(list_key, cells)
        if err:
            return err
        for i, r in enumerate(cells):
            err = _valid_roi(r)
            if err:
                return f"{list_key}[{i}]: {err}"
        lists[list_key] = cells
        if list_key in payload:
            payload[list_key] = cells

    int_side = bool(lists["total_int_digits"]) or bool(payload.get("total_int"))
    frac_side = bool(lists["total_frac_digits"]) or bool(payload.get("total_frac"))
    if int_side != frac_side:
        have, miss = ("integer", "fractional") if int_side else ("fractional", "integer")
        return (f"total_int and total_frac must be set together (both or neither): the "
                f"{have} part is drawn but the {miss} part is not")
    if payload.get("total") is None and not int_side:
        return ("missing total ROI — configure either `total` (single-ROI "
                "mode), both `total_int` + `total_frac` (split-ROI mode), "
                "or both `total_int_digits` + `total_frac_digits` (per-digit mode)")
    if lists["total_int_digits"] and lists["total_frac_digits"]:
        err = watermeter.digit_count_problem(len(lists["total_int_digits"]),
                                             len(lists["total_frac_digits"]), total_regex)
        if err:
            return f"per-digit cells: {err}"
    if lists["flow_digits"]:
        err = watermeter.flow_count_problem(len(lists["flow_digits"]), flow_regex)
        if err:
            return f"flow_digits: {err}"

    anchors = payload.get("anchors", [])
    if not isinstance(anchors, list) or len(anchors) > ANCHOR_COUNT:
        return f"anchors must be a list of at most {ANCHOR_COUNT} entries"
    for i, a in enumerate(anchors):
        if a is None:
            continue
        err = _valid_roi(a)
        if err:
            return f"anchors[{i}]: {err}"
    return None


# ---------------------------------------------------------------------------
# Config write (atomic, with backup + round-trip check)
# ---------------------------------------------------------------------------

def _unique_backup(config_path: Path, data: bytes) -> Path:
    """Write `data` to a new `<config>.bak.<timestamp>[-N]`, mode 0600.

    Microsecond timestamps plus exclusive create (O_EXCL) mean two saves can
    never share a backup name. 0600 because the config holds the MQTT password.
    """
    ts = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    for n in range(1000):
        candidate = Path(f"{config_path}.bak.{ts}" + (f"-{n}" if n else ""))
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return candidate
    raise RuntimeError(f"could not find a free backup name for {config_path}")


def backup_and_write(config_path: Path, new_doc: dict) -> Optional[Path]:
    """Serialize new_doc to config_path. Round-trip through watermeter.load_config
    first to catch schema regressions; back up the old file with a timestamp
    suffix before overwriting. Returns the backup path or None if no prior file.

    The temp file is unique per call (concurrent saves never share it) and is
    removed on any failure. The config keeps its existing file mode.
    """
    config_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=config_path.parent,
                                    prefix=f".{config_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(new_doc, f, sort_keys=False)
        try:
            watermeter.load_config(str(tmp_path))
        except Exception as e:
            raise RuntimeError(f"generated YAML failed to load: {e}") from e

        backup_path = None
        if config_path.exists():
            os.chmod(tmp_path, stat.S_IMODE(config_path.stat().st_mode))
            backup_path = _unique_backup(config_path, config_path.read_bytes())
        else:
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, config_path)
        return backup_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# Frame fetch + dial-reading test
# ---------------------------------------------------------------------------

class FrameCache:
    """Thread-safe single-slot cache of the most recently fetched JPEG."""

    def __init__(self):
        self._lock = threading.Lock()
        self._bytes: Optional[bytes] = None

    def set(self, data: bytes) -> None:
        with self._lock:
            self._bytes = data

    def get(self) -> Optional[bytes]:
        with self._lock:
            return self._bytes


_log = logging.getLogger("calibrate")


def fetch_frame(cfg: "watermeter.Config", live: bool = False) -> bytes:
    """One frame the same way the service captures it (honours esp32.capture_mode).

    live=True skips the per-frame flash on/off on ESPHome boards: live mode
    switches the flash on once (set_flash) and only pulls snapshots.
    """
    with requests.Session() as session:
        if live and cfg.esp32_capture_mode == "esphome":
            base = cfg.esp32_base_url.rstrip("/")
            r = session.get(cfg.esp32_snapshot_url or (base + ":8080/"), timeout=cfg.image_timeout)
            r.raise_for_status()
            return r.content
        return watermeter._fetch_jpeg(cfg, session, _log)


def set_flash(cfg: "watermeter.Config", on: bool) -> None:
    """Switch the ESPHome flash LEDs; a no-op for AI-on-the-edge (it flashes per capture)."""
    if cfg.esp32_capture_mode != "esphome":
        return      # AI-on-the-edge and "snapshot" boards light every photo themselves
    path = cfg.esp32_flash_on_path if on else cfg.esp32_flash_off_path
    requests.post(cfg.esp32_base_url.rstrip("/") + path, timeout=cfg.image_timeout).raise_for_status()


def run_dial_tests(frame_bytes: bytes, dials: list[dict]) -> list[dict]:
    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return [{"error": "could not decode frame"} for _ in dials]
    H, W = img.shape[:2]
    results = []
    for d in dials:
        roi = d.get("roi")
        if roi is None:
            results.append({"error": "no ROI set"})
            continue
        ax, ay, aw, ah = watermeter.norm_to_abs(roi, W, H)
        sub = img[ay:ay + ah, ax:ax + aw]
        if sub.size == 0:
            results.append({"error": "ROI produces empty crop"})
            continue
        reading, conf, offset = watermeter.read_dial(
            sub,
            zero_angle_deg=float(d.get("zero_angle_deg", -90.0)),
            rotation=d.get("rotation", "cw"),
        )
        results.append({
            "reading": round(float(reading), 3),
            "confidence": round(float(conf), 3),
            "center_offset": [round(float(offset[0]), 2), round(float(offset[1]), 2)],
        })
    return results


class _FrameResponse:
    def __init__(self, data: bytes):
        self.content = data

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]

    def close(self):
        pass


class _FrameSession:
    """requests.Session stand-in that serves one cached frame for every GET.

    Lets run_digital_test drive the service's own capture → decode → align →
    OCR → parse path without touching the camera. POSTs (flash) are refused.
    """

    def __init__(self, data: bytes):
        self.data = data
        self.gets = 0

    def get(self, url, timeout=None, stream=False):
        self.gets += 1
        return _FrameResponse(self.data)

    def post(self, *a, **k):
        raise RuntimeError("calibrate test must not talk to the camera")


_REASON_HINTS = {
    "wrong_view": "the frame shows a diagnostic screen or unreadable cells; refresh and retry",
    "parse_failed": "the cells read but don't form a reading the regex accepts",
    "validate_failed": "the reading parsed but failed the sanity checks",
    "align_failed": "the frame could not be aligned to reference.jpg",
    "no_frame": "the cached frame could not be decoded",
}


def run_digital_test(frame_bytes: bytes, merged_doc: dict, workdir: Path) -> dict:
    """Run the service's real digital pipeline on one frame. Publishes nothing.

    `merged_doc` is the config as it would be saved. Everything the pipeline
    writes (frame copy, aligned copy) goes under `workdir`; the live
    service's image_path, debug crops, aligned_last.jpg and reference.jpg
    are never touched.
    """
    workdir = Path(workdir)
    cfg_path = workdir / "test-config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(merged_doc, f, sort_keys=False)
    cfg = watermeter.load_config(str(cfg_path))
    cfg_path.unlink()
    align = dataclasses.replace(cfg.align, write_debug_aligned=False)
    cfg = dataclasses.replace(
        cfg, image_path=str(workdir / "frame.jpg"), esp32_capture_mode="ai_on_the_edge",
        digital_max_retries=0, digital_save_ocr_crops=False,
        debug_dir=str(workdir / "debug"), align=align)

    notes = []
    # Per-digit cells use the built-in 7-segment classifier; every other
    # region shape goes through the Swift Vision helper.
    needs_line_ocr = (
        not (cfg.digital_total_int_digits and cfg.digital_total_frac_digits)
        or (watermeter.flow_tracked(cfg) and not cfg.digital_flow_digits)
    )
    if needs_line_ocr and not os.access(cfg.ocr_bin, os.X_OK):
        return {"error": f"OCR helper not found at {cfg.ocr_bin}; run install.sh first "
                         "(per-digit cells don't need it)"}
    aligner = None
    if cfg.align.enabled:
        if os.path.exists(os.path.expanduser(cfg.align.reference_path)):
            aligner = watermeter.Aligner(cfg.align, _log)
        else:
            notes.append("alignment skipped: no reference.jpg yet")

    result = watermeter.run_digital_cycle(
        cfg, watermeter.VisionOCR(cfg.ocr_bin), aligner, _FrameSession(frame_bytes),
        None, _log, sleep=lambda s: None, gate=None, phase=None)
    reason = result.get("reason")
    out = {
        "meter_type": "digital",
        "success": bool(result.get("success")),
        "reason": reason,
        "hint": None if result.get("success") else _REASON_HINTS.get(reason),
        "aligned_ok": bool(result.get("aligned_ok")),
        "raw_total": result.get("raw_total"),
        "raw_flow": result.get("raw_flow"),
        "total": result.get("total"),
        "flow_m3h": result.get("flow_m3h"),
        "cells": {
            "total_int_digits": result.get("total_int_digits_list") or [],
            "total_frac_digits": result.get("total_frac_digits_list") or [],
            "flow_digits": result.get("flow_digits_list") or [],
        },
        "notes": notes,
    }
    return out


# ---------------------------------------------------------------------------
# HTTP server + routes
# ---------------------------------------------------------------------------

def _current_meter_type(config_path: Path) -> str:
    """Re-read config on each request so mode flips (e.g. user edits YAML by
    hand while calibrator is running) take effect without restarting."""
    try:
        doc = load_yaml_doc(config_path)
    except Exception:
        return "mechanical"
    return detect_meter_type(doc)


class _HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def make_handler_class(config_path: Path, cfg: "watermeter.Config", frame_cache: FrameCache,
                       token: str, timeout: float = REQUEST_TIMEOUT_SEC):

    class Handler(http.server.BaseHTTPRequestHandler):

        def log_message(self, fmt, *args):
            pass  # quiet default access logs; we only want failures

        def _send_json(self, obj: Any, status: int = 200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, status: int, content_type: str = "text/plain; charset=utf-8"):
            body = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> tuple[str, dict]:
            parts = urlsplit(self.path)
            return parts.path, parse_qs(parts.query)

        def _authorized(self, query: dict) -> bool:
            supplied = self.headers.get(TOKEN_HEADER) or (query.get("token") or [""])[0]
            return hmac.compare_digest(supplied.encode(), token.encode())

        def _read_json_body(self):
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise _HttpError(411, "Content-Length required")
            try:
                length = int(raw_len)
            except ValueError:
                raise _HttpError(400, "invalid Content-Length")
            if length < 0:
                raise _HttpError(400, "invalid Content-Length")
            if length > MAX_BODY_BYTES:
                # Not read: closing the connection discards the body.
                self.close_connection = True
                raise _HttpError(413, f"request body over {MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length) if length else b""
            try:
                return json.loads(raw.decode() or "{}")
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise _HttpError(400, f"invalid JSON: {e}")

        def _cached_or_fetch_frame(self) -> bytes:
            frame = frame_cache.get()
            if frame is None:
                try:
                    frame = fetch_frame(cfg)
                except (requests.RequestException, ValueError) as e:
                    raise _HttpError(502, f"ESP32 fetch failed: {e}")
                frame_cache.set(frame)
            return frame

        def do_GET(self):
            path, query = self._route()
            if not self._authorized(query):
                self._send_text("forbidden: open the URL (with ?token=...) printed in the "
                                "terminal that started calibrate.py", 403)
                return
            if path == "/":
                self._send_text(HTML_PAGE, 200, "text/html; charset=utf-8")
                return

            if path == "/frame.jpg":
                try:
                    data = fetch_frame(cfg, live=query.get("live") == ["1"])
                    frame_cache.set(data)
                except (requests.RequestException, ValueError) as e:
                    self._send_text(f"ESP32 fetch failed: {e}", 502)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/config":
                try:
                    doc = load_yaml_doc(config_path)
                    meter_type = detect_meter_type(doc)
                    rois = (extract_digital_rois(doc)
                            if meter_type == "digital"
                            else extract_rois(doc))
                    self._send_json({
                        "config_path": str(config_path),
                        "meter_type": meter_type,
                        "rois": rois,
                        "digit_slots": digit_slots_for(doc),
                        "exists": config_path.exists(),
                    })
                except Exception as e:
                    self._send_json({"error": str(e)}, 500)
                return

            self._send_text("not found", 404)

        def do_POST(self):
            path, query = self._route()
            if not self._authorized(query):
                self._send_json({"error": "forbidden: missing or wrong session token"}, 403)
                return
            try:
                payload = self._read_json_body()
                if path == "/flash":
                    if not isinstance(payload, dict):
                        raise _HttpError(400, "payload must be a JSON object")
                    try:
                        set_flash(cfg, bool(payload.get("on")))
                    except requests.RequestException as e:
                        raise _HttpError(502, str(e))
                    self._send_json({"ok": True})
                elif path == "/config":
                    self._save(payload)
                elif path == "/test":
                    self._test(payload)
                else:
                    self._send_text("not found", 404)
            except _HttpError as e:
                self._send_json({"error": e.message}, e.status)

        def _save(self, payload):
            with _SAVE_LOCK:
                doc = load_yaml_doc(config_path)
                meter_type = detect_meter_type(doc)
                if meter_type == "digital":
                    err = validate_digital_payload(payload, *_regexes_from_doc(doc))
                else:
                    err = validate_payload(payload)
                if err:
                    raise _HttpError(400, err)
                try:
                    merged = (merge_digital_rois(doc, payload)
                              if meter_type == "digital"
                              else merge_rois(doc, payload))
                    backup = backup_and_write(config_path, merged)
                except Exception as e:
                    traceback.print_exc()
                    raise _HttpError(500, str(e))
            self._send_json({
                "ok": True,
                "backup": str(backup) if backup else None,
                "config_path": str(config_path),
            })

        def _test(self, payload):
            doc = load_yaml_doc(config_path)
            if detect_meter_type(doc) == "digital":
                err = validate_digital_payload(payload, *_regexes_from_doc(doc))
                if err:
                    raise _HttpError(400, err)
                frame = self._cached_or_fetch_frame()
                try:
                    with tempfile.TemporaryDirectory(prefix="calibrate-test-") as work:
                        out = run_digital_test(frame, merge_digital_rois(doc, payload), Path(work))
                except watermeter.ConfigError as e:
                    raise _HttpError(400, str(e))
                except Exception as e:
                    traceback.print_exc()
                    raise _HttpError(500, str(e))
                if "error" in out:
                    raise _HttpError(500, out["error"])
                self._send_json(out)
                return

            err = validate_payload(payload)
            if err:
                raise _HttpError(400, err)
            frame = self._cached_or_fetch_frame()
            try:
                dial_results = run_dial_tests(frame, payload["dials"])
            except Exception as e:
                traceback.print_exc()
                raise _HttpError(500, str(e))
            self._send_json({"meter_type": "mechanical", "dials": dial_results})

    # StreamRequestHandler applies this as the socket timeout: a client that
    # stalls mid-request is dropped instead of pinning a thread.
    Handler.timeout = timeout
    return Handler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"Path to config.yaml (default: {DEFAULT_CONFIG})")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to listen on (default: 127.0.0.1; 0.0.0.0 for the LAN)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Port to listen on (default: {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open the browser")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    # Fall back to the repo template if the live config doesn't exist yet —
    # the typical case during first-time setup.
    source = config_path if config_path.exists() else REPO_ROOT / "config.yaml"
    try:
        cfg = watermeter.load_config(str(source))
    except watermeter.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(watermeter.EX_CONFIG)
    except Exception as e:
        print(f"error: could not read ESP32 URL from {source}: {e}", file=sys.stderr)
        sys.exit(1)

    frame_cache = FrameCache()
    token = secrets.token_urlsafe(24)
    handler_cls = make_handler_class(config_path, cfg, frame_cache, token)

    with ThreadingHTTPServer((args.host, args.port), handler_cls) as httpd:
        port = httpd.server_address[1]
        url = (f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{port}"
               f"/?token={token}")
        print(f"[calibrate] listening on {url}")
        if not _is_loopback(args.host):
            print(f"[calibrate] WARNING: reachable from the network on {args.host}:{port}. "
                  "Anyone with the token URL can rewrite the config; stop the tool "
                  "(Ctrl-C) when the calibration is done.")
        print(f"[calibrate] config: {config_path}")
        print(f"[calibrate] ESP32:  {cfg.esp32_base_url} ({cfg.esp32_capture_mode})")
        if not args.no_browser:
            threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[calibrate] shutting down")
        finally:
            try:
                set_flash(cfg, False)
            except requests.RequestException:
                pass


# ---------------------------------------------------------------------------
# Embedded frontend (HTML + CSS + JS, no external assets)
# ---------------------------------------------------------------------------

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>watermeter_ocr — calibrate</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #151924;
    --panel-2: #1c2030;
    --fg: #e6e9ef;
    --muted: #8a93a5;
    --accent: #4aa3ff;
    --ok: #3ccf7b;
    --warn: #ffb547;
    --err: #ff5577;
    --border: #2a3042;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { display: grid; grid-template-columns: 1fr 320px; height: 100vh; }
  header { grid-column: 1 / -1; padding: 10px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 16px; background: var(--panel); }
  header h1 { font-size: 16px; margin: 0; font-weight: 600; }
  header .meta { color: var(--muted); font-size: 12px; }
  header .spacer { flex: 1; }
  button { cursor: pointer; background: var(--panel-2); color: var(--fg); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 4px; font-size: 13px; }
  button:hover:not(:disabled) { background: #242a3d; border-color: #3b4358; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #06101c; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: #5bb1ff; }
  main { position: relative; overflow: hidden; display: flex; align-items: center; justify-content: center;
    background: #080a0f; }
  #canvas-wrap { position: relative; }
  canvas { display: block; max-width: calc(100vw - 320px); max-height: calc(100vh - 50px); cursor: crosshair; }
  canvas.mode-idle { cursor: default; }
  aside { padding: 12px; overflow-y: auto; border-left: 1px solid var(--border); background: var(--panel); }
  aside h2 { font-size: 12px; letter-spacing: 0.08em; color: var(--muted); font-weight: 600;
    text-transform: uppercase; margin: 12px 0 6px; }
  .roi-list { display: flex; flex-direction: column; gap: 3px; }
  .roi-row { display: flex; align-items: center; gap: 8px; padding: 6px 8px; border-radius: 4px;
    cursor: pointer; border: 1px solid transparent; background: var(--panel-2); }
  .roi-row:hover { border-color: var(--border); }
  .roi-row.selected { border-color: var(--accent); background: #1d2b41; }
  .roi-row.drawing { border-color: var(--warn); background: #2c2416; }
  .roi-row .dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
  .roi-row .label { flex: 1; font-size: 13px; }
  .roi-row .state { font-size: 11px; color: var(--muted); }
  .roi-row .state.set { color: var(--ok); }
  .field { display: grid; grid-template-columns: 100px 1fr; gap: 8px; margin: 4px 0; font-size: 12px;
    align-items: center; }
  .field label { color: var(--muted); }
  .field input, .field select { background: var(--panel-2); color: var(--fg); border: 1px solid var(--border);
    padding: 4px 6px; border-radius: 3px; font-size: 12px; }
  .field input[readonly] { color: var(--muted); }
  .actions { margin-top: 14px; display: flex; flex-direction: column; gap: 6px; }
  .toast { position: fixed; bottom: 14px; right: 14px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 6px; padding: 10px 14px; min-width: 260px;
    max-width: 400px; font-size: 13px; box-shadow: 0 6px 24px rgba(0,0,0,0.4); }
  .toast.ok { border-left: 4px solid var(--ok); }
  .toast.err { border-left: 4px solid var(--err); }
  .toast.warn { border-left: 4px solid var(--warn); }
  .result { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .result .val { color: var(--fg); }
  .result .bad { color: var(--err); }
  .hint { color: var(--muted); font-size: 11px; line-height: 1.5; margin: 8px 0; padding: 8px;
    border-left: 2px solid var(--border); background: var(--panel-2); }
</style>
</head>
<body>

<header>
  <h1>watermeter_ocr · calibrate</h1>
  <span class="meta" id="meta">loading…</span>
  <div class="spacer"></div>
  <button id="live-btn">Live</button>
  <button id="refresh-btn">Refresh image</button>
</header>

<main>
  <div id="canvas-wrap">
    <canvas id="canvas" width="640" height="480"></canvas>
  </div>
</main>

<aside>
  <h2>ROIs</h2>
  <div class="roi-list" id="roi-list"></div>

  <div class="hint">
    Click a row, then drag on the image to draw its rectangle. To redraw, just
    click the row again. Coordinates are normalized to [0, 1].
  </div>

  <h2>Selected</h2>
  <div id="selected-panel">
    <div class="hint">No ROI selected.</div>
  </div>

  <div class="actions">
    <button id="clear-btn">Clear selected ROI</button>
    <button id="test-btn">Test current config</button>
    <button id="save-btn" class="primary">Save to config.yaml</button>
  </div>
</aside>

<div id="toast" class="toast" style="display:none"></div>

<script>
const DIAL_SLOTS = [
  { key: 'dial_0', label: 'Dial 0 (×0.1)', factor: 0.1, color: '#4aa3ff' },
  { key: 'dial_1', label: 'Dial 1 (×0.01)', factor: 0.01, color: '#ffb547' },
  { key: 'dial_2', label: 'Dial 2 (×0.001)', factor: 0.001, color: '#3ccf7b' },
  { key: 'dial_3', label: 'Dial 3 (×0.0001)', factor: 0.0001, color: '#c08eff' },
];
const MECHANICAL_SLOTS = [
  { key: 'digits', label: 'Digits window', color: '#ff5577', kind: 'digits' },
  ...DIAL_SLOTS.map(d => ({ ...d, kind: 'dial' })),
  { key: 'anchor_0', label: 'Anchor 0', color: '#6b7280', kind: 'anchor', idx: 0 },
  { key: 'anchor_1', label: 'Anchor 1', color: '#6b7280', kind: 'anchor', idx: 1 },
  { key: 'anchor_2', label: 'Anchor 2', color: '#6b7280', kind: 'anchor', idx: 2 },
];
// Per-digit slot generator — emits one `digit_cell` slot per expected digit
// in a region. Slots stay visible even if the user doesn't draw them; unset
// slots are simply excluded from the saved list.
function digitCellSlots(listKey, labelPrefix, count, color) {
  return Array.from({length: count}, (_, i) => ({
    key: `${listKey}_${i}`,
    label: `${labelPrefix} digit ${i + 1}`,
    color,
    kind: 'digit_cell',
    list_key: listKey,
    idx: i,
  }));
}

// Session token from the URL calibrate.py printed; every request carries it.
const TOKEN = new URLSearchParams(location.search).get('token') || '';
function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}), 'X-Calibrate-Token': TOKEN };
  return fetch(path, { ...opts, headers });
}
function withToken(path) {
  return path + (path.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(TOKEN);
}

// Cell counts come from the server (derived from digital.total_regex /
// flow_regex: 6 + 3 for the default), so the UI never offers more cells than
// the parser accepts. The server still validates every save.
const FALLBACK_DIGIT_SLOTS = { total_int: 6, total_frac: 4, flow: 6 };
let DIGIT_SLOTS = FALLBACK_DIGIT_SLOTS;
const digitalSlots = () => [
  // Per-digit slots — draw each rectangle tight around one digit, one per
  // row. Runtime prefers these when set; skip the legacy section below
  // entirely if you're using per-digit calibration.
  ...digitCellSlots('total_int_digits', 'Total int', DIGIT_SLOTS.total_int, '#74b6ff'),
  ...digitCellSlots('total_frac_digits', 'Total frac', DIGIT_SLOTS.total_frac, '#ffc76e'),
  ...digitCellSlots('flow_digits', 'Flow', DIGIT_SLOTS.flow, '#6ee09a'),
  // Legacy single-ROI / split-ROI slots. Still honoured by the runtime as
  // fallbacks, but only if the per-digit lists above are empty. If you're
  // using per-digit mode and legacy entries remain in config.yaml, use
  // the "Clear selected ROI" button to drop them.
  { key: 'total', label: '— legacy — Total (single-ROI)', color: '#4aa3ff', kind: 'digital' },
  { key: 'total_int',  label: '— legacy — Total integer', color: '#5bb1ff', kind: 'digital' },
  { key: 'total_frac', label: '— legacy — Total fractional', color: '#ffb547', kind: 'digital' },
  { key: 'flow',  label: '— legacy — Flow line', color: '#3ccf7b', kind: 'digital' },
  { key: 'anchor_0', label: 'Anchor 0', color: '#6b7280', kind: 'anchor', idx: 0 },
  { key: 'anchor_1', label: 'Anchor 1', color: '#6b7280', kind: 'anchor', idx: 1 },
  { key: 'anchor_2', label: 'Anchor 2', color: '#6b7280', kind: 'anchor', idx: 2 },
];
let SLOTS = MECHANICAL_SLOTS;
let METER_TYPE = 'mechanical';

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const image = new Image();
let imageLoaded = false;

const state = {
  rois: {},       // key -> {x,y,w,h} normalized
  dialMeta: {},   // dial_N -> {rotation, zero_angle_deg, factor, name}
  selected: null, // slot key currently selected
  drawing: null,  // slot key in draw mode (null = idle)
  dragStart: null,// {x,y} in canvas pixels while dragging
  dragCur: null,  // {x,y} in canvas pixels while dragging
  testResults: null, // key -> {reading, confidence, error}
};

function toast(msg, kind = 'ok') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast ' + kind;
  el.style.display = 'block';
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.style.display = 'none'; }, 5000);
}

function slotFor(key) { return SLOTS.find(s => s.key === key); }

async function loadConfig() {
  const r = await api('/config');
  if (r.status === 403) { toast('Open the URL with ?token=… printed in the terminal', 'err'); return; }
  const data = await r.json();
  if (data.error) { toast(data.error, 'err'); return; }
  METER_TYPE = data.meter_type || 'mechanical';
  DIGIT_SLOTS = data.digit_slots || FALLBACK_DIGIT_SLOTS;
  SLOTS = METER_TYPE === 'digital' ? digitalSlots() : MECHANICAL_SLOTS;
  document.getElementById('meta').textContent =
    data.config_path + (data.exists ? '' : ' (new)') + ` · ${METER_TYPE}`;

  const rois = data.rois;
  if (METER_TYPE === 'digital') {
    if (rois.total) state.rois.total = roiArrToObj(rois.total);
    if (rois.total_int)  state.rois.total_int  = roiArrToObj(rois.total_int);
    if (rois.total_frac) state.rois.total_frac = roiArrToObj(rois.total_frac);
    if (rois.flow)  state.rois.flow  = roiArrToObj(rois.flow);
    // Per-digit lists: hydrate each saved ROI into its numbered slot
    // (`total_int_digits_0`, `_1`, ...). Slots beyond the saved list length
    // stay empty so the user can see where they'd draw more if needed.
    for (const listKey of ['total_int_digits', 'total_frac_digits', 'flow_digits']) {
      const saved = rois[listKey] || [];
      saved.forEach((r, i) => {
        if (r) state.rois[`${listKey}_${i}`] = roiArrToObj(r);
      });
      const max = DIGIT_SLOTS[listKey.replace(/_digits$/, '')];
      if (saved.length > max) {
        toast(`${listKey} has ${saved.length} cells; the parser expects at most ${max}. Clear the extra cells before saving.`, 'warn');
      }
    }
  } else {
    if (rois.digits) state.rois.digits = roiArrToObj(rois.digits);
    rois.dials.forEach((d, i) => {
      const key = 'dial_' + i;
      if (d.roi) state.rois[key] = roiArrToObj(d.roi);
      state.dialMeta[key] = {
        rotation: d.rotation || 'cw',
        zero_angle_deg: d.zero_angle_deg ?? -90,
        factor: d.factor ?? DIAL_SLOTS[i].factor,
        name: d.name,
      };
    });
  }
  rois.anchors.forEach((a, i) => {
    if (a) state.rois['anchor_' + i] = roiArrToObj(a);
  });
  renderSidebar();
  await loadImage();
  draw();
}

function roiArrToObj(a) { return { x: a[0], y: a[1], w: a[2], h: a[3] }; }
function roiObjToArr(o) { return [o.x, o.y, o.w, o.h]; }

async function loadImage(live = false) {
  return new Promise((resolve) => {
    image.onload = () => {
      imageLoaded = true;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      resolve();
    };
    image.onerror = () => { toast('Failed to fetch frame from ESP32', 'err'); resolve(); };
    image.src = withToken('/frame.jpg?' + (live ? 'live=1&' : '') + 't=' + Date.now());
  });
}

function renderSidebar() {
  const list = document.getElementById('roi-list');
  list.innerHTML = '';
  SLOTS.forEach(s => {
    const row = document.createElement('div');
    row.className = 'roi-row';
    if (state.selected === s.key) row.classList.add('selected');
    if (state.drawing === s.key) row.classList.add('drawing');
    const set = !!state.rois[s.key];
    row.innerHTML = `
      <span class="dot" style="background:${s.color}"></span>
      <span class="label">${s.label}</span>
      <span class="state${set ? ' set' : ''}">${set ? '◆' : '◌'}</span>
    `;
    row.addEventListener('click', () => {
      state.selected = s.key;
      state.drawing = s.key;  // clicking a row arms draw mode
      renderSidebar();
      renderSelectedPanel();
      draw();
    });
    list.appendChild(row);
  });
}

function renderSelectedPanel() {
  const el = document.getElementById('selected-panel');
  if (!state.selected) {
    el.innerHTML = '<div class="hint">No ROI selected.</div>';
    return;
  }
  const s = slotFor(state.selected);
  const roi = state.rois[s.key];
  const res = (state.testResults || {})[s.key];

  const fmt = v => v.toFixed(4);
  let html = `<div class="field"><label>slot</label><input readonly value="${s.label}"></div>`;
  if (roi) {
    html += `
      <div class="field"><label>x</label><input type="number" min="0" max="1" step="0.001"
        value="${fmt(roi.x)}" data-field="x"></div>
      <div class="field"><label>y</label><input type="number" min="0" max="1" step="0.001"
        value="${fmt(roi.y)}" data-field="y"></div>
      <div class="field"><label>w</label><input type="number" min="0" max="1" step="0.001"
        value="${fmt(roi.w)}" data-field="w"></div>
      <div class="field"><label>h</label><input type="number" min="0" max="1" step="0.001"
        value="${fmt(roi.h)}" data-field="h"></div>
    `;
  } else {
    html += `<div class="hint">Drag on the image to place this ROI.</div>`;
  }

  if (s.kind === 'dial') {
    const meta = state.dialMeta[s.key] || { rotation: 'cw', zero_angle_deg: -90 };
    html += `
      <div class="field"><label>rotation</label>
        <select data-field="rotation">
          <option value="cw"${meta.rotation==='cw'?' selected':''}>cw</option>
          <option value="ccw"${meta.rotation==='ccw'?' selected':''}>ccw</option>
        </select>
      </div>
      <div class="field"><label>zero_angle_deg</label>
        <input type="number" step="1" value="${meta.zero_angle_deg}" data-field="zero_angle_deg">
      </div>
    `;
  }

  if (res && res.char !== undefined) {
    html += `<div class="result">test: read <span class="${res.char ? 'val' : 'bad'}">${res.char || 'nothing (unreadable)'}</span></div>`;
  } else if (res) {
    if (res.error) {
      html += `<div class="result"><span class="bad">test: ${res.error}</span></div>`;
    } else {
      html += `<div class="result">test: <span class="val">${res.reading.toFixed(3)}</span>
        · confidence <span class="val">${(res.confidence*100).toFixed(0)}%</span></div>`;
    }
  }

  el.innerHTML = html;
  el.querySelectorAll('input[data-field], select[data-field]').forEach(inp => {
    inp.addEventListener('change', onFieldChange);
    inp.addEventListener('input', onFieldChange);
  });
}

function onFieldChange(e) {
  if (!state.selected) return;
  const s = slotFor(state.selected);
  const field = e.target.dataset.field;
  let v = e.target.value;
  const roi = state.rois[s.key] || {};
  if (['x','y','w','h'].includes(field)) {
    v = parseFloat(v);
    if (isNaN(v)) return;
    roi[field] = v;
    state.rois[s.key] = roi;
  } else if (s.kind === 'dial') {
    state.dialMeta[s.key] = { ...(state.dialMeta[s.key] || {}) };
    if (field === 'rotation') state.dialMeta[s.key].rotation = v;
    else if (field === 'zero_angle_deg') state.dialMeta[s.key].zero_angle_deg = parseFloat(v);
  }
  draw();
  renderSidebar();
}

// ----- drawing loop --------------------------------------------------------

function draw() {
  if (!imageLoaded) return;
  ctx.drawImage(image, 0, 0);
  // Existing ROIs
  SLOTS.forEach(s => {
    const roi = state.rois[s.key];
    if (!roi) return;
    drawRect(roi.x * canvas.width, roi.y * canvas.height,
             roi.w * canvas.width, roi.h * canvas.height,
             s.color, state.selected === s.key, s.label);
  });
  // In-progress drag
  if (state.dragStart && state.dragCur && state.drawing) {
    const s = slotFor(state.drawing);
    const a = state.dragStart, b = state.dragCur;
    const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y);
    const w = Math.abs(a.x - b.x), h = Math.abs(a.y - b.y);
    drawRect(x, y, w, h, s.color, true, s.label + ' (drawing)');
  }
}

function drawRect(px, py, pw, ph, color, highlighted, label) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = highlighted ? 3 : 2;
  ctx.setLineDash(highlighted ? [] : [6, 4]);
  ctx.strokeRect(px + 0.5, py + 0.5, pw, ph);
  ctx.setLineDash([]);
  ctx.fillStyle = color;
  ctx.font = '12px ui-monospace, monospace';
  ctx.fillText(label, px + 4, Math.max(12, py - 4));
  ctx.restore();
}

// ----- mouse events --------------------------------------------------------

function canvasPos(ev) {
  const r = canvas.getBoundingClientRect();
  const sx = canvas.width / r.width, sy = canvas.height / r.height;
  return { x: (ev.clientX - r.left) * sx, y: (ev.clientY - r.top) * sy };
}

canvas.addEventListener('mousedown', (ev) => {
  if (!state.drawing) return;
  state.dragStart = canvasPos(ev);
  state.dragCur = state.dragStart;
});

canvas.addEventListener('mousemove', (ev) => {
  if (!state.dragStart) return;
  state.dragCur = canvasPos(ev);
  draw();
});

canvas.addEventListener('mouseup', (ev) => {
  if (!state.dragStart || !state.drawing) { state.dragStart = null; return; }
  const a = state.dragStart, b = canvasPos(ev);
  state.dragStart = null;
  state.dragCur = null;
  const xPx = Math.min(a.x, b.x), yPx = Math.min(a.y, b.y);
  const wPx = Math.abs(a.x - b.x), hPx = Math.abs(a.y - b.y);
  if (wPx < 3 || hPx < 3) { state.drawing = null; renderSidebar(); draw(); return; }
  const roi = {
    x: xPx / canvas.width, y: yPx / canvas.height,
    w: wPx / canvas.width, h: hPx / canvas.height,
  };
  state.rois[state.drawing] = roi;
  state.drawing = null;  // finish draw mode; user can click the row again to redraw
  renderSidebar();
  renderSelectedPanel();
  draw();
});

// ----- actions -------------------------------------------------------------

function buildPayload() {
  const anchors = [0, 1, 2].map(i => {
    const r = state.rois['anchor_' + i];
    return r ? roiObjToArr(r) : null;
  });
  if (METER_TYPE === 'digital') {
    // Per-digit lists are positional: cell i is digit i. An undrawn slot is
    // sent as null so the server can tell "trailing, unused" (trimmed) from
    // "a gap before a drawn cell" (rejected — it would shift every later
    // digit one place left).
    const lists = { total_int_digits: [], total_frac_digits: [], flow_digits: [] };
    for (const s of SLOTS) {
      if (s.kind !== 'digit_cell') continue;
      const roi = state.rois[s.key];
      lists[s.list_key][s.idx] = roi ? roiObjToArr(roi) : null;
    }
    return {
      total:      state.rois.total      ? roiObjToArr(state.rois.total)      : null,
      total_int:  state.rois.total_int  ? roiObjToArr(state.rois.total_int)  : null,
      total_frac: state.rois.total_frac ? roiObjToArr(state.rois.total_frac) : null,
      flow:       state.rois.flow       ? roiObjToArr(state.rois.flow)       : null,
      total_int_digits: lists.total_int_digits,
      total_frac_digits: lists.total_frac_digits,
      flow_digits: lists.flow_digits,
      anchors,
    };
  }
  const dials = DIAL_SLOTS.map((d, i) => {
    const key = 'dial_' + i;
    const roi = state.rois[key];
    const meta = state.dialMeta[key] || {};
    return {
      name: meta.name || d.label.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/_+$/, ''),
      roi: roi ? roiObjToArr(roi) : null,
      factor: meta.factor ?? d.factor,
      rotation: meta.rotation || 'cw',
      zero_angle_deg: meta.zero_angle_deg ?? -90,
    };
  });
  return {
    digits: state.rois.digits ? roiObjToArr(state.rois.digits) : null,
    dials,
    anchors,
  };
}

// Live mode: flash on, re-fetch a frame back-to-back (~1-2 s each) while the
// camera is being aimed. The last live frame stays cached for "Test".
let liveOn = false;
async function setFlash(on) {
  try { await api('/flash', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ on }) }); }
  catch (e) { toast('Flash toggle failed', 'err'); }
}
async function liveLoop() {
  while (liveOn) {
    // Re-assert every frame: the running service switches the flash off
    // after each of its own captures.
    await setFlash(true);
    await loadImage(true);
    draw();
    await new Promise(r => setTimeout(r, 500));
  }
}
document.getElementById('live-btn').addEventListener('click', async () => {
  const btn = document.getElementById('live-btn');
  liveOn = !liveOn;
  btn.textContent = liveOn ? 'Stop live' : 'Live';
  await setFlash(liveOn);
  if (liveOn) liveLoop();
});
window.addEventListener('pagehide', () => { if (liveOn) navigator.sendBeacon(withToken('/flash'), new Blob([JSON.stringify({ on: false })], { type: 'application/json' })); });

document.getElementById('refresh-btn').addEventListener('click', async () => {
  await loadImage();
  draw();
  toast('Frame refreshed', 'ok');
});

document.getElementById('clear-btn').addEventListener('click', () => {
  // Remove the drawn ROI from the currently-selected slot so save drops
  // any stale entry (e.g. legacy single-ROI keys left over from an earlier
  // calibration round). No-op if nothing's selected or drawn.
  if (!state.selected) { toast('Select a slot row first', 'warn'); return; }
  if (!(state.selected in state.rois)) { toast('That slot has no ROI drawn', 'warn'); return; }
  delete state.rois[state.selected];
  renderSidebar();
  renderSelectedPanel();
  draw();
  toast('Cleared — remember to Save', 'ok');
});

document.getElementById('test-btn').addEventListener('click', async () => {
  const payload = buildPayload();
  const r = await api('/test', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await r.json();
  if (!r.ok || data.error) { toast(data.error || 'test failed', 'err'); return; }
  state.testResults = {};
  if (METER_TYPE === 'digital') {
    // The server ran the service's own pipeline on the last fetched frame.
    for (const [listKey, chars] of Object.entries(data.cells || {})) {
      chars.forEach((c, i) => { state.testResults[`${listKey}_${i}`] = { char: c }; });
    }
    const notes = (data.notes || []).length ? ` (${data.notes.join('; ')})` : '';
    if (data.success) {
      const flow = data.flow_m3h != null ? ` · flow ${data.flow_m3h} m³/h` : '';
      toast(`OCR: ${data.total.toFixed(3)} m³${flow}${data.aligned_ok ? ' · aligned' : ''}${notes}`, 'ok');
    } else {
      toast(`OCR failed: ${data.reason}${data.hint ? ' — ' + data.hint : ''}; read ${JSON.stringify(data.raw_total)}${notes}`, 'warn');
    }
  } else {
    (data.dials || []).forEach((res, i) => { state.testResults['dial_' + i] = res; });
    toast('Test complete — see per-dial readings in the sidebar', 'ok');
  }
  renderSelectedPanel();
});

document.getElementById('save-btn').addEventListener('click', async () => {
  const payload = buildPayload();
  const r = await api('/config', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await r.json();
  if (!r.ok || data.error) { toast(data.error || 'save failed', 'err'); return; }
  const msg = data.backup
    ? `Saved. Backup: ${data.backup.split('/').pop()}`
    : 'Saved (no prior file to back up).';
  toast(msg, 'ok');
});

loadConfig();
</script>

</body>
</html>
"""


if __name__ == "__main__":
    main()
