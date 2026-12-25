"""The digital meter: one frame, one cycle, the service around it."""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import time
from collections import deque
from datetime import datetime, timezone

import cv2
import numpy as np

from .capture import CameraHealth, capture_frame, needs_image_files
from .config import flow_tracked
from .corpus import FrameCorpus, ReadingStats
from .digits import is_valid_digital_view, read_region_individual_digits
from .gate import ReadingGate, StaleTracker, is_another_meter, to_litres, validate_digital_reading
from .glyphs import Layout
from .ha_device import STATUS
from .leak import LeakWatch
from .locate import Locator
from .overlay import draw_overlays_digital
from .parsing import parse_digital_flow, parse_digital_total
from .relocate import Relocator
from .util import _in_window_local, ensure_dir, norm_to_abs, replace_state, save_json
from .view_phase import ViewPhase
from .vision import apply_ocr_preprocess, read_region_per_digit

_NO_PHOTO = {
    "success": False,
    "reason": "no_frame",
    "frame": None,
    "aligned_ok": False,
    "raw_total": None,
    "raw_total_int": None,
    "raw_total_frac": None,
    "raw_flow": None,
    "total_int_digits_list": [],
    "total_frac_digits_list": [],
    "flow_digits_list": [],
    "total": None,
    "flow_m3h": None,
    "litres": None,
    "ts": None,
    "t_frame": None,
    "gate_detail": None,
    "resolved": False,
    "jpeg": None,
    "brightness": None,
    "raw_frame": None,
    "H": None,
    "doubtful": False,
}


def _state_cells(state):
    """Per-digit list of the total (int + frac), or [] without cell boundaries."""
    i, f = state.get("total_int_digits_list") or [], state.get("total_frac_digits_list") or []
    return list(i) + list(f) if i and f else []


def _apply_layout(cfg, layout, state, aligned_img, log, moved=False):
    """Run the geometric reader on an aligned frame and merge it into `state`.

    Shadow mode only adds "geo" (and the flow line, which the classic reader
    can't read reliably); geometric mode also replaces the total's digits. So
    does shadow mode once the camera `moved`: the geometric reader proved the
    new position, the classic one was only ever tuned to the old one.
    Returns True when the state's digits now come from the geometric reader.
    """
    if layout is None or cfg.digital_reader == "classic" or not state["aligned_ok"]:
        return False
    if tuple(layout.frame) != (aligned_img.shape[1], aligned_img.shape[0]):
        return False
    read = layout.read(aligned_img)
    total = read["total_int"] + read["total_frac"]
    state["geo"] = {"total": "".join(c.char or "_" for c in total),
                    "margins": [round(c.margin, 2) for c in total],
                    "flow": "".join(c.char or "_" for c in read["flow"]),
                    "flow_margins": [round(c.margin, 2) for c in read["flow"]]}
    state["geo_cells"] = total
    if read["flow"]:
        chars = [c.char for c in read["flow"]]
        state["flow_digits_list"] = chars
        state["raw_flow"] = "".join(chars[:-3]) + "." + "".join(chars[-3:])
    if cfg.digital_reader != "geometric":
        if not moved:
            return False
        state["classic"] = "".join(c or "_" for c in _state_cells(state))
        state["doubtful"] = state["classic"] != state["geo"]["total"]
    state["total_int_digits_list"] = [c.char for c in read["total_int"]]
    state["total_frac_digits_list"] = [c.char for c in read["total_frac"]]
    state["raw_total_int"] = "".join(state["total_int_digits_list"])
    state["raw_total_frac"] = "".join(state["total_frac_digits_list"])
    state["raw_total"] = f"{state['raw_total_int']}.{state['raw_total_frac']}"
    return True


def read_digital_frame(cfg, ocr, aligner, frame, log, tag="a1", layout=None):
    """Align one frame and read its digit cells / lines.

    Returns a state dict (see run_digital_cycle) whose "reason" is "numeric"
    (total parsed), "align_failed", "wrong_view" or "parse_failed". `tag`
    prefixes the optional debug crops.
    """
    state = dict(_NO_PHOTO, frame=frame, raw_frame=frame, brightness=round(float(np.mean(frame)), 1))
    if state["brightness"] < getattr(cfg, "esp32_min_brightness", 0.0):
        state["reason"] = "dark_frame"      # the flash was off; nothing to align
        return state
    if aligner is not None:
        aligned_img, _, aligned_ok = aligner.align(frame)
        if not aligned_ok:
            # ROIs are drawn in the reference frame: OCR on an unaligned
            # frame reads the wrong pixels, so don't try.
            state["reason"] = "align_failed"
            return state
        state["H"] = getattr(aligner, "last_H", None)
    else:
        aligned_img, aligned_ok = frame, False

    # OCR input comes from the aligned image in memory; path-based OCR
    # helpers get a working copy written here, never the optional debug
    # file (aligned_last.jpg exists only when write_debug_aligned is on).
    ocr_path = cfg.image_path
    if aligned_ok and needs_image_files(cfg):
        ocr_path = cfg.image_path + ".aligned.jpg"
        cv2.imwrite(ocr_path, aligned_img)
    cached_img = aligned_img

    # Optional contrast preprocessing before OCR. When enabled, writes a
    # preprocessed copy and redirects OCR calls to it. Fallthrough on
    # failure — better to OCR the raw frame than to skip the cycle.
    if cfg.digital_ocr_preprocess and cfg.digital_ocr_preprocess != "none":
        preproc_path = ocr_path + ".preproc.jpg"
        if apply_ocr_preprocess(ocr_path, preproc_path, cfg.digital_ocr_preprocess):
            ocr_path = preproc_path
            cached_img = cv2.imread(ocr_path)

    # Split-ROI mode: when both integer and fractional sub-ROIs are set,
    # OCR them separately and concatenate with "." before parsing. Needed
    # for LCDs whose fractional digits are rendered in a smaller font and
    # get dropped by Vision when included in a single wide ROI.
    #
    # Each region (int, frac, flow) is OCR'd in line mode by default, but
    # switches to per-digit mode when the corresponding digit_count is
    # configured. Per-digit is slower (N subprocess calls per region)
    # but immune to line-recognition failure modes on small 7-segment
    # glyphs — every sub-ROI is a one-character classification.
    crops_dir = None
    if cfg.digital_save_ocr_crops:
        crops_dir = os.path.join(cfg.debug_dir, "ocr_crops")
        ensure_dir(crops_dir)

    # Per-digit lists for each region, filled in when the individual-digits
    # path runs. The overlay labels each box with the recognised digit.
    per_digit_lists = {"total_int": [], "total_frac": [], "flow": []}

    def _read_region(roi, digit_count, region_label, digit_rois=None):
        # Priority order:
        #   1. explicit per-digit ROI list → user placed each cell
        #   2. single ROI + digit_count > 0 → subdivide / auto-detect
        #   3. single ROI + digit_count == 0 → line mode
        # A region that's fully unconfigured returns None (caller skips).
        prefix = f"{region_label}_{tag}"
        if digit_rois:
            joined, digits_list = read_region_individual_digits(
                ocr, ocr_path, digit_rois,
                upscale=max(1, cfg.digital_ocr_upscale_factor),
                crops_dir=crops_dir, crops_prefix=prefix, log=log,
                cached_img=cached_img,
            )
            per_digit_lists[region_label] = digits_list
            return joined
        if not roi:
            return None
        if digit_count > 0:
            return read_region_per_digit(
                ocr, ocr_path, roi, digit_count,
                cfg.digital_per_digit_inset,
                auto_detect=cfg.digital_per_digit_auto_detect,
                upscale=max(1, cfg.digital_ocr_upscale_factor),
                crops_dir=crops_dir, crops_prefix=prefix,
                log=log,
            )
        line_result = ocr.read_line(ocr_path, roi)
        log.debug("line[%s %s] roi=[%.4f,%.4f,%.4f,%.4f] → %r",
                  region_label, tag, roi[0], roi[1], roi[2], roi[3], line_result)
        return line_result

    raw_total_int = None
    raw_total_frac = None
    # Split mode is active when ANY of these are configured on either side:
    #   - explicit per-digit list for int/frac
    #   - or the single-ROI + digit_count pair for int/frac
    split_int_active = bool(cfg.digital_total_int_digits) or bool(cfg.digital_total_int_roi)
    split_frac_active = bool(cfg.digital_total_frac_digits) or bool(cfg.digital_total_frac_roi)
    if split_int_active and split_frac_active:
        raw_total_int = _read_region(cfg.digital_total_int_roi,
                                     cfg.digital_total_int_digit_count,
                                     "total_int",
                                     digit_rois=cfg.digital_total_int_digits) or ""
        raw_total_frac = _read_region(cfg.digital_total_frac_roi,
                                      cfg.digital_total_frac_digit_count,
                                      "total_frac",
                                      digit_rois=cfg.digital_total_frac_digits) or ""
        raw_total = f"{raw_total_int}.{raw_total_frac}"
    else:
        raw_total = _read_region(cfg.digital_total_roi, 0, "total")
    # Flow line is optional. If the user configured only rois.digital.total
    # (typical when flash glare forces alignment to favour the total line),
    # skip the flow OCR call entirely and publish only the delta-based rate.
    flow_active = flow_tracked(cfg)
    raw_flow = _read_region(cfg.digital_flow_roi,
                            cfg.digital_flow_digit_count,
                            "flow",
                            digit_rois=cfg.digital_flow_digits) if flow_active else None

    state.update({
        "frame": aligned_img,
        "aligned_ok": aligned_ok,
        "raw_total": raw_total,
        "raw_total_int": raw_total_int,
        "raw_total_frac": raw_total_frac,
        "raw_flow": raw_flow,
        "total_int_digits_list": list(per_digit_lists["total_int"] or []),
        "total_frac_digits_list": list(per_digit_lists["total_frac"] or []),
        "flow_digits_list": list(per_digit_lists["flow"] or []),
    })
    if _apply_layout(cfg, layout, state, aligned_img, log,
                     moved=getattr(aligner, "elsewhere", False)):
        raw_total = state["raw_total"]
    if layout is not None and state["raw_flow"] is not None:
        raw_flow, flow_active = state["raw_flow"], True
    # The view is judged by the total alone when the flow line is a bonus.
    if not is_valid_digital_view(raw_total, None if "geo" in state else raw_flow, cfg):
        state["reason"] = "wrong_view"
        return state
    total = parse_digital_total(raw_total, cfg.digital_total_regex)
    # The flow line never costs the total: an unreadable flow is just None.
    flow = parse_digital_flow(raw_flow, cfg.digital_flow_regex) if flow_active else None
    state["total"] = total
    state["flow_m3h"] = flow
    state["litres"] = to_litres(total) if total is not None and math.isfinite(total) else None
    state["reason"] = "numeric" if total is not None else "parse_failed"
    return state


def run_digital_cycle(cfg, ocr, aligner, session, prev_total, log,
                      sleep=time.sleep, on_attempt=None, prev_ts=None,
                      gate=None, phase=None, clock=time.monotonic, wall=time.time,
                      corpus=None, stats=None, health=None, layout=None):
    """Capture + OCR one digital-meter reading, retrying until one is readable.

    The LCD auto-cycles between a numeric view and two diagnostic views, so a
    capture can land on the wrong one. Up to (cfg.digital_max_retries + 1)
    attempts are made. With a confident `phase` (ViewPhase) a retry happens at
    once while the numeric view lasts, and otherwise waits for the next numeric
    window; without one, attempts are cfg.digital_retry_delay_sec apart (which
    must exceed the longest diagnostic dwell).

    Always returns a result dict, never None. The dict has the shape:
        {"success": bool,
         "reason":  "ok" | "wrong_view" | "parse_failed" | "validate_failed"
                    | "implausible" | "unstable" | "align_failed" | "dark_frame" | "no_frame",
         "frame":   ndarray | None,           # None only when every capture failed
         "aligned_ok": bool,
         "raw_total": str | None,
         "raw_flow":  str | None,
         "total":     float | None,
         "flow_m3h":  float | None}
    plus "litres" (int), "ts" (wall-clock exposure time), "t_frame" (monotonic
    exposure time), "gate_detail", "resolved" and "jpeg" (raw bytes).
    On failure the dict mirrors the LAST attempt's state so the caller can
    still draw a debug overlay (ROI box + raw OCR + reject reason).

    With a `gate` (ReadingGate), plausibility is the gate's call and a parsed
    reading ends the cycle whatever the gate thinks of it: it is evidence for a
    confirmation, a burst or a rebaseline, and a later attempt that lands on a
    diagnostic view must not throw it away (2026-12-06). The caller runs
    `gate.evaluate` on it. Without a gate the legacy
    `validate_digital_reading(prev_total, ...)` applies.

    A changed value is photographed again in the same numeric window
    (cfg.digital_verify_changes): a frame taken while the LCD switches digits
    shows both at once, and 3+4 or 5+7 is exactly a 9. Photos that disagree
    are settled by a third; if none agree the attempt counts as "unstable".

    When every attempt left one or two cells unreadable, the gate may complete
    the reading from the held total (`resolved`, see ReadingGate.resolve).

    `on_attempt` is an optional callable invoked after each attempt with the
    current state dict; exceptions in it are logged and swallowed. `sleep`,
    `clock` and `wall` are injected so tests run without real time.
    """
    def _notify(state):
        if on_attempt is None:
            return
        try:
            on_attempt(dict(state))
        except Exception as e:
            log.warning("on_attempt callback failed: %s", e)

    def _count(key):
        if stats is not None:
            stats.add(key)

    def _keep(state, reason, **throttle):
        if corpus is not None:
            corpus.save(state.get("jpeg"), reason, state.get("ts"),
                        digits=_state_cells(state) or state.get("raw_total"),
                        held_l=gate.last_l if gate is not None else None, **throttle)

    def _compare_readers(state):
        """Count and keep frames where the two readers differ."""
        geo, cells = state.get("geo"), _state_cells(state)
        if geo is None or cfg.digital_reader != "shadow" or state["reason"] == "wrong_view":
            return
        classic = state.get("classic") or "".join(c or "_" for c in cells)
        if stats is not None:
            stats.margin(state["geo_cells"])
        pairs = list(zip(classic, geo["total"]))
        if any(a != b and "_" not in (a, b) for a, b in pairs):
            _count("readers_differ")
            log.warning("Readers differ: classic=%s geometric=%s margins=%s",
                        classic, geo["total"], geo["margins"])
            state["_differ"] = True
        elif "_" in classic and "_" not in geo["total"]:
            _count("only_geometric")
        elif "_" in geo["total"] and "_" not in classic:
            _count("only_classic")
            log.info("Only the classic reader read %s: geometric=%s margins=%s",
                     classic, geo["total"], geo["margins"])
            state["_differ"] = True
        elif "_" not in classic:
            _count("readers_agree")

    def _photo(tag):
        """One capture → state dict, or None when the camera gave no frame."""
        stamp = {}
        t_start = clock()
        frame = (capture_frame(cfg, session, log, stamp=stamp) if health is None
                 else capture_frame(cfg, session, log, stamp=stamp, health=health))
        if frame is None:
            return None
        t_frame = stamp.get("t_frame", clock())
        ts = wall() - (clock() - t_frame)
        state = read_digital_frame(cfg, ocr, aligner, frame, log, tag, layout=layout)
        _compare_readers(state)
        state.update({"t_frame": t_frame, "ts": ts, "jpeg": stamp.get("jpeg")})
        state["_lead"] = t_frame - t_start if "t_frame" in stamp else None
        if state.pop("_differ", False):
            _keep(state, "readers_differ", geo=state["geo"], classic=state.get("classic"),
                  every_sec=30.0)
        return state

    immediate_retry_used = False

    def _retry_wait(fallback, min_wait=0.0):
        """Seconds until the next useful photo."""
        nonlocal immediate_retry_used
        if phase is None or not phase.confident():
            return fallback
        now_m = clock()
        nxt = phase.next_start(now_m + min_wait)
        if nxt is not None and nxt - now_m < 1.0:
            # Still inside the numeric window. One immediate second chance per
            # cycle; if that fails too, the next rotation is a fresh look.
            if immediate_retry_used:
                nxt = phase.next_start(now_m + max(min_wait, phase.period / 2.0))
            immediate_retry_used = True
        if nxt is None:
            return fallback
        return min(max(0.0, nxt - now_m), 1.5 * phase.period)

    def _verify(first):
        """Photograph a changed value again. Returns (state, agreed); agreed is
        None when no second look was possible."""
        def agree(a, b):
            # Normal use only: at burst speed two photos 2 s apart may differ
            # by 5 L, which is exactly what a half-changed digit adds.
            step = b["litres"] - a["litres"]
            return 0 <= step <= gate._bound(gate.confirm_above_lpm, b["ts"] - a["ts"])

        def climbs(s):
            # A real burst: three photos that rise by about the same amount.
            steps = [(b["litres"] - a["litres"], b["ts"] - a["ts"]) for a, b in zip(s, s[1:])]
            return (len(steps) == 2 and abs(steps[0][0] - steps[1][0]) <= 1
                    and all(0 < d <= gate._bound(gate.burst_max_lpm, dt) for d, dt in steps))
        shots = [first]
        for n in (2, 3):
            if phase is not None and phase.confident():
                nxt = phase.next_start(clock())
                if nxt is None or nxt - clock() > 1.0:
                    break           # the numeric view is about to end
            s = _photo(f"v{n}")
            if s is None or s["litres"] is None:
                continue
            for earlier in reversed(shots):
                if agree(earlier, s):
                    return s, True
            shots.append(s)
        if len(shots) == 1:
            return first, None
        if climbs(shots):
            return shots[-1], True
        for s in shots:
            _keep(s, "disagree")
        return shots[-1], False

    attempts = cfg.digital_max_retries + 1
    last = dict(_NO_PHOTO)
    cycle_start = clock()
    start_source = phase.begin_cycle(cycle_start) if phase is not None else None
    _count("cycles")

    def _finish(result):
        _count(result["reason"] if result["reason"] != "validate_failed" else "implausible")
        if phase is not None:
            phase.summary(clock(), log)
        if stats is not None:
            stats.summary(clock(), log)
        result.pop("_lead", None)
        result.pop("geo_cells", None)
        return result

    best_partial = None
    budget = getattr(cfg, "digital_cycle_budget_sec", 45.0)
    for attempt in range(attempts):
        final = attempt == attempts - 1
        if attempt > 0 and budget and clock() - cycle_start > budget:
            log.warning("Cycle budget %.0fs exceeded after %d attempts", budget, attempt)
            break
        state = _photo(f"a{attempt + 1}")
        if state is None:
            # Capture failure is distinct from wrong view.
            if not final:
                sleep(_retry_wait(cfg.retry_backoff_sec, min_wait=cfg.retry_backoff_sec))
            continue

        label = state["reason"]
        state["attempt"] = attempt + 1
        if phase is not None:
            if attempt == 0:
                phase.first_attempt(state["t_frame"], label, start_source, log)
            if state["_lead"] is not None:
                phase.note_lead(state["_lead"])
        last = state
        cells = _state_cells(state)

        if label in ("align_failed", "dark_frame"):
            _keep(state, label, every_sec=600.0)
            _notify(state)
            if not final:
                sleep(_retry_wait(cfg.digital_retry_delay_sec))
            continue

        if label == "wrong_view":
            # Retry details stay at DEBUG; view sync logs only the first miss
            # and an hourly rollup. Whole-cycle give-ups remain WARNING.
            log.debug("Wrong display view (attempt %d/%d): total=%r flow=%r",
                      attempt + 1, attempts, state["raw_total"], state["raw_flow"])
            if phase is not None:
                phase.observe(state["t_frame"], numeric=False, cells=cells or None)
            _notify(state)
            if not final:
                sleep(_retry_wait(cfg.digital_retry_delay_sec))
            continue

        if label == "parse_failed":
            log.debug("Parse failed (attempt %d/%d): raw_total=%r raw_flow=%r",
                      attempt + 1, attempts, state["raw_total"], state["raw_flow"])
            if cells:
                if stats is not None:
                    stats.blanks(cells)
                if 1 <= sum(1 for c in cells if not c) <= 2:
                    # Seven or more digits: this is the numeric view.
                    if phase is not None and len(cells) >= 9:
                        phase.observe(state["t_frame"], numeric=True)
                    best_partial = state
            _keep(state, "parse_failed", every_sec=600.0,
                  key="parse_failed" + "".join("_" if not c else "d" for c in cells))
            _notify(state)
            if not final:
                sleep(_retry_wait(cfg.digital_retry_delay_sec))
            continue

        if phase is not None:
            phase.observe(state["t_frame"], numeric=True)

        if gate is None:
            state["reason"] = "ok"
            if not validate_digital_reading(state["total"], state["flow_m3h"], prev_total, cfg,
                                            prev_ts=prev_ts, now=time.time()):
                state["reason"] = "validate_failed"
        elif not validate_digital_reading(state["total"], state["flow_m3h"], None, cfg):
            state["reason"], state["litres"] = "validate_failed", None
        else:
            if (getattr(cfg, "digital_verify_changes", True) and gate.last_l is not None
                    and state["litres"] != gate.last_l):
                state, agreed = _verify(state)
                state["attempt"] = attempt + 1
                last = state
                if agreed is not None:
                    _count("verified")
                if agreed is False:
                    _count("disagreed")
                    state["reason"] = "unstable"
                    state["gate_detail"] = "photos of a changed value disagree"
                    state["litres"] = None
            if state["litres"] is not None:
                dec = gate.preview(state["litres"], state["ts"])
                state["reason"] = "ok" if dec.accepted else "implausible"
                state["gate_detail"] = None if dec.accepted else dec.detail

        if state["reason"] in ("ok", "implausible"):
            state["success"] = state["reason"] == "ok"
            _notify(state)
            return _finish(state)
        log.debug("Rejected (attempt %d/%d): raw_total=%r parsed=%s %s",
                  attempt + 1, attempts, state["raw_total"], state["total"],
                  state["gate_detail"])
        _notify(state)
        if not final:
            sleep(_retry_wait(cfg.digital_retry_delay_sec))

    if best_partial is not None and gate is not None:
        litres = gate.resolve(_state_cells(best_partial), best_partial["ts"])
        if litres is not None:
            _count("resolved")
            best_partial.update(success=True, reason="ok", resolved=True, litres=litres,
                                total=litres / 1000.0)
            _notify(best_partial)
            return _finish(best_partial)
    return _finish(last)


def _fmt_digits(result):
    chars = (list(result.get("total_int_digits_list") or [])
             + ["."] + list(result.get("total_frac_digits_list") or []))
    if len(chars) > 1:
        return "".join(c or "_" for c in chars)
    return repr(result.get("raw_total"))


def handle_digital_result(cfg, mqttc, gate, stale, result, log, now=None, corpus=None,
                          meter_since=None):
    """Publish / persist / mark availability for one digital cycle.

    Runs the gate's (state-changing) evaluation on the cycle's reading when
    one was parsed — accepted readings are published (value retained, QoS 1),
    saved to state.json and mark the reading fresh; anything else is logged at
    WARNING with the evidence (digits, parsed litres, gate detail).
    Availability drops to "offline" once no reading has been accepted for
    `mqtt.stale_after_sec`, and the rate becomes unknown after two failed
    cycles instead of freezing at its last value. Returns the GateDecision or
    None.
    """
    now = time.time() if now is None else now
    reason = result.get("reason")
    litres = result.get("litres")
    ts = result.get("ts") or now
    base = cfg.mqtt_main_topic
    cells = _state_cells(result) or result.get("raw_total")
    dec = None
    prev_l = gate.last_l
    if litres is not None and reason in ("ok", "implausible"):
        dec = gate.evaluate(litres, ts, resolved=bool(result.get("resolved")),
                            doubtful=bool(result.get("doubtful")))
    if dec is not None and dec.accepted:
        value_l = dec.litres
        rate_lpm = gate.rate.lpm
        gate.failures = 0
        mqttc.publish(f"{base}/main/value", f"{value_l / 1000.0:.3f}", retain=True, qos=1)
        mqttc.publish(f"{base}/main/rate", f"{rate_lpm / 1000.0:.6f}", retain=False)
        mqttc.publish(f"{base}/main/rate_lpm", f"{rate_lpm:.3f}", retain=False)
        flow_m3h = result.get("flow_m3h")
        if flow_m3h is not None:
            mqttc.publish(f"{base}/main/flow_m3h", f"{flow_m3h:.3f}", retain=False)
        if dec.kind in ("rebaseline", "confirmed", "burst"):
            big = dec.kind == "rebaseline" and prev_l - value_l > 100
            log.log(logging.ERROR if big else logging.WARNING,
                    "Publish (%s): total=%.3f m³ — %s", dec.kind, value_l / 1000.0, dec.detail)
        elif prev_l is None or value_l != prev_l:
            delta = "baseline" if prev_l is None else f"Δ{(value_l - prev_l) / 1000.0:+.3f}"
            log.info("Publish: total=%.3f m³ rate=%.3f L/min (%s)%s%s", value_l / 1000.0, rate_lpm,
                     delta, "" if flow_m3h is None else f" lcd_flow={flow_m3h * 1000 / 60:.1f} L/min",
                     " resolved from " + _fmt_digits(result) if dec.kind == "resolved" else "")
        else:
            log.debug("Publish (steady): total=%.3f m³", value_l / 1000.0)
        if corpus is not None:
            if dec.kind in ("rebaseline", "burst", "confirmed", "resolved"):
                corpus.save(result.get("jpeg"), dec.kind, ts, every_sec=60.0,
                            digits=cells, held_l=prev_l, accepted_l=value_l)
            elif dec.kind == "ok":
                corpus.save_good(result.get("jpeg"), value_l, ts, cells, value_l != prev_l)
        try:
            save_json(cfg.state_path, {
                "total": value_l / 1000.0,
                "total_l": value_l,
                "ts": ts,
                "meter_type": cfg.meter_type,
                "dial_histories": {},
                **({"meter_since": meter_since} if meter_since else {}),
            })
        except OSError as e:
            log.warning("Saving %s failed: %s", cfg.state_path, e)
        stale.mark_fresh(ts)
        mqttc.set_available(True)
    else:
        detail = dec.detail if dec is not None else (result.get("gate_detail") or "")
        kind = f" {dec.kind}" if dec is not None else ""
        log.warning("Giving up this cycle (reason=%s%s) digits=%s litres=%s %s — holding %s",
                    reason, kind, _fmt_digits(result), litres, detail,
                    "nothing" if gate.last_l is None else f"{gate.last_l / 1000.0:.3f} m³")
        if corpus is not None:
            corpus.save(result.get("jpeg"), dec.kind if dec is not None else f"giveup_{reason}",
                        ts, every_sec=600.0 if dec is None else 60.0,
                        digits=cells, litres=litres, held_l=gate.last_l, detail=detail)
        gate.failures += 1
        if gate.failures == 2:
            for topic in ("rate", "rate_lpm"):
                mqttc.publish(f"{base}/main/{topic}", "None", retain=False)
        mqttc.set_available(not stale.is_stale(now))
    return dec


class DigitalService:
    """The digital meter's loop body: one `step()` is one cycle.

    Everything that touches the outside (camera session, MQTT client, clocks)
    is passed in, so a simulated day can run in a test.
    """

    MAX_ERRORS = 10     # consecutive cycles that raised, before giving up

    def __init__(self, cfg, log, mqttc, session, state, ocr=None, aligner=None,
                 clock=time.monotonic, wall=time.time, sleep=time.sleep):
        self.cfg, self.log, self.mqttc, self.session = cfg, log, mqttc, session
        self.ocr, self.aligner = ocr, aligner
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.gate = ReadingGate.from_config(cfg, state.get("total"), state.get("ts"))
        self.stale = StaleTracker(cfg.mqtt_stale_after_sec, state.get("ts"))
        self.phase = (ViewPhase(cfg.view_period_sec, cfg.view_numeric_dwell_sec,
                                margin_sec=cfg.view_margin_sec,
                                capture_lead_sec=cfg.view_capture_lead_sec,
                                view_dwells_sec=cfg.view_dwells_sec,
                                drift_per_sec=cfg.view_drift_per_sec,
                                drift_decay_observations=cfg.view_drift_decay_observations,
                                observation_slack_sec=cfg.view_observation_slack_sec)
                      if cfg.view_sync_enabled else None)
        self.corpus = FrameCorpus(cfg.corpus_dir, cfg.corpus_max_frames, log)
        self.stats = ReadingStats()
        self.health = CameraHealth(log, clock)
        folder = os.path.dirname(cfg.state_path) or "."
        self.leak = LeakWatch(os.path.join(folder, "leak.json"), log)
        self.meter_since = mqttc.meter_since = state.get("meter_since")
        self.swap = state.get("swap")           # "New meter installed", not decided yet
        self.outcomes = deque(maxlen=180)       # (gave a reading, first photo readable) per cycle
        self.failing = 0
        self.paused_until = None
        self._reported = None                   # last_reading as published
        self.layout = None
        self.relocator = None
        if cfg.digital_reader != "classic" or cfg.auto_locate:
            try:
                self.layout = Layout.load(cfg.layout_path)
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.error("Geometric reader off, no usable layout: %s", e)
            else:
                if cfg.digital_reader != "classic":
                    mqttc.flow_from_layout = bool(self.layout.glyphs["flow"])
        if cfg.auto_locate and self.layout is not None and aligner is not None:
            try:
                self.relocator = self._make_relocator()
            except Exception:
                log.exception("Self-alignment off; readings go on without it")
        self.errors = self.align_errors = 0
        self._clock_offset = wall() - clock()
        self._mode = None
        self._overlay_key = None
        self._overlay_at = None

    # -- Home Assistant: states and commands ---------------------------------

    def features(self):
        """What the device can offer with this configuration."""
        out = []
        if self.layout is not None and self.cfg.digital_reader != "classic":
            out += ["margin"] + (["flow"] if self.layout.glyphs["flow"] else [])
        if self.relocator is not None:
            out.append("alignment")
        if self.cfg.overlay_publish_mqtt:
            out.append("overlay")
        return out

    def _count_cycle(self, result, dec):
        got = dec is not None and dec.accepted
        self.outcomes.append((got, got and result.get("attempt") == 1))
        self.failing = 0 if got else self.failing + 1

    def publish_diagnostics(self, result=None, dec=None):
        now = self.wall()
        # One odd cycle is normal; name a problem from the second on.
        if self.paused_until is not None:
            status = "paused"
        elif self.failing < 2:
            status = "ok" if self.stale.last_fresh_ts is not None else "starting"
        else:
            status = dec.kind if dec is not None and not dec.accepted else (result or {}).get("reason", "starting")
            status = status if status in STATUS else "validate_failed"
        fresh = self.stale.last_fresh_ts
        if fresh is not None and (self._reported is None or fresh - self._reported >= 300.0
                                  or fresh < self._reported):
            self._reported = fresh
        n = max(1, len(self.outcomes))
        margins = self.stats.margins or self.stats.last_margins
        lead = self.phase.lead if self.phase is not None else None
        self.mqttc.publish_state(f"{self.cfg.mqtt_main_topic}/diag", json.dumps({
            "last_reading": None if self._reported is None else
            datetime.fromtimestamp(self._reported, timezone.utc).isoformat(timespec="seconds"),
            "status": status,
            "success": round(100 * sum(a for a, _ in self.outcomes) / n),
            "first_try": round(100 * sum(b for _, b in self.outcomes) / n),
            "photo_time": None if lead is None else round(lead, 1),
            "margin": round(min(margins.values()), 2) if margins else None,
            "camera": "ON" if self.health.reachable else "OFF",
            "paused": "OFF" if self.paused_until is None or now >= self.paused_until else "ON"}))
        self.mqttc.publish_state(f"{self.cfg.mqtt_main_topic}/leak", self.leak.as_json())

    def wait(self, seconds):
        """Sleep until the next cycle, handling commands from HA meanwhile."""
        end = self.clock() + seconds
        while True:
            left = end - self.clock()
            if left <= 0:
                return
            try:
                name, value = self.mqttc.commands.get(timeout=left)
            except queue.Empty:
                return
            if self._command(name, value):
                return

    def _command(self, name, value):
        """Returns True when the next cycle should start now."""
        self.log.info("Command from Home Assistant: %s %s", name, value)
        if name == "read_now":
            return True
        if name == "find_display" and self.relocator is not None:
            self.relocator.request()
            return True
        if name == "new_meter":
            self._new_meter()
            return True
        if name == "pause":
            # Ends by itself: nobody has to remember to switch it back.
            self.paused_until = self.wall() + 900.0 if value.upper() == "ON" else None
            self.publish_diagnostics()
            return self.paused_until is None
        self.log.warning("Unknown command %s", name)
        return False

    def _new_meter(self):
        """Forget the total; the next readings that agree become the baseline.
        Whether it really is another meter is decided then: a wrong tap must
        not put the whole reading into HA's statistics as new use."""
        if self.swap is None and self.gate.last_l is not None:
            self.swap = {"litres": self.gate.last_l, "ts": self.gate.last_ts,
                         "at": datetime.fromtimestamp(self.wall(), timezone.utc).isoformat(timespec="seconds")}
        self.gate = ReadingGate.from_config(self.cfg)
        self.stale.last_fresh_ts = None
        self.mqttc.set_available(False)
        self.leak.reset()
        replace_state(self.cfg.state_path, self._undecided_state())
        self.log.warning("New meter: the old total is forgotten (state.json.bak.* keeps it)")

    def _undecided_state(self):
        return {"total": None, "ts": None, "meter_type": self.cfg.meter_type, "dial_histories": {},
                **({"meter_since": self.meter_since} if self.meter_since else {}),
                **({"swap": self.swap} if self.swap else {})}

    def _meter_decided(self, result):
        """After "New meter installed": the first confirmed reading tells whether
        the meter is another one. Returns False when that reading must wait one
        cycle, because HA has to know `last_reset` before it sees the value."""
        litres, ts = result.get("litres"), result.get("ts")
        if self.swap is None or litres is None or result.get("reason") not in ("ok", "implausible"):
            return True
        if not self.gate.preview(litres, ts).accepted:
            return True
        old = self.swap
        room = self.gate._bound(self.gate.max_flow_lpm, ts - (old["ts"] if old["ts"] is not None else ts))
        if not is_another_meter(litres, old["litres"], room):
            self.log.warning("It is still the same meter (%+d L); only the total was corrected",
                             litres - old["litres"])
            self.swap = None
            return True
        self.log.warning("Another meter: %.3f m³, was %.3f m³", litres / 1000.0, old["litres"] / 1000.0)
        self.meter_since = self.mqttc.meter_since = old["at"]
        self.mqttc.discovery()
        self.swap = None            # last: an error before this asks again next cycle
        try:
            save_json(self.cfg.state_path, self._undecided_state())
        except OSError as e:
            self.log.warning("Saving %s failed: %s", self.cfg.state_path, e)
        return False

    def _make_relocator(self):
        path = os.path.expanduser(self.cfg.align.reference_path)
        golden = cv2.imread(path)
        if golden is None or (golden.shape[1], golden.shape[0]) != tuple(self.layout.frame):
            self.log.error("Self-alignment off: %s doesn't fit layout.json", path)
            return None
        return Relocator(Locator(golden, self.layout), self.aligner, self.layout,
                         self.cfg.pose_dir, path, self.log, clock=self.clock,
                         on_change=self._alignment_changed)

    def _alignment_changed(self, state, detail):
        # The message is retained, so a listener needs its time to tell news
        # from a replay after a reconnect.
        at = datetime.fromtimestamp(self.wall(), timezone.utc).isoformat(timespec="seconds")
        self.mqttc.publish_state(f"{self.cfg.mqtt_main_topic}/alignment",
                                 json.dumps({"state": state, "detail": detail, "at": at}))

    def _follow_camera(self, result, dec):
        """Self-alignment must never cost a reading: its errors end here."""
        try:
            pose = self.relocator.after_cycle(result, self.gate, dec)
            self.align_errors = 0
        except Exception:
            self.align_errors += 1
            self.log.exception("Self-alignment failed (%d)", self.align_errors)
            if self.align_errors >= self.MAX_ERRORS:
                self.log.error("Self-alignment off until the next start")
                self.relocator = None
            return
        if pose is not None and self.phase is not None and result.get("t_frame") is not None:
            self.phase.observe(result["t_frame"], numeric=True)

    def interval(self):
        """Seconds between cycles right now."""
        cfg = self.cfg
        if cfg.by_use:
            pause = self.leak.pause_min()
            idle = pause is not None and pause * 60.0 >= cfg.active_for_sec
            mode, seconds = ("idle", cfg.idle_interval_sec) if idle else ("water runs", cfg.interval_sec)
            if mode != self._mode:
                self.log.info("Sampling mode -> %s (interval=%gs)", mode, seconds)
                self._mode = mode
            return seconds
        quiet = cfg.quiet_hours_enabled and _in_window_local(
            datetime.fromtimestamp(self.wall()), cfg.quiet_start, cfg.quiet_end)
        mode, seconds = ("quiet", cfg.quiet_interval_sec) if quiet else ("normal", cfg.interval_sec)
        if mode != self._mode:
            self.log.info(f"Sampling mode -> {mode} (interval={seconds}s)")
            self._mode = mode
        return seconds

    def _follow_clock(self):
        offset = self.wall() - self.clock()
        jump = offset - self._clock_offset
        self._clock_offset = offset
        if abs(jump) > 2.0:
            self.log.warning("The system clock jumped by %+.0f s; adjusting", jump)
            self.gate.shift_time(jump)
            self.leak.shift_time(jump)
            if self.stale.last_fresh_ts is not None:
                self.stale.last_fresh_ts += jump

    def step(self):
        """Run one cycle. Returns the seconds to wait before the next one.

        One failing cycle is logged and skipped. Many in a row are a lasting
        fault: raise, so launchd restarts a clean process and the failure shows
        as "offline" instead of hiding behind the last total.
        """
        started = self.clock()
        interval = self.interval()
        try:
            self._follow_clock()
            self.mqttc.ensure_connection()
            if self.paused_until is not None:
                if self.wall() < self.paused_until:
                    return min(30.0, self.paused_until - self.wall())
                self.log.info("Pause for aiming is over")
                self.paused_until = None
            result = run_digital_cycle(self.cfg, self.ocr, self.aligner, self.session, None,
                                       self.log, on_attempt=self._overlay, gate=self.gate,
                                       phase=self.phase, corpus=self.corpus, stats=self.stats,
                                       health=self.health, layout=self.layout, clock=self.clock, wall=self.wall,
                                       sleep=self.sleep)
            dec = None
            if self._meter_decided(result):
                dec = handle_digital_result(self.cfg, self.mqttc, self.gate, self.stale, result, self.log,
                                            now=self.wall(), corpus=self.corpus,
                                            meter_since=self.meter_since)
            if dec is not None and dec.accepted:
                for name, on in self.leak.reading(dec.litres, self.gate.last_ts,
                                                  corrected=dec.corrected,
                                                  burst=self.gate.burst_lpm is not None).items():
                    self.log.log(logging.WARNING if on else logging.INFO, "Leak rule %s -> %s (%s)",
                                 name, "ON" if on else "off", self.leak.as_json())
            self._count_cycle(result, dec)
            self.publish_diagnostics(result, dec)
            if self.relocator is not None:
                self._follow_camera(result, dec)
            self.errors = 0
        except Exception:
            self.errors += 1
            self.log.exception("Cycle failed (%d in a row)", self.errors)
            self.mqttc.set_available(not self.stale.is_stale(self.wall()))
            self.outcomes.append((False, False))
            self.failing += 1
            try:
                self.publish_diagnostics({"reason": "error"})
            except Exception:
                self.log.exception("Diagnostics failed too")
            if self.errors >= self.MAX_ERRORS:
                self.log.error("Giving up after %d failed cycles; launchd restarts the service",
                               self.errors)
                raise
            return self.cfg.retry_backoff_sec
        return self._wait(started, interval)

    def _wait(self, started, interval):
        # A reading that waits for confirmation is worth the fast interval,
        # also during quiet hours. After an overrun leave a short pause: two
        # cycles back to back would photograph the same display twice.
        if self.gate.pending or (self.relocator is not None and self.relocator.eager):
            interval = min(interval, self.cfg.interval_sec)
        now = self.clock()
        next_start = max(started + interval, now + min(10.0, interval / 2.0))
        if self.phase is not None:
            aligned = self.phase.next_start(next_start) if self.phase.confident() else None
            next_start = aligned if aligned is not None else self.phase.explore_start(next_start)
        return max(0.0, next_start - now)

    def _overlay_due(self, state):
        """The overlay is for eyes: worth sending when something changed."""
        now = self.clock()
        key = (state.get("reason"), state.get("litres"))
        idle = self.cfg.overlay_idle_interval_sec
        due = (idle <= 0 or key != self._overlay_key or state.get("reason") != "ok"
               or self._overlay_at is None or now - self._overlay_at >= idle)
        if due:
            self._overlay_key, self._overlay_at = key, now
        return due

    def _overlay(self, state):
        """Per-attempt callback: draw, save and publish the debug overlay."""
        cfg = self.cfg
        sub_img = state.get("frame")
        if sub_img is None or not (cfg.save_debug_overlays or cfg.overlay_publish_mqtt):
            return
        if not self._overlay_due(state):
            return
        out_path = None
        if cfg.save_debug_overlays:
            ensure_dir(cfg.debug_dir)
            name = ("overlay_latest.jpg" if cfg.debug_keep_latest_only
                    else f"overlay_{int(self.wall())}.jpg")
            out_path = os.path.join(cfg.debug_dir, name)
        Hi, Wi = sub_img.shape[:2]

        def _abs(roi):
            return norm_to_abs(roi, Wi, Hi) if roi else None

        # Per-digit ROI lists translated to absolute pixel rects for the
        # overlay. Each is optional — empty list → None.
        def _abs_list(rois):
            return [norm_to_abs(r, Wi, Hi) for r in rois] if rois else None

        split = bool(cfg.digital_total_int_roi) and bool(cfg.digital_total_frac_roi)
        ov_img = draw_overlays_digital(
            sub_img, _abs(cfg.digital_total_roi), _abs(cfg.digital_flow_roi),
            state.get("raw_total"), state.get("raw_flow"),
            state.get("total"), state.get("flow_m3h"),
            state.get("aligned_ok", False), cfg,
            reason=state.get("reason"),
            out_path=out_path, log=self.log,
            total_int_roi_abs=_abs(cfg.digital_total_int_roi) if split else None,
            total_frac_roi_abs=_abs(cfg.digital_total_frac_roi) if split else None,
            raw_total_int_str=state.get("raw_total_int"),
            raw_total_frac_str=state.get("raw_total_frac"),
            total_int_digits_abs=_abs_list(cfg.digital_total_int_digits),
            total_frac_digits_abs=_abs_list(cfg.digital_total_frac_digits),
            flow_digits_abs=_abs_list(cfg.digital_flow_digits),
            total_int_digits_chars=state.get("total_int_digits_list"),
            total_frac_digits_chars=state.get("total_frac_digits_list"),
            flow_digits_chars=state.get("flow_digits_list"),
        )
        if cfg.overlay_publish_mqtt:
            topic = cfg.overlay_camera_topic or f"{cfg.mqtt_main_topic}/debug/overlay"
            ok, buf = cv2.imencode(".jpg", ov_img,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.overlay_jpeg_quality)])
            if ok:
                self.mqttc.publish(topic, buf.tobytes(), retain=True)
