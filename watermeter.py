
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Water meter reader (Mac) with reference-image alignment.
See README for details.
"""
import os, re, sys, time, json, math, signal, subprocess, logging, argparse, difflib
import faulthandler, fcntl, threading
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from datetime import datetime
import requests
import yaml
import cv2
import numpy as np
import paho.mqtt.client as mqtt

try:
    from _build_info import VERSION     # written by install.sh, git commit of the build
except ImportError:
    VERSION = "dev"

_DEFAULT_DIGITAL_TOTAL_REGEX = r"^\d{6}\.?\d{3}$"
_DEFAULT_DIGITAL_FLOW_REGEX = r"^\d{2,5}\.?\d{3}$"

def load_yaml(path): return yaml.safe_load(open(path,"r"))
def save_json(path, obj):
    """Replace `path` atomically and keep the previous file as `<path>.prev`.

    The data is on disk before the rename. Without the explicit close and
    fsync a full disk lost the write silently and the rename then installed an
    empty state file; the next start had no total and took any first reading.
    """
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=2))
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        prev = path + ".prev"
        try:
            if os.path.exists(prev):
                os.unlink(prev)
            os.link(path, prev)
        except OSError:
            pass            # the copy is a bonus; never block the save
    os.replace(tmp, path)
def setup_logging(path, max_bytes, backup_count):
    """Log to a size-rotated file at INFO level; returns the handler."""
    import logging.handlers
    h = logging.handlers.RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    root.setLevel(logging.INFO)
    return h


def load_state(path, log, now=None):
    """Load state.json defensively; always returns a dict with the four keys.

    An unreadable file falls back to `<path>.prev`. A timestamp in the future
    (clock set back, or wrong at boot) is clamped to now: the gate allows a
    step in proportion to the time since the last reading, so a future one
    blocked every reading until the clock caught up.
    """
    out = {"total": None, "ts": None, "meter_type": None, "dial_histories": {}}
    raw = read_json(path, None)
    if not isinstance(raw, dict):
        if os.path.exists(path):
            log.warning("%s is unreadable; trying the previous copy", path)
        raw = read_json(path + ".prev", None)
        if not isinstance(raw, dict):
            return out
        log.warning("Using the saved total from %s.prev", path)
    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    total = raw.get("total")
    if total is not None:
        if _num(total) and total >= 0:
            out["total"] = total
            ts = raw.get("ts")
            out["ts"] = ts if _num(ts) else None
        else:
            log.warning("state.json total=%r invalid; ignoring saved total and ts", total)
    else:
        ts = raw.get("ts")
        out["ts"] = ts if _num(ts) else None
    now = time.time() if now is None else now
    if out["ts"] is not None and out["ts"] > now + 5.0:
        log.warning("state.json timestamp is %.0f s in the future; using the current time",
                    out["ts"] - now)
        out["ts"] = now
    out["meter_type"] = raw.get("meter_type")
    dh = raw.get("dial_histories")
    out["dial_histories"] = dh if isinstance(dh, dict) else {}
    return out


def flow_tracked(cfg) -> bool:
    return bool(cfg.digital_flow_roi) or bool(cfg.digital_flow_digits)


def read_json(path,default=None):
    try: return json.load(open(path,"r"))
    except (OSError, ValueError): return default
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def norm_to_abs(box,W,H):
    x,y,w,h=box; return (int(x*W),int(y*H),int(w*W),int(h*H))
def clip01(v): return max(0.0, min(1.0, v))

def circular_blend(a, b, alpha, period=10.0):
    """Weighted blend of two values on a circular scale [0, period).

    Avoids the failure mode of a linear blend across the wrap boundary
    (e.g. linear 0.7*9.9 + 0.3*0.1 = 6.96, circular ≈ 9.96).
    alpha is the weight of `a`; (1-alpha) is the weight of `b`.
    """
    ta = 2.0 * math.pi * (a % period) / period
    tb = 2.0 * math.pi * (b % period) / period
    x = alpha * math.cos(ta) + (1.0 - alpha) * math.cos(tb)
    y = alpha * math.sin(ta) + (1.0 - alpha) * math.sin(tb)
    theta = math.atan2(y, x)
    return (theta * period / (2.0 * math.pi)) % period

def circular_dist(a, b, period=10.0):
    """Shortest distance on a circular scale [0, period)."""
    d = abs(a - b) % period
    return min(d, period - d)

@dataclass
class DialConfig:
    name: str; roi: List[float]; factor: float
    rotation: str="cw"; zero_angle_deg: float=-90.0
    # Runtime adjustments (not from config)
    adjusted_roi: Optional[List[float]]=None
    center_offset: Tuple[float, float]=(0.0, 0.0)
    avg_confidence: float=0.0
    reading_history: List[float]=field(default_factory=list)

@dataclass
class AlignConfig:
    enabled: bool=True
    reference_path: str=os.path.expanduser("~/watermeter/reference.jpg")
    use_mask: bool=True
    anchor_rois: List[List[float]]=field(default_factory=lambda:[
        [0.18,0.00,0.64,0.28],
        [0.05,0.28,0.30,0.22],
        [0.70,0.24,0.25,0.25],
    ])
    nfeatures:int=1200; ratio_test:float=0.75; min_matches:int=40
    ransac_thresh_px: float=3.0; max_scale_change: float=0.08; max_rotation_deg: float=15.0
    warp_mode:str="similarity"; write_debug_aligned: bool=True
    # Quality gate on the RANSAC fit. Good frames (2026-11-04): >= 91 inliers,
    # inlier ratio >= 0.83, shift <= 1.1 px.
    min_inliers:int=25; min_inlier_ratio:float=0.5; max_translation_frac:float=0.10

@dataclass
class Config:
    esp32_base_url:str
    # "ai_on_the_edge": GET <base>/capture_with_flashlight (the firmware handles the LED).
    # "esphome": POST the flash light on via ESPHome's web_server REST API, wait for the
    # sensor's auto-exposure to settle, GET the esp32_camera_web_server snapshot, flash off.
    esp32_capture_mode:str="ai_on_the_edge"
    esp32_snapshot_url:str=""
    # No brightness param: the board applies its "Flash brightness" number on every turn-on.
    esp32_flash_on_path:str="/light/Flash/turn_on?r=255&g=255&b=255"
    esp32_flash_off_path:str="/light/Flash/turn_off"
    esp32_flash_settle_sec:float=1.0
    # esp32_camera_web_server can answer the first snapshot with a frame buffered
    # before the flash came on (dark, returned in <0.1 s); throw this many away.
    esp32_discard_frames:int=1
    esp32_connect_timeout_sec:float=2.0   # image_timeout is the read timeout
    # A lit frame has a mean grey level around 85, an unlit one 10-27. Frames
    # below this are "dark_frame" and never reach alignment. 0 disables.
    esp32_min_brightness:float=0.0
    interval_sec:int=10; retry_backoff_sec:int=5
    image_path:str="/tmp/water_raw.jpg"; image_timeout:float=8.0
    max_image_bytes:int=2_000_000
    save_debug_overlays:bool=True; debug_dir:str=os.path.expanduser("~/watermeter/debug")
    digits_count:int=6; digits_window:List[float]=field(default_factory=lambda:[0.2078,0.0104,0.5984,0.1917])
    per_digit_inset:float=0.10; rolling_threshold_up:float=0.92; rolling_threshold_down:float=0.08
    state_path:str=os.path.expanduser("~/watermeter/state.json")
    monotonic_epsilon:float=0.0005; big_jump_guard:float=2.0
    big_jump_rate_per_day:float=1.0; big_jump_elapsed_cap_days:float=7.0
    # Digital acceptance policy (ReadingGate); supersedes big_jump_* for digital.
    # Sized 2026-11-04: observed p99.9 23.3 L/min; service pipe <= 20 mm with a
    # pressure-reducing valve (~56 L/min at 3 m/s); DN20 Q3 2.5 meter Q4 ~52 L/min.
    max_flow_lpm:float=40.0; confirm_above_lpm:float=25.0
    immediate_dt_cap_sec:float=75.0; flow_slack_l:int=1
    confirm_min_gap_sec:float=15.0; candidate_ttl_sec:float=600.0
    rebaseline_count:int=3; rebaseline_min_span_sec:float=60.0
    burst_max_lpm:float=120.0        # steady climbs up to this are a pipe burst, not a misread
    mqtt_host:str="127.0.0.1"; mqtt_port:int=1883
    mqtt_username:Optional[str]=None; mqtt_password:Optional[str]=None
    mqtt_main_topic:str="home/watermeter"; mqtt_client_id:str="water-ocr-mac"
    ha_discovery_prefix:str="homeassistant"
    mqtt_availability_topic:str=""   # "" -> <mqtt_main_topic>/status
    mqtt_stale_after_sec:float=600.0  # 0 disables staleness -> offline
    dials:List[DialConfig]=field(default_factory=list)
    ocr_bin:str=os.path.expanduser("~/watermeter/bin/ocr")
    log_path:str=os.path.expanduser("~/watermeter/watermeter.log")
    log_max_bytes:int=10_000_000
    log_backup_count:int=5
    align:AlignConfig=field(default_factory=AlignConfig)
    overlay_font_scale: float = 1.0
    overlay_font_thickness: int = 2
    overlay_outline_thickness: int = 4
    overlay_line_thickness: int = 2
    debug_keep_latest_only: bool = True
    overlay_publish_mqtt: bool = True
    overlay_camera_topic: str = ""
    overlay_camera_name: str = "Water Meter Overlay"
    overlay_camera_unique_id: str = "water_overlay_macocr"
    overlay_jpeg_quality: int = 85
    # The overlay is written / published when the total or the status changes,
    # on every failed attempt, and otherwise this often. 0 = every attempt.
    overlay_idle_interval_sec: float = 600.0
    quiet_hours_enabled: bool = False
    quiet_start: str = "00:00"
    quiet_end: str = "07:00"
    quiet_interval_sec: int = 60
    # Auto-centering options
    auto_center_dials: bool = True
    center_smoothing_alpha: float = 0.3  # EMA smoothing for center adjustments
    min_confidence_threshold: float = 0.4  # Warn if confidence drops below this
    # Digital (LCD) meter options
    meter_type: str = "mechanical"
    digital_total_roi: List[float] = field(default_factory=list)
    # Optional split-ROI mode for LCDs whose fractional digits are a different
    # size from the integer digits (Apple Vision tends to drop the smaller
    # ones). When BOTH _int and _frac are set, the pipeline OCRs them
    # separately and concatenates with a "." before parsing. When both are
    # empty, the pipeline falls back to single-ROI mode using digital_total_roi.
    digital_total_int_roi: List[float] = field(default_factory=list)
    digital_total_frac_roi: List[float] = field(default_factory=list)
    digital_flow_roi: List[float] = field(default_factory=list)
    digital_total_regex: "re.Pattern" = field(
        default_factory=lambda: re.compile(_DEFAULT_DIGITAL_TOTAL_REGEX)
    )
    digital_flow_regex: "re.Pattern" = field(
        default_factory=lambda: re.compile(_DEFAULT_DIGITAL_FLOW_REGEX)
    )
    digital_max_retries: int = 2
    digital_retry_delay_sec: float = 5.5
    digital_min_digits: int = 6
    # Optional OCR preprocessing. "clahe" applies Contrast Limited Adaptive
    # Histogram Equalization to the captured frame before Vision OCR runs —
    # useful for low-contrast 7-segment LCDs where thin glyphs (e.g. a "1"
    # rendered as two right segments) get dropped by the recognizer.
    # "none" (default) skips preprocessing entirely.
    digital_ocr_preprocess: str = "none"
    # Optional per-digit OCR mode for the digital pipeline. When a digit_count
    # is non-zero, the corresponding region's base ROI is subdivided into
    # that many equal-width sub-ROIs and each digit is recognized
    # independently via the Swift digit-mode helper, then concatenated. More
    # robust than line OCR for LCDs where line recognition is unreliable
    # (rotation ambiguity on small glyphs, narrow "1"s dropped as noise,
    # etc.) — at the cost of N extra subprocess calls per region per attempt.
    # 0 (default) means use line OCR for that region (original behaviour).
    digital_total_int_digit_count: int = 0
    digital_total_frac_digit_count: int = 0
    digital_flow_digit_count: int = 0
    digital_per_digit_inset: float = 0.10
    # Per-digit ROI lists — an alternative to digit_count-based subdivision.
    # When a *_digits list is non-empty, the pipeline OCRs each ROI
    # independently and concatenates, bypassing auto-detect and equal
    # subdivision entirely. Use when digits aren't evenly spaced in the
    # base ROI (e.g. "118" where the leading "1" is far-left and the "8"
    # is tight against the right margin) and the single-ROI approach
    # can't express the required per-digit padding.
    digital_total_int_digits: List[List[float]] = field(default_factory=list)
    digital_total_frac_digits: List[List[float]] = field(default_factory=list)
    digital_flow_digits: List[List[float]] = field(default_factory=list)
    # When True (default) per-digit mode tries to auto-detect each digit's
    # bounding box via vertical projection before falling back to equal
    # subdivision. This self-corrects minor calibration offsets in the
    # outer ROI. Set False to always use equal subdivision — useful when
    # projection is confused by a busy background.
    digital_per_digit_auto_detect: bool = True
    # Per-digit OCR upscale factor. 1 (default) keeps the sub-ROI at native
    # resolution. Values > 1 upscale each sub-ROI with INTER_CUBIC before
    # OCR — helps when Apple Vision's text detector ignores tight
    # single-character crops of small 7-segment glyphs because they're
    # below its minimum-feature-size threshold. Typical useful range: 2–4.
    digital_ocr_upscale_factor: int = 1
    # Debug: save every per-digit OCR input crop to
    # `{debug_dir}/ocr_crops/{region}_a{attempt}_d{idx}.jpg` and log the
    # call's sub-ROI + raw result at INFO level. Off by default — turn on
    # when diagnosing why per-digit OCR is returning empty.
    digital_save_ocr_crops: bool = False
    # Capture inside the LCD numeric view (see ViewPhase). Measured cycle:
    # numeric 11.0 s, diag B 3.9 s, diag A 5.0 s, period 20.0 s.
    # No new attempt starts once a cycle has run this long (slow HTTP / OCR).
    digital_cycle_budget_sec: float = 45.0
    # Photograph a changed total twice; the LCD can be caught between digits.
    digital_verify_changes: bool = True
    # Raw frames of failed / rejected / corrected readings (FrameCorpus). 0 disables.
    corpus_dir: str = os.path.expanduser("~/watermeter/corpus")
    corpus_max_frames: int = 300
    view_sync_enabled: bool = False
    view_period_sec: float = 20.0
    view_numeric_dwell_sec: float = 11.0
    view_margin_sec: float = 1.0
    view_capture_lead_sec: float = 1.5
    view_dwells_sec: Optional[List[float]] = None
    view_drift_per_sec: float = 0.0003
    view_drift_decay_observations: int = 180
    view_observation_slack_sec: float = 0.25

def load_config(path)->Config:
    """Load + validate config.yaml. Raises ConfigError listing every problem.

    Validation runs in two passes: the raw YAML (unknown keys, types, enums,
    ranges, ROI shapes, regexes) before anything is built, then the built
    Config (mode-specific requirements, digit counts vs the parser, view sync).
    """
    raw = load_yaml(path)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(path, ["top level must be a mapping of sections"])
    problems = _validate_raw(raw)
    if problems:
        raise ConfigError(path, problems)
    raw = _normalize_sections(raw, _CONFIG_SCHEMA)
    try:
        cfg = _build_config(raw)
    except (TypeError, ValueError, re.error) as e:
        raise ConfigError(path, [f"could not build config: {e}"]) from e
    problems = _validate_built(cfg)
    if problems:
        raise ConfigError(path, problems)
    return cfg


def _build_config(raw)->Config:
    dials=[DialConfig(**d) for d in raw.get("rois",{}).get("dials",[])]
    al=raw.get("alignment",{})
    align=AlignConfig(
        enabled=al.get("enabled",True),
        reference_path=os.path.expanduser(al.get("reference_path","~/watermeter/reference.jpg")),
        use_mask=al.get("use_mask",True),
        anchor_rois=al.get("anchor_rois",AlignConfig().anchor_rois),
        nfeatures=al.get("nfeatures",1200), ratio_test=al.get("ratio_test",0.75),
        min_matches=al.get("min_matches",40), ransac_thresh_px=al.get("ransac_thresh_px",3.0),
        max_scale_change=al.get("max_scale_change",0.08), max_rotation_deg=al.get("max_rotation_deg",15.0),
        warp_mode=al.get("warp_mode","similarity"), write_debug_aligned=al.get("write_debug_aligned",True),
        min_inliers=int(al.get("min_inliers",25)), min_inlier_ratio=float(al.get("min_inlier_ratio",0.5)),
        max_translation_frac=float(al.get("max_translation_frac",0.10)),
    )
    ov = raw.get("overlay", {})
    topic_default = raw.get("mqtt", {}).get("topic", "home/watermeter")
    qh = raw.get("processing", {}).get("quiet_hours", {})
    ac = raw.get("auto_centering", {})
    meter = raw.get("meter", {})
    dig = raw.get("digital", {})
    dig_rois = raw.get("rois", {}).get("digital", {}) or {}
    pp = raw.get("postproc", {}) or {}
    vs = dig.get("view_sync", {}) or {}
    return Config(
        esp32_base_url=raw.get("esp32",{}).get("base_url","http://192.168.101.190"),
        esp32_capture_mode=str(raw.get("esp32",{}).get("capture_mode","ai_on_the_edge")).lower(),
        esp32_snapshot_url=raw.get("esp32",{}).get("snapshot_url",""),
        esp32_flash_on_path=raw.get("esp32",{}).get("flash_on_path","/light/Flash/turn_on?r=255&g=255&b=255"),
        esp32_flash_off_path=raw.get("esp32",{}).get("flash_off_path","/light/Flash/turn_off"),
        esp32_flash_settle_sec=float(raw.get("esp32",{}).get("flash_settle_sec",1.0)),
        esp32_discard_frames=int(raw.get("esp32",{}).get("discard_frames",1)),
        esp32_connect_timeout_sec=float(raw.get("esp32",{}).get("connect_timeout_sec",2.0)),
        esp32_min_brightness=float(raw.get("esp32",{}).get("min_brightness",0.0)),
        interval_sec=raw.get("processing",{}).get("interval_sec",10),
        retry_backoff_sec=raw.get("processing",{}).get("retry_backoff_sec",5),
        image_path=raw.get("processing",{}).get("image_path","/tmp/water_raw.jpg"),
        image_timeout=raw.get("processing",{}).get("image_timeout",8.0),
        max_image_bytes=int(raw.get("processing",{}).get("max_image_bytes",2_000_000)),
        save_debug_overlays=raw.get("processing",{}).get("save_debug_overlays",True),
        debug_dir=os.path.expanduser(raw.get("processing",{}).get("debug_dir","~/watermeter/debug")),
        digits_count=raw.get("digits",{}).get("count",6),
        digits_window=raw.get("rois",{}).get("digits",[0.2078,0.0104,0.5984,0.1917]),
        per_digit_inset=raw.get("digits",{}).get("per_digit_inset",0.10),
        rolling_threshold_up=raw.get("digits",{}).get("rolling_threshold_up",0.92),
        rolling_threshold_down=raw.get("digits",{}).get("rolling_threshold_down",0.08),
        state_path=os.path.expanduser(raw.get("paths",{}).get("state_path","~/watermeter/state.json")),
        monotonic_epsilon=raw.get("postproc",{}).get("monotonic_epsilon",0.0005),
        big_jump_guard=raw.get("postproc",{}).get("big_jump_guard",2.0),
        big_jump_rate_per_day=raw.get("postproc",{}).get("big_jump_rate_per_day",1.0),
        big_jump_elapsed_cap_days=raw.get("postproc",{}).get("big_jump_elapsed_cap_days",7.0),
        max_flow_lpm=float(pp.get("max_flow_lpm",40.0)),
        confirm_above_lpm=float(pp.get("confirm_above_lpm",25.0)),
        immediate_dt_cap_sec=float(pp.get("immediate_dt_cap_sec",75.0)),
        flow_slack_l=int(pp.get("flow_slack_l",1)),
        confirm_min_gap_sec=float(pp.get("confirm_min_gap_sec",15.0)),
        candidate_ttl_sec=float(pp.get("candidate_ttl_sec",600.0)),
        rebaseline_count=int(pp.get("rebaseline_count",3)),
        rebaseline_min_span_sec=float(pp.get("rebaseline_min_span_sec",60.0)),
        burst_max_lpm=float(pp.get("burst_max_lpm",120.0)),
        mqtt_host=raw.get("mqtt",{}).get("host","127.0.0.1"),
        mqtt_port=raw.get("mqtt",{}).get("port",1883),
        mqtt_username=raw.get("mqtt",{}).get("username",None),
        mqtt_password=raw.get("mqtt",{}).get("password",None),
        mqtt_main_topic=raw.get("mqtt",{}).get("topic","home/watermeter"),
        mqtt_client_id=raw.get("mqtt",{}).get("client_id","water-ocr-mac"),
        ha_discovery_prefix=raw.get("mqtt",{}).get("ha_discovery_prefix","homeassistant"),
        mqtt_availability_topic=str(raw.get("mqtt",{}).get("availability_topic","") or ""),
        mqtt_stale_after_sec=float(raw.get("mqtt",{}).get("stale_after_sec",600.0)),
        dials=dials,
        ocr_bin=os.path.expanduser(raw.get("paths",{}).get("ocr_bin","~/watermeter/bin/ocr")),
        log_path=os.path.expanduser(raw.get("paths",{}).get("log_path","~/watermeter/watermeter.log")),
        log_max_bytes=int(raw.get("paths",{}).get("log_max_bytes",10_000_000)),
        log_backup_count=int(raw.get("paths",{}).get("log_backup_count",5)),
        align=align,
        overlay_font_scale = ov.get("font_scale", 1.0),
        overlay_font_thickness = ov.get("font_thickness", 2),
        overlay_outline_thickness = ov.get("outline_thickness", 4),
        overlay_line_thickness = ov.get("line_thickness", 2),
        debug_keep_latest_only = raw.get("processing", {}).get("debug_keep_latest_only", True),
        overlay_publish_mqtt = ov.get("publish_mqtt", True),
        overlay_camera_topic = ov.get("camera_topic", f"{topic_default}/debug/overlay"),
        overlay_camera_name = ov.get("camera_name", "Water Meter Overlay"),
        overlay_camera_unique_id = ov.get("camera_unique_id", "water_overlay_macocr"),
        overlay_jpeg_quality = ov.get("jpeg_quality", 85),
        overlay_idle_interval_sec = float(ov.get("idle_interval_sec", 600.0)),
        quiet_hours_enabled = qh.get("enabled", False),
        quiet_start         = qh.get("start",  "00:00"),
        quiet_end           = qh.get("end",    "07:00"),
        quiet_interval_sec  = qh.get("interval_sec", 60),
        auto_center_dials = ac.get("enabled", True),
        center_smoothing_alpha = ac.get("smoothing_alpha", 0.3),
        min_confidence_threshold = ac.get("min_confidence_threshold", 0.4),
        meter_type = str(meter.get("type", "mechanical")).lower(),
        digital_total_roi = list(dig_rois.get("total", []) or []),
        digital_total_int_roi = list(dig_rois.get("total_int", []) or []),
        digital_total_frac_roi = list(dig_rois.get("total_frac", []) or []),
        digital_flow_roi = list(dig_rois.get("flow", []) or []),
        digital_total_regex = re.compile(dig.get("total_regex", _DEFAULT_DIGITAL_TOTAL_REGEX)),
        digital_flow_regex = re.compile(dig.get("flow_regex", _DEFAULT_DIGITAL_FLOW_REGEX)),
        digital_max_retries = int(dig.get("max_retries", 2)),
        digital_retry_delay_sec = float(dig.get("retry_delay_sec", 5.5)),
        digital_min_digits = int(dig.get("min_digits", 6)),
        digital_ocr_preprocess = str(dig.get("ocr_preprocess", "none")).lower(),
        digital_total_int_digit_count = int(dig.get("total_int_digit_count", 0)),
        digital_total_frac_digit_count = int(dig.get("total_frac_digit_count", 0)),
        digital_flow_digit_count = int(dig.get("flow_digit_count", 0)),
        digital_per_digit_inset = float(dig.get("per_digit_inset", 0.10)),
        digital_per_digit_auto_detect = bool(dig.get("per_digit_auto_detect", True)),
        digital_ocr_upscale_factor = int(dig.get("ocr_upscale_factor", 1)),
        digital_save_ocr_crops = bool(dig.get("save_ocr_crops", False)),
        digital_cycle_budget_sec = float(dig.get("cycle_budget_sec", 45.0)),
        digital_verify_changes = bool(dig.get("verify_changes", True)),
        corpus_dir = os.path.expanduser(raw.get("processing", {}).get("corpus_dir", "~/watermeter/corpus") or ""),
        corpus_max_frames = int(raw.get("processing", {}).get("corpus_max_frames", 300)),
        view_sync_enabled = bool(vs.get("enabled", False)),
        view_period_sec = float(vs.get("period_sec", 20.0)),
        view_numeric_dwell_sec = float(vs.get("numeric_dwell_sec", 11.0)),
        view_margin_sec = float(vs.get("margin_sec", 1.0)),
        view_capture_lead_sec = float(vs.get("capture_lead_sec", 1.5)),
        view_dwells_sec = vs.get("view_dwells_sec"),
        view_drift_per_sec = float(vs.get("drift_per_sec", 0.0003)),
        view_drift_decay_observations = int(vs.get("drift_decay_observations", 180)),
        view_observation_slack_sec = float(vs.get("observation_slack_sec", 0.25)),
        digital_total_int_digits = [list(r) for r in (dig_rois.get("total_int_digits") or [])],
        digital_total_frac_digits = [list(r) for r in (dig_rois.get("total_frac_digits") or [])],
        digital_flow_digits = [list(r) for r in (dig_rois.get("flow_digits") or [])],
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class ConfigError(ValueError):
    """config.yaml is unusable. `problems` lists every `dotted.key: message`."""

    def __init__(self, path, problems):
        self.path = str(path)
        self.problems = list(problems)
        n = len(self.problems)
        super().__init__(
            f"{self.path}: invalid config ({n} problem{'s' if n != 1 else ''}):\n"
            + "\n".join(f"  - {p}" for p in self.problems))


# Every key load_config reads. A dict value is a nested section; None is a
# leaf. Anything else in the YAML is a typo that would silently be a default.
_CONFIG_SCHEMA = {
    "esp32": dict.fromkeys(["base_url", "capture_mode", "snapshot_url", "flash_on_path",
                            "flash_off_path", "flash_settle_sec", "discard_frames",
                            "connect_timeout_sec", "min_brightness"]),
    "meter": dict.fromkeys(["type"]),
    "processing": {
        **dict.fromkeys(["interval_sec", "retry_backoff_sec", "image_path", "image_timeout",
                         "max_image_bytes", "save_debug_overlays", "debug_dir",
                         "debug_keep_latest_only", "corpus_dir", "corpus_max_frames"]),
        "quiet_hours": dict.fromkeys(["enabled", "start", "end", "interval_sec"]),
    },
    "digits": dict.fromkeys(["count", "per_digit_inset", "rolling_threshold_up",
                             "rolling_threshold_down"]),
    "rois": {
        "digits": None,
        "dials": None,
        "digital": dict.fromkeys(["total", "total_int", "total_frac", "flow",
                                  "total_int_digits", "total_frac_digits", "flow_digits"]),
    },
    "postproc": dict.fromkeys(["monotonic_epsilon", "big_jump_guard", "big_jump_rate_per_day",
                               "big_jump_elapsed_cap_days", "max_flow_lpm", "confirm_above_lpm",
                               "immediate_dt_cap_sec", "flow_slack_l", "confirm_min_gap_sec",
                               "candidate_ttl_sec", "rebaseline_count", "rebaseline_min_span_sec",
                               "burst_max_lpm"]),
    "mqtt": dict.fromkeys(["host", "port", "username", "password", "topic", "client_id",
                           "ha_discovery_prefix", "availability_topic", "stale_after_sec"]),
    "paths": dict.fromkeys(["state_path", "ocr_bin", "log_path", "log_max_bytes",
                            "log_backup_count"]),
    "alignment": dict.fromkeys(["enabled", "reference_path", "use_mask", "anchor_rois",
                                "nfeatures", "ratio_test", "min_matches", "ransac_thresh_px",
                                "max_scale_change", "max_rotation_deg", "warp_mode",
                                "write_debug_aligned", "min_inliers", "min_inlier_ratio",
                                "max_translation_frac"]),
    "overlay": dict.fromkeys(["font_scale", "font_thickness", "outline_thickness",
                              "line_thickness", "publish_mqtt", "camera_topic", "camera_name",
                              "camera_unique_id", "jpeg_quality", "idle_interval_sec"]),
    "auto_centering": dict.fromkeys(["enabled", "smoothing_alpha", "min_confidence_threshold"]),
    "digital": {
        **dict.fromkeys(["total_regex", "flow_regex", "max_retries", "retry_delay_sec",
                         "min_digits", "ocr_preprocess", "total_int_digit_count",
                         "total_frac_digit_count", "flow_digit_count", "per_digit_inset",
                         "per_digit_auto_detect", "ocr_upscale_factor", "save_ocr_crops",
                         "cycle_budget_sec", "verify_changes"]),
        "view_sync": dict.fromkeys(["enabled", "period_sec", "numeric_dwell_sec", "margin_sec",
                                    "capture_lead_sec", "view_dwells_sec", "drift_per_sec",
                                    "drift_decay_observations", "observation_slack_sec"]),
    },
}
_DIAL_KEYS = ("name", "roi", "factor", "rotation", "zero_angle_deg")
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_MAX_DIGIT_CELLS = 12


def _normalize_sections(raw, schema):
    """Copy of raw where an empty YAML section (`digital:` -> None) becomes {}."""
    out = dict(raw)
    for key, sub in schema.items():
        if isinstance(sub, dict):
            if out.get(key) is None and key in out:
                out[key] = {}
            if isinstance(out.get(key), dict):
                out[key] = _normalize_sections(out[key], sub)
    return out


class _Checker:
    def __init__(self):
        self.problems = []

    def add(self, path, msg, value=None, show=True):
        self.problems.append(f"{path}: {msg}" + (f" (got {value!r})" if show else ""))

    def unknown_keys(self, mapping, schema, prefix=""):
        for key, value in mapping.items():
            path = f"{prefix}{key}"
            if key not in schema:
                close = difflib.get_close_matches(str(key), list(schema), n=1, cutoff=0.6)
                hint = f"; did you mean '{prefix}{close[0]}'?" if close else ""
                self.problems.append(f"{path}: unknown key{hint}")
                continue
            sub = schema[key]
            if isinstance(sub, dict):
                if value is None:
                    continue
                if not isinstance(value, dict):
                    self.add(path, "must be a mapping", value)
                    continue
                self.unknown_keys(value, sub, prefix=path + ".")

    def num(self, path, v, lo=None, hi=None, lo_open=False, hi_open=False, integer=False):
        if v is None:
            return
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (
                integer and not isinstance(v, int)) or not math.isfinite(v):
            self.add(path, "must be an integer" if integer else "must be a number", v)
            return
        if lo is not None and (v <= lo if lo_open else v < lo):
            self.add(path, f"must be {'>' if lo_open else '>='} {lo}", v)
        if hi is not None and (v >= hi if hi_open else v > hi):
            self.add(path, f"must be {'<' if hi_open else '<='} {hi}", v)

    def boolean(self, path, v):
        if v is not None and not isinstance(v, bool):
            self.add(path, "must be true or false", v)

    def string(self, path, v, allow_none=False):
        if v is None and allow_none:
            return
        if v is not None and not isinstance(v, str):
            self.add(path, "must be a string", v)

    def enum(self, path, v, choices):
        if v is None:
            return
        if str(v).lower() not in choices:
            self.add(path, f"must be one of {', '.join(choices)}", v)

    def roi(self, path, v):
        """[x, y, w, h] normalized to [0, 1], inside the frame. True if valid."""
        if (not isinstance(v, (list, tuple)) or len(v) != 4
                or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in v)):
            self.add(path, "must be an [x, y, w, h] list of 4 numbers", v)
            return False
        x, y, w, h = v
        if not all(0.0 <= c <= 1.0 for c in v) or w <= 0 or h <= 0:
            self.add(path, "values must be in [0, 1] with w and h > 0", list(v))
            return False
        if x + w > 1.0 + 1e-9 or y + h > 1.0 + 1e-9:
            self.add(path, "extends past the frame (x+w or y+h > 1)", list(v))
            return False
        return True

    def roi_list(self, path, v):
        if v is None:
            return
        if not isinstance(v, list):
            self.add(path, "must be a list of [x, y, w, h] ROIs", v)
            return
        for i, r in enumerate(v):
            if r is None:
                self.add(f"{path}[{i}]", "cell is empty (null); every cell needs an ROI",
                         show=False)
            else:
                self.roi(f"{path}[{i}]", r)

    def regex(self, path, v):
        if v is None:
            return
        if not isinstance(v, str):
            self.add(path, "must be a string", v)
            return
        try:
            re.compile(v)
        except re.error as e:
            self.add(path, f"is not a valid regular expression: {e}", v)


def _validate_raw(raw):
    """Pass 1: the YAML document, before any type conversion."""
    c = _Checker()
    c.unknown_keys(raw, _CONFIG_SCHEMA)
    if c.problems:
        # Wrong section types make the per-key checks below meaningless.
        return c.problems

    def sec(*keys):
        d = raw
        for k in keys:
            d = d.get(k) if isinstance(d, dict) else None
        return d if isinstance(d, dict) else {}

    e = sec("esp32")
    base = e.get("base_url")
    if base is not None and not (isinstance(base, str) and re.match(r"^https?://\S+$", base)):
        c.add("esp32.base_url", "must be an http:// or https:// URL", base)
    c.enum("esp32.capture_mode", e.get("capture_mode"), ("ai_on_the_edge", "esphome"))
    for k in ("snapshot_url", "flash_on_path", "flash_off_path"):
        c.string(f"esp32.{k}", e.get(k))
    c.num("esp32.flash_settle_sec", e.get("flash_settle_sec"), lo=0)
    c.num("esp32.discard_frames", e.get("discard_frames"), lo=0, integer=True)

    c.enum("meter.type", sec("meter").get("type"), ("mechanical", "digital"))

    p = sec("processing")
    c.num("processing.interval_sec", p.get("interval_sec"), lo=0, lo_open=True)
    c.num("processing.retry_backoff_sec", p.get("retry_backoff_sec"), lo=0)
    c.num("processing.image_timeout", p.get("image_timeout"), lo=0, lo_open=True)
    c.num("processing.max_image_bytes", p.get("max_image_bytes"), lo=1, integer=True)
    for k in ("image_path", "debug_dir"):
        c.string(f"processing.{k}", p.get(k))
    for k in ("save_debug_overlays", "debug_keep_latest_only"):
        c.boolean(f"processing.{k}", p.get(k))
    q = sec("processing", "quiet_hours")
    c.boolean("processing.quiet_hours.enabled", q.get("enabled"))
    c.num("processing.quiet_hours.interval_sec", q.get("interval_sec"), lo=0, lo_open=True)
    for k in ("start", "end"):
        v = q.get(k)
        if v is not None and not (isinstance(v, str) and _HHMM.match(v)):
            c.add(f"processing.quiet_hours.{k}",
                  'must be a quoted "HH:MM" string (unquoted YAML times parse as numbers)', v)

    d = sec("digits")
    c.num("digits.count", d.get("count"), lo=1, integer=True)
    c.num("digits.per_digit_inset", d.get("per_digit_inset"), lo=0, hi=0.5, hi_open=True)
    up, dn = d.get("rolling_threshold_up"), d.get("rolling_threshold_down")
    c.num("digits.rolling_threshold_up", up, lo=0, hi=1, lo_open=True, hi_open=True)
    c.num("digits.rolling_threshold_down", dn, lo=0, hi=1, lo_open=True, hi_open=True)
    up_v = 0.92 if up is None else up
    dn_v = 0.08 if dn is None else dn
    if (all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (up_v, dn_v))
            and dn_v >= up_v):
        c.add("digits.rolling_threshold_down", "must be below rolling_threshold_up",
              [dn_v, up_v])

    rois = sec("rois")
    if rois.get("digits") is not None:
        c.roi("rois.digits", rois.get("digits"))
    dials = rois.get("dials")
    if dials is not None:
        if not isinstance(dials, list):
            c.add("rois.dials", "must be a list of dials", dials)
        else:
            for i, dl in enumerate(dials):
                path = f"rois.dials[{i}]"
                if not isinstance(dl, dict):
                    c.add(path, "must be a mapping", dl)
                    continue
                for k in dl:
                    if k not in _DIAL_KEYS:
                        c.add(f"{path}.{k}", f"unknown key (dial keys: {', '.join(_DIAL_KEYS)})",
                              show=False)
                for k in ("name", "roi", "factor"):
                    if dl.get(k) is None:
                        c.add(f"{path}.{k}", "is required", show=False)
                c.string(f"{path}.name", dl.get("name"))
                if dl.get("roi") is not None:
                    c.roi(f"{path}.roi", dl.get("roi"))
                c.num(f"{path}.factor", dl.get("factor"), lo=0, lo_open=True)
                c.enum(f"{path}.rotation", dl.get("rotation"), ("cw", "ccw"))
                c.num(f"{path}.zero_angle_deg", dl.get("zero_angle_deg"), lo=-360, hi=360)
    dr = sec("rois", "digital")
    for k in ("total", "total_int", "total_frac", "flow"):
        v = dr.get(k)
        if v not in (None, []):
            c.roi(f"rois.digital.{k}", v)
    for k in ("total_int_digits", "total_frac_digits", "flow_digits"):
        c.roi_list(f"rois.digital.{k}", dr.get(k))

    pp = sec("postproc")
    for k in ("monotonic_epsilon", "big_jump_guard", "big_jump_rate_per_day",
              "big_jump_elapsed_cap_days"):
        c.num(f"postproc.{k}", pp.get(k), lo=0)
    for k in ("max_flow_lpm", "confirm_above_lpm", "immediate_dt_cap_sec",
              "candidate_ttl_sec", "burst_max_lpm"):
        c.num(f"postproc.{k}", pp.get(k), lo=0, lo_open=True)
    for k in ("confirm_min_gap_sec", "rebaseline_min_span_sec"):
        c.num(f"postproc.{k}", pp.get(k), lo=0)
    c.num("postproc.flow_slack_l", pp.get("flow_slack_l"), lo=0, integer=True)
    c.num("postproc.rebaseline_count", pp.get("rebaseline_count"), lo=1, integer=True)
    mx = pp.get("max_flow_lpm", 40.0)
    ca = pp.get("confirm_above_lpm", 25.0)
    if (all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mx, ca))
            and ca > mx):
        c.add("postproc.confirm_above_lpm", "must not exceed max_flow_lpm", [ca, mx])

    m = sec("mqtt")
    host = m.get("host")
    if host is not None and not (isinstance(host, str) and host.strip()):
        c.add("mqtt.host", "must be a non-empty string", host)
    c.num("mqtt.port", m.get("port"), lo=1, hi=65535, integer=True)
    for k in ("username", "password"):
        if m.get(k) is not None and not isinstance(m.get(k), str):
            c.add(f"mqtt.{k}", "must be a string or null", show=False)  # never echo secrets
    for k in ("topic", "client_id", "ha_discovery_prefix", "availability_topic"):
        c.string(f"mqtt.{k}", m.get(k), allow_none=(k == "availability_topic"))
    c.num("mqtt.stale_after_sec", m.get("stale_after_sec"), lo=0)

    pa = sec("paths")
    for k in ("state_path", "ocr_bin", "log_path"):
        c.string(f"paths.{k}", pa.get(k))
    c.num("paths.log_max_bytes", pa.get("log_max_bytes"), lo=1, integer=True)
    c.num("paths.log_backup_count", pa.get("log_backup_count"), lo=0, integer=True)

    al = sec("alignment")
    for k in ("enabled", "use_mask", "write_debug_aligned"):
        c.boolean(f"alignment.{k}", al.get(k))
    c.string("alignment.reference_path", al.get("reference_path"))
    anchors = al.get("anchor_rois")
    if anchors is not None:
        c.roi_list("alignment.anchor_rois", anchors)
    for k in ("nfeatures", "min_matches"):
        c.num(f"alignment.{k}", al.get(k), lo=1, integer=True)
    c.num("alignment.min_inliers", al.get("min_inliers"), lo=0, integer=True)
    for k in ("ratio_test", "min_inlier_ratio", "max_translation_frac"):
        c.num(f"alignment.{k}", al.get(k), lo=0, hi=1, lo_open=(k != "min_inlier_ratio"))
    c.num("alignment.ransac_thresh_px", al.get("ransac_thresh_px"), lo=0, lo_open=True)
    c.num("alignment.max_scale_change", al.get("max_scale_change"), lo=0)
    c.num("alignment.max_rotation_deg", al.get("max_rotation_deg"), lo=0, hi=180)
    c.enum("alignment.warp_mode", al.get("warp_mode"), ("similarity", "affine"))

    ov = sec("overlay")
    c.num("overlay.font_scale", ov.get("font_scale"), lo=0, lo_open=True)
    for k in ("font_thickness", "outline_thickness", "line_thickness"):
        c.num(f"overlay.{k}", ov.get(k), lo=0, integer=True)
    c.boolean("overlay.publish_mqtt", ov.get("publish_mqtt"))
    for k in ("camera_topic", "camera_name", "camera_unique_id"):
        c.string(f"overlay.{k}", ov.get(k))
    c.num("overlay.idle_interval_sec", ov.get("idle_interval_sec"), lo=0)
    c.num("overlay.jpeg_quality", ov.get("jpeg_quality"), lo=1, hi=100, integer=True)

    ac = sec("auto_centering")
    c.boolean("auto_centering.enabled", ac.get("enabled"))
    c.num("auto_centering.smoothing_alpha", ac.get("smoothing_alpha"), lo=0, hi=1)
    c.num("auto_centering.min_confidence_threshold", ac.get("min_confidence_threshold"),
          lo=0, hi=1)

    dg = sec("digital")
    c.regex("digital.total_regex", dg.get("total_regex"))
    c.regex("digital.flow_regex", dg.get("flow_regex"))
    c.num("digital.max_retries", dg.get("max_retries"), lo=0, integer=True)
    c.num("digital.retry_delay_sec", dg.get("retry_delay_sec"), lo=0)
    c.num("digital.min_digits", dg.get("min_digits"), lo=0, integer=True)
    c.enum("digital.ocr_preprocess", dg.get("ocr_preprocess"), ("none", "clahe"))
    for k in ("total_int_digit_count", "total_frac_digit_count", "flow_digit_count"):
        c.num(f"digital.{k}", dg.get(k), lo=0, hi=_MAX_DIGIT_CELLS, integer=True)
    c.num("digital.per_digit_inset", dg.get("per_digit_inset"), lo=0, hi=0.5, hi_open=True)
    for k in ("per_digit_auto_detect", "save_ocr_crops", "verify_changes"):
        c.boolean(f"digital.{k}", dg.get(k))
    c.num("digital.ocr_upscale_factor", dg.get("ocr_upscale_factor"), lo=1, integer=True)
    c.num("digital.cycle_budget_sec", dg.get("cycle_budget_sec"), lo=0)
    vs = sec("digital", "view_sync")
    c.boolean("digital.view_sync.enabled", vs.get("enabled"))
    for k in ("period_sec", "numeric_dwell_sec"):
        c.num(f"digital.view_sync.{k}", vs.get(k), lo=0, lo_open=True)
    for k in ("margin_sec", "capture_lead_sec", "observation_slack_sec"):
        c.num(f"digital.view_sync.{k}", vs.get(k), lo=0)
    c.num("digital.view_sync.drift_per_sec", vs.get("drift_per_sec"), lo=0, hi=0.01)
    c.num("digital.view_sync.drift_decay_observations", vs.get("drift_decay_observations"),
          lo=1, integer=True)
    dw = vs.get("view_dwells_sec")
    if dw is not None and not (isinstance(dw, list) and dw and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in dw)):
        c.add("digital.view_sync.view_dwells_sec", "must be a list of numbers", dw)
    return c.problems


def valid_total_digit_counts(total_regex, max_cells=_MAX_DIGIT_CELLS):
    """(integer, fractional) cell counts whose split-mode reading the parser accepts.

    Split mode always hands the parser f"{int_digits}.{frac_digits}", so a
    count is valid exactly when that string of zeros parses.
    """
    if isinstance(total_regex, str):
        total_regex = re.compile(total_regex)
    return [(i, f) for i in range(1, max_cells + 1) for f in range(1, max_cells + 1)
            if parse_digital_total("0" * i + "." + "0" * f, total_regex) is not None]


def valid_flow_digit_counts(flow_regex, max_cells=_MAX_DIGIT_CELLS):
    """Per-digit flow cells are joined without a dot; counts the parser accepts."""
    if isinstance(flow_regex, str):
        flow_regex = re.compile(flow_regex)
    return [n for n in range(1, max_cells + 1)
            if parse_digital_flow("0" * n, flow_regex) is not None]


def _fmt_pairs(pairs):
    return ", ".join(f"{i}+{f}" for i, f in pairs) or "none"


def digit_count_problem(n_int, n_frac, total_regex):
    """None when n_int integer + n_frac fractional cells parse, else a message."""
    valid = valid_total_digit_counts(total_regex)
    if (n_int, n_frac) in valid:
        return None
    pattern = getattr(total_regex, "pattern", total_regex)
    if len(valid) == 1:
        i, f = valid[0]
        return (f"needs {i} integer + {f} fractional cells for total_regex {pattern!r}, "
                f"got {n_int} + {n_frac}")
    return (f"{n_int} integer + {n_frac} fractional cells don't parse with total_regex "
            f"{pattern!r} (valid: {_fmt_pairs(valid)})")


def flow_count_problem(n, flow_regex):
    valid = valid_flow_digit_counts(flow_regex)
    if n in valid:
        return None
    pattern = getattr(flow_regex, "pattern", flow_regex)
    return (f"{n} flow cells don't parse with flow_regex {pattern!r} "
            f"(valid counts: {', '.join(map(str, valid)) or 'none'})")


def _validate_built(cfg):
    """Pass 2: rules that need the resolved Config."""
    c = _Checker()
    if cfg.dials and not math.isclose(cfg.dials[0].factor, 0.1, rel_tol=1e-6):
        c.add("rois.dials[0].factor",
              "must be 0.1: dials[0] is the tenths wheel that drives the rolling digits",
              cfg.dials[0].factor)
    if cfg.meter_type == "digital":
        int_side = bool(cfg.digital_total_int_digits) or bool(cfg.digital_total_int_roi)
        frac_side = bool(cfg.digital_total_frac_digits) or bool(cfg.digital_total_frac_roi)
        if int_side != frac_side:
            have, miss = (("total_int", "total_frac") if int_side
                          else ("total_frac", "total_int"))
            c.add("rois.digital", f"{have} is set but {miss} is not; set both "
                  f"(total_int_digits/total_int + total_frac_digits/total_frac) or neither",
                  show=False)
        elif not int_side and not cfg.digital_total_roi:
            c.add("rois.digital", "a digital meter needs rois.digital.total, or an "
                  "integer + fractional pair (total_int_digits + total_frac_digits, "
                  "or total_int + total_frac)", show=False)
        if int_side and frac_side:
            n_int = (len(cfg.digital_total_int_digits) if cfg.digital_total_int_digits
                     else cfg.digital_total_int_digit_count or None)
            n_frac = (len(cfg.digital_total_frac_digits) if cfg.digital_total_frac_digits
                      else cfg.digital_total_frac_digit_count or None)
            if n_int is not None and n_frac is not None:
                msg = digit_count_problem(n_int, n_frac, cfg.digital_total_regex)
                if msg:
                    c.add("rois.digital", msg, show=False)
        n_flow = (len(cfg.digital_flow_digits) if cfg.digital_flow_digits
                  else (cfg.digital_flow_digit_count if cfg.digital_flow_roi else 0))
        if n_flow:
            msg = flow_count_problem(n_flow, cfg.digital_flow_regex)
            if msg:
                c.add("rois.digital.flow_digits", msg, show=False)
        if cfg.view_sync_enabled:
            try:
                ViewPhase(cfg.view_period_sec, cfg.view_numeric_dwell_sec,
                          margin_sec=cfg.view_margin_sec,
                          capture_lead_sec=cfg.view_capture_lead_sec,
                          view_dwells_sec=cfg.view_dwells_sec,
                          drift_per_sec=cfg.view_drift_per_sec,
                          drift_decay_observations=cfg.view_drift_decay_observations,
                          observation_slack_sec=cfg.view_observation_slack_sec)
            except (ValueError, TypeError) as e:
                c.add("digital.view_sync", str(e), show=False)
            if cfg.view_numeric_dwell_sec >= cfg.view_period_sec:
                c.add("digital.view_sync.numeric_dwell_sec", "must be shorter than period_sec",
                      cfg.view_numeric_dwell_sec)
    return c.problems


def runtime_config_problems(cfg):
    """Requirements of the service loop on top of load_config's checks.

    Kept separate so tools (calibrate, tests) can load a mechanical config
    that has no dials yet; the service itself can't run one.
    """
    problems = []
    if cfg.meter_type == "mechanical" and len(cfg.dials) < 2:
        problems.append("rois.dials: a mechanical meter needs at least 2 dials "
                        f"(dials[0] = tenths, dials[1] = hundredths), got {len(cfg.dials)}")
    return problems


class VisionOCR:
    def __init__(self,bin_path): self.bin=bin_path
    def _run(self,img,roi,half="full"):
        x,y,w,h=roi
        cmd=[self.bin,img,str(x),str(y),str(w),str(h),"--half",half]
        try:
            out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode().strip()
            out="".join(c for c in out if c.isdigit())
            return out[0] if len(out)>1 else out
        except (subprocess.SubprocessError, OSError):
            return ""
    def full_top_bottom(self,img,roi):
        return self._run(img,roi,"full"), self._run(img,roi,"top"), self._run(img,roi,"bottom")

    def read_line(self, img, roi):
        """Run Vision in line mode and return the raw recognized text.

        Returns the raw string (digits plus ".") on success, possibly empty if
        Vision found nothing. Returns None on subprocess failure so callers can
        distinguish a hard error from an empty recognition. Timeout is wider
        than _run because line mode may fall back to the .accurate recognizer.
        """
        x, y, w, h = roi
        cmd = [self.bin, img, str(x), str(y), str(w), str(h), "--mode", "line"]
        try:
            return subprocess.check_output(
                cmd, stderr=subprocess.DEVNULL, timeout=10
            ).decode().strip()
        except (subprocess.SubprocessError, OSError):
            return None

def detect_dial_markings(roi_img, cx, cy, radius):
    """
    Detect the 0 and 5 markings on the dial to validate rotation.
    Returns (rotation_offset_deg, marking_confidence) or (0.0, 0.0) if detection fails.

    The markings should sit at -90° (top, 0) and +90° (bottom, 5) from the true
    dial center. If the dial face is rotated relative to the ROI (camera tilt,
    loose sensor mount) the marking centroids fall at slightly different angles;
    the returned `rotation_offset_deg` is the mean deviation, signed.
    """
    hh, ww = roi_img.shape[:2]
    sample_radius = radius * 0.85

    # Expected (digit, expected_angle_deg, sample_px, sample_py)
    positions = [
        ("0", -90.0, cx, cy - sample_radius),  # top
        ("5",  90.0, cx, cy + sample_radius),  # bottom
    ]

    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    detections = []  # (expected_angle_deg, actual_angle_deg)

    for _digit, expected_angle, px, py in positions:
        sample_size = int(radius * 0.15)
        x1 = max(0, int(px - sample_size))
        x2 = min(ww, int(px + sample_size))
        y1 = max(0, int(py - sample_size))
        y2 = min(hh, int(py + sample_size))
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue

        sample = gray[y1:y2, x1:x2]
        _, thresh = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Use the centroid of the largest dark blob as the marking position.
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M['m00'] <= 0:
            continue
        actual_px = x1 + M['m10'] / M['m00']
        actual_py = y1 + M['m01'] / M['m00']
        actual_angle = math.degrees(math.atan2(actual_py - cy, actual_px - cx))
        detections.append((expected_angle, actual_angle))

    if not detections:
        return (0.0, 0.0)

    # Mean signed angular deviation, wrapped to [-180, 180].
    offsets = [((act - exp + 180.0) % 360.0) - 180.0 for exp, act in detections]
    rotation_offset = sum(offsets) / len(offsets)
    confidence = len(detections) / 2.0  # 0.5 for one mark, 1.0 for both
    return (rotation_offset, confidence)


def detect_needle_center(roi_img):
    """
    Detect center by analyzing the red needle's thick end (drop shape).
    The needle is thickest at the center pivot point.
    Returns (cx, cy, confidence) or None if detection fails.
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    # Detect red needle
    m = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    m = cv2.medianBlur(m, 5)
    
    # Use morphological operations to find the thickest part
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    
    # Find contours
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    
    cnt = max(cs, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 10:
        return None
    
    # Find the point on the contour with maximum local thickness
    # Use distance transform to find thickest region
    dist_transform = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    
    # Find the maximum value (thickest point)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist_transform)
    
    if max_val < 2.0:  # Needle too thin
        return None
    
    cx, cy = max_loc[0], max_loc[1]
    
    # Confidence based on thickness and contour size
    area = cv2.contourArea(cnt)
    roi_area = roi_img.shape[0] * roi_img.shape[1]
    area_ratio = area / roi_area
    
    # Good needle should be 1-5% of ROI area
    if 0.01 < area_ratio < 0.10:
        confidence = 0.9
    else:
        confidence = 0.6
    
    return (cx, cy, confidence)


def detect_dial_center(roi_img):
    """
    Detect the actual center of the dial face using multiple methods.
    Priority: needle center > Hough circles > dial markings > geometric center
    Returns (cx, cy, radius, confidence) or None if detection fails.
    """
    hh, ww = roi_img.shape[:2]
    default_radius = min(ww, hh) / 2.0
    
    # Method 1: Detect center from needle's thick end (most reliable for drop-shaped needles)
    needle_result = detect_needle_center(roi_img)
    if needle_result is not None:
        cx, cy, conf = needle_result
        return (cx, cy, default_radius * 0.8, conf)
    
    # Method 2: Try Hough circles (dial face detection)
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=20,
        param1=50,
        param2=30,
        minRadius=int(min(roi_img.shape[:2]) * 0.3),
        maxRadius=int(min(roi_img.shape[:2]) * 0.6)
    )
    
    if circles is not None:
        # OpenCV 5 returns (N, 3), while older releases returned (1, N, 3).
        circle_candidates = np.asarray(circles).reshape(-1, 3)
    else:
        circle_candidates = np.empty((0, 3))

    if len(circle_candidates) > 0:
        # Take the most prominent circle
        circle = circle_candidates[0]
        cx, cy, radius = circle[0], circle[1], circle[2]
        
        # Try to validate/refine using dial markings
        rotation_offset, marking_conf = detect_dial_markings(roi_img, cx, cy, radius)
        
        # Confidence for circle detection
        confidence = 0.6 + 0.2 * marking_conf  # 0.6-0.8 range (lower than needle method)
        return (cx, cy, radius, confidence)
    
    # Fallback: use geometric center with low confidence
    return (ww / 2.0, hh / 2.0, default_radius, 0.3)


def detect_needle_by_color(roi_img, cx, cy):
    """
    Detect red needle using color segmentation.
    Returns (angle, confidence) or None if detection fails.
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    m = cv2.medianBlur(m, 5)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_DILATE, k, iterations=1)
    
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    
    cnt = max(cs, key=cv2.contourArea)
    M = cv2.moments(cnt)
    if M['m00'] == 0:
        return None
    
    px, py = M['m10'] / M['m00'], M['m01'] / M['m00']
    ang = math.degrees(math.atan2(py - cy, px - cx))
    
    # Confidence based on contour area relative to expected needle size
    area = cv2.contourArea(cnt)
    roi_area = roi_img.shape[0] * roi_img.shape[1]
    area_ratio = area / roi_area
    confidence = min(1.0, area_ratio * 50.0)  # heuristic: needle should be ~2% of ROI
    
    return (ang, confidence)


def detect_needle_by_lines(roi_img, cx, cy):
    """
    Detect needle using Hough line detection on edges.
    Returns (angle, confidence) or None if detection fails.
    """
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=20,
        minLineLength=int(min(roi_img.shape[:2]) * 0.2),
        maxLineGap=10
    )
    
    if lines is None or len(lines) == 0:
        return None

    # OpenCV 5 returns (N, 4), while older releases returned (N, 1, 4).
    line_candidates = np.asarray(lines).reshape(-1, 4)
    
    # Find line closest to passing through center
    best_angle = None
    best_score = float('inf')
    
    for line in line_candidates:
        x1, y1, x2, y2 = line
        # Calculate distance from line to center
        line_vec = np.array([x2 - x1, y2 - y1])
        line_len = np.linalg.norm(line_vec)
        if line_len < 1:
            continue
        
        # Point-to-line distance
        point_vec = np.array([cx - x1, cy - y1])
        # Use 3D vectors for cross product to avoid NumPy 2.0 deprecation warning
        line_vec_3d = np.array([line_vec[0], line_vec[1], 0])
        point_vec_3d = np.array([point_vec[0], point_vec[1], 0])
        cross = abs(np.cross(line_vec_3d, point_vec_3d)[2])
        dist = cross / line_len
        
        if dist < best_score:
            best_score = dist
            # Calculate angle from center to line midpoint
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            best_angle = math.degrees(math.atan2(my - cy, mx - cx))
    
    if best_angle is None:
        return None
    
    # Confidence inversely related to distance from center
    confidence = max(0.0, 1.0 - best_score / (min(roi_img.shape[:2]) * 0.5))
    return (best_angle, confidence)


def validate_reading_with_history(current_reading, history):
    """
    Validate current dial reading against historical readings for temporal consistency.
    Focus on trend consistency rather than absolute rate limits.
    
    Returns (validated_reading, confidence_adjustment)
    """
    if not history or len(history) == 0:
        return (current_reading, 1.0)
    
    recent = history[-5:]  # Last 5 readings
    
    diff = abs(current_reading - recent[-1])
    
    # Dial readings should change smoothly (0-10 range)
    # Small changes are always confident
    if diff < 1.0:
        return (current_reading, 1.0)
    
    # Medium changes (1-3 units) - check if consistent with trend
    if diff < 3.0 and len(recent) >= 3:
        # Calculate average rate of change
        changes = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
        avg_change = sum(changes) / len(changes)
        
        # If current change is in same direction and similar magnitude, accept
        current_change = current_reading - recent[-1]
        if abs(current_change - avg_change) < 2.0:
            return (current_reading, 0.9)
    
    # Large sudden change (>3 units) - likely a misread, reduce confidence
    # The higher-level big_jump_guard will handle this at the total reading level
    return (current_reading, 0.5)


def predict_expected_reading(history):
    """
    Predict the next dial reading by linear extrapolation from the most recent
    history window. Useful for biasing ambiguous readings toward the trend.

    Returns predicted reading in [0, 10) or None if insufficient data.
    """
    if len(history) < 3:
        return None
    recent = history[-5:]
    changes = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
    avg_change = sum(changes) / len(changes)
    return (recent[-1] + avg_change) % 10.0


def read_dial(roi_img, zero_angle_deg=-90.0, rotation="cw", prev_reading=None, history=None):
    """
    Enhanced dial reading with automatic center detection, multi-method needle detection,
    and temporal validation using reading history.
    
    Returns (reading, confidence, center_offset) where:
    - reading: 0-10 value
    - confidence: 0-1 quality score
    - center_offset: (dx, dy) offset from ROI center to detected dial center
    """
    hh, ww = roi_img.shape[:2]
    
    # Step 1: Detect actual dial center (enhanced with marking detection)
    center_result = detect_dial_center(roi_img)
    if center_result is None:
        cx, cy = ww / 2.0, hh / 2.0
        center_confidence = 0.1
    else:
        cx, cy, radius, center_confidence = center_result
    
    center_offset = (cx - ww / 2.0, cy - hh / 2.0)
    
    # Step 2: Try multiple needle detection methods
    methods = []
    
    # Method 1: Color-based detection (original method)
    color_result = detect_needle_by_color(roi_img, cx, cy)
    if color_result:
        methods.append(('color', color_result[0], color_result[1]))
    
    # Method 2: Line-based detection
    line_result = detect_needle_by_lines(roi_img, cx, cy)
    if line_result:
        methods.append(('lines', line_result[0], line_result[1]))
    
    # Step 3: Predict expected reading from history
    predicted = None
    if history and len(history) >= 3:
        predicted = predict_expected_reading(history)
    
    if not methods:
        # No detection - use previous or predicted reading if available
        if predicted is not None and abs(predicted - (prev_reading or 0)) < 1.0:
            return (predicted, 0.3, center_offset)
        if prev_reading is not None:
            return (prev_reading, 0.2, center_offset)
        return (0.0, 0.0, center_offset)
    
    # Step 4: Combine results with weighted average
    if len(methods) == 1:
        method_name, ang, conf = methods[0]
    else:
        # Weight by confidence and check for agreement
        angles = [m[1] for m in methods]
        confs = [m[2] for m in methods]
        
        # Normalize angles to same quadrant for comparison
        normalized = [(a % 360) for a in angles]
        angle_diff = abs(normalized[0] - normalized[1])
        if angle_diff > 180:
            angle_diff = 360 - angle_diff
        
        # If methods agree (within 30 degrees), boost confidence
        if angle_diff < 30:
            total_conf = sum(confs)
            ang = sum(a * c for a, c in zip(angles, confs)) / total_conf
            conf = min(1.0, total_conf / len(methods) * 1.2)
        else:
            # Methods disagree - use highest confidence
            best_idx = confs.index(max(confs))
            ang = angles[best_idx]
            conf = confs[best_idx] * 0.7  # reduce confidence due to disagreement
    
    # Convert angle to reading
    a = (ang - zero_angle_deg) % 360.0
    v = (a / 360.0) * 10.0
    if rotation == "ccw":
        v = (10.0 - v) % 10.0
    
    reading = (v + 10.0) % 10.0
    
    # Step 5: Validate with temporal consistency
    if history and len(history) > 0:
        validated_reading, temporal_conf = validate_reading_with_history(reading, history)
        
        # If predicted reading exists and current reading is ambiguous,
        # bias toward prediction using a circular blend so values across the
        # 9→0 wrap (e.g. reading=9.9, predicted=0.1) collapse to the correct
        # side of the ring rather than a linear midpoint.
        if predicted is not None and conf < 0.6:
            if circular_dist(reading, predicted) < 1.5:
                reading = circular_blend(reading, predicted, alpha=0.7)
                conf = conf * 0.8 + 0.2  # small boost for using prediction
        
        # Apply temporal confidence adjustment
        conf = conf * temporal_conf
    
    # Final confidence combines center detection and needle detection
    final_confidence = conf * (0.7 + 0.3 * center_confidence)
    
    return (reading % 10.0, final_confidence, center_offset)

def decide_digit(bottom, top, full, progress, thr_up, thr_dn, prev_digit=None):
    """
    Prefer previous digit when we're not near a rollover (thr_dn < progress < thr_up).
    Use top/bottom rules only at the edges or when both agree strongly.
    
    Progress represents the fractional progress from lower-order positions.
    When progress is high (>thr_up), we expect the digit to have rolled to the next value.
    When progress is low (<thr_dn) after being high, it indicates a rollover just occurred.
    """
    toint = lambda s: int(s) if (isinstance(s, str) and s.isdigit()) else None
    b, t, f = toint(bottom), toint(top), toint(full)

    in_middle = (thr_dn < progress < thr_up)

    # 1) Rolling window logic (top is next of bottom) - handle transitions
    if b is not None and t is not None and t == ((b + 1) % 10):
        # Near the top threshold - digit is rolling to next value
        if progress >= thr_up:
            return t
        # Near the bottom threshold - digit just rolled or is stable at bottom
        if progress <= thr_dn:
            return b
        # In transition zone - use previous if available
        return prev_digit if prev_digit is not None else b

    # 2) If top and bottom agree, trust them
    if b is not None and t is not None and b == t:
        return b

    # 3) Check if we just rolled over (low progress, OCR shows the new digit)
    # This handles the case where digit is cropped/transitioning but dials show rollover happened.
    # NOTE: we deliberately do NOT infer a rollover when all OCR is None. Progress alone is not a
    # transition signal (decide_digit is stateless per call), so "progress low + OCR silent" also
    # matches a long-stable low-progress window. Speculatively incrementing there caused a
    # runaway drift of ~1 digit per cycle under persistent OCR failure.
    if prev_digit is not None and progress <= thr_dn:
        next_digit = (prev_digit + 1) % 10

        # If OCR managed to see the new digit, great! Use it
        if f == next_digit or t == next_digit or b == next_digit:
            return next_digit

        # If OCR clearly shows the previous digit is still there, trust OCR
        # (rollover hasn't happened yet, or low progress is normal for this digit)
        if f == prev_digit or t == prev_digit or b == prev_digit:
            return prev_digit

        # Otherwise fall through to the standard fallback, which prefers prev.
        # Worst case: we lag by one reading for one cycle — far safer than creeping drift.

    # 4) If we have previous digit and we're in stable zone, use it
    if prev_digit is not None and in_middle:
        return prev_digit

    # 5) Otherwise try full, then bottom, then top, then prev
    for v in (f, b, t, prev_digit):
        if v is not None:
            return v

    return 0

def parse_digital_total(raw, regex):
    """Parse the total-consumption line read from the LCD.

    Accepts both dotted (`"000100.000"`) and undotted (`"000100000"`) strings —
    Vision sometimes misses the decimal on 7-segment displays. When the regex
    matches but no "." is present, the decimal is injected three places from
    the right so the meter's 3 fractional digits always map to the same order
    of magnitude regardless of what Vision emitted.

    Returns the parsed float on success, or None if the input is None, fails
    the regex, or float() chokes. The caller is expected to treat None as
    "wrong view / unreadable" — never as 0.
    """
    if raw is None:
        return None
    s = raw.strip()
    if not regex.match(s):
        return None
    if "." not in s:
        s = s[:-3] + "." + s[-3:]
    try:
        return float(s)
    except ValueError:
        return None


def parse_digital_flow(raw, regex):
    """Parse the instantaneous-flow line (m³/h).

    Accepts both dotted (`"00.125"`) and dotless (`"00125"`) forms — mirrors
    parse_digital_total because Vision routinely drops the small baseline
    decimal dot on 7-segment LCDs. When the regex matches but no "." is
    present, the decimal is injected three places from the right (the meter's
    fractional-digit count is a physical property, same as the total line).
    """
    if raw is None:
        return None
    s = raw.strip()
    if not regex.match(s):
        return None
    if "." not in s:
        s = s[:-3] + "." + s[-3:]
    try:
        return float(s)
    except ValueError:
        return None


def is_valid_digital_view(raw_total, raw_flow, cfg):
    """Cheap pre-validator: does this capture *look* like the numeric view?

    Runs before the stricter regex parse so the diagnostic views (no digits, or
    too few) are rejected without paying for a float() / retry-logic round-trip.
    The total line must contain at least `digital_min_digits` digit characters.

    The flow line is optional: some installations have flash glare that forces
    camera alignment to favour a clean total line at the expense of the flow
    line. When `digital_flow_roi` is empty, flow isn't captured or validated
    here, and `raw_flow` is expected to be None.
    """
    if raw_total is None:
        return False
    total_digits = sum(1 for c in raw_total if c.isdigit())
    if total_digits < cfg.digital_min_digits:
        return False
    # Flow is tracked when EITHER the legacy single-ROI or the per-digit
    # list is configured. Only one of the two is ever populated per
    # calibration session, so checking both covers both modes.
    if flow_tracked(cfg):
        if raw_flow is None:
            return False
        flow_digits = sum(1 for c in raw_flow if c.isdigit())
        if flow_digits < 2:  # flow is at minimum "X.YYY" — 4 digits, but accept minor misses
            return False
    return True


def effective_big_jump_guard(cfg, prev_ts, now):
    """Forward-jump allowance, scaled by elapsed time since last successful publish.

    Returns `big_jump_guard + min(elapsed_days, cap_days) * rate_per_day`.
    When `prev_ts` is None (cold start, no prior reading) elapsed is treated
    as zero. The cap prevents the guard from growing unboundedly after long
    outages so a wildly bogus OCR reading still gets rejected.
    """
    if prev_ts is None or now is None:
        elapsed_sec = 0.0
    else:
        elapsed_sec = max(0.0, now - prev_ts)
    elapsed_days = elapsed_sec / 86400.0
    capped = min(elapsed_days, max(0.0, cfg.big_jump_elapsed_cap_days))
    return cfg.big_jump_guard + capped * cfg.big_jump_rate_per_day


def validate_digital_reading(total, flow, prev_total, cfg, prev_ts=None, now=None):
    """Post-parse sanity check.

    Rejects None/NaN/inf totals and negative/non-finite flow (when flow
    tracking is enabled). The forward-jump guard scales with elapsed time
    since the last successful publish (see `effective_big_jump_guard`) so
    a long stretch of failed cycles doesn't trap us behind a stale
    `prev_total`. Backward jumps are still strict — bounded by
    `monotonic_epsilon` — because a digital LCD can't physically run
    backward; any backward read is OCR error. The first read
    (`prev_total is None`) is always accepted so the service has a
    baseline on a cold start. Flow is evaluated when EITHER
    `digital_flow_roi` or `digital_flow_digits` is configured; when both
    are empty, `flow` is expected to be None and is not evaluated.
    """
    if total is None or not math.isfinite(total):
        return False
    if flow_tracked(cfg):
        if flow is None or not math.isfinite(flow) or flow < 0:
            return False
    if prev_total is not None:
        delta = total - prev_total
        if delta < -cfg.monotonic_epsilon:
            return False
        if delta > effective_big_jump_guard(cfg, prev_ts, now):
            return False
    return True


# ---------------------------------------------------------------------------
# Digital acceptance policy (litres), staleness and LCD view phase
# ---------------------------------------------------------------------------

def to_litres(total_m3):
    """m³ float → integer litres (the LCD resolves 1 L)."""
    return int(round(float(total_m3) * 1000.0))


class RateEstimator:
    """Flow in L/min from accepted readings, over a sliding window.

    The LCD resolves 1 L, so a single 20 s step can only say 0, 3, 6, ...
    L/min, and 1 L between two readings 1.5 s apart used to be published as
    40 L/min. The average over up to `window_sec` removes both. When the flow
    stops, the average would lag; no new litre for T seconds means the flow is
    below 1 L per T, which bounds it at once.
    """

    def __init__(self, window_sec=90.0, min_span_sec=15.0, idle_sec=120.0):
        self.window_sec = float(window_sec)
        self.min_span_sec = float(min_span_sec)
        self.idle_sec = float(idle_sec)
        self.points = []            # [(ts, litres)] accepted, oldest first
        self.last_tick_ts = None    # when the total last changed
        self.lpm = 0.0

    def reset(self, litres, ts):
        self.points = [(ts, litres)]
        self.last_tick_ts = None
        self.lpm = 0.0

    def add(self, litres, ts):
        """Record an accepted reading; returns the current rate."""
        if not self.points or ts <= self.points[-1][0] or litres < self.points[-1][1]:
            self.reset(litres, ts)
            return self.lpm
        if litres != self.points[-1][1]:
            self.last_tick_ts = ts
        self.points.append((ts, litres))
        # Keep one point at or beyond the window edge as the base.
        while len(self.points) > 2 and ts - self.points[1][0] >= self.window_sec:
            self.points.pop(0)
        base_ts, base_l = self.points[0]
        span = ts - base_ts
        if span < self.min_span_sec:
            return self.lpm         # too short to say anything new
        rate = (litres - base_l) / (span / 60.0)
        quiet = ts - self.last_tick_ts if self.last_tick_ts is not None else math.inf
        if quiet >= self.idle_sec:
            rate = 0.0
        elif quiet >= self.min_span_sec:
            rate = min(rate, 60.0 / quiet)
        self.lpm = rate
        return rate


@dataclass
class GateDecision:
    accepted: bool
    kind: str            # baseline|ok|hold|confirmed|burst|resolved|rebaseline|candidate|backward|too_fast|unresolved
    litres: Optional[int]  # value to publish when accepted
    detail: str = ""


class ReadingGate:
    """Decides whether a parsed digital reading (integer litres) is published.

    Replaces the fixed big_jump_guard + elapsed-growth policy for the digital
    path. All bounds are rates over `dt`, the time since the last ACCEPTED
    capture:

    - forward step ≤ confirm_above_lpm × min(dt, immediate_dt_cap_sec) + slack
      → accepted at once ("ok");
    - forward step > max_flow_lpm × dt + slack → implausible for this service
      pipe → rejected ("too_fast"), unless burst_count such readings climb
      steadily at burst speed → "burst" (a misread is a constant offset, it
      does not climb at 30+ L/min);
    - anything in between becomes a "candidate" and is accepted only when a
      later, independent capture (≥ confirm_min_gap_sec after it) confirms it
      (same or higher, consistent with max_flow_lpm) → "confirmed";
    - a backward step within slack is a "hold" (fresh, value unchanged);
    - a larger backward step is rejected ("backward") until the whole run of
      agreeing backward readings, each ≥ confirm_min_gap_sec apart, is long
      enough for its size (REBASELINE_TIERS) → "rebaseline" to the lower
      value. This frees a total trapped above the meter by an accepted
      misread, and follows a genuine reverse step on this bidirectional meter.
      The span is measured over the run, never over the last N readings: at a
      20 s interval three readings span only 40 s, so the 60 s rule could not
      fire and the total stayed wrong for 23 min (2026-11-12).

    Capping dt for the immediate bound means a long outage never widens what
    is accepted without confirmation — the hole through which +100/+200/+250 L
    misreads got in after give-up streaks (2026-10).

    `resolve()` completes a reading with one or two unreadable cells when only
    one total fits; such a reading is accepted as "resolved" but is never
    evidence for a candidate, burst or rebaseline.
    """

    # (correction larger than, readings, span in seconds)
    REBASELINE_TIERS = ((100, 10, 1800.0), (10, 5, 300.0))

    def __init__(self, max_flow_lpm=40.0, confirm_above_lpm=25.0,
                 immediate_dt_cap_sec=75.0, slack_l=1, confirm_min_gap_sec=15.0,
                 candidate_ttl_sec=600.0, rebaseline_count=3,
                 rebaseline_min_span_sec=60.0, last_l=None, last_ts=None,
                 burst_max_lpm=120.0, burst_count=3, resolved_max_sec=3600.0,
                 confirm_baseline=False):
        self.max_flow_lpm = float(max_flow_lpm)
        self.confirm_above_lpm = float(confirm_above_lpm)
        self.immediate_dt_cap_sec = float(immediate_dt_cap_sec)
        self.slack_l = int(slack_l)
        self.confirm_min_gap_sec = float(confirm_min_gap_sec)
        self.candidate_ttl_sec = float(candidate_ttl_sec)
        self.rebaseline_count = max(2, int(rebaseline_count))
        self.rebaseline_min_span_sec = float(rebaseline_min_span_sec)
        self.burst_max_lpm = float(burst_max_lpm)
        self.burst_min_lpm = 0.75 * self.max_flow_lpm
        self.burst_count = max(3, int(burst_count))
        self.resolved_max_sec = float(resolved_max_sec)
        self.confirm_baseline = bool(confirm_baseline)
        self.last_l = last_l
        self.last_ts = last_ts
        self.last_full_ts = last_ts  # last accepted reading with every cell readable
        self.candidate = None   # (litres, ts)
        self.backward = []      # [(litres, ts)] run of agreeing backward readings
        self.climbing = []      # [(litres, ts)] run of too_fast readings that keep rising
        self.burst_lpm = None   # rate of the burst being followed, None otherwise
        self.superseded = None  # (litres, ts) given up by the last rebaseline
        self.failures = 0       # cycles since the last accepted reading
        self.rate = RateEstimator()
        if last_l is not None and last_ts is not None:
            self.rate.reset(last_l, last_ts)

    @classmethod
    def from_config(cls, cfg, last_total_m3=None, last_ts=None):
        return cls(
            max_flow_lpm=cfg.max_flow_lpm,
            confirm_above_lpm=cfg.confirm_above_lpm,
            immediate_dt_cap_sec=cfg.immediate_dt_cap_sec,
            slack_l=cfg.flow_slack_l,
            confirm_min_gap_sec=cfg.confirm_min_gap_sec,
            candidate_ttl_sec=cfg.candidate_ttl_sec,
            rebaseline_count=cfg.rebaseline_count,
            rebaseline_min_span_sec=cfg.rebaseline_min_span_sec,
            burst_max_lpm=cfg.burst_max_lpm,
            confirm_baseline=True,
            last_l=None if last_total_m3 is None else to_litres(last_total_m3),
            last_ts=last_ts,
        )

    @property
    def pending(self):
        """True while a rejected reading waits for more evidence (sample fast)."""
        return bool(self.candidate or self.backward or self.climbing)

    def shift_time(self, delta):
        """The wall clock jumped by `delta` seconds: move every stored time with
        it. All bounds are litres per elapsed second, so a clock set back by an
        hour would otherwise allow almost no step for an hour."""
        def move(pair):
            return None if pair is None else (pair[0], pair[1] + delta)
        self.last_ts = None if self.last_ts is None else self.last_ts + delta
        self.last_full_ts = None if self.last_full_ts is None else self.last_full_ts + delta
        self.candidate, self.superseded = move(self.candidate), move(self.superseded)
        self.backward = [move(r) for r in self.backward]
        self.climbing = [move(r) for r in self.climbing]
        self.rate.points = [(ts + delta, litres) for ts, litres in self.rate.points]
        if self.rate.last_tick_ts is not None:
            self.rate.last_tick_ts += delta

    def _bound(self, lpm, dt):
        return lpm * max(0.0, dt) / 60.0 + self.slack_l

    def _consistent(self, a, b):
        (la, ta), (lb, tb) = a, b
        return abs(lb - la) <= self._bound(self.max_flow_lpm, tb - ta)

    def _extend_backward(self, reading):
        """The run of agreeing backward readings including `reading`.

        A reading that disagrees with the previous one, or comes after a long
        silence, starts a new run. One taken too soon after the previous one is
        the same look at the display and adds no evidence."""
        run = self.backward
        if not run or reading[1] - run[-1][1] > self.candidate_ttl_sec:
            return [reading]
        if not self._consistent(run[-1], reading):
            return [reading]
        if reading[1] - run[-1][1] < self.confirm_min_gap_sec:
            return run
        return run + [reading]

    def _rebaseline_need(self, size_l):
        for above, count, span in self.REBASELINE_TIERS:
            if size_l > above:
                return max(self.rebaseline_count, count), max(self.rebaseline_min_span_sec, span)
        return self.rebaseline_count, self.rebaseline_min_span_sec

    def _rebaseline_ready(self, run):
        count, span = self._rebaseline_need(self.last_l - run[-1][0])
        return len(run) >= count and run[-1][1] - run[0][1] >= span

    def _extend_climb(self, reading):
        run = self.climbing
        if not run or reading[1] - run[-1][1] > self.candidate_ttl_sec:
            return [reading]
        if reading[1] - run[-1][1] < self.confirm_min_gap_sec:
            return run
        rate = (reading[0] - run[-1][0]) / ((reading[1] - run[-1][1]) / 60.0)
        if not self.burst_min_lpm <= rate <= self.burst_max_lpm:
            return [reading]
        return run + [reading]

    def _burst_rate(self, run):
        """L/min of a steady climb at burst speed that starts from the accepted
        total, or None."""
        if len(run) < self.burst_count:
            return None
        tail = run[-self.burst_count:]
        steps = list(zip(tail, tail[1:]))
        rates = [(b[0] - a[0]) / ((b[1] - a[1]) / 60.0) for a, b in steps]
        if max(rates) > 1.5 * min(rates):
            return None
        # The first reading must be reachable from the accepted total too: a
        # +600 L misread of a high digit is not, however steadily water flows.
        dt0 = tail[0][1] - self.last_ts if self.last_ts is not None else 0.0
        if tail[0][0] - self.last_l > self._bound(self.burst_max_lpm, dt0):
            return None
        return sum(rates) / len(rates)

    def _decide(self, litres, ts):
        if self.last_l is None:
            # With nothing to compare against, one misread would become the
            # total, so ask for a second reading that agrees.
            c = self.candidate
            if not self.confirm_baseline:
                return GateDecision(True, "baseline", litres, "first reading")
            if (c is not None and self.confirm_min_gap_sec <= ts - c[1] <= self.candidate_ttl_sec
                    and litres >= c[0] - self.slack_l and self._consistent(c, (litres, ts))):
                return GateDecision(True, "baseline", litres, "first reading, confirmed")
            return GateDecision(False, "candidate", None, "first reading needs a confirming one")
        dt = (ts - self.last_ts) if self.last_ts is not None else 0.0
        d = litres - self.last_l
        if d < 0:
            if -d <= self.slack_l:
                return GateDecision(True, "hold", self.last_l,
                                    f"{d:+d} L within slack")
            run = self._extend_backward((litres, ts))
            if self._rebaseline_ready(run):
                return GateDecision(True, "rebaseline", litres,
                                    f"{d:+d} L confirmed by {len(run)} readings "
                                    f"over {run[-1][1] - run[0][1]:.0f} s")
            count, span = self._rebaseline_need(-d)
            return GateDecision(False, "backward", None,
                                f"{d:+d} L vs accepted {self.last_l} L "
                                f"({len(run)}/{count} readings, "
                                f"{run[-1][1] - run[0][1]:.0f}/{span:.0f} s)")
        if d <= self._bound(self.confirm_above_lpm, min(dt, self.immediate_dt_cap_sec)):
            return GateDecision(True, "ok", litres, f"{d:+d} L in {dt:.0f} s")
        if (self.burst_lpm is not None and dt <= 2 * self.immediate_dt_cap_sec
                and d <= self._bound(min(self.burst_max_lpm, 1.5 * self.burst_lpm), dt)):
            return GateDecision(True, "burst", litres, f"{d:+d} L in {dt:.0f} s, burst continues")
        s = self.superseded
        returning = (s is not None and ts - s[1] <= 86400.0
                     and -self.slack_l <= litres - s[0]
                     <= self._bound(self.max_flow_lpm, min(ts - s[1], self.candidate_ttl_sec)))
        if d > self._bound(self.max_flow_lpm, dt) and not returning:
            rate = self._burst_rate(self._extend_climb((litres, ts)))
            if rate is not None:
                return GateDecision(True, "burst", litres,
                                    f"{d:+d} L in {dt:.0f} s, climbing steadily at {rate:.0f} L/min")
            rate = d / (dt / 60.0) if dt > 0 else float("inf")
            return GateDecision(False, "too_fast", None,
                                f"{d:+d} L in {dt:.0f} s = {rate:.0f} L/min > "
                                f"max_flow_lpm {self.max_flow_lpm:g}")
        c = self.candidate
        if c is not None:
            gap = ts - c[1]
            if (self.confirm_min_gap_sec <= gap <= self.candidate_ttl_sec
                    and litres >= c[0] - self.slack_l
                    and self._consistent(c, (litres, ts))):
                return GateDecision(True, "confirmed", litres,
                                    f"{d:+d} L in {dt:.0f} s, confirmed after {gap:.0f} s")
        return GateDecision(False, "candidate", None,
                            f"{d:+d} L in {dt:.0f} s needs a confirming reading")

    def preview(self, litres, ts):
        """Decision without changing state (used for in-cycle retries)."""
        return self._decide(litres, ts)

    def resolve(self, cells, ts):
        """Litres for a frame with one or two unreadable cells, or None.

        `cells` is the per-digit list, most significant first ("" = unreadable).
        Only totals the gate would accept at once are considered, the last two
        cells (10 L and 1 L) must be readable, and exactly one total must fit.
        """
        if self.last_l is None or self.last_ts is None or self.backward:
            return None
        blanks = sum(1 for c in cells if not c)
        if len(cells) < 4 or not 1 <= blanks <= 2 or not cells[-1] or not cells[-2]:
            return None
        dt = min(ts - self.last_ts, self.immediate_dt_cap_sec)
        hi = self.last_l + int(self._bound(self.confirm_above_lpm, dt))
        fits = [v for v in range(max(0, self.last_l - self.slack_l), hi + 1)
                if len(f"{v:0{len(cells)}d}") == len(cells)
                and all(not c or c == x for c, x in zip(cells, f"{v:0{len(cells)}d}"))]
        return fits[0] if len(fits) == 1 else None

    def evaluate(self, litres, ts, resolved=False):
        if resolved:
            return self._evaluate_resolved(litres, ts)
        dec = self._decide(litres, ts)
        if dec.accepted:
            prev_l, prev_ts = self.last_l, self.last_ts
            if dec.kind == "rebaseline":
                self.superseded = (prev_l, ts)
            elif self.superseded is not None and dec.litres >= self.superseded[0]:
                self.superseded = None
            if dec.kind == "burst":
                self.burst_lpm = max(self.burst_min_lpm,
                                     (dec.litres - prev_l) / (max(1.0, ts - prev_ts) / 60.0))
            else:
                self.burst_lpm = None
            self.last_l = dec.litres
            self.last_ts = self.last_full_ts = ts
            self.candidate = None
            self.backward = []
            self.climbing = []
            if dec.kind in ("baseline", "rebaseline"):
                self.rate.reset(dec.litres, ts)
            else:
                self.rate.add(dec.litres, ts)
        elif dec.kind == "candidate":
            self.candidate = (litres, ts)
            self.backward = []
        elif dec.kind == "backward":
            self.backward = self._extend_backward((litres, ts))
            self.climbing = []
        elif dec.kind == "too_fast":
            self.climbing = self._extend_climb((litres, ts))
        return dec

    def _evaluate_resolved(self, litres, ts):
        since_full = ts - self.last_full_ts if self.last_full_ts is not None else math.inf
        if since_full > self.resolved_max_sec:
            return GateDecision(False, "unresolved", None,
                                f"no fully readable frame for {since_full / 60.0:.0f} min")
        dec = self._decide(litres, ts)
        if self.backward or dec.kind not in ("ok", "hold"):
            return GateDecision(False, "unresolved", None, dec.detail)
        self.last_l = dec.litres
        self.last_ts = ts
        self.rate.add(dec.litres, ts)
        return GateDecision(True, "resolved", dec.litres, dec.detail)


class StaleTracker:
    """Has a reading been accepted within `stale_after_sec`? 0 disables."""

    def __init__(self, stale_after_sec, last_fresh_ts=None):
        self.stale_after_sec = float(stale_after_sec or 0)
        self.last_fresh_ts = last_fresh_ts

    def mark_fresh(self, ts):
        self.last_fresh_ts = ts

    def is_stale(self, now):
        if self.stale_after_sec <= 0:
            return False
        if self.last_fresh_ts is None:
            return True
        return now - self.last_fresh_ts >= self.stale_after_sec


class ViewPhase:
    """Feasible numeric-window origins on a circular grid (monotonic seconds).

    Ordered view dwells start with numeric. Unknown diagnostic identities use
    the whole nonnumeric interval. Cell masks are learned ONLY from a separate
    numeric/not-numeric model, so an inferred identity cannot reinforce itself.
    The default drift is 1.5 * (20.004 - 20) / 20 = 0.0003 s/s. Edge jitter
    belongs in observation slack, not in an allowance compounded every frame.
    """

    def __init__(self, period_sec=20.0, numeric_dwell_sec=11.0, margin_sec=1.0,
                 resolution_sec=0.1, base_blur_sec=0.0, drift_per_sec=0.0003,
                 capture_lead_sec=1.5, view_dwells_sec=None,
                 drift_decay_observations=180, observation_slack_sec=0.25):
        self.period = float(period_sec)
        self.dwell = float(numeric_dwell_sec)
        self.margin = float(margin_sec)
        self.res = float(resolution_sec)
        self.base_blur = float(base_blur_sec)
        self.default_drift = self.drift = float(drift_per_sec)
        self.decay_observations = int(drift_decay_observations)
        self.slack = float(observation_slack_sec)
        self.lead = float(capture_lead_sec)
        if view_dwells_sec is None:
            # Measured tail is 8.9 s; put its rounding residual in the last
            # view (5.1 s), keeping the B edge at numeric + 3.9 s by default.
            tail = self.period - self.dwell
            view_dwells_sec = [self.dwell, tail * 3.9 / 9.0, tail * 5.1 / 9.0]
        self.dwells = tuple(float(d) for d in view_dwells_sec)
        if (self.period <= 0 or self.res <= 0 or not 0 <= self.default_drift <= 0.01
                or self.slack < 0 or len(self.dwells) < 2
                or any(not math.isfinite(d) or d <= 0 for d in self.dwells)
                or not math.isclose(sum(self.dwells), self.period, abs_tol=1e-6)
                or not math.isclose(self.dwells[0], self.dwell, abs_tol=1e-6)):
            raise ValueError("view dwells must be positive, start with numeric_dwell_sec and sum to period_sec")
        self.edges = np.cumsum((0.0,) + self.dwells)
        self.n = max(1, int(round(self.period / self.res)))
        self.res = self.period / self.n
        self.feasible = np.ones(self.n, dtype=bool)
        self.coarse = self.feasible.copy()
        self.last_obs = None
        self._blur_remainder = 0.0
        self._clean = 0
        self._clean_since = None
        self._signatures = {}
        self.contradictions = 0
        self.start_source = "exploring"   # startup is an unsynchronised probe
        self._summary_since = None
        self._counts = dict(cycles=0, first_numeric=0, wrong_synced=0,
                            wrong_exploring=0, explore_probes=0, contradictions=0)

    def _offsets(self, t):
        return (t - np.arange(self.n) * self.res) % self.period

    def _expanded(self, f, bins):
        if bins <= 0 or f.all():
            return f.copy()
        if bins >= self.n:
            return np.ones(self.n, dtype=bool)
        out = f.copy()
        for shift in range(1, bins + 1):
            out |= np.roll(f, shift) | np.roll(f, -shift)
        return out

    def _dilate(self, width_sec):
        # Carry fractional bins forward. ceil() on every observation used to
        # add 0.1 s every 20 s even when the requested allowance was 0.006 s.
        self._blur_remainder += max(0.0, width_sec)
        bins = int(self._blur_remainder / self.res)
        self._blur_remainder -= bins * self.res
        self.feasible = self._expanded(self.feasible, bins)
        self.coarse = self._expanded(self.coarse, bins)

    def _constraint(self, off, lo, hi):
        return (off - lo + self.slack) % self.period < min(self.period, hi - lo + 2 * self.slack)

    def _diagnostic_view(self, t, off, cells):
        """Return a learned view index, or None. Never inspect digit VALUES.

        Three independent rotations with an unambiguous coarse phase must
        agree on the exact unreadable-cell mask. Mixed evidence disables that
        mask. Missing cell boundaries, mostly blank frames and new masks abstain.
        """
        if not cells or not 3 <= len(cells) <= 32:
            return None
        mask = tuple(not (isinstance(c, str) and len(c) == 1 and c.isdigit())
                     for c in cells)
        if not 2 <= sum(mask) <= len(mask) - 3:
            return None
        possible = off[self.coarse]
        certain = [i for i in range(1, len(self.dwells))
                   if possible.size and np.all((possible >= self.edges[i] + self.slack)
                                              & (possible < self.edges[i + 1] - self.slack))]
        evidence = self._signatures.get(mask)
        if evidence is None:
            if len(self._signatures) >= 128:
                return None
            evidence = self._signatures[mask] = {}
        if len(certain) == 1:
            i = certain[0]
            count, last = evidence.get(i, (0, -math.inf))
            if t - last >= 0.8 * self.period:
                evidence[i] = (count + 1, t)
        if len(evidence) == 1:
            i, (count, _) = next(iter(evidence.items()))
            if count >= 3 and np.any(self._constraint(possible, self.edges[i], self.edges[i + 1])):
                return i
        return None

    def observe(self, t, numeric, cells=None):
        if self.last_obs is not None:
            self._dilate(self.base_blur + self.drift * max(0.0, t - self.last_obs))
        off = self._offsets(t)
        broad = (self._constraint(off, 0.0, self.dwell) if numeric else
                 self._constraint(off, self.dwell, self.period))
        coarse = self.coarse & broad
        if not coarse.any():
            # Relearn after a phase/firmware discontinuity; old identities
            # must not keep steering retries after the broad model resets.
            self._signatures.clear()
        self.coarse = coarse if coarse.any() else broad.copy()
        view = 0 if numeric else self._diagnostic_view(t, off, cells)
        consistent = broad if view is None else self._constraint(off, self.edges[view], self.edges[view + 1])
        new = self.feasible & consistent
        if view not in (None, 0) and not new.any() and (self.feasible & broad).any():
            # Identity is weaker evidence than the observed numeric/not-numeric
            # distinction. On a conflict, forget the learned masks and abstain.
            self._signatures.clear()
            view, consistent = None, broad
            new = self.feasible & broad
        if new.any():
            self.feasible = new
            self._clean += 1
            if self._clean_since is None:
                self._clean_since = t
            if (self.decay_observations > 0 and self._clean >= self.decay_observations
                    and t - self._clean_since >= 3600.0):
                self.drift = max(self.default_drift, self.drift / 2.0)
                self._clean, self._clean_since = 0, t
        else:
            self.feasible = consistent
            self.drift = min(max(self.default_drift, self.drift * 2.0), 0.01)
            self.contradictions += 1
            self._counts["contradictions"] += 1
            self._clean, self._clean_since = 0, t
        self.last_obs = t
        return view

    def note_lead(self, lead_sec):
        """EMA of start-to-kept-GET-midpoint delay, excluding OCR/flash-off."""
        if lead_sec is not None and 0.0 <= lead_sec < 10.0:
            self.lead = 0.8 * self.lead + 0.2 * lead_sec

    def _arc(self):
        """Smallest circular arc (start_sec, width_sec) covering feasible φ."""
        idx = np.flatnonzero(self.feasible)
        if idx.size == 0 or idx.size == self.n:
            return None
        gaps = np.diff(np.concatenate([idx, [idx[0] + self.n]]))
        j = int(np.argmax(gaps))
        return idx[(j + 1) % idx.size] * self.res, (self.n - gaps[j] + 1) * self.res

    def _predicted_arc(self, t):
        arc = self._arc()
        if arc is None:
            return None
        pad = self._blur_remainder + self.drift * max(0.0, t - (self.last_obs if self.last_obs is not None else t))
        return (arc[0] - pad) % self.period, arc[1] + 2 * pad

    def confident(self):
        arc = self._arc()
        return arc is not None and arc[1] + 2 * self.margin <= self.dwell

    def explore_start(self, earliest):
        """Stagger probes to break interval/rotation phase locking."""
        self.start_source = "exploring"
        self._explore = (getattr(self, "_explore", 0.0) + 0.382 * self.period) % (0.5 * self.period)
        return earliest + self._explore

    def next_start(self, earliest):
        """Schedule a start, adding lead to predict exposure, subtracting it
        implicitly via the wait. Forecast BOTH arc edges through the latest
        possible exposure (including one rotation of waiting)."""
        arc = self._predicted_arc(earliest + self.lead + self.period)
        if arc is None:
            return None
        a, w = arc
        lo, hi = w + self.margin, self.dwell - self.margin
        if lo > hi:
            return None
        off = (earliest + self.lead - a) % self.period
        wait = 0.0 if lo <= off <= hi else ((lo + hi) / 2.0 - off) % self.period
        self.start_source = "synced"
        return earliest + wait

    def begin_cycle(self, now):
        self._counts["cycles"] += 1
        self._counts["explore_probes"] += self.start_source == "exploring"
        if self._summary_since is None:
            self._summary_since = now
        return self.start_source

    def first_attempt(self, t, label, source, log):
        """Log prediction BEFORE lead/phase updates can hide a bad prediction."""
        self._counts["first_numeric"] += label == "numeric"
        if label == "wrong_view":
            self._counts["wrong_synced" if source == "synced" else "wrong_exploring"] += 1
        if label not in ("wrong_view", "parse_failed", "align_failed"):
            return
        arc = self._predicted_arc(t)
        a, w = arc if arc is not None else (math.nan, self.period)
        offset = (t - a - w / 2.0) % self.period if arc is not None else math.nan
        log.info("LCD first_attempt view=%s source=%s offset=%.3fs arc_start=%.3fs "
                 "arc_width=%.3fs lead=%.3fs drift=%.6f",
                 label, source, offset, a, w, self.lead, self.drift)

    def summary(self, now, log):
        if self._summary_since is None or now - self._summary_since < 3600.0:
            return
        arc = self._predicted_arc(now)
        log.info("LCD hourly cycles=%d first_numeric=%d wrong_view_synced=%d "
                 "wrong_view_exploring=%d explore_probes=%d contradictions=%d "
                 "arc_width=%.3fs lead=%.3fs drift=%.6f",
                 *self._counts.values(), arc[1] if arc else self.period, self.lead, self.drift)
        self._counts = dict.fromkeys(self._counts, 0)
        self._summary_since = now


def compose_integer(digit_obs, frac, thr_up, thr_dn, prev_int_str=None):
    """
    digit_obs: list of tuples [(full, top, bottom), ...] left->right
    frac: smooth progress in [0..1) from the ×0.1 dial (not the published fraction)
    prev_int_str: previous integer zero-padded to len(digit_obs)
    """
    n = len(digit_obs)
    prev_digits = (
        [int(c) for c in prev_int_str]
        if prev_int_str and prev_int_str.isdigit() and len(prev_int_str) == n
        else [None] * n
    )

    resolved = [0] * n
    # lower = value from less-significant positions scaled to [0..1)
    # start with the smooth tenths progress
    lower = frac

    for pos in range(n - 1, -1, -1):           # from rightmost to leftmost
        full, top, bot = digit_obs[pos]
        progress = clip01(lower)               # what fraction of carry-in we have for this digit
        prev = prev_digits[pos] if prev_digits[pos] is not None else None
        chosen = decide_digit(bot, top, full, progress, thr_up, thr_dn, prev)
        resolved[pos] = chosen
        # carry ripple for the next (more significant) digit
        lower = (chosen + lower) / 10.0

    return "".join(str(d) for d in resolved), resolved

class MqttClient:
    """MQTT publisher with HA discovery, an LWT and an availability topic.

    Paho's network thread (loop_start) owns connecting and reconnecting: the
    first connect is connect_async(), so a broker that is down at startup is
    retried by paho with backoff (reconnect_delay_set). The main loop never
    calls reconnect()/connect() itself — two owners raced and reset sockets.

    Availability: the broker publishes the retained LWT "offline" when the
    connection drops uncleanly; `set_available()` publishes "online"/"offline"
    (retained, QoS 1) when freshness changes; every (re)connect republishes
    discovery and then the current availability.
    """
    def __init__(self,cfg,log):
        self.cfg=cfg; self.log=log
        self.client=mqtt.Client(
            client_id=cfg.mqtt_client_id,
            clean_session=True,
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,)
        if cfg.mqtt_username: self.client.username_pw_set(cfg.mqtt_username,cfg.mqtt_password)
        self.availability_topic = (getattr(cfg, "mqtt_availability_topic", "")
                                   or f"{cfg.mqtt_main_topic}/status")
        self.available = False
        try:
            self.client.will_set(self.availability_topic, "offline", qos=1, retain=True)
            self.client.reconnect_delay_set(min_delay=1, max_delay=60)
        except Exception as e:
            self.log.warning(f"MQTT will/reconnect setup failed: {e}")
        self.connected=False
        self._loop_started=False
        def _on_connect(client, userdata, flags, reason_code, properties=None):
            # reason_code 0 == Success. Anything else means the broker rejected
            # the CONNECT (bad credentials, protocol mismatch, etc). Publishing
            # in that state silently no-ops because `if self.connected:` passes,
            # so keep the flag False on failure.
            if reason_code == 0:
                self.connected = True
                self.log.info(f"MQTT connected rc={reason_code}")
                # Republish HA discovery payloads on every (re)connect. These are
                # retained on the broker so we do NOT need to republish every loop.
                try:
                    self.discovery()
                except Exception as e:
                    self.log.warning(f"MQTT discovery publish failed: {e}")
                # Replace the LWT's retained "offline" (or confirm it) with the
                # current freshness-derived state.
                self._publish_availability()
            else:
                self.connected = False
                self.log.error(f"MQTT connect rejected rc={reason_code}")

        def _on_disconnect(client, userdata, disconnect_flags, reason_code, properties=None):
            self.connected = False
            self.log.warning(f"MQTT disconnected rc={reason_code}")

        self.client.on_connect = _on_connect
        self.client.on_disconnect = _on_disconnect
    def _ensure_loop(self):
        if not self._loop_started:
            try:
                self.client.loop_start()
                self._loop_started = True
            except Exception as e:
                self.log.error(f"MQTT loop_start failed: {e}")
    def connect(self):
        try:
            self.client.connect_async(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=30)
        except Exception as e:
            self.log.error(f"MQTT connect failed: {e}")
        self._ensure_loop()
    def publish(self,t,p,retain=False,qos=0):
        if self.connected: self.client.publish(t,p,retain=retain,qos=qos)
    def ensure_connection(self):
        """Kept for callers; paho's loop thread owns reconnection."""
        self._ensure_loop()
    def _publish_availability(self):
        self.publish(self.availability_topic,
                     "online" if self.available else "offline", retain=True, qos=1)
    def set_available(self, available):
        available = bool(available)
        if available == self.available:
            return
        self.available = available
        if available:
            self.log.info("Availability -> online")
        else:
            self.log.warning("Availability -> offline (no accepted reading for >= %ss)",
                             getattr(self.cfg, "mqtt_stale_after_sec", "?"))
        self._publish_availability()
    def _availability(self):
        """Discovery fields shared by the measurements.

        `expire_after` is HA's own check: every accepted reading republishes
        the value, so silence means the service hangs while paho's thread
        still keeps the connection (and "online") alive.
        """
        out = {"availability_topic": self.availability_topic,
               "payload_available": "online",
               "payload_not_available": "offline"}
        stale = float(getattr(self.cfg, "mqtt_stale_after_sec", 0) or 0)
        if stale > 0:
            slowest = max(getattr(self.cfg, "interval_sec", 0),
                          getattr(self.cfg, "quiet_interval_sec", 0))
            out["expire_after"] = int(max(1.5 * stale, 5 * slowest))
        return out
    def close(self, timeout=2.0):
        """Say "offline" and disconnect, so no last will is needed."""
        try:
            if self.connected:
                self.available = False
                info = self.client.publish(self.availability_topic, "offline", retain=True, qos=1)
                info.wait_for_publish(timeout)
            self.client.disconnect()
            self.client.loop_stop()
        except Exception as e:
            self.log.warning(f"MQTT close failed: {e}")
    def discovery(self):
        base = self.cfg.mqtt_main_topic
        pre  = self.cfg.ha_discovery_prefix

        total = {
            "name": "Water Total",
            "state_topic": f"{base}/main/value",
            "unit_of_measurement": "m³",
            # Net register: the meter is bidirectional and corrections can
            # lower it, so "total" (dips are legitimate) not total_increasing.
            "state_class": "total",
            "device_class": "water",
            "unique_id": "water_total_macocr",
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
            **self._availability(),
        }
        rate = {
            "name": "Water Rate",
            "state_topic": f"{base}/main/rate",
            "unit_of_measurement": "m³/min",
            "state_class": "measurement",
            "unique_id": "water_rate_macocr",
            **self._availability(),
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        rate_lpm = {
            "name": "Water Rate L/min",
            "state_topic": f"{base}/main/rate_lpm",
            "unit_of_measurement": "L/min",
            "state_class": "measurement",
            "unique_id": "water_rate_lpm_macocr",
            **self._availability(),
            "icon": "mdi:water-pump",
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        self.publish(f"{pre}/sensor/water_total/config",json.dumps(total),retain=True, qos=1)
        self.publish(f"{pre}/sensor/water_rate/config",json.dumps(rate),retain=True, qos=1)
        self.publish(f"{pre}/sensor/water_rate_lpm/config", json.dumps(rate_lpm), retain=True, qos=1)

        # Digital meters publish an on-meter instantaneous flow in m³/h directly
        # (no need to infer it from deltas). Advertise the sensor only when
        # (a) we're in digital mode AND (b) a flow ROI is actually configured —
        # some installs capture only the total line because of flash glare.
        digital_flow_tracked = (
            getattr(self.cfg, "meter_type", "mechanical") == "digital"
            and flow_tracked(self.cfg)
        )
        if digital_flow_tracked:
            flow_m3h = {
                "name": "Water Flow",
                "state_topic": f"{base}/main/flow_m3h",
                "unit_of_measurement": "m³/h",
                "state_class": "measurement",
                "device_class": "volume_flow_rate",
                "unique_id": "water_flow_m3h_macocr",
            **self._availability(),
                "icon": "mdi:water-pump",
                "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
            }
            self.publish(f"{pre}/sensor/water_flow_m3h/config", json.dumps(flow_m3h), retain=True, qos=1)

        cam = {
            "name": self.cfg.overlay_camera_name,
            "topic": self.cfg.overlay_camera_topic,
            "encoding": "",    # we publish raw JPEG bytes
            "unique_id": self.cfg.overlay_camera_unique_id,
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        self.publish(f"{pre}/camera/water_overlay/config", json.dumps(cam), retain=True, qos=1)

def alignment_quality_ok(M, inlier_mask, n_good, shape_hw, cfg):
    """RANSAC fit gate: enough inliers, a sane inlier ratio, bounded shift."""
    inliers = int(np.count_nonzero(inlier_mask)) if inlier_mask is not None else 0
    if inliers < getattr(cfg, "min_inliers", 25):
        return False
    if n_good <= 0 or inliers / n_good < getattr(cfg, "min_inlier_ratio", 0.5):
        return False
    h, w = shape_hw
    frac = getattr(cfg, "max_translation_frac", 0.10)
    if abs(float(M[0, 2])) > frac * w or abs(float(M[1, 2])) > frac * h:
        return False
    return True


class Aligner:
    def __init__(self,cfg,log):
        self.cfg=cfg; self.log=log
        self.ref_img=None; self.ref_gray=None; self.mask=None
        self.kpR=None; self.descR=None
        self.orb=cv2.ORB_create(nfeatures=self.cfg.nfeatures)
    def ensure_reference(self,img):
        if self.ref_img is not None: return True
        p=os.path.expanduser(self.cfg.reference_path)
        if os.path.exists(p):
            self.ref_img=cv2.imread(p,cv2.IMREAD_COLOR)
            if self.ref_img is None: self.log.error("Cannot read reference"); return False
        else:
            os.makedirs(os.path.dirname(p),exist_ok=True)
            cv2.imwrite(p,img); self.ref_img=img.copy()
            self.log.info(f"Saved first frame as reference: {p}")
        self.ref_gray=cv2.cvtColor(self.ref_img,cv2.COLOR_BGR2GRAY)
        self._build_mask(self.ref_img.shape[1], self.ref_img.shape[0])
        self.kpR,self.descR=self.orb.detectAndCompute(self.ref_gray,self.mask)
        return True
    def _build_mask(self,W,H):
        if not self.cfg.use_mask: self.mask=None; return
        m=np.zeros((H,W),dtype=np.uint8)
        for x,y,w,h in self.cfg.anchor_rois:
            ax,ay,aw,ah=int(x*W),int(y*H),int(w*W),int(h*H)
            cv2.rectangle(m,(ax,ay),(ax+aw,ay+ah),255,-1)
        self.mask=m
    def align(self,img):
        if not self.ensure_reference(img): return img,None,False
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        # The mask is sized for the reference frame. If the incoming frame has
        # a different shape (e.g. ESP32 resolution changed), cv2.detectAndCompute
        # would raise; detect a shape mismatch and fall through without a mask
        # rather than crash.
        mask = self.mask
        if mask is not None and mask.shape[:2] != gray.shape[:2]:
            self.log.warning(
                f"Incoming frame {gray.shape[:2]} != reference {mask.shape[:2]}; "
                "aligning without anchor mask this cycle"
            )
            mask = None
        kpC,descC=self.orb.detectAndCompute(gray,mask)
        if descC is None or self.descR is None or len(kpC)<10 or len(self.kpR)<10: return img,None,False
        bf=cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches=bf.knnMatch(self.descR,descC,k=2)
        good=[p[0] for p in matches if len(p)==2 and p[0].distance < self.cfg.ratio_test*p[1].distance]
        if len(good) < self.cfg.min_matches: return img,None,False
        src=np.float32([ self.kpR[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        dst=np.float32([ kpC[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
        if self.cfg.warp_mode=="similarity":
            M,inl=cv2.estimateAffinePartial2D(dst,src,method=cv2.RANSAC,ransacReprojThreshold=self.cfg.ransac_thresh_px)
        else:
            M,inl=cv2.estimateAffine2D(dst,src,method=cv2.RANSAC,ransacReprojThreshold=self.cfg.ransac_thresh_px)
        if M is None: return img,None,False
        if not alignment_quality_ok(M, inl, len(good), gray.shape[:2], self.cfg):
            return img,None,False
        a,b=M[0,0],M[0,1]; scale=(a*a+b*b)**0.5; rot=math.degrees(math.atan2(b,a))
        if abs(scale-1.0)>self.cfg.max_scale_change or abs(rot)>self.cfg.max_rotation_deg:
            return img,None,False
        aligned=cv2.warpAffine(img,M,(self.ref_img.shape[1],self.ref_img.shape[0]),flags=cv2.INTER_LINEAR)
        if self.cfg.write_debug_aligned:
            cv2.imwrite(os.path.expanduser("~/watermeter/aligned_last.jpg"), aligned)
        return aligned,M,True

def _draw_label(img, text, org, scale, color, thickness, outline_thickness):
    # draw a black outline (stroke) for readability, then the colored text
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def adjust_dial_roi(original_roi, center_offset, W, H, smoothing_alpha=0.3):
    """
    Adjust dial ROI to center it on the detected dial center.
    Uses exponential moving average for smooth adjustments.
    """
    x, y, w, h = original_roi
    dx, dy = center_offset
    
    # Convert offset from ROI coordinates to normalized coordinates
    dx_norm = dx * w / W
    dy_norm = dy * h / H
    
    # Apply smoothing to avoid jitter
    new_x = x + dx_norm * smoothing_alpha
    new_y = y + dy_norm * smoothing_alpha
    
    # Ensure ROI stays within image bounds
    new_x = max(0.0, min(1.0 - w, new_x))
    new_y = max(0.0, min(1.0 - h, new_y))
    
    return [new_x, new_y, w, h]

def _overlay_base(img, cfg, aligned_ok):
    """Shared overlay preamble: copy, compute scales, stamp timestamp and
    alignment-tinted status. Returns (ov, fs, th, o_th, box_th, status_color).
    Used by both the mechanical and digital draw_overlays_* helpers.

    Timestamp is drawn at the BOTTOM-LEFT so it doesn't collide with a
    failure banner rendered later in draw_overlays_digital (the banner sits
    at the top of the image)."""
    ov = img.copy()
    H = ov.shape[0]
    fs = cfg.overlay_font_scale * (H / 480.0)
    th = int(cfg.overlay_font_thickness)
    o_th = int(cfg.overlay_outline_thickness)
    box_th = int(cfg.overlay_line_thickness)
    status_color = (0, 255, 0) if aligned_ok else (0, 0, 255)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _draw_label(ov, timestamp, (10, H - int(8 * fs)), fs * 0.6,
                (255, 255, 255), th, o_th)
    return ov, fs, th, o_th, box_th, status_color


def draw_overlays(img, digits_rois_abs, per_digit_vals, dials_abs, dial_vals, dial_confidences,
                  out_path, aligned_ok, cfg, center_offsets=None, resolved_digits=None):
    ov, fs, th, o_th, box_th, color_digits = _overlay_base(img, cfg, aligned_ok)

    # Digit boxes + labels
    for i, (x, y, w, h) in enumerate(digits_rois_abs):
        cv2.rectangle(ov, (x, y), (x + w, y + h), color_digits, box_th)
        if i < len(per_digit_vals):
            # Show raw OCR value, or fall back to resolved digit if OCR failed
            val = per_digit_vals[i]
            if val in (None, ""):
                # Fall back to resolved digit if available
                val = resolved_digits[i] if resolved_digits and i < len(resolved_digits) else None
            if val is not None:
                _draw_label(ov, f"{val}",
                            (x, max(12, y - 4)), fs, color_digits, th, o_th)

    # Dial boxes + labels with confidence-based coloring
    for i, (x, y, w, h) in enumerate(dials_abs):
        # Color based on confidence: green (high) -> yellow (medium) -> red (low)
        if i < len(dial_confidences):
            conf = dial_confidences[i]
            if conf > 0.7:
                color_dials = (0, 255, 0)  # green
            elif conf > 0.4:
                color_dials = (0, 255, 255)  # yellow
            else:
                color_dials = (0, 0, 255)  # red
        else:
            color_dials = (255, 0, 255)  # magenta (no confidence info)
        
        cv2.rectangle(ov, (x, y), (x + w, y + h), color_dials, box_th)
        
        # Draw center crosshair if we have offset info
        if center_offsets and i < len(center_offsets):
            dx, dy = center_offsets[i]
            cx_abs = int(x + w/2 + dx)
            cy_abs = int(y + h/2 + dy)
            cross_size = 5
            cv2.line(ov, (cx_abs - cross_size, cy_abs), (cx_abs + cross_size, cy_abs), (255, 255, 255), 1)
            cv2.line(ov, (cx_abs, cy_abs - cross_size), (cx_abs, cy_abs + cross_size), (255, 255, 255), 1)
        
        # Label with value and confidence
        if i < len(dial_vals):
            label_text = f"{dial_vals[i]:.2f}"
            if i < len(dial_confidences):
                label_text += f" ({dial_confidences[i]:.0%})"
            
            # Position labels to avoid overlap:
            # - Middle-left dial (index 1): bottom-left, outside the dial box
            # - Middle-right dial (index 2): bottom-right, outside the dial box  
            # - Other dials: above the dial (default)
            num_dials = len(dials_abs)
            if num_dials == 4 and (i == 2 or i == 3):
                # Bottom-left of dial: text right-aligned to left edge of box
                text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, th)[0]
                label_x = x - text_size[0] - 4
                label_y = y + h - 4
                _draw_label(ov, label_text, (label_x, label_y), fs * 0.7, color_dials, th, o_th)
            elif num_dials == 4 and (i == 1 or i == 0):
                # Bottom-right of dial: text left-aligned to right edge of box
                label_x = x + w + 4
                label_y = y + h - 4
                _draw_label(ov, label_text, (label_x, label_y), fs * 0.7, color_dials, th, o_th)
            else:
                # Default: above the dial
                _draw_label(ov, label_text,
                            (x, max(12, y - 4)), fs * 0.7, color_dials, th, o_th)

    if out_path:
        cv2.imwrite(out_path, ov)
    return ov


def draw_overlays_digital(img, total_roi_abs, flow_roi_abs,
                          raw_total_str, raw_flow_str,
                          parsed_total, parsed_flow,
                          aligned_ok, cfg, reason=None,
                          out_path=None, log=None,
                          total_int_roi_abs=None, total_frac_roi_abs=None,
                          raw_total_int_str=None, raw_total_frac_str=None,
                          total_int_digits_abs=None, total_frac_digits_abs=None,
                          flow_digits_abs=None,
                          total_int_digits_chars=None,
                          total_frac_digits_chars=None,
                          flow_digits_chars=None):
    """Overlay for digital LCD meters: one rectangle per configured digit
    ROI, with the recognised digit drawn just outside the box — above for
    total-line digits (int + frac), below for flow-line digits so the
    labels don't collide with each other or with the box they belong to.
    Legacy enclosing ROIs (single-ROI mode, split-ROI enclosing boxes)
    are still drawn as faint outlines so calibration remains visible, but
    without any labels.

    `total_int_digits_chars` / `total_frac_digits_chars` / `flow_digits_chars`
    are per-digit lists of single-char recognition results, same length as
    the corresponding `*_digits_abs` rect lists. A position that OCR
    couldn't read is "" and rendered as a dim "?".

    `reason` is an optional failure tag; when set (and not "ok"), a
    coloured banner is drawn across the top so a rejected cycle looks
    visibly different from a successful one.
    """
    ov, fs, th, o_th, box_th, status = _overlay_base(img, cfg, aligned_ok)
    dim_gray = (140, 140, 140)

    def _faint_outline(roi_abs):
        if roi_abs is None or len(roi_abs) != 4:
            return
        x, y, w, h = roi_abs
        cv2.rectangle(ov, (x, y), (x + w, y + h), dim_gray, 1)

    def _draw_digit_boxes(rects, chars, position):
        """Draw boxes + per-digit labels. `position` is 'above' (label sits
        just above the box, for total digits) or 'below' (for flow)."""
        if not rects:
            return
        chars = chars or []
        for i, (x, y, w, h) in enumerate(rects):
            cv2.rectangle(ov, (x, y), (x + w, y + h), status, box_th)
            ch = chars[i] if i < len(chars) and chars[i] else ""
            label = ch if ch else "?"
            label_color = status if ch else (80, 80, 255)
            tsz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                  fs * 0.9, th)[0]
            tx = x + (w - tsz[0]) // 2
            if position == "above":
                ty = max(tsz[1] + 2, y - 6)
            else:
                ty = min(ov.shape[0] - 4, y + h + tsz[1] + 6)
            _draw_label(ov, label, (tx, ty), fs * 0.9, label_color, th, o_th)

    # Faint enclosing outlines so the user can still see what they
    # calibrated, but without any labels cluttering the image.
    _faint_outline(total_roi_abs)
    _faint_outline(total_int_roi_abs)
    _faint_outline(total_frac_roi_abs)
    _faint_outline(flow_roi_abs)

    # Per-digit boxes with the classified digit above (total) or below (flow).
    _draw_digit_boxes(total_int_digits_abs, total_int_digits_chars, "above")
    _draw_digit_boxes(total_frac_digits_abs, total_frac_digits_chars, "above")
    _draw_digit_boxes(flow_digits_abs, flow_digits_chars, "below")

    if reason and reason != "ok":
        # BGR. Failure banner helps during debugging — e.g. "all cycles giving
        # up" is visually distinct from "service is up and reading normally".
        banner_color = {
            "wrong_view":      (30, 30, 200),    # red
            "parse_failed":    (30, 140, 230),   # orange
            "validate_failed": (30, 180, 230),   # yellow-orange
            "no_frame":        (100, 100, 100),  # gray
        }.get(reason, (30, 30, 200))
        banner_h = max(20, int(28 * fs))
        cv2.rectangle(ov, (0, 0), (ov.shape[1], banner_h), banner_color, -1)
        _draw_label(ov, f"REJECTED: {reason}", (8, int(20 * fs)),
                    fs * 0.85, (255, 255, 255), th, o_th)

    if out_path:
        try:
            cv2.imwrite(out_path, ov)
        except Exception as e:
            if log is not None:
                log.warning("Failed to save overlay to %s: %s", out_path, e)
    return ov


def estimate_total_from_dials(prev_total, frac_pub, cfg):
    """Use dial fractions plus previous reading to infer a sane total.

    Assumes consumption between captures is <1 m³, so at most one rollover.
    """
    if prev_total is None:
        return None

    prev_int = math.floor(prev_total)
    prev_frac = prev_total - prev_int

    # Use configurable thresholds to detect rollover around zero.
    low = min(0.25, max(0.05, cfg.rolling_threshold_down * 2.0))
    high = 1.0 - low

    expected_int = prev_int

    if prev_frac > high and frac_pub < low:
        expected_int += 1  # rollover happened but OCR missed it
    elif prev_frac < low and frac_pub > high:
        expected_int = max(0, expected_int - 1)  # handle rare counter rollbacks

    return expected_int + frac_pub


def build_digit_rois(cfg,W,H):
    x,y,w,h=cfg.digits_window; dw=w/cfg.digits_count; rois=[]; inset=cfg.per_digit_inset
    for i in range(cfg.digits_count):
        sx=x+i*dw; sy=y; sw=dw; sh=h
        rois.append([sx+sw*inset, sy+sh*inset, sw*(1-2*inset), sh*(1-2*inset)])
    return rois


def _equal_subdivide_roi(base_roi, count, inset):
    """Split base_roi into `count` equal-width horizontal cells with `inset`
    fraction shrinkage on edges SHARED with a neighbour cell (inner edges).
    Outer edges — the base ROI's left edge for cell 0, right edge for cell
    N-1, and both the top + bottom edges for every cell — are NOT shrunk,
    so edge glyphs aren't accidentally clipped when the base ROI hugs the
    first/last digit tightly. Returns normalized [x,y,w,h] sub-ROIs.
    """
    x, y, w, h = base_roi
    dw = w / count
    pad_y = h * inset
    subs = []
    for i in range(count):
        left_inset = dw * inset if i > 0 else 0.0
        right_inset = dw * inset if i < count - 1 else 0.0
        sx = x + i * dw + left_inset
        sw = dw - left_inset - right_inset
        subs.append([sx, y + pad_y, sw, h - 2 * pad_y])
    return subs


def _auto_detect_digit_sub_rois(img_path, base_roi, expected_count, inset):
    """Detect digit bounding rects inside `base_roi` using a vertical-pixel
    projection of the binarized crop. Returns a list of `expected_count`
    normalized sub-ROIs sorted left-to-right, or None if detection can't
    reliably identify exactly that many digits (caller should fall back to
    equal subdivision).

    How it works: crop the ROI, Otsu-threshold to binary (digits = white),
    MORPHOLOGICALLY CLOSE horizontally to fill the hollow interior of
    7-segment glyphs (a "0" would otherwise project as two separate runs —
    its left and right vertical strokes — tripping the count check), sum
    "ink" per column, mark columns above 15% of the peak as "in a digit".
    Contiguous ink runs → one digit each; runs below a minimum width are
    discarded as noise. If we get exactly `expected_count` runs we return
    them (with `inset` padding); otherwise None.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
    Hf, Wf = img.shape[:2]
    ax, ay, aw, ah = norm_to_abs(base_roi, Wf, Hf)
    if aw <= 0 or ah <= 0:
        return None
    crop = img[ay:ay + ah, ax:ax + aw]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, thr = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ch, cw = thr.shape
    if cw == 0 or ch == 0:
        return None

    expected_digit_w = max(1, cw // expected_count)
    min_run_w = max(2, cw // (expected_count * 3))

    def _runs_for(binary):
        profile = (binary > 0).sum(axis=0)
        if profile.max() == 0:
            return None
        ink = profile > profile.max() * 0.15
        rs = []
        s = None
        for i, v in enumerate(ink):
            if v and s is None:
                s = i
            elif not v and s is not None:
                rs.append((s, i))
                s = None
        if s is not None:
            rs.append((s, len(ink)))
        return [r for r in rs if r[1] - r[0] >= min_run_w]

    # Pass 1: raw binary. Works when digits are solid rectangles with clear
    # gaps between them (mostly synthetic / cleanly-rendered fonts).
    runs = _runs_for(thr)
    if runs is None:
        return None
    if len(runs) != expected_count:
        # Pass 2: horizontally close the binary so each 7-segment glyph's
        # hollow interior fills in. "0" has two vertical strokes per digit;
        # without closing each "0" projects as TWO runs, inflating the count.
        # Kernel width is 50% of the expected per-digit column — narrower
        # than the gap between adjacent digits so we don't merge them, but
        # wider than a glyph's internal gap.
        kernel_w = max(3, int(expected_digit_w * 0.5))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
        closed = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel)
        runs = _runs_for(closed)
        if runs is None:
            return None
    if len(runs) != expected_count:
        return None

    # Convert crop-pixel rects → full-image normalized sub-ROIs, padded by
    # `inset` on each side to keep some whitespace around each glyph.
    subs = []
    for (x0, x1) in runs:
        w_px = x1 - x0
        pad_x = max(1, int(w_px * inset))
        pad_y = max(1, int(ch * inset))
        px0 = max(0, x0 - pad_x)
        px1 = min(cw, x1 + pad_x)
        py0 = pad_y
        py1 = ch - pad_y
        subs.append([
            (ax + px0) / Wf,
            (ay + py0) / Hf,
            (px1 - px0) / Wf,
            (py1 - py0) / Hf,
        ])
    return subs


def build_digit_sub_rois(img_path, base_roi, expected_count, inset=0.10,
                         auto_detect=True, log=None, label=""):
    """Build normalized sub-ROIs for per-digit OCR.

    When `auto_detect` is True (default), tries to locate each digit's
    bounding box inside `base_roi` via vertical projection so small
    miscalibrations of the outer ROI are self-corrected. Falls back to
    equal subdivision when detection fails or finds the wrong number of
    runs. Returns exactly `expected_count` sub-ROIs either way.

    When `log` is provided, logs which path (auto-detect vs fallback) was
    taken — useful during calibration to tell whether the projection is
    actually helping or silently falling through to equal subdivision.
    """
    if not base_roi or expected_count <= 0:
        return []
    if auto_detect:
        detected = _auto_detect_digit_sub_rois(img_path, base_roi,
                                               expected_count, inset)
        if detected is not None:
            if log is not None:
                log.debug("build_digit_sub_rois[%s]: auto-detect OK (%d digits)",
                          label, expected_count)
            return detected
        if log is not None:
            log.debug("build_digit_sub_rois[%s]: auto-detect failed → "
                      "equal subdivision", label)
    return _equal_subdivide_roi(base_roi, expected_count, inset)


def read_region_individual_digits(ocr, img_path, digit_rois, upscale=1,
                                  crops_dir=None, crops_prefix=None, log=None,
                                  cached_img=None):
    """OCR each ROI in `digit_rois` independently and return the
    concatenation. Unlike `read_region_per_digit`, no subdivision or
    auto-detection happens — each ROI is treated as a user-placed
    single-digit cell with whatever padding the user chose. This is the
    right mode when digits aren't evenly spaced in a base ROI (e.g. a
    mix of wide "8" and narrow "1" glyphs on a 7-segment display where
    any single enclosing box necessarily distributes the spacing
    wrongly).

    Each ROI is OCR'd via `_ocr_digit_upscaled` when `upscale > 1`
    (which also has the line-mode fallback) or `ocr._run` directly
    otherwise. Per-digit logging + debug-crop saving mirror the
    subdivision path so calibration can be cross-referenced the same way.
    """
    if not digit_rois:
        return "", []
    digits = []
    for i, sub in enumerate(digit_rois):
        save_to = None
        if crops_dir is not None and crops_prefix is not None:
            save_to = os.path.join(crops_dir, f"{crops_prefix}_d{i}.jpg")
        # Classical 7-segment pattern classifier — the only path. Reads
        # hollow 7-segment glyphs reliably (which Vision systematically
        # mis-reads as "1"s) and, crucially, returns "" when it's
        # uncertain. Previous versions fell back to Apple Vision on
        # empty 7seg output, but Vision would HALLUCINATE plausible-
        # looking digits for clipped / partial crops (e.g. emit "1" for
        # a crop showing only one vertical edge), which then passed
        # through parsing and produced wrong totals. An empty read
        # failing the regex → retry → we get a clean frame eventually
        # is strictly better than a confidently-wrong digit going live.
        digit = _classify_7seg_from_path(img_path, sub, save_to=save_to,
                                         img=cached_img)
        if log is not None:
            log.debug("individual[%s d%d] roi=[%.4f,%.4f,%.4f,%.4f] → %r",
                      crops_prefix or "?", i,
                      sub[0], sub[1], sub[2], sub[3], digit)
        digits.append(digit or "")
    return "".join(digits), list(digits)


# Canonical 7-segment patterns. Segment order:
#   (top, top-right, bottom-right, bottom, bottom-left, top-left, middle).
# This is a CLASSICAL OCR approach for seven-segment LCDs — it doesn't
# depend on Apple Vision's text recognizer, which struggles with hollow
# 7-segment glyphs (the vertical strokes of a "0" are read as "|||" →
# "111", and Vision sometimes refuses to emit anything at all on isolated
# single-character crops).
_SEVEN_SEG_PATTERNS = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}


def _ink_fraction(bw, y0, y1, x0, x1):
    """Fraction of INK pixels (0 = ink, 255 = background) in the rect."""
    y0 = max(0, int(y0)); y1 = min(bw.shape[0], int(y1))
    x0 = max(0, int(x0)); x1 = min(bw.shape[1], int(x1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = bw[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0
    return float((region == 0).sum()) / region.size


def _drop_decimal_point(crop_bw):
    """Erase the LCD's decimal point from a binarized cell (0 = ink).

    The point sits at a digit's foot, 1-3 px from a lit bottom-left segment.
    The dilation in `_isolate_main_digit` merged the two, which stretched the
    glyph box below the baseline: the bottom-bar probe then covered empty rows
    and 0, 2, 6 and 8 became unreadable (682 of 685 parse failures, Nov-Dec
    2026), or an 8 came out as a 3. A point is a compact blob low in the cell
    and off to one side; a segment is far longer.
    """
    h, w = crop_bw.shape
    num, labels, stats, centers = cv2.connectedComponentsWithStats(255 - crop_bw, connectivity=8)
    if num <= 2:
        return crop_bw      # nothing but (at most) the digit itself
    out = crop_bw
    for i in range(1, num):
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > 0.22 * h:
            continue
        cx, cy = centers[i]
        if cy > 0.70 * h and not 0.25 * w < cx < 0.75 * w:
            if out is crop_bw:
                out = crop_bw.copy()
            out[labels == i] = 255
    return out


def _isolate_main_digit(crop_bw):
    """Return a version of `crop_bw` where only the largest ink CLUSTER
    (the real digit) is preserved; neighbouring-digit slivers and
    isolated noise blobs elsewhere in the crop are erased. The result
    is CROPPED to the cluster's bounding box so segment-position math
    in `classify_7seg` aligns regardless of where the digit sat in the
    original crop.

    7-segment glyphs are made of multiple disconnected strokes (e.g. a
    "0" has no pixel-level connection between its six segments), so a
    naive connected-components pass would find each stroke as a
    separate component. We dilate the binary-inverse by a small kernel
    before labelling so nearby strokes merge into one cluster — a
    single "digit blob" — and the largest blob wins. The mask is then
    projected back onto the ORIGINAL (un-dilated) crop so segment-ink
    fractions stay accurate.

    Returns None if no ink meets the minimum size threshold.
    """
    crop_bw = _drop_decimal_point(crop_bw)
    h_crop, w_crop = crop_bw.shape
    inv = 255 - crop_bw
    # Dilate by ~15% of the crop's smaller dimension — enough to bridge
    # the typical gap between adjacent 7-segment strokes without bridging
    # the gap to a neighbouring digit's ROI bleed. The height bounds it from
    # below: a cell a few px narrower must not drop the kernel to a size that
    # leaves a "0" in pieces.
    k = max(3, min(h_crop, w_crop) // 7, h_crop // 13)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dilated = cv2.dilate(inv, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
    if num <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return None
    main = int(np.argmax(areas)) + 1
    if stats[main, cv2.CC_STAT_AREA] < 8:
        return None
    x = int(stats[main, cv2.CC_STAT_LEFT])
    y = int(stats[main, cv2.CC_STAT_TOP])
    w = int(stats[main, cv2.CC_STAT_WIDTH])
    h = int(stats[main, cv2.CC_STAT_HEIGHT])
    # Build the cluster mask, but apply it to the ORIGINAL (un-dilated)
    # ink pixels so segment-ink fractions reflect real stroke coverage.
    mask = (labels == main)
    isolated = np.full_like(crop_bw, 255)
    isolated[mask & (crop_bw == 0)] = 0
    isolated = isolated[y:y + h, x:x + w]
    return isolated


SEVEN_SEG_THRESHOLD = 0.20
# Ink fractions inside this open band are neither clearly lit nor clearly
# dark; the digit is reported unreadable ("") instead of guessed. Measured on
# 616 numeric frames from the live meter (2026-11-04): unlit segments peak at
# 0.061, lit segments bottom out at 0.375.
SEVEN_SEG_AMBIGUOUS = (0.10, 0.30)


def classify_7seg(crop_bw, threshold=SEVEN_SEG_THRESHOLD,
                  ambiguous=SEVEN_SEG_AMBIGUOUS):
    """Classify a binarized single-digit crop via 7-segment pattern lookup.

    `crop_bw` is uint8 grayscale with 0 = ink and 255 = background. The
    function first isolates the LARGEST ink component (erasing any
    neighbouring-digit slivers that bled in from an overlapping ROI)
    and crops to its bounding box, then measures ink fraction in each
    of seven segment regions relative to that bounding box.

    The vertical-segment probes deliberately stay clear of the rows where the
    horizontal bars sit (top 0–18 %, middle 42–58 %, bottom 82–100 %). The
    previous probes spanned rows 10–48 % / 52–90 % and caught the left ends
    of the top and middle bars, so a "3" read 0.13–0.21 ink in the top-left
    probe against a 0.18 threshold and came out as "9" on ~16 % of frames
    (the +60 L / +600 L misreads that trapped prev_total, 2026-10/11).

    Returns a single-char digit string, or "" if no ink is present, the
    crop is too small, any segment is ambiguous, or the detected pattern
    isn't a valid digit.
    """
    if crop_bw is None or crop_bw.size == 0:
        return ""
    h, w = crop_bw.shape
    if h < 8 or w < 4:
        return ""
    if int((crop_bw == 0).sum()) < 4:
        return ""

    # Isolate just the main digit component and size segment regions off
    # its bounding box. This is what makes the classifier robust to
    # neighbour-digit bleed on overlapping user calibrations.
    isolated = _isolate_main_digit(crop_bw)
    if isolated is None:
        return ""
    ih, iw = isolated.shape
    if ih < 8 or iw < 2:
        return ""

    # If the component is distinctly TALLER than WIDE by a large margin,
    # it's almost certainly a "1" — only the two right-side vertical
    # strokes are drawn. Threshold at 3.5 so "3" / "7" (h/w ≈ 2.3 for a
    # standard 7-segment font) aren't misclassified as "1".
    if ih > 0 and iw > 0 and ih / iw >= 3.5:
        return "1"

    y0, y1 = 0, ih
    x0, x1 = 0, iw
    top_band    = (y0,                  y0 + int(ih * 0.18))
    middle_band = (y0 + int(ih * 0.42), y0 + int(ih * 0.58))
    bottom_band = (y0 + int(ih * 0.82), y1)
    left_col    = (x0,                  x0 + int(iw * 0.30))
    right_col   = (x0 + int(iw * 0.70), x1)
    upper_half  = (y0 + int(ih * 0.20), y0 + int(ih * 0.38))
    lower_half  = (y0 + int(ih * 0.62), y0 + int(ih * 0.80))
    inner_x     = (x0 + int(iw * 0.30), x0 + int(iw * 0.70))

    segs = (
        _ink_fraction(isolated, *top_band,    *inner_x),
        _ink_fraction(isolated, *upper_half,  *right_col),
        _ink_fraction(isolated, *lower_half,  *right_col),
        _ink_fraction(isolated, *bottom_band, *inner_x),
        _ink_fraction(isolated, *lower_half,  *left_col),
        _ink_fraction(isolated, *upper_half,  *left_col),
        _ink_fraction(isolated, *middle_band, *inner_x),
    )
    if ambiguous is not None:
        lo, hi = ambiguous
        if any(lo < v < hi for v in segs):
            return ""
    bits = tuple(1 if v > threshold else 0 for v in segs)
    return _SEVEN_SEG_PATTERNS.get(bits, "")


def _classify_7seg_from_path(img_path, sub_roi, save_to=None, img=None):
    """Crop `sub_roi` out of the full image and run the 7-segment
    classifier. `img` may be a pre-loaded BGR ndarray; when supplied we
    skip the `cv2.imread` step entirely. Passing the image in is the
    right move when classifying many digits from the same frame — a
    typical cycle does ~14 classifications, and loading the JPEG once
    per attempt instead of per-digit avoids ~40 redundant disk reads
    and JPEG decodes per cycle.

    Returns a single-char digit or "".

    If `save_to` is set, writes the binarized single-digit crop there so
    the debug overlay can show what the classifier saw.
    """
    if img is None:
        img = cv2.imread(img_path)
    if img is None:
        return ""
    H, W = img.shape[:2]
    x, y, w, h = norm_to_abs(sub_roi, W, H)
    if w <= 0 or h <= 0:
        return ""
    # Minimal inside-trim so a slightly-overlapping user calibration
    # doesn't bleed a neighbouring digit's edge into the crop, but
    # large enough to keep the glyph's own outer strokes inside. For
    # 7-segment glyphs the outer strokes sit right at the cell edge, so
    # aggressive trimming (e.g. 10%+) risks clipping a "0"'s left
    # vertical stroke and collapsing the pattern to "7".
    trim_x = int(w * 0.04)
    trim_y = int(h * 0.04)
    x2 = x + trim_x
    y2 = y + trim_y
    w2 = max(1, w - 2 * trim_x)
    h2 = max(1, h - 2 * trim_y)
    crop = img[y2:y2 + h2, x2:x2 + w2]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Make sure ink is 0 and background is 255 regardless of Otsu polarity.
    if bw.mean() < 127:
        bw = cv2.bitwise_not(bw)
    if save_to is not None:
        ensure_dir(os.path.dirname(save_to))
        cv2.imwrite(save_to, bw)
    return classify_7seg(bw)


def _ocr_digit_upscaled(ocr, img_path, sub_roi, factor, save_to=None):
    """Crop `sub_roi` out of `img_path`, upscale it by `factor`× with cubic
    interpolation, write to a temp file, and run single-digit OCR on the
    upscaled crop. Optionally also save the upscaled crop to `save_to`
    for debugging. Returns the single-digit string (or "" on failure).

    Upscaling addresses Vision's minimum-feature-size behaviour: a tight
    7-segment digit crop can be below the recognizer's threshold, so
    enlarging 2–4× with smooth interpolation gives Vision a bigger glyph
    on similarly-blurred edges, which it handles far better than the
    pixel-hinted original.

    When digit mode (single-character) returns nothing, a line-mode
    fallback reruns OCR on the same upscaled crop via Vision's line
    recognizer (which uses both .fast AND .accurate and is more tolerant
    of isolated glyphs) and takes the first digit of the result. This
    catches cases where Vision refuses to emit anything for a lone
    character in digit mode but happily reads it in line mode.
    """
    img = cv2.imread(img_path)
    if img is None:
        return ""
    H, W = img.shape[:2]
    x, y, w, h = norm_to_abs(sub_roi, W, H)
    if w <= 0 or h <= 0:
        return ""
    # Shrink 10% on each side (inward) before cropping. Defends against
    # user-calibrated ROIs that slightly overlap neighbouring digits;
    # without this, each crop contains a sliver of the next digit's edge
    # and Vision sees "0|0|0|" instead of a clean "0", which throws off
    # the recognizer even under the 3x-tiling trick below.
    trim_x = int(w * 0.10)
    trim_y = int(h * 0.05)
    x2 = x + trim_x
    y2 = y + trim_y
    w2 = max(1, w - 2 * trim_x)
    h2 = max(1, h - 2 * trim_y)
    crop = img[y2:y2 + h2, x2:x2 + w2]
    if crop.size == 0:
        return ""
    new_w = max(1, int(w2 * factor))
    new_h = max(1, int(h2 * factor))
    up = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    # Binarize: 7-segment glyphs are dark-ish ink on gray LCD background, a
    # palette very different from printed text Vision was trained on.
    # Otsu threshold flips it to stark black-on-white, which matches the
    # training distribution and dramatically improves recognition.
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY) if up.ndim == 3 else up
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # After Otsu, "ink" is whichever class is the minority. Our LCD glyphs
    # are darker than the background, so after THRESH_BINARY with Otsu the
    # ink becomes 0 (black), which is what we want for black-on-white
    # output. If Otsu happens to produce the opposite polarity (white ink
    # on black background), invert so we always feed Vision black-on-white.
    if bw.mean() < 127:
        bw = cv2.bitwise_not(bw)
    up3 = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    # TILE 3 copies side-by-side with small gaps on a white canvas.
    # Apple Vision's text DETECTION stage treats a single isolated glyph
    # as noise; three identical copies look like a number and activate
    # the recognizer. The Swift digit-mode extractor grabs the first
    # character — all three copies are identical so first == correct.
    copies = 3
    gap_px = max(4, new_w // 6)
    margin_px = max(4, new_h // 6)
    canvas_w = copies * new_w + (copies - 1) * gap_px + 2 * margin_px
    canvas_h = new_h + 2 * margin_px
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    for i in range(copies):
        x0 = margin_px + i * (new_w + gap_px)
        canvas[margin_px:margin_px + new_h, x0:x0 + new_w] = up3
    up = canvas
    temp_path = img_path + ".digit.jpg"
    cv2.imwrite(temp_path, up)
    if save_to is not None:
        ensure_dir(os.path.dirname(save_to))
        cv2.imwrite(save_to, up)
    result = ocr._run(temp_path, [0.0, 0.0, 1.0, 1.0], "full")
    if not result:
        line = ocr.read_line(temp_path, [0.0, 0.0, 1.0, 1.0]) or ""
        digits = "".join(c for c in line if c.isdigit())
        if digits:
            result = digits[0]
    return result


def read_region_per_digit(ocr, img_path, base_roi, digit_count, inset=0.10,
                          auto_detect=True, upscale=1,
                          crops_dir=None, crops_prefix=None, log=None):
    """OCR a line region digit-by-digit and return the concatenated string.

    Builds sub-ROIs (auto-detected when possible, else equal subdivision),
    calls the single-digit OCR mode on each, and joins the outputs. More
    robust than line OCR for LCDs where Vision's line recognizer drops
    narrow glyphs or flips rotation-ambiguous small digits — every sub-ROI
    is a one-character classification with no line-segmentation involved.

    `upscale` (default 1) scales each sub-ROI crop by that factor before
    OCR — useful when Vision's text detector ignores crops below its
    minimum-feature-size threshold.

    `crops_dir` + `crops_prefix`: when set, write each per-digit input
    crop to `{crops_dir}/{crops_prefix}_d{i}.jpg` for visual debugging.
    `log`: when set, info-log each call's sub-ROI coords and OCR result
    so the text log can be cross-referenced with the saved crops.

    Returns "" (not None) if the ROI is empty or digit_count <= 0, so the
    downstream concat / regex match treats it as a failed read rather than
    a crash. Each digit that OCR couldn't read contributes an empty string
    to the join, which naturally shortens the output and fails the strict
    regex on the total/flow parsers.
    """
    if not base_roi or digit_count <= 0:
        return ""
    subs = build_digit_sub_rois(img_path, base_roi, digit_count, inset,
                                auto_detect, log=log, label=crops_prefix or "")
    digits = []
    for i, sub in enumerate(subs):
        save_to = None
        if crops_dir is not None and crops_prefix is not None:
            save_to = os.path.join(crops_dir, f"{crops_prefix}_d{i}.jpg")
        if upscale > 1:
            digit = _ocr_digit_upscaled(ocr, img_path, sub, upscale,
                                        save_to=save_to)
        else:
            digit = ocr._run(img_path, sub, "full") or ""
            if not digit:
                # Line-mode fallback: Vision's line recognizer sometimes
                # finds glyphs the single-digit recognizer refuses to emit.
                line = ocr.read_line(img_path, sub) or ""
                digits_only = "".join(c for c in line if c.isdigit())
                if digits_only:
                    digit = digits_only[0]
            # Save the raw (un-upscaled) crop when requested, so crops on
            # disk always reflect what Vision saw regardless of upscale.
            if save_to is not None:
                img = cv2.imread(img_path)
                if img is not None:
                    H, W = img.shape[:2]
                    x, y, w, h = norm_to_abs(sub, W, H)
                    if w > 0 and h > 0:
                        crop = img[y:y + h, x:x + w]
                        if crop.size > 0:
                            ensure_dir(os.path.dirname(save_to))
                            cv2.imwrite(save_to, crop)
        if log is not None:
            log.debug("per-digit[%s d%d] roi=[%.4f,%.4f,%.4f,%.4f] → %r",
                      crops_prefix or "?", i, sub[0], sub[1], sub[2], sub[3], digit)
        digits.append(digit or "")
    return "".join(digits)


def apply_ocr_preprocess(src_path, dst_path, mode):
    """Apply optional contrast/sharpening preprocessing to an image before
    it's fed to Apple Vision. Returns True if a new file was written at
    dst_path, False if the mode is unrecognized or the source couldn't be
    loaded (caller should fall back to the original image in that case).

    Supported modes:
      - "clahe": Contrast Limited Adaptive Histogram Equalization (grayscale).
        Locally stretches contrast without blowing out highlights. Good for
        7-segment LCDs where a narrow "1" glyph can be lower contrast than
        its taller-stroke neighbours and get dropped by Vision's recognizer.
    """
    if mode == "clahe":
        img = cv2.imread(src_path)
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        out = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(dst_path, out)
        return True
    return False


PHOTO_MAX_SEC = 15.0    # hard limit for receiving one image body


def _read_capped(r, cap, deadline=None):
    """Read a streamed response body, raising if it exceeds `cap` bytes or is
    still arriving at `deadline` (monotonic). The HTTP timeout only bounds the
    pause between two packets."""
    buf = bytearray()
    try:
        for chunk in r.iter_content(chunk_size=65536):
            buf.extend(chunk)
            if len(buf) > cap:
                raise ValueError(f"image body exceeds max_image_bytes={cap}")
            if deadline is not None and time.monotonic() > deadline:
                raise ValueError(f"image body still arriving after {PHOTO_MAX_SEC:.0f} s")
    finally:
        close = getattr(r, "close", None)
        if close:
            close()
    return bytes(buf)


def _never_connected(exc):
    """True when the request cannot have reached the board."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    reason = getattr(exc.args[0], "reason", None) if exc.args else None
    return type(reason).__name__ in ("NewConnectionError", "ConnectTimeoutError")


def _fetch_jpeg(cfg, session, log, stamp=None):
    """Return the raw JPEG bytes of one flash-lit frame; raises on HTTP failure.

    When `stamp` is a dict, stamp["t_frame"] is set to the time.monotonic()
    midpoint from starting the kept GET to receiving its headers (stream=True).
    This is a host-side exposure proxy, NOT a camera timestamp. A constant
    buffering bias cancels between phase observations and scheduling; variable
    buffering does not. The sync margin must cover that variation plus edge
    jitter. Body transfer, flash-off and OCR are deliberately excluded. Do not
    move this stamp to the end of the transfer without camera timing evidence.
    """
    base = cfg.esp32_base_url.rstrip("/")
    timeout = (cfg.esp32_connect_timeout_sec, cfg.image_timeout)
    if cfg.esp32_capture_mode != "esphome":
        t_a = time.monotonic()
        r = session.get(base + "/capture_with_flashlight", timeout=timeout, stream=True)
        r.raise_for_status()
        if stamp is not None:
            stamp["t_frame"] = (t_a + time.monotonic()) / 2.0
        return _read_capped(r, cfg.max_image_bytes, t_a + PHOTO_MAX_SEC)
    snapshot_url = cfg.esp32_snapshot_url or (base + ":8080/")
    maybe_lit = True
    try:
        try:
            session.post(base + cfg.esp32_flash_on_path, timeout=timeout).raise_for_status()
        except requests.RequestException as e:
            maybe_lit = not _never_connected(e)
            raise
        time.sleep(cfg.esp32_flash_settle_sec)
        for _ in range(cfg.esp32_discard_frames):
            session.get(snapshot_url, timeout=timeout).raise_for_status()
        t_a = time.monotonic()
        r = session.get(snapshot_url, timeout=timeout, stream=True)
        r.raise_for_status()
        if stamp is not None:
            stamp["t_frame"] = (t_a + time.monotonic()) / 2.0
        return _read_capped(r, cfg.max_image_bytes, t_a + PHOTO_MAX_SEC)
    finally:
        # Never leave the LEDs on if the snapshot failed. Retry once; never
        # raise. Pointless (2 x timeout) when the board was never reached.
        for attempt in (1, 2) if maybe_lit else ():
            try:
                session.post(base + cfg.esp32_flash_off_path, timeout=timeout).raise_for_status()
                break
            except Exception as e:
                if attempt == 2:
                    log.warning(f"Flash off failed: {e}")


def needs_image_files(cfg):
    """Do the OCR helpers read frames by path? The per-digit classifier works
    on the frame in memory; only Apple Vision needs files."""
    if cfg.meter_type != "digital" or cfg.digital_ocr_preprocess != "none":
        return True
    split = cfg.digital_total_int_digits and cfg.digital_total_frac_digits
    flow_by_path = bool(cfg.digital_flow_roi) and not cfg.digital_flow_digits
    return not split or flow_by_path


class CameraHealth:
    """Reachability of the camera: one line when it is lost, one when it returns."""

    def __init__(self, log, clock=time.monotonic):
        self.log = log
        self.clock = clock
        self.lost_at = None
        self.failures = 0
        self.error = ""

    @property
    def reachable(self):
        return self.lost_at is None

    def ok(self):
        if self.lost_at is not None:
            self.log.warning("Camera is back after %.0f s (%d failed photos, last: %s)",
                             self.clock() - self.lost_at, self.failures, self.error)
        self.lost_at, self.failures, self.error = None, 0, ""

    def failed(self, exc):
        self.failures += 1
        self.error = f"{type(exc).__name__}: {exc}"[:200]
        if self.lost_at is None:
            self.lost_at = self.clock()
            self.log.warning("Capture failed: %s", self.error)
        else:
            self.log.debug("Capture failed: %s", self.error)


def capture_frame(cfg, session, log, stamp=None, health=None):
    """Fetch + decode one JPEG from the ESP32 camera.

    Returns the decoded BGR ndarray on success, or None on HTTP/decode failure.
    A connection the board dropped (it restarted, or an idle keep-alive) is
    retried once at once. Callers own backoff policy (mechanical retries on the
    next loop iteration; run_digital_cycle retries within the same cycle).
    """
    try:
        try:
            content = _fetch_jpeg(cfg, session, log, stamp=stamp)
        except requests.exceptions.ConnectionError as e:
            if _never_connected(e):
                raise
            content = _fetch_jpeg(cfg, session, log, stamp=stamp)
        if not content:
            raise ValueError("empty image body")
        raw = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError("image decode failed")
        if needs_image_files(cfg):
            with open(cfg.image_path, "wb") as f:
                f.write(content)
        if stamp is not None:
            stamp["jpeg"] = content
    except Exception as e:  # includes cv2.error
        if health is not None:
            health.failed(e)
        else:
            log.warning(f"Capture failed: {e}")
        return None
    if health is not None:
        health.ok()
    return raw


class FrameCorpus:
    """Capped folder of raw camera frames that explain a failure.

    Every event worth explaining later (unreadable cell, rejected or corrected
    reading, photos that disagree) keeps its JPEG plus a JSON sidecar with the
    digits, the reason and the total held at the time. A few good frames are
    kept too (one per tenths digit a week, one an hour while water runs), so
    the folder can score a classifier with tools/replay.py. Never raises: a
    full disk must not cost a reading.
    """

    def __init__(self, directory, max_frames=300, log=None):
        self.dir = os.path.expanduser(directory) if directory else ""
        self.max_frames = int(max_frames)
        self.log = log
        self._last = {}     # throttle key -> wall time

    @property
    def enabled(self):
        return bool(self.dir) and self.max_frames > 0

    def save(self, jpeg, reason, ts=None, key=None, every_sec=0.0, **meta):
        """Store one frame. `key` + `every_sec` throttle repeats of one event."""
        if not self.enabled or not jpeg:
            return None
        ts = time.time() if ts is None else ts
        key = key or reason
        last = self._last.get(key)
        if last is not None and 0 <= ts - last < every_sec:
            return None
        try:
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            stem = (datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S")
                    + f"-{int(ts * 1000) % 1000:03d}_{re.sub(r'[^a-z0-9_]+', '_', reason.lower())}")
            path = os.path.join(self.dir, stem + ".jpg")
            with open(path, "wb") as f:
                f.write(jpeg)
            with open(os.path.join(self.dir, stem + ".json"), "w") as f:
                json.dump({"ts": ts, "reason": reason, **meta}, f)
            self._last[key] = ts
            self._prune()
            return path
        except (OSError, TypeError, ValueError) as e:
            if self.log is not None:
                self.log.warning("Corpus frame not saved: %s", e)
            return None

    def save_good(self, jpeg, litres, ts, cells, flowing):
        tenths = litres // 100 % 10
        meta = {"digits": cells, "accepted_l": litres}
        if self.save(jpeg, f"good_{tenths}", ts, every_sec=7 * 86400.0, **meta) is None and flowing:
            self.save(jpeg, "good_flowing", ts, every_sec=3600.0, **meta)

    def _prune(self):
        frames = sorted(n for n in os.listdir(self.dir) if n.endswith(".jpg"))
        for name in frames[:max(0, len(frames) - self.max_frames)]:
            for ext in (".jpg", ".json"):
                try:
                    os.unlink(os.path.join(self.dir, name[:-4] + ext))
                except FileNotFoundError:
                    pass


class ReadingStats:
    """Hourly counters of reading quality, one INFO line an hour."""

    KEYS = ("cycles", "ok", "parse_failed", "wrong_view", "align_failed", "dark_frame",
            "no_frame", "implausible", "resolved", "verified", "disagreed")

    def __init__(self):
        self.counts = dict.fromkeys(self.KEYS, 0)
        self.blank_cells = {}
        self.since = None

    def add(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def blanks(self, cells):
        for i, c in enumerate(cells):
            if not c:
                self.blank_cells[i + 1] = self.blank_cells.get(i + 1, 0) + 1

    def summary(self, now, log):
        if self.since is None:
            self.since = now
        if now - self.since < 3600.0:
            return
        log.info("Reading hourly %s blank_cells=%s",
                 " ".join(f"{k}={v}" for k, v in self.counts.items()),
                 ",".join(f"{c}:{n}" for c, n in sorted(self.blank_cells.items())) or "none")
        self.counts = dict.fromkeys(self.KEYS, 0)
        self.blank_cells = {}
        self.since = now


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
}


def _state_cells(state):
    """Per-digit list of the total (int + frac), or [] without cell boundaries."""
    i, f = state.get("total_int_digits_list") or [], state.get("total_frac_digits_list") or []
    return list(i) + list(f) if i and f else []


def read_digital_frame(cfg, ocr, aligner, frame, log, tag="a1"):
    """Align one frame and read its digit cells / lines.

    Returns a state dict (see run_digital_cycle) whose "reason" is "numeric"
    (total parsed), "align_failed", "wrong_view" or "parse_failed". `tag`
    prefixes the optional debug crops.
    """
    state = dict(_NO_PHOTO, frame=frame, brightness=round(float(np.mean(frame)), 1))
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
    if not is_valid_digital_view(raw_total, raw_flow, cfg):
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
                      corpus=None, stats=None, health=None):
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
        state = read_digital_frame(cfg, ocr, aligner, frame, log, tag)
        state.update({"t_frame": t_frame, "ts": ts, "jpeg": stamp.get("jpeg")})
        state["_lead"] = t_frame - t_start if "t_frame" in stamp else None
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
            step = b["litres"] - a["litres"]
            return 0 <= step <= gate._bound(gate.burst_max_lpm, b["ts"] - a["ts"])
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


def _hhmm_to_min(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h*60 + m

def _in_window_local(now: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    cur = now.hour*60 + now.minute
    start = _hhmm_to_min(start_hhmm)
    end   = _hhmm_to_min(end_hhmm)
    return (start <= cur < end) if start < end else (cur >= start or cur < end)


def reset_state(cfg, new_total, log=None):
    """Overwrite state.json with a fresh starting total, preserving a timestamped
    backup of the previous state. Used after a physical meter swap where the new
    meter's counter reads below the old running total and would otherwise trip
    the monotonic / big_jump_guard protections.

    `new_total=None` stores "no total yet": the next readings that agree become
    the baseline. Storing 0 for a meter that shows 57 m³ would make the gate
    refuse every reading for a day, because 57 m³ can't have flowed since.

    Returns (backup_path_or_None, new_state_dict). Raises ValueError on invalid input.
    """
    if new_total is not None:
        if not math.isfinite(new_total):
            raise ValueError(f"reset total must be finite, got {new_total!r}")
        if new_total < 0:
            raise ValueError(f"reset total must be >= 0, got {new_total!r}")

    ensure_dir(os.path.dirname(cfg.state_path))

    backup_path = None
    if os.path.exists(cfg.state_path):
        ts = datetime.now().strftime("%Y%m%dT%H%M%S")
        backup_path = f"{cfg.state_path}.bak.{ts}"
        # Atomic enough for our purposes — state.json is ~200 bytes.
        with open(cfg.state_path, "rb") as src, open(backup_path, "wb") as dst:
            dst.write(src.read())

    new_state = {
        "total": None if new_total is None else float(new_total),
        "ts": None if new_total is None else time.time(),
        "meter_type": cfg.meter_type,
        "dial_histories": {},
    }
    save_json(cfg.state_path, new_state)
    if os.path.exists(cfg.state_path + ".prev"):
        os.unlink(cfg.state_path + ".prev")     # never fall back to the old meter

    msg = (
        f"Reset state.json: total={new_total} at ts={new_state['ts']}. "
        f"Previous state backed up to {backup_path}." if backup_path
        else f"Reset state.json: total={new_total} at ts={new_state['ts']}. "
             f"No previous state to back up."
    )
    if log is not None:
        log.info(msg)
    print(msg, file=sys.stderr)
    return backup_path, new_state


def _fmt_digits(result):
    chars = (list(result.get("total_int_digits_list") or [])
             + ["."] + list(result.get("total_frac_digits_list") or []))
    if len(chars) > 1:
        return "".join(c or "_" for c in chars)
    return repr(result.get("raw_total"))


def handle_digital_result(cfg, mqttc, gate, stale, result, log, now=None, corpus=None):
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
        dec = gate.evaluate(litres, ts, resolved=bool(result.get("resolved")))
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
            log.info("Publish: total=%.3f m³ rate=%.3f L/min (%s)%s", value_l / 1000.0, rate_lpm,
                     delta, " resolved from " + _fmt_digits(result) if dec.kind == "resolved" else "")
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


EX_CONFIG = 78  # sysexits.h: configuration error
EX_LOCKED = 75  # sysexits.h: try again later (another copy is running)
EX_WATCHDOG = 70  # sysexits.h: internal error; launchd restarts the service


class ServiceLock:
    """One service per state file. Held until the process ends."""

    def __init__(self, path):
        self.path = path
        self._f = None

    def acquire(self, wait_sec=0.0, sleep=time.sleep):
        """True when this process owns the lock. `wait_sec` covers a restart,
        where the old process may still be switching the flash off."""
        ensure_dir(os.path.dirname(self.path) or ".")
        self._f = open(self.path, "a")
        waited = 0.0
        while True:
            try:
                fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                if waited >= wait_sec:
                    self._f.close()
                    self._f = None
                    return False
                sleep(0.5)
                waited += 0.5


class Watchdog(threading.Thread):
    """Ends the process when the main loop stops finishing cycles.

    MQTT runs in paho's own thread, so a hung main loop kept "online" and the
    last total in Home Assistant for ever. launchd restarts the service.
    """

    def __init__(self, limit_sec, on_expire, clock=time.monotonic, poll_sec=10.0):
        super().__init__(name="watchdog", daemon=True)
        self.limit_sec = float(limit_sec)
        self.on_expire = on_expire
        self.clock = clock
        self.poll_sec = poll_sec
        self._last = clock()
        self._halt = threading.Event()

    def beat(self):
        self._last = self.clock()

    def expired(self):
        return self.clock() - self._last > self.limit_sec

    def run(self):
        while not self._halt.wait(self.poll_sec):
            if self.expired():
                self.on_expire(self.clock() - self._last)
                return

    def stop(self):
        self._halt.set()


def _raise_exit(signum, frame):
    """SIGTERM/SIGINT handler: unwind the main thread through every `finally`
    (flash off, MQTT goodbye). A second signal must not interrupt that."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise SystemExit(0)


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
        self.errors = 0
        self._clock_offset = wall() - clock()
        self._mode = None
        self._overlay_key = None
        self._overlay_at = None

    def interval(self):
        """Seconds between cycles right now."""
        cfg = self.cfg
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
            result = run_digital_cycle(self.cfg, self.ocr, self.aligner, self.session, None,
                                       self.log, on_attempt=self._overlay, gate=self.gate,
                                       phase=self.phase, corpus=self.corpus, stats=self.stats,
                                       health=self.health, clock=self.clock, wall=self.wall,
                                       sleep=self.sleep)
            handle_digital_result(self.cfg, self.mqttc, self.gate, self.stale, result, self.log,
                                  now=self.wall(), corpus=self.corpus)
            self.errors = 0
        except Exception:
            self.errors += 1
            self.log.exception("Cycle failed (%d in a row)", self.errors)
            self.mqttc.set_available(not self.stale.is_stale(self.wall()))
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
        if self.gate.pending:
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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log")
    parser.add_argument(
        "--reset-total", type=float, nargs="?", const=math.nan, default=None,
        metavar="VALUE",
        help="Forget the saved total and exit; the next readings that agree become the new "
             "baseline. Use after a physical meter replacement. With VALUE, store that total "
             "instead. Refuses while the service runs: stop it first, or its next reading "
             "would undo the reset.",
    )
    parser.add_argument(
        "--check-config", action="store_true",
        help="Validate the config and exit (0 = OK, 78 = invalid). Touches nothing else.",
    )
    a = parser.parse_args(argv)
    # Validate before logging, MQTT or the network: a bad config is reported
    # with every problem at once and never half-starts the service.
    try:
        cfg = load_config(a.config)
        # --reset-total only edits state.json; the loop requirements don't apply.
        problems = runtime_config_problems(cfg) if a.reset_total is None else []
        if problems:
            raise ConfigError(a.config, problems)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        if a.log and not a.check_config:
            # launchd restarts us and nobody reads stderr; say it in the log too.
            try:
                setup_logging(a.log, 10_000_000, 5)
                logging.getLogger("watermeter").error("Not starting: %s", e)
            except OSError:
                pass
        sys.exit(EX_CONFIG)
    except OSError as e:
        print(f"error: cannot read config {a.config}: {e}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    if a.check_config:
        print(f"config OK: {a.config} ({cfg.meter_type})")
        sys.exit(0)
    ensure_dir(os.path.dirname(cfg.log_path))
    setup_logging(a.log or cfg.log_path, cfg.log_max_bytes, cfg.log_backup_count)
    log = logging.getLogger("watermeter")

    lock = ServiceLock(os.path.join(os.path.dirname(cfg.state_path) or ".", "service.lock"))
    if not lock.acquire(wait_sec=0.0 if a.reset_total is not None else 25.0):
        msg = (f"another copy of the service holds {lock.path}"
               + ("; stop it first (launchctl bootout), reset, then start it again"
                  if a.reset_total is not None else ""))
        print(f"error: {msg}", file=sys.stderr)
        log.error("Not starting: %s", msg)
        sys.exit(EX_LOCKED)

    # Reset branch — runs before any network/MQTT/image processing setup.
    if a.reset_total is not None:
        try:
            reset_state(cfg, None if math.isnan(a.reset_total) else a.reset_total, log)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(2)
        sys.exit(0)

    log.info("Starting watermeter %s (alignment)", VERSION)
    if cfg.meter_type == "digital":
        log.info(
            "Digital config: total_int_roi=%s total_frac_roi=%s total_roi=%s "
            "flow_roi=%s total_regex=%r flow_regex=%r "
            "total_int_digit_count=%d total_frac_digit_count=%d flow_digit_count=%d "
            "total_int_digits=%d total_frac_digits=%d flow_digits=%d "
            "per_digit_inset=%.2f per_digit_auto_detect=%s "
            "ocr_upscale_factor=%d save_ocr_crops=%s ocr_preprocess=%r "
            "max_retries=%d retry_delay_sec=%.1f min_digits=%d",
            bool(cfg.digital_total_int_roi), bool(cfg.digital_total_frac_roi),
            bool(cfg.digital_total_roi), bool(cfg.digital_flow_roi),
            cfg.digital_total_regex.pattern, cfg.digital_flow_regex.pattern,
            cfg.digital_total_int_digit_count, cfg.digital_total_frac_digit_count,
            cfg.digital_flow_digit_count,
            len(cfg.digital_total_int_digits), len(cfg.digital_total_frac_digits),
            len(cfg.digital_flow_digits),
            cfg.digital_per_digit_inset, cfg.digital_per_digit_auto_detect,
            cfg.digital_ocr_upscale_factor, cfg.digital_save_ocr_crops,
            cfg.digital_ocr_preprocess,
            cfg.digital_max_retries, cfg.digital_retry_delay_sec,
            cfg.digital_min_digits,
        )
    state=load_state(cfg.state_path, log)
    prev_total=state.get("total"); prev_ts=state.get("ts")

    # State-schema guard: if the persisted state was produced by a different
    # meter_type, the running totals aren't comparable (mechanical builds totals
    # out of dial fractions; digital reads them directly). Discard prev_total so
    # the first new reading becomes the baseline — the service keeps running
    # rather than refusing to start, since we're under launchd and a crash loop
    # is worse than a one-cycle unknown rate.
    stored_meter_type = state.get("meter_type")
    if stored_meter_type is not None and stored_meter_type != cfg.meter_type and prev_total is not None:
        log.warning(
            "state.json meter_type=%r != config meter_type=%r; discarding prev_total=%r "
            "to avoid cross-contamination. The next reading becomes the new baseline.",
            stored_meter_type, cfg.meter_type, prev_total,
        )
        prev_total = None
        prev_ts = None
        state["total"] = state["ts"] = None

    # Restore dial reading histories from state
    dial_histories = state.get("dial_histories", {})
    for i, d in enumerate(cfg.dials):
        dial_key = f"dial_{i}"
        if dial_key in dial_histories:
            d.reading_history = dial_histories[dial_key]
            log.info(f"Restored {len(d.reading_history)} historical readings for {d.name}")
    
    # discovery() fires automatically from on_connect (see MqttClient._on_connect);
    # no need to invoke it explicitly here or in the loop.
    ocr=VisionOCR(cfg.ocr_bin); mqttc=MqttClient(cfg,log)
    # Availability starts from freshness of the persisted reading, so a quick
    # restart comes back "online" at once and a long-dead one stays "offline".
    stale = StaleTracker(cfg.mqtt_stale_after_sec, prev_ts)
    mqttc.available = not stale.is_stale(time.time())
    mqttc.connect()
    aligner = Aligner(cfg.align, log) if cfg.align.enabled else None
    session=requests.Session()
    signal.signal(signal.SIGTERM, _raise_exit)
    signal.signal(signal.SIGINT, _raise_exit)

    def _hung(idle_sec):
        log.error("No finished cycle for %.0f s; stacks follow, restarting", idle_sec)
        for h in logging.getLogger().handlers:
            stream = getattr(h, "stream", None)
            if stream is not None:
                faulthandler.dump_traceback(file=stream, all_threads=True)
        bye = threading.Thread(target=mqttc.close, daemon=True)
        bye.start()
        bye.join(5.0)           # the MQTT thread may be what hangs
        os._exit(EX_WATCHDOG)

    watchdog = Watchdog(max(300.0, 3.0 * max(cfg.interval_sec, cfg.quiet_interval_sec)), _hung)
    watchdog.start()
    try:
        if cfg.meter_type == "digital":
            service = DigitalService(cfg, log, mqttc, session, state, ocr=ocr, aligner=aligner)
            while True:
                wait = service.step()
                watchdog.beat()
                time.sleep(wait)
        _run_mechanical(cfg, log, ocr, mqttc, stale, aligner, session, prev_total, prev_ts, watchdog)
    finally:
        log.info("Stopping")
        watchdog.stop()
        mqttc.close()


def _run_mechanical(cfg, log, ocr, mqttc, stale, aligner, session, prev_total, prev_ts, watchdog):
    """Endless loop for odometer + dial meters."""
    mode_prev = None
    while True:
        watchdog.beat()
        t0=time.time()
        if cfg.quiet_hours_enabled and _in_window_local(datetime.now(), cfg.quiet_start, cfg.quiet_end):
            target_interval = cfg.quiet_interval_sec
            mode = "quiet"
        else:
            target_interval = cfg.interval_sec
            mode = "normal"
        if mode != mode_prev:
            log.info(f"Sampling mode -> {mode} (interval={target_interval}s)")
            mode_prev = mode
        mqttc.ensure_connection()

        raw = capture_frame(cfg, session, log)
        if raw is None:
            mqttc.set_available(not stale.is_stale(time.time()))
            time.sleep(cfg.retry_backoff_sec); continue

        work=raw; aligned_ok=False
        if aligner is not None:
            work, M, aligned_ok = aligner.align(raw)

        img=work; H,W=img.shape[:2]

        # Dials -> digitized fraction (for PUBLISH) and smooth progress (for ROLLING)
        dial_vals = []
        dial_confidences = []
        center_offsets = []
        dials_abs  = []
        
        for i, d in enumerate(cfg.dials):
            # Use adjusted ROI if available and auto-centering is enabled
            if cfg.auto_center_dials and d.adjusted_roi is not None:
                roi_to_use = d.adjusted_roi
            else:
                roi_to_use = d.roi
            
            ax, ay, aw, ah = norm_to_abs(roi_to_use, W, H)
            dials_abs.append((ax, ay, aw, ah))
            sub = img[ay:ay+ah, ax:ax+aw].copy()
            
            # Get previous reading and history for temporal validation
            prev_reading = d.reading_history[-1] if d.reading_history else None
            history = d.reading_history[-10:] if d.reading_history else []
            
            # Enhanced dial reading with confidence and history
            reading, confidence, center_offset = read_dial(
                sub, 
                zero_angle_deg=float(d.zero_angle_deg), 
                rotation=d.rotation,
                prev_reading=prev_reading,
                history=history
            )
            
            dial_vals.append(reading)
            dial_confidences.append(confidence)
            center_offsets.append(center_offset)
            
            # Update dial tracking data. Gate on confidence so that zero-confidence
            # fallback readings (blank image, total detection failure) don't pollute the
            # history that validate_reading_with_history and predict_expected_reading rely on.
            if confidence > 0.2:
                d.reading_history.append(reading)
                if len(d.reading_history) > 20:  # Keep last 20 readings for trend analysis
                    d.reading_history.pop(0)
            
            # Update average confidence
            if d.avg_confidence == 0.0:
                d.avg_confidence = confidence
            else:
                d.avg_confidence = 0.9 * d.avg_confidence + 0.1 * confidence
            
            # Update center offset with smoothing
            d.center_offset = (
                d.center_offset[0] * 0.7 + center_offset[0] * 0.3,
                d.center_offset[1] * 0.7 + center_offset[1] * 0.3
            )
            
            # Auto-adjust ROI if enabled and we have good confidence
            if cfg.auto_center_dials and confidence > 0.5:
                d.adjusted_roi = adjust_dial_roi(
                    d.roi, 
                    d.center_offset, 
                    W, H, 
                    cfg.center_smoothing_alpha
                )
            
            # Log warnings for low confidence
            if confidence < cfg.min_confidence_threshold:
                log.warning(f"Low confidence ({confidence:.2f}) for dial {d.name} - reading may be inaccurate")
            
            logging.debug(f"DIAL {d.name}: reading={reading:.3f} conf={confidence:.2f} offset={center_offset}")

        # Integer digits from each dial (0..9)
        dial_digits = [int(v) % 10 for v in dial_vals]

        # Fraction to PUBLISH (no double counting)
        frac_pub = sum(d * cfg.dials[i].factor for i, d in enumerate(dial_digits))

        # Smooth progress for integer rolling (0..1) = tenths dial only (robust)
        frac_prog = max(0.0, min(0.9999, (dial_vals[0] % 10)/10.0 + 0.02*((dial_vals[1] % 10)/10.0)))

        # Per-digit OCR
        digit_rois = build_digit_rois(cfg, W, H)
        ocr_img_path = cfg.image_path if not aligned_ok else os.path.expanduser("~/watermeter/aligned_last.jpg")
        obs=[ocr.full_top_bottom(ocr_img_path, r) for r in digit_rois]
        for i, (full, top, bot) in enumerate(obs):
            logging.debug(f"DIGIT{i}: full={full} top={top} bottom={bot}")

        prev_int_str = (f"{int(prev_total):0{cfg.digits_count}d}" if prev_total is not None else None)
        resolved_str, per_digits = compose_integer(obs, frac_prog, cfg.rolling_threshold_up, cfg.rolling_threshold_down, prev_int_str)

        # Raw OCR values for overlay (show what was actually read, not the resolved values)
        raw_ocr_digits = [full for (full, top, bot) in obs]

        try:
            integer = int(resolved_str)
        except (TypeError, ValueError):
            integer = int(prev_int_str) if prev_int_str else 0
        total = float(integer) + float(frac_pub)

        now=time.time()
        eff_guard = effective_big_jump_guard(cfg, prev_ts, now) if prev_total is not None else cfg.big_jump_guard
        if prev_total is not None:
            diff_candidate = total - prev_total
            if abs(diff_candidate) > eff_guard:
                fallback_total = estimate_total_from_dials(prev_total, frac_pub, cfg)
                if fallback_total is not None and abs(fallback_total - prev_total) <= eff_guard:
                    log.warning(
                        "OCR integer jump (Δ=%.3f) exceeds guard; trusting dial fractions",
                        diff_candidate,
                    )
                    total = fallback_total

        publish_total=total
        if prev_total is not None:
            if total + cfg.monotonic_epsilon < prev_total:
                log.warning(f"CLAMP: negative step detected "
                            f"(total={total:.6f} < prev={prev_total:.6f} - eps). Holding previous.")
                publish_total = prev_total
            elif total - prev_total > eff_guard:
                log.warning(f"CLAMP: big jump detected "
                            f"(Δ={total - prev_total:.6f} > guard={eff_guard:.6f}). Holding previous.")
                publish_total = prev_total

        rate=0.0
        if prev_total is not None and prev_ts is not None and now>prev_ts:
            dv=max(0.0, publish_total - prev_total); dt=(now-prev_ts)/60.0; rate=dv/dt if dt>1e-6 else 0.0

        base=cfg.mqtt_main_topic
        # Discovery payloads are retained on the broker; republishing every cycle
        # is pure waste. Initial discovery happens once at startup; if we
        # reconnect, ensure_connection will bring us back and the broker will
        # replay retained config to late subscribers.
        mqttc.publish(f"{base}/main/value", f"{publish_total:.6f}", retain=True, qos=1)
        mqttc.publish(f"{base}/main/rate", f"{rate:.6f}", retain=False)
        rate_lpm = rate * 1000.0
        mqttc.publish(f"{base}/main/rate_lpm", f"{rate_lpm:.3f}", retain=False)

        should_save_overlay = cfg.save_debug_overlays
        should_publish_overlay = getattr(cfg, "overlay_publish_mqtt", True)
        if should_save_overlay or should_publish_overlay:
            out = None
            if should_save_overlay:
                ensure_dir(cfg.debug_dir)
                out = os.path.join(cfg.debug_dir, "overlay_latest.jpg") \
                    if getattr(cfg, "debug_keep_latest_only", True) \
                    else os.path.join(cfg.debug_dir, f"overlay_{int(now)}.jpg")

            digits_abs = [norm_to_abs(r, W, H) for r in digit_rois]
            ov_img = draw_overlays(
                img,
                digits_abs,
                raw_ocr_digits,
                dials_abs,
                dial_vals,
                dial_confidences,
                out,
                aligned_ok,
                cfg,
                center_offsets,
                resolved_digits=per_digits,
            )

            if should_publish_overlay:
                # Publish overlay to the MQTT camera (raw JPEG bytes)
                topic = getattr(cfg, "overlay_camera_topic", f"{cfg.mqtt_main_topic}/debug/overlay")
                jpeg_q = int(getattr(cfg, "overlay_jpeg_quality", 85))
                ok, buf = cv2.imencode(".jpg", ov_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                if ok:
                    mqttc.publish(topic, buf.tobytes(), retain=True)

        prev_total=publish_total; prev_ts=now
        stale.mark_fresh(now); mqttc.set_available(True)

        # Save state including dial histories for persistence across restarts
        dial_histories = {f"dial_{i}": d.reading_history for i, d in enumerate(cfg.dials)}
        save_json(cfg.state_path, {
            "total": prev_total,
            "ts": prev_ts,
            "meter_type": cfg.meter_type,
            "dial_histories": dial_histories
        })

        elapsed = time.time() - t0
        time.sleep(max(0.0, target_interval - elapsed))

if __name__=="__main__": main()
