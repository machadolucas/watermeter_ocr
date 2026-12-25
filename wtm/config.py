"""config.yaml: data classes, loading and validation."""
import difflib
import math
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml

from .parsing import parse_digital_flow, parse_digital_total
from .view_phase import ViewPhase

_DEFAULT_DIGITAL_TOTAL_REGEX = r"^\d{6}\.?\d{3}$"

_DEFAULT_DIGITAL_FLOW_REGEX = r"^\d{2,5}\.?\d{3}$"


def load_yaml(path): return yaml.safe_load(open(path,"r"))


def flow_tracked(cfg) -> bool:
    return bool(cfg.digital_flow_roi) or bool(cfg.digital_flow_digits)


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
    # "snapshot": one GET; the ESPHome board switches its own flash around the photo.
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
    mqtt_discovery:str="components"   # or "device": one device message (wtm/ha_device.py)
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
    # Sample by use: interval_sec while water runs and for active_for_sec after
    # the last litre, idle_interval_sec otherwise. Replaces quiet hours.
    by_use: bool = False
    idle_interval_sec: float = 60.0
    active_for_sec: float = 300.0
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
    # classic: ink-blob classifier. shadow: classic decides, the geometric reader
    # (wtm/glyphs.py, needs layout.json) runs beside it and differences are
    # logged. geometric: the geometric reader decides.
    digital_reader: str = "classic"
    # Find the display again by itself after the camera moved (wtm/relocate.py).
    auto_locate: bool = False
    pose_dir: str = os.path.expanduser("~/watermeter/poses")
    layout_path: str = os.path.expanduser("~/watermeter/layout.json")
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


def load_config(path, on_unknown=None)->Config:
    """Load + validate config.yaml. Raises ConfigError listing every problem.

    `on_unknown`, when given, receives each unknown-key problem instead of it
    being fatal. The running service uses it: after a rollback the older
    program meets settings it doesn't know, and refusing to start would turn a
    bad release into an outage. --check-config and the installer stay strict.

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
    unknown = [p for p in problems if ": unknown key" in p] if on_unknown is not None else []
    if len(problems) > len(unknown):
        raise ConfigError(path, problems)
    raw = _normalize_sections(raw, _CONFIG_SCHEMA)
    try:
        cfg = _build_config(raw)
    except (TypeError, ValueError, re.error) as e:
        raise ConfigError(path, [f"could not build config: {e}"]) from e
    problems = _validate_built(cfg)
    if problems:
        raise ConfigError(path, unknown + problems)
    for p in unknown:
        on_unknown(p)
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
    bu = raw.get("processing", {}).get("by_use", {}) or {}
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
        mqtt_discovery=str(raw.get("mqtt",{}).get("discovery","components")).lower(),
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
        by_use = bool(bu.get("enabled", False)),
        idle_interval_sec = float(bu.get("idle_interval_sec", 60)),
        active_for_sec = float(bu.get("active_for_sec", 300)),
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
        digital_reader = str(dig.get("reader", "classic")).lower(),
        auto_locate = bool((raw.get("alignment", {}) or {}).get("auto_locate", False)),
        pose_dir = os.path.expanduser(raw.get("paths", {}).get("pose_dir", "~/watermeter/poses")),
        layout_path = os.path.expanduser(raw.get("paths", {}).get("layout_path", "~/watermeter/layout.json")),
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
        "by_use": dict.fromkeys(["enabled", "idle_interval_sec", "active_for_sec"]),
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
                           "ha_discovery_prefix", "availability_topic", "stale_after_sec",
                           "discovery"]),
    "paths": dict.fromkeys(["state_path", "ocr_bin", "log_path", "log_max_bytes",
                            "log_backup_count", "layout_path", "pose_dir"]),
    "alignment": dict.fromkeys(["enabled", "reference_path", "use_mask", "anchor_rois",
                                "nfeatures", "ratio_test", "min_matches", "ransac_thresh_px",
                                "max_scale_change", "max_rotation_deg", "warp_mode",
                                "write_debug_aligned", "min_inliers", "min_inlier_ratio",
                                "max_translation_frac", "auto_locate"]),
    "overlay": dict.fromkeys(["font_scale", "font_thickness", "outline_thickness",
                              "line_thickness", "publish_mqtt", "camera_topic", "camera_name",
                              "camera_unique_id", "jpeg_quality", "idle_interval_sec"]),
    "auto_centering": dict.fromkeys(["enabled", "smoothing_alpha", "min_confidence_threshold"]),
    "digital": {
        **dict.fromkeys(["total_regex", "flow_regex", "max_retries", "retry_delay_sec",
                         "min_digits", "ocr_preprocess", "total_int_digit_count",
                         "total_frac_digit_count", "flow_digit_count", "per_digit_inset",
                         "per_digit_auto_detect", "ocr_upscale_factor", "save_ocr_crops",
                         "cycle_budget_sec", "verify_changes", "reader"]),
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
    c.enum("esp32.capture_mode", e.get("capture_mode"), ("ai_on_the_edge", "esphome", "snapshot"))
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
    bu = sec("processing", "by_use")
    c.boolean("processing.by_use.enabled", bu.get("enabled"))
    # Slower than 2 min, the leak rules would no longer see every pause (MAX_GAP_SEC).
    c.num("processing.by_use.idle_interval_sec", bu.get("idle_interval_sec"), lo=1, hi=120)
    c.num("processing.by_use.active_for_sec", bu.get("active_for_sec"), lo=0)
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
    c.enum("mqtt.discovery", m.get("discovery"), ("components", "device"))
    c.num("mqtt.stale_after_sec", m.get("stale_after_sec"), lo=0)

    pa = sec("paths")
    for k in ("state_path", "ocr_bin", "log_path", "layout_path", "pose_dir"):
        c.string(f"paths.{k}", pa.get(k))
    c.num("paths.log_max_bytes", pa.get("log_max_bytes"), lo=1, integer=True)
    c.num("paths.log_backup_count", pa.get("log_backup_count"), lo=0, integer=True)

    al = sec("alignment")
    for k in ("enabled", "use_mask", "write_debug_aligned", "auto_locate"):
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
    c.enum("digital.reader", dg.get("reader"), ("classic", "shadow", "geometric"))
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
