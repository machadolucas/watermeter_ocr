#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Water meter reader (Mac): entry point.

The code lives in the wtm package. Every name is re-exported here, so
`import watermeter` keeps working for the tools, the tests and forks.
"""
from wtm.util import (  # noqa: F401
    save_json,
    setup_logging,
    load_state,
    read_json,
    ensure_dir,
    norm_to_abs,
    clip01,
    _hhmm_to_min,
    _in_window_local,
)
from wtm.config import (  # noqa: F401
    _DEFAULT_DIGITAL_TOTAL_REGEX,
    _DEFAULT_DIGITAL_FLOW_REGEX,
    load_yaml,
    flow_tracked,
    DialConfig,
    AlignConfig,
    Config,
    load_config,
    _build_config,
    ConfigError,
    _CONFIG_SCHEMA,
    _DIAL_KEYS,
    _HHMM,
    _MAX_DIGIT_CELLS,
    _normalize_sections,
    _Checker,
    _validate_raw,
    valid_total_digit_counts,
    valid_flow_digit_counts,
    _fmt_pairs,
    digit_count_problem,
    flow_count_problem,
    _validate_built,
    runtime_config_problems,
)
from wtm.vision import (  # noqa: F401
    VisionOCR,
    _equal_subdivide_roi,
    _auto_detect_digit_sub_rois,
    build_digit_sub_rois,
    _ocr_digit_upscaled,
    read_region_per_digit,
    apply_ocr_preprocess,
)
from wtm.digits import (  # noqa: F401
    read_region_individual_digits,
    _SEVEN_SEG_PATTERNS,
    _ink_fraction,
    _drop_decimal_point,
    _isolate_main_digit,
    SEVEN_SEG_THRESHOLD,
    SEVEN_SEG_AMBIGUOUS,
    classify_7seg,
    _classify_7seg_from_path,
    is_valid_digital_view,
)
from wtm.parsing import (  # noqa: F401
    parse_digital_total,
    parse_digital_flow,
)
from wtm.gate import (  # noqa: F401
    effective_big_jump_guard,
    validate_digital_reading,
    to_litres,
    RateEstimator,
    GateDecision,
    ReadingGate,
    StaleTracker,
)
from wtm.view_phase import (  # noqa: F401
    ViewPhase,
)
from wtm.mqtt_client import (  # noqa: F401
    MqttClient,
)
from wtm.align import (  # noqa: F401
    alignment_quality_ok,
    Aligner,
)
from wtm.overlay import (  # noqa: F401
    _draw_label,
    _overlay_base,
    draw_overlays,
    draw_overlays_digital,
)
from wtm.capture import (  # noqa: F401
    PHOTO_MAX_SEC,
    _read_capped,
    _never_connected,
    _fetch_jpeg,
    needs_image_files,
    CameraHealth,
    capture_frame,
)
from wtm.corpus import (  # noqa: F401
    FrameCorpus,
    ReadingStats,
)
from wtm.digital import (  # noqa: F401
    _NO_PHOTO,
    _state_cells,
    read_digital_frame,
    run_digital_cycle,
    _fmt_digits,
    handle_digital_result,
    DigitalService,
)
from wtm.glyphs import (  # noqa: F401
    Glyph,
    Layout,
    fit_glyph,
    read_glyphs,
)
from wtm.mechanical import (  # noqa: F401
    circular_blend,
    circular_dist,
    detect_dial_markings,
    detect_needle_center,
    detect_dial_center,
    detect_needle_by_color,
    detect_needle_by_lines,
    validate_reading_with_history,
    predict_expected_reading,
    read_dial,
    decide_digit,
    compose_integer,
    adjust_dial_roi,
    estimate_total_from_dials,
    build_digit_rois,
    _run_mechanical,
)
from wtm.app import (  # noqa: F401
    VERSION,
    reset_state,
    EX_CONFIG,
    EX_LOCKED,
    EX_WATCHDOG,
    ServiceLock,
    Watchdog,
    _raise_exit,
    main,
)
import os, time             # noqa: E401,F401  (patched by tests)
import paho.mqtt.client as mqtt  # noqa: F401

if __name__ == "__main__":
    main()
