# Configuration Reference

End-to-end guide to configuring `watermeter_ocr`, including the meter-swap procedure, the interactive calibration tool, and the `--reset-total` flag. Complements the architecture notes in [AGENTS.md](../AGENTS.md) and the user-facing intro in [README.md](../README.md).

## Meter types

`meter.type` selects which reading pipeline runs:

| Value | When to use | Pipeline |
|---|---|---|
| `mechanical` (default) | Traditional meter with 5 odometer digits + 4 red-pointer dials. | Digit OCR + dial-angle reading → `compose_integer` → guards → publish. |
| `digital` | Fully electronic LCD (e.g. Qalcosonic W1). Shows two text lines: total (m³) and instant flow (m³/h). | One cell per digit, read as seven segments with OpenCV (line ROIs: Apple Vision) → regex parse → `ReadingGate` → publish. No dials, no composition. |

Everything below that mentions **dials**, **rolling thresholds**, **auto-centering**, or **`compose_integer`** applies only to mechanical meters. See the [Digital meter](#digital-meter) section for the digital-specific keys and procedure.

## Local development environment

The deployed service is the standalone binary `~/watermeter/bin/watermeter`, which needs no Python. `install.sh` also keeps a virtualenv at `~/watermeter/venv/` — that's where the Python dependencies (cv2, paho-mqtt, requests, yaml, numpy) for the tools are. Running `python3 calibrate.py` or `python3 watermeter.py` with your system Python will fail with `ModuleNotFoundError: No module named 'cv2'`.

The commands in this document have comments behind them. In zsh, the default shell on macOS, run `setopt interactivecomments` once before you paste them; otherwise the comment is passed on as arguments.

Three supported ways to run:

```bash
# Option A — point at the deployed venv (recommended; deps are already installed)
~/watermeter/venv/bin/python3 calibrate.py
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml   # stop the service first: a second copy waits 25 s and exits 75

# Option B — activate the deployed venv, then run plainly
source ~/watermeter/venv/bin/activate
python3 calibrate.py

# Option C — fresh local dev venv from the repo (for running pytest, reading code locally)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

`install.sh` deletes `~/watermeter/venv/` and rebuilds it from the locked requirements on every run, so don't install anything of your own into it.

## Where config lives

Two copies of `config.yaml`:

| Path | Purpose |
|---|---|
| [`config.yaml`](../config.yaml) (in the repo) | Template shipped with the code: a mechanical meter, with a commented example for a digital one. Use it as a starting point on a new machine. |
| `~/watermeter/config.yaml` | **The file the service actually reads.** Created by [`install.sh`](../install.sh) the first time you run it (copied from the repo). All subsequent edits happen here. |

Running [`calibrate.py`](../calibrate.py) edits `~/watermeter/config.yaml` directly and leaves a timestamped backup next to it: `~/watermeter/config.yaml.bak.<YYYYMMDDTHHMMSSffffff>` (mode 0600, since the file holds the MQTT password). Saving rewrites the file without its comments; the backup keeps them. If you want to revert, replace the live file with the backup.

### Validation

`load_config` validates the whole file and lists every problem at once as `dotted.key: message (got X)`. Unknown keys are the exception to "at once": while there is one, the value checks don't run, so check again after correcting it. The service refuses to start on any problem except an unknown key: it logs that as an ERROR, ignores the key and uses the default (an unknown key inside a dial does stop it). `--check-config`, `install.sh` and `calibrate.py` refuse unknown keys too, so run the check after every edit. It catches unknown keys (with a "did you mean"), bad enums (`meter.type`, `esp32.capture_mode`, `digital.reader`, `digital.ocr_preprocess`, `mqtt.discovery`, `alignment.warp_mode`, dial `rotation`), out-of-range numbers, ROIs outside the frame, regexes that don't compile, and unquoted `HH:MM` quiet-hour times (YAML reads `17:30` as a number). It also enforces the digital-mode rules: a total source is required, the integer and fractional sides go together, and the per-digit cell counts must make a reading `digital.total_regex` parses (6 + 3 with the default regex). Check a config without starting anything:

```bash
~/watermeter/venv/bin/python3 watermeter.py --check-config --config ~/watermeter/config.yaml
# config OK: /Users/.../config.yaml (digital)      exit 0;  invalid -> errors on stderr, exit 78
```

The service exits 78 (EX_CONFIG) before MQTT or any network access when the config is invalid. The LaunchAgent's log file gets the problems too (`Not starting: ...`). `install.sh` runs this check on the new binary before it replaces the running one.

## Quick reference

| Key | Default | Purpose |
|---|---|---|
| `esp32.base_url` | — | Base URL of the ESP32 camera, used in every `capture_mode`. Always set it; the built-in default is only an example address. |
| `esp32.capture_mode` | `ai_on_the_edge` | `ai_on_the_edge`: `{base_url}/capture_with_flashlight`. `esphome`: flash on, wait, snapshot, flash off, over ESPHome's REST API. `snapshot`: one request to the snapshot server; the board switches its own flash with `capture_delay`, `on_capture_start` and `on_capture_end` (ESPHome 2026.12 or later). |
| `processing.interval_sec` | `10` | Normal sampling interval. |
| `processing.retry_backoff_sec` | `5` | Delay after a failed capture before retrying. |
| `processing.image_path` | `/tmp/water_raw.jpg` | Where the photo is written for Apple Vision. Per-digit cells are read in memory and write no file. |
| `processing.image_timeout` | `8.0` | HTTP read timeout for the ESP32. One photo may take 15 s at most, however slowly it trickles in. |
| `esp32.connect_timeout_sec` | `2.0` | HTTP connect timeout. When the connection was never made, no flash-off is sent. |
| `esp32.snapshot_url` | `{base_url}:8080/` | *(`esphome`, `snapshot`)* Where the photo is fetched. |
| `esp32.flash_on_path`, `flash_off_path` | `/light/Flash/turn_on?r=255&g=255&b=255`, `/light/Flash/turn_off` | *(`esphome`)* Paths under `base_url` that switch the flash. Change them if your light has another name. |
| `esp32.flash_settle_sec` | `1.0` | *(`esphome`)* Wait between flash on and the photo. |
| `esp32.discard_frames` | `1` | *(`esphome`)* Photos thrown away first: the board can answer with one taken before the flash came on. |
| `esp32.min_brightness` | `0` | *(digital)* Mean grey level below which a photo is `dark_frame` (flash off) and not aligned. A lit frame is around 85, an unlit one 10-27; `35` suits this camera. `0` disables. |
| `processing.max_image_bytes` | `2000000` | Empty or larger HTTP bodies are treated as capture failures. |
| `processing.save_debug_overlays` | `true` | Whether to write annotated overlay JPEGs. |
| `processing.debug_dir` | `~/watermeter/debug` | Overlay destination. |
| `processing.debug_keep_latest_only` | `true` | `true` overwrites a single `overlay_latest.jpg`; `false` timestamps each. |
| `processing.corpus_dir` | `~/watermeter/corpus` | *(digital)* Raw frames of failed, rejected and corrected readings plus a few good ones, each with a JSON sidecar. Score them with `tools/replay.py`. They show the whole meter face (serial number, QR code): never commit them. |
| `processing.corpus_max_frames` | `300` | *(digital)* Oldest frames are deleted beyond this. `0` disables the corpus. |
| `paths.layout_path` | `~/watermeter/layout.json` | *(digital)* Exact place of every digit on the reference photo, written once by `tools/build_layout.py`. |
| `processing.quiet_hours.enabled`, `start`, `end`, `interval_sec` | `false`, `"00:00"`, `"07:00"`, `60` | Sample every `interval_sec` from `start` (inclusive) to `end` (exclusive), local time. Quote the times. On a digital meter keep `interval_sec` at 120 or less: the leak signals don't count gaps over 3 minutes as observed. |
| `processing.by_use.enabled` | `false` | *(digital)* Sample by water use: `interval_sec` while water runs and for `active_for_sec` (300) after the last litre, `idle_interval_sec` (60, at most 120) otherwise. Replaces quiet hours. |
| `mqtt.host`, `port`, `username`, `password` | `127.0.0.1`, `1883`, none, none | Broker connection. |
| `mqtt.topic` | `home/watermeter` | Base topic for published sensor values. |
| `mqtt.client_id` | `water-ocr-mac` | MQTT client id. |
| `mqtt.ha_discovery_prefix` | `homeassistant` | Prefix for Home Assistant MQTT Discovery configs. |
| `mqtt.availability_topic` | `{mqtt.topic}/status` | Availability of the readings (retained, QoS 1). With `mqtt.discovery: components` it is also the last will (`offline`). With `device` the last will goes to `{mqtt.topic}/service`, so the diagnostics stay readable while readings fail. |
| `mqtt.stale_after_sec` | `600` | Publish `offline` once no reading has been accepted for this long; `0` disables. |
| `mqtt.discovery` | `components` | `components`: one retained discovery topic per entity. `device` *(digital only; leave a mechanical meter on `components`)*: one message for the whole device, with diagnostics, leak signals and controls, but without the m³/min sensor **Water Rate**, which is removed from Home Assistant. Switching hands the other entities over with Home Assistant's own migration message, so their entity ids and history stay; switching back works the same way. Before installing a release from before this setting, switch back to `components` and wait 15 s, or Home Assistant keeps the entities of the device message and shows them unavailable until it restarts. |
| `paths.log_max_bytes` | `10000000` | Rotate the log at this size. |
| `paths.log_backup_count` | `5` | Rotated log files kept. |
| `paths.log_path` | `~/watermeter/watermeter.log` | Log file. The LaunchAgent passes `--log`, which takes precedence. |
| `paths.state_path` | `~/watermeter/state.json` | The held total. `leak.json`, `discovery.json` and `service.lock` are kept in the same folder. |
| `paths.ocr_bin` | `~/watermeter/bin/ocr` | Apple Vision helper, for mechanical meters and line ROIs. Not used with per-digit cells. |
| `paths.pose_dir` | `~/watermeter/poses` | *(digital)* The last five camera positions found by self-alignment. |
| `alignment.min_inliers` | `25` | Alignment quality gate: minimum RANSAC inliers (good frames show ≥ 91). |
| `alignment.min_inlier_ratio` | `0.5` | ...minimum inliers / good matches (good frames ≥ 0.83). |
| `alignment.max_translation_frac` | `0.10` | ...maximum shift as a fraction of frame width/height. |
| `alignment.auto_locate` | `false` | *(digital)* Find the display again by itself after the camera moved. Needs `layout.json` and a reference photo of the same meter. See [Self-alignment](#self-alignment). |
| `overlay.publish_mqtt` | `true` | Publish the debug overlay JPEG to MQTT as a camera entity. |
| `overlay.camera_topic` | `{mqtt.topic}/debug/overlay` | Topic the overlay JPEG is published to. |
| `overlay.font_scale`, `font_thickness`, `outline_thickness`, `line_thickness` | `1.0`, `2`, `4`, `2` | Overlay rendering. |
| `overlay.camera_name`, `camera_unique_id` | `Water Meter Overlay`, `water_overlay_macocr` | Name and unique id of the camera entity. |
| `overlay.jpeg_quality` | `85` | Re-encode quality before MQTT publish. |
| `overlay.idle_interval_sec` | `600` | *(digital)* The overlay is drawn when the total or the status changes and on every failed attempt, and otherwise this often. `0` draws every attempt. |
| `digits.count` | `6` | *(mechanical)* Number of odometer digits. MUST match the physical meter; the shipped `config.yaml` sets 5. |
| `digits.per_digit_inset` | `0.10` | *(mechanical)* Fraction of each cell's width/height trimmed inward (avoids grabbing the plastic frame). |
| `digits.rolling_threshold_up` | `0.92` | *(mechanical)* Progress level above which the rolling-digit resolver commits to the NEW digit. |
| `digits.rolling_threshold_down` | `0.08` | *(mechanical)* Progress level below which it commits to the OLD digit. |
| `rois.digits` | `[0.2078, 0.0104, 0.5984, 0.1917]` | *(mechanical)* Single window enclosing all odometer digits. Always set it; the built-in default is only an example. |
| `rois.dials[]` | — | *(mechanical)* One entry per dial, ordered `×0.1 → ×0.0001`. **dials[0] must be the tenths wheel.** |
| `meter.type` | `mechanical` | Pipeline selector: `mechanical` or `digital`. |
| `rois.digital.total_int_digits[]`, `total_frac_digits[]` | — | *(digital)* One ROI per digit of the total, left to right: integer part and fractional part. The recommended setup: read as seven segments with OpenCV, without Apple Vision. The counts must match `digital.total_regex` (6 + 3). |
| `rois.digital.total_int`, `total_frac` | — | *(digital)* One ROI around each part, read with Apple Vision. Only used for a part without per-digit ROIs. |
| `rois.digital.total` | — | *(digital)* ROI of the whole total line, read with Apple Vision. Only used when no integer + fractional pair is set. A digital meter needs this or a pair. |
| `rois.digital.flow_digits[]` | — | *(digital)* One ROI per digit of the flow line. Optional; see `rois.digital.flow`. |
| `rois.digital.flow` | — | *(digital)* ROI of the instant-flow LCD line, read with Apple Vision. **Optional** — omit it to skip the flow line and its sensor. When this or `flow_digits` is set, a photo with an unreadable flow line is rejected, total included. Set neither with `digital.reader: shadow` or `geometric`: the flow line then comes from `layout.json`, and every photo would count as `wrong_view`. |
| `digital.total_regex` | `^\d{6}\.?\d{3}$` | *(digital)* Regex the total must match, with or without the decimal point. It also sets how many digit cells are allowed. |
| `digital.flow_regex` | `^\d{2,5}\.?\d{3}$` | *(digital)* Regex the flow line must match, with or without the decimal point. Per-digit cells are joined without one. |
| `digital.max_retries` | `2` | *(digital)* Extra captures per cycle if the display is on a diagnostic view. |
| `digital.retry_delay_sec` | `5.5` | *(digital)* Delay between retries while the LCD rotation is unknown (no view sync, or not yet confident). Must exceed longest diag-view dwell (5.0 s). |
| `digital.cycle_budget_sec` | `45` | *(digital)* No new attempts once a cycle has run this long. |
| `digital.verify_changes` | `true` | *(digital)* Photograph a changed total again at once and accept only photos that agree. A frame taken while the LCD switches digits shows both: 3+4 and 5+7 read as 9. |
| `digital.reader` | `classic` | *(digital)* `classic`: ink-blob classifier. `shadow`: classic decides, the geometric reader runs beside it and differences are logged and saved. `geometric`: the geometric reader decides. The last two need `layout.json` and also read the meter's flow line. |
| `digital.view_sync.enabled` | `false` | *(digital)* Time captures to the LCD's numeric view (see "The rotating display"). |
| `digital.view_sync.period_sec` | `20.0` | *(digital)* View-rotation period. |
| `digital.view_sync.numeric_dwell_sec` | `11.0` | *(digital)* Length of the numeric window. |
| `digital.view_sync.margin_sec` | `1.0` | *(digital)* Safety margin kept from the window edges. |
| `digital.view_sync.capture_lead_sec` | `1.5` | *(digital)* Initial start-to-kept-GET-midpoint delay; adapts by EMA, excluding OCR, body transfer and flash-off. Exposure is a host-side proxy; see timing caveat below. |
| `digital.view_sync.view_dwells_sec` | `null` | *(digital)* Ordered view dwells, numeric first. Positive values must sum to `period_sec`; first must equal `numeric_dwell_sec`. `null` splits the remaining time in B:A proportions 3.9:5.1, giving `[11.0, 3.9, 5.1]` with the defaults. Set an explicit list for other rotations (including two views). |
| `digital.view_sync.drift_per_sec` | `0.0003` | *(digital)* Phase uncertainty growth in seconds per elapsed second (0–0.01). Default covers the measured 0.0002 relative period error with 50% headroom. Doubles on contradictory observations, capped at 0.01. Fractional grid bins accumulate without rounding up each capture. |
| `digital.view_sync.drift_decay_observations` | `180` | *(digital)* Halve adapted drift after this many consecutive consistent observations spanning at least one hour; floor at `drift_per_sec`. Must be at least `1`. |
| `digital.view_sync.observation_slack_sec` | `0.25` | *(digital)* Nonaccumulating tolerance at each observed view edge, covering measured ±0.2 s edge jitter and sampling uncertainty. Separate from scheduling's `margin_sec`. |
| `digital.min_digits` | `6` | *(digital)* Cheap-fail threshold that rejects diagnostic screens before regex. |
| `digital.ocr_preprocess` | `none` | *(digital)* `none`, or `clahe` to raise the contrast before the digits are read. |
| `digital.total_int_digit_count`, `total_frac_digit_count`, `flow_digit_count` | `0` | *(digital)* Split `total_int`, `total_frac` or `flow` into this many cells and read each with Apple Vision. `0` reads the ROI as one line. Ignored where per-digit ROIs are set. |
| `digital.per_digit_auto_detect`, `per_digit_inset`, `ocr_upscale_factor` | `true`, `0.10`, `1` | *(digital)* Only with the `*_digit_count` options: look for the digits' edges before splitting evenly, trim each cell, enlarge it before reading. |
| `digital.save_ocr_crops` | `false` | *(digital)* Save every digit cell to `{debug_dir}/ocr_crops/`. For debugging only. |
| `postproc.monotonic_epsilon` | `0.0005` | *(mechanical)* Tolerated backward wobble; anything smaller than this is treated as noise, not a real regression. |
| `postproc.big_jump_guard` | `2.0` | *(mechanical)* Base allowance (m³) for forward jumps between captures. The effective allowance is this PLUS `big_jump_rate_per_day` × elapsed-days-since-last-publish. |
| `postproc.big_jump_rate_per_day` | `1.0` | *(mechanical)* Per-day catch-up rate (m³/day) added to the base guard, scaled by the time since the last cycle with a photo. Lets the total catch up after the camera or the network was down. Set to `0` for a fixed guard. |
| `postproc.big_jump_elapsed_cap_days` | `7.0` | *(mechanical)* Cap on the elapsed-time component (in days). After this many days offline the rate-per-day stops adding more allowance. Prevents a wildly bogus OCR read from being accepted after a multi-week outage. |
| `postproc.max_flow_lpm` | `40.0` | *(digital, ReadingGate)* Forward step > this × dt + slack is rejected `too_fast`. |
| `postproc.confirm_above_lpm` | `25.0` | *(digital)* Forward steps up to this × min(dt, `immediate_dt_cap_sec`) + slack are accepted at once. |
| `postproc.immediate_dt_cap_sec` | `75.0` | *(digital)* dt cap for the immediate-accept bound. |
| `postproc.flow_slack_l` | `1` | *(digital)* Litres of slack on both bounds and the backward `hold` band. |
| `postproc.confirm_min_gap_sec` | `15.0` | *(digital)* A candidate must be confirmed by a later independent capture at least this far on. |
| `postproc.candidate_ttl_sec` | `600.0` | *(digital)* An unconfirmed candidate expires after this long. |
| `postproc.rebaseline_count` | `3` | *(digital)* Agreeing backward readings, ≥ `confirm_min_gap_sec` apart, needed to lower the total by up to 10 L. Up to 100 L needs 5 over 5 min, more than that 10 over 30 min (logged as ERROR). |
| `postproc.rebaseline_min_span_sec` | `60.0` | *(digital)* The run of agreeing readings must also span at least this long. |
| `postproc.burst_max_lpm` | `120.0` | *(digital)* Three readings that climb steadily at 0.75 × `max_flow_lpm` up to this rate are a pipe burst and are accepted. |
| `alignment.enabled` | `true` | Run ORB+RANSAC alignment to the reference frame. |
| `alignment.reference_path` | `~/watermeter/reference.jpg` | Reference image for alignment. Auto-captured on first run if missing. |
| `alignment.anchor_rois` | three rectangles, as in the shipped `config.yaml` | Normalized rectangles where ORB is allowed to look for features. Keep over stable printed areas. |
| `alignment.use_mask` | `true` | Look for features only inside `anchor_rois`. |
| `alignment.write_debug_aligned` | `true` | Write each aligned photo to `~/watermeter/aligned_last.jpg`. Debug output on a digital meter. Keep it on for a mechanical one: its digit OCR reads that file. |
| `alignment.nfeatures`, `ratio_test`, `min_matches`, `ransac_thresh_px`, `max_scale_change`, `max_rotation_deg`, `warp_mode` | `1200`, `0.75`, `40`, `3.0`, `0.08`, `15.0`, `similarity` | ORB/RANSAC tunables; defaults are sensible. `warp_mode` is `similarity` or `affine`. |
| `auto_centering.enabled` | `true` | Auto-detect each dial center and nudge the ROI inward (helpful against small camera drift). |
| `auto_centering.smoothing_alpha` | `0.3` | EMA weight for ROI adjustments; lower is slower/stabler. |
| `auto_centering.min_confidence_threshold` | `0.4` | Warn when a dial-reading confidence drops below this. |

## The ROI coordinate system

All ROIs in this project are **normalized `[x, y, w, h]` in `[0, 1]`**, with the origin at the top-left of the frame. `x + w` and `y + h` must stay ≤ 1.0.

```
 (0,0) ────────────► x
   │
   │    ┌──────┐
   │    │ ROI  │  ← [x, y, w, h] = [0.25, 0.30, 0.40, 0.20]
   │    └──────┘
   ▼
   y
```

Common mistakes:
- Using `[x1, y1, x2, y2]` (two-corners). This format is not supported anywhere in the config.
- Pixel coordinates. If you measured a ROI in pixels, divide by the image width/height before writing.
- Negative values or coordinates outside `[0, 1]`.

## Dials: order, rotation, zero angle

The dial list in `rois.dials` is **strictly ordered by precision** from most-significant to least-significant:

```yaml
rois:
  dials:
    - name: dial_0_1      # ×0.1 m³   — tenths wheel, the "progress" signal
      factor: 0.1
      ...
    - name: dial_0_01     # ×0.01 m³  — hundredths
      factor: 0.01
      ...
    - name: dial_0_001    # ×0.001 m³ — thousandths
      factor: 0.001
      ...
    - name: dial_0_0001   # ×0.0001 m³ — ten-thousandths (smallest)
      factor: 0.0001
      ...
```

**`dials[0]` MUST be the tenths wheel.** The rolling-digit logic in [`wtm/mechanical.py`](../wtm/mechanical.py) hardcodes `dial_vals[0]` as the progress signal. A config whose first dial doesn't have `factor: 0.1` is refused, and the service needs at least two dials.

### Tuning `rotation` and `zero_angle_deg`

Each dial has two discrete tunables:

- `rotation`: either `"cw"` (clockwise) or `"ccw"` (counter-clockwise). This is the direction the dial face increments as water flows. Flip if readings run **backwards** as water is used.
- `zero_angle_deg`: the screen-space angle (degrees, image coords — `0`=right, `90`=down, `-90`=up) at which the "0" marking sits. Default is `-90` (zero at the top). Nudge by small amounts (±5–10°) if the reading is **consistently off by the same fraction** across the full revolution.

Quick test with the calibration tool: after drawing the dial ROIs, click **Test current config**. The sidebar shows each dial's computed reading and confidence. Cross-check with what the physical needle is pointing at.

## Rolling thresholds

`digits.rolling_threshold_up` and `rolling_threshold_down` control when the integer-digit resolver flips:

- When the tenths dial's progress (`0..1`) is **above `rolling_threshold_up`**, the digit rolls forward (e.g. `9 → 0`, ones place also carries).
- When progress is **below `rolling_threshold_down`**, the digit has freshly rolled and is stable at its new value.
- **In between** (the stable zone), the resolver prefers the previous known digit — this is what lets it survive brief OCR misreads.

Defaults (0.92 / 0.08) work for most meters. Tighten (e.g. 0.85 / 0.15) if digits feel slow to flip when the meter actually rolls; widen if OCR jitter is causing spurious flips.

## Guards

Postprocessing guards in `postproc`:

- **`monotonic_epsilon`**: a backward step of up to this many m³ is published as it is. A larger one is held at the previous value and logged as `CLAMP: negative step detected`.
- **`big_jump_guard`** + **`big_jump_rate_per_day`** + **`big_jump_elapsed_cap_days`**: the **effective** forward-jump allowance is `big_jump_guard + min(elapsed_days, big_jump_elapsed_cap_days) × big_jump_rate_per_day`. Where `elapsed_days` is the time between the last successful publish and the current cycle. In normal operation (cycles seconds apart) the effective guard is essentially the base `big_jump_guard`. While no photo arrives (camera or network down) the allowance grows, so the service can resume afterwards. It doesn't grow while readings are being held: each cycle saves the held total with a new time, so a total stuck behind the guard needs `--reset-total` or a higher `big_jump_guard`. The cap prevents a wildly bogus OCR read from being accepted after a multi-week outage.
- The two items above apply to the **mechanical** path. The digital path uses `ReadingGate` (see "Digital meter" below).
- For mechanical meters, when the OCR-integer jumps too far, `estimate_total_from_dials` is consulted as a fallback. If neither fits within the effective guard, the reading is held.

All guards are relative to `prev_total` in `state.json`. After a physical meter swap the new meter's reading is far below the old total. A digital meter then rejects it as `backward` and holds the old total; a mechanical one keeps the old whole m³ and follows only the new dials. Use `--reset-total` to clear state — see below.

## Alignment (`anchor_rois`)

The aligner uses ORB features + RANSAC to warp each incoming frame to the saved reference. `anchor_rois` is a list of normalized rectangles that mask WHERE on the frame ORB is allowed to look for keypoints.

Rules of thumb:
- Keep anchors over **stable printed areas** — the meter face labels, company logos, the plastic frame.
- **Avoid the needles and rolling digits.** Moving features confuse feature matching.
- 1–3 anchors is typical. More doesn't help if they're all over the same region.
- If alignment regularly fails (digital: `align_failed` in the log; mechanical: red boxes in the overlay), widen the anchors or pick different anchor regions.

## Digital meter

For fully-digital LCD meters (e.g. the Qalcosonic W1). Set `meter.type: digital`, add a rough `rois.digital.total: [0.1, 0.25, 0.8, 0.2]` (a digital config without any total ROI is invalid, and `calibrate.py` refuses to start with it), and draw one cell per digit with `calibrate.py`; the cells then take precedence. No dials.

### Config keys

```yaml
meter:
  type: digital                         # default "mechanical"

processing:
  interval_sec: 15                      # recommended — see "Retry budget" below

rois:
  digital:                              # calibrate.py writes these
    total_int_digits:                   # one cell per digit, left to right (6)
      - [x, y, w, h]
    total_frac_digits:                  # one cell per digit (3)
      - [x, y, w, h]
    # Instead of the cells, one line ROI read with Apple Vision:
    # total: [x, y, w, h]
    # OPTIONAL instant flow (m³/h): flow_digits (5 cells) or flow: [x, y, w, h].
    # Leave it out with digital.reader: shadow or geometric.

digital:
  # Regex the parser uses to validate Vision's raw output. Default accepts both
  # "000100.000" (decimal detected) and "000100000" (decimal missed — parser
  # injects it at position -3). Adjust if your meter shows a different layout.
  total_regex: "^\\d{6}\\.?\\d{3}$"
  flow_regex:  "^\\d{2,5}\\.?\\d{3}$"
  max_retries: 2                        # extra captures per cycle on a wrong view
  retry_delay_sec: 5.5                  # must exceed longest diag-view dwell (5.0 s)
  min_digits: 6                         # cheap-fail bar for diagnostic screens
  cycle_budget_sec: 45                  # no new attempts once a cycle has run this long
  view_sync:                            # optional, off by default
    enabled: false
    period_sec: 20.0
    numeric_dwell_sec: 11.0
    margin_sec: 1.0
    capture_lead_sec: 1.5
    view_dwells_sec: null               # defaults to [11.0, 3.9, 5.1]
    drift_per_sec: 0.0003
    drift_decay_observations: 180
    observation_slack_sec: 0.25
```

`alignment.*` still applies — ORB alignment of the whole frame helps keep the LCD ROIs stable under small camera drift, even without dials.

Per-digit cells are read with OpenCV and don't use Apple Vision. Line ROIs (`total`, `total_int` + `total_frac`, `flow`) do: they need the helper `~/watermeter/bin/ocr`, which `install.sh` builds only when the live config needs it, or with `./install.sh --with-vision`. Run the installer again after switching to line ROIs; without the helper every reading comes back empty.

### Flow line is optional

The LCD shows two lines, but in practice camera + flash geometry often makes it hard to get both lines clean in the same capture — flash reflections wash out a band across the glass, and aligning the camera to keep the total line readable sometimes sacrifices the flow line.

If you only calibrate `rois.digital.total` (leave `rois.digital.flow` out of the config), the service:

- Skips reading the flow line.
- Does NOT publish `main/flow_m3h` or advertise the **Water Flow** sensor, unless `digital.reader` is `shadow` or `geometric` and `layout.json` has flow boxes.
- Still publishes the total and the rates computed from it (`main/rate`, `main/rate_lpm`).

A configured flow ROI must be readable: a photo whose flow line can't be read is rejected, total included. The better way to read the flow line is `digital.reader: shadow` or `geometric` with flow boxes in `layout.json` and no flow ROI in the config; there an unreadable flow line never costs the total.

### How the pipeline works

1. Take a lit photo the way `esp32.capture_mode` says. One darker than `esp32.min_brightness` ends the attempt as `dark_frame`; one with the same bytes as the photo before counts as no photo (a frozen camera).
2. Optionally align against `reference.jpg`. An alignment that fails the quality gate (`alignment.min_inliers`, `min_inlier_ratio`, `max_translation_frac`) ends the attempt as `align_failed` instead of OCR'ing an unaligned frame. OCR reads the aligned image in memory; `aligned_last.jpg` is optional debug output only.
3. Read each digit cell as seven segments (`classify_7seg`); an unclear cell is left empty. Line ROIs go through the Swift helper in `--mode line` instead: Apple Vision's text recognizer, run in both `.fast` and `.accurate`; the longer result is used. With `digital.reader: shadow` or `geometric` the geometric reader also reads every digit at its place in `layout.json`.
4. Check `is_valid_digital_view` — cheap pre-validator that rejects frames with too few digit characters (diagnostic screens).
5. Parse each line with the configured regex. `parse_digital_total` injects a decimal at position -3 if Vision didn't see one.
6. Run `validate_digital_reading` — reject non-finite or negative flow — and `ReadingGate.preview` on the total. An implausible step gets reason `implausible` and isn't retried: it's evidence for step 8.
7. A changed total is photographed again in the same numeric view (`digital.verify_changes`); if photos disagree a third one decides. A parsed reading then ends the cycle, whatever the gate thinks of it. If the view was wrong or a digit unreadable, retry up to `digital.max_retries` times: with view sync once at once while the numeric view lasts and then in the next numeric window, otherwise after `digital.retry_delay_sec`. `digital.cycle_budget_sec` stops new attempts in a slow cycle. If one or two cells stayed unreadable and exactly one total fits both the readable digits and the gate's immediate range, that total is used (`resolved`); it never counts as evidence, and not for longer than an hour without a full frame. Otherwise the previous value is held and the give-up is logged at WARNING with the reason, digits and gate detail. With a flow ROI in the config, an unreadable flow line fails the photo (`wrong_view` or `validate_failed`); read from `layout.json`, it never costs the total.
8. `handle_digital_result` runs `ReadingGate.evaluate` on the cycle's final reading. An accepted reading is published (value with 3 decimals, QoS 1, retained) and saved to `state.json`.

### Acceptance policy (`ReadingGate`)

The digital path works in integer litres and does not use `big_jump_guard` or `monotonic_epsilon`. `dt` is the time since the last **accepted** capture. Keys are under `postproc`:

- Forward step ≤ `confirm_above_lpm` (25) × min(dt, `immediate_dt_cap_sec` 75 s) + `flow_slack_l` (1 L): accepted at once.
- Forward step > `max_flow_lpm` (40) × dt + 1 L: rejected `too_fast`.
- In between: `candidate`, accepted only when a later independent capture (≥ `confirm_min_gap_sec` 15 s, within `candidate_ttl_sec` 600 s) confirms it.
- Backward ≤ 1 L: `hold`.
- The first reading ever, or after a reset: `candidate` until a second one at least 15 s later agrees, then `baseline`.
- Larger backward: rejected until the whole run of agreeing backward readings (rate-consistent, each ≥ `confirm_min_gap_sec` after the previous) is long enough for its size: up to 10 L `rebaseline_count` (3) readings over `rebaseline_min_span_sec` (60 s), up to 100 L 5 readings over 5 min, more than that 10 readings over 30 min. The total is then `rebaseline`d to the lower value, unless it is below half of the held one and more than 1 m³ lower: that looks like another meter and stays `backward` until you press **New meter installed** or run `--reset-total`. The meter is bidirectional, and this frees a total trapped high by an accepted misread. If the higher value comes back later, one confirming reading restores it.
- Forward beyond `max_flow_lpm`, but three readings in a row climb steadily at burst speed (30-120 L/min) from the accepted total: `burst`, accepted and followed until the flow drops.

The rate comes from a 90 s sliding window over accepted readings, never from less than 15 s, and is published as `None` (unknown in HA) after two failed cycles.

Sizing: observed rates 2026-10-01..11-04 were p50 6, p90 9, p99 12.9, p99.9 23.3 L/min. The service pipe is ≤ 20 mm with a pressure-reducing valve (~56 L/min at 3 m/s); a DN20 Q3 2.5 meter has Q4 ≈ 52 L/min.

The 7-segment classifier (`classify_7seg`) returns digit `""` (unreadable, retried) for ink between 0.10 and 0.30 and uses a 0.20 threshold; measured on 616 live frames, unlit segments were ≤ 0.061 and lit ≥ 0.375.

### The rotating display

The Qalcosonic W1 auto-cycles between three views:

| View | Dwell time |
|---|---|
| Numeric (total + flow) | 11.0 s |
| Diagnostic B | 3.9 s |
| Diagnostic A | 5.0 s |

Measured 2026-11-04 at 4.7 fps over 12 rotations; the period is 20.0 s (20.004 s by fit). Any single capture has a ~55 % chance of landing on the numeric view. `digital.retry_delay_sec = 5.5` exceeds the longest diagnostic dwell (5.0 s), so a retry crosses at least one dwell boundary and doesn't phase-lock onto the same wrong view.

**View sync.** A `processing.interval_sec` of 20 on a 20.0 s rotation phase-locks: every cycle's first capture lands on the same view. Setting `digital.view_sync.enabled: true` turns on `ViewPhase`. `next_start` schedules a capture safe for every feasible numeric-window origin; `explore_start` staggers probes when uncertainty exceeds that safe window. Wrong-view retries use the next safe window when possible. The default drift allowance is 0.03%: the fitted period error is `(20.004 - 20) / 20 = 0.0002`, with 50% headroom. Contradictions double the allowance up to 1%; a clean hour with at least 180 consistent observations halves it toward the default. Fractional grid-bin growth is carried forward, avoiding the former 0.1 s enlargement on every observation. Edge slack is applied to each observation without accumulating it. Numeric captures can trim the feasible arc at a boundary but captures well inside the window provide no new edge information, so occasional exploration is still expected.

With explicit per-cell integer **and** fractional ROIs, diagnostic identity is learned from the exact unreadable-cell mask, independent of digit values. A separate numeric/not-numeric phase model must place the mask unambiguously in the same ordered diagnostic view on three observations at least 0.8 periods apart before that mask can narrow the main phase. New, mostly blank, conflicting or ambiguous masks, and OCR paths without cell boundaries, retain the ordinary not-numeric constraint. A phase reset discards learned signatures. No identity can validate a total or bypass `ReadingGate`. The measured dwells sum to 19.9 s; the default model assigns the 0.1 s rounding residual to the final view. For another meter, set `view_dwells_sec` to its measured ordered rotation rather than assuming these proportions.

**Diagnostics.** With view sync enabled, the first attempt of a cycle logs one INFO line only for `wrong_view`, `parse_failed` or `align_failed`. It includes `source=synced` (`next_start`) or `source=exploring` (`explore_start`, including startup), predicted exposure `offset` from the midpoint of the pre-update feasible numeric-origin arc, that arc's start/width, lead EMA and drift. Unknown offsets/start are `nan`. These are predictions before observing that frame, not hindsight. Once per elapsed hour, INFO reports cycles, first-attempt numeric parses (including gate rejections), first-attempt wrong views split by source, explore probes, contradictions, projected arc width, lead and drift. Retries remain DEBUG; cycle give-ups remain WARNING. Counters and learned masks reset on process restart, and the summary is emitted on the first completed cycle after the hour.

**Timing.** `stamp["t_frame"]` is the midpoint from starting the kept streamed GET to receiving its headers, not a camera exposure timestamp. In `snapshot` mode it is 0.15 s before the headers, because the board answers once the lit photo is there. The lead EMA measures that proxy minus attempt start. Scheduling adds lead to a proposed start to predict the frame time and chooses its wait accordingly. A constant camera-buffer delay cancels because both observations and predictions use the same proxy; variable buffering and lead variation do not cancel and must fit within `margin_sec` (default 1 s). The 0.25 s edge slack does not establish a bound on camera buffering. No camera timestamps were available to verify that bound. Flash settling and the discarded frame retain their existing behaviour. Processing time is subtracted from the next start-to-start interval; overruns schedule from the current time. Neither ordinary processing time nor the lead EMA adds a cumulative per-cycle delay. Waiting for a safe window or an exploration probe deliberately extends some intervals.

Offline simulation (`tests/view_sync_simulation.py`, 400 cycles, first 20 excluded from miss rates) gives first-attempt misses of 0.26%, 0.26%, 0%, 1.58% at true periods 20.0/20.004/20.01/20.05 s, respectively, versus 4.21%, 4.21%, 3.68%, 2.63% with the previous tracker in the same simulation. Every cycle gets a reading. This is model validation, not a live camera measurement.

**Retry budget** without view sync: 3 photos + 2 × 5.5 s delays, so about 12 s plus the time each photo takes (over a second in `esphome` mode), and one or two more photos when the total changed. That's why the recommended `processing.interval_sec: 15` for digital mode — it gives the loop headroom to finish even when the first two captures miss.

### MQTT topics

Digital mode publishes the mechanical topics and more:

| Topic | Retained | Source |
|---|---|---|
| `{mqtt.topic}/main/value` | yes | Parsed total from the LCD (after `ReadingGate`), 3 decimals, QoS 1. |
| `{mqtt.availability_topic}` (default `{mqtt.topic}/status`) | yes | `online` / `offline`. Goes `offline` after `mqtt.stale_after_sec` without an accepted reading. With `mqtt.discovery: components` also the last will. |
| `{mqtt.topic}/service` | yes | With `mqtt.discovery: device`: `online` / `offline` for the service itself, and the last will. |
| `{mqtt.topic}/main/rate` | no | m³/min, averaged over the accepted readings of the last 90 s. |
| `{mqtt.topic}/main/rate_lpm` | no | The same in L/min. |
| `{mqtt.topic}/main/flow_m3h` | no | Instantaneous flow read directly off the LCD. Published only when the flow line is read: a flow ROI, or flow boxes in `layout.json` with `digital.reader: shadow` or `geometric`. |
| `{mqtt.topic}/diag` | yes | JSON: `last_reading`, `status`, `success` and `first_try` (% of the last 180 cycles), `photo_time`, `margin`, `camera`, `paused`. |
| `{mqtt.topic}/leak` | yes | JSON, see [Leak signals](#leak-signals). |
| `{mqtt.topic}/alignment` | yes | JSON, see [Self-alignment](#self-alignment). |
| `{mqtt.topic}/cmd/<name>` | — | Subscribed with `mqtt.discovery: device`: `read_now`, `new_meter`, `find_display` (payload `PRESS`) and `pause` (`ON` / `OFF`). Retained commands are ignored. |
| `{overlay.camera_topic}` | yes | Debug overlay JPEG. |

### Entities in Home Assistant

All entities belong to the device **Water Meter (Mac OCR)**. The names below are what the service announces; the entity ids are chosen by Home Assistant and can differ between installs.

- `mqtt.discovery: components`: **Water Total**, **Water Rate** (m³/min), **Water Rate L/min**, **Water Flow** (m³/h) and the overlay camera.
- `mqtt.discovery: device`: the same without **Water Rate**, plus
  - use and leaks: **Water last 15 min**, **Water last hour**, **Water burst**, **Water left running**, **Water never pauses**, **Slow water leak**;
  - diagnostics: **Last reading**, **Reading status**, **Reading success**, **First photo success**, **Photo time**, **Camera reachable**, **Lowest digit margin**, **Camera alignment**;
  - controls: **Read now**, **New meter installed**, **Find display again**, and **Pause for aiming**, which stops the photos and ends by itself after 15 minutes.

**Water Flow** is announced only when the flow line is read, and with `mqtt.discovery: device` only when it is read from `layout.json`, not from a flow ROI. **Lowest digit margin** is announced only with `digital.reader: shadow` or `geometric`, and **Camera alignment** and **Find display again** only with `alignment.auto_locate`.

### HA automations — which rate to use?

- **Water Flow** (`main/flow_m3h`) is what the meter itself shows right now. Use it for shower timers and anything that needs sub-minute response. Not for leaks: it reads 0 between the litres of a small leak. Use the [leak signals](#leak-signals) for those.
- **Water Rate L/min** (`main/rate_lpm`) is computed from the total: the average of the last 90 s, and 0 after 2 minutes without a new litre. It lags a little, but works without the flow line. Keep it if your existing automations depend on it.

## Self-alignment

With `alignment.auto_locate: true` the camera may be moved, turned or re-seated; no configuration changes. The reference photo and `layout.json` describe the meter once, and only the transform between a photo and that reference is found again.

- **Starts** when photos arrive but the display can't be aligned for 3 cycles, or can't be read for 5 minutes, or when you press **Find display again**. Not for dark photos or an unreachable camera. A bump the everyday alignment absorbs badly counts too: the classic reader still returns nine digits, but the geometric reader finds most of them out of place.
- **Adopts** a new position after three photos, over at least two rotations of the display, that were each solved from scratch, agree on the place, and show totals that fit each other, the flow line and the held total. Until then the held total stands and nothing new is published. A held total up to 100 L too high (a misread) doesn't block it, but needs the gate's longer proof.
- **Reads** the total with the geometric reader when the new place is more than 15 px from where the reference photo was taken, also with `digital.reader: shadow`: it proved the position. With `classic` it can't, so use `shadow` or `geometric`. Where the classic reader disagrees, a reading may continue the total but never lower it.
- **Remembers** the last five places in `paths.pose_dir` and continues from the newest after a restart. A different `reference.jpg` makes them invalid.
- **Reports** on `{mqtt.topic}/alignment` as JSON: `tracking`, `searching`, `checking`, `moved` (once a reading at the new place was accepted), `lost` (no reading for 15 minutes, with the reason; said once, until a reading ends it). The message is retained and `at` holds its time, so an automation can ignore a replay.
- **Limits:** the whole number row must be in the picture, sharp, and free of glare. Tested up to 25° rotation, 30 % size change and some tilt, and upside down. A new physical meter doesn't fit the held total: use `--reset-total`.

Setting it up once, with per-digit cells in the config, the camera in place, and a sharp `reference.jpg` that shows the numbers. From the repo directory:

```bash
# --digits and --flow-digits: what the reference photo shows.
# --flow-boxes: one rough box per flow digit, in pixels of the reference photo (leave both flow options out to skip the flow line).
~/watermeter/venv/bin/python3 tools/build_layout.py --digits 000056.989 --flow-digits 00.000 --flow-boxes "x,y,w,h x,y,w,h ..."
# Try it on any raw photo; writes only some-raw-photo.jpg.located.jpg
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --locate some-raw-photo.jpg
```

Then set `alignment.auto_locate: true` and `digital.reader: shadow` (or `geometric`), remove `rois.digital.flow` and `flow_digits` from the config if they are set (with them every photo counts as `wrong_view`), and restart the service. Build the layout again whenever `reference.jpg` is replaced.

## Leak signals

On a digital meter `wtm/leak.py` publishes four signals on `{mqtt.topic}/leak` (JSON, with `mqtt.discovery: device` also as entities):

| Signal | On when | 
|---|---|
| `burst` | 20 L/min or more over at least 2 minutes, with at least two rising readings, or the gate follows a burst |
| `tap` | no pause of 3 minutes for 45 minutes |
| `toilet` | no pause of 15 minutes for 6 hours |
| `slow` | no pause of 60 minutes for 24 hours |

They depend on when the total last changed, never on the flow rate, which reads 0 between the litres of a small leak. Missing readings stop the clocks: they are neither a pause nor use. The state survives restarts (`leak.json`). `litres_15min` and `litres_60min` come with `steps_15min` and `steps_60min`, the number of readings that rose: one misread is one step, and a litre or two of background loss can join it, so ask for four before closing a valve. The limits are constants in `wtm/leak.py`; check them against your own history with `WATERMETER_HISTORY=file pytest tests/test_leak.py`. What to do about a signal (warn, close a valve) belongs in Home Assistant.

## Meter-swap procedure

When your water company replaces the physical meter, the ROIs won't match and the running total will reset to 0 on the new meter. Walk through:

**With `mqtt.discovery: device` the total needs only one thing: press "New meter installed" on the device page** (or run `--reset-total` with the service stopped). The first confirmed reading decides. A reading below half of the old total (and more than 1 m³ lower), or more than 5 m³ above it, is another meter: Home Assistant gets `last_reset` before the new value, so the Energy dashboard counts from there. Anything closer is the same meter, and only the total is corrected. Without the button the old total is held and the status says `backward`; the service never takes a far lower reading for a correction by itself. If the new meter looks the same and the camera sits the same way, nothing else is needed. Otherwise:

### 1. Stop the service

```bash
launchctl unload ~/Library/LaunchAgents/com.watermeter.ocr.plist
```

### 2. Delete the old alignment reference

```bash
rm ~/watermeter/reference.jpg
```

Then take a new one while the display shows the numbers: `~/watermeter/venv/bin/python3 save_reference.py`. Without it, the service saves the first photo after the restart, whatever it shows. If you use `layout.json`, delete it too and build it again after calibrating ([Self-alignment](#self-alignment)): it holds the digit positions of the old reference photo.

### 3. Calibrate ROIs against a live frame

From the repo directory:

```bash
~/watermeter/venv/bin/python3 calibrate.py
# Or with activation:
source ~/watermeter/venv/bin/activate && python3 calibrate.py
```

A browser tab opens at `http://127.0.0.1:8765/?token=…` showing the current meter image. Every request needs that per-run token, so open the exact URL printed in the terminal; a URL without it gets 403. This stops other LAN hosts and cross-site pages from rewriting the config. With `--host 0.0.0.0` (to use a phone at the meter), open the printed URL with the Mac's LAN address, and stop the tool when you're done. The sidebar reflects the `meter.type` you have in config:

- **Mechanical** → 1 digits window + 4 dial ROIs + 3 alignment anchors.
- **Digital** → per-digit cells (as many as `digital.total_regex` / `flow_regex` accept: 6 integer + 3 fractional by default), the legacy line ROIs (total, total integer, total fractional, flow), which need Apple Vision, and 3 alignment anchors. Leave all flow ROIs empty with `digital.reader: shadow` or `geometric`. Cells are positional: an empty cell before a drawn one is rejected (it would shift every later digit), and the cell counts must match the parser.

For each ROI in the sidebar:

1. Click the row (turns amber — "draw mode").
2. Drag a rectangle on the image to place it.
3. (Mechanical dials only) set `rotation` and `zero_angle_deg` in the sidebar.

Iterate. Click **Test current config** whenever you want to check the result. Mechanical: each dial's reading and confidence. Digital: the service's real pipeline (decode, alignment, per-digit / line OCR, parsing, validation; always with the classic reader) runs on the last fetched frame and shows the reading, or why it failed (for example a diagnostic view), with each cell's digit in the sidebar. Nothing is published, and the live service's files are untouched. When everything looks right:

4. Click **Save to config.yaml**. A toast confirms the backup filename.

The tool validates before writing — invalid ROIs show an error toast and the live file is untouched.

### 4. Reset the accumulated total

The new meter starts at its own reading (usually 0 m³, sometimes the utility pre-loads a number). Tell `watermeter.py` to reset `state.json` so the monotonic and big-jump guards accept the new value:

```bash
# Whatever the new meter shows (recommended): the next readings that agree become the baseline
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total

# Or a value you give. It must be what the meter shows now: the next readings are checked against it
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total 12.345
```

What this does:
- Backs up the existing `~/watermeter/state.json` to `state.json.bak.<timestamp>`.
- Writes a fresh state: `total=VALUE, ts=now`, or no total at all without VALUE. On a digital meter without VALUE, the old total is kept as `swap` until the first confirmed reading shows whether it's another meter; with VALUE that is decided at once. Only for another meter is Home Assistant given `last_reset`. A mechanical meter takes the first reading as it is and never sends `last_reset`: Home Assistant counts the drop as negative use, so correct it in the statistics.
- Deletes `leak.json` and `state.json.prev`: the step to the new total isn't water.
- Exits immediately — does NOT enter the capture loop. While the service is running it refuses with exit code 75.

### 5. Restart the service

```bash
launchctl load ~/Library/LaunchAgents/com.watermeter.ocr.plist
```

### 6. Watch it come up

```bash
tail -f ~/watermeter/watermeter.log
```

Confirm that the **Water Total** sensor in Home Assistant shows the new reading. On a digital meter it stays "unavailable" after a reset until two readings at least 15 s apart agree, which takes a minute or two. If it takes longer, look for `Giving up this cycle` in the log, then check the broker.

### Swapping from a mechanical meter to a digital one

The procedure is the same as above, with three differences:

1. **Set `meter.type: digital`** in `~/watermeter/config.yaml` *before* running `calibrate.py` (so the UI shows digit cells instead of dials), and add a rough `rois.digital.total: [0.1, 0.25, 0.8, 0.2]`: a digital config without any total ROI is invalid, and `calibrate.py` refuses to start with it. The digit cells you draw replace it.
2. **Recommended**: bump `processing.interval_sec` to `15` — see "Retry budget" under the [Digital meter](#digital-meter) section.
3. **Run `--reset-total`** without a value, as in step 4. If you skip it, the service still sees `meter_type: mechanical` in `state.json`, logs `state.json meter_type='mechanical' != config meter_type='digital'; discarding prev_total`, and takes the next readings that agree as the baseline. But Home Assistant is then not told about the new meter and counts the drop as negative use.

Example end-to-end after the new meter is installed:

```bash
launchctl unload ~/Library/LaunchAgents/com.watermeter.ocr.plist
# Edit ~/watermeter/config.yaml: meter.type: digital, a rough rois.digital.total, processing.interval_sec: 15
~/watermeter/venv/bin/python3 save_reference.py                # fresh reference for the new face, showing the numbers
~/watermeter/venv/bin/python3 calibrate.py                     # draw the digit cells + anchors
~/watermeter/venv/bin/python3 watermeter.py \
    --config ~/watermeter/config.yaml --reset-total            # the first readings that agree become the total
launchctl load ~/Library/LaunchAgents/com.watermeter.ocr.plist
tail -f ~/watermeter/watermeter.log
```

## Manual ROI tuning (without the GUI)

If you're on a headless box or just prefer editing YAML:

1. Grab a current frame: `~/watermeter/venv/bin/python3 save_reference.py` — writes to `~/watermeter/reference.jpg`. It captures exactly like the service (`esp32.capture_mode`, including the ESPHome flash), checks the decode and the write, keeps the old reference as `reference.jpg.bak.<timestamp>`, and exits non-zero with the old file intact on any failure. Stop the LaunchAgent first. A new reference makes `layout.json` and the saved camera positions useless: build the layout again afterwards ([Self-alignment](#self-alignment)).
2. Open the image in any image viewer that shows pixel coordinates. (macOS Preview: tap `⌘-Shift-i` for inspector.)
3. For each ROI you want to define:
   - Measure top-left (x_px, y_px) and size (w_px, h_px) in pixels.
   - Compute normalized: `x = x_px / image_width`, etc.
4. Write the values into `~/watermeter/config.yaml`.
5. Restart the service and watch `~/watermeter/debug/overlay_latest.jpg` — the overlay shows the computed boxes. Nudge until they hug the correct regions.

The calibration GUI does all of this interactively, but the manual path works fine if you already know the coordinates.

## `state.json` and `--reset-total`

`~/watermeter/state.json` holds the total across restarts; the version before it is kept as `state.json.prev` and used if the file is unreadable. A digital meter also keeps `leak.json` (leak clocks), `discovery.json` (which discovery Home Assistant was told), `poses/` and `corpus/`. Schema of `state.json`:

```json
{
  "total": 12345.678,
  "total_l": 12345678,
  "ts": 1700000000.0,
  "dial_histories": {
    "dial_0": [5.1, 5.2, 5.3, ...],
    "dial_1": [...]
  }
}
```

- `total` — last published m³. Compared against each new reading for the monotonic and big-jump guards (mechanical).
- `total_l` — the same total in integer litres, written by the digital path (`ReadingGate`).
- `ts` — Unix timestamp of that reading. Used to compute flow rate.
- `dial_histories` — last ~20 readings per dial, for temporal validation and prediction. Can be safely cleared if bad readings polluted it.
- `meter_type` — which pipeline wrote the file. If it doesn't match the config, the saved total is ignored.
- `swap`, `meter_since` — the old total while a meter swap is being decided, and the time of the last swap, sent to Home Assistant as `last_reset`. Don't edit them.

### When to use `--reset-total` vs hand-editing

- **Use `--reset-total`** after a physical meter swap, a known bad data point, or any situation where the running total no longer reflects reality. It backs up the old state and writes a known-good new one.
- **Hand-edit** if you want to tweak just `dial_histories` (clear one dial's history without nuking the total) or correct a numeric typo. Stop the service first; edit; restart. No backup is made automatically — copy the file before editing.

Safety on `--reset-total`:
- Rejects negative values.
- Rejects `inf`. `nan` counts as no value: the total is forgotten.
- Always backs up the old `state.json`.
- Does not touch `config.yaml`, `reference.jpg`, MQTT state, or the LaunchAgent.

## Troubleshooting common misconfigurations

**Every dial reads mirrored (2 shows 8, 3 shows 7, while 0 and 5 are right).**
- `rotation` is inverted. Switch all dials between `cw` and `ccw` and re-test. If instead every dial is off by 5, `zero_angle_deg` is wrong by 180°.

**One dial consistently reads ~3 off in the same direction.**
- `zero_angle_deg` is off for that dial. Nudge by `-5°` or `+5°` until the test reading matches the physical needle.

**Integer digits flip early or late around rollover.**
- Adjust `digits.rolling_threshold_up` / `rolling_threshold_down`. Tighter thresholds (0.85 / 0.15) flip sooner; wider thresholds (0.95 / 0.05) flip later.

**Readings lag way behind the physical meter.**
- Digital: look for `Giving up this cycle` in the log. It names the reason (`too_fast`, `candidate`, `backward`) and what the gate is waiting for.
- Mechanical: usually the reading is further from the held total than `big_jump_guard` allows. Then the old whole m³ stay and only the dials are followed. Check the log for `OCR integer jump` ... `exceeds guard; trusting dial fractions` (`CLAMP: big jump detected` appears only with a guard below 1 m³). After a meter swap, run `--reset-total`. If you legitimately see > 2 m³ per 10 s of flow, raise `big_jump_guard` — rare for residential use.

**Long stretches of `validate_failed` and the service won't recover.**
- Digital path: `ReadingGate` frees a total trapped above the meter by itself (`rebaseline`, after 1 to 30 minutes depending on the size, see [Acceptance policy](#acceptance-policy-readinggate)), but not to less than half of it: that looks like a new meter. The reason `validate_failed` means that the flow ROI couldn't be read; remove it from the config to stop that. Look for `Giving up this cycle` warnings; they carry the digits, litres and gate detail. The notes below describe the mechanical path.
- Mechanical path: a total held by `big_jump_guard` doesn't free itself. Every held cycle refreshes `ts` in `state.json`, so `big_jump_rate_per_day` only adds allowance while no photo arrives. Run `--reset-total`, or raise `big_jump_guard` for one correction.

**Alignment keeps failing (digital: `align_failed` in the log; mechanical: red boxes in the overlay).**
- If the camera moved, don't replace the reference. On a digital meter turn on [self-alignment](#self-alignment); otherwise put the camera back. All ROIs belong to `reference.jpg`, so a new one means calibrating again, and rebuilding `layout.json` if you use it.
- Check your `anchor_rois` — they must not overlap the needles or rolling digits. Use [`overlay_example.jpg`](../overlay_example.jpg) or a captured frame to verify.
- Lower `alignment.min_matches` if the camera gives a noisy image (trade-off: more false positives).

**Home Assistant shows Water Total as "unavailable".**
- No reading was accepted for `mqtt.stale_after_sec` (10 minutes). Look for `Giving up this cycle` and `Capture failed` in the log.
- Or MQTT is not connected. Check logs for `MQTT connect rejected` (bad credentials) or `MQTT disconnected`. Also verify the broker is reachable: `mosquitto_sub -h <host> -t 'home/watermeter/#'`.

**HA accepts readings but Water Total appears to reset.**
- The sensor uses `state_class: total` (a net register, so dips are legitimate). Home Assistant learns about a new meter from `last_reset`, which only a digital meter sends: after **New meter installed** or `--reset-total`, and only if the new reading belongs to another meter. On a mechanical meter, or if you edited `state.json` instead, the difference is in the statistics as use: correct it there. Deleting `state.json` alone resets nothing: the service goes on from `state.json.prev`.
