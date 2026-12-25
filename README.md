# Water Meter OCR (Mac + ESP32 PoE)

Reads a water meter using an **ESP32-S3 AI-on-the-Edge Cam** for image capture and a **Mac** for fast, robust processing. Two pipelines are supported, selectable via `meter.type`:

- **Mechanical** (default): odometer digits + 4 red-pointer dials. Apple **Vision** per-digit OCR (full/top/bottom) resolves rolling digits; OpenCV reads the analog dials.
- **Digital**: fully electronic LCD (e.g. Qalcosonic W1) with total and instant-flow lines. No dials, no digit composition. With one box per digit (what the author runs), OpenCV classifies the seven segments of every digit in memory, without Apple Vision; a box around a whole line is still read with Apple Vision line OCR. Handles the display's rotating views (numeric + two diagnostic) by retrying within a cycle and, optionally, by timing the photos to the numeric view (`digital.view_sync`), and accepts readings through `ReadingGate` (integer litres: plausible forward steps at once, doubtful ones only once confirmed, backward steps held unless several consecutive readings agree on a lower total; see [docs/CONFIGURATION.md](./docs/CONFIGURATION.md)). The flow-line ROI is optional: if flash glare makes both lines hard to capture cleanly, calibrate only the total and the service falls back to delta-computed rate.

Publishes **total (m³)**, **flow rate (m³/min)**, **liters/min**, and an **overlay camera feed** to Home Assistant via **MQTT**. Digital mode additionally publishes **`water_flow_m3h`** — the instant flow read straight off the LCD (more responsive than the delta-based rate) — when the flow line has an ROI or is part of `layout.json` (`digital.reader: shadow` or `geometric`). With `mqtt.discovery: device` a digital meter also gets diagnostics, leak signals and controls in Home Assistant.

<p align="center">
  <img src="./overlay_example.jpg" alt="Overlay of a mechanical meter, from an older version without confidence colors" width="520">
</p>

---

## Why this project?

* The ESP32’s built-in models are great but each processing round takes one or more minutes to read a single image capture.
* This shifts OCR and logic to your Apple silicon Mac (CPU/GPU/NPU), while the ESP32 reliably delivers lit images via PoE (I am using [this device](https://hackaday.io/project/203879-ai-on-the-edge-cam) since I wanted PoE for stable power and signal).
* **The Mac processes an image every 10 to 20 seconds with barely any additional load. This allows for almost instant reading of water consumption and flow.**
* It reproduces key AI-on-the-Edge ideas:

  * **Rolling digit** disambiguation (handles “in-between” digits)
  * Fraction from **floored dial digits** (no double counting)
  * **Image alignment** to resist small camera movements
  * **Monotonic guards** to prevent negative flow spikes & jumps

---

## Features

* Pulls lit photos from the ESP32, by `esp32.capture_mode`: `ai_on_the_edge` (default, `GET /capture_with_flashlight`), `esphome` (switches the flash over ESPHome's REST API) or `snapshot` (one request; the ESPHome board lights its own flash)
* ORB+RANSAC **alignment** to a saved reference frame
* Mechanical meters: per-digit Apple Vision OCR using "full / top / bottom" halves
* **Enhanced dial reading** with automatic center detection and multi-method needle detection
* **Auto-centering**: Automatically detects dial centers and adjusts ROIs for optimal positioning
* **Multi-method detection**: Uses both color-based (HSV) and edge-based (Hough lines) needle detection for robustness
* **Confidence scoring**: Every reading has a quality score with visual feedback in overlays
* **Dial reading** (×0.1, ×0.01, ×0.001, ×0.0001) with direction & zero-angle
* Correct **fraction** = `0.[tenths][hundredths][thousandths][ten-thousandths]`
* Rolling digits resolved using **×0.1 dial progress** + stickiness
* Digital meters:

  * Seven-segment reader in OpenCV, plus an optional geometric reader that gives every digit a quality margin (`digital.reader`)
  * A changed total is photographed again before it counts (`digital.verify_changes`)
  * The camera may be moved or turned without recalibrating: the service finds the display again by itself (`alignment.auto_locate`, off by default, needs `layout.json`; see [Self-alignment](./docs/CONFIGURATION.md#self-alignment))
  * [Leak signals](./docs/CONFIGURATION.md#leak-signals): burst, tap left running, running toilet, slow leak
  * Sampling by water use instead of a fixed interval (`processing.by_use`)
  * Raw photos of failed and corrected readings, and a few good ones, are kept in `~/watermeter/corpus` (300 at most; `processing.corpus_max_frames: 0` turns it off). They show the whole meter face with its serial number: don't publish them
* MQTT Discovery entities in Home Assistant: total, rate, flow and a debug overlay camera; see [Home Assistant](#home-assistant)
* Resilient: retries the camera, clamps unrealistic jumps, persists state
* macOS **LaunchAgent**: starts when the user logs in and is restarted if it stops

---

## Requirements

* macOS on Apple Silicon (the installer refuses other architectures)
* Building/installing requires CPython **3.15.2** on Apple Silicon (uv-managed by default); the deployed PyInstaller binary includes its Python runtime.
* [uv](https://docs.astral.sh/uv/) for that Python (`uv python install 3.15.2`), and a code-signing identity made once per Mac by `./setup-codesign.sh`
* Xcode Command Line Tools, for the Apple Vision helper. The first `./install.sh` always builds it, because the config template is for a mechanical meter; after that only mechanical meters and line OCR need it
* ESP32 camera reachable on the LAN, with AI-on-the-Edge firmware or ESPHome (`esp32.capture_mode`)
* MQTT broker (e.g., Mosquitto) + Home Assistant (MQTT integration)

---

## Locked build dependencies

The installer defaults to uv-managed CPython 3.15.2 on arm64. Set `WTM_PYTHON`
to an alternative interpreter only if it has that exact version and architecture.
Runtime, test and build inputs are in `requirements.txt`, `requirements-dev.txt`
and `requirements-build.txt`. The two generated locks include exact versions
and hashes. Build tools install first; PyYAML's source build then uses those
pinned tools without build isolation or a previously cached local wheel.

To refresh the locks on the target platform:

```sh
WTM_PYTHON="$HOME/.local/share/uv/python/cpython-3.15.2-macos-aarch64-none/bin/python3.15"
uv pip compile --upgrade --generate-hashes --python "$WTM_PYTHON" \
  --python-platform aarch64-apple-darwin -o requirements-build.lock requirements-build.txt
uv pip compile --upgrade --generate-hashes --python "$WTM_PYTHON" \
  --python-platform aarch64-apple-darwin -o requirements.lock \
  requirements.txt requirements-dev.txt requirements-build.txt
```

Test a change in a separate checkout before you install it. `WTM_ROOT` moves the
files but not the LaunchAgent: an install with another `WTM_ROOT` still replaces
`~/Library/LaunchAgents/com.watermeter.ocr.plist` and so the running service.

## Install

The installer uses the managed CPython 3.15.2 interpreter and hash-locked dependencies to set up `~/watermeter/venv/`, builds the Apple Vision helper `bin/ocr` from `ocr.swift` only if the config needs it (a mechanical meter, or line OCR of a digital display) or with `--with-vision`, bundles and signs the service as the PyInstaller binary `~/watermeter/bin/watermeter` (the LaunchAgent runs that binary, not `python3 watermeter.py`), and places starter config & state paths.

```bash
setopt interactivecomments
brew install uv && uv python install 3.15.2                   # the Python the installer expects
./setup-codesign.sh                                           # once per Mac: the signing identity
./install.sh                                                  # also starts the service
launchctl unload ~/Library/LaunchAgents/com.watermeter.ocr.plist   # stop it while you set it up
open -e ~/watermeter/config.yaml                              # set ESP32 IP + MQTT + meter type (see below)
~/watermeter/venv/bin/python3 save_reference.py               # take a clean reference shot
~/watermeter/venv/bin/python3 calibrate.py                    # interactive ROI calibration
launchctl load ~/Library/LaunchAgents/com.watermeter.ocr.plist
tail -F ~/watermeter/watermeter.log                           # -F: the log rotates at 10 MB
```

> The LaunchAgent starts the service when the user logs in; on a Mac without a screen, turn on automatic login.
> On the first start macOS asks on the Mac's screen whether `watermeter` may find devices on the local network. Allow it, or the camera can't be reached. The signature keeps that permission across updates. When updating to newer code on an already-installed Mac, see [Updating an existing installation](#updating-an-existing-installation).
> Uninstall: see [Uninstall](#uninstall).

> **Don't run `python3 calibrate.py` with the system Python** — it will fail with `ModuleNotFoundError: No module named 'cv2'`. Use the deployed venv (`~/watermeter/venv/bin/python3 ...`) or activate it first (`source ~/watermeter/venv/bin/activate`). See [docs/CONFIGURATION.md § Local development environment](./docs/CONFIGURATION.md#local-development-environment).

---

## Updating an existing installation

When new code lands in this repo and you've already installed the service on the target Mac:

1. Pull the latest code in the cloned repo:

   ```bash
   cd /path/to/watermeter_ocr
   git pull
   ```

2. Re-run the installer from the repo directory:

   ```bash
   ./install.sh
   ```

   This:
   - builds the signed PyInstaller binary in `build-tmp/` (and `bin/ocr`, only if the config needs Apple Vision or with `--with-vision`),
   - stages them in `~/watermeter/bin/.staged/` and runs the new binary's `--check-config` against your live config (health gate 1; on failure the running service is untouched),
   - keeps the running binaries as `bin/watermeter.prev` / `bin/ocr.prev`, swaps the new ones in, refreshes the LaunchAgent plist and restarts it,
   - waits for the service to stay up on one pid for 20 s (health gate 2) and, if the old release was reading the meter, for an accepted reading within 5 min (health gate 3; don't interrupt it), and rolls back to `*.prev` automatically if either fails,
   - preserves your `~/watermeter/config.yaml`, `state.json`, `leak.json`, `reference.jpg`, `layout.json`, and everything under `debug/`, `corpus/` and `poses/`.

   To go back to the previous release by hand: `./release.sh rollback`. It restores the binaries and the LaunchAgent plist, and the previous `config.yaml` only if the old program rejects the current one (yours is kept as `config.yaml.rolled-back`). If that release is older than `mqtt.discovery`, first set it back to `components`, restart the service and wait 15 s. `./release.sh status` runs health gate 2.

3. Confirm the service came back up:

   ```bash
   launchctl list | grep watermeter
   tail -F ~/watermeter/watermeter.log
   ```

> The installer only copies `config.yaml` from the repo if `~/watermeter/config.yaml` is missing — your tuned settings survive. When a release adds new config keys, the service picks them up via `load_config`'s built-in fallbacks; the commit log says when a default changes. A key the release doesn't know (a typo, or one that was removed) makes `--check-config` fail, so the installer stops before it replaces anything; see [docs/CONFIGURATION.md § Validation](./docs/CONFIGURATION.md#validation).

> Don't switch `meter.type` in the same step as an update: a digital meter that isn't calibrated yet gives no accepted reading within 5 min, so health gate 3 rolls the release back. Update first, then follow [docs/CONFIGURATION.md § Swapping from a mechanical meter to a digital one](./docs/CONFIGURATION.md#swapping-from-a-mechanical-meter-to-a-digital-one). When switching meter types, run `~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total` once (service stopped) so the next readings become the new baseline.

---

## Configuration

Your config lives at `~/watermeter/config.yaml`. The service reads it only when it starts: after a change run `launchctl unload ~/Library/LaunchAgents/com.watermeter.ocr.plist && launchctl load ~/Library/LaunchAgents/com.watermeter.ocr.plist`. If `load` reports error 5, the old process is still stopping (up to 20 s): run the `load` part again. The defaults work for a 640×480-ish frame; adjust ROIs to your meter.

> **For step-by-step configuration, meter-swap, and troubleshooting see [docs/CONFIGURATION.md](./docs/CONFIGURATION.md).** The easiest way to (re)align ROIs to a meter is to run `~/watermeter/venv/bin/python3 calibrate.py` — it opens a browser page with your live ESP32 frame where you drag rectangles and save. When the physical meter is replaced, press **New meter installed** in Home Assistant (digital meter with `mqtt.discovery: device`), or run `~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total` with the service stopped, to forget the old total so the new meter's reading is accepted.

> The YAML below is an **illustrative example for a mechanical meter** — the exact ROI coordinates and dial rotations it uses will not match your hardware. The installer seeds `~/watermeter/config.yaml` from [`config.yaml`](./config.yaml) in the repo, a template for the author's previous, mechanical meter with a commented-out digital example at the end. Use either as a starting point and tune with the debug overlay. For a digital meter set `meter.type: digital` and add a rough `rois.digital.total: [0.1, 0.25, 0.8, 0.2]` before you run `save_reference.py` or `calibrate.py`: both refuse a digital config without a total ROI. The digit cells you draw replace it. See [docs/CONFIGURATION.md § Digital meter](./docs/CONFIGURATION.md#digital-meter).

```yaml
esp32:
  base_url: "http://192.168.1.90"

processing:
  interval_sec: 10
  retry_backoff_sec: 5
  image_path: "/tmp/water_raw.jpg"
  image_timeout: 8
  save_debug_overlays: true
  debug_dir: "~/watermeter/debug"
  debug_keep_latest_only: true

paths:
  state_path: "~/watermeter/state.json"
  ocr_bin:    "~/watermeter/bin/ocr"  # installed by install.sh (built from ocr.swift)
  log_path:   "~/watermeter/watermeter.log"

mqtt:
  host: 127.0.0.1
  port: 1883
  username:
  password:
  topic: "home/watermeter"
  ha_discovery_prefix: "homeassistant"
  client_id: "water-ocr-mac"

overlay:
  publish_mqtt: true
  camera_topic: "home/watermeter/debug/overlay"
  camera_name: "Water Meter Overlay"
  camera_unique_id: "water_overlay_macocr"
  jpeg_quality: 85
  font_scale: 1.2
  font_thickness: 3
  outline_thickness: 6
  line_thickness: 2

digits:
  count: 5                    # 5 odometer digits
  per_digit_inset: 0.10
  rolling_threshold_up: 0.92  # windows to allow roll-over
  rolling_threshold_down: 0.08

# ROIs in normalized [x,y,w,h] (relative to full image)
rois:
  # One window around all 5 odometer cells; the code splits evenly.
  digits: [0.282, 0.219, 0.469, 0.135]

  # Dials ordered by precision: ×0.1 (rightmost) → ×0.0001 (leftmost)
  dials:
    - name: dial_0_1
      roi: [0.6266, 0.5792, 0.1391, 0.1854]
      factor: 0.1
      rotation: "ccw"
      zero_angle_deg: -90
    - name: dial_0_01
      roi: [0.5344, 0.7083, 0.1484, 0.1979]
      factor: 0.01
      rotation: "cw"
      zero_angle_deg: -90
    - name: dial_0_001
      roi: [0.4047, 0.7563, 0.1438, 0.1917]
      factor: 0.001
      rotation: "ccw"
      zero_angle_deg: -90
    - name: dial_0_0001
      roi: [0.2469, 0.6625, 0.1406, 0.1875]
      factor: 0.0001
      rotation: "cw"
      zero_angle_deg: -90

postproc:
  monotonic_epsilon: 0.0005   # mechanical: a backward step up to this (m³) is published, a larger one is held
  big_jump_guard: 2.0         # mechanical: block unrealistic jumps (m³); digital uses ReadingGate (see docs/CONFIGURATION.md)

alignment:
  enabled: true
  reference_path: "~/watermeter/reference.jpg"
  use_mask: true
  anchor_rois:
    - [0.18, 0.00, 0.64, 0.28]
    - [0.05, 0.28, 0.30, 0.22]
    - [0.70, 0.24, 0.25, 0.25]
  nfeatures: 1200
  ratio_test: 0.75
  min_matches: 40
  ransac_thresh_px: 3.0
  max_scale_change: 0.08
  max_rotation_deg: 15
  warp_mode: "similarity"
  write_debug_aligned: true        # mechanical: keep it on, the digits are read from this file

# Auto-centering: automatically detects and centers dials for improved accuracy
auto_centering:
  enabled: true                    # Enable automatic dial center detection and ROI adjustment
  smoothing_alpha: 0.3             # size of the ROI shift (0 = none, 1 = largest)
  min_confidence_threshold: 0.4    # Log warning if dial detection confidence drops below this
```

### ROI tips

* Use `overlay_example.jpg` (or the generated `~/watermeter/debug/overlay_latest.jpg`) to see what to tweak.
* Odometer: adjust `rois.digits` (x,y,w,h). Increase `digits.per_digit_inset` if boxes touch the plastic frame.
* Dials: keep the ROI tight and square; set `rotation` (`cw`/`ccw`) and nudge `zero_angle_deg` by ±5–10° until the numeric label matches the tick marks.

---

## How it works (short version)

* **Fraction** published = sum of **floored** dial digits scaled by their factors
  `0.1*D₁ + 0.01*D₂ + 0.001*D₃ + 0.0001*D₄`
* **Rolling digits**: resolver uses **×0.1 dial as smooth progress** (0..1) and sticks to the previous digit away from roll windows; at the edges it uses OCR **top/bottom** halves.
* **Alignment**: ORB features + similarity transform with RANSAC; a mask constrains matches to stable printed areas.
* The first two points are for mechanical meters. A **digital meter** goes: photo → alignment → seven segments per digit → regex → `ReadingGate`; see [docs/CONFIGURATION.md § How the pipeline works](./docs/CONFIGURATION.md#how-the-pipeline-works).

---

## Enhanced Dial Reading

This section is about mechanical meters (`meter.type: mechanical`). A digital meter uses none of it.

### Automatic Center Detection

Previously, the system assumed dial centers were at the geometric center of each ROI. This caused angle calculation errors if ROIs were slightly misaligned. Now:

* **Needle Hub**: Takes the thickest point of the red needle as the center
* **Hough Circle Detection**: If no needle is found, looks for the circular dial face in the ROI
* **True Center Calculation**: Measures the needle's angle from that detected center, wherever it is in the ROI
* **Confidence Scoring**: Returns a quality score indicating detection reliability (boosted when dial markings are found)
* **Graceful Fallback**: If neither is found, falls back to geometric center with low confidence

The printed 0 and 5 only raise the confidence of a circle match. Nothing here corrects rotation or lens distortion: rotation is handled by aligning the whole photo to the reference, and a dial that is off by a constant angle by its `zero_angle_deg`.

### Multi-Method Needle Detection

Instead of relying on a single detection method, the system now uses two complementary approaches:

1. **Color-Based Detection** (Enhanced)
   - Detects red needle using HSV color space thresholding
   - Applies morphological operations to clean up noise
   - Calculates confidence based on contour characteristics

2. **Edge-Based Detection** (NEW)
   - Uses Canny edge detection and Hough line transform
   - Finds lines passing near the dial center
   - Independent of lighting and color conditions

**Smart Fusion**: 
- When both methods succeed and agree (within 30°): averages results with boosted confidence
- When methods disagree: uses highest confidence result with reduced confidence penalty
- When both fail: falls back to previous reading or predicted value based on flow trend

This approach makes the system much more robust to:
- Varying lighting conditions
- Reflections and glare on dial faces
- Shadows from different angles
- Dirty or partially obscured dials

### Temporal Validation & Prediction

The system now uses reading history to validate and improve accuracy:

**Historical Validation**:
- Compares current reading against recent history (last 5-20 readings)
- Validates that changes are physically plausible (water meters don't change instantly)
- Detects outliers and suspicious jumps
- Adjusts confidence based on consistency with trends

**Predictive Reading**:
- Calculates expected reading based on flow rate trends
- Helps resolve ambiguous readings near dial transitions
- Blends predicted and detected values when detection confidence is low
- Especially useful when a dial is between two positions

**Benefits**:
- Prevents spurious readings during momentary detection failures
- Smooths readings during dial transitions (e.g., when needle passes between 9 and 0)
- Detects anomalies (sudden jumps, backwards flow)
- More stable published values even with occasional poor image quality

Example: If dial reads 9.8, 9.9, then detection is unclear, the system predicts ~10.0/0.0 based on trend, improving accuracy during the transition.

### ROI Auto-Centering

The service nudges each dial's box towards the detected center. The shift is counted from the ROI in the config and stays below about 2 px with the default `smoothing_alpha`, so it doesn't replace a well-placed ROI. The reading doesn't depend on it, because the angle is measured from the detected center:

* **Dynamic Adjustment**: Shifts ROIs based on detected center offsets
* **Smooth Updates**: Uses exponential moving average (EMA) to prevent jitter
* **Stability**: Only applies adjustments when confidence is sufficient (>0.5)
* **Not for camera movements**: those are handled by the alignment to the reference photo

Configure in `auto_centering` section:
- `enabled`: Turn auto-centering on/off (default: true)
- `smoothing_alpha`: Size of the shift (0 = none, 1 = largest); the offset itself is averaged over several frames
- `min_confidence_threshold`: Logs warning when detection quality drops below this value

### Visual Feedback & Quality Monitoring

The debug overlays now provide rich visual feedback:

**Color-Coded Dial Boxes**:
- 🟢 **Green**: High confidence (>70%) - reading is reliable
- 🟡 **Yellow**: Medium confidence (40-70%) - reading is acceptable  
- 🔴 **Red**: Low confidence (<40%) - reading may be inaccurate

**Enhanced Labels**:
- Each dial shows: `8.40 (85%)` - value and confidence percentage
- White crosshairs indicate detected dial centers
- Digit boxes remain green (aligned) or red (alignment failed)

The overlay of a digital meter shows each digit box with the digit it read (`?` = unreadable) and, on a failed photo, a banner `REJECTED: <reason>`. It is redrawn when the total or the status changes and otherwise every 10 minutes (`overlay.idle_interval_sec`), so an older time stamp is normal.

**Logging**:
- Warnings logged when confidence drops below threshold
- Readings and confidences of every dial are on the overlay, not in the log: they are debug messages, and the service logs at INFO without a setting for it

---

## Home Assistant

Entities are auto-created via MQTT Discovery on startup, on the device **Water Meter (Mac OCR)**. Home Assistant makes the ids from the device and entity names; check them on the device page:

| Entity | Id on a new installation | |
|---|---|---|
| Water Total | `sensor.water_meter_mac_ocr_water_total` | m³, `total`: a net register, so small dips are legitimate |
| Water Rate | `sensor.water_meter_mac_ocr_water_rate` | m³/min; not with `mqtt.discovery: device` |
| Water Rate L/min | `sensor.water_meter_mac_ocr_water_rate_l_min` | L/min |
| Water Flow | `sensor.water_meter_mac_ocr_water_flow` | m³/h from the LCD; digital, if the flow line is read (with `mqtt.discovery: device` only when it is read from `layout.json`) |
| Water Meter Overlay | `camera.water_meter_mac_ocr_water_meter_overlay` | latest debug overlay image |

`mqtt.discovery: device` (digital meters only; the default is `components`) announces everything as one device and adds:

* diagnostics: reading status, last reading, success rates, photo time, camera reachable, lowest digit margin, camera alignment
* leak signals: burst, left running, never pauses, slow leak, and the litres of the last 15 and 60 minutes
* controls: **Read now**, **New meter installed**, **Find display again** (with `alignment.auto_locate`) and **Pause for aiming** (ends by itself after 15 minutes)

Switching between the two keeps entity ids and history. See [docs/CONFIGURATION.md](./docs/CONFIGURATION.md#leak-signals) for the limits of the leak signals.

The total, rate and flow sensors carry an availability topic (default `<mqtt.topic>/status`, retained LWT `offline`); the service publishes `offline` once no reading has been accepted for `mqtt.stale_after_sec` (600 s; 0 disables). The overlay camera has no availability. With `mqtt.discovery: device` the last will is on `<mqtt.topic>/service` instead, and `<mqtt.topic>/status` only says whether the reading is fresh, so diagnostics stay readable while readings fail.

Example Lovelace card:

```yaml
type: vertical-stack
cards:
  - type: gauge
    entity: sensor.water_meter_mac_ocr_water_rate_l_min
    name: Flow L/min
    min: 0
    max: 25
  - type: sensor
    entity: sensor.water_meter_mac_ocr_water_total
    name: Total m³
  - type: picture-entity
    entity: camera.water_meter_mac_ocr_water_meter_overlay
    camera_view: live
    show_state: false
```

---

## Developing / the OCR helper

The code is in the `wtm/` package; `watermeter.py` is the entry point and [AGENTS.md](./AGENTS.md) has the map. Run the tests from the repo with `~/watermeter/venv/bin/python3 -m pytest -q`; GitHub runs them on every push to `main` and on pull requests. `tools/replay.py` scores the digit reader against the saved photos in `~/watermeter/corpus`, `tools/build_layout.py` writes the `layout.json` that the geometric reader and self-alignment need.

`ocr.swift` implements the small Apple Vision CLI used for mechanical meters and for line OCR of a digital display. A digital meter with one box per digit doesn't use it:

```
ocr <image_path> x y w h [--half full|top|bottom] [--mode digit|line]
```

In `digit` mode (default) it outputs a single digit (`0`..`9`) or an empty line, in `line` mode the digits and `.` of the whole box.
The installer compiles it to `~/watermeter/bin/ocr` when the config needs it or with `--with-vision`. You can replace it with your own (e.g., CoreML, Tesseract, ONNX) as long as the CLI contract holds, but the next `./install.sh` that builds it puts the original back.

---

## Troubleshooting

The log is `~/watermeter/watermeter.log`. It rotates at 10 MB and five old files are kept (`paths.log_max_bytes`, `paths.log_backup_count`), so follow it with `tail -F`.

**Digital meter: no new readings**

* `grep "Giving up" ~/watermeter/watermeter.log | tail` names the reason: `wrong_view` or `parse_failed` (diagnostic view, glare or boxes in the wrong place), `align_failed` (the camera moved), `dark_frame` (the flash was off), `no_frame` (camera unreachable), `unstable` (photos of a changed total disagree), `implausible` (read, but held by `ReadingGate`).
* After moving the camera with `alignment.auto_locate: true`, wait a few minutes; nothing has to be recalibrated. Without it, put the camera back, or take a new reference with `save_reference.py` and redraw the boxes.
* With `implausible backward` after a new physical meter: press **New meter installed** or use `--reset-total`.

The rest of this section is about mechanical meters, except the overlay camera.

**Dial shows low confidence consistently**

* Check the debug overlay - is the ROI properly framing the dial?
* Look for the white crosshair - exactly in the middle of the box usually means that no center was found and the middle was assumed
* Verify dial face is clean and clearly visible in the image
* Check for reflections or glare on that specific dial
* If needed, adjust that dial's ROI in config.yaml to better frame the dial face
* Try lowering `min_confidence_threshold` if warnings are too frequent

**Dials showing yellow or red boxes**

* Yellow (40-70% confidence) is acceptable but monitor over time
* Red (<40% confidence) indicates detection problems:
  - Check for obstructions or dirt on dial face
  - Verify lighting is adequate and consistent
  - Review ROI positioning in overlay image
  - Consider increasing ROI size to fully capture dial

**ROI adjustments seem wrong or dials are drifting**

* Auto-centering moves a box by less than about 2 px; to rule it out, set `auto_centering.enabled: false`
* Red digit boxes mean that the photo wasn't aligned to the reference, so every box is off: check `alignment.anchor_rois`
* If all boxes are off in the same way, take a new reference with `save_reference.py` and redraw the ROIs with `calibrate.py`

**Readings are unstable/jittery**

* Check if physical meter has a loose or damaged needle
* Verify camera is stable and not vibrating
* Review multiple consecutive overlay images for patterns

**System rejects valid readings during high flow**

* Check the log for `CLAMP: big jump detected`: that line means the reading was held
* If persistent, raise `postproc.big_jump_guard` to accept larger deltas
* Verify the dial ROIs are tight around each dial (loose ROIs pick up neighbour needles and confuse detection)

**Readings lag behind actual meter during flow changes**

* This is expected behavior — the rolling-digit resolver biases toward `prev_digit` in the stable zone and only flips at the thresholds
* Tighten the flip points by lowering `digits.rolling_threshold_up` (e.g. 0.85) or raising `rolling_threshold_down` (e.g. 0.15)
* Trade-off: faster flips = more sensitivity to transient OCR noise

**Overlay camera shows corrupted/empty image**

* We publish **raw JPEG bytes** to the topic set in `overlay.camera_topic`; discovery disables text decoding (`"encoding": ""`).
* Sanity test:

  ```bash
  mosquitto_pub -h <broker> -t home/watermeter/debug/overlay -f ~/watermeter/debug/overlay_latest.jpg
  ```

**Total seems stuck**

* Stop the service, run `~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total` and start it again to re-seed from the live reading. Deleting `state.json` isn't enough: the service then takes the old total from `state.json.prev`.
* Temporarily raise `postproc.big_jump_guard` to let a one-time correction pass.
* Ensure `digits.count` matches your display (5 for many MNK meters).

**Wrong digit around rollovers**

* Slightly tighten/loosen:

  ```yaml
  digits:
    rolling_threshold_up: 0.94
    rolling_threshold_down: 0.06
  ```
* Check the ×0.1 dial's reading and ROI on the overlay: it drives the rollover.

**Monitoring dial detection quality**

Check logs for confidence information:
```bash
tail -F ~/watermeter/watermeter.log | grep "Low confidence"
```

Review debug overlays regularly:
```bash
open ~/watermeter/debug/overlay_latest.jpg
```

Look for:
- Color-coded boxes indicating confidence levels
- White crosshairs at detected dial centers  
- Confidence percentages with each dial reading

---

## Uninstall

  ```bash
  launchctl unload ~/Library/LaunchAgents/com.watermeter.ocr.plist
  rm ~/Library/LaunchAgents/com.watermeter.ocr.plist
  rm -rf ~/watermeter          # config, state, reference and saved photos too
  # then delete the device "Water Meter (Mac OCR)" in Home Assistant: its discovery messages are retained
  ```


