# AGENTS.md

Guide for AI agents (and humans) working on `watermeter_ocr`. Complements [README.md](README.md) (user/install), [docs/CONFIGURATION.md](docs/CONFIGURATION.md) (config reference + meter-swap procedure), and [VISUAL_GUIDE.md](VISUAL_GUIDE.md) (dial algorithm).

## Orientation

A macOS service that reads a water meter from an ESP32 PoE camera at a set interval (optionally slower in quiet hours or, on digital meters, while no water runs), resolves the reading, and publishes to Home Assistant over MQTT. Two pipelines are selectable via `meter.type` in config:

- `mechanical` (default) — 5 odometer digits + 4 red-pointer dials, resolved with OpenCV (needle detection) + Apple Vision (per-digit OCR).
- `digital` — fully electronic LCD showing total (m³) and instant flow (m³/h) as two text lines. With per-digit boxes the seven-segment digits are classified with OpenCV (`wtm/digits.py`, `wtm/glyphs.py`) and Apple Vision isn't used; only line ROIs and digit-count subdivision go through Vision. No dials. Handles the display's rotating numeric/diagnostic views via in-cycle retry.

Entry point: `main()` in [wtm/app.py](wtm/app.py), started through [watermeter.py](watermeter.py). The pipelines share the capture helper, alignment, the MQTT client and the state helpers, but each has its own loop: `_run_mechanical` ([wtm/mechanical.py](wtm/mechanical.py)) and `DigitalService` ([wtm/digital.py](wtm/digital.py)). The acceptance gate, leak signals, self-alignment, sampling by use, device discovery and commands from Home Assistant exist only on the digital path.

## Repo layout

| Path | Purpose |
|------|---------|
| [watermeter.py](watermeter.py) | Entry point; re-exports every name of `wtm`, so `import watermeter` keeps working |
| `wtm/config.py`, `wtm/util.py`, `wtm/parsing.py` | config.yaml (data classes, loading, validation); files, state, logging; LCD text → numbers |
| `wtm/capture.py`, `wtm/align.py`, `wtm/digits.py` | one lit photo; warp onto the reference; seven-segment classifier |
| `wtm/glyphs.py`, [tools/build_layout.py](tools/build_layout.py) | geometric digit reader: darkness at 7 fixed positions per digit, margin per cell, `layout.json`; `digital.reader` picks classic / shadow / geometric |
| `wtm/locate.py`, `wtm/relocate.py` | self-alignment: find the display on a raw frame; decide, adopt and remember a camera position. `tests/meter_scene.py` draws a meter with a movable camera |
| `wtm/gate.py`, `wtm/view_phase.py`, `wtm/corpus.py` | acceptance gate, rate, freshness; LCD rotation; saved frames and counters |
| `wtm/digital.py` | digital meter: `read_digital_frame`, `run_digital_cycle`, `handle_digital_result`, `DigitalService` |
| `wtm/ha_device.py`, `wtm/leak.py` | HA device discovery, hand-over from the old topics, commands; leak signals from pauses between litres |
| `wtm/mqtt_client.py`, `wtm/overlay.py`, `wtm/app.py` | MQTT + discovery; debug pictures; command line, lock, watchdog, main loop |
| `wtm/mechanical.py`, `wtm/vision.py` | odometer + dial meters; Apple Vision (`bin/ocr`) and the modes that need it. A per-digit digital setup doesn't use them, but `wtm/app.py` and `wtm/digital.py` import them |
| [tools/replay.py](tools/replay.py) | Score saved frames, or replay a log through the gate |
| [ocr.swift](ocr.swift) | Apple Vision CLI helper; reads one digit slice (`--mode digit`) or a whole line (`--mode line`) from a given ROI |
| [config.yaml](config.yaml) | Default config; deploy copy lives at `~/watermeter/config.yaml` |
| [install.sh](install.sh) | Bash installer: venv, signed PyInstaller binary, `bin/ocr` only when the config needs Vision or with `--with-vision`, LaunchAgent, starter config; hands the release to `release.sh` |
| [release.sh](release.sh) | Release transaction sourced by install.sh: stage → gate 1 `--check-config` → swap keeping `*.prev` → restart → gate 2 stable pid (20 s) → gate 3 first accepted reading (5 min, skipped if the old release had no fresh reading) → auto-rollback. `./release.sh rollback` / `status` by hand |
| [save_reference.py](save_reference.py) | One-shot: capture a clean ESP32 frame (via `_fetch_jpeg`, so ESPHome mode works) and atomically save it as the alignment reference |
| [calibrate.py](calibrate.py) | Browser-based ROI calibration tool. Run `~/watermeter/venv/bin/python3 calibrate.py` and open the printed `?token=` URL; see [docs/CONFIGURATION.md](docs/CONFIGURATION.md). |
| [tests/](tests) | pytest suite (fixtures, unit + synthetic-image tests) |
| [.github/workflows/tests.yml](.github/workflows/tests.yml) | Runs the tests on GitHub |
| [setup-codesign.sh](setup-codesign.sh) | One-time setup of the self-signed identity; `install.sh` stops without it |
| `requirements*.txt`, `requirements*.lock` | Dependency inputs and the generated hash locks; see README § "Locked build dependencies" |
| [overlay_example.jpg](overlay_example.jpg) | Sample debug overlay for tuning ROIs visually |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Full config reference, meter-swap procedure, troubleshooting |

## Runtime layout (NOT the repo)

`install.sh` copies files into `$WTM_ROOT` (default `~/watermeter/`). Everything the running service needs lives there:

```
~/watermeter/
  config.yaml                 # user-edited config
  bin/watermeter              # signed PyInstaller binary the service runs (built by install.sh)
  bin/watermeter.prev, bin/ocr.prev, bin/launchd.plist.prev, bin/config.yaml.prev   # previous release, kept by release.sh for rollback
  reference.jpg               # alignment reference frame
  state.json                  # persisted total + per-dial history; state.json.prev is the copy load_state falls back to
  layout.json                 # place of every digit (tools/build_layout.py); for digital.reader shadow/geometric and auto_locate
  poses/                      # last five camera positions (alignment.auto_locate)
  corpus/                     # saved frames with JSON sidecars, at most processing.corpus_max_frames (300)
  leak.json, discovery.json   # state of the leak rules; which discovery form HA was told
  service.lock                # one running copy per state file
  watermeter.log              # logs, rotated at paths.log_max_bytes (10 MB) to watermeter.log.1 … .5
  aligned_last.jpg            # last aligned frame; debug output on digital meters, but the OCR input on mechanical ones (keep alignment.write_debug_aligned on there)
  debug/overlay_latest.jpg    # overlay image (also published to MQTT)
  bin/ocr                     # compiled Swift helper; only built when the config uses Apple Vision, or with ./install.sh --with-vision
  venv/                       # CPython 3.15.2 build/dev venv; service runs bundled binary
  launch_stdout.log, launch_stderr.log
```

`watermeter.py` run from the repo uses the paths in the given config, normally under `~/watermeter/`. It needs the deployed venv and a stopped LaunchAgent (`service.lock`). A missing reference image is taken from the first frame, and `bin/ocr` is needed only for the Vision modes. The repo directory is not the runtime directory — this trips up local dev.

## Build / run / test cheatsheet

```bash
# Full deploy: build, sign, health gates, restart. First time: ./setup-codesign.sh, and CPython 3.15.2 (arm64) from uv or in WTM_PYTHON
./install.sh

# Rebuild just the Swift helper (fast iteration on OCR)
swiftc -O ocr.swift -o ~/watermeter/bin/ocr

# Foreground run against the deployed config (stop the LaunchAgent first; a second copy exits 75)
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml

# Validate a config without starting anything (exit 0 OK, 78 invalid)
~/watermeter/venv/bin/python3 watermeter.py --check-config --config ~/watermeter/config.yaml

# Roll the service back to the previous release / check its health
./release.sh rollback
./release.sh status

# Score saved frames, or replay a log through the gate (before changing a digit reader or the gate)
~/watermeter/venv/bin/python3 tools/replay.py
~/watermeter/venv/bin/python3 tools/replay.py --log ~/watermeter/watermeter.log

# Look for the display on a raw photo (writes IMAGE.located.jpg, changes nothing else)
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --locate IMAGE

# Tests (from repo root; create a CPython 3.15.2 arm64 venv first)
python -m pip install --require-hashes --only-binary=:all: -r requirements-build.lock
python -m pip install --require-hashes --no-cache-dir --no-build-isolation -r requirements.lock
pytest -q
pytest -q tests/test_digit_logic.py -k rollover   # selective run

# Interactive ROI calibration (after a meter swap, or first-time setup)
~/watermeter/venv/bin/python3 calibrate.py         # browser opens at 127.0.0.1:8765/?token=...

# Reset the running total (e.g. new physical meter starts at 0)
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total   # service stopped; the next agreeing readings become the total

# Service control
launchctl bootout gui/$(id -u)/com.watermeter.ocr
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.watermeter.ocr.plist   # error 5: the old process is still stopping (up to 20 s), try again
launchctl print gui/$(id -u)/com.watermeter.ocr | grep -E 'state|pid'
tail -f ~/watermeter/watermeter.log
```

## Architecture at a glance (mechanical pipeline)

```
ESP32 photo, by esp32.capture_mode (JPEG via HTTP)
        │
        ▼
 cv2.imdecode → raw frame
        │
        ▼
 Aligner.align  (ORB features + RANSAC + similarity warp)
        │                       │
   aligned frame            aligned_ok? (false falls through with raw frame)
        │
        ├─► for each of 4 dials:
        │     read_dial(roi)
        │       ├─ detect_dial_center  (needle drop > Hough circles > geometric)
        │       ├─ detect_needle_by_color   (HSV red mask)
        │       ├─ detect_needle_by_lines   (Canny + HoughLinesP)
        │       └─ validate_reading_with_history
        │   → (reading∈[0,10), confidence, center_offset)
        │
        ├─► for each of 5 odometer digits:
        │     VisionOCR.full_top_bottom(roi) via ~/watermeter/bin/ocr
        │   → (full_str, top_str, bottom_str)
        │
        ├─► compose_integer(obs, frac_prog, thr_up, thr_dn, prev_int_str)
        │
        │   ripples dial-progress carry from rightmost → leftmost digit;
        │   each position resolved by decide_digit 
        │
        ├─► total = integer + frac_pub
        │   guards: monotonic (no backward steps), big_jump (<= big_jump_guard m³)
        │   fallback: estimate_total_from_dials  
        │
        ├─► MQTT publish:  home/watermeter/main/{value,rate,rate_lpm}
        │                  overlay JPEG → camera entity topic
        │
        └─► save ~/watermeter/state.json, sleep (interval or quiet_interval)
```

Two fractions coexist — do not confuse:
- **`frac_pub`**: what we **publish**. Sum of floored dial digits × factor. No double counting.
- **`frac_prog`**: smooth progress `[0..1)` from the **tenths dial**, plus 2 % of the hundredths dial, used to drive rolling digit logic.

## Digital-meter pipeline (`meter.type: digital`)

Alternative, simpler pipeline for fully-digital LCD meters. Runs instead of the mechanical one when `meter.type: digital` in config. Skips `read_dial`, `decide_digit`, `compose_integer`, `estimate_total_from_dials` entirely.

```
 ESP32 capture  ─►  Aligner (optional)  ─►  read_digital_frame: digit cells    ─┐
                                            (Vision only without digit boxes)  ─┤
                                                     │                         │
                                          is_valid_digital_view?  ── no ─► retry
                                                     │                         │
                                          parse_digital_total / _flow          │
                                                     │                         │
                                          validate_digital_reading ── no ─► retry
                                                     │                         │
                                                     ▼                         │
                                run_digital_cycle returns a dict ───────◄──────┘
                                                     │
                                                     ▼
                    ReadingGate (handle_digital_result) → publish value, rate, rate_lpm, flow_m3h
                                                     │
                                                     ▼
                                        draw_overlays_digital, save state, sleep
```

All orchestrated by `run_digital_cycle(..., gate=, phase=)` ([wtm/digital.py](wtm/digital.py)), called from `DigitalService.step()`, which `main()` loops over when `cfg.meter_type == "digital"`. An alignment that fails `alignment_quality_ok` ends the attempt as `align_failed` (no OCR on an unaligned frame); OCR reads the aligned image in memory (path helpers get `<image_path>.aligned.jpg`), not the optional debug `aligned_last.jpg`. `digital.cycle_budget_sec` (45) stops new attempts in a slow cycle. A changed total is first photographed again (`_verify`). Then `gate.preview` runs without changing state. A parsed reading ends the cycle even when it is `implausible`: it is evidence for the gate. Only attempts without a usable reading are retried (wrong view, unreadable digits, failed alignment, dark or missing photo, photos that disagree). `handle_digital_result` runs `gate.evaluate` on the cycle's final reading, publishes (value with 3 decimals, QoS 1, retained), saves `state.json` (`total` in m³ and `total_l` in litres) and logs give-ups at WARNING with digits, litres and the gate detail.

### `ReadingGate` (digital acceptance policy)

Works in integer litres (`to_litres`) and replaces `big_jump_guard` + the elapsed-time growth on the digital path; the mechanical path still uses `monotonic_epsilon` / `big_jump_*`. `dt` is the time since the last ACCEPTED capture. Keys are under `postproc`:

| Step | Rule | Outcome |
|---|---|---|
| forward ≤ `confirm_above_lpm` (25) × min(dt, `immediate_dt_cap_sec` 75 s) + `flow_slack_l` (1 L) | plausible | accepted at once |
| forward > `max_flow_lpm` (40) × dt + 1 L | impossible | rejected `too_fast` |
| in between | suspicious | `candidate`; accepted only when a later independent capture (≥ `confirm_min_gap_sec` 15 s, within `candidate_ttl_sec` 600 s) confirms it |
| backward ≤ 1 L | noise | `hold` |
| forward too fast, but 3 readings climb steadily at 30-120 L/min | burst pipe | `burst`, followed until the flow drops |
| larger backward | rejected until the RUN of agreeing backward readings (≥ 15 s apart) fits its size: ≤ 10 L 3 over 60 s, ≤ 100 L 5 over 5 min, more 10 over 30 min | `rebaseline` to the lower value |

The meter is bidirectional, and the re-baseline frees a total trapped high by an accepted misread. A reading below half the total and more than 1 m³ lower never re-baselines: that is another meter, so use "New meter installed" or `--reset-total`. Without a saved total the first reading needs a confirming one too. Sizing: observed rates 2026-10-01..11-04 were p50 6, p90 9, p99 12.9, p99.9 23.3 L/min; the service pipe is ≤ 20 mm behind a pressure-reducing valve (~56 L/min at 3 m/s); a DN20 Q3 2.5 meter has Q4 ≈ 52 L/min.

Measure the re-baseline span over the run, never over the last N readings: three readings at the live 20 s interval span 40 s, so the old 60 s rule could not fire (23 min of a wrong total, 2026-11-12). Tests must use the live intervals (20 and 60 s), not a convenient 30 s.

The rate falls to 0 two minutes after the last litre, so a leak below 0.5 L/min shows in it only as short blips. Leak rules must use the time between litres (when the total last changed), not the rate.

Other parts of the digital decision path: `read_digital_frame` (one frame → state dict), `_verify` inside `run_digital_cycle` (second photo of a changed total), `ReadingGate.resolve` (fills 1-2 unreadable cells when only one total fits), `RateEstimator`, `FrameCorpus` + `tools/replay.py` (saved frames and log replay; run it before changing the classifier or the gate), `ReadingStats` (hourly `Reading hourly` line). `_drop_decimal_point` runs before the digit blob is dilated: the LCD's point used to merge with 0, 2, 6 and 8.

Tests patch a function where it is used, not on the facade: `patch.object(wtm.digital, "capture_frame")`.

### The service around a cycle

- `DigitalService.step()` is one cycle; `main()` only loops over it. Camera session, MQTT client and clocks are injected, so `tests/test_service.py` runs simulated hours. One failing cycle is logged and skipped; 10 in a row end the process.
- `Watchdog`: no finished cycle for 5 min → stacks to the log, exit 70, launchd restarts. `expire_after` in discovery is HA's independent check of the same thing.
- SIGTERM raises `SystemExit` in the main thread, so every `finally` runs: flash off, then MQTT "offline" and disconnect. Never catch `BaseException` on that path.
- `ServiceLock` (`service.lock` beside `state.json`): one copy per state file. A foreground run and `--reset-total` need the LaunchAgent stopped.
- `save_json` fsyncs, renames and keeps `state.json.prev`; `load_state` falls back to it and clamps a future timestamp. A clock jump while running is handled by `ReadingGate.shift_time`.
- The per-digit path writes no working image files (`needs_image_files`); only Vision reads frames by path. `alignment.write_debug_aligned` (on by default) still writes `aligned_last.jpg` for every aligned photo; a digital meter can switch it off.
- Commands from HA arrive on `{topic}/cmd/<name>` in paho's thread, go into `MqttClient.commands` and run in the main loop (`DigitalService.wait`), so they never race with a photo. Retained commands are ignored.
- `last_reset` goes into discovery only after "New meter installed" / `--reset-total`, and only once the first confirmed reading shows another meter (`--reset-total VALUE` decides at once from VALUE) (`DigitalService._meter_decided`): a wrong tap keeps the total and changes nothing in HA. HA counts the whole reading as new use when `last_reset` first appears or changes.
- A water history shows when a house is empty, and a full photo shows the meter's serial number: neither belongs in this public repo. `tests/test_leak.py` takes a private file through `WATERMETER_HISTORY`.
- Release gate 3 (`release.sh`): if the old build was reading the meter, the new one must accept a reading within 5 min, or everything, plist included, rolls back. The build's git version is logged at start. A rollback also restores the config the old build ran with, but only if that build rejects the current one. The running service logs unknown settings and ignores them; `--check-config` and the installer stay strict.
- `CameraHealth.is_repeat`: byte-identical photos count as no photo. A frozen picture would otherwise look like a healthy meter with no water use.
- After a real camera move (`aligner.elsewhere`: more than 15 px from the reference) the geometric reader supplies the total, also with `digital.reader: shadow`. With `classic` it never does, so don't combine `classic` with `alignment.auto_locate`. `state["doubtful"]` marks a photo the classic reader read differently; `ReadingGate.evaluate(doubtful=True)` never lowers the total on it. Without this a reflection at the new place made the classic reader rebaseline 1000 L too low.
- `findTransformECC`'s mask is in photo coordinates. `Locator._seen_window` warps the display window with the candidate; a fixed one loses every display that left its old place.
- `Relocator` errors never cost a reading (`DigitalService._follow_camera`), and finding the place where the everyday alignment already has it is not a new position.

### LCD view rotation and `ViewPhase`

Measured 2026-11-04 at 4.7 fps over 12 rotations: numeric view 11.0 s, diagnostic view B 3.9 s, diagnostic view A 5.0 s; period 20.0 s (20.004 s by fit). A 20 s `interval_sec` phase-locks on that rotation. `ViewPhase` (opt-in via `digital.view_sync.enabled`) tracks feasible numeric-window origins; `next_start` schedules inside the safe window, `explore_start` staggers probes while uncertain. Ordered `view_dwells_sec` generalises the rotation (numeric first; defaults to 11/3.9/5.1 s, assigning the 0.1 s rounding residual to A). A separate numeric/not-numeric model learns unreadable-cell masks from three independent rotations before diagnostic identity can narrow the main model. Unknown or conflicting masks fall back to not-numeric; identities never validate readings. Preserve that separation to prevent self-reinforcing signature mistakes. The small derived recording fixture is `tests/fixtures/lcd/view_sequence.json`; no JPEGs are required for identity validation.

Drift defaults to 0.0003 s/s (measured relative period error 0.0002 plus 50% headroom), doubles on contradictions up to 0.01, and halves toward the default after 180 consistent observations spanning at least one hour. **Carry fractional dilation bins**: rounding up every observation silently restores excessive drift even with a lower default. Observation edge slack (0.25 s) does not accumulate. Forecast both arc edges through the prospective exposure, including lead and waiting time. Wrong-view retries wait for the next safe numeric window when possible. Simulated first misses are 0–1.6% across true periods 20.0/20.004/20.01/20.05 s, with every cycle read; jitter/quiet-hour cases are also covered. Treat this as offline evidence only.

`_fetch_jpeg(..., stamp=)` supplies `stamp["t_frame"]`, an exposure **proxy** that excludes body transfer, flash-off and OCR: the midpoint between the start of the kept GET and its response headers, or 0.15 s before the headers with `esp32.capture_mode: snapshot`, where the board lights the flash inside the request. Constant buffering bias cancels between phase observations and predictions; variable buffering is unverified and must fit the scheduling margin. The lead EMA uses proxy time minus attempt start. Digital scheduling subtracts work already done and after an overrun leaves a pause of half the interval, at most 10 s, so two cycles don't photograph the same display. Normal capture/processing time does not accumulate into an added sleep each cycle. With sync enabled, `first_attempt` logs only the first wrong/parse/alignment failure at INFO, with the pre-update phase prediction and scheduling source; `summary` emits hourly counters. Preserve first-attempt attribution across retries, and count parsed numeric frames even when `ReadingGate` subsequently rejects them. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for the config keys and timing caveats.

### Availability

`MqttClient` sets an LWT (`will_set(availability_topic, "offline", qos=1, retain=True)`); discovery for total/rate/rate_lpm/flow carries `availability_topic` (default `<mqtt.topic>/status`, key `mqtt.availability_topic`). With `mqtt.discovery: device` the LWT is on `<mqtt.topic>/service` instead; measurements need both topics online, diagnostics only `service`, and `main/rate` (m³/min) is still published but has no entity; `set_available()` publishes online/offline on change, and `_on_connect` republishes discovery, then availability. `StaleTracker` goes offline once no reading has been accepted for `mqtt.stale_after_sec` (600; 0 disables). The overlay camera has no availability. The total sensor's discovery is `state_class: total` (net register; dips are legitimate), not `total_increasing`.

### History: the "9" misread (2026-11)

The 7-segment classifier's vertical-segment probes overlapped the horizontal bars, so a "3" read 0.13–0.21 ink in the top-left probe against a 0.18 threshold and came out "9" on ~16 % of frames. Accepted +60 L / +600 L misreads then trapped `prev_total` above the meter and every correct reading failed as "backward" until real use caught up (lost consumption, give-up streaks of hundreds/thousands per day). Fix in `classify_7seg`: vertical probes at rows 20–38 % / 62–80 %, horizontal bands 0–18 % / 42–58 % / 82–100 %, inner x 30–70 %, threshold 0.20, and an ambiguity band (0.10, 0.30) → digit `""` (unreadable, retried). Measured on 616 live frames: unlit ≤ 0.061, lit ≥ 0.375; 616/616 correct after the fix (100 were "9" before). Real-LCD fixtures live in `tests/fixtures/lcd/`.

## Load-bearing invariants

Break these and things go silently wrong.

- **`cfg.dials[0]` MUST be the ×0.1 tenths wheel.** `frac_prog` in `_run_mechanical` ([wtm/mechanical.py](wtm/mechanical.py)) hardcodes `dial_vals[0]` and `dial_vals[1]`; the YAML order is load-bearing. `load_config` refuses a `dials[0].factor` other than 0.1, but doesn't check `dials[1]`. `config.yaml` already documents this (`dials[0]` is `dial_0_1`).
- **`decide_digit` keeps `prev_digit` in the stable zone** (`thr_dn < progress < thr_up`). Between the thresholds it changes only when the top and bottom crops agree on another digit. Changing `rolling_threshold_up/down` shifts where OCR flips vs. where the previous value is trusted. See `decide_digit` in [wtm/mechanical.py](wtm/mechanical.py). The function is stateless per call — it does NOT infer a rollover from "low progress + all OCR None" (an earlier heuristic caused persistent OCR failure to creep the digit by 1 every cycle). If OCR is silent, the fallback prefers `prev_digit`.
- **`estimate_total_from_dials` assumes < 1 m³ consumption per capture** — at most one rollover between samples. At 10 s sampling this is comfortably true for residential meters. If you change `interval_sec` or `quiet_interval_sec` to minutes, revisit. See [wtm/mechanical.py](wtm/mechanical.py).
- **`VisionOCR._run` silently swallows subprocess errors** and returns `""`. Also truncates multi-char output to the first digit (`out[0] if len(out)>1 else out` in [wtm/vision.py](wtm/vision.py)) — intentional because Vision sometimes returns two digits during rollover. Callers must always handle empty strings.
- **`Aligner.align` returns `(img, None, False)` on failure** and processing continues on the raw frame. On the mechanical path `aligned_ok=False` is a normal steady state, not an error; the digital path ends the attempt as `align_failed` instead (see above).
- **ROI format everywhere is `[x, y, w, h]` normalized to `[0..1]`**, not `[x1, y1, x2, y2]`. `norm_to_abs` converts to integer pixel rects.
- **`read_dial` returns `reading % 10.0`** — a full revolution maps to `0.0`, never `10.0`. A test expecting `10.0` will fail.
- **Dial reading history is persisted in `state.json`** (up to 20 per dial) and restored on startup (`main()` in [wtm/app.py](wtm/app.py)). Temporal validation in `validate_reading_with_history` and prediction in `predict_expected_reading` depend on this history — clearing `dial_histories` in `state.json` (service stopped) is a legitimate fix when a dial is consistently misread and has polluted history. Deleting the file isn't: `state.json.prev` brings the histories back.
- **The Swift helper's `--half top|bottom` carves 55% of height**, not 50% ([ocr.swift](ocr.swift), digit mode only). Top and bottom intentionally overlap by ~10% so a digit mid-transition is visible in both crops.
- **MQTT defaults cascade**: if `overlay.camera_topic` is omitted, it defaults to `{mqtt.topic}/debug/overlay`. Moving the `mqtt.topic` key or renaming it silently changes the overlay topic.
- **HA discovery publishes fire from `MqttClient._on_connect`**, not every cycle. The only other occasions are a Home Assistant start (`HaDevice.on_ha_start`) and a decided meter swap (`DigitalService._meter_decided`). They happen automatically on every (re)connect and are idempotent because the broker retains them. Do NOT add a per-loop `mqttc.discovery()` call — it just burns bandwidth.
- **`MqttClient.connected` is gated on `reason_code == 0`.** A rejected CONNECT (bad credentials, protocol mismatch, access denied) leaves `connected=False` and `publish()` silently no-ops. Watch the logs for `MQTT connect rejected` to spot this. paho's loop thread owns connect/reconnect (`connect_async` + `loop_start` + `reconnect_delay_set(1, 60)`); `ensure_connection` no longer reconnects.
- **Readings in `read_dial` are blended circularly** when `conf < 0.6` and a prediction is available. The helper is `circular_blend(a, b, alpha)` (mod 10). A previous linear blend produced nonsensical midpoints across the 9→0 wrap; do not revert without replacing the helper.
- **Per-dial `reading_history` is only appended when `confidence > 0.2`.** Low-confidence fallback readings (blank frame → `reading=0.0`) were previously polluting the temporal validator; the gate lives in `_run_mechanical` ([wtm/mechanical.py](wtm/mechanical.py)).
- **Digital pipeline bypasses `compose_integer` and all rolling-threshold logic.** LCD digits don't roll, so there is nothing to arbitrate with top/bottom crops. A photo taken while the LCD switches shows both digits at once (3+4 or 5+7 looks like a 9); `_verify` catches that with a second photo (`digital.verify_changes`). Do NOT try to graft mechanical composition onto the digital path — it reintroduces the drift bug warned about in `decide_digit` (persistent silent OCR + stateless progress heuristics creeping the counter).
- **`digital_total_regex` must accept both dotted and undotted input.** Vision is unreliable about the decimal point on 7-segment LCDs — some frames emit `"000100.000"`, others `"000100000"`. `parse_digital_total` injects a `.` at position `-3` when missing. The default regex `^\d{6}\.?\d{3}$` matches both; a stricter regex will silently drop half your readings.
- **`run_digital_cycle` is the ONLY place that retries within a single capture cycle.** The display auto-cycles between 3 views (measured 2026-11-04: numeric 11.0 s, diagnostic B 3.9 s, diagnostic A 5.0 s; period 20.0 s). Adding ad-hoc retries elsewhere compounds the budget and can overrun `interval_sec`. If you need more retries, set `digital.max_retries` in config.yaml. (`capture_frame` repeats a request once at once when the board dropped the connection; that is the only other retry.)
- **`digital_retry_delay_sec` must exceed the longest diag-view dwell (5.0 s, diagnostic A).** Shorter delays phase-lock: every retry lands on the same diagnostic screen. The default 5.5 s guarantees a retry crosses at least one dwell boundary. If the meter's firmware changes dwell times, recheck this.
- **`state.json.meter_type` is the cross-contamination guard.** When config flips between `mechanical` and `digital`, the persisted totals aren't comparable. `main()` in [wtm/app.py](wtm/app.py) discards `prev_total` on mismatch and logs a warning; it does NOT exit, because launchd crash-looping is worse than a one-cycle unknown rate.
- **HA discovery for `water_flow_m3h` is gated on something reading the flow line.** Single-component discovery: `cfg.meter_type == "digital"` and either `flow_tracked(cfg)` (`rois.digital.flow` or `flow_digits`) or a flow line in `layout.json`. Device discovery: only the flow line in `layout.json`. The layout counts only with `digital.reader` `shadow` or `geometric`. Mechanical installs must not see a dead sensor in HA. Digital installs that chose to skip the flow ROI (flash-glare workaround) also must not see it. The gates live in `MqttClient._components` and `DigitalService.features`.
- **`cfg.digital_flow_roi` is optional.** When neither it nor `digital_flow_digits` is set, the classic path skips the flow line and `flow_m3h` in the result dict is `None`. With `digital.reader` `shadow` or `geometric` the flow comes from `layout.json`; leave both ROI keys unset then, because the view check otherwise rejects every frame. The `is_valid_digital_view` and `validate_digital_reading` helpers both treat flow as optional when the ROI is unconfigured. Any new code that reads `result["flow_m3h"]` must handle `None`.
- **`big_jump_guard` is time-aware (mechanical path only).** The digital path uses `ReadingGate` instead (see above). The effective forward-jump allowance is `effective_big_jump_guard(cfg, prev_ts, now) = big_jump_guard + min(elapsed_days, big_jump_elapsed_cap_days) × big_jump_rate_per_day`. Used by `validate_digital_reading` (forward delta only — backward deltas are still strictly bounded by `monotonic_epsilon`) AND by the clamp in `_run_mechanical`. The digital service passes no `prev_total` to `validate_digital_reading`, so the jump check never runs there. A previous fixed-guard implementation had a permanent lock-in trap: once a long OCR outage accumulated more consumption than the base guard, every subsequent successful read failed `validate_digital_reading` because `prev_ts` is held while validation fails (only successful publishes refresh it). Manual `state.json` deletion was the only escape. On the mechanical path the allowance grows only while no photo arrives: every held cycle saves the held total with a new `prev_ts`, so a total stuck behind the guard doesn't free itself (use `--reset-total` or raise the guard). Do not revert to a fixed guard without replacing the self-healing mechanism.

## Config pitfalls

- **`load_config` validates** (since 2026-11-11) and raises `ConfigError` with every problem as `dotted.key: message`. Pass 1 (`_validate_raw`) checks the YAML: unknown keys against `_CONFIG_SCHEMA` (with a did-you-mean), types, enums, ranges, ROI shapes, regexes, quoted `HH:MM`. Pass 2 (`_validate_built`) checks the built Config: digital total source, int/frac sides together, cell counts vs the parser (`digit_count_problem` / `flow_count_problem`), `ViewPhase` dwell rules, `dials[0].factor == 0.1`. **A new config key must be added to `_CONFIG_SCHEMA`**, or `--check-config`, the installer and the tools refuse every config that uses it, and the running service logs the key and ignores it. `runtime_config_problems` (mechanical needs ≥ 2 dials) is checked only by `main()`, so tools and tests can load a dial-less config. `main()` exits 78 before MQTT and the network, with the problems on stderr and in the `--log` file; `--check-config` validates and exits, and release.sh's gate 1 depends on it.
- **Digit-cell counts come from the parser.** Split mode hands `parse_digital_total` the string `f"{int}.{frac}"`, so a count is valid exactly when that many zeros parse (`valid_total_digit_counts`; 6 + 3 for the default regex). Per-digit flow cells are joined without a dot (`valid_flow_digit_counts`; 5–8). calibrate.py uses the same helpers for its slot counts and payload checks.
- `rois.digits` is a **single window** split `digits.count` ways by `build_digit_rois` in [wtm/mechanical.py](wtm/mechanical.py). `digits.count` must match the physical meter; the shipped `config.yaml` has 5, and the default without the key is 6. Mechanical meters only.
- `per_digit_inset` shrinks each derived digit cell inward. Too high and Vision sees nothing; too low and it includes the plastic frame.
- `dials[].rotation` is `cw` or `ccw`; `zero_angle_deg` is where "0" points relative to screen coordinates (-90 = top). Nudge by ±5–10° if readings are consistently offset.
- `alignment.anchor_rois` is a list of normalized `[x, y, w, h]` rects that mask where ORB looks for features; keep them over stable printed areas, not over moving needles.

- **Alignment quality gate** (`alignment_quality_ok`): `alignment.min_inliers` (25), `min_inlier_ratio` (0.5), `max_translation_frac` (0.10). Good frames show ≥ 91 inliers and a ratio ≥ 0.83.
- **Capture hardening**: empty bodies and bodies over `processing.max_image_bytes` (2 MB) are capture failures; flash-off is checked and retried once.
- **Logging**: rotating log, `paths.log_max_bytes` (10 MB) and `paths.log_backup_count` (5).
- **`load_state` validates `state.json`**; a bad `total` is ignored with a warning. A single `flow_tracked(cfg)` predicate decides whether the ROI path tracks the flow line; the geometric reader reads it whenever `layout.json` has one.

## Extension points

- **Camera moved**: with `alignment.auto_locate: true` there is nothing to do; see [docs/CONFIGURATION.md](docs/CONFIGURATION.md) § "Self-alignment". Don't run `calibrate.py` for it: the tool draws on the raw photo, while the ROIs and `layout.json` belong to `reference.jpg`. After replacing `reference.jpg`, recalibrate the ROIs and rebuild the layout (`tools/build_layout.py`); saved positions in `poses/` become invalid by themselves.

- **Add a dial**: append to `rois.dials` with its `factor`. Verify `dials[0]` stays the tenths wheel. `frac_prog` may need updating if the new dial sits between tenths and the existing hundredths.
- **Swap OCR backend**: implement the `VisionOCR.full_top_bottom(img_path, roi) -> (full, top, bottom)` interface in [wtm/vision.py](wtm/vision.py). Each returned value is a one-char digit string or `""`. Keep the silent-failure contract. This is the mechanical path; a digital meter reads its digits in `wtm/digits.py` and `wtm/glyphs.py`.
- **Additional sanity check on total**: on a mechanical meter, either extend `estimate_total_from_dials` or add inline logic in `_run_mechanical` ([wtm/mechanical.py](wtm/mechanical.py)) where `effective_big_jump_guard` is consulted. On a digital meter, extend `ReadingGate._decide` ([wtm/gate.py](wtm/gate.py)).
- **New Home Assistant sensor**: add it to `HaDevice.payload` ([wtm/ha_device.py](wtm/ha_device.py)) and publish its value in `DigitalService.publish_diagnostics` or `handle_digital_result` ([wtm/digital.py](wtm/digital.py)). `mqtt.discovery: components` (the default) and mechanical meters use `MqttClient._components` ([wtm/mqtt_client.py](wtm/mqtt_client.py)) instead. Keep existing `unique_id`s and the device identifier: HA's history depends on them.
- **New guard/clamp**: on a mechanical meter, the publish branch in `_run_mechanical` ([wtm/mechanical.py](wtm/mechanical.py)) is where `publish_total` is decided separately from the raw `total` — add behavior there if you want the raw reading logged but not published.
- **Changing ROIs**: prefer `python3 calibrate.py` over hand-editing `config.yaml`. The tool validates (ROI bounds, positional per-digit cells with no gaps, counts vs the parser, dial ordering, round-trip through `load_config`) before writing, serializes saves (`_SAVE_LOCK`, unique temp file) and creates a unique 0600 backup. Every route needs the per-run session token (`X-Calibrate-Token` header or `?token=`); bodies are capped at 64 KiB and the socket timeout is 15 s. The digital **Test** button runs `run_digital_cycle` on the cached frame through `_FrameSession` with a temp `image_path`, no retries, no aligner unless `reference.jpg` exists, and no debug writes. It always uses the classic reader, so it says nothing about `layout.json`. It must never publish or touch the live service's files. Hand-editing is the fallback for headless boxes — see [docs/CONFIGURATION.md](docs/CONFIGURATION.md) § "Manual ROI tuning".
- **Physical meter replacement**: the full procedure lives in [docs/CONFIGURATION.md](docs/CONFIGURATION.md) § "Meter-swap procedure". Same kind of digital meter in the same place, with `mqtt.discovery: device`: press "New meter installed" in Home Assistant, nothing else. Otherwise: stop LaunchAgent → replace the reference (`save_reference.py`) → run `calibrate.py` → rebuild `layout.json` if the config uses it (`tools/build_layout.py`) → `watermeter.py --reset-total` without a value → restart LaunchAgent. Don't store 0 unless the display shows 0: the gate would refuse the real reading.
- **Swap to a digital LCD meter**: set `meter.type: digital` in config, add a rough `rois.digital.total` (without any total ROI `load_config` refuses the config, so `save_reference.py` and `calibrate.py` don't start), bump `processing.interval_sec` to 15, calibrate the digit cells (6 integer + 3 fractional by default), then the standard meter-swap procedure. The two line ROIs still work, but need Apple Vision (`bin/ocr`). State's `meter_type` field auto-discards `prev_total` on mismatch. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) § "Digital meter".
- **Adapt the digital pipeline to a different LCD layout**: change `digital.total_regex` and `digital.flow_regex` in config to match your meter's display format (e.g. 8 integer digits with no decimal: `^\d{8}$`). If the layout has no decimal at all, adjust `parse_digital_total` so it doesn't inject one. With per-digit cells the number of cells must match the regexes (`load_config` checks it), and `layout.json` must be built for the new layout (`tools/build_layout.py`) if `digital.reader` or `alignment.auto_locate` uses it.

## Testing strategy

pytest suite at `tests/`. Runs with zero external services — no MQTT broker, no ESP32, no Swift binary required. Use the CPython 3.15.2 arm64 build/dev venv and install the generated hash locks. See [tests/conftest.py](tests/conftest.py) for fixtures.

GitHub runs the suite on an arm64 macOS runner for every push to `main` and every pull request, with a syntax check of the shell scripts and `--check-config` on the shipped `config.yaml` ([.github/workflows/tests.yml](.github/workflows/tests.yml)). A new config key in `config.yaml` that isn't in `_CONFIG_SCHEMA` fails there.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements-build.lock
python -m pip install --require-hashes --no-cache-dir --no-build-isolation -r requirements.lock
pytest -q                                          # full suite
pytest -q tests/test_digit_logic.py                # one module
pytest -q -k "rollover or wraparound"              # keyword filter
pytest -q --tb=long                                # longer tracebacks for debugging
```

Coverage is organized by concern:
- `test_utils.py` — small helpers (`clip01`, `norm_to_abs`, time windows, ROI math)
- `test_config.py` — `load_config` on minimal/full YAML, including digital keys; validation (`ConfigError`) and `--check-config` exit codes
- `test_calibrate.py` / `test_calibrate_hardening.py` — payload validation, merge, backups; the real digital Test on the LCD fixture; token / 411 / 413 / socket timeout / concurrent saves over a live loopback server
- `test_save_reference.py` — capture via `_fetch_jpeg` (ESPHome order, flash-off on failure), decode/write checks, atomic replace
- `test_release.py` — `release.sh` with a stub `launchctl`: gate 1 failure, keep-previous, crash-loop rollback, gate 3 (a release that reads nothing), restored plist and config, manual rollback
- `test_digit_logic.py` — `decide_digit` branches, `compose_integer` rollover scenarios (highest-value mechanical module)
- `test_postproc.py` — `estimate_total_from_dials`, temporal validation & prediction
- `test_dial_detection.py` — synthetic-dial tests for `detect_dial_center`, `read_dial`, needle methods (mechanical only)
- `test_alignment.py` — `Aligner` on translated/rotated synthetic pairs (shared)
- `test_ocr_wrapper.py` — `VisionOCR` via a mock shell script; both `full_top_bottom` (digit mode) and `read_line` (line mode) contracts
- `test_digital.py` — `parse_digital_total`/`parse_digital_flow`, `is_valid_digital_view`, `validate_digital_reading`, `run_digital_cycle` retry behaviour, HA `flow_m3h` discovery gating, `draw_overlays_digital` smoke
- `test_capture.py` — the capture modes, order of flash and photo
- `test_service.py` — `DigitalService` with a simulated clock, state file, lock, watchdog, camera errors; the real process against a closed local port
- `test_gate_availability.py` / `test_reading_decisions.py` — `ReadingGate`, freshness, `ViewPhase`, re-baseline, burst, rate, repeated photos, corpus and replay
- `test_view_sync_runtime.py` — view-sync timing on a simulated display (`view_sync_simulation.py`)
- `test_glyphs.py` / `test_locate.py` — geometric reader and layout file; self-alignment on a drawn meter (`meter_scene.py`)
- `test_ha_device.py` / `test_mqtt_client.py` — device discovery, hand-over, commands, diagnostics; connection state
- `test_leak.py` — leak rules; a private history through `WATERMETER_HISTORY`
- `test_reset_total.py` / `test_robustness.py` — `--reset-total`; state loading, log rotation, flow predicate

Tolerances on image tests are deliberately loose. ORB, Hough, and the dial-detection cascade are non-deterministic enough that per-pixel assertions will flake across OpenCV versions. Use `pytest.approx` and statistical (mean-error) assertions, never exact equality, for anything downstream of a cv2 primitive.

## What is NOT tested (and why)

- **Real MQTT broker I/O** (`MqttClient.connect/publish`). Testing needs a broker; the coverage is mostly boilerplate. Manual verification: watch the Home Assistant entities and `mosquitto_sub -t 'home/watermeter/#'`.
- **Real HTTP to an ESP32.** The capture modes, timeouts, the reconnect retry and flash-off run against fake sessions (`test_capture.py`, `test_service.py`); a real board is checked by hand.
- **Real Swift OCR binary.** Tests mock it via a shell script. Real Vision output varies by macOS version and is verified manually against `overlay_example.jpg` during ROI tuning.
- **The mechanical loop** (`_run_mechanical`). Manual verification via live run. The digital loop is tested: `test_service.py` runs `DigitalService` with a simulated clock and starts the real `watermeter.py` process for stop, lock and config errors.
- **`draw_overlays`.** Smoke-testable but visually noisy; skipped to keep the suite fast and deterministic. Verify visually by inspecting `~/watermeter/debug/overlay_latest.jpg` after a live run.

## Sharp edges

- **`opencv-python-headless` only.** Installing `opencv-python` in the same venv clobbers GUI-backed symbols and crashes on import. `install.sh` already pins headless.
- **HSV red range is hard-coded** in `detect_needle_center` and `detect_needle_by_color`. A non-red needle breaks both. If you adapt to a different meter, add a second color range or parametrize via config.
- **`detect_needle_center` has a 180° ambiguity on uniform-thickness needles.** It uses `cv2.distanceTransform` on the red mask and picks `max_loc` as the center. For a real meter needle that tapers to a thick pivot "drop", `max_loc` lands right on the pivot — stable. For a uniform-thickness needle (or a synthetic line drawn in test fixtures), the distance transform has a flat plateau along the centerline, and `max_loc` can land anywhere on it — sometimes at the needle tip, which yields a reading rotated by 180° from the true value. Synthetic test fixtures must include a filled pivot circle so the distance-transform peak is unambiguous; real meters have this naturally.
- **ORB is not deterministic across OpenCV versions** for degenerate match sets. Alignment tests assert "close enough," never exact pixel values.
- **`_in_window_local` uses local `datetime`.** Unit tests must construct explicit `datetime(2025, 1, 1, H, M)` — never `datetime.now()` — so they're reproducible regardless of host timezone.
- **macOS is case-insensitive by default.** `CLAUDE.md` and `claude.md` would collide. The repo uses one symlink (`CLAUDE.md → AGENTS.md`) to keep a single source of truth; do not commit both as files.
- **MQTT is best-effort.** `MqttClient.publish` silently no-ops when disconnected; paho's loop thread retries the connection with backoff. Missing data points are expected during broker outages — that's by design, not a bug.
- **`state.json` is the source of truth for `prev_total`.** Deleting it does not reset the total: `load_state` falls back to `state.json.prev`. Use `--reset-total` (service stopped), which keeps a backup and removes the `.prev` copy. After that a digital meter needs two agreeing readings for a new total; a mechanical one takes the first. Treat it as recoverable but not trivially expendable.
