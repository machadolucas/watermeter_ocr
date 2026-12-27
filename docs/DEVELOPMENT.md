# Development and operations

Start with [the project guide](../AGENTS.md). Use the file map to locate code. The operational examples below are separate from offline tests.

## Repo layout

| Path | Purpose |
|------|---------|
| [watermeter.py](../watermeter.py) | Entry point; re-exports every name of `wtm`, so `import watermeter` keeps working |
| `wtm/config.py`, `wtm/util.py`, `wtm/parsing.py` | config.yaml (data classes, loading, validation); files, state, logging; LCD text → numbers |
| `wtm/capture.py`, `wtm/align.py`, `wtm/digits.py` | one lit photo; warp onto the reference; seven-segment classifier |
| `wtm/glyphs.py`, [tools/build_layout.py](../tools/build_layout.py) | geometric digit reader: darkness at 7 fixed positions per digit, margin per cell, `layout.json`; `digital.reader` picks classic / shadow / geometric |
| `wtm/locate.py`, `wtm/relocate.py` | self-alignment: find the display on a raw frame; decide, adopt and remember a camera position. `tests/meter_scene.py` draws a meter with a movable camera |
| `wtm/gate.py`, `wtm/view_phase.py`, `wtm/corpus.py` | acceptance gate, rate, freshness; LCD rotation; saved frames and counters |
| `wtm/digital.py` | digital meter: `read_digital_frame`, `run_digital_cycle`, `handle_digital_result`, `DigitalService` |
| `wtm/ha_device.py`, `wtm/leak.py` | HA device discovery, hand-over from the old topics, commands; leak signals from pauses between litres |
| `wtm/mqtt_client.py`, `wtm/overlay.py`, `wtm/app.py` | MQTT + discovery; debug pictures; command line, lock, watchdog, main loop |
| `wtm/mechanical.py`, `wtm/vision.py` | odometer + dial meters; Apple Vision (`bin/ocr`) and the modes that need it. A per-digit digital setup doesn't use them, but `wtm/app.py` and `wtm/digital.py` import them |
| [tools/replay.py](../tools/replay.py) | Score saved frames, or replay a log through the gate |
| [ocr.swift](../ocr.swift) | Apple Vision CLI helper; reads one digit slice (`--mode digit`) or a whole line (`--mode line`) from a given ROI |
| [config.yaml](../config.yaml) | Default config; deploy copy lives at `~/watermeter/config.yaml` |
| [install.sh](../install.sh) | Bash installer: venv, signed PyInstaller binary, `bin/ocr` only when the config needs Vision or with `--with-vision`, LaunchAgent, starter config; hands the release to `release.sh` |
| [release.sh](../release.sh) | Release transaction sourced by install.sh: stage → gate 1 `--check-config` → swap keeping `*.prev` → restart → gate 2 stable pid (20 s) → gate 3 first accepted reading (5 min, skipped if the old release had no fresh reading) → auto-rollback. `./release.sh rollback` / `status` by hand |
| [save_reference.py](../save_reference.py) | One-shot: capture a clean ESP32 frame (via `_fetch_jpeg`, so ESPHome mode works) and atomically save it as the alignment reference |
| [calibrate.py](../calibrate.py) | Browser-based ROI calibration tool. Run `~/watermeter/venv/bin/python3 calibrate.py` and open the printed `?token=` URL; see [docs/CONFIGURATION.md](CONFIGURATION.md). |
| [tests/](../tests) | pytest suite (fixtures, unit + synthetic-image tests) |
| [.github/workflows/tests.yml](../.github/workflows/tests.yml) | Runs the tests on GitHub |
| [setup-codesign.sh](../setup-codesign.sh) | One-time setup of the self-signed identity; `install.sh` stops without it |
| `requirements*.txt`, `requirements*.lock` | Dependency inputs and the generated hash locks; see README § "Locked build dependencies" |
| [overlay_example.jpg](../overlay_example.jpg) | Sample debug overlay for tuning ROIs visually |
| [docs/CONFIGURATION.md](CONFIGURATION.md) | Full config reference, meter-swap procedure, troubleshooting |

## Runtime layout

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

`watermeter.py` run from the repo uses the paths in the given config, normally under `~/watermeter/`. It needs the deployed venv and a stopped LaunchAgent (`service.lock`). A missing reference image is taken from the first frame, and `bin/ocr` is needed only for the Vision modes. The repo directory is not the runtime directory.

## Testing strategy

pytest suite at `tests/`. Runs with zero external services — no MQTT broker, no ESP32, no Swift binary required. Use the CPython 3.15.2 arm64 build/dev venv and install the generated hash locks. See [tests/conftest.py](../tests/conftest.py) for fixtures.

GitHub runs the suite on an arm64 macOS runner for every push to `main` and every pull request, with a syntax check of the shell scripts and `--check-config` on the shipped `config.yaml` ([.github/workflows/tests.yml](../.github/workflows/tests.yml)). A new config key in `config.yaml` that isn't in `_CONFIG_SCHEMA` fails there.

Use the [locked setup and commands](../AGENTS.md#work-offline-first).
Add `-k "rollover or wraparound"` to select by behavior, or `--tb=long` for a detailed traceback.

Use this map to select the relevant tests.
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

## Manual coverage

- **Real MQTT broker I/O** (`MqttClient.connect/publish`). Testing needs a broker; the coverage is mostly boilerplate. Manual verification: watch the Home Assistant entities and `mosquitto_sub -t 'home/watermeter/#'`.
- **Real HTTP to an ESP32.** The capture modes, timeouts, the reconnect retry and flash-off run against fake sessions (`test_capture.py`, `test_service.py`); a real board is checked by hand.
- **Real Swift OCR binary.** Tests mock it via a shell script. Real Vision output varies by macOS version and is verified manually against `overlay_example.jpg` during ROI tuning.
- **The mechanical loop** (`_run_mechanical`). Manual verification via live run. The digital loop is tested: `test_service.py` runs `DigitalService` with a simulated clock and starts the real `watermeter.py` process for stop, lock and config errors.
- **`draw_overlays`.** Smoke-testable but visually noisy; skipped to keep the suite fast and deterministic. Verify visually by inspecting `~/watermeter/debug/overlay_latest.jpg` after a live run.

## Operator commands

These examples refer to a deployed machine and can modify a live service. Select only the requested operation. Check paths, signing identity, current state and rollback options before making changes. Use the local resource guard where required. Each block is an independent example. For routine tests use the isolated environment in [AGENTS.md](../AGENTS.md).

```bash
# Full deploy: build, sign, health gates, restart. First time: ./setup-codesign.sh, and CPython 3.15.2 (arm64) from uv or in WTM_PYTHON
./install.sh
```

```bash
# For OCR iteration, choose a fresh local build directory first
BUILD_DIR=$(mktemp -d) || exit 1
swiftc -O ocr.swift -o "$BUILD_DIR/ocr"
```

```bash
# Foreground run against the deployed config (stop the LaunchAgent first; a second copy exits 75)
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml
```

```bash
# Validate a config without starting anything (exit 0 OK, 78 invalid)
~/watermeter/venv/bin/python3 watermeter.py --check-config --config ~/watermeter/config.yaml
```

```bash
# Check service health
./release.sh status
```

```bash
# Restore the previous release only for a requested rollback
./release.sh rollback
```

```bash
# Score saved frames, or replay a log through the gate (before changing a digit reader or the gate)
~/watermeter/venv/bin/python3 tools/replay.py
~/watermeter/venv/bin/python3 tools/replay.py --log ~/watermeter/watermeter.log
```

```bash
# Look for the display on a raw photo (writes IMAGE.located.jpg, changes nothing else)
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --locate IMAGE
```

```bash
# Interactive ROI calibration (after a meter swap, or first-time setup)
~/watermeter/venv/bin/python3 calibrate.py         # browser opens at a private loopback URL
```

```bash
# For an authorized physical replacement only, after stopping the service
~/watermeter/venv/bin/python3 watermeter.py --config ~/watermeter/config.yaml --reset-total   # service stopped; the next agreeing readings become the total
```

```bash
# Stop the LaunchAgent before foreground work
launchctl bootout gui/$(id -u)/com.watermeter.ocr
```

```bash
# After the foreground reader has exited, restore the LaunchAgent
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.watermeter.ocr.plist   # error 5: the old process is still stopping (up to 20 s), try again
launchctl print gui/$(id -u)/com.watermeter.ocr | grep -E 'state|pid'
tail -f ~/watermeter/watermeter.log
```
