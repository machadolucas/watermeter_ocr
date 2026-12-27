# Water Meter OCR

The macOS service reads an ESP32 camera and publishes meter values to Home
Assistant over MQTT. This public repository contains the source and a sample
configuration. Never commit actual consumption history, raw meter photographs,
serial numbers, calibration URLs, broker credentials, private layouts or logs.
Use synthetic fixtures and leave `WATERMETER_HISTORY` unset for routine tests.

## Start with the affected path

[watermeter.py](watermeter.py) calls [wtm/app.py](wtm/app.py). Follow
`meter.type` from the configuration into the appropriate loop.

| Task | Start here | Check |
| --- | --- | --- |
| Mechanical meter, wheels and rollover | [Mechanical pipeline](docs/PIPELINES.md#mechanical-pipeline), [visual guide](VISUAL_GUIDE.md), `wtm/mechanical.py` | Dial order, wraparound, confidence and held value |
| LCD, changing views or flow | [Digital pipeline](docs/PIPELINES.md#digital-pipeline), `wtm/digital.py`, `wtm/gate.py`, `wtm/view_phase.py` | Digit crops, view selection, retries, acceptance and availability |
| Capture, alignment or calibration | [Configuration](docs/CONFIGURATION.md), `wtm/capture.py`, `wtm/align.py`, `calibrate.py` | Reference image, crop format, alignment failure and recovery |
| MQTT or device controls | `wtm/mqtt_client.py`, `wtm/ha_device.py`, [implementation constraints](docs/INVARIANTS.md) | Reconnect, retained discovery, command handling and stale values |
| Packaging or process control | [Runtime layout](docs/DEVELOPMENT.md#runtime-layout), `install.sh`, `release.sh` | Signing, health checks and rollback with stubs |

Read the [detailed invariants](docs/INVARIANTS.md) before changing a reader,
the gate or persistence. The [development guide](docs/DEVELOPMENT.md) maps
the modules, test fixtures and limits of automated coverage. For setup see
the [user guide](README.md).

## Invariants

- `dials[0]` is the **tenths wheel**, with factor `0.1`. Its position drives
  odometer rollover. Preserve digit hysteresis, circular interpolation and
  confidence thresholds. Keep the assumption of less than 1 m³ per capture
  visible when changing cadence.
- A normalized ROI is `[x, y, width, height]`. Validate it before converting
  to pixel coordinates. Distinguish mechanical Vision OCR, digital Vision
  line reading and the OpenCV path for per-digit LCD boxes.
- A rejected read is different from a valid zero. Keep the last accepted
  value and timestamp through errors. Exercise the digital gate with
  disagreement, backward movement, outages and a genuine meter change.
  Check flow units independently of total volume.
- Keep state separate by meter type and preserve the previous-state fallback.
  Deleting `state.json` does not reset a meter. Follow the
  [meter replacement procedure](docs/CONFIGURATION.md) only for an authorized
  replacement. Never use a reset to make a failing test pass.
- A successful publish call alone does not establish delivery. Check the
  connection and discovery lifecycle. Verify both old and newly added
  entities when changing retained payloads.

## Work offline first

Match [CI](.github/workflows/tests.yml) on Apple Silicon. In a clean checkout
use the locked Python and dependency set below. Apply the local resource
guard for installs, full suites and builds on a shared production host.

```sh
uv venv --python 3.15.2 .venv
uv pip install --python .venv --require-hashes --only-binary :all: -r requirements-build.lock
uv pip install --python .venv --require-hashes --no-build-isolation -r requirements.lock
.venv/bin/python -B watermeter.py --check-config --config config.yaml
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_digit_logic.py
```

Run the relevant modules in `tests/` before the complete suite. For the full
suite omit the final filename. Check `install.sh`, `release.sh` and
`setup-codesign.sh` with `bash -n` separately. Report whether checks used
synthetic inputs, a private replay, or physical hardware.

## Keep development separate from operation

The LaunchAgent runs a signed PyInstaller binary. Editing Python source
does not update that binary. `install.sh` rebuilds the deployment environment,
signs the binary and restarts the job. `release.sh rollback` also changes
the running service. Use these only for a requested operation. A foreground
instance can compete with the installed job for its lock, MQTT and state.
Use `--check-config` against a sample for validation.

Keep this file as the shared entry point. Update the linked technical
reference with the code when behavior or configuration changes.
