# How a frame becomes a reading

Use [the project guide](../AGENTS.md) to select tests. For thresholds and failure cases see [the implementation constraints](INVARIANTS.md).

## Orientation

A macOS service that reads a water meter from an ESP32 PoE camera at a set interval (optionally slower in quiet hours or, on digital meters, while no water runs), resolves the reading, and publishes to Home Assistant over MQTT. Two pipelines are selectable via `meter.type` in config:

- `mechanical` (default) — 5 odometer digits + 4 red-pointer dials, resolved with OpenCV (needle detection) + Apple Vision (per-digit OCR).
- `digital` — fully electronic LCD showing total (m³) and instant flow (m³/h) as two text lines. With per-digit boxes the seven-segment digits are classified with OpenCV (`wtm/digits.py`, `wtm/glyphs.py`) and Apple Vision isn't used; only line ROIs and digit-count subdivision go through Vision. No dials. Handles the display's rotating numeric/diagnostic views via in-cycle retry.

Entry point: `main()` in [wtm/app.py](../wtm/app.py), started through [watermeter.py](../watermeter.py). The pipelines share the capture helper, alignment, the MQTT client and the state helpers, but each has its own loop: `_run_mechanical` ([wtm/mechanical.py](../wtm/mechanical.py)) and `DigitalService` ([wtm/digital.py](../wtm/digital.py)). The acceptance gate, leak signals, self-alignment, sampling by use, device discovery and commands from Home Assistant exist only on the digital path.

## Mechanical pipeline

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

## Digital pipeline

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

All orchestrated by `run_digital_cycle(..., gate=, phase=)` ([wtm/digital.py](../wtm/digital.py)), called from `DigitalService.step()`, which `main()` loops over when `cfg.meter_type == "digital"`. An alignment that fails `alignment_quality_ok` ends the attempt as `align_failed` (no OCR on an unaligned frame); OCR reads the aligned image in memory (path helpers get `<image_path>.aligned.jpg`), not the optional debug `aligned_last.jpg`. `digital.cycle_budget_sec` (45) stops new attempts in a slow cycle. A changed total is first photographed again (`_verify`). Then `gate.preview` runs without changing state. A parsed reading ends the cycle even when it is `implausible`: it is evidence for the gate. Only attempts without a usable reading are retried (wrong view, unreadable digits, failed alignment, dark or missing photo, photos that disagree). `handle_digital_result` runs `gate.evaluate` on the cycle's final reading, publishes (value with 3 decimals, QoS 1, retained), saves `state.json` (`total` in m³ and `total_l` in litres) and logs give-ups at WARNING with digits, litres and the gate detail.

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

`_fetch_jpeg(..., stamp=)` supplies `stamp["t_frame"]`, an exposure **proxy** that excludes body transfer, flash-off and OCR: the midpoint between the start of the kept GET and its response headers, or 0.15 s before the headers with `esp32.capture_mode: snapshot`, where the board lights the flash inside the request. Constant buffering bias cancels between phase observations and predictions; variable buffering is unverified and must fit the scheduling margin. The lead EMA uses proxy time minus attempt start. Digital scheduling subtracts work already done and after an overrun leaves a pause of half the interval, at most 10 s, so two cycles don't photograph the same display. Normal capture/processing time does not accumulate into an added sleep each cycle. With sync enabled, `first_attempt` logs only the first wrong/parse/alignment failure at INFO, with the pre-update phase prediction and scheduling source; `summary` emits hourly counters. Preserve first-attempt attribution across retries, and count parsed numeric frames even when `ReadingGate` subsequently rejects them. See [docs/CONFIGURATION.md](CONFIGURATION.md) for the config keys and timing caveats.

### Availability

`MqttClient` sets an LWT (`will_set(availability_topic, "offline", qos=1, retain=True)`); discovery for total/rate/rate_lpm/flow carries `availability_topic` (default `<mqtt.topic>/status`, key `mqtt.availability_topic`). With `mqtt.discovery: device` the LWT is on `<mqtt.topic>/service` instead; measurements need both topics online, diagnostics only `service`, and `main/rate` (m³/min) is still published but has no entity; `set_available()` publishes online/offline on change, and `_on_connect` republishes discovery, then availability. `StaleTracker` goes offline once no reading has been accepted for `mqtt.stale_after_sec` (600; 0 disables). The overlay camera has no availability. The total sensor's discovery is `state_class: total` (net register; dips are legitimate), not `total_increasing`.

### History: the "9" misread (2026-11)

The 7-segment classifier's vertical-segment probes overlapped the horizontal bars, so a "3" read 0.13–0.21 ink in the top-left probe against a 0.18 threshold and came out "9" on ~16 % of frames. Accepted +60 L / +600 L misreads then trapped `prev_total` above the meter and every correct reading failed as "backward" until real use caught up (lost consumption, give-up streaks of hundreds/thousands per day). Fix in `classify_7seg`: vertical probes at rows 20–38 % / 62–80 %, horizontal bands 0–18 % / 42–58 % / 82–100 %, inner x 30–70 %, threshold 0.20, and an ambiguity band (0.10, 0.30) → digit `""` (unreadable, retried). Measured on 616 live frames: unlit ≤ 0.061, lit ≥ 0.375; 616/616 correct after the fix (100 were "9" before). Real-LCD fixtures live in `tests/fixtures/lcd/`.
