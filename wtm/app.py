"""Command line, process lifetime and the main loop."""
from __future__ import annotations

import argparse
import faulthandler
import fcntl
import logging
import math
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import requests

from .align import Aligner
from .config import ConfigError, load_config, runtime_config_problems
from .digital import DigitalService
from .gate import StaleTracker, is_another_meter, to_litres
from .glyphs import Layout
from .ha_device import HaDevice
from .locate import Locator
from .mechanical import _run_mechanical
from .mqtt_client import MqttClient
from .util import ensure_dir, load_state, replace_state, setup_logging
from .vision import VisionOCR

try:
    from _build_info import VERSION     # written by install.sh, git commit of the build
except ImportError:
    VERSION = "dev"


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

    new_state = {
        "total": None if new_total is None else float(new_total),
        "ts": None if new_total is None else time.time(),
        "meter_type": cfg.meter_type,
        "dial_histories": {},
    }
    old = load_state(cfg.state_path, log or logging.getLogger("watermeter"))
    if old.get("meter_since"):
        new_state["meter_since"] = old["meter_since"]
    swap = old.get("swap")
    if swap is None and old["total"] is not None:
        swap = {"litres": to_litres(old["total"]), "ts": old["ts"],
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if swap is not None and new_total is None:
        # The first agreeing readings tell whether it is another meter
        # (DigitalService._meter_decided).
        new_state["swap"] = swap
    elif swap is not None and is_another_meter(to_litres(new_total), swap["litres"]):
        new_state["meter_since"] = swap["at"]
    backup_path = replace_state(cfg.state_path, new_state)
    leak = os.path.join(os.path.dirname(cfg.state_path) or ".", "leak.json")
    if os.path.exists(leak):
        os.unlink(leak)         # the step to the new total isn't water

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


def locate_image(cfg, path):
    """--locate: show what self-alignment makes of one photo."""
    img = cv2.imread(path)
    golden = cv2.imread(os.path.expanduser(cfg.align.reference_path))
    if img is None or golden is None:
        print(f"error: cannot read {path if img is None else cfg.align.reference_path}", file=sys.stderr)
        return 2
    layout = Layout.load(cfg.layout_path)
    t0 = time.monotonic()
    pose = Locator(golden, layout).find(img, everywhere=True)
    took = time.monotonic() - t0
    if pose is None:
        print(f"no display found ({took:.1f} s)")
        return 1
    print(f"{'found' if pose.good else 'NOT certain'}: {pose.text}  flow={pose.flow_m3h} m³/h  "
          f"lowest margin {pose.margin:.2f}  boxes off by {pose.residual:.1f} px  ({took:.1f} s)")
    for cells, group in ((pose.cells, layout.glyphs["total_int"] + layout.glyphs["total_frac"]),
                         (pose.flow, layout.glyphs["flow"])):
        for c, g in zip(cells, group):
            box = np.float32([[g.x, g.y], [g.x + g.w, g.y], [g.x + g.w, g.y + g.h], [g.x, g.y + g.h]])
            p = cv2.perspectiveTransform(box.reshape(-1, 1, 2), pose.H).astype(np.int32)
            cv2.polylines(img, [p], True, (0, 220, 0) if c.char else (0, 0, 255), 1)
            cv2.putText(img, c.char or "?", tuple(int(v) for v in p[0, 0] + (2, -4)), 0, 0.5,
                        (0, 220, 0) if c.char else (0, 0, 255), 1)
    cv2.imwrite(path + ".located.jpg", img)
    print(f"wrote {path}.located.jpg")
    return 0 if pose.good else 1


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
    parser.add_argument(
        "--locate", metavar="IMAGE",
        help="Find the display on a raw photo with the golden reference and layout.json, print "
             "the result and write IMAGE.located.jpg. Changes nothing else (0 = found, 1 = not).",
    )
    a = parser.parse_args(argv)
    # Validate before logging, MQTT or the network: a bad config is reported
    # with every problem at once and never half-starts the service.
    try:
        unknown = []
        cfg = load_config(a.config, on_unknown=None if a.check_config else unknown.append)
        # --reset-total only edits state.json; the loop requirements don't apply.
        problems = runtime_config_problems(cfg) if a.reset_total is None else []
        if problems:
            raise ConfigError(a.config, unknown + problems)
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
    if a.locate:
        sys.exit(locate_image(cfg, a.locate))
    ensure_dir(os.path.dirname(cfg.log_path))
    setup_logging(a.log or cfg.log_path, cfg.log_max_bytes, cfg.log_backup_count)
    log = logging.getLogger("watermeter")
    for problem in unknown:
        log.error("Ignoring a setting this version doesn't know: %s", problem)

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
            marker = os.path.join(os.path.dirname(cfg.state_path) or ".", "discovery.json")
            device = HaDevice(cfg, mqttc, log, VERSION, marker, service.features())
            if cfg.mqtt_discovery == "device" or device.told() == "device":
                mqttc.device = device
            mqttc.connect()     # after the service: it decides which entities exist
            while True:
                wait = service.step()
                watchdog.beat()
                service.wait(wait)
        mqttc.connect()
        _run_mechanical(cfg, log, ocr, mqttc, stale, aligner, session, prev_total, prev_ts, watchdog)
    finally:
        log.info("Stopping")
        watchdog.stop()
        mqttc.close()
