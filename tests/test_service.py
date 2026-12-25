"""The service around the readings: state file, stop, hang, errors, camera, writes.

Uses fakes for the camera, broker and clocks; the real-process tests run
watermeter.py with a config that points at a closed local port.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

import wtm.digital
import watermeter as W
from watermeter import (CameraHealth, Config, DigitalService, MqttClient, ReadingGate,
                        ServiceLock, Watchdog, load_state, save_json)

LOG = logging.getLogger("t")
REPO = Path(__file__).resolve().parent.parent


# --- state.json ------------------------------------------------------------

def test_save_keeps_the_previous_file(tmp_path):
    p = str(tmp_path / "state.json")
    save_json(p, {"total": 1})
    save_json(p, {"total": 2})
    assert json.load(open(p))["total"] == 2 and json.load(open(p + ".prev"))["total"] == 1


def test_full_disk_keeps_the_saved_total(tmp_path, monkeypatch):
    p = str(tmp_path / "state.json")
    save_json(p, {"total": 69.954, "ts": 1.0})

    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(W.os, "fsync", full)
    with pytest.raises(OSError):
        save_json(p, {"total": 70.0, "ts": 2.0})
    assert load_state(p, LOG)["total"] == 69.954


@pytest.mark.parametrize("content", ["", "{", "[]"])
def test_unreadable_state_falls_back_to_the_previous_copy(tmp_path, content, caplog):
    p = tmp_path / "state.json"
    p.write_text(content)
    (tmp_path / "state.json.prev").write_text(json.dumps({"total": 69.9, "ts": 5.0}))
    with caplog.at_level(logging.WARNING):
        assert load_state(str(p), LOG)["total"] == 69.9
    assert "unreadable" in caplog.text


def test_future_timestamp_is_clamped(tmp_path):
    p = tmp_path / "state.json"
    p.write_text(json.dumps({"total": 69.9, "ts": 10_000.0}))
    assert load_state(str(p), LOG, now=6400.0)["ts"] == 6400.0


# --- first total -----------------------------------------------------------

def test_first_total_needs_a_second_reading_that_agrees():
    g = ReadingGate(confirm_baseline=True)
    assert g.evaluate(999000, 0.0).kind == "candidate"      # a misread
    assert g.evaluate(57308, 20.0).kind == "candidate"
    d = g.evaluate(57309, 40.0)
    assert d.accepted and d.kind == "baseline" and g.last_l == 57309


# --- service loop ----------------------------------------------------------

class _Mqtt:
    def __init__(self):
        self.msgs, self.available, self.device = [], True, None

    def publish(self, t, p, retain=False, qos=0):
        self.msgs.append((t, p))

    def set_available(self, v):
        self.available = bool(v)

    def ensure_connection(self):
        pass

    def publish_state(self, t, p, retain=True, qos=1):
        self.msgs.append((t, p))


@pytest.fixture
def svc(tmp_path, monkeypatch):
    """A DigitalService with simulated time; `svc.display` is what the LCD shows."""
    cfg = Config(esp32_base_url="http://unused", meter_type="digital", interval_sec=20,
                 digital_total_int_digits=[[0, 0, 1, 1]] * 6,
                 digital_total_frac_digits=[[0, 0, 1, 1]] * 3,
                 state_path=str(tmp_path / "state.json"), debug_dir=str(tmp_path / "debug"),
                 corpus_dir=str(tmp_path / "corpus"), save_debug_overlays=False)
    now = {"mono": 1000.0, "wall": 1_800_000_000.0}

    def sleep(s):
        now["mono"] += s
        now["wall"] += s

    def capture(cfg, session, log, stamp, health=None):
        stamp.update(t_frame=now["mono"] + 1.3, jpeg=b"jpeg")
        sleep(1.5)
        if s.display is None:
            health.failed(OSError("no route"))
            return None
        if isinstance(s.display, Exception):
            raise s.display
        health.ok()
        return np.full((10, 10, 3), 85, np.uint8)

    def read(ocr, path, rois, **kw):
        cells = list(s.display[:6] if len(rois) == 6 else s.display[6:])
        return "".join(cells), cells

    monkeypatch.setattr(wtm.digital, "capture_frame", capture)
    monkeypatch.setattr(wtm.digital, "read_region_individual_digits", read)
    s = DigitalService(cfg, LOG, _Mqtt(), None, {"total": 69.954, "ts": now["wall"] - 20},
                       clock=lambda: now["mono"], wall=lambda: now["wall"], sleep=sleep)
    s.display, s.now, s.advance = "000069954", now, sleep
    s.run = lambda n: [sleep(s.step()) for _ in range(n)]
    return s


def _overlays(svc):
    return [m for m in svc.mqttc.msgs if m[0].endswith("debug/overlay")]


def test_overlay_goes_out_on_change_and_every_ten_minutes(svc):
    svc.run(30)                                 # ten minutes of nothing new
    assert len(_overlays(svc)) == 1
    svc.display = "000069955"
    svc.run(1)
    assert len(_overlays(svc)) == 2
    svc.run(62)
    assert len(_overlays(svc)) == 4


def test_one_bad_cycle_is_skipped_and_logged(svc, caplog):
    svc.display = RuntimeError("cv2 exploded")
    with caplog.at_level(logging.ERROR):
        svc.run(3)
    assert "cv2 exploded" in caplog.text and "3 in a row" in caplog.text
    svc.display = "000069954"
    svc.run(1)
    assert svc.errors == 0


def test_lasting_fault_ends_the_process(svc):
    svc.display = RuntimeError("broken")
    with pytest.raises(RuntimeError):
        svc.run(DigitalService.MAX_ERRORS)


def test_failed_save_does_not_cost_the_reading(svc, monkeypatch, caplog):
    monkeypatch.setattr(wtm.digital, "save_json", MagicMock(side_effect=OSError(28, "full")))
    svc.display = "000069955"
    with caplog.at_level(logging.WARNING):
        svc.run(1)
    assert ("home/watermeter/main/value", "69.955") in svc.mqttc.msgs
    assert "Saving" in caplog.text and svc.errors == 0


@pytest.mark.parametrize("jump", [-3600.0, 3600.0])
def test_clock_jump_does_not_block_or_open_the_gate(svc, jump):
    svc.run(2)
    svc.now["wall"] += jump
    svc.display = "000069958"
    svc.run(1)
    assert svc.gate.last_l == 69958
    svc.display = "000070258"                   # +300 L in 20 s: must not pass
    svc.run(1)
    assert svc.gate.last_l == 69958


def test_pending_confirmation_uses_the_fast_interval(svc):
    svc.cfg.quiet_hours_enabled, svc.cfg.quiet_start, svc.cfg.quiet_end = True, "00:00", "23:59"
    svc.run(1)
    assert svc.step() > 50
    svc.display = "000069949"                   # lower: needs more evidence
    assert svc.step() < 20


def test_camera_outage_is_one_line_when_lost_and_one_when_back(svc, caplog):
    svc.display = None
    with caplog.at_level(logging.WARNING, logger="t"):
        svc.run(5)
        svc.display = "000069954"
        svc.run(1)
    text = caplog.text
    assert text.count("Capture failed") == 1 and text.count("Camera is back") == 1


def test_dark_frame_is_named_and_never_aligned():
    cfg = Config(esp32_base_url="x", meter_type="digital", esp32_min_brightness=35)
    aligner = MagicMock()
    s = W.read_digital_frame(cfg, None, aligner, np.full((10, 10, 3), 20, np.uint8), LOG)
    assert s["reason"] == "dark_frame" and s["brightness"] == 20.0
    aligner.align.assert_not_called()


# --- watchdog, lock --------------------------------------------------------

def test_watchdog_fires_once_when_the_loop_hangs():
    now, fired = [0.0], []
    w = Watchdog(300, fired.append, clock=lambda: now[0], poll_sec=0.01)
    w.start()
    now[0] = 299.0
    time.sleep(0.05)
    assert not fired
    w.beat()
    now[0] = 700.0
    w.join(2.0)
    assert fired == [401.0]


def test_watchdog_stops():
    w = Watchdog(300, lambda s: None, poll_sec=0.01)
    w.start()
    w.stop()
    w.join(2.0)
    assert not w.is_alive()


def test_second_copy_cannot_take_the_lock(tmp_path):
    p = str(tmp_path / "service.lock")
    a = ServiceLock(p)
    assert a.acquire()
    waits = []
    assert not ServiceLock(p).acquire(wait_sec=1.0, sleep=waits.append)
    assert len(waits) == 2
    a._f.close()
    assert ServiceLock(p).acquire()


# --- MQTT ------------------------------------------------------------------

def _client(**kw):
    with patch("watermeter.mqtt.Client") as C:
        C.return_value = MagicMock()
        return MqttClient(Config(esp32_base_url="x", meter_type="digital", **kw), LOG)


def test_measurements_expire_by_themselves():
    c = _client(quiet_interval_sec=60)
    c.client.on_connect(c.client, None, {}, 0)
    cfgs = {a.args[0]: json.loads(a.args[1]) for a in c.client.publish.call_args_list
            if a.args[0].endswith("/config")}
    assert cfgs["homeassistant/sensor/water_total/config"]["expire_after"] == 900
    assert "expire_after" not in cfgs["homeassistant/camera/water_overlay/config"]
    assert "expire_after" not in _client(mqtt_stale_after_sec=0)._availability()


def test_close_says_offline_then_disconnects():
    c = _client()
    c.client.on_connect(c.client, None, {}, 0)
    c.client.reset_mock()
    c.close()
    c.client.publish.assert_called_once_with("home/watermeter/status", "offline", retain=True, qos=1)
    c.client.disconnect.assert_called_once()


# --- camera requests -------------------------------------------------------

class _Board:
    """Session double that records calls and raises scripted errors."""

    def __init__(self, **errors):
        self.errors, self.calls = errors, []

    def _do(self, name):
        self.calls.append(name)
        e = self.errors.get(name)
        if isinstance(e, list):
            e = e.pop(0) if e else None
        if e is not None:
            raise e
        ok, buf = cv2.imencode(".jpg", np.full((8, 8, 3), 99, np.uint8))
        return SimpleNamespace(raise_for_status=lambda: None, close=lambda: None,
                               iter_content=lambda chunk_size: iter([buf.tobytes()]))

    def post(self, url, timeout=None):
        self.timeout = timeout
        return self._do("on" if "turn_on" in url else "off")

    def get(self, url, timeout=None, stream=False):
        return self._do("photo" if stream else "discard")


@pytest.fixture
def esphome(tmp_path, monkeypatch):
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    return Config(esp32_base_url="http://192.0.2.1", esp32_capture_mode="esphome",
                  image_path=str(tmp_path / "raw.jpg"))


def test_dead_board_gets_no_flash_off(esphome):
    b = _Board(on=requests.exceptions.ConnectTimeout("x"))
    assert W.capture_frame(esphome, b, LOG) is None
    assert b.calls == ["on"] and b.timeout == (2.0, 8.0)


def test_read_timeout_on_flash_on_still_switches_it_off(esphome):
    b = _Board(on=requests.exceptions.ReadTimeout("x"))
    assert W.capture_frame(esphome, b, LOG) is None
    assert b.calls == ["on", "off"]


def test_dropped_connection_is_retried_once_at_once(esphome):
    reset = requests.exceptions.ConnectionError("Connection aborted.")
    b = _Board(photo=[reset])
    assert W.capture_frame(esphome, b, LOG) is not None
    assert b.calls.count("photo") == 2
    b = _Board(photo=[reset, reset, reset])
    assert W.capture_frame(esphome, b, LOG) is None
    assert b.calls.count("photo") == 2 and b.calls[-1] == "off"


def test_snapshot_mode_is_one_request(esphome):
    esphome.esp32_capture_mode = "snapshot"
    b, stamp = _Board(), {}
    assert W.capture_frame(esphome, b, LOG, stamp=stamp) is not None
    assert b.calls == ["photo"]
    assert 0 <= W.time.monotonic() - stamp["t_frame"] < 0.5


def test_trickling_body_hits_the_deadline(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(W.time, "monotonic", lambda: now[0])

    def body(chunk_size):
        while True:
            now[0] += 4.0
            yield b"x"
    r = SimpleNamespace(iter_content=body, close=lambda: None)
    with pytest.raises(ValueError, match="still arriving"):
        W._read_capped(r, 10**6, deadline=15.0)


def test_per_digit_mode_writes_no_image_files(tmp_path):
    cfg = Config(esp32_base_url="x", meter_type="digital", image_path=str(tmp_path / "raw.jpg"),
                 digital_total_int_digits=[[0, 0, 1, 1]] * 6,
                 digital_total_frac_digits=[[0, 0, 1, 1]] * 3)
    assert W.capture_frame(cfg, _Board(), LOG) is not None
    assert not list(tmp_path.iterdir())
    cfg.digital_flow_roi = [0, 0, 1, 1]         # Vision reads this one by path
    assert W.needs_image_files(cfg)


# --- the real process ------------------------------------------------------

@pytest.fixture
def config_file(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(json.dumps({       # JSON is valid YAML; port 9 (discard) is closed
        "esp32": {"base_url": "http://127.0.0.1:9"}, "meter": {"type": "digital"},
        "mqtt": {"host": "127.0.0.1", "port": 9},
        "processing": {"interval_sec": 1, "retry_backoff_sec": 0.1, "save_debug_overlays": False,
                       "corpus_max_frames": 0},
        "alignment": {"enabled": False},
        "rois": {"digital": {"total_int_digits": [[0, 0, 0.1, 0.1]] * 6,
                             "total_frac_digits": [[0, 0, 0.1, 0.1]] * 3}},
        "paths": {"state_path": str(tmp_path / "state.json"),
                  "log_path": str(tmp_path / "w.log")}}))
    return p


def _spawn(config_file, *args):
    return subprocess.Popen([sys.executable, "-B", str(REPO / "watermeter.py"), "--config",
                             str(config_file), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _wait_log(tmp_path, text, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        f = tmp_path / "w.log"
        if f.exists() and text in f.read_text():
            return True
        time.sleep(0.05)
    return False


def test_sigterm_unwinds_and_second_copy_and_reset_are_refused(tmp_path, config_file):
    p = _spawn(config_file)
    try:
        assert _wait_log(tmp_path, "Capture failed")
        r = _spawn(config_file, "--reset-total")
        assert r.wait(20) == W.EX_LOCKED and "stop it first" in r.stderr.read()
        assert not (tmp_path / "state.json").exists()
        p.send_signal(signal.SIGTERM)
        assert p.wait(20) == 0
    finally:
        if p.poll() is None:
            p.kill()
    assert "Stopping" in (tmp_path / "w.log").read_text()


def test_config_error_reaches_the_log(tmp_path, config_file):
    config_file.write_text("esp32:\n  base_url: http://x\n  typo: 1\n")
    p = _spawn(config_file, "--log", str(tmp_path / "w.log"))
    assert p.wait(20) == W.EX_CONFIG
    assert "typo" in (tmp_path / "w.log").read_text()


def test_service_starts_with_a_setting_it_does_not_know(tmp_path, config_file):
    cfg = json.loads(config_file.read_text())
    cfg["digital"] = {"from_the_future": 1}
    config_file.write_text(json.dumps(cfg))
    assert _spawn(config_file, "--check-config").wait(20) == W.EX_CONFIG     # installer: strict
    p = _spawn(config_file)
    try:
        assert _wait_log(tmp_path, "Capture failed")
        assert "from_the_future" in (tmp_path / "w.log").read_text()
    finally:
        p.terminate()
        p.wait(20)


def test_repeated_picture_is_no_photo(esphome):
    health = CameraHealth(LOG)
    assert W.capture_frame(esphome, _Board(), LOG, health=health) is not None
    assert W.capture_frame(esphome, _Board(), LOG, health=health) is None       # same bytes
    assert "repeats" in health.error and not health.reachable


def test_stop_inside_a_photo_switches_the_flash_off(esphome):
    b = _Board(photo=SystemExit(0))         # what the signal handler raises
    with pytest.raises(SystemExit):
        W.capture_frame(esphome, b, LOG)
    assert b.calls[-1] == "off"
