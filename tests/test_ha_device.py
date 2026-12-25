"""Device discovery, the hand-over from the old topics, HA commands, diagnostics."""
from __future__ import annotations

import json
import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import watermeter as W
from tests.test_service import svc  # noqa: F401  (fixture)
from wtm.ha_device import MIGRATE, HaDevice

LOG = logging.getLogger("t")
OLD = ["homeassistant/sensor/water_total/config", "homeassistant/sensor/water_rate_lpm/config",
       "homeassistant/camera/water_overlay/config"]
DEVICE = "homeassistant/device/water_cam_mac/config"


class _Timers:
    """threading.Timer double: run what is due by hand."""

    def __init__(self):
        self.waiting = []

    def __call__(self, sec, fn):
        t = SimpleNamespace(start=lambda: self.waiting.append((sec, fn)), daemon=False)
        return t

    def run(self):
        due, self.waiting = self.waiting, []
        for _, fn in due:
            fn()


@pytest.fixture
def ha(tmp_path):
    cfg = W.Config(esp32_base_url="x", meter_type="digital", mqtt_discovery="device")
    with patch("watermeter.mqtt.Client") as C:
        C.return_value = MagicMock()
        c = W.MqttClient(cfg, LOG)
    timers = _Timers()
    c.device = HaDevice(cfg, c, LOG, "v1", str(tmp_path / "discovery.json"),
                        ["flow", "margin", "alignment", "overlay"], timer=timers)
    sent = []
    c.client.publish.side_effect = lambda t, p, retain=False, qos=0: sent.append((t, p, retain)) or MagicMock()
    return SimpleNamespace(cfg=cfg, mqtt=c, dev=c.device, timers=timers, sent=sent,
                           connect=lambda: c.client.on_connect(c.client, None, {}, 0))


def _topics(ha):
    return [t for t, *_ in ha.sent]


def test_payload_is_complete_and_keeps_known_entities(ha):
    p = ha.dev.payload()
    assert p["device"]["identifiers"] == ["water_cam_mac"] and p["device"]["name"] == "Water Meter (Mac OCR)"
    assert p["origin"]["name"]
    parts = p["components"]
    ids = [c["unique_id"] for c in parts.values()]
    assert len(set(ids)) == len(ids) and all(c["platform"] for c in parts.values())
    # History and the Energy dashboard hang on these.
    assert {"water_total_macocr", "water_rate_lpm_macocr", "water_flow_m3h_macocr",
            ha.cfg.overlay_camera_unique_id} <= set(ids)
    assert "water_rate_macocr" not in ids                   # the m³/min duplicate
    total = parts["water_total"]
    assert (total["state_topic"], total["state_class"], total["device_class"], total["unit_of_measurement"]) \
        == ("home/watermeter/main/value", "total", "water", "m³")
    assert total["expire_after"] == 900 and total["availability_mode"] == "all"
    for c in parts.values():
        if c.get("device_class") == "enum":
            assert c["options"] and "state_class" not in c and "unit_of_measurement" not in c
        if c["platform"] == "sensor" and "entity_category" in c:
            assert c["entity_category"] == "diagnostic"
    json.dumps(p)


def test_last_reset_is_absent_until_a_meter_swap(ha):
    # Its first appearance would make HA count the whole total as new use.
    assert "last_reset_value_template" not in ha.dev.payload()["components"]["water_total"]
    ha.mqtt.meter_since = "2027-01-01T10:00:00+00:00"
    assert "2027-01-01" in ha.dev.payload()["components"]["water_total"]["last_reset_value_template"]


def test_hand_over_follows_ha_order_once(ha):
    ha.connect()
    assert [(t, p) for t, p, _ in ha.sent if t in OLD] == [(t, MIGRATE) for t in OLD]
    assert ("homeassistant/sensor/water_rate/config", "", True) in ha.sent
    assert DEVICE not in _topics(ha)
    ha.sent.clear()
    ha.timers.run()
    assert _topics(ha) == [DEVICE] and ha.sent[0][2] is True
    ha.sent.clear()
    ha.timers.run()
    assert {(t, p) for t, p, r in ha.sent if r} >= {(t, "") for t in OLD}
    assert ha.dev.told() == "device"
    ha.sent.clear()
    ha.connect()                                            # every later connect
    assert _topics(ha).count(DEVICE) == 1 and not set(_topics(ha)) & set(OLD)


def test_leftovers_of_an_older_release_are_cleared_at_the_next_start(ha):
    ha.dev._remember("device")                              # an earlier process handed over
    ha.connect()
    assert _topics(ha).count(DEVICE) == 1                   # known to HA at once
    assert [(t, p) for t, p, _ in ha.sent if t in OLD] == [(t, MIGRATE) for t in OLD]
    ha.timers.run(), ha.timers.run()
    assert {(t, p) for t, p, r in ha.sent if r} >= {(t, "") for t in OLD}


def test_broker_gone_in_the_middle_of_the_hand_over(ha):
    ha.connect(), ha.timers.run()
    ha.mqtt.connected = False
    ha.timers.run()
    assert ha.dev.told() == "components"
    ha.sent.clear()
    ha.connect(), ha.timers.run(), ha.timers.run()
    assert {(t, p) for t, p, r in ha.sent if r} >= {(t, "") for t in OLD} and ha.dev.told() == "device"


def test_hand_back(ha):
    ha.connect(), ha.timers.run(), ha.timers.run()
    ha.sent.clear()
    ha.cfg.mqtt_discovery = "components"
    ha.connect()
    assert (DEVICE, MIGRATE, False) in ha.sent and not set(_topics(ha)) & set(OLD)
    ha.timers.run()
    assert set(OLD) <= set(_topics(ha))
    ha.timers.run()
    assert (DEVICE, "", True) in ha.sent and ha.dev.told() == "components"
    ha.sent.clear()                                         # HA restarts: it stays that way
    _message(ha, "homeassistant/status", "online")
    ha.timers.run(), ha.timers.run(), ha.timers.run()
    assert set(OLD) <= set(_topics(ha)) and DEVICE not in _topics(ha)
    assert MIGRATE not in [p for _, p, _ in ha.sent] and ha.dev.told() == "components"


def _message(ha, topic, payload, retain=False):
    ha.mqtt.client.on_message(None, None, SimpleNamespace(topic=topic, payload=payload.encode(), retain=retain))


def test_ha_restart_gets_discovery_and_states_again(ha):
    ha.connect(), ha.timers.run(), ha.timers.run()
    ha.mqtt.publish_state("home/watermeter/diag", "{}")
    ha.sent.clear()
    _message(ha, "homeassistant/status", "online")
    assert not ha.sent                                      # after a random delay
    ha.timers.run()
    assert DEVICE in _topics(ha) and "home/watermeter/diag" in _topics(ha)


def test_unchanged_states_are_not_repeated(ha):
    ha.connect()
    ha.sent.clear()
    for p in ("a", "a", "b"):
        ha.mqtt.publish_state("x", p)
    assert [p for t, p, _ in ha.sent] == ["a", "b"]


def test_service_and_freshness_are_separate(ha):
    ha.mqtt.client.will_set.assert_called_with("home/watermeter/service", "offline", qos=1, retain=True)
    ha.connect()
    assert ("home/watermeter/service", "online", True) in ha.sent
    assert ("home/watermeter/status", "offline", True) in ha.sent
    ha.mqtt.close()
    assert ha.sent[-1] == ("home/watermeter/service", "offline", True)


def test_retained_and_odd_commands_are_ignored(ha):
    _message(ha, "home/watermeter/cmd/new_meter", "PRESS", retain=True)
    _message(ha, "home/watermeter/cmd/read_now", "x" * 500)
    for odd in ("", "OFF", "press", "garbage"):             # "" live: somebody clears a retained one
        _message(ha, "home/watermeter/cmd/new_meter", odd)
    _message(ha, "home/watermeter/cmd/pause", "PRESS")
    assert ha.mqtt.commands.empty()
    _message(ha, "home/watermeter/cmd/read_now", "PRESS")
    assert ha.mqtt.commands.get_nowait() == ("read_now", "PRESS")


# --- the service's side ----------------------------------------------------

def _diag(svc):  # noqa: F811
    return [json.loads(p) for t, p in svc.mqttc.msgs if t.endswith("/diag")]


def test_status_names_a_problem_from_the_second_failure(svc):  # noqa: F811
    svc.run(3)
    assert _diag(svc)[-1]["status"] == "ok" and _diag(svc)[-1]["success"] == 100
    svc.display = "__40106__"
    svc.run(1)
    assert _diag(svc)[-1]["status"] == "ok"
    svc.run(1)
    assert _diag(svc)[-1]["status"] == "wrong_view" and _diag(svc)[-1]["success"] < 100
    svc.display = None
    svc.run(2)
    assert _diag(svc)[-1]["camera"] == "OFF"


def test_pause_takes_no_photos_and_ends_by_itself(svc):  # noqa: F811
    svc.run(2)
    svc._command("pause", "ON")
    assert _diag(svc)[-1]["paused"] == "ON" and _diag(svc)[-1]["status"] == "paused"
    svc.display = RuntimeError("no photo may be taken")
    t0 = svc.now["mono"]
    while svc.now["mono"] - t0 < 890:
        svc.advance(svc.step())
        assert svc.errors == 0
    svc.display = "000069954"
    svc.advance(20)
    svc.run(2)
    assert _diag(svc)[-1]["paused"] == "OFF" and _diag(svc)[-1]["status"] == "ok"


def _device(svc):  # noqa: F811
    """What HA is told, in order: ("discovery", last_reset) and ("value", total)."""
    said = []
    svc.mqttc.discovery = lambda: said.append(("discovery", svc.mqttc.meter_since))
    publish = svc.mqttc.publish

    def record(t, p, retain=False, qos=0):
        if t.endswith("/main/value"):
            said.append(("value", p))
        publish(t, p, retain, qos)
    svc.mqttc.publish = record
    return said


def test_new_meter_forgets_the_total_and_waits_for_two_readings(svc):  # noqa: F811
    svc.run(2)
    said = _device(svc)
    svc._command("new_meter", "PRESS")
    assert svc.gate.last_l is None and not svc.mqttc.available and said == []
    svc.display = "000001234"
    svc.run(1)
    assert svc.gate.last_l is None and svc.meter_since is None
    svc.run(1)                              # confirmed: HA hears of the swap first
    assert [w for w, _ in said] == ["discovery"] and said[0][1] and not svc.mqttc.available
    svc.run(1)
    assert said[1] == ("value", "1.234") and svc.gate.last_l == 1234 and svc.mqttc.available
    state = json.load(open(svc.cfg.state_path))
    assert state["total_l"] == 1234 and state["meter_since"]
    assert W.load_state(svc.cfg.state_path, LOG)["meter_since"] == state["meter_since"]


@pytest.mark.parametrize("held_wrong_by", [-300, 6, 300])
def test_correcting_a_wrong_total_is_no_meter_swap(svc, held_wrong_by):  # noqa: F811
    svc.run(2)
    said = _device(svc)
    svc.gate.last_l += held_wrong_by        # an accepted misread
    svc._command("new_meter", "PRESS")
    svc.run(3)
    assert svc.gate.last_l == 69954 and svc.meter_since is None
    assert "discovery" not in [w for w, _ in said]


def test_trouble_while_deciding_asks_again(svc):  # noqa: F811
    svc.run(2)
    said = _device(svc)
    svc._command("new_meter", "PRESS")
    svc.display = "000000120"
    svc.run(1)
    told, svc.mqttc.discovery = svc.mqttc.discovery, lambda: 1 / 0
    svc.run(1)
    svc.mqttc.discovery = told
    svc.run(3)
    assert [w for w, _ in said][:2] == ["discovery", "value"] and svc.gate.last_l == 120


def test_a_swapped_meter_waits_for_the_button(svc):  # noqa: F811
    svc.run(2)
    said = _device(svc)
    svc.display = "000000120"
    svc.run(3 * 45)                         # longer than any rebaseline takes
    assert svc.gate.last_l == 69954 and not svc.mqttc.available and _diag(svc)[-1]["status"] == "backward"
    svc._command("new_meter", "PRESS")
    svc.run(4)
    assert svc.gate.last_l == 120 and [w for w, _ in said][:2] == ["discovery", "value"]


def test_a_wrong_tap_on_new_meter_changes_nothing(svc):  # noqa: F811
    svc.run(2)
    said = _device(svc)
    svc._command("new_meter", "PRESS")
    svc.run(1)
    svc._command("new_meter", "PRESS")      # and again, before it was decided
    svc.display = "000069955"
    svc.run(3)
    assert svc.gate.last_l == 69955 and svc.mqttc.available
    assert svc.meter_since is None and "discovery" not in [w for w, _ in said]
    state = json.load(open(svc.cfg.state_path))
    assert "meter_since" not in state and "swap" not in state


def test_swap_survives_a_restart_before_it_is_decided(svc):  # noqa: F811
    svc.run(2)
    svc._command("new_meter", "PRESS")
    state = W.load_state(svc.cfg.state_path, LOG)
    assert state["total"] is None and state["swap"]["litres"] == 69954
    again = W.DigitalService(svc.cfg, LOG, svc.mqttc, None, state, clock=svc.clock, wall=svc.wall,
                             sleep=svc.sleep)
    assert again.swap["at"] == svc.swap["at"] and again.gate.last_l is None


def test_command_line_reset_decides_the_same_way(svc):  # noqa: F811
    svc.run(2)
    leak = os.path.join(os.path.dirname(svc.cfg.state_path), "leak.json")
    assert os.path.exists(leak)
    _, state = W.reset_state(svc.cfg, None)
    assert state["swap"]["litres"] == 69954 and "meter_since" not in state and not os.path.exists(leak)
    _, state = W.reset_state(svc.cfg, None)
    assert state["swap"]["litres"] == 69954
    _, state = W.reset_state(svc.cfg, 0.12)                 # a new meter's value
    assert state["meter_since"] and "swap" not in state
    _, state = W.reset_state(svc.cfg, 0.13)                 # corrected: still that meter
    assert state["meter_since"]


def test_command_line_correction_is_no_swap(svc):  # noqa: F811
    svc.run(2)
    _, state = W.reset_state(svc.cfg, 69.5)
    assert "meter_since" not in state and "swap" not in state


def test_failing_cycles_show_in_the_status(svc):  # noqa: F811
    svc.run(3)
    svc.display = RuntimeError("broken")
    svc.run(2)
    assert _diag(svc)[-1]["status"] == "error" and _diag(svc)[-1]["success"] < 100


def test_restart_during_a_leak_does_not_say_it_ended(svc):  # noqa: F811
    svc.run(2)
    svc.leak.active.update(tap=True, burst=True)
    svc.leak.save(svc.wall(), every_sec=0)
    svc.mqttc.msgs.clear()
    again = W.DigitalService(svc.cfg, LOG, svc.mqttc, None, W.load_state(svc.cfg.state_path, LOG),
                             clock=svc.clock, wall=svc.wall, sleep=svc.sleep)
    svc.display = "__40106__"
    for _ in range(3):
        svc.advance(again.step())
    leak = [json.loads(p) for t, p in svc.mqttc.msgs if t.endswith("/leak")]
    assert leak and all(m["tap"] == "ON" and m["burst"] == "ON" for m in leak)


def test_sampling_follows_use(svc):  # noqa: F811
    svc.cfg.by_use = True
    svc.run(3)
    svc.display = "000069955"
    svc.run(1)
    assert svc.interval() == 20
    svc.run(20)
    assert svc.interval() == 60


def test_leak_reaches_ha_and_survives_a_restart(svc):  # noqa: F811
    litres = 69954
    for _ in range(3 * 50):                 # 50 min at 6 L/min
        litres += 2
        svc.display = f"{litres:09d}"
        svc.run(1)
    leak = [json.loads(p) for t, p in svc.mqttc.msgs if t.endswith("/leak")]
    assert leak[-1]["tap"] == "ON" and leak[0]["tap"] == "OFF" and leak[-1]["burst"] == "OFF"
    assert leak[-1]["litres_15min"] == pytest.approx(90, abs=4)
