"""Leak rules on simulated and recorded water use."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from wtm.leak import RULES, LeakWatch

# A real water history shows when a house is empty, so it is never committed
# here. Point WATERMETER_HISTORY at a private [[seconds, litres], ...] file.
HISTORY = Path(os.environ.get("WATERMETER_HISTORY", "/nonexistent"))


def _run(watch, hours, lpm, t=0.0, step=20.0, litres=1000.0):
    """Constant flow; returns {rule: hours until it fired}, end time, litres."""
    fired, t0 = {}, t
    while t - t0 < hours * 3600:
        t += step
        litres += lpm * step / 60.0
        for k, on in watch.reading(int(litres), t).items():
            if on:
                fired.setdefault(k, (t - t0) / 3600)
    return fired, t, litres


@pytest.mark.parametrize("lpm,rule,within", [
    (45, "burst", 0.05), (25, "burst", 0.06), (6, "tap", 0.8), (0.45, "tap", 0.8),
    (0.2, "toilet", 6.2), (0.07, "toilet", 6.6), (0.02, "slow", 25.5)])
def test_leaks_are_found(lpm, rule, within):
    fired, _, _ = _run(LeakWatch(), 26, lpm)
    assert rule in fired and fired[rule] <= within, fired


def test_shower_and_garden_free_use_stay_quiet():
    w = LeakWatch()
    t = litres = 0.0
    for _ in range(3):                      # three long showers with short breaks
        fired, t, litres = _run(w, 0.4, 11, t, litres=litres)
        assert not fired
        fired, t, litres = _run(w, 0.1, 0, t, litres=litres)
    assert not any(w.active.values())


@pytest.mark.skipif(not HISTORY.exists(), reason="no private water history")
def test_recorded_history_raises_nothing():
    w, fired = LeakWatch(), []
    prev_t = prev_l = None
    for t, litres in json.loads(HISTORY.read_text()):
        if prev_t is not None:              # steady readings were not logged; put them back
            s = prev_t + 60
            while s < t - 20:
                fired += [k for k, on in w.reading(prev_l, s).items() if on]
                s += 60
        fired += [k for k, on in w.reading(litres, t, corrected=prev_l is not None
                                           and litres < prev_l).items() if on]
        prev_t, prev_l = t, litres
    assert not fired


def test_missing_readings_freeze_the_clocks():
    w = LeakWatch()
    _, t, litres = _run(w, 0.6, 5)          # 36 min of tap
    fired, t, litres = _run(w, 0.05, 5, t + 3600, litres=litres + 300)
    assert not fired                        # the blind hour is no evidence
    fired, *_ = _run(w, 0.2, 5, t, litres=litres)
    assert "tap" in fired                   # and didn't start the clock again


def test_restart_continues(tmp_path):
    p = str(tmp_path / "leak.json")
    w = LeakWatch(p)
    _, t, litres = _run(w, 5.5, 0.2)
    w.save(t, every_sec=0)
    fired, *_ = _run(LeakWatch(p), 0.7, 0.2, t, litres=litres)
    assert "toilet" in fired


def test_correction_is_not_water():
    w = LeakWatch()
    w.reading(1000, 0.0)
    assert not w.reading(1500, 20.0, corrected=True) and w.litres_in(3600) == 0


@pytest.mark.parametrize("lpm", [14, 17, 19])
@pytest.mark.parametrize("failed", [0, 1, 2])
def test_strong_normal_flow_is_no_burst(lpm, failed):
    # From an idle house: the first litres cover a whole 60 s, and failed cycles
    # leave longer steps. The speed is what counts.
    w = LeakWatch()
    for t in range(0, 601, 60):
        w.reading(1000, t)
    fired, t = [], 600.0
    for i in range(30):
        t += 60 * failed if i == 2 and failed else 20
        fired += [k for k, on in w.reading(1000 + int(lpm * (t - 600) / 60), t).items() if on]
    assert "burst" not in fired


@pytest.mark.parametrize("step", [60, 500])
def test_one_jump_is_no_burst(step):
    w = LeakWatch()
    for t in range(0, 400, 20):
        w.reading(1000, t)
    for t in range(400, 800, 20):
        assert "burst" not in w.reading(1000 + step, t)


def test_a_misread_during_a_shower_is_no_burst():
    w = LeakWatch()
    for i in range(60):
        t = 20 * i
        assert "burst" not in w.reading(1000 + int(8 * t / 60) + (60 if 300 <= t < 500 else 0), t,
                                        corrected=t == 500)


def test_burst_is_found_although_most_photos_fail():
    w, fired = LeakWatch(), []
    for t in range(0, 2000, 125):
        fired += [k for k, on in w.reading(1000 + int(28 * t / 60), t).items() if on]
    assert "burst" in fired


def test_litres_of_a_corrected_misread_are_taken_back():
    w = LeakWatch()
    for t, litres in ((0, 1000), (20, 1002), (40, 1062)):
        w.reading(litres, t)
    assert (w.litres_in(900), w.steps_in(900)) == (62, 2)
    w.reading(1002, 400, corrected=True)
    assert (w.litres_in(900), w.steps_in(900)) == (2, 1)
    assert w.as_dict()["steps_60min"] == 1


def test_burst_state_and_speed_survive_a_restart(tmp_path):
    p = str(tmp_path / "leak.json")
    w = LeakWatch(p)
    fired, t, litres = _run(w, 0.06, 45)
    assert w.active["burst"] and "burst" in fired
    again = LeakWatch(p)
    assert again.active["burst"]
    assert "burst" not in again.reading(int(litres + 15), t + 20)      # goes on, no news


def test_alarm_ends_with_the_pause():
    w = LeakWatch()
    _, t, litres = _run(w, 1, 8)
    assert w.active["tap"]
    _run(w, 0.1, 0, t, litres=litres)
    assert not w.active["tap"] and not w.active["burst"]


@pytest.mark.parametrize("content", ["", "[]", '{"version": 1, "obs": "x"}'])
def test_broken_memory_is_ignored(tmp_path, content):
    p = tmp_path / "leak.json"
    p.write_text(content)
    assert LeakWatch(str(p)).runs == {k: None for k in RULES}
