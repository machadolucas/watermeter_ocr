"""Decisions about one reading: re-baseline, burst, rate, changed values, partial frames.

Each test names the live event it guards against (watermeter.log, Nov-Dec 2026).
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

import wtm.digital
import watermeter as W
from tests.test_digital import _seg_digit
from watermeter import Config, FrameCorpus, RateEstimator, ReadingGate, ReadingStats

LOG = logging.getLogger("t")
CELLS_INT, CELLS_FRAC = [[0, 0, 1, 1]] * 6, [[0, 0, 1, 1]] * 3


# --- re-baseline -----------------------------------------------------------

@pytest.mark.parametrize("interval", [10, 15, 20, 25, 30, 60])
def test_small_correction_fires_at_every_interval(interval):
    # 2026-11-12: 58.739 accepted, 58.737 read 61 times at 20 s and never accepted.
    g = ReadingGate(last_l=58739, last_ts=0.0)
    for i in range(1, 100):
        d = g.evaluate(58737, float(i * interval))
        if d.accepted:
            break
    assert d.kind == "rebaseline" and g.last_l == 58737
    assert i * interval <= 60 + 3 * max(interval, 20)


@pytest.mark.parametrize("size,at_least,at_most", [(10, 60, 100), (57, 300, 360), (500, 1800, 1900)])
def test_larger_corrections_need_more_proof(size, at_least, at_most):
    # An 8 read as 3 in the first decimal is a steady -500 L misread.
    g = ReadingGate(last_l=68840, last_ts=0.0)
    t = 0.0
    while not g.evaluate(68840 - size, t + 20.0).accepted:
        t += 20.0
    assert at_least <= t <= at_most


def test_same_look_at_the_display_is_no_extra_proof():
    g = ReadingGate(last_l=63619, last_ts=0.0)
    for t in (20.0, 21.6, 23.2, 24.8):       # 2026-12-06: two "readings" 1.6 s apart
        g.evaluate(63614, t)
    assert len(g.backward) == 1


def test_value_given_up_by_a_false_rebaseline_comes_back_with_one_confirmation():
    g = ReadingGate(last_l=68840, last_ts=0.0)
    t = 0.0
    while g.last_l != 68340:
        t += 20.0
        g.evaluate(68340, t)
    assert g.evaluate(68841, t + 20).kind == "candidate"
    assert g.evaluate(68841, t + 40).kind == "confirmed"


# --- burst -----------------------------------------------------------------

@pytest.mark.parametrize("lpm", [42, 45, 55, 80, 110])
def test_burst_is_followed_within_two_minutes(lpm):
    g = ReadingGate(last_l=70000, last_ts=0.0, confirm_above_lpm=14)
    kinds = [g.evaluate(70000 + int(lpm * i / 3), i * 20.0).kind for i in range(1, 31)]
    assert "burst" in kinds[:5]
    assert set(kinds[kinds.index("burst"):]) == {"burst"}
    assert g.rate.lpm == pytest.approx(lpm, rel=0.05)


@pytest.mark.parametrize("offset", [60, 600, 3000])
def test_constant_misread_offset_is_never_a_burst(offset):
    g = ReadingGate(last_l=57234, last_ts=0.0, confirm_above_lpm=14)
    kinds = {g.evaluate(57234 + offset + int(9 * i / 3), i * 20.0).kind for i in range(1, 60)}
    assert "burst" not in kinds


def test_burst_end_returns_to_normal_rules():
    g = ReadingGate(last_l=70000, last_ts=0.0, confirm_above_lpm=14)
    for i in range(1, 6):
        g.evaluate(70000 + 20 * i, i * 20.0)
    assert g.burst_lpm
    assert g.evaluate(70101, 120.0).kind == "ok" and g.burst_lpm is None
    assert g.evaluate(70161, 140.0).kind == "too_fast"


# --- rate ------------------------------------------------------------------

def test_one_litre_after_a_late_retry_is_not_forty_litres_a_minute():
    # 2026-12-09 22:09:24: +1 L 1.5 s after the previous reading -> 39.7 L/min.
    r = RateEstimator()
    for i in range(6):
        r.add(i * 3, i * 20.0)
    assert r.add(16, 101.5) == pytest.approx(9.5, abs=1.5)


@pytest.mark.parametrize("lpm", [2, 5, 8, 12])
def test_steady_flow_gives_a_steady_rate(lpm):
    r = RateEstimator()
    seen = [r.add(int(lpm * i / 3), i * 20.0) for i in range(60)][8:]
    assert max(seen) - min(seen) <= 0.8
    assert sum(seen) / len(seen) == pytest.approx(lpm, rel=0.05)


def test_rate_falls_as_soon_as_flow_stops():
    r = RateEstimator()
    for i in range(30):
        r.add(4 * i, i * 20.0)
    after = [r.add(116, (29 + k) * 20.0) for k in range(1, 8)]
    assert after[0] <= 3.0 and after[1] <= 1.5 and after[-1] == 0.0


# --- partly unreadable frames ----------------------------------------------

@pytest.mark.parametrize("cells,expected", [
    ("000069_46", 69646),       # 2026-12-24 11:15:37
    ("0000__648", 69648),
    ("000069_99", None),        # nothing in range fits
    ("00006964_", None),        # the litre cell must be readable
    ("0000___46", None),        # three blanks are too many
])
def test_resolve(cells, expected):
    g = ReadingGate(last_l=69646, last_ts=0.0, confirm_above_lpm=14)
    assert g.resolve(["" if c == "_" else c for c in cells], 20.0) == expected


def test_resolved_readings_are_no_evidence_and_expire():
    g = ReadingGate(last_l=69646, last_ts=0.0)
    assert g.evaluate(69647, 20.0, resolved=True).kind == "resolved"
    g.evaluate(69640, 40.0)
    assert g.resolve(list("000069") + ["", "4", "7"], 60.0) is None   # backward run open
    g.backward = []
    assert not g.evaluate(69648, 3700.0, resolved=True).accepted      # an hour without a full frame


# --- the photo cycle -------------------------------------------------------

def _cycle(frames, gate, phase=None, corpus=None, stats=None, photo_sec=1.5, **cfg_fields):
    """Run one cycle over scripted cell strings ("_" = unreadable, None = no photo)."""
    cfg = Config(esp32_base_url="http://unused", meter_type="digital",
                 digital_total_int_digits=CELLS_INT, digital_total_frac_digits=CELLS_FRAC,
                 **cfg_fields)
    now, script, waits = [0.0], iter(frames), []
    current = [None]

    def capture(cfg, session, log, stamp):
        current[0] = next(script)
        stamp.update(t_frame=now[0] + 1.3, jpeg=b"jpeg")
        now[0] += photo_sec
        return None if current[0] is None else np.zeros((10, 10, 3), np.uint8)

    def read(ocr, path, rois, **kw):
        part = current[0][:6] if len(rois) == 6 else current[0][6:]
        cells = ["" if c == "_" else c for c in part]
        return "".join(cells), cells

    def sleep(s):
        waits.append(s)
        now[0] += s

    with pytest.MonkeyPatch.context() as m:
        m.setattr(wtm.digital, "capture_frame", capture)
        m.setattr(wtm.digital, "read_region_individual_digits", read)
        result = W.run_digital_cycle(cfg, None, None, None, None, MagicMock(), sleep=sleep,
                                     gate=gate, phase=phase, clock=lambda: now[0],
                                     wall=lambda: 1000.0 + now[0], corpus=corpus, stats=stats)
    return result, waits


def _gate(litres=58732):
    return ReadingGate(last_l=litres, last_ts=980.0, confirm_above_lpm=14)


def test_photo_between_two_digits_is_outvoted():
    # 2026-11-12 22:35:25: 58.732 -> "58.739" while the LCD went from 5 to 7.
    stats = ReadingStats()
    r, _ = _cycle(["000058739", "000058737", "000058737"], _gate(), stats=stats)
    assert r["success"] and r["litres"] == 58737
    assert stats.counts["verified"] == 1


@pytest.mark.parametrize("photo_sec", [1.5, 2.0, 2.5, 3.0])
@pytest.mark.parametrize("true,caught", [("000069955", "000069959"), ("000069954", "000069959")])
def test_half_changed_digit_on_the_second_photo_is_outvoted(photo_sec, true, caught):
    before = f"{int(true) - 1:09d}"
    g = ReadingGate(last_l=69952, last_ts=940.0, confirm_above_lpm=14)     # quiet hours: 60 s ago
    r, _ = _cycle([before, caught, true], g, photo_sec=photo_sec)
    assert r["success"] and r["litres"] == int(true)


def test_three_photos_of_a_burst_agree():
    g = ReadingGate(last_l=70000, last_ts=980.0, confirm_above_lpm=14)
    r, _ = _cycle(["000070027", "000070030", "000070033"], g, photo_sec=2.0)
    assert r["litres"] == 70033 and r["reason"] == "implausible"    # evidence for the burst rule


def test_changed_value_that_repeats_needs_two_photos_and_steady_value_one():
    r, _ = _cycle(["000058733", "000058733"], _gate())
    assert r["litres"] == 58733
    r, _ = _cycle(["000058732"], _gate())       # a second photo would exhaust the script
    assert r["success"] and r["litres"] == 58732


def test_three_different_photos_are_unstable_and_reach_nobody():
    stats = ReadingStats()
    r, _ = _cycle(["000058739", "000058735", "000058731"], _gate(), stats=stats,
                  digital_max_retries=0)
    assert r["reason"] == "unstable" and r["litres"] is None
    assert stats.counts["disagreed"] == 1


def test_rejected_reading_survives_the_cycle():
    # 2026-12-06 11:07: seven readings of 63.614 lost to a later diagnostic view.
    g = ReadingGate(last_l=63619, last_ts=980.0)
    r, _ = _cycle(["000063614", "000063614", "__40106__"], g)
    assert r["reason"] == "implausible" and r["litres"] == 63614


def test_unreadable_cell_is_completed_from_the_held_total_only_after_retries():
    g = _gate(69646)
    r, _ = _cycle(["000069_46", "000069_46", "000069646"], g)
    assert r["success"] and not r["resolved"]
    r, _ = _cycle(["000069_46", "000069_46", "__40106__"], g)
    assert r["success"] and r["resolved"] and r["litres"] == 69646


def _confident_phase(origin=0.0):
    p = W.ViewPhase()
    p.feasible[:] = p.coarse[:] = False
    i = int(origin / p.res)
    p.feasible[i:i + 5] = p.coarse[i:i + 5] = True
    p.last_obs = 0.0
    return p


def test_first_retry_is_immediate_then_waits_for_the_next_rotation():
    # A fixed 5.5 s used to put attempt 2 on a diagnostic view every time.
    _, waits = _cycle(["000069_46"] * 3, _gate(69646), phase=_confident_phase())
    assert waits[0] < 1.0 and 8.0 < waits[1] < 22.0


def test_camera_failure_waits_for_a_numeric_window():
    phase = _confident_phase(origin=0.0)
    now_after = 1.5
    _, waits = _cycle([None, "000069646"], _gate(69646), phase=phase, retry_backoff_sec=9)
    t = now_after + waits[0] + 1.3
    assert 0.5 <= t % 20.0 <= 11.0


def test_unreadable_flow_line_does_not_cost_the_total(monkeypatch):
    cfg = Config(esp32_base_url="x", meter_type="digital", digital_total_roi=[0, 0, 1, 1],
                 digital_flow_roi=[0, 0, 1, 1])
    ocr = MagicMock()
    ocr.read_line.side_effect = ["000069.954", "0_0"]
    s = W.read_digital_frame(cfg, ocr, None, np.zeros((10, 10, 3), np.uint8), LOG)
    assert s["reason"] == "numeric" and s["litres"] == 69954 and s["flow_m3h"] is None


# --- corpus ----------------------------------------------------------------

def test_corpus_is_capped_throttled_and_private(tmp_path):
    c = FrameCorpus(str(tmp_path / "corpus"), max_frames=5)
    for i in range(9):
        assert c.save(b"x", "parse_failed", ts=1000.0 + i, digits=["1"], held_l=5)
    assert len(list(Path(c.dir).glob("*.jpg"))) == 5 == len(list(Path(c.dir).glob("*.json")))
    assert (Path(c.dir).stat().st_mode & 0o777) == 0o700
    assert c.save(b"x", "a", ts=2000.0, every_sec=600) and not c.save(b"x", "a", ts=2100.0, every_sec=600)
    meta = json.loads(sorted(Path(c.dir).glob("*parse_failed.json"))[-1].read_text())
    assert meta["held_l"] == 5 and meta["digits"] == ["1"]


def test_corpus_throttle_survives_a_restart(tmp_path):
    folder, now = str(tmp_path / "c"), W.time.time()
    assert FrameCorpus(folder).save(b"x", "good_9", ts=now, every_sec=7 * 86400)
    assert FrameCorpus(folder).save(b"x", "good_9", ts=now + 60, every_sec=7 * 86400) is None
    assert FrameCorpus(folder).save(b"x", "good_1", ts=now + 60, every_sec=7 * 86400)


def test_corpus_never_raises_and_can_be_off(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    log = MagicMock()
    assert FrameCorpus(str(blocked / "x"), 5, log).save(b"x", "a") is None
    log.warning.assert_called_once()
    assert FrameCorpus(str(tmp_path / "off"), 0).save(b"x", "a") is None
    assert not (tmp_path / "off").exists()


# --- decimal point ---------------------------------------------------------

@pytest.mark.parametrize("digit", list("0123456789"))
def test_decimal_point_beside_a_digit(digit):
    # 682 of 685 parse failures: the first decimal next to the LCD's point.
    for gap in range(1, 9):
        for r in (3, 5, 7):
            for dy in (-2, 0, 2, 4):
                cell = np.full((58, 36), 255, np.uint8)
                cell[6:48, 11:33] = _seg_digit(digit, height=42, width=22, stroke=5)
                x, y = 11 - gap - r, 48 - r + dy
                cell[max(0, y):y + r, max(0, x):max(0, x + r)] = 0
                assert W.classify_7seg(cell) == digit, (gap, r, dy)


# --- tools/replay.py -------------------------------------------------------

def test_replay_scores_a_corpus(tmp_path):
    root = Path(__file__).resolve().parent.parent
    fx = root / "tests" / "fixtures" / "lcd"
    spec = json.loads((fx / "lcd_fixtures.json").read_text())
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    img = cv2.imread(str(fx / "numeric_ok.png"))
    for name, litres in (("a_good", 57308), ("b_good", 57309)):
        cv2.imwrite(str(corpus / f"{name}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        (corpus / f"{name}.json").write_text(json.dumps({"reason": "good", "accepted_l": litres}))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({          # JSON is valid YAML
        "esp32": {"base_url": "http://unused"}, "meter": {"type": "digital"},
        "alignment": {"enabled": False},
        "rois": {"digital": {"total_int_digits": spec["rois"][:6],
                             "total_frac_digits": spec["rois"][6:]}}}))
    out = subprocess.run([sys.executable, "-B", str(root / "tools" / "replay.py"), str(corpus),
                          "--config", str(cfg)], capture_output=True, text=True)
    assert "right=1" in out.stdout and "WRONG=1" in out.stdout, out.stdout + out.stderr
    assert out.returncode == 1          # a wrong digit fails the run


def test_return_to_a_total_given_up_wrongly_is_a_correction():
    g = ReadingGate(max_flow_lpm=40, confirm_above_lpm=14, last_l=70000, last_ts=0.0)
    t = 0.0
    while g.last_l == 70000 and t < 2000:           # reads 60 L low for a while
        t += 20
        dec = g.evaluate(69940, t)
    assert dec.kind == "rebaseline" and dec.corrected
    for _ in range(3):
        t += 20
        dec = g.evaluate(70000, t)
        if dec.accepted:
            break
    assert dec.accepted and dec.litres == 70000 and dec.corrected
    assert not g.evaluate(70002, t + 20).corrected  # water again


def test_water_that_passes_an_old_misread_is_water():
    g = ReadingGate(max_flow_lpm=40, confirm_above_lpm=14, last_l=70000, last_ts=0.0)
    g.superseded = (70060, 0.0)
    for i in range(1, 12):
        dec = g.evaluate(70000 + 25 * i // 3, 7200 + 20.0 * i)
        assert not dec.corrected
    assert g.last_l > 70060
