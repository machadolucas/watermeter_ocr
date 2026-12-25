"""Self-alignment: finding the display after the camera moved, and proving it."""
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

import watermeter as W
import wtm.digital
from tests.meter_scene import ANCHORS, LAYOUT, Scene
from wtm.gate import GateDecision, ReadingGate
from wtm.glyphs import CellRead
from wtm.locate import Locator, Pose, plausible, pose_distance
from wtm.relocate import PoseJudge, Relocator

LOG = logging.getLogger("t")
MOVES = {
    "shift": dict(dx=45, dy=25),
    "turn": dict(rot=14, dx=-20, dy=20),
    "closer": dict(scale=1.18, rot=-6, dy=30),
    "out of its old window": dict(dy=195, rot=5),
    "further, tilted": dict(scale=.8, rot=8, dx=30, dy=40, tilt=(3e-4, 2e-4)),
}


@pytest.fixture(scope="module")
def locator():
    return Locator(Scene().shot(0), LAYOUT)


@pytest.mark.parametrize("name", MOVES)
def test_finds_the_display_after_a_move(locator, name):
    s = Scene(seed=1)
    s.move(**MOVES[name])
    p = locator.find(s.shot(3))
    assert p is not None and p.good and p.litres == 69954, (p and p.text, p and p.residual)
    assert pose_distance(p.H, s.H, LAYOUT) < 5.0


def test_finds_it_upside_down(locator):
    s = Scene(seed=2)
    s.move(rot=180, dy=60)
    p = locator.find(s.shot(3), everywhere=True)
    assert p is not None and p.good and p.litres == 69954


@pytest.mark.parametrize("spoil", ["covered", "diagnostic view", "out of view", "blurred", "noise"])
def test_never_claims_a_display_it_cannot_read(locator, spoil):
    s, t = Scene(seed=3), 3
    if spoil == "covered":
        s.cover = (250, 90, 420, 240)
    elif spoil == "diagnostic view":
        t = 12
    elif spoil == "out of view":
        s.move(dx=420)
    elif spoil == "blurred":
        s.blur = 5.0
    img = (np.random.default_rng(0).integers(0, 255, (480, 640, 3)).astype(np.uint8)
           if spoil == "noise" else s.shot(t))
    p = locator.find(img)
    assert p is None or not p.good


def test_mirror_image_and_absurd_perspective_are_not_a_camera_view():
    assert plausible(np.eye(3), (640, 480), LAYOUT)
    assert not plausible(np.array([[-1, 0, 640], [0, 1, 0], [0, 0, 1.0]]), (640, 480), LAYOUT)
    assert not plausible(np.array([[1, 0, 0], [0, 1, 0], [4e-3, 0, 1.0]]), (640, 480), LAYOUT)
    assert not plausible(np.diag([2.5, 2.5, 1]), (640, 480), LAYOUT)


# --- the judge -------------------------------------------------------------

def _pose(litres, H=None, flow="00000"):
    return Pose(np.eye(3) if H is None else H, [CellRead(c, .7, c) for c in f"{litres:09d}"],
                [CellRead(c, .7, c) for c in flow], 0.5, 0.8)


def _judge(*sightings, held=69954):
    gate = ReadingGate(last_l=held, last_ts=0.0)
    j = PoseJudge(LAYOUT)
    return [j.add(p, t, gate) is not None for t, p in sightings]


def test_three_sightings_over_two_rotations_are_needed():
    p = _pose(69954)
    assert _judge((400, p)) == [False]
    assert _judge((400, p), (420, p)) == [False, False]
    assert _judge((400, p), (405, p), (410, p), (445, p)) == [False] * 4     # the same look twice
    assert _judge((400, p), (420, p), (440, p)) == [False, False, True]


def test_contradictions_start_over():
    p, moved = _pose(69954), _pose(69954, np.array([[1, 0, 12.0], [0, 1, 0], [0, 0, 1]]))
    assert not any(_judge((400, p), (420, moved), (440, p)))                 # not the same place
    assert not any(_judge((400, p), (420, _pose(69950)), (440, p)))          # total fell
    assert not any(_judge((400, p), (420, _pose(69964)), (440, _pose(69974))))  # rises without flow


def test_total_must_fit_the_held_one():
    for wrong in (69354, 70954):            # 600 L back; +1000 L in 7 min
        p = _pose(wrong)
        assert not any(_judge((400, p), (420, p), (440, p)))


# --- the whole service -----------------------------------------------------

@pytest.fixture
def world(tmp_path, monkeypatch):
    """DigitalService reading a Scene in simulated time."""
    golden = tmp_path / "reference.png"
    cv2.imwrite(str(golden), Scene().shot(0))
    boxes = [[(g.x - 3) / 640, (g.y - 4) / 480, (g.w + 6) / 640, (g.h + 8) / 480]
             for g in LAYOUT.glyphs["total_int"] + LAYOUT.glyphs["total_frac"]]
    (tmp_path / "layout.json").write_text(json.dumps(LAYOUT.dump()))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(json.dumps({
        "esp32": {"base_url": "http://unused", "min_brightness": 25}, "meter": {"type": "digital"},
        "processing": {"interval_sec": 20, "save_debug_overlays": False,
                       "corpus_dir": str(tmp_path / "corpus")},
        "digital": {"reader": "geometric", "view_sync": {"enabled": True}},
        "rois": {"digital": {"total_int_digits": boxes[:6], "total_frac_digits": boxes[6:]}},
        "postproc": {"confirm_above_lpm": 14}, "overlay": {"publish_mqtt": False},
        "alignment": {"reference_path": str(golden), "anchor_rois": ANCHORS, "auto_locate": True,
                      "min_matches": 25, "write_debug_aligned": False},
        "paths": {"state_path": str(tmp_path / "state.json"), "pose_dir": str(tmp_path / "poses"),
                  "layout_path": str(tmp_path / "layout.json")}}))
    cfg = W.load_config(str(cfg_path))
    now = {"mono": 5000.0}
    wall0 = 1_800_000_000.0 - 5000.0
    scene = Scene()

    def sleep(s):
        now["mono"] += s

    def capture(cfg, session, log, stamp, health=None):
        if w.dead:
            sleep(2)
            health.failed(OSError("no route"))
            return None
        stamp.update(t_frame=now["mono"] + 1.3, jpeg=b"x")
        img = scene.shot(now["mono"] + 1.3)
        sleep(1.5)
        health.ok()
        return img
    monkeypatch.setattr(wtm.digital, "capture_frame", capture)

    class Mqtt:
        def __init__(self):
            self.msgs, self.available = [], True

        def publish(self, topic, payload, retain=False, qos=0):
            self.msgs.append((now["mono"], topic, payload))

        def publish_state(self, topic, payload, retain=True, qos=1):
            self.publish(topic, payload)

        def set_available(self, v):
            self.available = bool(v)

        def ensure_connection(self):
            pass

    class World:
        dead = False

        def start(self, total=69.954):
            self.mqtt = Mqtt()
            self.svc = W.DigitalService(
                cfg, LOG, self.mqtt, None, {"total": total, "ts": wall0 + now["mono"] - 20},
                aligner=W.Aligner(cfg.align, LOG), clock=lambda: now["mono"],
                wall=lambda: wall0 + now["mono"], sleep=sleep)

        def run(self, minutes, until=None):
            end = now["mono"] + 60 * minutes
            while now["mono"] < end:
                sleep(self.svc.step())
                if until is not None and until():
                    return True
            return False

        def alignment(self):
            return [json.loads(p)["state"] for _, t, p in self.mqtt.msgs if t.endswith("/alignment")]

        def totals(self):
            return [(t, round(float(p) * 1000)) for t, topic, p in self.mqtt.msgs
                    if topic.endswith("/main/value")]

        def check_truth(self):
            """Nothing published was ever more than the 1 L in flight off."""
            for t, litres in self.totals():
                truth = scene.total(t)
                assert truth - 6 <= litres <= truth, (t, litres, truth)
    w = World()
    w.scene, w.now, w.cfg, w.dir = scene, now, cfg, tmp_path
    w.start()
    return w


@pytest.mark.parametrize("name", ["turn", "further, tilted"])
def test_service_recovers_from_a_moved_camera_by_itself(world, name):
    world.run(3)
    assert world.totals() and world.alignment() == ["tracking"]
    world.scene.run_water(world.now["mono"], 6.0)       # somebody showers meanwhile
    world.scene.move(**MOVES[name])
    moved_at = world.now["mono"]
    assert world.run(12, until=lambda: "moved" in world.alignment()), world.alignment()
    assert world.now["mono"] - moved_at < 8 * 60
    before = len(world.totals())
    world.run(5)
    assert len(world.totals()) - before >= 10           # reading steadily again
    world.check_truth()
    # A restart goes on from the saved position, without searching.
    world.start(total=world.svc.gate.last_l / 1000.0)
    world.run(3)
    assert world.totals() and "searching" not in world.alignment()
    world.check_truth()


def test_two_moves_and_back(world):
    world.run(2)
    for move in (MOVES["shift"], MOVES["closer"], {}):
        world.mqtt.msgs.clear()
        world.scene.move(**move)
        # The everyday alignment may absorb a small one; either way it reads again.
        assert world.run(15, until=lambda: len(world.totals()) >= 5), (move, world.alignment())
    assert len(list(Path(world.cfg.pose_dir).glob("pose-*.json"))) <= 5
    world.check_truth()


def _searches_find_nothing(world):
    """A failed search costs seconds; what the real one makes of a covered
    display is test_never_claims_a_display_it_cannot_read."""
    n = []
    world.svc.relocator.locator.find = lambda *a, **k: n.append(1)
    return n


def test_covered_display_is_reported_and_resumes_by_itself(world):
    world.run(2)
    world.scene.cover = (230, 90, 450, 240)
    _searches_find_nothing(world)
    world.run(17)
    assert world.alignment()[-1] == "lost" and not world.mqtt.available
    world.scene.cover = None
    assert world.run(6, until=lambda: world.alignment()[-1] == "tracking")
    world.check_truth()


def test_alignment_message_says_when_and_a_restart_replaces_an_old_one(world):
    world.run(2)
    world.scene.cover = (230, 90, 450, 240)
    _searches_find_nothing(world)
    world.run(8)
    assert world.alignment()[-1] == "searching"         # retained on the broker
    world.scene.cover = None
    world.start()
    world.run(2)
    assert world.alignment() == ["tracking"]
    at, _, msg = [m for m in world.mqtt.msgs if m[1].endswith("/alignment")][0]
    told = datetime.fromisoformat(json.loads(msg)["at"]).timestamp()
    assert abs(told - (1_800_000_000.0 - 5000.0 + at)) < 2


def test_dark_or_missing_photos_never_start_a_search(world):
    world.run(2)
    world.scene.light = 0.1
    world.run(12)
    world.dead = True
    world.run(12)
    assert world.alignment() == ["tracking"]


def test_poses_of_another_reference_photo_are_ignored(world, tmp_path):
    world.scene.move(**MOVES["turn"])
    assert world.run(12, until=lambda: "moved" in world.alignment())
    cv2.imwrite(str(world.dir / "reference.png"), Scene(seed=9).shot(0))
    world.start()
    assert world.svc.aligner.pose is None


def test_meter_swap_is_not_adopted(world):
    # Another meter shows another total: hold, don't guess.
    world.run(2)
    world.scene.move(**MOVES["turn"])
    world.scene.litres = 1200.0
    world.run(20)
    assert "moved" not in world.alignment() and world.svc.gate.last_l == 69954
    assert "searching" in world.alignment()


# --- what the review before the first release found ------------------------

def test_one_sighting_then_nothing_ends_in_one_report(world):
    world.run(2)
    world.scene.move(**MOVES["turn"])
    assert world.run(8, until=lambda: "checking" in world.alignment())
    world.scene.cover = (200, 60, 520, 280)
    searches = _searches_find_nothing(world)
    world.run(17)
    assert world.alignment().count("lost") == 1 and world.alignment()[-1] == "lost"
    searches.clear()
    world.run(30)
    assert len(searches) <= 32 and world.alignment()[-1] == "lost"   # no longer every cycle
    world.scene.cover = None                                    # and it still finds it
    del world.svc.relocator.locator.find
    assert world.run(6, until=lambda: "moved" in world.alignment())
    assert world.alignment()[-2:] == ["tracking", "moved"]
    world.check_truth()


def test_after_a_move_the_reader_that_proved_the_place_decides(world, monkeypatch):
    # The classic reader misreads one digit on every photo of the new place:
    # 1000 L less, long enough for a rebaseline.
    def classic(*a, crops_prefix, **k):
        cells = list("000068") if crops_prefix.startswith("total_int") else list("954")
        return "".join(cells), cells
    world.run(2)
    world.cfg.digital_reader = "shadow"
    monkeypatch.setattr(wtm.digital, "read_region_individual_digits", classic)
    world.scene.move(**MOVES["turn"])
    assert world.run(12, until=lambda: "moved" in world.alignment())
    world.run(20)
    world.scene.run_water(world.now["mono"], 6.0)
    world.run(30)
    world.check_truth()
    assert world.mqtt.available and world.alignment().count("moved") == 1
    assert world.totals()[-1][1] > 69954 + 150


def test_doubtful_readings_never_lower_the_total():
    gate = ReadingGate(last_l=69954, last_ts=0.0)
    for i in range(1, 100):
        assert gate.evaluate(69354, 30.0 * i, doubtful=True).kind == "doubtful"
    assert gate.last_l == 69954 and not gate.pending
    assert gate.evaluate(69960, 3000.0, doubtful=True).accepted


def test_filled_in_digits_do_not_confirm_a_disputed_total():
    gate = ReadingGate(last_l=69961, last_ts=0.0)
    cells = list("0000") + ["", ""] + list("961")
    assert gate.resolve(list("00006") + [""] + list("961"), 20.0) == 69961
    assert gate.evaluate(69861, 40.0, doubtful=True).kind == "doubtful"
    assert gate.resolve(list("00006") + [""] + list("961"), 60.0) is None
    assert not gate.evaluate(69961, 80.0, resolved=True).accepted
    assert gate.evaluate(69961, 100.0).accepted and gate.resolve(cells, 120.0) == 69961


def _relocator(tmp_path, find, H=np.eye(3)):
    """A Relocator with a scripted search and simulated time."""
    class Aligner:
        pose = last_H = None
        elsewhere = False

        def track(self, frame, H, window):
            self.pose = H
            return True

    class Loc:
        window, center = (0, 0, 1, 1), np.array([300.0, 150.0, 1.0])
        calls = 0

        def find(self, *a, **k):
            self.calls += 1
            return find()
    golden = tmp_path / "golden.jpg"
    cv2.imwrite(str(golden), np.zeros((8, 8, 3), np.uint8))
    now, told = [0.0], []
    r = Relocator(Loc(), Aligner(), LAYOUT, str(tmp_path / "poses"), str(golden), LOG,
                  clock=lambda: now[0], on_change=lambda s, d: told.append((s, d)))
    r.now, r.heard = now, told

    def cycle(reason, dt=20.0, decision=None, H=H, geo=None):
        now[0] += dt
        return r.after_cycle({"reason": reason, "raw_frame": np.zeros((480, 640, 3), np.uint8),
                              "ts": now[0], "aligned_ok": reason != "align_failed", "H": H,
                              "geo": None if geo is None else {"total": geo}},
                             ReadingGate(last_l=69954, last_ts=now[0] - 20), decision)
    r.cycle = cycle
    return r


def test_the_right_place_is_not_adopted_again_and_again(tmp_path):
    # The boxes are right, but a digit stays unreadable (a speck, a reflection).
    r = _relocator(tmp_path, lambda: _pose(69954))
    for _ in range(3 * 180):
        r.cycle("parse_failed")
    assert [s for s, _ in r.heard] == ["searching", "lost"] and "in its place" in r.heard[-1][1]
    assert r.locator.calls <= 5 and r.known()[0].tolist() == np.eye(3).tolist()
    assert not (tmp_path / "poses").exists() and not r.eager
    r.cycle("ok")
    assert r.heard[-1][0] == "tracking"


def test_a_move_during_the_pause_is_searched_at_once(tmp_path):
    where = [np.eye(3)]
    r = _relocator(tmp_path, lambda: _pose(69954, where[0]))
    r.cycle("ok")
    for _ in range(60):
        r.cycle("parse_failed")
    assert r.heard[-1][0] == "lost" and r.next_try > r.now[0] + 600
    where[0] = np.array([[1, 0, 40.0], [0, 1, 0], [0, 0, 1]])
    for _ in range(6):
        r.cycle("align_failed")
    r.cycle("ok", H=where[0])
    assert [s for s, _ in r.heard][-2:] == ["tracking", "moved"]


@pytest.mark.parametrize("trouble", ["nothing to follow", "jumps about", "alignment keeps failing"])
def test_found_but_never_read_is_reported_once(tmp_path, trouble):
    n = []

    def find():
        n.append(1)
        dx = 20.0 * (len(n) % 3) if trouble == "jumps about" else 30.0
        return _pose(69954, np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]]))
    r = _relocator(tmp_path, find)
    if trouble == "nothing to follow":
        r.aligner.track = lambda *a: False
    for _ in range(180):
        r.cycle("align_failed")
    said = [s for s, _ in r.heard]
    assert said.count("lost") == 1 and said[-1] == "lost" and said.index("lost") <= 30


def test_only_an_accepted_reading_ends_lost(tmp_path):
    r = _relocator(tmp_path, lambda: None)
    for _ in range(60):
        r.cycle("align_failed")
    for _ in range(5):
        r.cycle("implausible", decision=GateDecision(False, "backward", None))
    assert r.heard[-1][0] == "lost" and not r.active
    r.cycle("ok", decision=GateDecision(True, "rebaseline", 69950))
    assert r.heard[-1][0] == "tracking"


def test_back_before_a_reading_confirmed_the_new_place_is_no_news(tmp_path):
    where = [np.array([[1, 0, 80.0], [0, 1, 0], [0, 0, 1]])]
    r = _relocator(tmp_path, lambda: _pose(69954, where[0]))
    r.cycle("ok")
    for _ in range(5):
        r.cycle("align_failed")
    assert r.aligner.elsewhere
    where[0] = np.eye(3)
    for _ in range(6):
        r.cycle("align_failed")
    r.cycle("ok")
    assert "moved" not in [s for s, _ in r.heard] and not r.aligner.elsewhere


def test_a_search_somebody_asked_for_ends_although_digits_are_readable(tmp_path):
    H = np.array([[1, 0, 5.0], [0, 1, 0], [0, 0, 1]])
    r = _relocator(tmp_path, lambda: _pose(69954, H))
    r.cycle("ok")
    r.request()
    for _ in range(6):
        r.cycle("ok")
    assert r.aligner.pose is not None and r.requested is None and not r.active
    r = _relocator(tmp_path, lambda: None)          # and one that finds nothing stops
    r.cycle("ok")
    r.request()
    for _ in range(30):
        r.cycle("ok")
    assert 3 <= r.locator.calls <= 10 and r.heard[-1][0] == "tracking"


def test_total_the_gate_refuses_is_no_proof_of_the_place(tmp_path):
    r = _relocator(tmp_path, lambda: None)
    for _ in range(50):
        r.cycle("ok", decision=GateDecision(False, "unresolved", None))
    assert [s for s, _ in r.heard] == ["searching", "lost"]


def test_a_display_that_cannot_follow_the_held_total_is_reported(tmp_path):
    r = _relocator(tmp_path, lambda: _pose(1200))
    for _ in range(100):
        r.cycle("align_failed")
    assert [s for s, _ in r.heard] == ["searching", "lost"]
    assert "1.200" in r.heard[-1][1] and r.locator.calls < 50


def test_moved_is_said_after_a_reading_and_not_for_the_same_place(tmp_path):
    H = np.array([[1, 0, 30.0], [0, 1, 0], [0, 0, 1]])
    r = _relocator(tmp_path, lambda: _pose(69954, H))
    r.cycle("ok")
    for _ in range(6):
        r.cycle("align_failed")
    assert r.aligner.pose is not None and "moved" not in [s for s, _ in r.heard]
    r.cycle("ok", H=H)
    assert [s for s, _ in r.heard][-2:] == ["tracking", "moved"] and "moved 30 px" in r.heard[-1][1]
    for _ in range(6):                      # other light: the same place, seen anew
        r.cycle("align_failed")
    r.cycle("ok", H=H)
    assert [s for s, _ in r.heard].count("moved") == 1
    assert len(list((tmp_path / "poses").glob("*.json"))) == 1


def test_boxes_off_the_digits_are_corrected_though_nine_digits_are_read(tmp_path):
    H = np.array([[1, 0, 10.0], [0, 1, 0], [0, 0, 1]])
    r = _relocator(tmp_path, lambda: _pose(69954, H))
    for _ in range(10):
        r.cycle("ok", geo="000069954")
    assert r.locator.calls == 0
    for _ in range(25):
        r.cycle("ok", geo="00_______")
    assert r.aligner.pose is not None
    r.cycle("ok", H=H, geo="000069954")
    assert "lost" not in [s for s, _ in r.heard] and r.heard[-1][0] == "moved"


def test_held_total_a_few_litres_too_high_does_not_block_a_place():
    assert _judge((400, _pose(69950)), (420, _pose(69950)), (440, _pose(69950)),
                  (461, _pose(69950))) == [False, False, False, True]
    assert not any(_judge(*((400 + 20 * i, _pose(69800)) for i in range(200))))


def test_trouble_in_self_alignment_costs_no_reading(world):
    (world.dir / "poses").mkdir()
    for i, bad in enumerate(("null", '{"golden": 1}', "[", '{"golden": "%s", "H": {}, "frame": "x"}')):
        name = world.dir / "poses" / f"pose-{i}.json"
        name.write_text(bad % world.svc.relocator.golden_id if "%s" in bad else bad)
    world.start()
    world.svc.relocator.known()
    world.svc.relocator.after_cycle = lambda *a: 1 / 0
    world.run(10)
    assert len(world.totals()) > 20 and world.svc.relocator is None and world.svc.errors == 0


def test_alignment_message_waits_for_the_broker():
    sent = []

    class Client:
        def publish(self, t, p, retain=False, qos=0):
            sent.append((t, p, retain))
    m = W.MqttClient.__new__(W.MqttClient)
    m.client, m.connected, m._latest = Client(), False, {}
    m.publish_state("x/alignment", "tracking")
    assert sent == []
    m.connected = True
    m.resend()
    m.publish_state("x/alignment", "tracking")
    assert sent == [("x/alignment", "tracking", True)]
