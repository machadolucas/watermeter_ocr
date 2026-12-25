"""Notice that the camera moved, find the display again, prove it, remember it.

`Relocator.after_cycle` sees every finished cycle. When photos arrive but can't
be read, it searches (`Locator.find`), at most once per cycle. A found pose is
adopted only after `PoseJudge` has seen it hold on several photos: found anew
each time, in the same place, over more than one rotation of the display, with
totals that fit each other, the meter's flow line and the held total. Until
then nothing changes and the total is held.

The golden reference photo and the layout are never touched, so errors can't
add up over several moves. The last poses are kept in `pose_dir`.

`on_change(state, detail)` hears "tracking", "searching", "checking", "moved"
(only after a reading was accepted at the new place) and "lost" (no reading for
15 min, with the reason; said once, until a reading ends it).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

from .locate import Locator, Pose, pose_distance
from .util import save_json

UNREADABLE = ("align_failed", "wrong_view", "parse_failed", "unstable")
NO_PHOTO = ("no_frame", "dark_frame")


class PoseJudge:
    """Collects independent sightings of the display and decides on them."""

    COUNT = 3               # sightings needed
    SPAN_SEC = 40.0         # over at least two 20 s rotations of the LCD
    GAP_SEC = 15.0
    TTL_SEC = 900.0
    SAME_PLACE_PX = 4.0
    MAX_BELOW_L = 100

    def __init__(self, layout):
        self.layout = layout
        self.seen = []      # [(ts, Pose, litres)]

    def add(self, pose: Pose, ts, gate):
        """Returns the pose to adopt, or None. Sightings that contradict the
        earlier ones start the collection again."""
        litres = pose.litres
        need = self._need(litres, ts, gate)
        if need is None:
            self.seen = []
            return None
        if self.seen:
            last_ts, last_pose, last_l = self.seen[-1]
            if ts - last_ts < self.GAP_SEC:
                return None
            room = gate._bound(gate.max_flow_lpm, ts - last_ts)
            same = pose_distance(pose.H, last_pose.H, self.layout) <= self.SAME_PLACE_PX
            if (ts - last_ts > self.TTL_SEC or not same or not 0 <= litres - last_l <= room
                    or not self._fits_flow(litres - last_l, ts - last_ts, last_pose, pose)):
                self.seen = []
        self.seen.append((ts, pose, litres))
        if len(self.seen) >= need[0] and ts - self.seen[0][0] >= need[1]:
            return max((p for _, p, _ in self.seen), key=lambda p: p.score)
        return None

    def _need(self, litres, ts, gate):
        """(sightings, seconds) that prove this total, None if it can't be true."""
        if gate.last_l is None or gate.last_ts is None:
            return self.COUNT, self.SPAN_SEC
        step = litres - gate.last_l
        if step > gate._bound(gate.max_flow_lpm, ts - gate.last_ts) or step < -self.MAX_BELOW_L:
            return None
        if step >= -gate.slack_l:
            return self.COUNT, self.SPAN_SEC
        # The held total can be a few litres too high after a misread. The gate
        # would correct it from enough readings; ask the same proof of a place.
        count, span = gate._rebaseline_need(-step)
        return max(self.COUNT, count), max(self.SPAN_SEC, span)

    @staticmethod
    def _fits_flow(step, dt, a, b):
        """No flow on both photos of a short interval means (almost) no litres."""
        if a.flow_m3h is None or b.flow_m3h is None or dt > 90.0:
            return True
        if a.flow_m3h == 0.0 and b.flow_m3h == 0.0:
            return step <= 3
        return True


class Relocator:
    ALIGN_FAILS = 3             # cycles in a row
    UNREAD_SEC = 300.0          # photos arrive, none readable
    REPORT_SEC = 900.0          # say so when still nothing is read
    SIGHTING_SEC = 150.0        # an unfinished proof ends when nothing follows
    RIGHT_PLACE_PX = 2.0        # everyday alignment and search agree; the readers' own reach
    RIGHT_PLACE_PAUSE = 3600.0
    REQUEST_SEC = 180.0         # a search somebody asked for goes on although digits are readable
    ELSEWHERE_PX = 15.0         # further than this from the reference is another view
    BLANKS = 4                  # digits the geometric reader misses when the boxes are off
    KEEP = 5

    def __init__(self, locator: Locator, aligner, layout, pose_dir, golden_path, log,
                 clock=time.monotonic, on_change=None):
        self.locator, self.aligner, self.layout = locator, aligner, layout
        self.dir, self.log, self.clock = os.path.expanduser(pose_dir), log, clock
        self.on_change = on_change
        with open(os.path.expanduser(golden_path), "rb") as f:
            self.golden_id = hashlib.sha256(f.read()).hexdigest()[:16]
        self.judge = PoseJudge(layout)
        self.state = "tracking"     # tracking | searching | checking | lost
        self.detail = ""
        self.told = None            # last state passed to on_change
        self.news = None            # "moved ..." until a reading confirms it
        self.place = None           # reference px -> photo px at the last good reading
        self.fails = 0
        self.bad_since = None       # unreadable, or readable with the boxes off
        self.unread_since = None    # no reading at all
        self.sighted = None
        self.requested = None       # when somebody asked for a search
        self.paused_at = None       # place whose digits a new position can't make readable
        self.started = None
        self.attempts = 0
        self.next_try = 0.0
        self.shifts = []
        self.shift_base = None
        self.restore()

    # -- memory -------------------------------------------------------------

    UNUSABLE = (OSError, ValueError, KeyError, TypeError, AttributeError)

    def _files(self):
        if not os.path.isdir(self.dir) or not os.access(self.dir, os.R_OK | os.X_OK):
            return []
        return sorted(f for f in os.listdir(self.dir) if f.startswith("pose-") and f.endswith(".json"))

    def _load(self, name):
        with open(os.path.join(self.dir, name)) as f:
            raw = json.load(f)
        if raw.get("golden") != self.golden_id:
            return None         # belongs to another reference photo
        H = np.array(raw["H"], np.float64)
        return (H, os.path.join(self.dir, raw["frame"])) if H.shape == (3, 3) else None

    def known(self):
        """Homographies of the saved poses, newest first, then the reference."""
        out = []
        for name in reversed(self._files()):
            try:
                p = self._load(name)
            except self.UNUSABLE:
                continue
            if p is not None:
                out.append(p[0])
        return out + [np.eye(3)]

    def restore(self):
        """After a restart: go on with the newest saved pose."""
        for name in reversed(self._files()):
            try:
                p = self._load(name)
                frame = cv2.imread(p[1]) if p else None
            except self.UNUSABLE as e:
                self.log.warning("Pose %s is unusable: %s", name, e)
                continue
            if frame is not None and self._track(frame, p[0]):
                self.log.info("Camera position restored from %s", name)
                return True
        return False

    def _track(self, frame, H):
        if not self.aligner.track(frame, H, self.locator.window):
            return False
        # The classic reader was tuned at the old place, so elsewhere the
        # geometric one decides (wtm/digital.py).
        self.aligner.elsewhere = pose_distance(H, np.eye(3), self.layout) > self.ELSEWHERE_PX
        return True

    def save(self, frame, pose):
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        # One entry per place: the memory is for the places before this one.
        old = [n for n in self._files() if self._is_at(n, pose)]
        stem = "pose-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        cv2.imwrite(os.path.join(self.dir, stem + ".jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        save_json(os.path.join(self.dir, stem + ".json"), {
            "golden": self.golden_id, "frame": stem + ".jpg", "H": np.asarray(pose.H).tolist(),
            "read": pose.text, "margin": round(pose.margin, 2)})
        for name in old + [n for n in self._files() if n not in old][:-self.KEEP]:
            for ext in (".json", ".jpg"):
                try:
                    os.unlink(os.path.join(self.dir, name[:-5] + ext))
                except FileNotFoundError:
                    pass

    def _is_at(self, name, pose):
        try:
            p = self._load(name)
        except self.UNUSABLE:
            return False
        return p is not None and pose_distance(p[0], pose.H, self.layout) <= PoseJudge.SAME_PLACE_PX

    # -- decisions ----------------------------------------------------------

    @property
    def active(self):
        return self.state != "tracking"

    @property
    def eager(self):
        """Searching, and the next photo is worth taking soon."""
        return self.active and self.next_try <= self.clock()

    def _set(self, state, detail=""):
        self.state, self.detail = state, detail
        # Compared with what was told, not with the state before: after a restart
        # the first reading replaces whatever the last process left on the topic.
        # "lost" stands until a reading ends it; one push is enough.
        if state == self.told or (self.told == "lost" and state in ("searching", "checking")):
            return
        self.told = state
        if self.on_change is not None:
            self.on_change(state, detail)

    def _start_over(self):
        self.fails, self.bad_since, self.started = 0, None, None
        self.attempts, self.next_try = 0, 0.0
        self.judge.seen, self.paused_at, self.requested = [], None, None

    def _calm(self, accepted=True):
        self._start_over()
        if self.told == "lost" and not accepted:
            self.state = "tracking"     # digits, but no reading yet: still nothing to say
        else:
            self._set("tracking")

    def _triggered(self, now):
        return (self.active or self.requested is not None or self.fails >= self.ALIGN_FAILS
                or (self.bad_since is not None and now - self.bad_since >= self.UNREAD_SEC))

    def request(self):
        """Search now, whatever the readings say (button in Home Assistant)."""
        self.requested = self.clock()
        self.started = self.started or self.requested
        self.next_try = 0.0
        self._set("searching", "asked for")

    def _boxes_off(self, result):
        """A small bump the everyday alignment absorbs badly can leave the boxes
        10 px off. The classic reader then still returns nine digits, some of
        them wrong; the geometric one sees that most aren't where they belong."""
        geo = result.get("geo")
        return geo is not None and geo["total"].count("_") >= self.BLANKS

    def after_cycle(self, result, gate, decision=None):
        """Call once per finished cycle with the gate's decision, if there was
        one. Returns the pose found on this cycle's photo, if any (it tells the
        caller the display showed numbers)."""
        now, reason = self.clock(), result.get("reason")
        refused = decision is not None and decision.kind in ("unresolved", "doubtful")
        readable = reason in ("ok", "implausible") and not refused
        off = readable and self._boxes_off(result)
        if readable:
            self.unread_since = None
            if not off:                         # the place is right
                self.place = result.get("H")
                self._note_shift()
                if self.requested is None or now - self.requested > self.REQUEST_SEC:
                    if self.active and self.news is None:
                        self.log.warning("The display is readable again without a new position")
                    accepted = decision is None or decision.accepted
                    self._calm(accepted)
                    if self.news is not None and accepted:
                        news, self.news = self.news, None
                        if self.on_change is not None:
                            self.on_change("moved", news)
                    return None
        if reason in NO_PHOTO or result.get("raw_frame") is None:
            self.bad_since = None               # nothing to look at says nothing about the place
            if not self.active:
                self.unread_since = None
            return None
        if off or refused or reason in UNREADABLE:
            self.fails = self.fails + 1 if reason == "align_failed" else 0
            self.bad_since = now if self.bad_since is None else self.bad_since
            if not off and self.unread_since is None:
                self.unread_since = now
        if self.paused_at is not None and (self.fails >= self.ALIGN_FAILS or self._left(result)):
            self.paused_at, self.next_try = None, 0.0       # the camera moved after all
        if not self._triggered(now) or now < self.next_try:
            return None
        if self.started is None:
            why = "digits out of place" if off else decision.kind if refused else reason
            self.started = now if self.bad_since is None else self.bad_since
            self.log.warning("The display can't be read (%s); looking for it", why)
            self._set("searching", why)
        return self._search(result, gate, now)

    def _left(self, result):
        here = result.get("H") if result.get("aligned_ok") else None
        return here is not None and pose_distance(here, self.paused_at, self.layout) > PoseJudge.SAME_PLACE_PX

    def _search(self, result, gate, now):
        self.attempts += 1
        t0 = time.monotonic()
        pose = self.locator.find(result["raw_frame"], hints=self.known(),
                                 everywhere=self.attempts % 3 == 0)
        took = time.monotonic() - t0
        found = pose is not None and pose.good
        self.log.info("Search %d: %s (%.1f s)", self.attempts,
                      f"{pose.text} margin={pose.margin:.2f} residual={pose.residual:.1f}"
                      if pose is not None else "no display", took)
        if not found:
            if self.judge.seen and now - self.sighted < self.SIGHTING_SEC:
                return None     # e.g. a diagnostic view between two sightings
            self.judge.seen = []
            self._back_off(now, "the display isn't in the picture" if pose is None or not pose.text.strip("_")
                           else f"only {pose.text} is readable (glare or blur?)")
            return None
        here = result.get("H") if result.get("aligned_ok") else None
        if here is not None and pose_distance(pose.H, here, self.layout) <= self.RIGHT_PLACE_PX:
            # Everyday alignment had it right, so a new position can't help.
            self.judge.seen, self.requested = [], None
            self._back_off(now, "the display is in its place, but its digits can't be read",
                           self.RIGHT_PLACE_PAUSE)
            self.paused_at = here
            return pose
        verdict = self.judge.add(pose, result.get("ts") or time.time(), gate)
        if verdict is not None:
            self._adopt(result["raw_frame"], pose, now)
        elif self.judge.seen:
            self.sighted = now
            self.next_try = 0.0
            self._set("checking", f"{len(self.judge.seen)} photos agree")
            if self._overdue(now):
                self._set("lost", "the display is found, but its place keeps changing")
        else:
            self._back_off(now, f"the display shows {pose.litres / 1000:.3f} m³, which can't follow "
                                f"the held {gate.last_l / 1000:.3f} m³")
        return pose

    def _overdue(self, now):
        return self.unread_since is not None and now - self.unread_since >= self.REPORT_SEC

    def _back_off(self, now, why, pause=None):
        """Nothing gained from this search: when is the next one, and has it
        been long enough to tell somebody?"""
        waited = now - self.started
        # A search costs up to 5 s of CPU: every cycle at first (somebody is
        # probably still holding the camera), then less and less often.
        self.next_try = now + (pause if pause is not None else 0.0 if waited < 180 else
                               60.0 if waited < 3600 else 300.0)
        if self.unread_since is None:
            self._set("tracking")       # readings go on; there is nothing to report
        elif self._overdue(now):
            self._set("lost", why)
        else:
            if pause is not None:       # be back in time to report
                self.next_try = min(self.next_try, self.unread_since + self.REPORT_SEC)
            self._set("searching", why)

    def _adopt(self, frame, pose, now):
        before = self.place if self.place is not None else \
            self.aligner.pose if self.aligner.pose is not None else np.eye(3)
        moved = pose_distance(pose.H, before, self.layout)
        if not self._track(frame, pose.H):
            self.judge.seen = []
            self._back_off(now, "the display is found, but nothing fixed around it to follow")
            return
        try:
            self.save(frame, pose)
        except OSError as e:
            self.log.warning("New camera position not saved: %s", e)
        detail = f"moved {moved:.0f} px, found after {now - self.started:.0f} s"
        self.log.warning("New camera position adopted: %s, %s", pose.text, detail)
        # The same place seen anew (other light, say) is no news, nor is being
        # back at the last place that gave a reading.
        self.news = (detail if moved > PoseJudge.SAME_PLACE_PX else
                     None if self.place is not None else self.news)
        self.shifts, self.shift_base = [], None
        self._start_over()
        self.state = "tracking"         # told once a reading confirms it

    def _note_shift(self):
        """Log a small bump the everyday alignment absorbs."""
        if self.aligner.last_H is None:
            return
        at = self.aligner.last_H @ self.locator.center
        self.shifts = (self.shifts + [at[:2] / at[2]])[-9:]
        if len(self.shifts) < 9:
            return
        here = np.median(np.array(self.shifts), axis=0)
        if self.shift_base is None:
            self.shift_base = here
        elif np.hypot(*(here - self.shift_base)) > 2.0:
            self.log.warning("The camera was bumped: the display moved %.1f px in the picture",
                             np.hypot(*(here - self.shift_base)))
            self.shift_base = here
