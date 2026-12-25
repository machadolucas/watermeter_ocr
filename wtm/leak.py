"""Leak signals from the meter: water that never pauses, and pipe bursts.

Everything is based on WHEN THE TOTAL LAST CHANGED, never on the flow rate: a
leak below 0.5 L/min ticks once in minutes, and its rate reads 0 most of the
time. A rule says "no pause of P minutes for D": the run of water use has never
been interrupted by P minutes without a litre, and has lasted D.

Only observed time counts. When readings are missing (camera moved, network
down) the clocks stand still: the gap is neither a pause nor use. The state is
saved, so a deploy or a reboot doesn't start a 24 h rule again.

A burst is judged on the speed between two readings at least 2 minutes apart,
over the time that really passed, and only when at least two readings in
between rose: one misread is a single step, however large.

Limits are from 50 days of this house (2026-11-04 .. 12-24); the highest value
seen without a leak is in the comment.
"""
from __future__ import annotations

import json
import os

from .util import read_json, save_json

# name -> (pause in min, duration in min)
RULES = {
    "tap": (3, 45),             # tap or hose left on; longest real use 27 min
    "toilet": (15, 6 * 60),     # running toilet; longest 3.4 h
    "slow": (60, 24 * 60),      # any steady loss from about 1 L/h; longest 16 h
}
BURST_LPM, BURST_SEC = 20.0, 120.0      # highest 2 min average 13.6 L/min
MAX_GAP_SEC = 180.0                     # longer without a reading = not observed


class LeakWatch:
    def __init__(self, path=None, log=None, rules=None):
        self.path, self.log = path, log
        self.rules = dict(rules or RULES)
        self.obs = 0.0              # observed seconds since the beginning
        self.last_ts = None         # wall time of the last reading
        self.last_l = None
        self.tick_obs = None        # observed time of the last litre
        self.runs = {k: None for k in self.rules}       # observed time the run began
        self.ticks = []             # [(ts, litres added)] for the last hour
        self.readings = []          # [(ts, litres)] back to one at least BURST_SEC old
        self.active = {k: False for k in (*self.rules, "burst")}
        self.snoozed = {}           # rule -> True until its run ends
        self._saved_at = None
        if path:
            self._load()

    # -- memory -------------------------------------------------------------

    def _load(self):
        raw = read_json(self.path, None)
        if not isinstance(raw, dict) or raw.get("version") != 1:
            return
        try:
            self.obs = float(raw["obs"])
            self.last_ts = None if raw["last_ts"] is None else float(raw["last_ts"])
            self.last_l = None if raw["last_l"] is None else int(raw["last_l"])
            self.tick_obs = None if raw["tick_obs"] is None else float(raw["tick_obs"])
            self.runs.update({k: v for k, v in raw["runs"].items() if k in self.rules})
            self.ticks = [(float(t), int(n)) for t, n in raw["ticks"]]
            self.readings = [(float(t), int(n)) for t, n in raw.get("readings", [])]
            # So that a restart during a leak doesn't say it ended.
            self.active.update({k: v is True for k, v in raw.get("active", {}).items()
                                if k in self.active})
        except (KeyError, TypeError, ValueError) as e:
            if self.log is not None:
                self.log.warning("%s ignored: %s", self.path, e)

    def save(self, now, every_sec=300.0):
        if not self.path or (self._saved_at is not None and 0 <= now - self._saved_at < every_sec):
            return
        self._saved_at = now
        try:
            save_json(self.path, {"version": 1, "obs": self.obs, "last_ts": self.last_ts,
                                  "last_l": self.last_l, "tick_obs": self.tick_obs,
                                  "runs": self.runs, "ticks": self.ticks,
                                  "readings": self.readings, "active": self.active})
        except OSError as e:
            if self.log is not None:
                self.log.warning("Saving %s failed: %s", self.path, e)

    # -- readings -----------------------------------------------------------

    def reading(self, litres, ts, corrected=False, burst=False):
        """An accepted total. `corrected` marks a re-baseline or a new meter:
        the step is not water. `burst` is the gate's own burst detection.
        Returns {rule: bool} of what changed."""
        dt = 0.0 if self.last_ts is None else ts - self.last_ts
        step = 0 if self.last_l is None or corrected else litres - self.last_l
        if 0 < dt <= MAX_GAP_SEC:
            self.obs += dt
        if corrected and self.last_l is not None and litres < self.last_l:
            self._take_back(self.last_l - litres)
        self.last_ts, self.last_l = ts, litres
        for name, (pause, _) in self.rules.items():
            if self.tick_obs is None or self.obs - self.tick_obs >= pause * 60:
                self.runs[name] = None
                self.snoozed.pop(name, None)
        if step > 0:
            for name in self.rules:
                if self.runs[name] is None:
                    self.runs[name] = self.obs
            self.tick_obs = self.obs
            # Litres that ran while nobody looked have no known speed.
            if dt <= MAX_GAP_SEC:
                self.ticks.append((ts, step))
        self.ticks = [(t, n) for t, n in self.ticks if 0 <= ts - t < 3600.0]
        now_active = {name: self.runs[name] is not None
                      and self.obs - self.runs[name] >= duration * 60
                      for name, (_, duration) in self.rules.items()}
        if corrected:
            self.readings = []
        fast = self._is_fast(litres, ts)
        # A burst stays on until the water has rested for a minute.
        resting = self.tick_obs is None or self.obs - self.tick_obs >= 60.0
        now_active["burst"] = burst or fast or (self.active["burst"] and not resting and not corrected)
        changed = {k: v for k, v in now_active.items() if v != self.active[k]}
        self.active = now_active
        self.save(ts, every_sec=0.0 if changed else 300.0)
        return changed

    def _is_fast(self, litres, ts):
        r = [x for x in self.readings if x[0] < ts] + [(ts, litres)]
        # At least three, or a camera that fails often would hide the second rise.
        while len(r) > 3 and ts - r[1][0] >= BURST_SEC:
            r.pop(0)
        self.readings = r
        # A litre of ordinary use next to a misread is no second rise.
        fast = [b[1] - a[1] >= BURST_LPM / 2.0 * (b[0] - a[0]) / 60.0 and b[1] > a[1]
                for a, b in zip(r, r[1:])]
        return any(ts - t >= BURST_SEC and litres - n >= BURST_LPM * (ts - t) / 60.0
                   and sum(fast[i:]) >= 2 for i, (t, n) in enumerate(r))

    def _take_back(self, litres):
        """A misread was corrected: its litres never ran."""
        while litres > 0 and self.ticks:
            t, n = self.ticks.pop()
            if n > litres:
                self.ticks.append((t, n - litres))
            litres -= n

    def steps_in(self, seconds, now=None):
        """How many readings rose. One misread is one step, and a litre or two
        of background loss can join it: ask for four before closing a valve."""
        now = self.last_ts if now is None else now
        return sum(1 for t, _ in self.ticks if now is not None and now - t < seconds)

    def litres_in(self, seconds, now=None):
        now = self.last_ts if now is None else now
        return sum(n for t, n in self.ticks if now is not None and now - t < seconds)

    def pause_min(self):
        """Observed minutes since the last litre, or None."""
        return None if self.tick_obs is None else (self.obs - self.tick_obs) / 60.0

    def shift_time(self, delta):
        """The wall clock jumped; keep the last hour's litres where they were."""
        self.last_ts = None if self.last_ts is None else self.last_ts + delta
        self.ticks = [(t + delta, n) for t, n in self.ticks]
        self.readings = [(t + delta, n) for t, n in self.readings]

    def reset(self):
        """New meter: forget everything."""
        path, log, rules = self.path, self.log, self.rules
        if path and os.path.exists(path):
            os.unlink(path)
        self.__init__(None, log, rules)
        self.path = path

    def as_dict(self):
        return {**{k: "ON" if v else "OFF" for k, v in self.active.items()},
                "litres_15min": self.litres_in(900.0), "litres_60min": self.litres_in(3600.0),
                "steps_15min": self.steps_in(900.0), "steps_60min": self.steps_in(3600.0)}

    def as_json(self):
        return json.dumps(self.as_dict())
