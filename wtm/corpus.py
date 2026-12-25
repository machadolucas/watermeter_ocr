"""Evidence: saved frames and hourly counters."""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime


class FrameCorpus:
    """Capped folder of raw camera frames that explain a failure.

    Every event worth explaining later (unreadable cell, rejected or corrected
    reading, photos that disagree) keeps its JPEG plus a JSON sidecar with the
    digits, the reason and the total held at the time. A few good frames are
    kept too (one per tenths digit a week, one an hour while water runs), so
    the folder can score a classifier with tools/replay.py. Never raises: a
    full disk must not cost a reading.
    """

    def __init__(self, directory, max_frames=300, log=None):
        self.dir = os.path.expanduser(directory) if directory else ""
        self.max_frames = int(max_frames)
        self.log = log
        self._last = {}     # throttle key -> wall time

    @property
    def enabled(self):
        return bool(self.dir) and self.max_frames > 0

    def save(self, jpeg, reason, ts=None, key=None, every_sec=0.0, **meta):
        """Store one frame. `key` + `every_sec` throttle repeats of one event."""
        if not self.enabled or not jpeg:
            return None
        ts = time.time() if ts is None else ts
        key = key or reason
        if key not in self._last and every_sec > 0:
            self._last[key] = self._newest(reason, ts)      # a restart must not reset it
        last = self._last.get(key)
        if last is not None and 0 <= ts - last < every_sec:
            return None
        try:
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            stem = (datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S")
                    + f"-{int(ts * 1000) % 1000:03d}_{re.sub(r'[^a-z0-9_]+', '_', reason.lower())}")
            path = os.path.join(self.dir, stem + ".jpg")
            with open(path, "wb") as f:
                f.write(jpeg)
            with open(os.path.join(self.dir, stem + ".json"), "w") as f:
                json.dump({"ts": ts, "reason": reason, **meta}, f)
            self._last[key] = ts
            self._prune()
            return path
        except (OSError, TypeError, ValueError) as e:
            if self.log is not None:
                self.log.warning("Corpus frame not saved: %s", e)
            return None

    def _newest(self, reason, now):
        """Time of the newest stored frame with this reason, or None."""
        tail = "_" + re.sub(r"[^a-z0-9_]+", "_", reason.lower()) + ".jpg"
        try:
            times = [os.path.getmtime(os.path.join(self.dir, n)) for n in os.listdir(self.dir)
                     if n.endswith(tail) and n[19:] == tail]
        except OSError:
            return None
        return max((t for t in times if t <= now), default=None)

    def save_good(self, jpeg, litres, ts, cells, flowing):
        tenths = litres // 100 % 10
        meta = {"digits": cells, "accepted_l": litres}
        if self.save(jpeg, f"good_{tenths}", ts, every_sec=7 * 86400.0, **meta) is None and flowing:
            self.save(jpeg, "good_flowing", ts, every_sec=3600.0, **meta)

    def _prune(self):
        frames = sorted(n for n in os.listdir(self.dir) if n.endswith(".jpg"))
        for name in frames[:max(0, len(frames) - self.max_frames)]:
            for ext in (".jpg", ".json"):
                try:
                    os.unlink(os.path.join(self.dir, name[:-4] + ext))
                except FileNotFoundError:
                    pass


class ReadingStats:
    """Hourly counters of reading quality, one INFO line an hour."""

    KEYS = ("cycles", "ok", "parse_failed", "wrong_view", "align_failed", "dark_frame",
            "no_frame", "implausible", "resolved", "verified", "disagreed",
            "readers_agree", "readers_differ", "only_classic", "only_geometric")

    def __init__(self):
        self.counts = dict.fromkeys(self.KEYS, 0)
        self.blank_cells = {}
        self.since = None
        self.margins = {}       # cell number -> lowest margin this hour (geometric reader)
        self.last_margins = {}  # the finished hour, for diagnostics

    def margin(self, cells):
        for i, c in enumerate(cells):
            self.margins[i + 1] = min(self.margins.get(i + 1, 9.0), c.margin)

    def add(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def blanks(self, cells):
        for i, c in enumerate(cells):
            if not c:
                self.blank_cells[i + 1] = self.blank_cells.get(i + 1, 0) + 1

    def summary(self, now, log):
        if self.since is None:
            self.since = now
        if now - self.since < 3600.0:
            return
        log.info("Reading hourly %s blank_cells=%s",
                 " ".join(f"{k}={v}" for k, v in self.counts.items()),
                 ",".join(f"{c}:{n}" for c, n in sorted(self.blank_cells.items())) or "none")
        if self.margins:
            log.info("Geometric reader hourly lowest margins %s",
                     " ".join(f"{c}:{m:.2f}" for c, m in sorted(self.margins.items())))
        self.counts = dict.fromkeys(self.KEYS, 0)
        self.blank_cells = {}
        self.last_margins, self.margins = self.margins, {}
        self.since = now
