"""When does the LCD show the numbers? Learns the display's rotation."""
from __future__ import annotations

import math

import numpy as np


class ViewPhase:
    """Feasible numeric-window origins on a circular grid (monotonic seconds).

    Ordered view dwells start with numeric. Unknown diagnostic identities use
    the whole nonnumeric interval. Cell masks are learned ONLY from a separate
    numeric/not-numeric model, so an inferred identity cannot reinforce itself.
    The default drift is 1.5 * (20.004 - 20) / 20 = 0.0003 s/s. Edge jitter
    belongs in observation slack, not in an allowance compounded every frame.
    """

    def __init__(self, period_sec=20.0, numeric_dwell_sec=11.0, margin_sec=1.0,
                 resolution_sec=0.1, base_blur_sec=0.0, drift_per_sec=0.0003,
                 capture_lead_sec=1.5, view_dwells_sec=None,
                 drift_decay_observations=180, observation_slack_sec=0.25):
        self.period = float(period_sec)
        self.dwell = float(numeric_dwell_sec)
        self.margin = float(margin_sec)
        self.res = float(resolution_sec)
        self.base_blur = float(base_blur_sec)
        self.default_drift = self.drift = float(drift_per_sec)
        self.decay_observations = int(drift_decay_observations)
        self.slack = float(observation_slack_sec)
        self.lead = float(capture_lead_sec)
        if view_dwells_sec is None:
            # Measured tail is 8.9 s; put its rounding residual in the last
            # view (5.1 s), keeping the B edge at numeric + 3.9 s by default.
            tail = self.period - self.dwell
            view_dwells_sec = [self.dwell, tail * 3.9 / 9.0, tail * 5.1 / 9.0]
        self.dwells = tuple(float(d) for d in view_dwells_sec)
        if (self.period <= 0 or self.res <= 0 or not 0 <= self.default_drift <= 0.01
                or self.slack < 0 or len(self.dwells) < 2
                or any(not math.isfinite(d) or d <= 0 for d in self.dwells)
                or not math.isclose(sum(self.dwells), self.period, abs_tol=1e-6)
                or not math.isclose(self.dwells[0], self.dwell, abs_tol=1e-6)):
            raise ValueError("view dwells must be positive, start with numeric_dwell_sec and sum to period_sec")
        self.edges = np.cumsum((0.0,) + self.dwells)
        self.n = max(1, int(round(self.period / self.res)))
        self.res = self.period / self.n
        self.feasible = np.ones(self.n, dtype=bool)
        self.coarse = self.feasible.copy()
        self.last_obs = None
        self._blur_remainder = 0.0
        self._clean = 0
        self._clean_since = None
        self._signatures = {}
        self.contradictions = 0
        self.start_source = "exploring"   # startup is an unsynchronised probe
        self._summary_since = None
        self._counts = dict(cycles=0, first_numeric=0, wrong_synced=0,
                            wrong_exploring=0, explore_probes=0, contradictions=0)

    def _offsets(self, t):
        return (t - np.arange(self.n) * self.res) % self.period

    def _expanded(self, f, bins):
        if bins <= 0 or f.all():
            return f.copy()
        if bins >= self.n:
            return np.ones(self.n, dtype=bool)
        out = f.copy()
        for shift in range(1, bins + 1):
            out |= np.roll(f, shift) | np.roll(f, -shift)
        return out

    def _dilate(self, width_sec):
        # Carry fractional bins forward. ceil() on every observation used to
        # add 0.1 s every 20 s even when the requested allowance was 0.006 s.
        self._blur_remainder += max(0.0, width_sec)
        bins = int(self._blur_remainder / self.res)
        self._blur_remainder -= bins * self.res
        self.feasible = self._expanded(self.feasible, bins)
        self.coarse = self._expanded(self.coarse, bins)

    def _constraint(self, off, lo, hi):
        return (off - lo + self.slack) % self.period < min(self.period, hi - lo + 2 * self.slack)

    def _diagnostic_view(self, t, off, cells):
        """Return a learned view index, or None. Never inspect digit VALUES.

        Three independent rotations with an unambiguous coarse phase must
        agree on the exact unreadable-cell mask. Mixed evidence disables that
        mask. Missing cell boundaries, mostly blank frames and new masks abstain.
        """
        if not cells or not 3 <= len(cells) <= 32:
            return None
        mask = tuple(not (isinstance(c, str) and len(c) == 1 and c.isdigit())
                     for c in cells)
        if not 2 <= sum(mask) <= len(mask) - 3:
            return None
        possible = off[self.coarse]
        certain = [i for i in range(1, len(self.dwells))
                   if possible.size and np.all((possible >= self.edges[i] + self.slack)
                                              & (possible < self.edges[i + 1] - self.slack))]
        evidence = self._signatures.get(mask)
        if evidence is None:
            if len(self._signatures) >= 128:
                return None
            evidence = self._signatures[mask] = {}
        if len(certain) == 1:
            i = certain[0]
            count, last = evidence.get(i, (0, -math.inf))
            if t - last >= 0.8 * self.period:
                evidence[i] = (count + 1, t)
        if len(evidence) == 1:
            i, (count, _) = next(iter(evidence.items()))
            if count >= 3 and np.any(self._constraint(possible, self.edges[i], self.edges[i + 1])):
                return i
        return None

    def observe(self, t, numeric, cells=None):
        if self.last_obs is not None:
            self._dilate(self.base_blur + self.drift * max(0.0, t - self.last_obs))
        off = self._offsets(t)
        broad = (self._constraint(off, 0.0, self.dwell) if numeric else
                 self._constraint(off, self.dwell, self.period))
        coarse = self.coarse & broad
        if not coarse.any():
            # Relearn after a phase/firmware discontinuity; old identities
            # must not keep steering retries after the broad model resets.
            self._signatures.clear()
        self.coarse = coarse if coarse.any() else broad.copy()
        view = 0 if numeric else self._diagnostic_view(t, off, cells)
        consistent = broad if view is None else self._constraint(off, self.edges[view], self.edges[view + 1])
        new = self.feasible & consistent
        if view not in (None, 0) and not new.any() and (self.feasible & broad).any():
            # Identity is weaker evidence than the observed numeric/not-numeric
            # distinction. On a conflict, forget the learned masks and abstain.
            self._signatures.clear()
            view, consistent = None, broad
            new = self.feasible & broad
        if new.any():
            self.feasible = new
            self._clean += 1
            if self._clean_since is None:
                self._clean_since = t
            if (self.decay_observations > 0 and self._clean >= self.decay_observations
                    and t - self._clean_since >= 3600.0):
                self.drift = max(self.default_drift, self.drift / 2.0)
                self._clean, self._clean_since = 0, t
        else:
            self.feasible = consistent
            self.drift = min(max(self.default_drift, self.drift * 2.0), 0.01)
            self.contradictions += 1
            self._counts["contradictions"] += 1
            self._clean, self._clean_since = 0, t
        self.last_obs = t
        return view

    def note_lead(self, lead_sec):
        """EMA of start-to-kept-GET-midpoint delay, excluding OCR/flash-off."""
        if lead_sec is not None and 0.0 <= lead_sec < 10.0:
            self.lead = 0.8 * self.lead + 0.2 * lead_sec

    def _arc(self):
        """Smallest circular arc (start_sec, width_sec) covering feasible φ."""
        idx = np.flatnonzero(self.feasible)
        if idx.size == 0 or idx.size == self.n:
            return None
        gaps = np.diff(np.concatenate([idx, [idx[0] + self.n]]))
        j = int(np.argmax(gaps))
        return idx[(j + 1) % idx.size] * self.res, (self.n - gaps[j] + 1) * self.res

    def _predicted_arc(self, t):
        arc = self._arc()
        if arc is None:
            return None
        pad = self._blur_remainder + self.drift * max(0.0, t - (self.last_obs if self.last_obs is not None else t))
        return (arc[0] - pad) % self.period, arc[1] + 2 * pad

    def confident(self):
        arc = self._arc()
        return arc is not None and arc[1] + 2 * self.margin <= self.dwell

    def explore_start(self, earliest):
        """Stagger probes to break interval/rotation phase locking."""
        self.start_source = "exploring"
        self._explore = (getattr(self, "_explore", 0.0) + 0.382 * self.period) % (0.5 * self.period)
        return earliest + self._explore

    def next_start(self, earliest):
        """Schedule a start, adding lead to predict exposure, subtracting it
        implicitly via the wait. Forecast BOTH arc edges through the latest
        possible exposure (including one rotation of waiting)."""
        arc = self._predicted_arc(earliest + self.lead + self.period)
        if arc is None:
            return None
        a, w = arc
        lo, hi = w + self.margin, self.dwell - self.margin
        if lo > hi:
            return None
        off = (earliest + self.lead - a) % self.period
        wait = 0.0 if lo <= off <= hi else ((lo + hi) / 2.0 - off) % self.period
        self.start_source = "synced"
        return earliest + wait

    def begin_cycle(self, now):
        self._counts["cycles"] += 1
        self._counts["explore_probes"] += self.start_source == "exploring"
        if self._summary_since is None:
            self._summary_since = now
        return self.start_source

    def first_attempt(self, t, label, source, log):
        """Log prediction BEFORE lead/phase updates can hide a bad prediction."""
        self._counts["first_numeric"] += label == "numeric"
        if label == "wrong_view":
            self._counts["wrong_synced" if source == "synced" else "wrong_exploring"] += 1
        if label not in ("wrong_view", "parse_failed", "align_failed"):
            return
        arc = self._predicted_arc(t)
        a, w = arc if arc is not None else (math.nan, self.period)
        offset = (t - a - w / 2.0) % self.period if arc is not None else math.nan
        log.info("LCD first_attempt view=%s source=%s offset=%.3fs arc_start=%.3fs "
                 "arc_width=%.3fs lead=%.3fs drift=%.6f",
                 label, source, offset, a, w, self.lead, self.drift)

    def summary(self, now, log):
        if self._summary_since is None or now - self._summary_since < 3600.0:
            return
        arc = self._predicted_arc(now)
        log.info("LCD hourly cycles=%d first_numeric=%d wrong_view_synced=%d "
                 "wrong_view_exploring=%d explore_probes=%d contradictions=%d "
                 "arc_width=%.3fs lead=%.3fs drift=%.6f",
                 *self._counts.values(), arc[1] if arc else self.period, self.lead, self.drift)
        self._counts = dict.fromkeys(self._counts, 0)
        self._summary_since = now
