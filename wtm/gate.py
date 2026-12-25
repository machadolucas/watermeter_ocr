"""Is this reading plausible? Acceptance gate, flow rate, freshness."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .config import flow_tracked


def effective_big_jump_guard(cfg, prev_ts, now):
    """Forward-jump allowance, scaled by elapsed time since last successful publish.

    Returns `big_jump_guard + min(elapsed_days, cap_days) * rate_per_day`.
    When `prev_ts` is None (cold start, no prior reading) elapsed is treated
    as zero. The cap prevents the guard from growing unboundedly after long
    outages so a wildly bogus OCR reading still gets rejected.
    """
    if prev_ts is None or now is None:
        elapsed_sec = 0.0
    else:
        elapsed_sec = max(0.0, now - prev_ts)
    elapsed_days = elapsed_sec / 86400.0
    capped = min(elapsed_days, max(0.0, cfg.big_jump_elapsed_cap_days))
    return cfg.big_jump_guard + capped * cfg.big_jump_rate_per_day


def validate_digital_reading(total, flow, prev_total, cfg, prev_ts=None, now=None):
    """Post-parse sanity check.

    Rejects None/NaN/inf totals and negative/non-finite flow (when flow
    tracking is enabled). The forward-jump guard scales with elapsed time
    since the last successful publish (see `effective_big_jump_guard`) so
    a long stretch of failed cycles doesn't trap us behind a stale
    `prev_total`. Backward jumps are still strict — bounded by
    `monotonic_epsilon` — because a digital LCD can't physically run
    backward; any backward read is OCR error. The first read
    (`prev_total is None`) is always accepted so the service has a
    baseline on a cold start. Flow is evaluated when EITHER
    `digital_flow_roi` or `digital_flow_digits` is configured; when both
    are empty, `flow` is expected to be None and is not evaluated.
    """
    if total is None or not math.isfinite(total):
        return False
    if flow_tracked(cfg):
        if flow is None or not math.isfinite(flow) or flow < 0:
            return False
    if prev_total is not None:
        delta = total - prev_total
        if delta < -cfg.monotonic_epsilon:
            return False
        if delta > effective_big_jump_guard(cfg, prev_ts, now):
            return False
    return True


# ---------------------------------------------------------------------------
# Digital acceptance policy (litres), staleness and LCD view phase
# ---------------------------------------------------------------------------

def to_litres(total_m3):
    """m³ float → integer litres (the LCD resolves 1 L)."""
    return int(round(float(total_m3) * 1000.0))


def is_another_meter(litres, old_l, room_l=0.0):
    """Does this reading belong to another physical meter than `old_l`?

    Judged by size, because the held total itself may be wrong: a correction by
    some hundred litres is the same meter, a new one starts far lower. `room_l`
    is what can have flowed since `old_l`."""
    return litres < old_l / 2.0 and old_l - litres > 1000 or litres > old_l + max(5000.0, room_l)


class RateEstimator:
    """Flow in L/min from accepted readings, over a sliding window.

    The LCD resolves 1 L, so a single 20 s step can only say 0, 3, 6, ...
    L/min, and 1 L between two readings 1.5 s apart used to be published as
    40 L/min. The average over up to `window_sec` removes both. When the flow
    stops, the average would lag; no new litre for T seconds means the flow is
    below 1 L per T, which bounds it at once.
    """

    def __init__(self, window_sec=90.0, min_span_sec=15.0, idle_sec=120.0):
        self.window_sec = float(window_sec)
        self.min_span_sec = float(min_span_sec)
        self.idle_sec = float(idle_sec)
        self.points = []            # [(ts, litres)] accepted, oldest first
        self.last_tick_ts = None    # when the total last changed
        self.lpm = 0.0

    def reset(self, litres, ts):
        self.points = [(ts, litres)]
        self.last_tick_ts = None
        self.lpm = 0.0

    def add(self, litres, ts):
        """Record an accepted reading; returns the current rate."""
        if not self.points or ts <= self.points[-1][0] or litres < self.points[-1][1]:
            self.reset(litres, ts)
            return self.lpm
        if litres != self.points[-1][1]:
            self.last_tick_ts = ts
        self.points.append((ts, litres))
        # Keep one point at or beyond the window edge as the base.
        while len(self.points) > 2 and ts - self.points[1][0] >= self.window_sec:
            self.points.pop(0)
        base_ts, base_l = self.points[0]
        span = ts - base_ts
        if span < self.min_span_sec:
            return self.lpm         # too short to say anything new
        rate = (litres - base_l) / (span / 60.0)
        quiet = ts - self.last_tick_ts if self.last_tick_ts is not None else math.inf
        if quiet >= self.idle_sec:
            rate = 0.0
        elif quiet >= self.min_span_sec:
            rate = min(rate, 60.0 / quiet)
        self.lpm = rate
        return rate


@dataclass
class GateDecision:
    accepted: bool
    kind: str            # baseline|ok|hold|confirmed|burst|resolved|rebaseline|candidate|backward|too_fast|unresolved|doubtful
    litres: Optional[int]  # value to publish when accepted
    detail: str = ""
    corrected: bool = False     # the step puts a wrong total right; it isn't water


class ReadingGate:
    """Decides whether a parsed digital reading (integer litres) is published.

    Replaces the fixed big_jump_guard + elapsed-growth policy for the digital
    path. All bounds are rates over `dt`, the time since the last ACCEPTED
    capture:

    - forward step ≤ confirm_above_lpm × min(dt, immediate_dt_cap_sec) + slack
      → accepted at once ("ok");
    - forward step > max_flow_lpm × dt + slack → implausible for this service
      pipe → rejected ("too_fast"), unless burst_count such readings climb
      steadily at burst speed → "burst" (a misread is a constant offset, it
      does not climb at 30+ L/min);
    - anything in between becomes a "candidate" and is accepted only when a
      later, independent capture (≥ confirm_min_gap_sec after it) confirms it
      (same or higher, consistent with max_flow_lpm) → "confirmed";
    - a backward step within slack is a "hold" (fresh, value unchanged);
    - a larger backward step is rejected ("backward") until the whole run of
      agreeing backward readings, each ≥ confirm_min_gap_sec apart, is long
      enough for its size (REBASELINE_TIERS) → "rebaseline" to the lower
      value. This frees a total trapped above the meter by an accepted
      misread, and follows a genuine reverse step on this bidirectional meter.
      The span is measured over the run, never over the last N readings: at a
      20 s interval three readings span only 40 s, so the 60 s rule could not
      fire and the total stayed wrong for 23 min (2026-11-12).

    Capping dt for the immediate bound means a long outage never widens what
    is accepted without confirmation — the hole through which +100/+200/+250 L
    misreads got in after give-up streaks (2026-10).

    `resolve()` completes a reading with one or two unreadable cells when only
    one total fits; such a reading is accepted as "resolved" but is never
    evidence for a candidate, burst or rebaseline.

    A reading the two digit readers don't agree on (`doubtful`, only after a
    camera move) may continue the total but never lower it: a reflection can
    make one reader misread the same digit on every photo.
    """

    # (correction larger than, readings, span in seconds)
    REBASELINE_TIERS = ((100, 10, 1800.0), (10, 5, 300.0))

    def __init__(self, max_flow_lpm=40.0, confirm_above_lpm=25.0,
                 immediate_dt_cap_sec=75.0, slack_l=1, confirm_min_gap_sec=15.0,
                 candidate_ttl_sec=600.0, rebaseline_count=3,
                 rebaseline_min_span_sec=60.0, last_l=None, last_ts=None,
                 burst_max_lpm=120.0, burst_count=3, resolved_max_sec=3600.0,
                 confirm_baseline=False):
        self.max_flow_lpm = float(max_flow_lpm)
        self.confirm_above_lpm = float(confirm_above_lpm)
        self.immediate_dt_cap_sec = float(immediate_dt_cap_sec)
        self.slack_l = int(slack_l)
        self.confirm_min_gap_sec = float(confirm_min_gap_sec)
        self.candidate_ttl_sec = float(candidate_ttl_sec)
        self.rebaseline_count = max(2, int(rebaseline_count))
        self.rebaseline_min_span_sec = float(rebaseline_min_span_sec)
        self.burst_max_lpm = float(burst_max_lpm)
        self.burst_min_lpm = 0.75 * self.max_flow_lpm
        self.burst_count = max(3, int(burst_count))
        self.resolved_max_sec = float(resolved_max_sec)
        self.confirm_baseline = bool(confirm_baseline)
        self.last_l = last_l
        self.last_ts = last_ts
        self.last_full_ts = last_ts  # last accepted reading with every cell readable
        self.candidate = None   # (litres, ts)
        self.backward = []      # [(litres, ts)] run of agreeing backward readings
        self.climbing = []      # [(litres, ts)] run of too_fast readings that keep rising
        self.burst_lpm = None   # rate of the burst being followed, None otherwise
        self.superseded = None  # (litres, ts) given up by the last rebaseline
        self.disputed = False   # a doubtful lower reading waits for one that settles it
        self.failures = 0       # cycles since the last accepted reading
        self.rate = RateEstimator()
        if last_l is not None and last_ts is not None:
            self.rate.reset(last_l, last_ts)

    @classmethod
    def from_config(cls, cfg, last_total_m3=None, last_ts=None):
        return cls(
            max_flow_lpm=cfg.max_flow_lpm,
            confirm_above_lpm=cfg.confirm_above_lpm,
            immediate_dt_cap_sec=cfg.immediate_dt_cap_sec,
            slack_l=cfg.flow_slack_l,
            confirm_min_gap_sec=cfg.confirm_min_gap_sec,
            candidate_ttl_sec=cfg.candidate_ttl_sec,
            rebaseline_count=cfg.rebaseline_count,
            rebaseline_min_span_sec=cfg.rebaseline_min_span_sec,
            burst_max_lpm=cfg.burst_max_lpm,
            confirm_baseline=True,
            last_l=None if last_total_m3 is None else to_litres(last_total_m3),
            last_ts=last_ts,
        )

    @property
    def pending(self):
        """True while a rejected reading waits for more evidence (sample fast)."""
        return bool(self.candidate or self.backward or self.climbing)

    def shift_time(self, delta):
        """The wall clock jumped by `delta` seconds: move every stored time with
        it. All bounds are litres per elapsed second, so a clock set back by an
        hour would otherwise allow almost no step for an hour."""
        def move(pair):
            return None if pair is None else (pair[0], pair[1] + delta)
        self.last_ts = None if self.last_ts is None else self.last_ts + delta
        self.last_full_ts = None if self.last_full_ts is None else self.last_full_ts + delta
        self.candidate, self.superseded = move(self.candidate), move(self.superseded)
        self.backward = [move(r) for r in self.backward]
        self.climbing = [move(r) for r in self.climbing]
        self.rate.points = [(ts + delta, litres) for ts, litres in self.rate.points]
        if self.rate.last_tick_ts is not None:
            self.rate.last_tick_ts += delta

    def _bound(self, lpm, dt):
        return lpm * max(0.0, dt) / 60.0 + self.slack_l

    def _consistent(self, a, b):
        (la, ta), (lb, tb) = a, b
        return abs(lb - la) <= self._bound(self.max_flow_lpm, tb - ta)

    def _extend_backward(self, reading):
        """The run of agreeing backward readings including `reading`.

        A reading that disagrees with the previous one, or comes after a long
        silence, starts a new run. One taken too soon after the previous one is
        the same look at the display and adds no evidence."""
        run = self.backward
        if not run or reading[1] - run[-1][1] > self.candidate_ttl_sec:
            return [reading]
        if not self._consistent(run[-1], reading):
            return [reading]
        if reading[1] - run[-1][1] < self.confirm_min_gap_sec:
            return run
        return run + [reading]

    def _rebaseline_need(self, size_l):
        for above, count, span in self.REBASELINE_TIERS:
            if size_l > above:
                return max(self.rebaseline_count, count), max(self.rebaseline_min_span_sec, span)
        return self.rebaseline_count, self.rebaseline_min_span_sec

    def _rebaseline_ready(self, run):
        if is_another_meter(run[-1][0], self.last_l):
            return False        # a swap: "New meter installed" tells HA in the right order
        count, span = self._rebaseline_need(self.last_l - run[-1][0])
        return len(run) >= count and run[-1][1] - run[0][1] >= span

    def _extend_climb(self, reading):
        run = self.climbing
        if not run or reading[1] - run[-1][1] > self.candidate_ttl_sec:
            return [reading]
        if reading[1] - run[-1][1] < self.confirm_min_gap_sec:
            return run
        rate = (reading[0] - run[-1][0]) / ((reading[1] - run[-1][1]) / 60.0)
        if not self.burst_min_lpm <= rate <= self.burst_max_lpm:
            return [reading]
        return run + [reading]

    def _burst_rate(self, run):
        """L/min of a steady climb at burst speed that starts from the accepted
        total, or None."""
        if len(run) < self.burst_count:
            return None
        tail = run[-self.burst_count:]
        steps = list(zip(tail, tail[1:]))
        rates = [(b[0] - a[0]) / ((b[1] - a[1]) / 60.0) for a, b in steps]
        if max(rates) > 1.5 * min(rates):
            return None
        # The first reading must be reachable from the accepted total too: a
        # +600 L misread of a high digit is not, however steadily water flows.
        dt0 = tail[0][1] - self.last_ts if self.last_ts is not None else 0.0
        if tail[0][0] - self.last_l > self._bound(self.burst_max_lpm, dt0):
            return None
        return sum(rates) / len(rates)

    def _decide(self, litres, ts):
        if self.last_l is None:
            # With nothing to compare against, one misread would become the
            # total, so ask for a second reading that agrees.
            c = self.candidate
            if not self.confirm_baseline:
                return GateDecision(True, "baseline", litres, "first reading")
            if (c is not None and self.confirm_min_gap_sec <= ts - c[1] <= self.candidate_ttl_sec
                    and litres >= c[0] - self.slack_l and self._consistent(c, (litres, ts))):
                return GateDecision(True, "baseline", litres, "first reading, confirmed")
            return GateDecision(False, "candidate", None, "first reading needs a confirming one")
        dt = (ts - self.last_ts) if self.last_ts is not None else 0.0
        d = litres - self.last_l
        if d < 0:
            if -d <= self.slack_l:
                return GateDecision(True, "hold", self.last_l,
                                    f"{d:+d} L within slack")
            run = self._extend_backward((litres, ts))
            if self._rebaseline_ready(run):
                return GateDecision(True, "rebaseline", litres,
                                    f"{d:+d} L confirmed by {len(run)} readings "
                                    f"over {run[-1][1] - run[0][1]:.0f} s")
            if is_another_meter(litres, self.last_l):
                return GateDecision(False, "backward", None,
                                    f"{d:+d} L vs accepted {self.last_l} L: another meter? "
                                    "Then use \"New meter installed\" or --reset-total")
            count, span = self._rebaseline_need(-d)
            return GateDecision(False, "backward", None,
                                f"{d:+d} L vs accepted {self.last_l} L "
                                f"({len(run)}/{count} readings, "
                                f"{run[-1][1] - run[0][1]:.0f}/{span:.0f} s)")
        if d <= self._bound(self.confirm_above_lpm, min(dt, self.immediate_dt_cap_sec)):
            return GateDecision(True, "ok", litres, f"{d:+d} L in {dt:.0f} s")
        if (self.burst_lpm is not None and dt <= 2 * self.immediate_dt_cap_sec
                and d <= self._bound(min(self.burst_max_lpm, 1.5 * self.burst_lpm), dt)):
            return GateDecision(True, "burst", litres, f"{d:+d} L in {dt:.0f} s, burst continues")
        s = self.superseded
        returning = (s is not None and ts - s[1] <= 86400.0
                     and -self.slack_l <= litres - s[0]
                     <= self._bound(self.max_flow_lpm, min(ts - s[1], self.candidate_ttl_sec)))
        if d > self._bound(self.max_flow_lpm, dt) and not returning:
            rate = self._burst_rate(self._extend_climb((litres, ts)))
            if rate is not None:
                return GateDecision(True, "burst", litres,
                                    f"{d:+d} L in {dt:.0f} s, climbing steadily at {rate:.0f} L/min")
            rate = d / (dt / 60.0) if dt > 0 else float("inf")
            return GateDecision(False, "too_fast", None,
                                f"{d:+d} L in {dt:.0f} s = {rate:.0f} L/min > "
                                f"max_flow_lpm {self.max_flow_lpm:g}")
        c = self.candidate
        if c is not None:
            gap = ts - c[1]
            if (self.confirm_min_gap_sec <= gap <= self.candidate_ttl_sec
                    and litres >= c[0] - self.slack_l
                    and self._consistent(c, (litres, ts))):
                return GateDecision(True, "confirmed", litres,
                                    f"{d:+d} L in {dt:.0f} s, confirmed after {gap:.0f} s")
        return GateDecision(False, "candidate", None,
                            f"{d:+d} L in {dt:.0f} s needs a confirming reading")

    def preview(self, litres, ts):
        """Decision without changing state (used for in-cycle retries)."""
        return self._decide(litres, ts)

    def resolve(self, cells, ts):
        """Litres for a frame with one or two unreadable cells, or None.

        `cells` is the per-digit list, most significant first ("" = unreadable).
        Only totals the gate would accept at once are considered, the last two
        cells (10 L and 1 L) must be readable, and exactly one total must fit.
        """
        if self.last_l is None or self.last_ts is None or self.backward or self.disputed:
            return None
        blanks = sum(1 for c in cells if not c)
        if len(cells) < 4 or not 1 <= blanks <= 2 or not cells[-1] or not cells[-2]:
            return None
        dt = min(ts - self.last_ts, self.immediate_dt_cap_sec)
        hi = self.last_l + int(self._bound(self.confirm_above_lpm, dt))
        fits = [v for v in range(max(0, self.last_l - self.slack_l), hi + 1)
                if len(f"{v:0{len(cells)}d}") == len(cells)
                and all(not c or c == x for c, x in zip(cells, f"{v:0{len(cells)}d}"))]
        return fits[0] if len(fits) == 1 else None

    def evaluate(self, litres, ts, resolved=False, doubtful=False):
        if resolved:
            return self._evaluate_resolved(litres, ts)
        dec = self._decide(litres, ts)
        if doubtful and dec.kind in ("backward", "rebaseline"):
            self.disputed = True    # so the held total can't fill in blank cells either
            return GateDecision(False, "doubtful", None, f"{litres - self.last_l:+d} L, but the two "
                                                         "digit readers don't agree")
        if dec.accepted:
            prev_l, prev_ts = self.last_l, self.last_ts
            dec.corrected = dec.kind in ("baseline", "rebaseline")
            if dec.kind == "rebaseline":
                self.superseded = (prev_l, ts)
            elif self.superseded is not None and dec.litres >= self.superseded[0] - self.slack_l:
                # Back at the total a rebaseline had given up wrongly, unless
                # water can explain the step.
                dec.corrected = (dec.kind == "confirmed" and ts - self.superseded[1] <= 86400.0
                                 and dec.litres - prev_l > self._bound(self.max_flow_lpm, ts - prev_ts))
                self.superseded = None
            if dec.kind == "burst":
                self.burst_lpm = max(self.burst_min_lpm,
                                     (dec.litres - prev_l) / (max(1.0, ts - prev_ts) / 60.0))
            else:
                self.burst_lpm = None
            self.last_l = dec.litres
            self.last_ts = self.last_full_ts = ts
            self.disputed = False
            self.candidate = None
            self.backward = []
            self.climbing = []
            if dec.kind in ("baseline", "rebaseline"):
                self.rate.reset(dec.litres, ts)
            else:
                self.rate.add(dec.litres, ts)
        elif dec.kind == "candidate":
            self.candidate = (litres, ts)
            self.backward = []
        elif dec.kind == "backward":
            self.backward = self._extend_backward((litres, ts))
            self.climbing = []
        elif dec.kind == "too_fast":
            self.climbing = self._extend_climb((litres, ts))
        return dec

    def _evaluate_resolved(self, litres, ts):
        since_full = ts - self.last_full_ts if self.last_full_ts is not None else math.inf
        if since_full > self.resolved_max_sec:
            return GateDecision(False, "unresolved", None,
                                f"no fully readable frame for {since_full / 60.0:.0f} min")
        dec = self._decide(litres, ts)
        if self.backward or self.disputed or dec.kind not in ("ok", "hold"):
            return GateDecision(False, "unresolved", None, dec.detail)
        self.last_l = dec.litres
        self.last_ts = ts
        self.rate.add(dec.litres, ts)
        return GateDecision(True, "resolved", dec.litres, dec.detail)


class StaleTracker:
    """Has a reading been accepted within `stale_after_sec`? 0 disables."""

    def __init__(self, stale_after_sec, last_fresh_ts=None):
        self.stale_after_sec = float(stale_after_sec or 0)
        self.last_fresh_ts = last_fresh_ts

    def mark_fresh(self, ts):
        self.last_fresh_ts = ts

    def is_stale(self, now):
        if self.stale_after_sec <= 0:
            return False
        if self.last_fresh_ts is None:
            return True
        return now - self.last_fresh_ts >= self.stale_after_sec
