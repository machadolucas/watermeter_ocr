"""Files, logging and small helpers shared by every module."""
from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime


def save_json(path, obj):
    """Replace `path` atomically and keep the previous file as `<path>.prev`.

    The data is on disk before the rename. Without the explicit close and
    fsync a full disk lost the write silently and the rename then installed an
    empty state file; the next start had no total and took any first reading.
    """
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=2))
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        prev = path + ".prev"
        try:
            if os.path.exists(prev):
                os.unlink(prev)
            os.link(path, prev)
        except OSError:
            pass            # the copy is a bonus; never block the save
    os.replace(tmp, path)


def setup_logging(path, max_bytes, backup_count):
    """Log to a size-rotated file at INFO level; returns the handler."""
    import logging.handlers
    h = logging.handlers.RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    root = logging.getLogger()
    root.addHandler(h)
    root.setLevel(logging.INFO)
    return h


def replace_state(path, obj):
    """Deliberately start over: keep `<path>.bak.<time>`, write the new state and
    leave no `.prev` to fall back to. Returns the backup's path or None."""
    ensure_dir(os.path.dirname(path) or ".")
    backup = None
    if os.path.exists(path):
        backup = f"{path}.bak.{datetime.now().strftime('%Y%m%dT%H%M%S')}"
        with open(path, "rb") as src, open(backup, "wb") as dst:
            dst.write(src.read())
    save_json(path, obj)
    if os.path.exists(path + ".prev"):
        os.unlink(path + ".prev")
    return backup


def load_state(path, log, now=None):
    """Load state.json defensively; always returns a dict with the four keys.

    An unreadable file falls back to `<path>.prev`. A timestamp in the future
    (clock set back, or wrong at boot) is clamped to now: the gate allows a
    step in proportion to the time since the last reading, so a future one
    blocked every reading until the clock caught up.
    """
    out = {"total": None, "ts": None, "meter_type": None, "dial_histories": {}}
    raw = read_json(path, None)
    if not isinstance(raw, dict):
        if os.path.exists(path):
            log.warning("%s is unreadable; trying the previous copy", path)
        raw = read_json(path + ".prev", None)
        if not isinstance(raw, dict):
            return out
        log.warning("Using the saved total from %s.prev", path)
    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    total = raw.get("total")
    if total is not None:
        if _num(total) and total >= 0:
            out["total"] = total
            ts = raw.get("ts")
            out["ts"] = ts if _num(ts) else None
        else:
            log.warning("state.json total=%r invalid; ignoring saved total and ts", total)
    else:
        ts = raw.get("ts")
        out["ts"] = ts if _num(ts) else None
    now = time.time() if now is None else now
    if out["ts"] is not None and out["ts"] > now + 5.0:
        log.warning("state.json timestamp is %.0f s in the future; using the current time",
                    out["ts"] - now)
        out["ts"] = now
    out["meter_type"] = raw.get("meter_type")
    if isinstance(raw.get("meter_since"), str):
        out["meter_since"] = raw["meter_since"]
    swap = raw.get("swap")
    if isinstance(swap, dict) and _num(swap.get("litres")) and isinstance(swap.get("at"), str):
        out["swap"] = {"litres": int(swap["litres"]), "at": swap["at"],
                       "ts": swap["ts"] if _num(swap.get("ts")) else now}
    dh = raw.get("dial_histories")
    out["dial_histories"] = dh if isinstance(dh, dict) else {}
    return out


def read_json(path,default=None):
    try: return json.load(open(path,"r"))
    except (OSError, ValueError): return default


def ensure_dir(p): os.makedirs(p, exist_ok=True)


def norm_to_abs(box,W,H):
    x,y,w,h=box; return (int(x*W),int(y*H),int(w*W),int(h*H))


def clip01(v): return max(0.0, min(1.0, v))


def _hhmm_to_min(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h*60 + m


def _in_window_local(now: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    cur = now.hour*60 + now.minute
    start = _hhmm_to_min(start_hhmm)
    end   = _hhmm_to_min(end_hhmm)
    return (start <= cur < end) if start < end else (cur >= start or cur < end)
