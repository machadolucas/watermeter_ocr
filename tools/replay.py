#!/usr/bin/env python3
"""Score the digit reader against saved frames, or the gate against a log.

    tools/replay.py [CORPUS] [--config CONFIG] [--quiet]
        Reads every frame in CORPUS (default ~/watermeter/corpus) with the
        current code and compares it with the total accepted for that frame.
        "right" / "blank" (some cell unreadable) / "WRONG" (a digit that isn't
        there). Exit 1 if anything is wrong: a blank costs a retry, a wrong
        digit costs trust.

    tools/replay.py --log watermeter.log [--config CONFIG]
        Feeds the readings in a service log through ReadingGate and prints
        every decision that is not a plain "ok" or "hold".

Reads only; never touches the camera, MQTT or state.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

import watermeter as W  # noqa: E402

LOG = logging.getLogger("replay")
_PUBLISH = re.compile(r"^(\S+ \S+),(\d+) .*Publish.*total=(\S+) m³")
_REJECT = re.compile(r"^(\S+ \S+),(\d+) .*Giving up this cycle \(reason=implausible.*litres=(\d+)")


def replay_frames(cfg, folder, quiet):
    cfg.align.write_debug_aligned = False
    cfg.digital_save_ocr_crops = False
    aligner = W.Aligner(cfg.align, LOG) if cfg.align.enabled else None
    tally = collections.Counter()
    for path in sorted(Path(folder).glob("*.jpg")):
        side = path.with_suffix(".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        img = cv2.imread(str(path))
        if img is None:
            tally["undecodable"] += 1
            continue
        s = W.read_digital_frame(cfg, None, aligner, img, LOG)
        cells = W._state_cells(s)
        got = "".join(c or "_" for c in cells)
        truth = meta.get("accepted_l")
        if s["reason"] in ("align_failed", "wrong_view"):
            verdict = s["reason"]
        elif truth is None:
            verdict = "blank" if "_" in got else "unlabelled"
        else:
            want = f"{int(truth):0{len(cells)}d}"
            wrong = any(g != "_" and g != t for g, t in zip(got, want))
            verdict = "WRONG" if wrong else "blank" if "_" in got else "right"
        tally[verdict] += 1
        if not quiet or verdict == "WRONG":
            print(f"{path.name:48s} {verdict:12s} {got:12s} "
                  f"held={meta.get('held_l')} accepted={truth}")
    print(" ".join(f"{k}={v}" for k, v in sorted(tally.items())) or "no frames")
    return 1 if tally["WRONG"] else 0


def replay_log(cfg, path):
    gate, tally = None, collections.Counter()
    for line in open(path, errors="replace"):
        m = _PUBLISH.match(line)
        r = None if m else _REJECT.match(line)
        if not (m or r):
            continue
        g = m or r
        ts = datetime.fromisoformat(g[1]).timestamp() + int(g[2]) / 1000.0
        litres = round(float(g[3]) * 1000) if m else int(g[3])
        if gate is None:
            gate = W.ReadingGate.from_config(cfg, litres / 1000.0, ts)
            continue
        held = gate.last_l
        d = gate.evaluate(litres, ts)
        tally[d.kind] += 1
        if d.kind not in ("ok", "hold"):
            print(f"{g[1]} {held} -> {litres} {d.kind}: {d.detail}")
    print(" ".join(f"{k}={v}" for k, v in sorted(tally.items())) or "no readings")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="?", default="~/watermeter/corpus")
    ap.add_argument("--config", default="~/watermeter/config.yaml")
    ap.add_argument("--log")
    ap.add_argument("--quiet", action="store_true", help="print only wrong frames and the totals")
    a = ap.parse_args(argv)
    cfg = W.load_config(os.path.expanduser(a.config))
    if a.log:
        return replay_log(cfg, os.path.expanduser(a.log))
    return replay_frames(cfg, os.path.expanduser(a.corpus), a.quiet)


if __name__ == "__main__":
    sys.exit(main())
