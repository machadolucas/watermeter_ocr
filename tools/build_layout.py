#!/usr/bin/env python3
"""Fit the exact place of every digit once and write layout.json.

    tools/build_layout.py --digits 000056.989 --flow-digits 00.000 \\
        --flow-boxes "337,180,29,50 366,178,29,50 ..." [--config CONFIG]

Starts from the per-digit boxes in config.yaml and the reference photo, whose
digits you state in --digits (look at reference.jpg). The flow line's boxes are
given in reference pixels, one rough box per digit.

Prints how well each digit stands out and refuses to write a layout that
doesn't read the reference correctly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

import watermeter as W  # noqa: E402
from wtm.glyphs import Layout, fit_glyph  # noqa: E402


def shape_problem(name, glyphs):
    """A box bent to read a digit that isn't there gives itself away by its shape."""
    if not glyphs:
        return None
    med = lambda v: sorted(v)[len(v) // 2]      # noqa: E731
    h, w = med([g.h for g in glyphs]), med([g.w for g in glyphs])
    for i, g in enumerate(glyphs):
        if abs(g.h - h) > 0.12 * h or abs(g.w - w) > 0.30 * w or not 0.38 <= g.w / g.h <= 0.75:
            return f"{name}[{i}] has an odd shape ({g.w:.0f} x {g.h:.0f} px, row {w:.0f} x {h:.0f})"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="~/watermeter/config.yaml")
    ap.add_argument("--digits", required=True, help="the total shown on the reference photo")
    ap.add_argument("--flow-digits", default="")
    ap.add_argument("--flow-boxes", default="", help='"x,y,w,h x,y,w,h ..." in pixels')
    ap.add_argument("--out", help="default: paths.layout_path of the config")
    a = ap.parse_args(argv)
    cfg = W.load_config(os.path.expanduser(a.config))
    ref = cv2.imread(os.path.expanduser(cfg.align.reference_path))
    if ref is None:
        print("error: no reference photo", file=sys.stderr)
        return 1
    h, w = ref.shape[:2]
    flow = [tuple(int(v) for v in b.split(",")) for b in a.flow_boxes.split()]
    groups = {"total_int": [W.norm_to_abs(r, w, h) for r in cfg.digital_total_int_digits],
              "total_frac": [W.norm_to_abs(r, w, h) for r in cfg.digital_total_frac_digits],
              "flow": flow}
    digits = {"total_int": a.digits.split(".")[0], "total_frac": a.digits.split(".")[-1],
              "flow": a.flow_digits.replace(".", "")}
    glyphs = {}
    for name, boxes in groups.items():
        if len(boxes) != len(digits[name]):
            print(f"error: {name} has {len(boxes)} boxes but {len(digits[name])} digits", file=sys.stderr)
            return 1
        glyphs[name] = []
        for i, (box, d) in enumerate(zip(boxes, digits[name])):
            g, q = fit_glyph([ref], box, d)
            if g is None:
                print(f"error: no digit found in {name}[{i}]", file=sys.stderr)
                return 1
            glyphs[name].append(g)
            print(f"{name}[{i}] {d}: quality {q:.2f}  box {g.as_list()}")
    # Fitting on a digit that isn't shown also leaves the ink outside the box
    # unexplained: compare with what the ink-blob classifier sees.
    for name in ("total_int", "total_frac"):
        rois = getattr(cfg, f"digital_{name}_digits")
        seen = [W._classify_7seg_from_path(None, r, img=ref) for r in rois]
        for i, (s, d) in enumerate(zip(seen, digits[name])):
            if s and s != d:
                print(f"error: {name}[{i}] looks like {s}, not {d}; nothing written", file=sys.stderr)
                return 1
        problem = shape_problem(name, glyphs[name])
        if problem:
            print(f"error: {problem}; check --digits; nothing written", file=sys.stderr)
            return 1
    problem = shape_problem("flow", glyphs["flow"])
    if problem:
        print(f"error: {problem}; check --flow-digits; nothing written", file=sys.stderr)
        return 1
    layout = Layout((w, h), glyphs)
    read = layout.read(ref)
    for name in groups:
        got = "".join(c.char or "_" for c in read[name])
        print(f"{name}: read {got}, lowest margin {min([c.margin for c in read[name]] or [0]):.2f}")
        if got != digits[name]:
            print("error: the fitted layout doesn't read the reference; nothing written", file=sys.stderr)
            return 1
    out = os.path.expanduser(a.out) if a.out else cfg.layout_path
    with open(out + ".tmp", "w") as f:
        json.dump(layout.dump(), f, indent=1)
    os.replace(out + ".tmp", out)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
