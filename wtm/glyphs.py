"""Seven-segment digits at known places: read by segment darkness, with a margin.

`digits.classify_7seg` finds the glyph anew in every frame by growing ink blobs,
so whatever touches the digit (the decimal point, a neighbour) moves the
probes. After alignment every digit sits at a known place. This reader keeps
the tight box of each glyph (`Glyph`) and looks only where segments can be.

For each cell it samples the grey level on the seven segments and in the two
holes, relative to the LCD background around it, and compares the seven values
with the ten digit patterns:

    margin = darkness of the weakest lit segment - darkness of the strongest unlit one

A clean digit has a margin above 0.7. A digit photographed while the LCD
switches, a glare spot or a misplaced box has a small one, and the cell reads
as "" below `MIN_MARGIN`. The margin is also the quality signal for drift and
for finding the display after the camera moved (`locate`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

from .digits import _SEVEN_SEG_PATTERNS

# Measured 2026-12-25 on real frames with +/-2 px and blur variation: right digits
# stay above 0.58, digits caught mid-change mostly fall below 0.55.
MIN_MARGIN = 0.55
# Lit segments must stand out from the background by this many grey levels;
# below it the "digit" is noise on an empty or unlit display.
MIN_CONTRAST = 18.0
_DIGITS = "0123456789"
_PATTERN = np.zeros((10, 7), bool)
for _p, _d in _SEVEN_SEG_PATTERNS.items():
    _PATTERN[int(_d)] = np.array(_p, bool)
_VARIANTS = [(int(d), _PATTERN[int(d)]) for d in _DIGITS]


@dataclass
class Glyph:
    """Tight box of one digit in reference pixels: outer edges of its strokes."""
    x: float
    y: float
    w: float
    h: float
    slant: float = 0.0      # px the top is right of the bottom, per px of height
    stroke: float = 5.0     # stroke width in px

    def as_list(self):
        return [round(float(v), 3) for v in (self.x, self.y, self.w, self.h, self.slant, self.stroke)]


@dataclass
class CellRead:
    char: str           # digit, or "" when the margin is too small
    margin: float       # of the best pattern, whatever `char` says
    best: str           # best pattern even when rejected
    dx: float = 0.0
    dy: float = 0.0
    contrast: float = 0.0


def _sample_points(g: Glyph):
    """(9, 3, 2) xy sample points: three along each of the 7 segments
    (top, top-right, bottom-right, bottom, bottom-left, top-left, middle),
    then three in each of the two holes."""
    s = g.stroke / 2.0
    left, right, top, bottom = g.x + s, g.x + g.w - s, g.y + s, g.y + g.h - s
    mid = g.y + g.h / 2.0
    cx = g.x + g.w / 2.0
    hx, vy = 0.17 * g.w, 0.09 * g.h         # half length of the sampled stretch
    qu, ql = (top + mid) / 2.0, (mid + bottom) / 2.0
    seg = [
        [(cx - hx, top), (cx, top), (cx + hx, top)],
        [(right, qu - vy), (right, qu), (right, qu + vy)],
        [(right, ql - vy), (right, ql), (right, ql + vy)],
        [(cx - hx, bottom), (cx, bottom), (cx + hx, bottom)],
        [(left, ql - vy), (left, ql), (left, ql + vy)],
        [(left, qu - vy), (left, qu), (left, qu + vy)],
        [(cx - hx, mid), (cx, mid), (cx + hx, mid)],
        [(cx - 0.05 * g.w, qu), (cx, qu), (cx + 0.05 * g.w, qu)],
        [(cx - 0.05 * g.w, ql), (cx, ql), (cx + 0.05 * g.w, ql)],
    ]
    pts = np.array(seg, np.float32)
    pts[..., 0] += g.slant * (mid - pts[..., 1])
    return pts


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def prepare(img):
    """Smoothed float grey image the samples are taken from."""
    return cv2.blur(_gray(img), (3, 3)).astype(np.float32)


def _darkness(smooth, glyphs: List[Glyph], shifts):
    """Grey samples for every glyph and shift → (cells, shifts, 9) mean grey."""
    pts = np.stack([_sample_points(g) for g in glyphs])                 # C,9,3,2
    all_pts = pts[:, None] + np.asarray(shifts, np.float32)[None, :, None, None, :]
    flat = all_pts.reshape(-1, 27, 2)       # cv2.remap allows at most 32767 rows
    vals = cv2.remap(smooth, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    return vals.reshape(all_pts.shape[:4]).mean(axis=3)


def _score(vals):
    """(…, 9) grey → best digit, margin, contrast, for every leading index."""
    seg, holes = vals[..., :7], vals[..., 7:]
    bg = holes.max(axis=-1, keepdims=True)
    # The darkest three segments define "ink"; a 1 has only two, hence the 2nd.
    ink = np.sort(seg, axis=-1)[..., 1:2]
    contrast = (bg - ink)
    dark = (bg - seg) / np.maximum(contrast, 1.0)
    hole_dark = ((bg - holes) / np.maximum(contrast, 1.0)).max(axis=-1)
    margins = np.empty(vals.shape[:-1] + (10,), np.float32)
    for d, pat in _VARIANTS:
        lit = np.minimum(dark[..., pat], 1.0).min(axis=-1)
        unlit = np.maximum(dark[..., ~pat].max(axis=-1), hole_dark) if (~pat).any() else hole_dark
        margins[..., d] = lit - unlit
    return margins, contrast[..., 0]


def shift_grid(radius, step=1.0):
    r = np.arange(-radius, radius + 1e-6, step)
    return np.array([(dx, dy) for dy in r for dx in r], np.float32)


# Alignment is good to about 1 px; with a +/-1 px search a 2 px error could turn
# a 0 into a 7 with a fair margin, with +/-2 px it did not in 3,360 reads.
_NEAR = shift_grid(2.0)


def read_glyphs(img, glyphs: List[Glyph], shifts=_NEAR, min_margin=MIN_MARGIN,
                smooth=None) -> List[CellRead]:
    """Read every glyph of an aligned frame (BGR or grey)."""
    if not glyphs:
        return []
    smooth = prepare(img) if smooth is None else smooth
    margins, contrast = _score(_darkness(smooth, glyphs, shifts))
    size = np.hypot(*np.asarray(shifts, np.float32).T)
    out = []
    for c in range(len(glyphs)):
        s, d = np.unravel_index(int(np.argmax(margins[c])), margins[c].shape)
        m, k = float(margins[c, s, d]), float(contrast[c, s])
        ok = m >= min_margin and k >= MIN_CONTRAST
        # Several shifts usually fit equally well; report the smallest.
        near = np.where(margins[c, :, d] >= m - 0.05, size, np.inf).argmin()
        out.append(CellRead(_DIGITS[d] if ok else "", m, _DIGITS[d],
                            float(shifts[near][0]), float(shifts[near][1]), k))
    return out


def fit_glyph(imgs, box, digit, iterations=4, start=None):
    """Fit a Glyph to a cell whose digit is known.

    `imgs` are aligned frames, `box` the (x, y, w, h) pixel cell around the
    digit. Coordinate search from the ink's bounding box, maximising the
    margin of the known digit averaged over the frames. "1" and "7" don't show
    their full width, so prefer frames with another digit there.
    """
    smooths = [prepare(i) for i in imgs]
    d = int(digit)

    def quality(g):
        v = np.stack([_darkness(s, [g], [(0.0, 0.0)])[0, 0] for s in smooths])
        margins, contrast = _score(v)
        return float(margins[:, d].mean()) + 0.002 * float(contrast.mean())

    if start is None:
        x, y, w, h = box
        crop = _gray(imgs[0])[int(y):int(y + h), int(x):int(x + w)]
        _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        # Strokes only: long enough for a segment, and not cut by the cell edge
        # on the left or right (a neighbour's).
        keep = [st[i] for i in range(1, n)
                if max(st[i][2], st[i][3]) > 0.22 * h
                and not (st[i][0] <= 0 or st[i][0] + st[i][2] >= bw.shape[1]) or st[i][4] > 0.1 * bw.size]
        if not keep:
            return None, 0.0
        x0 = min(k[0] for k in keep); y0 = min(k[1] for k in keep)
        x1 = max(k[0] + k[2] for k in keep); y1 = max(k[1] + k[3] for k in keep)
        start = Glyph(x + x0, y + y0, x1 - x0, y1 - y0, 0.06, max(3.0, 0.13 * (y1 - y0)))
    best, q = start, quality(start)
    steps = {"x": 2.0, "y": 2.0, "w": 2.0, "h": 2.0, "slant": 0.04, "stroke": 1.0}
    for _ in range(iterations):
        improved = True
        while improved:
            improved = False
            for name, step in steps.items():
                for sign in (-1, 1):
                    v = dict(x=best.x, y=best.y, w=best.w, h=best.h, slant=best.slant,
                             stroke=best.stroke)
                    v[name] += sign * step
                    if v["w"] < 6 or v["h"] < 12 or v["stroke"] < 2 or abs(v["slant"]) > 0.3:
                        continue
                    g = Glyph(**v)
                    qq = quality(g)
                    if qq > q + 1e-4:
                        best, q, improved = g, qq, True
        steps = {k: v / 2.0 for k, v in steps.items()}
    return best, q


GROUPS = ("total_int", "total_frac", "flow")


@dataclass
class Layout:
    """Where every digit sits, in pixels of the reference photo (`frame` = w, h).

    Built once by tools/build_layout.py and stored as layout.json beside
    config.yaml. The camera may move; the layout doesn't, because every frame
    is warped onto the reference first.
    """
    frame: tuple
    glyphs: Dict[str, List[Glyph]] = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            raw = json.load(f)
        if raw.get("version") != 1:
            raise ValueError(f"{path}: unknown layout version {raw.get('version')!r}")
        glyphs = {k: [Glyph(*map(float, g)) for g in raw["glyphs"].get(k, [])] for k in GROUPS}
        if not glyphs["total_int"] or not glyphs["total_frac"]:
            raise ValueError(f"{path}: total_int and total_frac are required")
        return cls(tuple(raw["frame"]), glyphs)

    def dump(self):
        return {"version": 1, "frame": list(self.frame),
                "glyphs": {k: [g.as_list() for g in self.glyphs.get(k, [])] for k in GROUPS}}

    def read(self, img) -> Dict[str, List[CellRead]]:
        """Read every group of an aligned frame."""
        flat = [g for k in GROUPS for g in self.glyphs.get(k, [])]
        cells = read_glyphs(img, flat)
        out, i = {}, 0
        for k in GROUPS:
            n = len(self.glyphs.get(k, []))
            out[k], i = cells[i:i + n], i + n
        return out
