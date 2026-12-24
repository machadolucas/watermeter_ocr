"""A drawn meter with a rotating LCD, seen by a camera that can be moved."""
from __future__ import annotations

import cv2
import numpy as np

from tests.test_glyphs import PATTERN, _lcd
from wtm.glyphs import Glyph, Layout

W, H = 640, 480
INT = [Glyph(180 + 37 * i, 116, 30, 58, 0.05, 7) for i in range(6)]
FRAC = [Glyph(404 + 28 * i, 132, 20, 41, 0.04, 5) for i in range(3)]
FLOW = [Glyph(341 + 28 * i, 186, 20, 41, 0.04, 5) for i in range(5)]
LAYOUT = Layout((W, H), {"total_int": INT, "total_frac": FRAC, "flow": FLOW})
ANCHORS = [[180 / W, 0, 380 / W, 80 / H], [40 / W, 90 / H, 80 / W, 180 / H], [570 / W, 60 / H, 60 / W, 190 / H]]


def _face():
    """Everything but the digits: printed face, bezel, cloth."""
    rng = np.random.default_rng(3)
    big = cv2.resize(rng.integers(20, 90, (240, 320, 3)).astype(np.uint8), (W * 2, H * 2),
                     interpolation=cv2.INTER_NEAREST)       # surroundings, larger than one view
    cv2.circle(big, (W // 2 + 330, H // 2 + 190), 330, (60, 140, 230), -1)
    ox, oy = W // 2, H // 2
    for i in range(12):                                     # QR-like block and lettering
        for j in range(12):
            if rng.random() < .5:
                cv2.rectangle(big, (ox + 190 + 6 * i, oy + 6 * j), (ox + 195 + 6 * i, oy + 5 + 6 * j),
                              (30, 60, 90), -1)
    cv2.putText(big, "METER 4711", (ox + 285, oy + 62), 0, .6, (40, 60, 80), 2)
    cv2.putText(big, "sample", (ox + 400, oy + 30), 0, .9, (40, 90, 140), 2)
    for k in range(5):
        cv2.putText(big, "NB AB 38"[k:k + 3], (ox + 50, oy + 110 + 32 * k), 0, .5, (40, 60, 80), 1)
        cv2.putText(big, "date 31"[k:k + 3], (ox + 580, oy + 80 + 34 * k), 0, .5, (40, 60, 80), 1)
    cv2.rectangle(big, (ox + 124, oy + 84), (ox + 566, oy + 250), (25, 25, 25), -1)
    cv2.rectangle(big, (ox + 136, oy + 96), (ox + 560, oy + 242), (150, 150, 150), -1)
    return big


FACE = _face()


class Scene:
    """`shot(t)` is the photo taken at time t (seconds)."""

    def __init__(self, litres=69954, seed=0):
        self.litres, self.lpm, self.flow_from = float(litres), 0.0, 0.0
        self.H = np.eye(3)          # reference px -> photo px
        self.rng = np.random.default_rng(seed)
        self.light, self.cover, self.blur = 1.0, None, 0.6

    def total(self, t):
        return int(self.litres + max(0.0, t - self.flow_from) * self.lpm / 60.0)

    def run_water(self, t, lpm):
        self.litres, self.lpm, self.flow_from = float(self.total(t)), lpm, t

    def move(self, rot=0.0, scale=1.0, dx=0.0, dy=0.0, tilt=(0.0, 0.0)):
        M = np.vstack([cv2.getRotationMatrix2D((345, 170), rot, scale), [0, 0, 1]])
        M[0, 2] += dx
        M[1, 2] += dy
        C = np.array([[1, 0, -345], [0, 1, -170], [0, 0, 1.0]])
        P = np.array([[1, 0, 0], [0, 1, 0], [tilt[0], tilt[1], 1.0]])
        self.H = np.linalg.inv(C) @ P @ C @ M

    def shot(self, t):
        phase = t % 20.0
        if phase < 11.0:
            text, flow = f"{self.total(t):09d}", f"{int(self.lpm * 60):05d}"
            unit = True
        else:
            text, flow, unit = (" 40106   " if phase < 15 else "  2 38   "), "     ", False
        cells = [(g, PATTERN[c]) for g, c in zip(INT + FRAC + FLOW, text + flow) if c in PATTERN]
        ink = _lcd(cells, w=W, h=H, bg=150, ink=40, blur=.6, noise=0)
        if unit:
            cv2.putText(ink, "m3", (500, 170), 0, .8, (45, 45, 45), 2)
            cv2.putText(ink, "m3/h", (490, 222), 0, .6, (45, 45, 45), 2)
        big = FACE.copy()
        ox, oy = W // 2, H // 2
        panel = big[oy + 96:oy + 242, ox + 136:ox + 560]
        panel[:] = ink[96:242, 136:560]
        T = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1.0]])
        img = cv2.warpPerspective(big, self.H @ T, (W, H))
        if self.cover is not None:
            cv2.rectangle(img, self.cover[:2], self.cover[2:], (100, 120, 170), -1)
        img = cv2.GaussianBlur(img, (0, 0), self.blur).astype(np.float32) * self.light
        return np.clip(img + self.rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
