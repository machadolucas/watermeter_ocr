"""Find the display again after the camera moved.

The digits' places (`Layout`) are fixed in the golden reference photo. A camera
move changes only the transform between a raw frame and that reference, so
finding the display means finding one 3x3 homography:

1. candidates: printed-face features (SIFT) and a scale / rotation search for
   the display's ink pattern;
2. refinement: ECC on the ink pattern, coarse affine then homography;
3. every digit box reports how far off it is, and those offsets together
   correct the one transform (a single box can't wander off by itself);
4. the digits are read with their margins.

A pose is only a proposal. `PoseJudge` decides from several frames whether it
is the truth; one frame is never enough (a search without knowledge of the
total once settled 2 L off, 1 of 31 simulated moves).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .glyphs import GROUPS, Layout, _darkness, _score, prepare, shift_grid

_COARSE = 4             # the pattern search runs on a quarter-size frame
_PAD = 30
_SNAP = shift_grid(8.0, 1.0)
_FINE = shift_grid(2.0, 0.5)


@dataclass
class Pose:
    """Raw frame ↔ golden reference. `H` maps reference pixels to frame pixels."""
    H: np.ndarray
    cells: list = field(default_factory=list)       # CellRead per total digit
    flow: list = field(default_factory=list)
    residual: float = 99.0      # RMS px the digit boxes are still off
    cc: float = 0.0

    @property
    def text(self):
        return "".join(c.char or "_" for c in self.cells)

    @property
    def litres(self) -> Optional[int]:
        t = self.text
        return int(t) if t and "_" not in t else None

    @property
    def flow_m3h(self) -> Optional[float]:
        t = "".join(c.char or "_" for c in self.flow)
        return int(t) / 1000.0 if t and "_" not in t else None

    @property
    def margin(self):
        return min([c.margin for c in self.cells] or [0.0])

    @property
    def good(self):
        """Every digit clear, every box on its digit, and the pattern fits."""
        return self.litres is not None and self.residual <= 1.0 and self.cc >= 0.55

    @property
    def score(self):
        return sum(1 for c in self.cells if c.char) + self.margin - 0.05 * min(self.residual, 10.0)


def _ink(gray, blur):
    """Ink map that ignores uneven lighting: darkness against the local mean."""
    g = gray.astype(np.float32)
    bg = cv2.GaussianBlur(g, (0, 0), 15)
    with np.errstate(all="ignore"):     # numpy on arm64 raises a spurious flag here
        return cv2.GaussianBlur(np.clip((bg - g) / (bg + 20.0), 0, 1), (0, 0), blur)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def warp_to_reference(img, H, size):
    """Frame → reference coordinates; `size` = (w, h) of the reference."""
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def plausible(H, frame_size, layout):
    """Is this homography a camera's view of the display, digits inside the frame?"""
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-6:
        return False
    glyphs = [g for k in ("total_int", "total_frac") for g in layout.glyphs[k]]
    x0 = min(g.x for g in glyphs); x1 = max(g.x + g.w for g in glyphs)
    y0 = min(g.y for g in glyphs); y1 = max(g.y + g.h for g in glyphs)
    box = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(box, H).reshape(-1, 2)
    if p.min() < 0 or p[:, 0].max() >= frame_size[0] or p[:, 1].max() >= frame_size[1]:
        return False
    top, right = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])
    bottom, left = np.linalg.norm(p[2] - p[3]), np.linalg.norm(p[3] - p[0])
    if min(top, right, bottom, left) < 12:
        return False
    # Orientation kept (no mirror image), and no extreme perspective.
    area = 0.5 * np.cross(np.append(p[1] - p[0], 0), np.append(p[3] - p[0], 0))[2]
    aspect = (top / right) / ((x1 - x0) / (y1 - y0))
    return area > 0 and max(top, bottom) / min(top, bottom) < 1.6 \
        and max(left, right) / min(left, right) < 1.6 and 0.6 < aspect < 1.7


class Locator:
    def __init__(self, reference, layout: Layout):
        self.layout = layout
        self.size = (reference.shape[1], reference.shape[0])
        gray = _gray(reference)
        glyphs = [g for k in GROUPS for g in layout.glyphs.get(k, [])]
        h = np.median([g.h for g in glyphs])
        x0 = max(0, int(min(g.x for g in glyphs) - 0.35 * h))
        y0 = max(0, int(min(g.y for g in glyphs) - 0.25 * h))
        x1 = min(self.size[0], int(max(g.x + g.w for g in glyphs) + 1.4 * h))    # with the units
        y1 = min(self.size[1], int(max(g.y + g.h for g in glyphs) + 0.2 * h))
        self.window = (x0, y0, x1, y1)
        self.mask = np.zeros(gray.shape, np.uint8)
        self.mask[y0:y1, x0:x1] = 255
        self.ref_fine, self.ref_soft = _ink(gray, 1.2), _ink(gray, 3.0)
        self.template = cv2.resize(_ink(gray, 2.0)[y0:y1, x0:x1], None, fx=1 / _COARSE,
                                   fy=1 / _COARSE, interpolation=cv2.INTER_AREA)
        self.sift = cv2.SIFT_create()
        face = 255 - self.mask      # printed face: everything but the display
        self.kp, self.desc = self.sift.detectAndCompute(gray, face)
        self.center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0, 1.0])

    # -- 1. candidates ------------------------------------------------------

    def _by_features(self, gray):
        kp, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or self.desc is None or len(kp) < 5:
            return []
        pairs = cv2.BFMatcher().knnMatch(self.desc, desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 5:
            return []
        a = np.float32([self.kp[m.queryIdx].pt for m in good])
        b = np.float32([kp[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=5)
        out = []
        if M is not None and 0.4 < math.hypot(M[0, 0], M[0, 1]) < 2.2:
            out.append(np.vstack([M, [0, 0, 1]]))
            if int(inl.sum()) >= 20:
                H, _ = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
                if H is not None:
                    out.insert(0, H)
        return out

    def _by_pattern(self, gray, rotations, keep):
        f, t = _COARSE, self.template
        small = cv2.resize(_ink(gray, 2.0), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(small, _PAD, _PAD, _PAD, _PAD, cv2.BORDER_CONSTANT)
        th, tw = t.shape
        down, up = np.diag([1 / f, 1 / f, 1.0]), np.diag([f, f, 1.0])
        shift = np.array([[1, 0, -self.window[0]], [0, 1, -self.window[1]], [0, 0, 1.0]])
        found = []
        for s in np.geomspace(0.5, 1.7, 22):
            for r in rotations:
                M = cv2.getRotationMatrix2D((tw / 2, th / 2), float(r), float(s))
                c, n = abs(M[0, 0]), abs(M[0, 1])
                nw, nh = int(th * n + tw * c) + 1, int(th * c + tw * n) + 1
                if nh > padded.shape[0] or nw > padded.shape[1]:
                    continue
                M[0, 2] += nw / 2 - tw / 2
                M[1, 2] += nh / 2 - th / 2
                res = cv2.matchTemplate(padded, cv2.warpAffine(t, M, (nw, nh)), cv2.TM_CCOEFF_NORMED)
                _, v, _, p = cv2.minMaxLoc(res)
                A = np.vstack([M, [0, 0, 1]])
                A[0, 2] += p[0] - _PAD
                A[1, 2] += p[1] - _PAD
                found.append((v, float(s), float(r), up @ A @ down @ shift))
        found.sort(key=lambda b: -b[0])
        out = []
        for v, s, r, H in found:
            at = (H @ self.center)[:2]
            if all(abs(s / o[1] - 1) > .07 or abs((r - o[2] + 180) % 360 - 180) > 5
                   or np.hypot(*(at - o[4])) > 12 for o in out):
                out.append((v, s, r, H, at))
            if len(out) >= keep:
                break
        return [o[3] for o in out]

    # -- 2./3. refinement ---------------------------------------------------

    def _seen_window(self, H, shape):
        """Where the display is in the photo if H is right. findTransformECC's
        mask is about the photo, not the reference: with a fixed one, a display
        that moved out of its old window could never be found."""
        m = cv2.warpPerspective(self.mask, H, (shape[1], shape[0]))
        return cv2.dilate(m, np.ones((9, 9), np.uint8))

    def _ecc(self, fine, soft, H):
        cc, M = -1.0, H / H[2, 2]
        window = self._seen_window(M, fine.shape)
        if cv2.countNonZero(window) < 2000:
            return -1.0, None
        try:
            _, A = cv2.findTransformECC(self.ref_soft, soft, M[:2].astype(np.float32),
                                        cv2.MOTION_AFFINE, (3, 40, 1e-4), window, 9)
            M = np.vstack([A, [0, 0, 1]])
            cc, M = cv2.findTransformECC(self.ref_fine, fine, M.astype(np.float32),
                                         cv2.MOTION_HOMOGRAPHY, (3, 50, 1e-5),
                                         self._seen_window(M, fine.shape), 5)
        except cv2.error:
            return -1.0, None
        return float(cc), M.astype(np.float64)

    def _snap(self, img, H, grid, affine):
        """H corrected by the offsets the digit boxes ask for."""
        glyphs = [g for k in GROUPS for g in self.layout.glyphs.get(k, [])]
        smooth = prepare(warp_to_reference(img, H, self.size))
        margins, _ = _score(_darkness(smooth, glyphs, grid))
        best = margins.max(axis=2)                      # cell x shift
        # Many shifts fit equally well; of those take the smallest, or the
        # boxes' offsets are mostly noise.
        top = best.max(axis=1, keepdims=True)
        dist = np.hypot(grid[:, 0], grid[:, 1])
        pick = np.where(best >= top - 0.05, dist[None, :], np.inf).argmin(axis=1)
        good = top[:, 0] > 0.45
        if good.sum() < 7:
            return H
        src = np.float32([[g.x + g.w / 2, g.y + g.h / 2] for g in glyphs])[good]
        off = grid[pick][good]
        fit = cv2.estimateAffine2D if affine else cv2.estimateAffinePartial2D
        A, inl = fit(src, src + off, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if A is None or int(inl.sum()) < 7 or abs(np.linalg.det(A[:, :2]) - 1) > 0.25:
            return H
        return H @ np.vstack([A, [0, 0, 1]])

    def evaluate(self, img, H) -> Pose:
        """Read the digits as this pose sees them; H is not changed."""
        read = self.layout.read(warp_to_reference(img, H, self.size))
        cells = read["total_int"] + read["total_frac"]
        off = np.array([(c.dx, c.dy) for c in cells if c.char] or [(9.0, 9.0)])
        return Pose(H, cells, read["flow"], float(np.sqrt((off ** 2).sum(axis=1).mean())))

    def refine(self, img, H, inks=None) -> Optional[Pose]:
        gray = _gray(img)
        fine, soft = inks or (_ink(gray, 1.2), _ink(gray, 3.0))
        cc, M = self._ecc(fine, soft, H)
        if M is None or cc < 0.35 or not plausible(M, (img.shape[1], img.shape[0]), self.layout):
            return None
        pose = self.evaluate(img, M)
        for grid, affine in ((_SNAP, True), (_SNAP, False), (_FINE, True), (_FINE, False)):
            S = self._snap(img, pose.H, grid, affine)
            S = S / S[2, 2]
            if not plausible(S, (img.shape[1], img.shape[0]), self.layout):
                continue
            better = self.evaluate(img, S)
            if better.score > pose.score:
                pose = better
        pose.cc = cc
        return pose

    # -- all together -------------------------------------------------------

    def find(self, img, hints=(), everywhere=False) -> Optional[Pose]:
        """Best pose for a raw frame, or None. `hints` are poses to try first
        (the last known ones); `everywhere` also searches all rotations."""
        gray = _gray(img)
        inks = (_ink(gray, 1.2), _ink(gray, 3.0))
        best = None

        def consider(H):
            nonlocal best
            p = self.refine(img, H, inks)
            if p is not None and (best is None or p.score > best.score):
                best = p
            return best is not None and best.good

        for H in list(hints) + self._by_features(gray):
            if consider(np.asarray(H, np.float64)):
                return best
        for rotations in ((np.arange(-40, 41, 4.0), np.arange(44, 318, 4.0)) if everywhere
                          else (np.arange(-40, 41, 4.0),)):
            for H in self._by_pattern(gray, rotations, 12):
                if consider(H):
                    return best
        return best


def pose_distance(a, b, layout):
    """Largest movement (px in the frame) of the digit row's corners between two poses."""
    glyphs = layout.glyphs["total_int"] + layout.glyphs["total_frac"]
    x0 = min(g.x for g in glyphs); x1 = max(g.x + g.w for g in glyphs)
    y0 = min(g.y for g in glyphs); y1 = max(g.y + g.h for g in glyphs)
    box = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(box, a) - cv2.perspectiveTransform(box, b)
    return float(np.linalg.norm(d.reshape(-1, 2), axis=1).max())
