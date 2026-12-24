"""Apple Vision OCR (bin/ocr) and the box-subdivision modes that use it.

Not used by the per-digit digital setup."""
from __future__ import annotations

import os
import subprocess

import cv2
import numpy as np

from .util import ensure_dir, norm_to_abs


class VisionOCR:
    def __init__(self,bin_path): self.bin=bin_path
    def _run(self,img,roi,half="full"):
        x,y,w,h=roi
        cmd=[self.bin,img,str(x),str(y),str(w),str(h),"--half",half]
        try:
            out=subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=5).decode().strip()
            out="".join(c for c in out if c.isdigit())
            return out[0] if len(out)>1 else out
        except (subprocess.SubprocessError, OSError):
            return ""
    def full_top_bottom(self,img,roi):
        return self._run(img,roi,"full"), self._run(img,roi,"top"), self._run(img,roi,"bottom")

    def read_line(self, img, roi):
        """Run Vision in line mode and return the raw recognized text.

        Returns the raw string (digits plus ".") on success, possibly empty if
        Vision found nothing. Returns None on subprocess failure so callers can
        distinguish a hard error from an empty recognition. Timeout is wider
        than _run because line mode may fall back to the .accurate recognizer.
        """
        x, y, w, h = roi
        cmd = [self.bin, img, str(x), str(y), str(w), str(h), "--mode", "line"]
        try:
            return subprocess.check_output(
                cmd, stderr=subprocess.DEVNULL, timeout=10
            ).decode().strip()
        except (subprocess.SubprocessError, OSError):
            return None


def _equal_subdivide_roi(base_roi, count, inset):
    """Split base_roi into `count` equal-width horizontal cells with `inset`
    fraction shrinkage on edges SHARED with a neighbour cell (inner edges).
    Outer edges — the base ROI's left edge for cell 0, right edge for cell
    N-1, and both the top + bottom edges for every cell — are NOT shrunk,
    so edge glyphs aren't accidentally clipped when the base ROI hugs the
    first/last digit tightly. Returns normalized [x,y,w,h] sub-ROIs.
    """
    x, y, w, h = base_roi
    dw = w / count
    pad_y = h * inset
    subs = []
    for i in range(count):
        left_inset = dw * inset if i > 0 else 0.0
        right_inset = dw * inset if i < count - 1 else 0.0
        sx = x + i * dw + left_inset
        sw = dw - left_inset - right_inset
        subs.append([sx, y + pad_y, sw, h - 2 * pad_y])
    return subs


def _auto_detect_digit_sub_rois(img_path, base_roi, expected_count, inset):
    """Detect digit bounding rects inside `base_roi` using a vertical-pixel
    projection of the binarized crop. Returns a list of `expected_count`
    normalized sub-ROIs sorted left-to-right, or None if detection can't
    reliably identify exactly that many digits (caller should fall back to
    equal subdivision).

    How it works: crop the ROI, Otsu-threshold to binary (digits = white),
    MORPHOLOGICALLY CLOSE horizontally to fill the hollow interior of
    7-segment glyphs (a "0" would otherwise project as two separate runs —
    its left and right vertical strokes — tripping the count check), sum
    "ink" per column, mark columns above 15% of the peak as "in a digit".
    Contiguous ink runs → one digit each; runs below a minimum width are
    discarded as noise. If we get exactly `expected_count` runs we return
    them (with `inset` padding); otherwise None.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
    Hf, Wf = img.shape[:2]
    ax, ay, aw, ah = norm_to_abs(base_roi, Wf, Hf)
    if aw <= 0 or ah <= 0:
        return None
    crop = img[ay:ay + ah, ax:ax + aw]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, thr = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ch, cw = thr.shape
    if cw == 0 or ch == 0:
        return None

    expected_digit_w = max(1, cw // expected_count)
    min_run_w = max(2, cw // (expected_count * 3))

    def _runs_for(binary):
        profile = (binary > 0).sum(axis=0)
        if profile.max() == 0:
            return None
        ink = profile > profile.max() * 0.15
        rs = []
        s = None
        for i, v in enumerate(ink):
            if v and s is None:
                s = i
            elif not v and s is not None:
                rs.append((s, i))
                s = None
        if s is not None:
            rs.append((s, len(ink)))
        return [r for r in rs if r[1] - r[0] >= min_run_w]

    # Pass 1: raw binary. Works when digits are solid rectangles with clear
    # gaps between them (mostly synthetic / cleanly-rendered fonts).
    runs = _runs_for(thr)
    if runs is None:
        return None
    if len(runs) != expected_count:
        # Pass 2: horizontally close the binary so each 7-segment glyph's
        # hollow interior fills in. "0" has two vertical strokes per digit;
        # without closing each "0" projects as TWO runs, inflating the count.
        # Kernel width is 50% of the expected per-digit column — narrower
        # than the gap between adjacent digits so we don't merge them, but
        # wider than a glyph's internal gap.
        kernel_w = max(3, int(expected_digit_w * 0.5))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
        closed = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel)
        runs = _runs_for(closed)
        if runs is None:
            return None
    if len(runs) != expected_count:
        return None

    # Convert crop-pixel rects → full-image normalized sub-ROIs, padded by
    # `inset` on each side to keep some whitespace around each glyph.
    subs = []
    for (x0, x1) in runs:
        w_px = x1 - x0
        pad_x = max(1, int(w_px * inset))
        pad_y = max(1, int(ch * inset))
        px0 = max(0, x0 - pad_x)
        px1 = min(cw, x1 + pad_x)
        py0 = pad_y
        py1 = ch - pad_y
        subs.append([
            (ax + px0) / Wf,
            (ay + py0) / Hf,
            (px1 - px0) / Wf,
            (py1 - py0) / Hf,
        ])
    return subs


def build_digit_sub_rois(img_path, base_roi, expected_count, inset=0.10,
                         auto_detect=True, log=None, label=""):
    """Build normalized sub-ROIs for per-digit OCR.

    When `auto_detect` is True (default), tries to locate each digit's
    bounding box inside `base_roi` via vertical projection so small
    miscalibrations of the outer ROI are self-corrected. Falls back to
    equal subdivision when detection fails or finds the wrong number of
    runs. Returns exactly `expected_count` sub-ROIs either way.

    When `log` is provided, logs which path (auto-detect vs fallback) was
    taken — useful during calibration to tell whether the projection is
    actually helping or silently falling through to equal subdivision.
    """
    if not base_roi or expected_count <= 0:
        return []
    if auto_detect:
        detected = _auto_detect_digit_sub_rois(img_path, base_roi,
                                               expected_count, inset)
        if detected is not None:
            if log is not None:
                log.debug("build_digit_sub_rois[%s]: auto-detect OK (%d digits)",
                          label, expected_count)
            return detected
        if log is not None:
            log.debug("build_digit_sub_rois[%s]: auto-detect failed → "
                      "equal subdivision", label)
    return _equal_subdivide_roi(base_roi, expected_count, inset)


def _ocr_digit_upscaled(ocr, img_path, sub_roi, factor, save_to=None):
    """Crop `sub_roi` out of `img_path`, upscale it by `factor`× with cubic
    interpolation, write to a temp file, and run single-digit OCR on the
    upscaled crop. Optionally also save the upscaled crop to `save_to`
    for debugging. Returns the single-digit string (or "" on failure).

    Upscaling addresses Vision's minimum-feature-size behaviour: a tight
    7-segment digit crop can be below the recognizer's threshold, so
    enlarging 2–4× with smooth interpolation gives Vision a bigger glyph
    on similarly-blurred edges, which it handles far better than the
    pixel-hinted original.

    When digit mode (single-character) returns nothing, a line-mode
    fallback reruns OCR on the same upscaled crop via Vision's line
    recognizer (which uses both .fast AND .accurate and is more tolerant
    of isolated glyphs) and takes the first digit of the result. This
    catches cases where Vision refuses to emit anything for a lone
    character in digit mode but happily reads it in line mode.
    """
    img = cv2.imread(img_path)
    if img is None:
        return ""
    H, W = img.shape[:2]
    x, y, w, h = norm_to_abs(sub_roi, W, H)
    if w <= 0 or h <= 0:
        return ""
    # Shrink 10% on each side (inward) before cropping. Defends against
    # user-calibrated ROIs that slightly overlap neighbouring digits;
    # without this, each crop contains a sliver of the next digit's edge
    # and Vision sees "0|0|0|" instead of a clean "0", which throws off
    # the recognizer even under the 3x-tiling trick below.
    trim_x = int(w * 0.10)
    trim_y = int(h * 0.05)
    x2 = x + trim_x
    y2 = y + trim_y
    w2 = max(1, w - 2 * trim_x)
    h2 = max(1, h - 2 * trim_y)
    crop = img[y2:y2 + h2, x2:x2 + w2]
    if crop.size == 0:
        return ""
    new_w = max(1, int(w2 * factor))
    new_h = max(1, int(h2 * factor))
    up = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    # Binarize: 7-segment glyphs are dark-ish ink on gray LCD background, a
    # palette very different from printed text Vision was trained on.
    # Otsu threshold flips it to stark black-on-white, which matches the
    # training distribution and dramatically improves recognition.
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY) if up.ndim == 3 else up
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # After Otsu, "ink" is whichever class is the minority. Our LCD glyphs
    # are darker than the background, so after THRESH_BINARY with Otsu the
    # ink becomes 0 (black), which is what we want for black-on-white
    # output. If Otsu happens to produce the opposite polarity (white ink
    # on black background), invert so we always feed Vision black-on-white.
    if bw.mean() < 127:
        bw = cv2.bitwise_not(bw)
    up3 = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    # TILE 3 copies side-by-side with small gaps on a white canvas.
    # Apple Vision's text DETECTION stage treats a single isolated glyph
    # as noise; three identical copies look like a number and activate
    # the recognizer. The Swift digit-mode extractor grabs the first
    # character — all three copies are identical so first == correct.
    copies = 3
    gap_px = max(4, new_w // 6)
    margin_px = max(4, new_h // 6)
    canvas_w = copies * new_w + (copies - 1) * gap_px + 2 * margin_px
    canvas_h = new_h + 2 * margin_px
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    for i in range(copies):
        x0 = margin_px + i * (new_w + gap_px)
        canvas[margin_px:margin_px + new_h, x0:x0 + new_w] = up3
    up = canvas
    temp_path = img_path + ".digit.jpg"
    cv2.imwrite(temp_path, up)
    if save_to is not None:
        ensure_dir(os.path.dirname(save_to))
        cv2.imwrite(save_to, up)
    result = ocr._run(temp_path, [0.0, 0.0, 1.0, 1.0], "full")
    if not result:
        line = ocr.read_line(temp_path, [0.0, 0.0, 1.0, 1.0]) or ""
        digits = "".join(c for c in line if c.isdigit())
        if digits:
            result = digits[0]
    return result


def read_region_per_digit(ocr, img_path, base_roi, digit_count, inset=0.10,
                          auto_detect=True, upscale=1,
                          crops_dir=None, crops_prefix=None, log=None):
    """OCR a line region digit-by-digit and return the concatenated string.

    Builds sub-ROIs (auto-detected when possible, else equal subdivision),
    calls the single-digit OCR mode on each, and joins the outputs. More
    robust than line OCR for LCDs where Vision's line recognizer drops
    narrow glyphs or flips rotation-ambiguous small digits — every sub-ROI
    is a one-character classification with no line-segmentation involved.

    `upscale` (default 1) scales each sub-ROI crop by that factor before
    OCR — useful when Vision's text detector ignores crops below its
    minimum-feature-size threshold.

    `crops_dir` + `crops_prefix`: when set, write each per-digit input
    crop to `{crops_dir}/{crops_prefix}_d{i}.jpg` for visual debugging.
    `log`: when set, info-log each call's sub-ROI coords and OCR result
    so the text log can be cross-referenced with the saved crops.

    Returns "" (not None) if the ROI is empty or digit_count <= 0, so the
    downstream concat / regex match treats it as a failed read rather than
    a crash. Each digit that OCR couldn't read contributes an empty string
    to the join, which naturally shortens the output and fails the strict
    regex on the total/flow parsers.
    """
    if not base_roi or digit_count <= 0:
        return ""
    subs = build_digit_sub_rois(img_path, base_roi, digit_count, inset,
                                auto_detect, log=log, label=crops_prefix or "")
    digits = []
    for i, sub in enumerate(subs):
        save_to = None
        if crops_dir is not None and crops_prefix is not None:
            save_to = os.path.join(crops_dir, f"{crops_prefix}_d{i}.jpg")
        if upscale > 1:
            digit = _ocr_digit_upscaled(ocr, img_path, sub, upscale,
                                        save_to=save_to)
        else:
            digit = ocr._run(img_path, sub, "full") or ""
            if not digit:
                # Line-mode fallback: Vision's line recognizer sometimes
                # finds glyphs the single-digit recognizer refuses to emit.
                line = ocr.read_line(img_path, sub) or ""
                digits_only = "".join(c for c in line if c.isdigit())
                if digits_only:
                    digit = digits_only[0]
            # Save the raw (un-upscaled) crop when requested, so crops on
            # disk always reflect what Vision saw regardless of upscale.
            if save_to is not None:
                img = cv2.imread(img_path)
                if img is not None:
                    H, W = img.shape[:2]
                    x, y, w, h = norm_to_abs(sub, W, H)
                    if w > 0 and h > 0:
                        crop = img[y:y + h, x:x + w]
                        if crop.size > 0:
                            ensure_dir(os.path.dirname(save_to))
                            cv2.imwrite(save_to, crop)
        if log is not None:
            log.debug("per-digit[%s d%d] roi=[%.4f,%.4f,%.4f,%.4f] → %r",
                      crops_prefix or "?", i, sub[0], sub[1], sub[2], sub[3], digit)
        digits.append(digit or "")
    return "".join(digits)


def apply_ocr_preprocess(src_path, dst_path, mode):
    """Apply optional contrast/sharpening preprocessing to an image before
    it's fed to Apple Vision. Returns True if a new file was written at
    dst_path, False if the mode is unrecognized or the source couldn't be
    loaded (caller should fall back to the original image in that case).

    Supported modes:
      - "clahe": Contrast Limited Adaptive Histogram Equalization (grayscale).
        Locally stretches contrast without blowing out highlights. Good for
        7-segment LCDs where a narrow "1" glyph can be lower contrast than
        its taller-stroke neighbours and get dropped by Vision's recognizer.
    """
    if mode == "clahe":
        img = cv2.imread(src_path)
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        out = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(dst_path, out)
        return True
    return False
