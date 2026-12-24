"""Seven-segment digits: classify one cell, read a row of cells."""
from __future__ import annotations

import os

import cv2
import numpy as np

from .config import flow_tracked
from .util import ensure_dir, norm_to_abs


def is_valid_digital_view(raw_total, raw_flow, cfg):
    """Cheap pre-validator: does this capture *look* like the numeric view?

    Runs before the stricter regex parse so the diagnostic views (no digits, or
    too few) are rejected without paying for a float() / retry-logic round-trip.
    The total line must contain at least `digital_min_digits` digit characters.

    The flow line is optional: some installations have flash glare that forces
    camera alignment to favour a clean total line at the expense of the flow
    line. When `digital_flow_roi` is empty, flow isn't captured or validated
    here, and `raw_flow` is expected to be None.
    """
    if raw_total is None:
        return False
    total_digits = sum(1 for c in raw_total if c.isdigit())
    if total_digits < cfg.digital_min_digits:
        return False
    # Flow is tracked when EITHER the legacy single-ROI or the per-digit
    # list is configured. Only one of the two is ever populated per
    # calibration session, so checking both covers both modes.
    if flow_tracked(cfg):
        if raw_flow is None:
            return False
        flow_digits = sum(1 for c in raw_flow if c.isdigit())
        if flow_digits < 2:  # flow is at minimum "X.YYY" — 4 digits, but accept minor misses
            return False
    return True


def read_region_individual_digits(ocr, img_path, digit_rois, upscale=1,
                                  crops_dir=None, crops_prefix=None, log=None,
                                  cached_img=None):
    """OCR each ROI in `digit_rois` independently and return the
    concatenation. Unlike `read_region_per_digit`, no subdivision or
    auto-detection happens — each ROI is treated as a user-placed
    single-digit cell with whatever padding the user chose. This is the
    right mode when digits aren't evenly spaced in a base ROI (e.g. a
    mix of wide "8" and narrow "1" glyphs on a 7-segment display where
    any single enclosing box necessarily distributes the spacing
    wrongly).

    Each ROI is OCR'd via `_ocr_digit_upscaled` when `upscale > 1`
    (which also has the line-mode fallback) or `ocr._run` directly
    otherwise. Per-digit logging + debug-crop saving mirror the
    subdivision path so calibration can be cross-referenced the same way.
    """
    if not digit_rois:
        return "", []
    digits = []
    for i, sub in enumerate(digit_rois):
        save_to = None
        if crops_dir is not None and crops_prefix is not None:
            save_to = os.path.join(crops_dir, f"{crops_prefix}_d{i}.jpg")
        # Classical 7-segment pattern classifier — the only path. Reads
        # hollow 7-segment glyphs reliably (which Vision systematically
        # mis-reads as "1"s) and, crucially, returns "" when it's
        # uncertain. Previous versions fell back to Apple Vision on
        # empty 7seg output, but Vision would HALLUCINATE plausible-
        # looking digits for clipped / partial crops (e.g. emit "1" for
        # a crop showing only one vertical edge), which then passed
        # through parsing and produced wrong totals. An empty read
        # failing the regex → retry → we get a clean frame eventually
        # is strictly better than a confidently-wrong digit going live.
        digit = _classify_7seg_from_path(img_path, sub, save_to=save_to,
                                         img=cached_img)
        if log is not None:
            log.debug("individual[%s d%d] roi=[%.4f,%.4f,%.4f,%.4f] → %r",
                      crops_prefix or "?", i,
                      sub[0], sub[1], sub[2], sub[3], digit)
        digits.append(digit or "")
    return "".join(digits), list(digits)

# Canonical 7-segment patterns. Segment order:
#   (top, top-right, bottom-right, bottom, bottom-left, top-left, middle).
# This is a CLASSICAL OCR approach for seven-segment LCDs — it doesn't
# depend on Apple Vision's text recognizer, which struggles with hollow
# 7-segment glyphs (the vertical strokes of a "0" are read as "|||" →
# "111", and Vision sometimes refuses to emit anything at all on isolated
# single-character crops).
_SEVEN_SEG_PATTERNS = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}


def _ink_fraction(bw, y0, y1, x0, x1):
    """Fraction of INK pixels (0 = ink, 255 = background) in the rect."""
    y0 = max(0, int(y0)); y1 = min(bw.shape[0], int(y1))
    x0 = max(0, int(x0)); x1 = min(bw.shape[1], int(x1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = bw[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0
    return float((region == 0).sum()) / region.size


def _drop_decimal_point(crop_bw):
    """Erase the LCD's decimal point from a binarized cell (0 = ink).

    The point sits at a digit's foot, 1-3 px from a lit bottom-left segment.
    The dilation in `_isolate_main_digit` merged the two, which stretched the
    glyph box below the baseline: the bottom-bar probe then covered empty rows
    and 0, 2, 6 and 8 became unreadable (682 of 685 parse failures, Nov-Dec
    2026), or an 8 came out as a 3. A point is a compact blob low in the cell
    and off to one side; a segment is far longer.
    """
    h, w = crop_bw.shape
    num, labels, stats, centers = cv2.connectedComponentsWithStats(255 - crop_bw, connectivity=8)
    if num <= 2:
        return crop_bw      # nothing but (at most) the digit itself
    out = crop_bw
    for i in range(1, num):
        if max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) > 0.22 * h:
            continue
        cx, cy = centers[i]
        if cy > 0.70 * h and not 0.25 * w < cx < 0.75 * w:
            if out is crop_bw:
                out = crop_bw.copy()
            out[labels == i] = 255
    return out


def _isolate_main_digit(crop_bw):
    """Return a version of `crop_bw` where only the largest ink CLUSTER
    (the real digit) is preserved; neighbouring-digit slivers and
    isolated noise blobs elsewhere in the crop are erased. The result
    is CROPPED to the cluster's bounding box so segment-position math
    in `classify_7seg` aligns regardless of where the digit sat in the
    original crop.

    7-segment glyphs are made of multiple disconnected strokes (e.g. a
    "0" has no pixel-level connection between its six segments), so a
    naive connected-components pass would find each stroke as a
    separate component. We dilate the binary-inverse by a small kernel
    before labelling so nearby strokes merge into one cluster — a
    single "digit blob" — and the largest blob wins. The mask is then
    projected back onto the ORIGINAL (un-dilated) crop so segment-ink
    fractions stay accurate.

    Returns None if no ink meets the minimum size threshold.
    """
    crop_bw = _drop_decimal_point(crop_bw)
    h_crop, w_crop = crop_bw.shape
    inv = 255 - crop_bw
    # Dilate by ~15% of the crop's smaller dimension — enough to bridge
    # the typical gap between adjacent 7-segment strokes without bridging
    # the gap to a neighbouring digit's ROI bleed. The height bounds it from
    # below: a cell a few px narrower must not drop the kernel to a size that
    # leaves a "0" in pieces.
    k = max(3, min(h_crop, w_crop) // 7, h_crop // 13)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dilated = cv2.dilate(inv, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
    if num <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return None
    main = int(np.argmax(areas)) + 1
    if stats[main, cv2.CC_STAT_AREA] < 8:
        return None
    x = int(stats[main, cv2.CC_STAT_LEFT])
    y = int(stats[main, cv2.CC_STAT_TOP])
    w = int(stats[main, cv2.CC_STAT_WIDTH])
    h = int(stats[main, cv2.CC_STAT_HEIGHT])
    # Build the cluster mask, but apply it to the ORIGINAL (un-dilated)
    # ink pixels so segment-ink fractions reflect real stroke coverage.
    mask = (labels == main)
    isolated = np.full_like(crop_bw, 255)
    isolated[mask & (crop_bw == 0)] = 0
    isolated = isolated[y:y + h, x:x + w]
    return isolated

SEVEN_SEG_THRESHOLD = 0.20

# Ink fractions inside this open band are neither clearly lit nor clearly
# dark; the digit is reported unreadable ("") instead of guessed. Measured on
# 616 numeric frames from the live meter (2026-11-04): unlit segments peak at
# 0.061, lit segments bottom out at 0.375.
SEVEN_SEG_AMBIGUOUS = (0.10, 0.30)


def classify_7seg(crop_bw, threshold=SEVEN_SEG_THRESHOLD,
                  ambiguous=SEVEN_SEG_AMBIGUOUS):
    """Classify a binarized single-digit crop via 7-segment pattern lookup.

    `crop_bw` is uint8 grayscale with 0 = ink and 255 = background. The
    function first isolates the LARGEST ink component (erasing any
    neighbouring-digit slivers that bled in from an overlapping ROI)
    and crops to its bounding box, then measures ink fraction in each
    of seven segment regions relative to that bounding box.

    The vertical-segment probes deliberately stay clear of the rows where the
    horizontal bars sit (top 0–18 %, middle 42–58 %, bottom 82–100 %). The
    previous probes spanned rows 10–48 % / 52–90 % and caught the left ends
    of the top and middle bars, so a "3" read 0.13–0.21 ink in the top-left
    probe against a 0.18 threshold and came out as "9" on ~16 % of frames
    (the +60 L / +600 L misreads that trapped prev_total, 2026-10/11).

    Returns a single-char digit string, or "" if no ink is present, the
    crop is too small, any segment is ambiguous, or the detected pattern
    isn't a valid digit.
    """
    if crop_bw is None or crop_bw.size == 0:
        return ""
    h, w = crop_bw.shape
    if h < 8 or w < 4:
        return ""
    if int((crop_bw == 0).sum()) < 4:
        return ""

    # Isolate just the main digit component and size segment regions off
    # its bounding box. This is what makes the classifier robust to
    # neighbour-digit bleed on overlapping user calibrations.
    isolated = _isolate_main_digit(crop_bw)
    if isolated is None:
        return ""
    ih, iw = isolated.shape
    if ih < 8 or iw < 2:
        return ""

    # If the component is distinctly TALLER than WIDE by a large margin,
    # it's almost certainly a "1" — only the two right-side vertical
    # strokes are drawn. Threshold at 3.5 so "3" / "7" (h/w ≈ 2.3 for a
    # standard 7-segment font) aren't misclassified as "1".
    if ih > 0 and iw > 0 and ih / iw >= 3.5:
        return "1"

    y0, y1 = 0, ih
    x0, x1 = 0, iw
    top_band    = (y0,                  y0 + int(ih * 0.18))
    middle_band = (y0 + int(ih * 0.42), y0 + int(ih * 0.58))
    bottom_band = (y0 + int(ih * 0.82), y1)
    left_col    = (x0,                  x0 + int(iw * 0.30))
    right_col   = (x0 + int(iw * 0.70), x1)
    upper_half  = (y0 + int(ih * 0.20), y0 + int(ih * 0.38))
    lower_half  = (y0 + int(ih * 0.62), y0 + int(ih * 0.80))
    inner_x     = (x0 + int(iw * 0.30), x0 + int(iw * 0.70))

    segs = (
        _ink_fraction(isolated, *top_band,    *inner_x),
        _ink_fraction(isolated, *upper_half,  *right_col),
        _ink_fraction(isolated, *lower_half,  *right_col),
        _ink_fraction(isolated, *bottom_band, *inner_x),
        _ink_fraction(isolated, *lower_half,  *left_col),
        _ink_fraction(isolated, *upper_half,  *left_col),
        _ink_fraction(isolated, *middle_band, *inner_x),
    )
    if ambiguous is not None:
        lo, hi = ambiguous
        if any(lo < v < hi for v in segs):
            return ""
    bits = tuple(1 if v > threshold else 0 for v in segs)
    return _SEVEN_SEG_PATTERNS.get(bits, "")


def _classify_7seg_from_path(img_path, sub_roi, save_to=None, img=None):
    """Crop `sub_roi` out of the full image and run the 7-segment
    classifier. `img` may be a pre-loaded BGR ndarray; when supplied we
    skip the `cv2.imread` step entirely. Passing the image in is the
    right move when classifying many digits from the same frame — a
    typical cycle does ~14 classifications, and loading the JPEG once
    per attempt instead of per-digit avoids ~40 redundant disk reads
    and JPEG decodes per cycle.

    Returns a single-char digit or "".

    If `save_to` is set, writes the binarized single-digit crop there so
    the debug overlay can show what the classifier saw.
    """
    if img is None:
        img = cv2.imread(img_path)
    if img is None:
        return ""
    H, W = img.shape[:2]
    x, y, w, h = norm_to_abs(sub_roi, W, H)
    if w <= 0 or h <= 0:
        return ""
    # Minimal inside-trim so a slightly-overlapping user calibration
    # doesn't bleed a neighbouring digit's edge into the crop, but
    # large enough to keep the glyph's own outer strokes inside. For
    # 7-segment glyphs the outer strokes sit right at the cell edge, so
    # aggressive trimming (e.g. 10%+) risks clipping a "0"'s left
    # vertical stroke and collapsing the pattern to "7".
    trim_x = int(w * 0.04)
    trim_y = int(h * 0.04)
    x2 = x + trim_x
    y2 = y + trim_y
    w2 = max(1, w - 2 * trim_x)
    h2 = max(1, h - 2 * trim_y)
    crop = img[y2:y2 + h2, x2:x2 + w2]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Make sure ink is 0 and background is 255 regardless of Otsu polarity.
    if bw.mean() < 127:
        bw = cv2.bitwise_not(bw)
    if save_to is not None:
        ensure_dir(os.path.dirname(save_to))
        cv2.imwrite(save_to, bw)
    return classify_7seg(bw)
