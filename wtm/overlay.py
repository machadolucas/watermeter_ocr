"""Debug pictures."""
from __future__ import annotations

from datetime import datetime

import cv2


def _draw_label(img, text, org, scale, color, thickness, outline_thickness):
    # draw a black outline (stroke) for readability, then the colored text
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def _overlay_base(img, cfg, aligned_ok):
    """Shared overlay preamble: copy, compute scales, stamp timestamp and
    alignment-tinted status. Returns (ov, fs, th, o_th, box_th, status_color).
    Used by both the mechanical and digital draw_overlays_* helpers.

    Timestamp is drawn at the BOTTOM-LEFT so it doesn't collide with a
    failure banner rendered later in draw_overlays_digital (the banner sits
    at the top of the image)."""
    ov = img.copy()
    H = ov.shape[0]
    fs = cfg.overlay_font_scale * (H / 480.0)
    th = int(cfg.overlay_font_thickness)
    o_th = int(cfg.overlay_outline_thickness)
    box_th = int(cfg.overlay_line_thickness)
    status_color = (0, 255, 0) if aligned_ok else (0, 0, 255)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _draw_label(ov, timestamp, (10, H - int(8 * fs)), fs * 0.6,
                (255, 255, 255), th, o_th)
    return ov, fs, th, o_th, box_th, status_color


def draw_overlays(img, digits_rois_abs, per_digit_vals, dials_abs, dial_vals, dial_confidences,
                  out_path, aligned_ok, cfg, center_offsets=None, resolved_digits=None):
    ov, fs, th, o_th, box_th, color_digits = _overlay_base(img, cfg, aligned_ok)

    # Digit boxes + labels
    for i, (x, y, w, h) in enumerate(digits_rois_abs):
        cv2.rectangle(ov, (x, y), (x + w, y + h), color_digits, box_th)
        if i < len(per_digit_vals):
            # Show raw OCR value, or fall back to resolved digit if OCR failed
            val = per_digit_vals[i]
            if val in (None, ""):
                # Fall back to resolved digit if available
                val = resolved_digits[i] if resolved_digits and i < len(resolved_digits) else None
            if val is not None:
                _draw_label(ov, f"{val}",
                            (x, max(12, y - 4)), fs, color_digits, th, o_th)

    # Dial boxes + labels with confidence-based coloring
    for i, (x, y, w, h) in enumerate(dials_abs):
        # Color based on confidence: green (high) -> yellow (medium) -> red (low)
        if i < len(dial_confidences):
            conf = dial_confidences[i]
            if conf > 0.7:
                color_dials = (0, 255, 0)  # green
            elif conf > 0.4:
                color_dials = (0, 255, 255)  # yellow
            else:
                color_dials = (0, 0, 255)  # red
        else:
            color_dials = (255, 0, 255)  # magenta (no confidence info)
        
        cv2.rectangle(ov, (x, y), (x + w, y + h), color_dials, box_th)
        
        # Draw center crosshair if we have offset info
        if center_offsets and i < len(center_offsets):
            dx, dy = center_offsets[i]
            cx_abs = int(x + w/2 + dx)
            cy_abs = int(y + h/2 + dy)
            cross_size = 5
            cv2.line(ov, (cx_abs - cross_size, cy_abs), (cx_abs + cross_size, cy_abs), (255, 255, 255), 1)
            cv2.line(ov, (cx_abs, cy_abs - cross_size), (cx_abs, cy_abs + cross_size), (255, 255, 255), 1)
        
        # Label with value and confidence
        if i < len(dial_vals):
            label_text = f"{dial_vals[i]:.2f}"
            if i < len(dial_confidences):
                label_text += f" ({dial_confidences[i]:.0%})"
            
            # Position labels to avoid overlap:
            # - Middle-left dial (index 1): bottom-left, outside the dial box
            # - Middle-right dial (index 2): bottom-right, outside the dial box  
            # - Other dials: above the dial (default)
            num_dials = len(dials_abs)
            if num_dials == 4 and (i == 2 or i == 3):
                # Bottom-left of dial: text right-aligned to left edge of box
                text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, th)[0]
                label_x = x - text_size[0] - 4
                label_y = y + h - 4
                _draw_label(ov, label_text, (label_x, label_y), fs * 0.7, color_dials, th, o_th)
            elif num_dials == 4 and (i == 1 or i == 0):
                # Bottom-right of dial: text left-aligned to right edge of box
                label_x = x + w + 4
                label_y = y + h - 4
                _draw_label(ov, label_text, (label_x, label_y), fs * 0.7, color_dials, th, o_th)
            else:
                # Default: above the dial
                _draw_label(ov, label_text,
                            (x, max(12, y - 4)), fs * 0.7, color_dials, th, o_th)

    if out_path:
        cv2.imwrite(out_path, ov)
    return ov


def draw_overlays_digital(img, total_roi_abs, flow_roi_abs,
                          raw_total_str, raw_flow_str,
                          parsed_total, parsed_flow,
                          aligned_ok, cfg, reason=None,
                          out_path=None, log=None,
                          total_int_roi_abs=None, total_frac_roi_abs=None,
                          raw_total_int_str=None, raw_total_frac_str=None,
                          total_int_digits_abs=None, total_frac_digits_abs=None,
                          flow_digits_abs=None,
                          total_int_digits_chars=None,
                          total_frac_digits_chars=None,
                          flow_digits_chars=None):
    """Overlay for digital LCD meters: one rectangle per configured digit
    ROI, with the recognised digit drawn just outside the box — above for
    total-line digits (int + frac), below for flow-line digits so the
    labels don't collide with each other or with the box they belong to.
    Legacy enclosing ROIs (single-ROI mode, split-ROI enclosing boxes)
    are still drawn as faint outlines so calibration remains visible, but
    without any labels.

    `total_int_digits_chars` / `total_frac_digits_chars` / `flow_digits_chars`
    are per-digit lists of single-char recognition results, same length as
    the corresponding `*_digits_abs` rect lists. A position that OCR
    couldn't read is "" and rendered as a dim "?".

    `reason` is an optional failure tag; when set (and not "ok"), a
    coloured banner is drawn across the top so a rejected cycle looks
    visibly different from a successful one.
    """
    ov, fs, th, o_th, box_th, status = _overlay_base(img, cfg, aligned_ok)
    dim_gray = (140, 140, 140)

    def _faint_outline(roi_abs):
        if roi_abs is None or len(roi_abs) != 4:
            return
        x, y, w, h = roi_abs
        cv2.rectangle(ov, (x, y), (x + w, y + h), dim_gray, 1)

    def _draw_digit_boxes(rects, chars, position):
        """Draw boxes + per-digit labels. `position` is 'above' (label sits
        just above the box, for total digits) or 'below' (for flow)."""
        if not rects:
            return
        chars = chars or []
        for i, (x, y, w, h) in enumerate(rects):
            cv2.rectangle(ov, (x, y), (x + w, y + h), status, box_th)
            ch = chars[i] if i < len(chars) and chars[i] else ""
            label = ch if ch else "?"
            label_color = status if ch else (80, 80, 255)
            tsz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                  fs * 0.9, th)[0]
            tx = x + (w - tsz[0]) // 2
            if position == "above":
                ty = max(tsz[1] + 2, y - 6)
            else:
                ty = min(ov.shape[0] - 4, y + h + tsz[1] + 6)
            _draw_label(ov, label, (tx, ty), fs * 0.9, label_color, th, o_th)

    # Faint enclosing outlines so the user can still see what they
    # calibrated, but without any labels cluttering the image.
    _faint_outline(total_roi_abs)
    _faint_outline(total_int_roi_abs)
    _faint_outline(total_frac_roi_abs)
    _faint_outline(flow_roi_abs)

    # Per-digit boxes with the classified digit above (total) or below (flow).
    _draw_digit_boxes(total_int_digits_abs, total_int_digits_chars, "above")
    _draw_digit_boxes(total_frac_digits_abs, total_frac_digits_chars, "above")
    _draw_digit_boxes(flow_digits_abs, flow_digits_chars, "below")

    if reason and reason != "ok":
        # BGR. Failure banner helps during debugging — e.g. "all cycles giving
        # up" is visually distinct from "service is up and reading normally".
        banner_color = {
            "wrong_view":      (30, 30, 200),    # red
            "parse_failed":    (30, 140, 230),   # orange
            "validate_failed": (30, 180, 230),   # yellow-orange
            "no_frame":        (100, 100, 100),  # gray
        }.get(reason, (30, 30, 200))
        banner_h = max(20, int(28 * fs))
        cv2.rectangle(ov, (0, 0), (ov.shape[1], banner_h), banner_color, -1)
        _draw_label(ov, f"REJECTED: {reason}", (8, int(20 * fs)),
                    fs * 0.85, (255, 255, 255), th, o_th)

    if out_path:
        try:
            cv2.imwrite(out_path, ov)
        except Exception as e:
            if log is not None:
                log.warning("Failed to save overlay to %s: %s", out_path, e)
    return ov
