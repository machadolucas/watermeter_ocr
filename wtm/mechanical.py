"""Odometer + dial meters: needles, rolling digits and their main loop."""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np

from .capture import capture_frame
from .gate import effective_big_jump_guard
from .overlay import draw_overlays
from .util import _in_window_local, clip01, ensure_dir, norm_to_abs, save_json


def circular_blend(a, b, alpha, period=10.0):
    """Weighted blend of two values on a circular scale [0, period).

    Avoids the failure mode of a linear blend across the wrap boundary
    (e.g. linear 0.7*9.9 + 0.3*0.1 = 6.96, circular ≈ 9.96).
    alpha is the weight of `a`; (1-alpha) is the weight of `b`.
    """
    ta = 2.0 * math.pi * (a % period) / period
    tb = 2.0 * math.pi * (b % period) / period
    x = alpha * math.cos(ta) + (1.0 - alpha) * math.cos(tb)
    y = alpha * math.sin(ta) + (1.0 - alpha) * math.sin(tb)
    theta = math.atan2(y, x)
    return (theta * period / (2.0 * math.pi)) % period


def circular_dist(a, b, period=10.0):
    """Shortest distance on a circular scale [0, period)."""
    d = abs(a - b) % period
    return min(d, period - d)


def detect_dial_markings(roi_img, cx, cy, radius):
    """
    Detect the 0 and 5 markings on the dial to validate rotation.
    Returns (rotation_offset_deg, marking_confidence) or (0.0, 0.0) if detection fails.

    The markings should sit at -90° (top, 0) and +90° (bottom, 5) from the true
    dial center. If the dial face is rotated relative to the ROI (camera tilt,
    loose sensor mount) the marking centroids fall at slightly different angles;
    the returned `rotation_offset_deg` is the mean deviation, signed.
    """
    hh, ww = roi_img.shape[:2]
    sample_radius = radius * 0.85

    # Expected (digit, expected_angle_deg, sample_px, sample_py)
    positions = [
        ("0", -90.0, cx, cy - sample_radius),  # top
        ("5",  90.0, cx, cy + sample_radius),  # bottom
    ]

    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    detections = []  # (expected_angle_deg, actual_angle_deg)

    for _digit, expected_angle, px, py in positions:
        sample_size = int(radius * 0.15)
        x1 = max(0, int(px - sample_size))
        x2 = min(ww, int(px + sample_size))
        y1 = max(0, int(py - sample_size))
        y2 = min(hh, int(py + sample_size))
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue

        sample = gray[y1:y2, x1:x2]
        _, thresh = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Use the centroid of the largest dark blob as the marking position.
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M['m00'] <= 0:
            continue
        actual_px = x1 + M['m10'] / M['m00']
        actual_py = y1 + M['m01'] / M['m00']
        actual_angle = math.degrees(math.atan2(actual_py - cy, actual_px - cx))
        detections.append((expected_angle, actual_angle))

    if not detections:
        return (0.0, 0.0)

    # Mean signed angular deviation, wrapped to [-180, 180].
    offsets = [((act - exp + 180.0) % 360.0) - 180.0 for exp, act in detections]
    rotation_offset = sum(offsets) / len(offsets)
    confidence = len(detections) / 2.0  # 0.5 for one mark, 1.0 for both
    return (rotation_offset, confidence)


def detect_needle_center(roi_img):
    """
    Detect center by analyzing the red needle's thick end (drop shape).
    The needle is thickest at the center pivot point.
    Returns (cx, cy, confidence) or None if detection fails.
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    # Detect red needle
    m = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    m = cv2.medianBlur(m, 5)
    
    # Use morphological operations to find the thickest part
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    
    # Find contours
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    
    cnt = max(cs, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 10:
        return None
    
    # Find the point on the contour with maximum local thickness
    # Use distance transform to find thickest region
    dist_transform = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    
    # Find the maximum value (thickest point)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist_transform)
    
    if max_val < 2.0:  # Needle too thin
        return None
    
    cx, cy = max_loc[0], max_loc[1]
    
    # Confidence based on thickness and contour size
    area = cv2.contourArea(cnt)
    roi_area = roi_img.shape[0] * roi_img.shape[1]
    area_ratio = area / roi_area
    
    # Good needle should be 1-5% of ROI area
    if 0.01 < area_ratio < 0.10:
        confidence = 0.9
    else:
        confidence = 0.6
    
    return (cx, cy, confidence)


def detect_dial_center(roi_img):
    """
    Detect the actual center of the dial face using multiple methods.
    Priority: needle center > Hough circles > dial markings > geometric center
    Returns (cx, cy, radius, confidence) or None if detection fails.
    """
    hh, ww = roi_img.shape[:2]
    default_radius = min(ww, hh) / 2.0
    
    # Method 1: Detect center from needle's thick end (most reliable for drop-shaped needles)
    needle_result = detect_needle_center(roi_img)
    if needle_result is not None:
        cx, cy, conf = needle_result
        return (cx, cy, default_radius * 0.8, conf)
    
    # Method 2: Try Hough circles (dial face detection)
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=20,
        param1=50,
        param2=30,
        minRadius=int(min(roi_img.shape[:2]) * 0.3),
        maxRadius=int(min(roi_img.shape[:2]) * 0.6)
    )
    
    if circles is not None:
        # OpenCV 5 returns (N, 3), while older releases returned (1, N, 3).
        circle_candidates = np.asarray(circles).reshape(-1, 3)
    else:
        circle_candidates = np.empty((0, 3))

    if len(circle_candidates) > 0:
        # Take the most prominent circle
        circle = circle_candidates[0]
        cx, cy, radius = circle[0], circle[1], circle[2]
        
        # Try to validate/refine using dial markings
        rotation_offset, marking_conf = detect_dial_markings(roi_img, cx, cy, radius)
        
        # Confidence for circle detection
        confidence = 0.6 + 0.2 * marking_conf  # 0.6-0.8 range (lower than needle method)
        return (cx, cy, radius, confidence)
    
    # Fallback: use geometric center with low confidence
    return (ww / 2.0, hh / 2.0, default_radius, 0.3)


def detect_needle_by_color(roi_img, cx, cy):
    """
    Detect red needle using color segmentation.
    Returns (angle, confidence) or None if detection fails.
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255)) | cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    m = cv2.medianBlur(m, 5)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_DILATE, k, iterations=1)
    
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    
    cnt = max(cs, key=cv2.contourArea)
    M = cv2.moments(cnt)
    if M['m00'] == 0:
        return None
    
    px, py = M['m10'] / M['m00'], M['m01'] / M['m00']
    ang = math.degrees(math.atan2(py - cy, px - cx))
    
    # Confidence based on contour area relative to expected needle size
    area = cv2.contourArea(cnt)
    roi_area = roi_img.shape[0] * roi_img.shape[1]
    area_ratio = area / roi_area
    confidence = min(1.0, area_ratio * 50.0)  # heuristic: needle should be ~2% of ROI
    
    return (ang, confidence)


def detect_needle_by_lines(roi_img, cx, cy):
    """
    Detect needle using Hough line detection on edges.
    Returns (angle, confidence) or None if detection fails.
    """
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=20,
        minLineLength=int(min(roi_img.shape[:2]) * 0.2),
        maxLineGap=10
    )
    
    if lines is None or len(lines) == 0:
        return None

    # OpenCV 5 returns (N, 4), while older releases returned (N, 1, 4).
    line_candidates = np.asarray(lines).reshape(-1, 4)
    
    # Find line closest to passing through center
    best_angle = None
    best_score = float('inf')
    
    for line in line_candidates:
        x1, y1, x2, y2 = line
        # Calculate distance from line to center
        line_vec = np.array([x2 - x1, y2 - y1])
        line_len = np.linalg.norm(line_vec)
        if line_len < 1:
            continue
        
        # Point-to-line distance
        point_vec = np.array([cx - x1, cy - y1])
        # Use 3D vectors for cross product to avoid NumPy 2.0 deprecation warning
        line_vec_3d = np.array([line_vec[0], line_vec[1], 0])
        point_vec_3d = np.array([point_vec[0], point_vec[1], 0])
        cross = abs(np.cross(line_vec_3d, point_vec_3d)[2])
        dist = cross / line_len
        
        if dist < best_score:
            best_score = dist
            # Calculate angle from center to line midpoint
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            best_angle = math.degrees(math.atan2(my - cy, mx - cx))
    
    if best_angle is None:
        return None
    
    # Confidence inversely related to distance from center
    confidence = max(0.0, 1.0 - best_score / (min(roi_img.shape[:2]) * 0.5))
    return (best_angle, confidence)


def validate_reading_with_history(current_reading, history):
    """
    Validate current dial reading against historical readings for temporal consistency.
    Focus on trend consistency rather than absolute rate limits.
    
    Returns (validated_reading, confidence_adjustment)
    """
    if not history or len(history) == 0:
        return (current_reading, 1.0)
    
    recent = history[-5:]  # Last 5 readings
    
    diff = abs(current_reading - recent[-1])
    
    # Dial readings should change smoothly (0-10 range)
    # Small changes are always confident
    if diff < 1.0:
        return (current_reading, 1.0)
    
    # Medium changes (1-3 units) - check if consistent with trend
    if diff < 3.0 and len(recent) >= 3:
        # Calculate average rate of change
        changes = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
        avg_change = sum(changes) / len(changes)
        
        # If current change is in same direction and similar magnitude, accept
        current_change = current_reading - recent[-1]
        if abs(current_change - avg_change) < 2.0:
            return (current_reading, 0.9)
    
    # Large sudden change (>3 units) - likely a misread, reduce confidence
    # The higher-level big_jump_guard will handle this at the total reading level
    return (current_reading, 0.5)


def predict_expected_reading(history):
    """
    Predict the next dial reading by linear extrapolation from the most recent
    history window. Useful for biasing ambiguous readings toward the trend.

    Returns predicted reading in [0, 10) or None if insufficient data.
    """
    if len(history) < 3:
        return None
    recent = history[-5:]
    changes = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
    avg_change = sum(changes) / len(changes)
    return (recent[-1] + avg_change) % 10.0


def read_dial(roi_img, zero_angle_deg=-90.0, rotation="cw", prev_reading=None, history=None):
    """
    Enhanced dial reading with automatic center detection, multi-method needle detection,
    and temporal validation using reading history.
    
    Returns (reading, confidence, center_offset) where:
    - reading: 0-10 value
    - confidence: 0-1 quality score
    - center_offset: (dx, dy) offset from ROI center to detected dial center
    """
    hh, ww = roi_img.shape[:2]
    
    # Step 1: Detect actual dial center (enhanced with marking detection)
    center_result = detect_dial_center(roi_img)
    if center_result is None:
        cx, cy = ww / 2.0, hh / 2.0
        center_confidence = 0.1
    else:
        cx, cy, radius, center_confidence = center_result
    
    center_offset = (cx - ww / 2.0, cy - hh / 2.0)
    
    # Step 2: Try multiple needle detection methods
    methods = []
    
    # Method 1: Color-based detection (original method)
    color_result = detect_needle_by_color(roi_img, cx, cy)
    if color_result:
        methods.append(('color', color_result[0], color_result[1]))
    
    # Method 2: Line-based detection
    line_result = detect_needle_by_lines(roi_img, cx, cy)
    if line_result:
        methods.append(('lines', line_result[0], line_result[1]))
    
    # Step 3: Predict expected reading from history
    predicted = None
    if history and len(history) >= 3:
        predicted = predict_expected_reading(history)
    
    if not methods:
        # No detection - use previous or predicted reading if available
        if predicted is not None and abs(predicted - (prev_reading or 0)) < 1.0:
            return (predicted, 0.3, center_offset)
        if prev_reading is not None:
            return (prev_reading, 0.2, center_offset)
        return (0.0, 0.0, center_offset)
    
    # Step 4: Combine results with weighted average
    if len(methods) == 1:
        method_name, ang, conf = methods[0]
    else:
        # Weight by confidence and check for agreement
        angles = [m[1] for m in methods]
        confs = [m[2] for m in methods]
        
        # Normalize angles to same quadrant for comparison
        normalized = [(a % 360) for a in angles]
        angle_diff = abs(normalized[0] - normalized[1])
        if angle_diff > 180:
            angle_diff = 360 - angle_diff
        
        # If methods agree (within 30 degrees), boost confidence
        if angle_diff < 30:
            total_conf = sum(confs)
            ang = sum(a * c for a, c in zip(angles, confs)) / total_conf
            conf = min(1.0, total_conf / len(methods) * 1.2)
        else:
            # Methods disagree - use highest confidence
            best_idx = confs.index(max(confs))
            ang = angles[best_idx]
            conf = confs[best_idx] * 0.7  # reduce confidence due to disagreement
    
    # Convert angle to reading
    a = (ang - zero_angle_deg) % 360.0
    v = (a / 360.0) * 10.0
    if rotation == "ccw":
        v = (10.0 - v) % 10.0
    
    reading = (v + 10.0) % 10.0
    
    # Step 5: Validate with temporal consistency
    if history and len(history) > 0:
        validated_reading, temporal_conf = validate_reading_with_history(reading, history)
        
        # If predicted reading exists and current reading is ambiguous,
        # bias toward prediction using a circular blend so values across the
        # 9→0 wrap (e.g. reading=9.9, predicted=0.1) collapse to the correct
        # side of the ring rather than a linear midpoint.
        if predicted is not None and conf < 0.6:
            if circular_dist(reading, predicted) < 1.5:
                reading = circular_blend(reading, predicted, alpha=0.7)
                conf = conf * 0.8 + 0.2  # small boost for using prediction
        
        # Apply temporal confidence adjustment
        conf = conf * temporal_conf
    
    # Final confidence combines center detection and needle detection
    final_confidence = conf * (0.7 + 0.3 * center_confidence)
    
    return (reading % 10.0, final_confidence, center_offset)


def decide_digit(bottom, top, full, progress, thr_up, thr_dn, prev_digit=None):
    """
    Prefer previous digit when we're not near a rollover (thr_dn < progress < thr_up).
    Use top/bottom rules only at the edges or when both agree strongly.
    
    Progress represents the fractional progress from lower-order positions.
    When progress is high (>thr_up), we expect the digit to have rolled to the next value.
    When progress is low (<thr_dn) after being high, it indicates a rollover just occurred.
    """
    toint = lambda s: int(s) if (isinstance(s, str) and s.isdigit()) else None
    b, t, f = toint(bottom), toint(top), toint(full)

    in_middle = (thr_dn < progress < thr_up)

    # 1) Rolling window logic (top is next of bottom) - handle transitions
    if b is not None and t is not None and t == ((b + 1) % 10):
        # Near the top threshold - digit is rolling to next value
        if progress >= thr_up:
            return t
        # Near the bottom threshold - digit just rolled or is stable at bottom
        if progress <= thr_dn:
            return b
        # In transition zone - use previous if available
        return prev_digit if prev_digit is not None else b

    # 2) If top and bottom agree, trust them
    if b is not None and t is not None and b == t:
        return b

    # 3) Check if we just rolled over (low progress, OCR shows the new digit)
    # This handles the case where digit is cropped/transitioning but dials show rollover happened.
    # NOTE: we deliberately do NOT infer a rollover when all OCR is None. Progress alone is not a
    # transition signal (decide_digit is stateless per call), so "progress low + OCR silent" also
    # matches a long-stable low-progress window. Speculatively incrementing there caused a
    # runaway drift of ~1 digit per cycle under persistent OCR failure.
    if prev_digit is not None and progress <= thr_dn:
        next_digit = (prev_digit + 1) % 10

        # If OCR managed to see the new digit, great! Use it
        if f == next_digit or t == next_digit or b == next_digit:
            return next_digit

        # If OCR clearly shows the previous digit is still there, trust OCR
        # (rollover hasn't happened yet, or low progress is normal for this digit)
        if f == prev_digit or t == prev_digit or b == prev_digit:
            return prev_digit

        # Otherwise fall through to the standard fallback, which prefers prev.
        # Worst case: we lag by one reading for one cycle — far safer than creeping drift.

    # 4) If we have previous digit and we're in stable zone, use it
    if prev_digit is not None and in_middle:
        return prev_digit

    # 5) Otherwise try full, then bottom, then top, then prev
    for v in (f, b, t, prev_digit):
        if v is not None:
            return v

    return 0


def compose_integer(digit_obs, frac, thr_up, thr_dn, prev_int_str=None):
    """
    digit_obs: list of tuples [(full, top, bottom), ...] left->right
    frac: smooth progress in [0..1) from the ×0.1 dial (not the published fraction)
    prev_int_str: previous integer zero-padded to len(digit_obs)
    """
    n = len(digit_obs)
    prev_digits = (
        [int(c) for c in prev_int_str]
        if prev_int_str and prev_int_str.isdigit() and len(prev_int_str) == n
        else [None] * n
    )

    resolved = [0] * n
    # lower = value from less-significant positions scaled to [0..1)
    # start with the smooth tenths progress
    lower = frac

    for pos in range(n - 1, -1, -1):           # from rightmost to leftmost
        full, top, bot = digit_obs[pos]
        progress = clip01(lower)               # what fraction of carry-in we have for this digit
        prev = prev_digits[pos] if prev_digits[pos] is not None else None
        chosen = decide_digit(bot, top, full, progress, thr_up, thr_dn, prev)
        resolved[pos] = chosen
        # carry ripple for the next (more significant) digit
        lower = (chosen + lower) / 10.0

    return "".join(str(d) for d in resolved), resolved


def adjust_dial_roi(original_roi, center_offset, W, H, smoothing_alpha=0.3):
    """
    Adjust dial ROI to center it on the detected dial center.
    Uses exponential moving average for smooth adjustments.
    """
    x, y, w, h = original_roi
    dx, dy = center_offset
    
    # Convert offset from ROI coordinates to normalized coordinates
    dx_norm = dx * w / W
    dy_norm = dy * h / H
    
    # Apply smoothing to avoid jitter
    new_x = x + dx_norm * smoothing_alpha
    new_y = y + dy_norm * smoothing_alpha
    
    # Ensure ROI stays within image bounds
    new_x = max(0.0, min(1.0 - w, new_x))
    new_y = max(0.0, min(1.0 - h, new_y))
    
    return [new_x, new_y, w, h]


def estimate_total_from_dials(prev_total, frac_pub, cfg):
    """Use dial fractions plus previous reading to infer a sane total.

    Assumes consumption between captures is <1 m³, so at most one rollover.
    """
    if prev_total is None:
        return None

    prev_int = math.floor(prev_total)
    prev_frac = prev_total - prev_int

    # Use configurable thresholds to detect rollover around zero.
    low = min(0.25, max(0.05, cfg.rolling_threshold_down * 2.0))
    high = 1.0 - low

    expected_int = prev_int

    if prev_frac > high and frac_pub < low:
        expected_int += 1  # rollover happened but OCR missed it
    elif prev_frac < low and frac_pub > high:
        expected_int = max(0, expected_int - 1)  # handle rare counter rollbacks

    return expected_int + frac_pub


def build_digit_rois(cfg,W,H):
    x,y,w,h=cfg.digits_window; dw=w/cfg.digits_count; rois=[]; inset=cfg.per_digit_inset
    for i in range(cfg.digits_count):
        sx=x+i*dw; sy=y; sw=dw; sh=h
        rois.append([sx+sw*inset, sy+sh*inset, sw*(1-2*inset), sh*(1-2*inset)])
    return rois


def _run_mechanical(cfg, log, ocr, mqttc, stale, aligner, session, prev_total, prev_ts, watchdog):
    """Endless loop for odometer + dial meters."""
    mode_prev = None
    while True:
        watchdog.beat()
        t0=time.time()
        if cfg.quiet_hours_enabled and _in_window_local(datetime.now(), cfg.quiet_start, cfg.quiet_end):
            target_interval = cfg.quiet_interval_sec
            mode = "quiet"
        else:
            target_interval = cfg.interval_sec
            mode = "normal"
        if mode != mode_prev:
            log.info(f"Sampling mode -> {mode} (interval={target_interval}s)")
            mode_prev = mode
        mqttc.ensure_connection()

        raw = capture_frame(cfg, session, log)
        if raw is None:
            mqttc.set_available(not stale.is_stale(time.time()))
            time.sleep(cfg.retry_backoff_sec); continue

        work=raw; aligned_ok=False
        if aligner is not None:
            work, M, aligned_ok = aligner.align(raw)

        img=work; H,W=img.shape[:2]

        # Dials -> digitized fraction (for PUBLISH) and smooth progress (for ROLLING)
        dial_vals = []
        dial_confidences = []
        center_offsets = []
        dials_abs  = []
        
        for i, d in enumerate(cfg.dials):
            # Use adjusted ROI if available and auto-centering is enabled
            if cfg.auto_center_dials and d.adjusted_roi is not None:
                roi_to_use = d.adjusted_roi
            else:
                roi_to_use = d.roi
            
            ax, ay, aw, ah = norm_to_abs(roi_to_use, W, H)
            dials_abs.append((ax, ay, aw, ah))
            sub = img[ay:ay+ah, ax:ax+aw].copy()
            
            # Get previous reading and history for temporal validation
            prev_reading = d.reading_history[-1] if d.reading_history else None
            history = d.reading_history[-10:] if d.reading_history else []
            
            # Enhanced dial reading with confidence and history
            reading, confidence, center_offset = read_dial(
                sub, 
                zero_angle_deg=float(d.zero_angle_deg), 
                rotation=d.rotation,
                prev_reading=prev_reading,
                history=history
            )
            
            dial_vals.append(reading)
            dial_confidences.append(confidence)
            center_offsets.append(center_offset)
            
            # Update dial tracking data. Gate on confidence so that zero-confidence
            # fallback readings (blank image, total detection failure) don't pollute the
            # history that validate_reading_with_history and predict_expected_reading rely on.
            if confidence > 0.2:
                d.reading_history.append(reading)
                if len(d.reading_history) > 20:  # Keep last 20 readings for trend analysis
                    d.reading_history.pop(0)
            
            # Update average confidence
            if d.avg_confidence == 0.0:
                d.avg_confidence = confidence
            else:
                d.avg_confidence = 0.9 * d.avg_confidence + 0.1 * confidence
            
            # Update center offset with smoothing
            d.center_offset = (
                d.center_offset[0] * 0.7 + center_offset[0] * 0.3,
                d.center_offset[1] * 0.7 + center_offset[1] * 0.3
            )
            
            # Auto-adjust ROI if enabled and we have good confidence
            if cfg.auto_center_dials and confidence > 0.5:
                d.adjusted_roi = adjust_dial_roi(
                    d.roi, 
                    d.center_offset, 
                    W, H, 
                    cfg.center_smoothing_alpha
                )
            
            # Log warnings for low confidence
            if confidence < cfg.min_confidence_threshold:
                log.warning(f"Low confidence ({confidence:.2f}) for dial {d.name} - reading may be inaccurate")
            
            logging.debug(f"DIAL {d.name}: reading={reading:.3f} conf={confidence:.2f} offset={center_offset}")

        # Integer digits from each dial (0..9)
        dial_digits = [int(v) % 10 for v in dial_vals]

        # Fraction to PUBLISH (no double counting)
        frac_pub = sum(d * cfg.dials[i].factor for i, d in enumerate(dial_digits))

        # Smooth progress for integer rolling (0..1) = tenths dial only (robust)
        frac_prog = max(0.0, min(0.9999, (dial_vals[0] % 10)/10.0 + 0.02*((dial_vals[1] % 10)/10.0)))

        # Per-digit OCR
        digit_rois = build_digit_rois(cfg, W, H)
        ocr_img_path = cfg.image_path if not aligned_ok else os.path.expanduser("~/watermeter/aligned_last.jpg")
        obs=[ocr.full_top_bottom(ocr_img_path, r) for r in digit_rois]
        for i, (full, top, bot) in enumerate(obs):
            logging.debug(f"DIGIT{i}: full={full} top={top} bottom={bot}")

        prev_int_str = (f"{int(prev_total):0{cfg.digits_count}d}" if prev_total is not None else None)
        resolved_str, per_digits = compose_integer(obs, frac_prog, cfg.rolling_threshold_up, cfg.rolling_threshold_down, prev_int_str)

        # Raw OCR values for overlay (show what was actually read, not the resolved values)
        raw_ocr_digits = [full for (full, top, bot) in obs]

        try:
            integer = int(resolved_str)
        except (TypeError, ValueError):
            integer = int(prev_int_str) if prev_int_str else 0
        total = float(integer) + float(frac_pub)

        now=time.time()
        eff_guard = effective_big_jump_guard(cfg, prev_ts, now) if prev_total is not None else cfg.big_jump_guard
        if prev_total is not None:
            diff_candidate = total - prev_total
            if abs(diff_candidate) > eff_guard:
                fallback_total = estimate_total_from_dials(prev_total, frac_pub, cfg)
                if fallback_total is not None and abs(fallback_total - prev_total) <= eff_guard:
                    log.warning(
                        "OCR integer jump (Δ=%.3f) exceeds guard; trusting dial fractions",
                        diff_candidate,
                    )
                    total = fallback_total

        publish_total=total
        if prev_total is not None:
            if total + cfg.monotonic_epsilon < prev_total:
                log.warning(f"CLAMP: negative step detected "
                            f"(total={total:.6f} < prev={prev_total:.6f} - eps). Holding previous.")
                publish_total = prev_total
            elif total - prev_total > eff_guard:
                log.warning(f"CLAMP: big jump detected "
                            f"(Δ={total - prev_total:.6f} > guard={eff_guard:.6f}). Holding previous.")
                publish_total = prev_total

        rate=0.0
        if prev_total is not None and prev_ts is not None and now>prev_ts:
            dv=max(0.0, publish_total - prev_total); dt=(now-prev_ts)/60.0; rate=dv/dt if dt>1e-6 else 0.0

        base=cfg.mqtt_main_topic
        # Discovery payloads are retained on the broker; republishing every cycle
        # is pure waste. Initial discovery happens once at startup; if we
        # reconnect, ensure_connection will bring us back and the broker will
        # replay retained config to late subscribers.
        mqttc.publish(f"{base}/main/value", f"{publish_total:.6f}", retain=True, qos=1)
        mqttc.publish(f"{base}/main/rate", f"{rate:.6f}", retain=False)
        rate_lpm = rate * 1000.0
        mqttc.publish(f"{base}/main/rate_lpm", f"{rate_lpm:.3f}", retain=False)

        should_save_overlay = cfg.save_debug_overlays
        should_publish_overlay = getattr(cfg, "overlay_publish_mqtt", True)
        if should_save_overlay or should_publish_overlay:
            out = None
            if should_save_overlay:
                ensure_dir(cfg.debug_dir)
                out = os.path.join(cfg.debug_dir, "overlay_latest.jpg") \
                    if getattr(cfg, "debug_keep_latest_only", True) \
                    else os.path.join(cfg.debug_dir, f"overlay_{int(now)}.jpg")

            digits_abs = [norm_to_abs(r, W, H) for r in digit_rois]
            ov_img = draw_overlays(
                img,
                digits_abs,
                raw_ocr_digits,
                dials_abs,
                dial_vals,
                dial_confidences,
                out,
                aligned_ok,
                cfg,
                center_offsets,
                resolved_digits=per_digits,
            )

            if should_publish_overlay:
                # Publish overlay to the MQTT camera (raw JPEG bytes)
                topic = getattr(cfg, "overlay_camera_topic", f"{cfg.mqtt_main_topic}/debug/overlay")
                jpeg_q = int(getattr(cfg, "overlay_jpeg_quality", 85))
                ok, buf = cv2.imencode(".jpg", ov_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                if ok:
                    mqttc.publish(topic, buf.tobytes(), retain=True)

        prev_total=publish_total; prev_ts=now
        stale.mark_fresh(now); mqttc.set_available(True)

        # Save state including dial histories for persistence across restarts
        dial_histories = {f"dial_{i}": d.reading_history for i, d in enumerate(cfg.dials)}
        save_json(cfg.state_path, {
            "total": prev_total,
            "ts": prev_ts,
            "meter_type": cfg.meter_type,
            "dial_histories": dial_histories
        })

        elapsed = time.time() - t0
        time.sleep(max(0.0, target_interval - elapsed))
