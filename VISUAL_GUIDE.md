# Visual Guide: Dial Detection Improvements

This guide is about the red-pointer dials of a mechanical meter (`meter.type: mechanical`). A digital meter uses none of it; see [docs/CONFIGURATION.md § Digital meter](docs/CONFIGURATION.md#digital-meter).

## Before vs After

### BEFORE: Simple Center Assumption
```
┌─────────────────────┐
│  ROI (Config)       │
│                     │
│     ┌─────┐         │
│     │  ●  │ ← Assumed center (geometric)
│     │ ╱   │ ← Red needle
│     └─────┘         │
│   Actual dial       │
└─────────────────────┘

Problem: If dial not perfectly centered in ROI,
         angle calculation is wrong!
```

### AFTER: Detected Center + Multi-Method
```
┌─────────────────────┐
│  ROI (Auto-adjusted)│
│                     │
│     ┌─────┐         │
│     │  ⊕  │ ← Detected center (needle hub, else Hough circle)
│     │ ╱   │ ← Red needle detected by:
│     └─────┘    1. Color (HSV red range)
│   Actual dial   2. Edges (Hough lines)
│                     │
│   Crosshair = ⊕     │
└─────────────────────┘

Benefits: 
- Accurate angle even if ROI is off-center
- Multiple detection methods for robustness
- Auto-adjusts ROI for next frame
```

## Detection Flow Diagram

```
┌──────────────────────────────────────────────────────────┐
│                    START: Read Dial                      │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼
          ┌────────────────────────┐
          │  Extract ROI from      │
          │  image (use adjusted   │
          │  ROI if available)     │
          └────────────┬───────────┘
                       │
                       ▼
          ┌────────────────────────┐
          │ Detect Dial Center     │
          │ (needle hub, else      │
          │  Hough circle)         │
          └───┬──────────────┬─────┘
              │              │
            Found?      Neither found
              │              │
              ▼              ▼
         (cx,cy,r)    (geometric center)
       hub: conf=0.9      conf=0.3
       (0.6 if its size
       is unusual)
       circle: 0.6-0.8
              │              │
              └──────┬───────┘
                     │
                     ▼
        ┌────────────────────────┐
        │ Detect Needle:         │
        │                        │
        │ Method 1: Color        │◄─── HSV red segmentation
        │   → angle₁, conf₁      │     + morphology operations
        │                        │
        │ Method 2: Edges        │◄─── Canny + Hough lines
        │   → angle₂, conf₂      │     + distance to center
        └────────────┬───────────┘
                     │
                     ▼
            ┌────────────────┐
            │ Both methods   │
            │   succeeded?   │
            └───┬────────┬───┘
                │        │
              YES       NO
                │        │
                ▼        ▼
          ┌──────────┐  Use best result
          │ Methods  │  (or prev reading
          │ agree?   │   if both failed)
          └─┬─────┬──┘
            │     │
          YES    NO
            │     │
            ▼     ▼
        Average  Use highest
        results  confidence
        boost    reduce conf
        conf     (disagreement)
            │     │
            └──┬──┘
               │
               ▼
     ┌──────────────────────┐
     │ Convert angle to     │
     │ reading (0-10)       │
     │ Apply rotation dir   │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Calculate final      │
     │ confidence:          │
     │ needle × (0.7 +      │
     │   0.3 × center)      │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Update tracking:     │
     │ - Reading history    │
     │ - Avg confidence     │
     │ - Center offset      │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Auto-adjust ROI?     │
     │ (if conf > 0.5)      │
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │ Return:              │
     │ - Reading (0-10)     │
     │ - Confidence (0-1)   │
     │ - Center offset      │
     └──────────────────────┘
```

## Confidence Scoring

```
Final Confidence = needle_conf × (0.7 + 0.3 × center_conf)
                   ─────────────   ──────────────────────
                        │                   │
                   Needle detection    Center detection
                   quality (0-1)       quality (0-1)

needle_conf already includes the comparison with the last readings:
  × 1.0  change below 1 unit
  × 0.9  1-3 units, but it fits the trend
  × 0.5  anything else

center_conf: 0.9 or 0.6 (needle hub), 0.6-0.8 (circle), 0.3 (geometric)


Example Calculations:

1. Perfect detection:
   needle_conf = 1.0 (methods agree, good contours)
   center_conf = 0.9 (needle hub found)
   → 1.0 × (0.7 + 0.3 × 0.9) = 0.97 ✓ Excellent

2. Good detection, no circle:
   needle_conf = 0.9 (good needle, methods agree)
   center_conf = 0.3 (geometric fallback)
   → 0.9 × (0.7 + 0.3 × 0.3) = 0.711 ✓ Good

3. Poor needle, good center:
   needle_conf = 0.4 (methods disagree)
   center_conf = 0.9 (needle hub found)
   → 0.4 × (0.7 + 0.3 × 0.9) = 0.388 ⚠ Warning

4. Both poor:
   needle_conf = 0.3 (barely detected)
   center_conf = 0.3 (no circle)
   → 0.3 × (0.7 + 0.3 × 0.3) = 0.237 ✗ Low
```

## ROI Auto-Adjustment

```
Frame N: Initial ROI
┌────────────────────┐
│                    │
│   ┌────────┐       │
│   │   ⊕    │       │ ← Center detected at offset
│   │  ╱     │       │   (dx=+5, dy=+3) pixels
│   └────────┘       │
│                    │
└────────────────────┘

Frame N+1: Adjusted ROI (smoothed)
┌────────────────────┐
│                    │
│     ┌────────┐     │
│     │   ⊕    │     │ ← ROI shifted towards the center,
│     │  ╱     │     │   here by only 0.2 px (α=0.3)
│     └────────┘     │
│                    │
└────────────────────┘

Later frames: same small shift, no convergence
┌────────────────────┐
│                    │
│    ┌──────────┐    │
│    │    ⊕     │    │ ← the angle is measured from ⊕,
│    │   ╱      │    │   so the box needn't be centered
│    └──────────┘    │
│                    │
└────────────────────┘

new_x = x + (dx_avg / image width) × w × α
        x, w   = the ROI in the config
        dx_avg = offset in px, averaged (70 % old, 30 % new)
        α      = smoothing_alpha (default 0.3)

α sets the size of the shift, not its speed. A badly placed ROI
or a moved camera isn't corrected here: redraw the ROI, or fix
the alignment to the reference photo.
```

## Overlay Color Coding

```
┌─────────────────────────────────────────┐
│         Water Meter Display             │
│                                         │
│  ┌─┬─┬─┬─┬─┐                           │
│  │0│0│8│9│3│  m³  ← Digits (green if   │
│  └─┴─┴─┴─┴─┘        aligned, red if not)│
│                                         │
│   ┌───┐    ┌───┐    ┌───┐    ┌───┐    │
│   │ ⊕ │    │ ⊕ │    │ ⊕ │    │ ⊕ │    │ Dials with crosshairs
│   │╱  │    │╱  │    │ │ │    │╱  │    │
│   └───┘    └───┘    └───┘    └───┘    │
│  8.40(85%) 1.35(92%) 4.02(45%) 8.76(88%)│ ← Readings + confidence
│     🟢        🟢        🟡        🟢     │
│                                         │
└─────────────────────────────────────────┘

Color Legend:
🟢 Green:  Confidence > 70%  (reliable)
🟡 Yellow: Confidence 40-70% (acceptable)
🔴 Red:    Confidence < 40%  (warning!)

⊕ Crosshair: Detected dial center (the middle of the box if none was found)
```

## Decision Tree: When to Trust Reading

```
                    Reading obtained
                          │
                          ▼
                  ┌───────────────┐
                  │ Confidence?   │
                  └───┬───────┬───┘
                      │       │
                 > 0.7       < 0.7
                      │       │
                      ▼       ▼
                  ┌───────┐ ┌────────────┐
                  │ TRUST │ │ Conf < 0.4?│
                  │       │ └─┬─────────┬┘
                  │ Use   │   │         │
                  │ value │  YES       NO
                  └───────┘   │         │
                              ▼         ▼
                         ┌─────────┐ ┌────────┐
                         │ WARNING │ │ CAUTION│
                         │ Use but │ │  Use   │
                         │  log    │ │ value  │
                         └─────────┘ └────────┘
                              │         │
                              ▼         ▼
                         Check previous
                         readings for
                         consistency
```

## Multi-Method Fusion

```
Method 1: Color Detection          Method 2: Edge Detection
─────────────────────────          ────────────────────────

Input: BGR image                   Input: BGR image
│                                  │
▼                                  ▼
Convert to HSV                     Convert to Grayscale
│                                  │
▼                                  ▼
Threshold red range                Canny edge detection
(OpenCV hue 0-10 and 170-180)      │
│                                  ▼
▼                                  Hough line transform
Morphology operations              │
(open, dilate)                     ▼
│                                  Find line closest to
▼                                  passing through center
Find largest contour               │
│                                  ▼
▼                                  Calculate angle
Calculate centroid                 │
│                                  ▼
▼                                  Confidence from
Calculate angle                    distance to center
│                                  │
▼                                  │
Confidence from                    │
contour area                       │
│                                  │
└──────────┬─────────────────────┬─┘
           │                     │
           ▼                     ▼
       angle₁, conf₁         angle₂, conf₂
           │                     │
           └──────────┬──────────┘
                      │
                      ▼
              ┌───────────────┐
              │ Angles agree? │
              │ (within 30°)  │
              └───┬───────┬───┘
                  │       │
                YES      NO
                  │       │
                  ▼       ▼
            Weighted avg   Use best
            boost conf     reduce conf
                  │       │
                  └───┬───┘
                      │
                      ▼
              Final angle & confidence
```

## Configuration Impact

```
Smoothing Alpha Effect:
────────────────────────

α = 0.1 (Stable)          α = 0.5 (Responsive)
────────────────          ────────────────────

Frame 1: ●─────           Frame 1: ●─────
Frame 2: ●──────          Frame 2:  ●────
Frame 3: ●───────         Frame 3:    ●──
Frame 4:  ●──────         Frame 4:     ●─
Frame 5:   ●─────         Frame 5:      ●

Smaller shift             Larger shift

Neither centers the box on the dial or follows a moved camera,
and the reading uses the detected center either way.


Confidence Threshold Effect:
─────────────────────────────

min_confidence_threshold = 0.4 (Default)
  → Warns only when detection is poor
  → Accepts marginal readings

min_confidence_threshold = 0.7 (Strict)
  → Warns frequently
  → Every reading is still used: the threshold only decides
    when a "Low confidence" warning is logged

min_confidence_threshold = 0.2 (Lenient)
  → Rarely warns
  → Accepts poor readings
  → May miss problems
```

## Example Scenarios

### Scenario 1: Perfect Conditions
```
Lighting: Good, no glare
Alignment: Perfect
Dial: Clean, clear

Result:
- Center from the needle hub: ✓ (conf = 0.9)
- Color detection: ✓ (conf = 0.95)
- Edge detection: ✓ (conf = 0.90)
- Methods agree: ✓
- Final confidence: 0.97 🟢

ROI adjustment: Minimal (already centered)
Warning: None
Action: Trust reading completely
```

### Scenario 2: Slight Misalignment
```
Lighting: Good
Alignment: 10 pixels off-center
Dial: Clean

Result:
- Center from the needle hub: ✓ (conf = 0.9)
- Color detection: ✓ (conf = 0.88)
- Edge detection: ✓ (conf = 0.82)
- Methods agree: ✓
- Final confidence: 0.97 🟢

ROI adjustment: less than 1 pixel
Warning: None
Action: Trust reading, auto-centering
```

### Scenario 3: Glare on Dial
```
Lighting: Strong reflection
Alignment: Good
Dial: Partially obscured by glare

Result:
- Circle detection: ✓ (conf = 0.8)
- Color detection: ✗ (failed, glare)
- Edge detection: ✓ (conf = 0.65)
- Final confidence: 0.61 🟡

ROI adjustment: Minimal
Warning: None (above threshold)
Action: Use edge-detected angle
Note: Color method saved by edge fallback!
```

### Scenario 4: Poor Conditions
```
Lighting: Very dim or very bright
Alignment: Significant off-center
Dial: Dirty

Result:
- Circle detection: ✗ (no circle)
- Color detection: ? (conf = 0.3)
- Edge detection: ? (conf = 0.25)
- Methods disagree
- Final confidence: 0.17 🔴

ROI adjustment: None (conf too low)
Warning: ⚠ Low confidence
Action: Use the better method's reading. The previous reading is used
        only when neither method finds a needle
Log: "Low confidence (0.17) for dial dial_0_1 - reading may be inaccurate"
```
