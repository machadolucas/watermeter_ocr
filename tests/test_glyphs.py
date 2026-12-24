"""Geometric digit reader (wtm/glyphs.py), its layout file and shadow mode."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import watermeter as W
import wtm.digital
from wtm.digits import _SEVEN_SEG_PATTERNS
from wtm.glyphs import Glyph, Layout, fit_glyph, read_glyphs

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "lcd"
SPEC = json.loads((FIXTURES / "lcd_fixtures.json").read_text())
PATTERN = {d: p for p, d in _SEVEN_SEG_PATTERNS.items()}
LOG = logging.getLogger("t")


def _lcd(cells, w=300, h=80, bg=150, ink=45, blur=0.8, noise=3, seed=0, point_after=None):
    """Draw glyphs: `cells` is [(Glyph, 7 darkness levels)]."""
    k = 4
    a = np.zeros((h * k, w * k), np.float32)
    for g, levels in cells:
        s, m = g.stroke, g.y + g.h / 2
        x0, x1, y0, y1 = g.x, g.x + g.w, g.y, g.y + g.h
        bars = [(x0 + s * .6, y0, x1 - s * .6, y0 + s), (x1 - s, y0 + s * .6, x1, m - s * .3),
                (x1 - s, m + s * .3, x1, y1 - s * .6), (x0 + s * .6, y1 - s, x1 - s * .6, y1),
                (x0, m + s * .3, x0 + s, y1 - s * .6), (x0, y0 + s * .6, x0 + s, m - s * .3),
                (x0 + s * .7, m - s / 2, x1 - s * .7, m + s / 2)]
        for (bx0, by0, bx1, by1), level in zip(bars, levels):
            if level > 0:
                p = np.array([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], np.float32)
                p[:, 0] += g.slant * (m - p[:, 1])
                cv2.fillPoly(a, [np.round(p * k).astype(np.int32)], float(level))
    if point_after is not None:
        g = point_after
        cv2.circle(a, (int((g.x + g.w + 4) * k), int((g.y + g.h - 1) * k)), int(2.5 * k), 1.0, -1)
    a = cv2.GaussianBlur(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), (0, 0), blur)
    img = bg - (bg - ink) * a + np.random.default_rng(seed).normal(0, noise, (h, w))
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


ROW = [Glyph(15 + 29 * i, 18, 20, 40, 0.05, 5) for i in range(9)]


def _row(text, **kw):
    return _lcd([(g, PATTERN[c]) for g, c in zip(ROW, text)], **kw)


def _text(cells):
    return "".join(c.char or "_" for c in cells)


@pytest.mark.parametrize("text", ["012345678", "987654321", "000069954", "111111111", "888888888"])
@pytest.mark.parametrize("seed", range(3))
def test_reads_every_digit_everywhere(text, seed):
    rng = np.random.default_rng(seed)
    img = _row(text, seed=seed, blur=rng.uniform(.5, 1.2), bg=rng.uniform(110, 180))
    shifted = [Glyph(g.x + rng.uniform(-1.5, 1.5), g.y + rng.uniform(-1.5, 1.5), g.w, g.h,
                     g.slant, g.stroke) for g in ROW]
    assert _text(read_glyphs(img, shifted)) == text


def test_decimal_point_beside_a_digit_changes_nothing():
    for d in "0268":
        img = _row("000056" + d + "46", point_after=ROW[5])
        assert _text(read_glyphs(img, ROW)) == "000056" + d + "46"


def test_half_changed_digit_is_unreadable_not_wrong():
    for a, b in (("4", "5"), ("3", "4"), ("5", "6"), ("6", "7"), ("9", "0")):
        lv = (np.array(PATTERN[a], float) + np.array(PATTERN[b], float)) / 2
        got = read_glyphs(_lcd([(ROW[4], lv)]), [ROW[4]])[0]
        assert got.char in ("", a, b), (a, b, got)


def test_empty_display_and_glare_read_as_nothing():
    flat = np.full((80, 300, 3), 150, np.uint8)
    assert _text(read_glyphs(flat, ROW)) == "_" * 9
    noisy = np.random.default_rng(1).integers(140, 160, (80, 300, 3)).astype(np.uint8)
    assert _text(read_glyphs(noisy, ROW)) == "_" * 9


def _fixture_layout():
    img = cv2.imread(str(FIXTURES / "numeric_ok.png"))
    h, w = img.shape[:2]
    digits = SPEC["frames"]["numeric_ok.png"]
    glyphs = [fit_glyph([img], W.norm_to_abs(r, w, h), d)[0] for r, d in zip(SPEC["rois"], digits)]
    return Layout((w, h), {"total_int": glyphs[:6], "total_frac": glyphs[6:], "flow": []}), img, digits


def test_layout_fitted_on_one_real_frame_reads_the_other(tmp_path):
    layout, img, digits = _fixture_layout()
    p = tmp_path / "layout.json"
    p.write_text(json.dumps(layout.dump()))
    again = Layout.load(str(p))
    for name, expected in SPEC["frames"].items():
        r = again.read(cv2.imread(str(FIXTURES / name)))
        assert _text(r["total_int"] + r["total_frac"]) == expected, name


@pytest.mark.parametrize("raw", [{"version": 2}, {"version": 1, "frame": [1, 1], "glyphs": {}}])
def test_bad_layout_is_refused(tmp_path, raw):
    p = tmp_path / "layout.json"
    p.write_text(json.dumps(raw))
    with pytest.raises((ValueError, KeyError)):
        Layout.load(str(p))


# --- inside the frame reader -----------------------------------------------

class _Straight:
    """Aligner double: the frame is already aligned."""

    def align(self, img):
        return img, None, True


def _frame(total, flow="00000", mode="shadow", classic=None):
    flow_row = [Glyph(15 + 29 * i, 100, 20, 40, 0.05, 5) for i in range(5)]
    img = _lcd([(g, PATTERN[c]) for g, c in zip(ROW + flow_row, total + flow) if c in PATTERN],
               h=160)
    layout = Layout((300, 160), {"total_int": ROW[:6], "total_frac": ROW[6:], "flow": flow_row})
    cfg = W.Config(esp32_base_url="x", meter_type="digital", digital_reader=mode,
                   digital_total_int_digits=[[0, 0, 1, 1]] * 6,
                   digital_total_frac_digits=[[0, 0, 1, 1]] * 3)
    classic = classic or total

    def read(ocr, path, rois, **kw):
        cells = ["" if c == "_" else c for c in (classic[:6] if len(rois) == 6 else classic[6:])]
        return "".join(cells), cells
    with pytest.MonkeyPatch.context() as m:
        m.setattr(wtm.digital, "read_region_individual_digits", read)
        return W.read_digital_frame(cfg, None, _Straight(), img, LOG, layout=layout)


def test_shadow_never_changes_the_total_but_adds_the_flow():
    s = _frame("000069954", flow="00540", classic="000069_54")
    assert s["reason"] == "parse_failed" and s["geo"]["total"] == "000069954"
    s = _frame("000069954", flow="00540")
    assert s["litres"] == 69954 and s["flow_m3h"] == 0.54


def test_unreadable_flow_costs_nothing():
    s = _frame("000069954", flow="0 540")
    assert s["litres"] == 69954 and s["flow_m3h"] is None


def test_geometric_mode_decides():
    s = _frame("000069954", mode="geometric", classic="000069_54")
    assert s["reason"] == "numeric" and s["litres"] == 69954


def test_layout_for_another_frame_size_is_ignored():
    layout = Layout((640, 480), {"total_int": ROW[:6], "total_frac": ROW[6:], "flow": []})
    cfg = W.Config(esp32_base_url="x", digital_reader="geometric")
    state = {"aligned_ok": True}
    assert not wtm.digital._apply_layout(cfg, layout, state, np.zeros((80, 300, 3), np.uint8), LOG)
    assert "geo" not in state


def test_build_layout_tool_writes_only_what_reads(tmp_path):
    cfg = tmp_path / "config.yaml"
    img = _row("000056989")
    cv2.imwrite(str(tmp_path / "reference.png"), img)
    boxes = [[(g.x - 4) / 300, (g.y - 5) / 80, (g.w + 8) / 300, (g.h + 10) / 80] for g in ROW]
    cfg.write_text(json.dumps({
        "esp32": {"base_url": "http://unused"}, "meter": {"type": "digital"},
        "alignment": {"reference_path": str(tmp_path / "reference.png")},
        "paths": {"layout_path": str(tmp_path / "layout.json")},
        "rois": {"digital": {"total_int_digits": boxes[:6], "total_frac_digits": boxes[6:]}}}))

    def run(digits):
        return subprocess.run([sys.executable, "-B", str(REPO / "tools" / "build_layout.py"),
                               "--config", str(cfg), "--digits", digits], capture_output=True, text=True)
    assert run("000056.111").returncode == 1 and not (tmp_path / "layout.json").exists()
    r = run("000056.989")
    assert r.returncode == 0, r.stdout + r.stderr
    assert Layout.load(str(tmp_path / "layout.json")).frame == (300, 80)
