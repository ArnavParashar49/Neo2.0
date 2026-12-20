"""Local font outline tests. No application, drawing surface, capture or input events."""

import copy

import pytest

from neo2.core.agent import ink_labels
from neo2.core.agent.ink_geometry import compile_scene, fit


@pytest.fixture
def fonts():
    pytest.importorskip("CoreText")
    pytest.importorskip("Quartz")


def _bounds(strokes):
    xs, ys = zip(*(p for s in strokes for p in s["points"]), strict=True)
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("alignment", ["left", "center", "right"])
def test_real_glyph_contours_preserve_anchor_paint_order_and_holes(fonts, alignment):
    scene = compile_scene(
        [
            ["rect", 100, 100, 600, 300],
            ["pen", "#abc", 5],
            ["text", 400, 250, 40, "O O", alignment],
            ["line", 100, 100, 400, 100],
        ]
    )
    original = copy.deepcopy(scene)
    result = ink_labels.outline(scene)
    assert scene == original
    assert result["strokes"][0] == scene["strokes"][0]
    assert result["strokes"][-1] == scene["strokes"][-1]
    contours = result["strokes"][1:-1]
    assert len(contours) == 4
    xmin, ymin, xmax, ymax = _bounds(contours)
    anchor = {"left": xmin, "center": (xmin + xmax) / 2, "right": xmax}[alignment]
    assert anchor == pytest.approx(400)
    assert (ymin + ymax) / 2 == pytest.approx(250)
    assert 25 < ymax - ymin < 40
    assert 60 < xmax - xmin < 90
    for stroke in contours:
        assert "text" not in stroke and stroke["color"] == "#aabbcc"
        assert stroke["closed"] and stroke["fill"] is None
        assert len(stroke["points"]) > 8 and stroke["points"][0] != stroke["points"][-1]


def test_real_mixed_script_fallback_and_fit(fonts):
    scene = compile_scene([["text", 600, 400, 42, "Café 你好"]])
    small = ink_labels.outline(scene)
    large = ink_labels.outline(fit(scene, (120, 200, 960, 400)))
    assert len(small["strokes"]) == len(large["strokes"]) > 7
    x1, y1, x2, y2 = _bounds(large["strokes"])
    assert (x1 + x2, y1 + y2) == pytest.approx((1200, 800))
    assert x2 - x1 > 500


def test_unavailable_glyph_or_offboard_label_rejects_whole_drawing(fonts):
    for text, x in [("Unsupported 😁", 500), ("Offboard", 10)]:
        scene = compile_scene([["line", 20, 50, 700, 100], ["text", x, 100, 30, text]])
        with pytest.raises(ValueError):
            ink_labels.outline(scene)


def test_plain_strokes_and_point_budget_do_not_need_fonts():
    scene = compile_scene([["rect", 10, 50, 700, 100]])
    assert ink_labels.outline(scene) == scene
    scene["strokes"][0]["points"] *= 1601
    with pytest.raises(ValueError, match="too detailed"):
        ink_labels.outline(scene)


def test_glyph_stroke_budget_is_global(monkeypatch):
    monkeypatch.setattr(ink_labels, "_shape", lambda *_: [[(0, 0), (0, 1), (1, 1)]] * 121)
    scene = compile_scene([["text", 600, 400, 12, "A"], ["text", 600, 450, 12, "B"]])
    with pytest.raises(ValueError, match="too detailed"):
        ink_labels.outline(scene)


@pytest.mark.parametrize("bad", [["x"], [[0, 1]], [[0, 0], [5, float("nan")]], [[0, 0], [0, 801]]])
def test_invalid_source_points_are_rejected(bad):
    scene = compile_scene([["line", 10, 20, 40, 60]])
    scene["strokes"][0]["points"] = bad
    with pytest.raises(ValueError):
        ink_labels.outline(scene)
