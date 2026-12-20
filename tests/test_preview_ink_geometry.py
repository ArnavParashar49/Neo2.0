"""Offline tests of Preview's bounded, data-only drawing language."""

import copy
import math

import pytest

from neo2.core.agent.ink_geometry import compile_scene, fit

pytestmark = pytest.mark.portable


def _path(data):
    return compile_scene([["path", data]])["strokes"]


def test_paint_order_styles_shapes_and_labels():
    scene = compile_scene(
        [
            ["pen", "#aBc", 3],
            ["fill", "#FEDCba"],
            ["rect", 10, 30, 400, 100],
            ["line", 10, 20, 40, 50, 80, 50],
            ["text", 100, 80, 24, "Label"],
            ["fill", None],
            ["polygon", 100, 20, 100, 60, 150, 60, 100, 20],
            ["text", 120, 160, 12, "你好", "right"],
        ]
    )
    assert (scene["width"], scene["height"]) == (1200, 800)
    rect, line, text, triangle, other = scene["strokes"]
    assert rect == {
        "color": "#aabbcc",
        "width": 3,
        "fill": "#fedcba",
        "closed": True,
        "points": [[10, 30], [410, 30], [410, 130], [10, 130]],
    }
    assert line["points"] == [[10, 20], [40, 50], [80, 50]]
    assert line["fill"] is None and not line["closed"]
    assert text == dict(x=100, y=80, size=24, text="Label", align="center", color="#aabbcc")
    assert triangle["fill"] is None and triangle["closed"] and len(triangle["points"]) == 3
    assert other["align"] == "right"


def test_round_shapes_are_smooth_and_closed_while_arrow_is_open():
    circle, ellipse, rounded, shaft, tip = compile_scene(
        [
            ["circle", 200, 200, 80],
            ["ellipse", 200, 200, 80, 40],
            ["rect", 10, 20, 120, 40, 30],
            ["arrow", 35, 50, 180, 50],
        ]
    )["strokes"]
    for stroke, ry in ((circle, 80), (ellipse, 40)):
        assert stroke["closed"]
        assert len(stroke["points"]) >= 28
        for x, y in stroke["points"]:
            assert ((x - 200) / 80) ** 2 + ((y - 200) / ry) ** 2 == pytest.approx(1)
    xs, ys = zip(*rounded["points"], strict=True)
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx((10, 20, 130, 60))
    assert [10, 20] not in rounded["points"]
    assert not shaft["closed"] and not tip["closed"]
    assert shaft["points"][-1] == tip["points"][1] == [180, 50]
    assert tip["points"][0][1] > 50 > tip["points"][-1][1]


def test_path_implicit_lines_exponents_relative_coordinates_and_subpaths():
    first, second, third = _path("m1e2,1e2 10-20 h+20 v40H80V100z m.5.5 10,10 M10 10 20 20 30 10")
    assert first["points"] == [[100, 100], [110, 80], [130, 80], [130, 120], [80, 120], [80, 100]]
    assert first["closed"] and not second["closed"]
    assert second["points"] == [[100.5, 100.5], [110.5, 110.5]]
    assert third["points"] == [[10, 10], [20, 20], [30, 10]]


def test_smooth_controls_reflect_only_the_previous_matching_segment():
    shorthand = _path("M10 120 q30 -60 60 0 t60 0 l30 0 t60 0 c0 -30 60 -30 60 0 s60 30 60 0")
    expanded = _path(
        "M10 120 Q40 60 70 120 Q100 180 130 120 L160 120 Q160 120 220 120 "
        "C220 90 280 90 280 120 C280 150 340 150 340 120"
    )
    assert shorthand == expanded
    assert [40, 90] in shorthand[0]["points"] and [100, 150] in shorthand[0]["points"]


def test_flattening_preserves_loops_and_turns_and_avoids_oversampling_lines():
    line, loop, turn = _path("M0 0 C20 20 30 30 40 40 M200 200 C100 0 300 0 200 200Z M10 10 Q100 10 20 10")
    assert len(line["points"]) == 2
    assert loop["closed"] and [200, 50] in loop["points"]
    assert max(x for x, y in turn["points"]) > 57


def test_arcs_include_correct_endpoint_and_follow_sweep_and_large_flags():
    upper = _path("M50 50 A 5 5 0 0 1 150 50")[0]["points"]
    lower = _path("M50 50 a50 50 0 00100 0")[0]["points"]
    assert upper[-1] == lower[-1] == [150, 50]
    assert min(y for x, y in upper) == pytest.approx(0, abs=0.45)
    assert max(y for x, y in lower) == pytest.approx(100, abs=0.45)
    large = _path("M200 200 A90 65 35 1 1 240 240")[0]["points"]
    small = _path("M200 200 A90 65 35 0 1 240 240")[0]["points"]
    assert len(large) > len(small)
    assert _path("M0 0 A0 4 0 1 1 3 4") == _path("M0 0 L3 4")


def test_fit_centers_includes_outline_and_preserves_the_original():
    scene = compile_scene([["pen", "#123456", 4], ["rect", 10, 20, 96, 46], ["text", 58, 43, 10, "label"]])
    original = copy.deepcopy(scene)
    fitted = fit(scene, {"left": 60, "top": 50, "width": 300, "height": 300})
    assert fitted == fit(scene, (60, 50, 300, 300))
    rect, text = fitted["strokes"]
    assert rect["points"] == [[66, 131], [354, 131], [354, 269], [66, 269]]
    assert rect["width"] == 12
    assert (text["x"], text["y"], text["size"]) == (210, 200, 30)
    assert scene == original


def test_fit_text_only_and_straight_line():
    scene = compile_scene([["text", 100, 100, 14, "Wide label", "left"]])
    text = fit(scene, (10, 0, 100, 300))["strokes"][0]
    assert text["x"] == pytest.approx(10)
    assert text["y"] == pytest.approx(150)
    line = fit(_line_scene(), (-25, -50, 50, 100))["strokes"][0]
    assert line["points"][0][1] == line["points"][1][1] == 0
    assert line["points"][0][0] - line["width"] / 2 == pytest.approx(-25)


def _line_scene():
    return compile_scene([["line", 1, 5, 20, 5]])


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [],
        ["rect"],
        [[]],
        [None],
        [["foo", 1]],
        [["pen", "#ff0", 3]],
        [["pen", "red", 1]],
        [["pen", "#fff", 0]],
        [["fill", "url(#x)"]],
        [["line", 1, 2, 1, 2]],
        [["rect", 20, 20, -10, 10]],
        [["ellipse", 8, 8, 10, 5]],
        [["circle", 50, 50, 0]],
        [["polygon", 1, 2, 2, 1]],
        [["line", 1, 3, 5, 5, 6]],
        [["arrow", 100, 100, 100, 100]],
        [["line", 0, 0, 1201, 800]],
        [["text", 10, 10, 10, ""]],
        [["text", 10, 10, 10, "x", []]],
        [["text", 10, 10, 10, "\n"]],
        [["text", 10, 10, 10, "a" * 121]],
        [["text", 10, 10, 200, "x"]],
        [["line", 0, 0, math.inf, 1]],
        [["circle", True, 2, 1]],
        [["line", 0, 0, math.nan, 2]],
        [["line", 10**500, 10, 20, 10]],
    ],
)
def test_reject_invalid_commands_before_drawing(bad):
    with pytest.raises(ValueError):
        compile_scene(bad)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "M50 50",
        "M0 0Z",
        "L2 3",
        "Z",
        "M0,0Q3 4 5",
        "M 2 3 X 40 4",
        "M0 0 L1 1,",
        "M0,,0 L20 30",
        "M20 20L10 10Z1 2",
        "M1 2l1e309 1",
        "M10 10A7 4 0 2 0 20 20",
        "M1 2L3 4 M9 9",
        "M10 10L20 20 <script>alert(1)</script>",
        "M1 1l2 2 " * 2000,
    ],
)
def test_path_parser_rejects_incomplete_or_unsafe_input(bad):
    with pytest.raises(ValueError, match="command 2"):
        compile_scene([["circle", 8, 8, 2], ["path", bad]])


def test_scene_limits_reject_instead_of_truncating():
    with pytest.raises(ValueError, match="commands"):
        compile_scene([["line", 1, 2, 3, 4]] * 241)
    with pytest.raises(ValueError, match="too many strokes"):
        _path("M10 10L20 20 " * 257)
    with pytest.raises(ValueError, match="too many drawing points"):
        compile_scene([["circle", 600, 400, 400]] * 200)


@pytest.mark.parametrize("box", [(0, 0, 0, 1), [0, 0, 8, -1], [math.nan, 1, 1, 1], {}, None])
def test_fit_rejects_invalid_boxes(box):
    with pytest.raises(ValueError):
        fit(_line_scene(), box)


def test_spoked_disc_masks_crossing_lines_without_hiding_its_own_spokes():
    pytest.importorskip("PIL")
    from neo2.core.agent import ink_layers

    scene = compile_scene([["line", 20, 150, 310, 150], ["radial", 160, 150, 70, 7]])
    result = ink_layers.outlines(scene)
    left, right, outside, inside, hub, *rays = result["strokes"]
    assert len(rays) == 7
    assert outside["width"] >= 9 > inside["width"]
    assert all(s["closed"] for s in (outside, inside, hub))
    assert left["points"][0] == [20, 150] and right["points"][-1] == [310, 150]
    assert left["points"][-1][0] == pytest.approx(90, abs=1)
    assert right["points"][0][0] == pytest.approx(230, abs=1)
    for ray in rays:
        assert math.dist([160, 150], ray["points"][0]) == pytest.approx(.17 * 70)
        assert math.dist([160, 150], ray["points"][1]) == pytest.approx(.73 * 70)


def test_occlusion_clips_closed_contours_and_preserves_transparent_and_unrelated_ones():
    pytest.importorskip("PIL")
    from neo2.core.agent import ink_layers

    commands = [["rect", 10, 10, 80, 80], ["ellipse", 44, 51, 12, 8],
                ["rect", 130, 150, 50, 50], ["fill", "#fff"], ["rect", 33, 7, 34, 90]]
    scene = compile_scene(commands)
    assert ink_layers.outlines(compile_scene(commands[:3])) == compile_scene(commands[:3])
    result = ink_layers.outlines(scene)
    a, b, rect, front = result["strokes"]
    assert front == scene["strokes"][-1] and rect == scene["strokes"][2]
    assert not a["closed"] and not b["closed"]
    assert all(x <= 34 or x >= 66 for stroke in (a, b) for x, _ in stroke["points"])
    assert scene["strokes"][0]["closed"]


@pytest.mark.parametrize("op", [["radial", 45, 65, 18, 2], ["radial", 45, 65, 18, 4.5],
                                ["rays", 45, 65, 20, 15, 8], ["rays", 45, 65, 0, 33, 300]])
def test_reject_bad_radial_geometry(op):
    with pytest.raises(ValueError):
        compile_scene([op])
