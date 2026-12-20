"""Offline checks for native drawing in an existing browser document."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from neo2.core.agent import board_ink, drawing, grounding, ink_verify, screen_task, web_controls
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, ToolContext
from neo2.core.config import settings
from neo2.core.tools.computer import ax, background, focus, screen

WINDOW = (-480, 53, 400, 300)
PEN = (-440, 96, 40, 40)
OPTION = (-372, 100, 40, 40)


def _palette(scale, first, second):
    width, height = WINDOW[2:]
    image = Image.new("RGB", (width * scale, height * scale), "#ffffff")
    draw = ImageDraw.Draw(image)
    for (x, y, w, h), icon in ((PEN, first), (OPTION, second)):
        left, top = (x - WINDOW[0]) * scale, (y - WINDOW[1]) * scale
        draw.rectangle((left, top, left + w * scale - 1, top + h * scale - 1), fill="#eeeeee")
        if icon:
            draw.line([(left + a * scale, top + b * scale) for a, b in icon],
                      width=3 * scale, fill="#222222", joint="curve")
    return image


_NIB = [(9, 31), (11, 24), (25, 10), (30, 15), (16, 29), (9, 31)]
_ERASER = [(9, 10), (17, 10), (30, 23), (23, 30), (10, 17), (9, 10)]


@pytest.mark.parametrize("scale", [1, 2])
def test_checked_option_matches_the_pen_at_window_scale(scale):
    image = _palette(scale, _NIB, _NIB)
    assert board_ink._icon_match(image, WINDOW, PEN, OPTION)


@pytest.mark.parametrize("first,second", [(_NIB, _ERASER), (_NIB, None), (None, None)])
def test_unlabeled_toggle_requires_real_matching_ink_icons(first, second):
    image = _palette(2, first, second)
    assert not board_ink._icon_match(image, WINDOW, PEN, OPTION)


@pytest.mark.parametrize("case", ["pen", "eraser", "other_frame", "off", "hidden", "disabled", "preset", "ambiguous"])
def test_only_one_checked_pen_in_the_same_web_area_counts(monkeypatch, case):
    bound = SimpleNamespace(frame=WINDOW, wid=32, require=Mock())
    frame = object()
    pen = SimpleNamespace(title="Pencil", visible=PEN, ref=object())
    choice = SimpleNamespace(title="Preset 2" if case == "preset" else "", visible=OPTION, ref=object())
    tools = [pen, choice]
    if case == "ambiguous":
        tools.append(SimpleNamespace(title="", visible=OPTION, ref=object()))
    state = {"AXRole": "AXCheckBox", "AXValue": int(case != "off"), "AXEnabled": case != "disabled",
             "AXHidden": case == "hidden", "AXParent": object() if case == "other_frame" else frame}
    monkeypatch.setattr(ax, "_same", lambda lhs, rhs: lhs is rhs)
    monkeypatch.setattr(ax, "_attrs", lambda ref, _: state if ref is not state["AXParent"] else {"AXRole": "AXWebArea"})
    picture = _palette(2, _NIB, _ERASER if case == "eraser" else _NIB)
    grab = Mock(return_value=(picture, "test"))
    monkeypatch.setattr(screen, "_grab_window", grab)
    result = board_ink._palette_pen(bound, tools, frame, pen)
    if case == "pen":
        assert result is choice.ref
        grab.assert_called_once_with(bound.wid)
    else:
        assert result is None


@pytest.mark.parametrize(("command", "title", "uses_current"), [
    ("Draw a car", "Untitled | Whiteboard", True),
    ("Draw a car", "Daily notes", False),
    ("Draw a car", "NEO · Whiteboard", False),
    ("Draw a car on a new whiteboard", "Untitled | Whiteboard", False),
    ("Open a new whiteboard and draw a car", "Untitled | Whiteboard", False),
])
async def test_bare_request_prefers_only_the_front_board(monkeypatch, command, title, uses_current):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    target = SimpleNamespace(app="Paper Studio", pid=10, wid=55, ref=object())
    monkeypatch.setattr(screen_task.gates, "_needs_input", lambda: None)
    monkeypatch.setattr(focus, "front_app", lambda: (target.app, target.pid))
    monkeypatch.setattr(background, "bind", lambda app, pid: target if (app, pid) == (target.app, target.pid) else None)
    monkeypatch.setattr(ax, "_attr", lambda ref, key: title if ref is target.ref and key == "AXTitle" else None)
    monkeypatch.setattr(screen_task, "_front", lambda: target)
    web = AsyncMock(return_value=None)
    local = AsyncMock(return_value=AgentResult("local"))
    native = AsyncMock(return_value=AgentResult("existing"))
    monkeypatch.setattr(web_controls, "perform", web)
    monkeypatch.setattr(drawing, "perform_local", local)
    monkeypatch.setattr(drawing, "perform_native", native)
    ctx = ToolContext(user_text=command, extras={USERS_WORDS: command})
    result = await screen_task.run(grounding.request(command), ctx, None, "test", source={"browser_open"})
    if uses_current:
        assert result.text == "existing"
        assert ctx.extras[drawing.ACTIVE_BOARD] is target
        local.assert_not_awaited()
        assert native.await_args and native.await_args.args[-2] is target
        assert web.await_args and web.await_args.kwargs["target"] is target
    else:
        assert result.text == "local"
        assert drawing.ACTIVE_BOARD not in ctx.extras
        web.assert_not_awaited()
        native.assert_not_awaited()


def _grid(scale, vertical=True):
    width, height = WINDOW[2] * scale, WINDOW[3] * scale
    image = Image.new("RGB", (width, height), (242,) * 3)
    draw = ImageDraw.Draw(image)
    for y in range(0, height, 20 * scale):
        draw.line((0, y, width, y), width=scale, fill=(228,) * 3)
    if vertical:
        for x in range(0, width, 20 * scale):
            draw.line((x, 0, x, height), width=scale, fill=(228,) * 3)
            for y in range(0, height, 20 * scale):
                draw.point((x, y), fill=(214,) * 3)
    return image


@pytest.mark.parametrize("scale", [1, 2])
def test_grid_intersections_are_paper_but_existing_work_is_protected(scale):
    paths = [[(-420, 93), (-140, 283)]]
    image = _grid(scale)
    assert ink_verify.blank(image, WINDOW, paths)
    image.putpixel((200 * scale, 140 * scale), (15, 15, 15))
    assert not ink_verify.blank(image, WINDOW, paths)


def test_stripes_or_colored_marks_are_not_neutral_graph_paper():
    paths = [[(-420, 93), (-140, 283)]]
    assert not ink_verify.blank(_grid(1, vertical=False), WINDOW, paths)
    image = _grid(1)
    image.putpixel((200, 140), (232, 227, 228))
    assert not ink_verify.blank(image, WINDOW, paths)


@pytest.mark.parametrize("scale", [1, 2])
def test_fit_ink_around_existing_work_inside_safe_bounds(scale):
    scene = {"height": 800, "width": 1200, "strokes": [
        {"points": [[0, 0], [1100, 550], [0, 700]], "closed": True, "bold": True}]}
    image = _grid(scale)
    inner = (-460, 73, 360, 260)
    assert ink_verify.place(scene, image, WINDOW, inner) == ink_verify.paths(scene, inner)
    ImageDraw.Draw(image).rectangle((0, 0, 175*scale, 300*scale), fill="black")
    result = ink_verify.place(scene, image, WINDOW, inner)
    assert len(result) == 3 and ink_verify.blank(image, WINDOW, result)
    assert all(-305 < x < -100 and 73 < y < 333 for path in result for x, y in path)
    for x in range(175, 400, 12):
        ImageDraw.Draw(image).line([(x*scale, 0), (x*scale, 300*scale)], fill="red", width=scale)
    with pytest.raises(ValueError):
        ink_verify.place(scene, image, WINDOW, inner)
