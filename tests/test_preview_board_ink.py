"""External drawing, exercised with in-memory AX references, mock events and synthetic frames."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from neo2.core.agent import board_ink as ink
from neo2.core.agent import grounding, ink_verify
from neo2.core.agent.registry import USERS_WORDS, ToolContext
from neo2.core.config import settings
from neo2.core.tools.computer import ax, background, gates, screen
from neo2.core.tools.computer import input as inp

SCENE = {"width": 1200, "height": 800, "strokes": [
    {"points": [[500, 450], [700, 450]]},
    {"points": [[200, 670], [600, 130], [1000, 670]], "closed": True},
]}
BOX = (-720, 175, 600, 460)
WINDOW = (-780, 75, 760, 640)


def test_scene_scaling_and_closure():
    triangle, line = ink._paths(SCENE, BOX)
    assert triangle[-1] == triangle[0]
    assert line[0] != line[-1]
    assert all(ax._inside(x, y, BOX) for x, y in triangle + line)
    assert (line[-1][0] - line[0][0]) == pytest.approx(86)
    assert triangle[0] == pytest.approx((-592, 521.1))


@pytest.mark.parametrize("stroke", [
    {"points": [[100, 100], [100, 100]]}, {"points": [[50, 50], [float("nan"), 5]]},
    {"points": [[50, 50], [1300, 80]]}, {"text": "Caption"}, {"points": [[100, 50], [120, 53]]},
    {"points": [[0, 0], [1200, 800]] * 500},
])
def test_preflight_never_clips_or_skips_invalid_strokes(stroke):
    with pytest.raises(ValueError):
        ink._paths(dict(SCENE, strokes=[stroke]), BOX)


@pytest.mark.parametrize("retina", [1, 2])
def test_actual_line_evidence_required(retina):
    paths = ink._paths(SCENE, BOX)
    empty = Image.new("RGB", (600*retina, 460*retina), "#333333")
    assert ink._blank(empty, BOX, paths)
    assert not ink._verified(empty, empty, BOX, paths)
    changed = empty.copy()
    pen = ImageDraw.Draw(changed)
    triangle, line = ink_verify.mapped(empty, BOX, paths)
    x, y = line[-1]
    pen.ellipse((x-6, y-6, x+6, y+6), fill="white")
    assert not ink._verified(empty, changed, BOX, paths)
    pen.line(triangle, fill="orange", width=3*retina)
    assert not ink._verified(empty, changed, BOX, paths)
    pen.line(line, fill="orange", width=3*retina)
    assert ink._verified(empty, changed, BOX, paths)
    assert not ink._blank(changed, BOX, paths)
    pen.rectangle((0, 0, 80, 80), fill="white")
    assert not ink._verified(empty, changed, BOX, paths)


@pytest.fixture
def fake(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    target = background.Target("Drawing Studio", 101, 55, object(), WINDOW)
    canvas, pen = object(), object()
    attrs = {target.ref: {"AXDocument": "Document 1"}, pen: {"AXRole": "AXButton", "AXTitle": "Pen", "AXValue": 1},
             canvas: {"AXRole": "AXImage", "AXDescription": "Drawing canvas"}}
    boxes = {canvas: BOX, pen: (-700, 100, 85, 40)}
    items = [SimpleNamespace(role="AXImage", subrole="", title="Drawing canvas", ref=canvas),
             SimpleNamespace(role="AXButton", subrole="", title="Pen", ref=pen)]
    words = "In Drawing Studio, draw a triangle on this whiteboard"
    data = SimpleNamespace(
        target=target, canvas=canvas, pen=pen, attrs=attrs, items=items, boxes=boxes, events=[],
        front=SimpleNamespace(pid=target.pid, wid=target.wid, document="Document 1"),
        ctx=ToolContext(user_text=words, extras={USERS_WORDS: words}), source={"drag", "screenshot", "ax_tree"},
        image=Image.new("RGB", WINDOW[2:], "white"), task=grounding.request(words), show_ink=True, hook=None,
    )
    assert data.task is not None
    monkeypatch.setattr(background.Target, "valid", lambda self: self is target)
    monkeypatch.setattr(background.Target, "owns", lambda self, ref: ref in attrs)
    monkeypatch.setattr(ax, "_app_el", lambda pid: object())
    monkeypatch.setattr(ax, "_expose_web", lambda *_: False)
    monkeypatch.setattr(ax, "secure", lambda ref: False)
    monkeypatch.setattr(ax, "_attrs", lambda ref, names: attrs[ref])
    monkeypatch.setattr(ax, "_element_at", lambda *_: canvas)
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b and a is not None)
    monkeypatch.setattr(ax, "visible_controls", lambda *_a, **_k: items)
    monkeypatch.setattr(ax, "visible_frame", boxes.get)
    monkeypatch.setattr(ax, "hit", lambda *_: ax.Hit(pid=target.pid, app=target.app, role="AXImage",
                                                     label="Drawing canvas", window=target.ref, el=canvas))
    monkeypatch.setattr(screen, "can_capture", lambda: True)
    monkeypatch.setattr(screen, "_grab_window", Mock(side_effect=lambda wid: (data.image.copy(), "fake")))
    monkeypatch.setattr(gates, "_needs_input", lambda: None)
    monkeypatch.setattr(gates, "_input_doubt", lambda: "")
    monkeypatch.setattr(gates, "_protected_hit", AsyncMock(return_value=False))
    monkeypatch.setattr(gates, "_gate_click", AsyncMock(return_value=None))
    monkeypatch.setattr(gates, "_gate_drop", AsyncMock(return_value=None))
    monkeypatch.setattr(ink, "bus", lambda: AsyncMock())
    monkeypatch.setattr(inp.Q, "CGEventPost", lambda *_: pytest.fail("global input forbidden"))
    monkeypatch.setattr(inp, "_pause", lambda *_: None)
    monkeypatch.setattr(inp.cursor, "point", lambda *_: None)
    monkeypatch.setattr(inp.Q, "CGDisplayBounds", lambda *_: SimpleNamespace(size=SimpleNamespace(height=1200)))
    monkeypatch.setattr(inp.Q, "CGMainDisplayID", lambda: 5)
    monkeypatch.setattr(inp.Q, "CGEventCreateMouseEvent", lambda _, kind, p, button: (kind, p))
    monkeypatch.setattr(inp.Q, "CGEventSetIntegerValueField", lambda *_: None)
    monkeypatch.setattr(inp.Q, "CGEventSetFlags", lambda _, flags: None)
    monkeypatch.setattr(inp, "_window_event", lambda ev, wid, *_: (*ev, wid))

    def post(pid, event):
        kind, point, wid = event
        assert (pid, wid) == (target.pid, target.wid)
        assert ax._inside(*point, BOX)
        if kind == inp.Q.kCGEventLeftMouseDragged and data.show_ink:
            line = [(x-WINDOW[0], y-WINDOW[1]) for x, y in (data.events[-1][1], point)]
            ImageDraw.Draw(data.image).line(line, fill="#001122", width=3)
        data.events.append((kind, point))
        if data.hook:
            data.hook(kind)
    monkeypatch.setattr(inp, "_post_to_pid", post)
    return data


async def _run(fake):
    with background.using(fake.target):
        return await ink.perform(SCENE, fake.task, fake.ctx, fake.source, "test", fake.target, fake.front)


async def test_real_path_to_synthetic_board(fake):
    result = await _run(fake)
    assert result.stopped == "done", result.text
    kinds = [kind for kind, _ in fake.events]
    assert kinds.count(inp.Q.kCGEventLeftMouseDown) == kinds.count(inp.Q.kCGEventLeftMouseUp) == 2
    assert kinds.count(inp.Q.kCGEventLeftMouseDragged) > 8
    assert fake.ctx.taint == ["screen"]
    assert gates._gate_drop.await_count == gates._gate_click.await_count == 2
    assert all(c.args == (fake.target.wid,) for c in screen._grab_window.call_args_list)


@pytest.mark.parametrize(("words", "expected"), [
    ("Draw a lighthouse on the whiteboard", "done"),
    ("Illustrate an arch on this canvas", "done"),
    ("Draw a whiteboard", "needs_user"),
    ("Draw a house on a new canvas", "needs_user"),
    ("Draw a house on this whiteboard then share it", "needs_user"),
])
async def test_direct_surface_request_required(fake, monkeypatch, words, expected):
    fake.task = grounding.Task(words)
    fake.ctx = ToolContext(user_text=words, extras={USERS_WORDS: words})
    monkeypatch.setattr(grounding, "request", lambda _: fake.task)
    assert (await _run(fake)).stopped == expected
    assert bool(fake.events) == (expected == "done")


@pytest.mark.parametrize("reason", [
    "untrusted", "different", "wrong_doc", "wrong_app", "permission", "source", "no_tool", "no_canvas",
    "ambiguous", "dialog", "existing", "protected", "gate", "hit", "moved", "not_drawing", "no_capture", "tainted",
])
async def test_no_event_if_unverified(fake, reason, monkeypatch):
    if reason == "untrusted":
        fake.ctx.extras.clear()
    elif reason == "tainted":
        fake.ctx.taint.append("web")
    elif reason == "different":
        fake.front.wid += 1
    elif reason == "wrong_doc":
        fake.attrs[fake.target.ref]["AXDocument"] = "Another document"
    elif reason == "wrong_app":
        words = "In Another App, draw a triangle on this whiteboard"
        fake.task = grounding.request(words)
        fake.ctx = ToolContext(user_text=words, extras={USERS_WORDS: words})
    elif reason == "permission":
        monkeypatch.setattr(gates, "_needs_input", lambda: "no permission")
    elif reason == "source":
        fake.source.remove("drag")
    elif reason == "no_tool":
        fake.attrs[fake.pen]["AXValue"] = 0
    elif reason == "no_canvas":
        fake.attrs[fake.canvas]["AXDescription"] = "Preview"
    elif reason == "ambiguous":
        extra = object()
        fake.items.append(SimpleNamespace(role="AXImage", subrole="", title="Canvas", ref=extra))
        fake.attrs[extra] = dict(fake.attrs[fake.canvas])
        fake.boxes[extra] = BOX
    elif reason == "dialog":
        fake.attrs[fake.target.ref]["AXModal"] = True
    elif reason == "existing":
        fake.image.putpixel((350, 330), (0, 0, 0))
    elif reason == "protected":
        gates._protected_hit.return_value = True
    elif reason == "gate":
        gates._gate_drop.return_value = "Needs confirmation"
    elif reason == "hit":
        monkeypatch.setattr(ax, "hit", lambda *_: ax.Hit(pid=101, app="Drawing Studio", window=fake.target.ref,
                                                         el=fake.pen, role="AXButton"))
    elif reason == "moved":
        monkeypatch.setattr(ax, "_element_at", lambda *_: fake.pen)
    elif reason == "not_drawing":
        words = "In Drawing Studio, type draw a triangle on this whiteboard"
        fake.task = grounding.request(words)
        fake.ctx = ToolContext(user_text=words, extras={USERS_WORDS: words})
    elif reason == "no_capture":
        monkeypatch.setattr(screen, "can_capture", lambda: False)
    assert (await _run(fake)).stopped == "needs_user"
    assert not fake.events


async def test_no_ink_no_further_strokes(fake):
    fake.show_ink = False
    result = await _run(fake)
    assert result.stopped == "needs_user" and "pen marks" in result.text
    assert sum(kind == inp.Q.kCGEventLeftMouseDown for kind, _ in fake.events) == 1


async def test_interrupted_path_always_releases(fake, monkeypatch):
    def switch(kind):
        if kind == inp.Q.kCGEventLeftMouseDragged:
            monkeypatch.setattr(ax, "_element_at", lambda *_: fake.pen)
    fake.hook = switch
    result = await _run(fake)
    assert result.stopped == "needs_user"
    assert fake.events[-1] == (inp.Q.kCGEventLeftMouseUp, fake.events[-2][1])


async def test_cancel_releases_before_returning(fake):
    pressed, resume = threading.Event(), threading.Event()

    def freeze(kind):
        if kind == inp.Q.kCGEventLeftMouseDown:
            pressed.set()
            resume.wait(1)
    fake.hook = freeze
    job = asyncio.create_task(_run(fake))
    assert await asyncio.to_thread(pressed.wait, 2)
    job.cancel()
    await asyncio.sleep(0)
    resume.set()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert fake.events[-1] == (inp.Q.kCGEventLeftMouseUp, fake.events[-2][1])


def test_no_input_without_binding(fake):
    with pytest.raises(ax.OffLimits):
        inp.ink_stroke(fake.target, fake.canvas, ink._paths(SCENE, BOX)[0], threading.Event(), lambda: None)
    assert not fake.events


@pytest.mark.parametrize("stop", ["none", "move", "window", "focus", "other_button", "cancel"])
def test_foreground_pen_releases_and_never_retargets(fake, monkeypatch, stop):
    from neo2.core.tools.computer import focus

    target, q = fake.target, inp.Q
    cancel = threading.Event()
    path = ink._paths(SCENE, BOX)[0][:5]
    pointer = SimpleNamespace(position=(0, 0), down=False, wid=target.wid, pid=target.pid, other=False)
    monkeypatch.setattr(target.__class__, "check_point", lambda self, *p: None)
    monkeypatch.setattr(inp, "mouse_position", lambda: pointer.position)
    monkeypatch.setattr(ax, "click_window_at", lambda *_: pointer.wid)
    monkeypatch.setattr(focus, "front_app", lambda: (target.app, pointer.pid))
    monkeypatch.setattr(q, "CGEventGetType", lambda ev: ev[0])
    monkeypatch.setattr(q, "CGEventGetLocation", lambda ev: SimpleNamespace(x=ev[1][0], y=ev[1][1]))
    monkeypatch.setattr(q, "CGEventSetLocation", lambda ev, pt: ev.__setitem__(1, pt))
    monkeypatch.setattr(q, "CGEventCreateMouseEvent", lambda _, kind, p, button: [kind, p])
    monkeypatch.setattr(q, "CGEventSourceButtonState", lambda _, b: pointer.down if b == 0 else pointer.other)
    events = []

    def dispatch(ev):
        kind, point = ev
        events.append((kind, point))
        pointer.position = point
        if kind == q.kCGEventLeftMouseDown:
            pointer.down = True
        if kind == q.kCGEventLeftMouseUp:
            pointer.down = False
        if kind == q.kCGEventLeftMouseDragged:
            if stop == "move":
                pointer.position = (50, 70)
            if stop == "window":
                pointer.wid += 1
            if stop == "focus":
                pointer.pid += 1
            if stop == "other_button":
                pointer.other = True
            if stop == "cancel":
                cancel.set()

    monkeypatch.setattr(q, "CGEventPost", lambda _, ev: dispatch(ev))
    with background.using(target):
        pen = inp.ForegroundPen(target, fake.canvas, BOX)

        def draw():
            inp.ink_stroke(target, fake.canvas, path, cancel, target.require, pen=pen)

        if stop == "none":
            draw()
        else:
            with pytest.raises((ax.OffLimits, ValueError)):
                draw()
    kinds = [ev[0] for ev in events]
    assert kinds.count(q.kCGEventLeftMouseDragged) == (len(path)-1 if stop == "none" else 1)
    assert kinds[-1] == q.kCGEventLeftMouseUp and not pointer.down
    assert not fake.events
    if stop == "move":
        assert pointer.position == (50, 70)
