"""Mock AX and window-server identities. No real input or screenshots."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from neo2.core.agent import screen_task as screen
from neo2.core.agent import window_flow as flow
from neo2.core.agent.registry import RegisteredTool, Registry, ToolContext
from neo2.core.tools.computer import ax, background

OLD = background.Target("Editor", 33, 1, "old", (0, 0, 100, 80))
NEW = replace(OLD, wid=2, ref="new")
WINDOW = screen.Window("Editor", 33, 1, "doc")
BUTTON = ax.Element("a", "AXButton", "New", "", 8, 8, 55, 20, visible=(8, 8, 55, 20))


@pytest.fixture
def scene(monkeypatch):
    state = SimpleNamespace(focus=OLD, windows=[OLD], main="old", docs={"old": "doc"},
                            role="AXWindow", subrole="AXStandardWindow")
    monkeypatch.setattr(background.Target, "valid", lambda self: self == state.focus)
    monkeypatch.setattr(background, "bind", lambda app, pid: state.focus)
    monkeypatch.setattr(flow, "_inventory", lambda pid: (
        tuple(w.ref for w in state.windows), frozenset(w.wid for w in state.windows)))
    monkeypatch.setattr(ax, "_same", lambda a, b: a == b)
    monkeypatch.setattr(ax, "_app_el", lambda pid: "root")
    monkeypatch.setattr(ax, "_attr", lambda ref, key: {
        "AXDocument": state.docs.get(ref), "AXMainWindow": state.main, "AXSubrole": state.subrole,
    }.get(key))
    monkeypatch.setattr(ax, "_attrs", lambda ref, keys: {"AXRole": state.role, "AXSubrole": state.subrole})
    return state


def expect():
    return flow.before(OLD, "Create a new document", "hotkey", {"keys": "cmd+n"}, None, "", False)


def test_unrelated_or_ambiguous_transition_never_rebinds(scene):
    pending = expect()
    assert pending
    scene.windows.append(NEW)
    scene.focus = NEW
    assert flow.successor(OLD, WINDOW, pending, None) == (NEW, "new", None)
    assert not flow.successor(OLD, WINDOW, None, None)
    assert not flow.successor(OLD, WINDOW, replace(pending, expires=0), None)
    assert not flow.successor(OLD, WINDOW, replace(pending, windows={1, 2}), None)
    scene.subrole = "AXSystemDialog"
    assert not flow.successor(OLD, WINDOW, pending, None)
    scene.subrole = "AXStandardWindow"
    scene.windows.append(replace(NEW, wid=3, ref="other"))
    assert not flow.successor(OLD, WINDOW, pending, None)
    scene.windows.pop()
    scene.focus = replace(NEW, pid=77)
    assert not flow.successor(OLD, WINDOW, pending, None)


def test_resize_requires_unchanged_document(scene):
    scene.focus = replace(OLD, frame=(3, 10, 350, 200))
    assert flow.successor(OLD, WINDOW, None, None)[1] == "resize"
    scene.docs["old"] = "another"
    assert not flow.successor(OLD, WINDOW, None, None)


def test_follow_only_requested_destination(scene):
    pending = flow.before(OLD, "Open link", "ax_press", {}, BUTTON, "https://example.org/news", False)
    scene.focus = NEW
    scene.windows.append(NEW)
    scene.docs["new"] = "https://example.org/login"
    assert not flow.successor(OLD, WINDOW, pending, None)
    scene.docs["new"] = pending.href
    assert flow.successor(OLD, WINDOW, pending, None)[1] == "link"


def test_dialog_must_have_owner_and_return_to_same_document(scene):
    pending = flow.before(OLD, "Choose options", "ax_press", {}, replace(BUTTON, title="Options"), "", False)
    scene.focus = NEW
    scene.windows.append(NEW)
    scene.subrole = "AXDialog"
    scene.main = "other"
    assert not flow.successor(OLD, WINDOW, pending, None)
    scene.main = OLD.ref
    _, kind, owner = flow.successor(OLD, WINDOW, pending, None)
    assert kind == "dialog"
    closing = flow.before(NEW, "Choose options", "ax_press", {}, replace(BUTTON, title="Done"), "", True)
    dialog = replace(WINDOW, wid=2, document="")
    scene.focus = OLD
    assert not flow.successor(NEW, dialog, closing, owner)
    scene.windows.remove(NEW)
    assert flow.successor(NEW, dialog, closing, owner)[1] == "return"
    scene.docs["old"] = "other"
    assert not flow.successor(NEW, dialog, closing, owner)


@pytest.mark.asyncio
async def test_follow_expires_controls_and_restarts_reader_only_for_this_job(scene, monkeypatch):
    p = screen.Planner(object(), ToolContext(), "Create a new document", WINDOW)
    p.controls = {"a": BUTTON}
    p.stream = AsyncMock()
    started = []
    monkeypatch.setattr(p, "start_stream", lambda: started.append(background.current()), raising=False)
    p.expected_window = expect()
    scene.focus = NEW
    scene.windows.append(NEW)
    with background.using(OLD):
        with background.using(OLD):
            assert await asyncio.create_task(p._follow_window())
            assert background.current() is NEW
            assert not background.follow(OLD, NEW)
            assert not background.follow(NEW, replace(NEW, pid=42))
        assert background.current() is OLD
    assert started == [NEW] and not p.controls
    p.stream.close.assert_awaited_once()
    assert p.ctx.get(background.SAVED) == NEW


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "route", "pressable", "center"), [
    ("click", "ax_press", True, False), ("ax_press", "click", False, True),
    ("ax_press", "ax_press", True, True), ("click", None, False, False),
])
async def test_switch_only_before_dispatch(scene, monkeypatch, asked, route, pressable, center):
    monkeypatch.setattr(screen, "_valid", lambda w, el, semantic=False: center or semantic)
    monkeypatch.setattr(ax, "press_action", lambda el: "AXPress" if pressable else "")
    monkeypatch.setattr(screen.owned_browser, "owns", lambda pid: False)
    monkeypatch.setattr(screen.apps, "set_target", lambda app: None)
    p = screen.Planner(object(), ToolContext(user_text="Click New"), "Click New", WINDOW)
    p.controls = {"a": BUTTON}
    invoked = []
    registry = Registry()
    for name in ("click", "ax_press"):
        async def handler(args, ctx, name=name):
            invoked.append((name, args))
            return "Error: uncertain input"

        registry.register(RegisteredTool(name, name, {}, handler))
    with background.using(OLD):
        await p.tools(registry).invoke(asked, {"id": "a"}, p.ctx)
    assert invoked == ([(route, {"id": "a"})] if route else [])
    assert not p.transition and not p.expected_window
