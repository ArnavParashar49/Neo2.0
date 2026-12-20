"""Background commands run under an in-memory capability for one exact window."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import Quartz as Q

from neo2.core.agent import grounding, screen_task
from neo2.core.agent.registry import ToolContext
from neo2.core.config import settings
from neo2.core.tools.computer import apps, ax, background, focus, gates, tools_keys
from neo2.core.tools.computer import input as inp


@pytest.fixture
def target(monkeypatch):
    win = object()
    dest = background.Target("App Two", 4321, 9012, win, (150, 205, 600, 320))
    monkeypatch.setattr(background.Target, "valid", lambda self: True)
    monkeypatch.setattr(ax, "secure", lambda el: False)
    monkeypatch.setattr(inp, "_pause", lambda *_: None)
    monkeypatch.setattr(inp, "_post", lambda ev: pytest.fail("system event"))
    monkeypatch.setattr(focus, "front_app", lambda: pytest.fail("read the user's app"))
    monkeypatch.setattr(apps, "bring_front", lambda *a, **k: pytest.fail("raised a window"))
    return dest


@pytest.mark.parametrize(("words", "app", "goal"), [
    ("In TextEdit, type a sentence", "TextEdit", "type a sentence"),
    ("Hey Neo, in Google Chrome click the second link", "Google Chrome", "click the second link"),
    ("In App Two in the background, press return", "App Two", "press return"),
    ("Open App Two in the background and then type hello", "App Two", "type hello"),
    ("type hello in App Two in the background", "App Two", "type hello"),
    ("In the background, in App Two, scroll down", "App Two", "scroll down"),
    ("In the background, open App Two and type hello", "App Two", "type hello"),
])
def test_named_app_routing(words, app, goal, monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    task = grounding.request(words)
    assert task and (task.app, task.goal) == (app, goal)


def test_literal_words_do_not_open_apps():
    assert not grounding.named('type "in Calendar, click Save"')
    assert not grounding.named("in this window click the first button")
    assert not grounding.named("write a short poem about a city in the background")


def test_duplicate_or_partial_name_is_not_a_capability(monkeypatch):
    monkeypatch.setattr(focus, "pid_running", lambda name: [("Editor", 1), ("Editor", 2), ("Editor Helper", 3)])
    monkeypatch.setattr(ax, "regular", lambda _: True)
    assert background.bind("Editor") is None
    assert background.bind("Edit") is None


def test_independent_context_across_jobs_and_threads(target):
    async def job(dest):
        with background.using(dest):
            await asyncio.sleep(0)
            apps.set_target("Dont persist")
            assert await asyncio.to_thread(background.current) is dest
            assert await asyncio.to_thread(apps.target) == dest.app
        assert background.current() is None

    async def main():
        other = background.Target("Third", 45, 9876, object(), (1, 2, 3, 4))
        await asyncio.gather(job(target), job(other))

    asyncio.run(main())
    assert apps.target() is None


def test_foreground_observer_paused_until_last_window_task_leaves(target, monkeypatch):
    from neo2.core.tools.computer import awareness

    observer = awareness.ActiveWindow()
    observer.running = True
    observer.cancel.clear()
    original = observer.cancel
    monkeypatch.setattr(awareness, "_current", observer)
    with background.using(target):
        with background.using(target):
            assert original.is_set() and observer.pauses == 2
        assert observer.pauses == 1
    assert not observer.pauses and not observer.cancel.is_set()


def test_open_never_activates_target(monkeypatch):
    from neo2.core.tools.computer import tools_apps

    calls = []

    async def run(args):
        calls.append(args)
        return 0, "", ""

    monkeypatch.setattr(background, "bind", lambda app: None)
    monkeypatch.setattr(apps, "_run", run)
    context = ToolContext(extras={background.LAUNCH: "App Two"})
    result = asyncio.run(tools_apps.open_app({"target": "App Two"}, context))
    assert "background" in result
    assert calls == [["open", "-g", "-a", "App Two"]]


def test_covered_window_is_used_for_followup_reads(target, monkeypatch):
    from neo2.core.tools.computer import awareness

    monkeypatch.setattr(awareness, "_front", lambda: pytest.fail("used the foreground app"))
    monkeypatch.setattr(ax, "_attr", lambda ref, attr: "doc" if ref is target.ref else None)
    with background.using(target):
        assert screen_task._front() == screen_task.Window("App Two", 4321, 9012, "doc")
        assert ax.focused_window() == ("App Two", target.ref)
        assert ax.focused_window("Other")[1] is None


def test_pid_local_unicode_and_key_pair(target, monkeypatch):
    sent = []
    el = object()
    monkeypatch.setattr(background.Target, "focus", lambda self: el)
    monkeypatch.setattr(inp, "_post_to_pid", lambda pid, ev: sent.append((pid, Q.CGEventGetType(ev))))
    with background.using(target):
        inp.type_text("Hello 👋")
        inp.hotkey("cmd+j")
    assert sent == [(4321, Q.kCGEventKeyDown), (4321, Q.kCGEventKeyUp)] * 2


def test_changed_field_stops_remaining_chunks(target, monkeypatch):
    sent, field = [], object()
    monkeypatch.setattr(background.Target, "focus", lambda self: object() if sent else field)
    monkeypatch.setattr(inp, "_post_to_pid", lambda pid, ev: sent.append(pid))
    with background.using(target), pytest.raises(ax.OffLimits):
        inp.type_text("abc", chunk=1)
    assert sent == [4321, 4321]


def test_selection_offsets_are_utf16_and_preserve_surrounding_text(target, monkeypatch):
    field = object()
    data = {"AXValue": "A🦊 old!", "AXSelectedTextRange": (4, 3), "AXRole": "AXTextArea"}
    monkeypatch.setattr(background.Target, "focus", lambda self: field)
    monkeypatch.setattr(background.Target, "owns", lambda self, el: el is field)
    monkeypatch.setattr(ax, "_attr", lambda el, key: data[key])
    monkeypatch.setattr(ax, "_attrs", lambda el, keys: {k: data[k] for k in keys})
    monkeypatch.setattr(ax, "_text_range", lambda v: v)
    monkeypatch.setattr(ax.AS, "AXUIElementIsAttributeSettable", lambda *a: (0, True))

    def insert(el, attr, value):
        assert el is field and attr == "AXSelectedText" and value == "new"
        data["AXValue"] = "A🦊 new!"
        return 0

    monkeypatch.setattr(ax, "set_attribute", insert)
    with background.using(target):
        assert "verified" in ax.insert_text(target, "new")


def test_stale_window_rejects_all_input(target, monkeypatch):
    monkeypatch.setattr(background.Target, "valid", lambda self: False)
    monkeypatch.setattr(inp, "_post_to_pid", lambda *a: pytest.fail("input after window lost"))
    with background.using(target):
        assert asyncio.run(gates._guard_front())
        assert screen_task._front() is None
        for operation in (lambda: inp.hotkey("a"), lambda: inp.click(175, 255),
                          lambda: ax.insert_text(target, "test"), lambda: ax.perform_action(object(), "AXPress")):
            with pytest.raises(ax.OffLimits):
                operation()


def test_secure_editor_cannot_be_written(target, monkeypatch):
    monkeypatch.setattr(background.Target, "focus", lambda self: object())
    monkeypatch.setattr(background.Target, "owns", lambda self, el: True)
    monkeypatch.setattr(ax, "_attr", lambda *a: "AXTextField")
    monkeypatch.setattr(ax, "secure", lambda e: True)
    monkeypatch.setattr(ax, "set_attribute", lambda *a: pytest.fail("attempted write"))
    with background.using(target):
        assert "Error" in ax.insert_text(target, "test")


def test_unrelated_window_or_process_cannot_receive_input(target, monkeypatch):
    monkeypatch.setattr(ax, "hit", lambda x, y: ax.Hit(pid=target.pid, window=object()))
    with background.using(target):
        with pytest.raises(ax.OffLimits):
            inp.click(250, 250)
        with pytest.raises(RuntimeError):
            inp._post_to_pid(7777, None)
        assert asyncio.run(gates._guard_front("Different App"))


@pytest.mark.parametrize("keys", ["cmd+tab", "cmd+v", "cmd+c", "cmd+x", "cmd+h"])
def test_focus_and_clipboard_shortcuts_fail_closed(target, keys, monkeypatch):
    monkeypatch.setattr(gates, "_needs_input", lambda: None)
    with background.using(target):
        result = asyncio.run(tools_keys.hotkey({"keys": keys}, ToolContext()))
        assert "Error" in result


def test_literal_command_uses_selected_window_without_a_model(target, monkeypatch):
    from neo2.core.tools import load_all

    load_all()
    monkeypatch.setattr(background, "bind", lambda app: target if app == "App Two" else None)
    monkeypatch.setattr(ax, "_attr", lambda *a: "Doc")
    monkeypatch.setattr(gates, "_needs_input", lambda: None)
    seen = []

    async def invoke(name, args, ctx):
        seen.append((background.current(), name, args))
        return SimpleNamespace(ok=True, halt=False, staged=None, text="Done")

    task = grounding.Task("type hello", app="App Two")
    result = asyncio.run(screen_task.run(task, ToolContext(), None, "test", source=SimpleNamespace(invoke=invoke)))
    assert result.stopped == "done"
    assert seen == [(target, "type_text", {"text": "hello"})]
    assert background.current() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["typed", "voice"])
async def test_session_routes_own_words_to_the_pinned_editor(source, target, monkeypatch):
    from neo2.core.agent import session
    from neo2.core.tools import load_all

    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    load_all()
    monkeypatch.setattr(session, "brain", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(session.replay, "enabled", lambda: False)
    monkeypatch.setattr(ax, "_attr", lambda *args: "Doc")
    monkeypatch.setattr(background, "bind", lambda app: target if app == "App Two" else None)
    monkeypatch.setattr(gates, "_needs_input", lambda: None)
    sent = []

    def insert(dest, text):
        sent.append((dest, text, background.current()))
        return "Verified."

    monkeypatch.setattr(ax, "insert_text", insert)
    await session.Session().handle("In App Two, type hello", source=source, origin="user", from_user=True)
    assert sent == [(target, "hello", target)]
    assert background.current() is None
