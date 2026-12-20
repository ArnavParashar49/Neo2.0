"""One local stream of ordinary keys. No real event, foreground query, or clipboard access."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
import Quartz as Q

from neo2.core.agent import fastpath
from neo2.core.agent.registry import USERS_WORDS, ToolContext, registry
from neo2.core.config import settings
from neo2.core.tools.computer import ax, background, gates, tools_keys, wait
from neo2.core.tools.computer import input as inp


@pytest.fixture
def sent(monkeypatch):
    events = []
    monkeypatch.setattr(inp, "_layout", None)
    monkeypatch.setattr(inp, "_shift_layout", None)
    monkeypatch.setattr(inp, "_layout_id", lambda: "")
    monkeypatch.setattr(inp, "_post", lambda e: pytest.fail("global event"))
    monkeypatch.setattr(inp, "_post_to_pid", lambda pid, e: events.append((pid, e)))
    monkeypatch.setattr(inp, "_pause", lambda *_: pytest.fail("per-key hotkey delay"))
    return events


def _event(event):
    return (Q.CGEventGetType(event), Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode),
            Q.CGEventGetFlags(event), Q.CGEventKeyboardGetUnicodeString(event, 64, None, None)[1])


def test_local_stream_posts_true_key_pairs_and_respects_case_and_symbols(sent):
    text = "zA 3+?,'!:@.🦊e\u0301"
    count = inp.type_keystrokes(text, pid=501, focused=lambda: True, cancel=threading.Event())
    assert count == len(inp.clusters(text))
    assert [pid for pid, _ in sent] == [501] * (count * 2)
    downs = [_event(e) for _, e in sent[::2]]
    assert [_event(e) for _, e in sent[1::2]] == [(Q.kCGEventKeyUp, *d[1:]) for d in downs]
    assert all(d[0] == Q.kCGEventKeyDown for d in downs)
    assert [d[1] for d in downs[:-2]] == [6, 0, 49, 20, 24, 44, 43, 39, 18, 41, 19, 47]
    assert [d[2] for d in downs] == [Q.kCGEventFlagMaskShift if ch in "A+?!:@" else 0 for ch in inp.clusters(text)]
    assert [d[3] for d in downs] == inp.clusters(text)


def test_stream_uses_both_halves_of_layout_once(sent, monkeypatch):
    lookups = []
    monkeypatch.setattr(inp, "_layout_id", lambda: lookups.append("read") or "layout")
    monkeypatch.setattr(inp, "_layout", ("layout", {"a": 12, "&": 18, "1": 83, "x": 36}))
    monkeypatch.setattr(inp, "_shift_layout", ("layout", {"A": 12, "1": 18}))
    inp.type_keystrokes("aA&1x", pid=501, focused=lambda: True, cancel=threading.Event())
    shift = Q.kCGEventFlagMaskShift
    assert [_event(e)[1:3] for _, e in sent[::2]] == [(12, 0), (12, shift), (18, 0), (18, shift), (7, 0)]
    assert lookups == ["read"]


def test_layout_probe_only_reads_shift_when_requested(sent, monkeypatch):
    reads = []

    def layout(*, shifted=False):
        reads.append(shifted)
        return "layout", {k: code for k, code in inp._KEYCODES.items() if len(k) == 1}

    monkeypatch.setattr(inp, "_tis_letters", layout)
    monkeypatch.setattr(inp, "_layout_id", lambda: "layout")
    assert inp.refresh_layout()
    assert reads == [False]
    assert inp.refresh_layout(keystrokes=True)
    assert inp.refresh_layout(keystrokes=True)
    assert reads == [False, False, True]


@pytest.mark.parametrize("unsafe", ["", "valid\r", "hi\nthere", "a\tb", "c\x00", "d\x7f", "a" + "\u0301" * 21])
def test_invalid_stream_rejected_before_first_event(sent, unsafe):
    with pytest.raises(ValueError):
        inp.type_keystrokes(unsafe, pid=501, focused=lambda: True, cancel=threading.Event())
    assert not sent


@pytest.mark.parametrize("when", ["before", "in focus check", "during keydown", "lost focus"])
def test_stream_stops_on_cancel_or_changed_focus_without_stuck_key(sent, monkeypatch, when):
    cancel = threading.Event()
    if when == "before":
        cancel.set()

    def focused():
        if when == "in focus check":
            cancel.set()
        return when != "lost focus" or not sent

    def send(pid, e):
        sent.append((pid, e))
        if when == "during keydown":
            cancel.set()

    monkeypatch.setattr(inp, "_post_to_pid", send)
    with pytest.raises(ax.OffLimits):
        inp.type_keystrokes("one two", pid=501, focused=focused, cancel=cancel)
    assert [_event(e)[0] for _, e in sent] == (
        [] if when in {"before", "in focus check"} else [Q.kCGEventKeyDown, Q.kCGEventKeyUp]
    )


@pytest.fixture
def editor(monkeypatch, sent):
    target = background.Target("Editor", 501, 86, object(), (10, 50, 600, 450))
    el = object()
    attrs = {"AXWindow": target.ref, "AXRole": "AXTextArea", "AXValue": "", "AXSelectedTextRange": (0, 0)}
    monkeypatch.setattr(settings(), "_realtime_preview", True)
    monkeypatch.setattr(background.Target, "focus", lambda self: el)
    monkeypatch.setattr(background.Target, "valid", lambda self: True)
    monkeypatch.setattr(background.Target, "owns", lambda self, ref: ref is el)
    monkeypatch.setattr(ax, "_attr", lambda ref, name: attrs.get(name))
    monkeypatch.setattr(ax, "_attrs", lambda ref, names: {k: attrs.get(k) for k in names})
    monkeypatch.setattr(ax, "_text_range", lambda v: v)
    monkeypatch.setattr(ax, "_indicate", lambda *a: None)
    monkeypatch.setattr(ax, "set_attribute", lambda *_: pytest.fail("set field rather than typing"))
    monkeypatch.setattr(inp, "type_text", lambda *_: pytest.fail("batched Unicode input"))
    monkeypatch.setattr(inp, "hotkey", lambda *_: pytest.fail("shortcut"))
    monkeypatch.setattr(gates, "_needs_input", lambda: None)

    def send(pid, e):
        sent.append((pid, e))
        if Q.CGEventGetType(e) == Q.kCGEventKeyDown:
            attrs["AXValue"] += _event(e)[3]

    monkeypatch.setattr(inp, "_post_to_pid", send)
    return target, attrs


def _invoke(words, args=None):
    ctx = ToolContext(user_text=words, extras={USERS_WORDS: words}, origin="user")
    if args is None:
        name, args = fastpath.match(words.split("In Editor, ")[-1])
        assert name == "type_text"
    return asyncio.run(tools_keys.type_text(args, ctx))


@pytest.mark.parametrize("words", [
    'In Editor, type "Quick, Z!" using real keystrokes',
    'type "Quick, Z!" with true key events',
    'type using individual keypresses: "Quick, Z!"',
    'type “Quick, Z!” without pasting',
    'type "Quick, Z!", no paste',
    'type "Quick, Z!", don’t paste',
])
def test_preview_user_literals_stream_locally_and_verify_one_exact_result(editor, sent, words):
    target, attrs = editor
    with background.using(target):
        assert "verified" in _invoke(words)
    assert attrs["AXValue"] == "Quick, Z!"
    assert len(sent) == len("Quick, Z!") * 2


@pytest.mark.asyncio
async def test_session_sends_one_exact_passage_without_planner_or_foreground(editor, sent, monkeypatch):
    from neo2.core.agent import session
    from neo2.core.tools import load_all

    target, attrs = editor
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    load_all()
    monkeypatch.setattr(session, "brain", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(session.replay, "enabled", lambda: False)
    monkeypatch.setattr(background, "bind", lambda app: target if app == target.app else None)
    monkeypatch.setattr(ax, "frontmost_app", lambda: pytest.fail("read the user's app"))
    payload = ("Seven bright fields, and eight more! " * 10).strip()
    await session.Session().handle(f'In Editor, type "{payload}" using real keystrokes',
                                   source="typed", origin="user", from_user=True)
    assert attrs["AXValue"] == payload
    assert len(sent) == 2 * len(payload)
    assert background.current() is None


def test_trusted_foreground_pins_pid_and_field(editor, sent, monkeypatch):
    target, attrs = editor

    async def guard():
        return None

    monkeypatch.setattr(gates, "_guard_front", guard)
    monkeypatch.setattr(ax, "frontmost_app", lambda: (target.app, target.pid))
    monkeypatch.setattr(background, "bind", lambda app, pid: target if pid == target.pid else None)
    monkeypatch.setattr(ax, "_focused", lambda: target.focus())
    assert "verified" in _invoke("type Ready without pasting")
    assert attrs["AXValue"] == "Ready" and all(pid == target.pid for pid, _ in sent)


def test_standard_behavior_preserved_outside_explicit_preview_opt_in(editor, sent, monkeypatch):
    target, _ = editor
    calls = []
    monkeypatch.setattr(ax, "insert_text", lambda target, text: calls.append(text) or "normal")
    with background.using(target):
        assert _invoke('type "no paste"') == "normal"
        words = 'type "ok" without pasting'
        assert asyncio.run(tools_keys.type_text({"text": "ok"}, ToolContext(user_text=words))) == "normal"
        monkeypatch.setattr(settings(), "_realtime_preview", False)
        assert _invoke(words, {"text": "ok"}) == "normal"
    assert calls == ["no paste", "ok", "ok"]
    assert not sent


@pytest.mark.parametrize("hazard", ["secure", "missing focus", "wrong window", "replace all", "wrong text", "permission"])
def test_fail_closed_before_any_key(editor, sent, monkeypatch, hazard):
    target, attrs = editor
    if hazard == "secure":
        attrs["AXSubrole"] = "AXSecureTextField"
    elif hazard == "missing focus":
        monkeypatch.setattr(background.Target, "focus", lambda self: None)
    elif hazard == "wrong window":
        attrs["AXWindow"] = object()
    elif hazard == "replace all":
        attrs.update(AXValue="Original", AXSelectedTextRange=(0, 8))
    elif hazard == "permission":
        monkeypatch.setattr(gates, "_needs_input", lambda: "Error: denied")
    with background.using(target):
        out = _invoke("type Hello without pasting", {"text": "other" if hazard == "wrong text" else "Hello"})
        assert out.startswith("Error" if hazard == "permission" else "NEEDS_USER")
    assert not sent


def test_field_turns_secure_during_typing(editor, sent, monkeypatch):
    target, attrs = editor
    post = inp._post_to_pid

    def lock_after_one(pid, e):
        post(pid, e)
        attrs["AXSubrole"] = "AXSecureTextField"

    monkeypatch.setattr(inp, "_post_to_pid", lock_after_one)
    with background.using(target):
        assert _invoke("type Hello without pasting").startswith("NEEDS_USER")
    assert attrs["AXValue"] == "H" and len(sent) == 2


def test_partial_delivery_is_not_replayed_or_reported_as_success(editor, sent, monkeypatch):
    target, _ = editor
    monkeypatch.setattr(inp, "_post_to_pid", lambda pid, e: sent.append((pid, e)))
    words = "type Hello without pasting"
    ctx = ToolContext(user_text=words, extras={USERS_WORDS: words}, origin="user")
    with background.using(target), wait.use_clock(wait.FakeClock()):
        out = asyncio.run(registry().invoke("type_text", {"text": "Hello"}, ctx))
        assert out.halt and "without retrying" in out.text
    assert len(sent) == 2 * len("Hello")
