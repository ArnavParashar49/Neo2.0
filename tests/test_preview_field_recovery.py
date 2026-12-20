"""Offline coverage of the bound, blank single-line field fallback."""
from threading import Event
from types import SimpleNamespace

import pytest

from neo2.core.decide import axkit
from neo2.core.tools.computer import ax, background
from neo2.core.tools.computer import input as inp


@pytest.fixture
def field(monkeypatch):
    ref, win = object(), object()
    e = ax.Element("ephemeral", "AXTextField", "Name", "", 5, 7, 100, 20, visible=(5, 7, 100, 20), ref=ref)
    s = SimpleNamespace(element=e, err=0, setter=True, changed=None, writes=[], focus=ref,
                        valid=True, owned=True, cancel=Event(), keys=[], selection_works=True,
                        attrs={"AXRole": e.role, "AXTitle": e.title, "AXEnabled": True, "AXWindow": win,
                               "AXValue": "", "AXNumberOfCharacters": 0, "AXSelectedTextRange": (0, 0)})
    target = SimpleNamespace(pid=123, ref=win, app="Editor", require=lambda: None, focus=lambda: s.focus,
                             valid=lambda: s.valid, owns=lambda el: s.owned and el is ref)
    monkeypatch.setattr(background, "current", lambda: target)
    monkeypatch.setattr(ax, "_attr", lambda ref, k: s.attrs.get(k))
    monkeypatch.setattr(ax, "_attrs", lambda ref, keys: {k: s.attrs.get(k) for k in keys})
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "_text_range", lambda v: v)
    monkeypatch.setattr(ax, "_indicate", lambda *a: None)
    monkeypatch.setattr(ax, "secure", lambda ref: s.attrs.get("AXSubrole") == "AXSecureTextField")
    monkeypatch.setattr(axkit, "_reads", lambda ref, value: value == s.attrs["AXValue"])
    monkeypatch.setattr(ax.wait, "until_sync", lambda fn, *a, **kw: fn())
    monkeypatch.setattr(inp, "_post", lambda *a: pytest.fail("global input"))
    monkeypatch.setattr(inp, "type_text", lambda *a: pytest.fail("unscoped text"))

    def writable(el, key, out):
        assert el is ref and key == "AXSelectedText"
        if s.changed:
            s.changed()
        return 0, s.setter

    def write(el, key, value):
        assert el is ref and key in {"AXValue", "AXSelectedText"}
        s.writes.append(key)
        if key == "AXValue":
            return s.err
        if s.selection_works:
            s.attrs["AXValue"] = value
        return 0

    def keys(text, *, pid, focused, cancel):
        assert pid == target.pid and cancel is s.cancel
        for ch in text:
            if not focused():
                raise ax.OffLimits("focus changed")
            s.keys.append(ch)
            s.attrs["AXValue"] += ch

    monkeypatch.setattr(ax.AS, "AXUIElementIsAttributeSettable", writable)
    monkeypatch.setattr(ax, "set_attribute", write)
    monkeypatch.setattr(inp, "type_keystrokes", keys)
    return s


@pytest.mark.parametrize("status", [0, ax.AS.kAXErrorAttributeUnsupported, ax.AS.kAXErrorFailure])
def test_ignored_or_unsupported_setter_targets_selection_once(field, status):
    field.err, field.focus = status, None
    result = ax.set_el_value(field.element, "Paper", cancel=field.cancel)
    assert "verified" in result and field.attrs["AXValue"] == "Paper"
    assert field.writes == ["AXValue", "AXSelectedText"] and not field.keys


@pytest.mark.parametrize("status", [ax._CANNOT_COMPLETE, ax._ILLEGAL, ax._INVALID, ax.AS.kAXErrorAPIDisabled])
def test_ambiguous_or_denied_status_never_falls_back(field, status):
    field.err = status
    assert ax.set_el_value(field.element, "X").startswith("Error")
    assert field.writes == ["AXValue"] and not field.keys


@pytest.mark.parametrize(("key", "value"), [
    ("AXValue", None), ("AXValue", "partial"), ("AXNumberOfCharacters", 3),
    ("AXSelectedTextRange", (3, 0)), ("AXSelectedText", "keep"), ("AXEnabled", False),
    ("AXEditable", False), ("AXRole", "AXTextArea"), ("AXSubrole", "AXSecureTextField"), ("AXTitle", "Other"),
])
def test_recovery_rechecks_original_field(field, key, value):
    field.changed = lambda: field.attrs.update({key: value})
    assert ax.set_el_value(field.element, "Paper", cancel=field.cancel).startswith("Error")
    assert field.writes == ["AXValue"] and not field.keys


@pytest.mark.parametrize("change", ["lost", "unowned", "cancel", "delayed"])
def test_recovery_cancellation_or_delayed_success(field, change):
    def changed():
        if change == "cancel":
            field.cancel.set()
        elif change == "delayed":
            field.attrs["AXValue"] = "Paper"
        elif change == "unowned":
            field.owned = False
        else:
            field.valid = False

    field.changed = changed
    result = ax.set_el_value(field.element, "Paper", cancel=field.cancel)
    assert result.startswith("Error") == (change != "delayed")
    assert field.writes == ["AXValue"] and not field.keys


@pytest.mark.parametrize("text", ["", "x\ty", "x\ny", "x\ry", "a" * 2049])
def test_never_synthesize_shortcuts_or_linebreaks(field, text):
    field.setter = False
    ax.set_el_value(field.element, text, cancel=field.cancel)
    assert not field.keys and field.writes == ["AXValue"]


def test_ignored_selection_stops_without_keyboard_retry(field):
    field.selection_works = False
    assert ax.set_el_value(field.element, "Paper", cancel=field.cancel).startswith("Error")
    assert field.writes == ["AXValue", "AXSelectedText"] and not field.keys


@pytest.mark.parametrize("change", ["other", "lost", "partial", "none"])
def test_only_focused_pid_may_receive_literal_keys(field, monkeypatch, change):
    field.setter = False
    if change == "other":
        field.focus = object()
    elif change == "lost":
        monkeypatch.setattr(ax, "_focused", lambda: object())
    elif change == "partial":
        monkeypatch.setattr(ax, "_indicate", lambda *args: field.attrs.update(AXValue="P"))
    result = ax.set_el_value(field.element, "Paper", cancel=field.cancel)
    assert result.startswith("Error") == (change != "none")
    assert "".join(field.keys) == ("Paper" if change == "none" else "")
    assert field.writes == ["AXValue"]
