"""Only local stand-ins. Exercise identity checks without any Mac input."""
from types import SimpleNamespace as NS

import pytest

from neo2.core.agent import file_actions
from neo2.core.agent import screen_task as st
from neo2.core.tools.computer import ax, background


@pytest.fixture
def group(monkeypatch):
    parent = {}
    children, peers = [], []
    for i, name in enumerate(("North", "South", "East", "West")):
        el = dict(AXRole="AXRadioButton", AXValue="1" if not i else "0", AXParent=parent,
                  AXDOMIdentifier="direction_" + name.lower(), AXLinkedUIElements=peers)
        label = dict(AXRole="AXGroup", AXTitle=name, frame=(i * 30, 80, 28, 30))
        peers.append(el)
        children.extend([el, label])
    parent["AXChildren"] = children
    w = object()
    bound = NS(valid=lambda: True, owns=lambda ref: True, ref=w, pid=23, wid=87, contains=lambda x, y: True)
    monkeypatch.setattr(background, "current", lambda: bound)
    monkeypatch.setattr(ax, "_attr", lambda e, k, default=None: e.get(k, default))
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "_point_size", lambda ref: ref["frame"])
    monkeypatch.setattr(ax, "_action_names", lambda ref: ["AXPress"])
    monkeypatch.setattr(ax, "hit", lambda *a: NS(pid=23, sheet="", role="AXGroup", window=w))
    option = NS(title="", value="0", role="AXRadioButton", ref=peers[2], visible=(0, 80, 15, 15))
    return bound, option, children


def test_radio_group_requires_an_independently_matching_visible_label(group):
    bound, option, children = group
    assert st._labelled_radio(bound, option)
    children[5]["AXTitle"] = "Up"
    assert not st._labelled_radio(bound, option)


@pytest.mark.parametrize("change", ["frame", "linked", "selected", "role", "modal", "invalid", "other"])
def test_refuse_changed_radio_group(group, monkeypatch, change):
    bound, option, children = group
    if change == "frame":
        children[1]["frame"] = children[5]["frame"]
    elif change == "linked":
        option.ref["AXLinkedUIElements"].pop()
    elif change == "selected":
        option.ref["AXValue"] = "1"
    elif change == "role":
        children[5]["AXRole"] = "AXButton"
    elif change == "modal":
        monkeypatch.setattr(ax, "hit", lambda *a: NS(pid=23, sheet="warning"))
    elif change == "invalid":
        bound.valid = lambda: False
    else:
        monkeypatch.setattr(ax, "hit", lambda *a: NS(pid=35))
    assert not st._labelled_radio(bound, option)


@pytest.mark.parametrize("value,role,owned,ok", [
    ("a", "AXComboBox", True, True), ("", "AXTextField", True, False),
    ("a", "AXTextField", False, False), ("search", "AXButton", True, False),
    ("a", "AXTextArea", True, False),
])
def test_enter_is_limited_to_the_exact_nonempty_field(monkeypatch, value, role, owned, ok):
    el = NS(role=role, value=value, ref=object())
    target = NS(valid=lambda: True, owns=lambda e: owned, focus=lambda: el.ref)
    monkeypatch.setattr(ax, "secure", lambda e: False)
    monkeypatch.setattr(st, "_valid", lambda *a: True)
    monkeypatch.setattr(ax, "perform_action", lambda *a: pytest.fail("unexpected input"))
    assert st._ready_to_submit(None, target, el) is ok


@pytest.mark.parametrize("suffix,valid", [
    (" – Page 5 of 8", True), (" — 12 pages", True), (" - 1 page", True),
    (" — different.pdf", False), (" - 3 pages - edited", False), (" – Page 1 of 4 — another file", False),
])
def test_document_status_must_be_only_a_page_count(monkeypatch, tmp_path, suffix, valid):
    path = tmp_path / "Physics.pdf"
    bound = NS(valid=lambda: True, ref={"AXTitle": path.name + suffix, "AXDocument": path.as_uri()})
    monkeypatch.setattr(ax, "_attrs", lambda ref, names: ref)
    if valid:
        assert file_actions._document(bound) == path
    else:
        with pytest.raises(file_actions.Refuse):
            file_actions._document(bound)


async def test_replaced_search_field_is_reobserved_once_without_dispatch(monkeypatch):
    from unittest.mock import AsyncMock

    flow = st.web_flow.BrowseResults("wild flowers", "", None, False)
    flow.state = "filled"
    field = NS(value=flow.query)
    stream = NS(invalidate=lambda: None)
    job = NS(used=False, local=flow, stream=stream, window="same", url="https://example.org/",
             _stable_target=AsyncMock(return_value=True), missed={}, prediction=None)
    monkeypatch.setattr(st.gates, "_needs_input", lambda: False)
    monkeypatch.setattr(background, "current", lambda: object())
    monkeypatch.setattr(st, "_ready_to_submit", lambda *a, **kw: False)
    handler = AsyncMock()
    guarded = st.Planner.guard(job, "hotkey", handler)
    job.proposal = st.web_flow.Enter(field)
    first = await guarded({"keys": "return"}, st.ToolContext())
    assert first.startswith("Error:") and job.proposal is None
    job.used = False
    job.proposal = st.web_flow.Enter(field)
    second = await guarded({"keys": "return"}, st.ToolContext())
    assert "receive Return" in str(second)
    handler.assert_not_called()


def test_stop_before_focusing_does_not_press(monkeypatch):
    import threading

    from neo2.core.tools.computer import focus

    stopped = threading.Event()
    stopped.set()
    el = NS(role="AXComboBox", value="first", ref=object(), actions=["AXPress"])
    target = NS(pid=181, valid=lambda: True, owns=lambda ref: True, focus=lambda: None)
    monkeypatch.setattr(focus, "front_app", lambda: ("Reader", 181))
    monkeypatch.setattr(ax, "secure", lambda e: False)
    monkeypatch.setattr(st, "_valid", lambda *a: True)
    monkeypatch.setattr(st, "_front", lambda: "same")
    monkeypatch.setattr(ax, "perform_action", lambda *a: pytest.fail("input after Stop"))
    assert not st._ready_to_submit("same", target, el, cancel=stopped)
