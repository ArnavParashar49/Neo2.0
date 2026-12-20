"""Generic window and document regressions. No real input, provider, or app launch."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from neo2.core.agent import screen_task as st
from neo2.core.agent import ui_intent as ui
from neo2.core.agent import window_commands as wc
from neo2.core.agent.registry import Registry, ToolContext
from neo2.core.providers.base import ToolCall, Turn
from neo2.core.tools.computer import ax, background, focus


def item(role, title="", value="", **kwargs):
    return ax.Element("e45", role, title, value, 4, 8, 200, 52, visible=(4, 8, 200, 52), **kwargs)


@pytest.mark.parametrize(("goal", "expected"), [
    ("change the start time from 7 am to noon and keep everything else unchanged", ("7 am", "noon")),
    ("replace “Bea” with “Sol”", ("Bea", "Sol")),
    ("change the label from Alpha to Zulu and leave the rest of the message alone", ("Alpha", "Zulu")),
    ("replace red with blue and submit", None),
    ("change the badge from North to South then click OK", None),
    ("replace cat with cat", None),
])
def test_range_instructions(goal, expected):
    assert wc.replacement(goal) == expected


def test_unique_only_and_utf16():
    assert wc.locate("abc abcd abc", "abc") is None
    assert wc.locate("15 ml", "5 ml") is None
    assert wc.locate("Tea at 7", "8") is None
    assert wc.locate("😺 Tea at 7", "Tea") == 2
    assert ax._utf16_span("😺 Tea at 7", 2, "Tea") == (3, 3)


@pytest.mark.parametrize("change", ["ok", "before", "during", "after"])
def test_edit_only_the_verified_range(monkeypatch, change):
    e = item("AXTextArea", ref=object())
    original = "🌠 " + ("Extra lines.\n" * 15) + "Big Sky\nUnrelated footer."
    pos = original.index("Big")
    state = {"AXValue": original, "AXRole": "AXTextArea", "AXSelectedText": "Big"}
    if change == "before":
        state["AXValue"] += " other edit"
    calls = []

    def write(el, key, value):
        calls.append(key)
        if key == "AXSelectedTextRange":
            state[key] = value
            if change == "during":
                state["AXValue"] += " another edit"
        if key == "AXSelectedText":
            assert value == "Pink"
            state["AXValue"] = original.replace("Big", value)
            if change == "after":
                state["AXValue"] = state["AXValue"][:-1]
        return 0

    monkeypatch.setattr(background, "current", lambda: NS(valid=lambda: True, owns=lambda _: True))
    monkeypatch.setattr(ax, "secure", lambda _: False)
    monkeypatch.setattr(ax, "_attr", lambda _, k: state.get(k))
    monkeypatch.setattr(ax, "set_attribute", write)
    monkeypatch.setattr(ax.AS, "AXUIElementIsAttributeSettable", lambda *_: (0, True))
    monkeypatch.setattr(ax.wait, "until_sync", lambda fn, *a, **kw: fn())
    output = ax.replace_span(e, original, pos, "Big", "Pink")
    assert output.startswith("Error") == (change != "ok")
    assert calls.count("AXSelectedText") == (1 if change in ("ok", "after") else 0)
    assert "AXValue" not in calls


def test_document_is_read_without_exposing_tools_or_clipping_it(monkeypatch):
    async def run():
        win = st.Window("Reader", 34, 56, "A")
        paragraph = "First line." * 40 + " Last line."
        seen = []

        async def complete(messages, **kw):
            seen.append(messages[-1].text)
            assert not kw.get("tools")
            return Turn(tool_calls=[ToolCall("fake", "hotkey", {"keys": "return"})])

        p = st.Planner(NS(complete=complete), ToolContext(), "Summarize this document", win)
        p.items = [item("AXTextArea", value=paragraph), item("AXTextField", value="irrelevant")]
        assert not p.tools(Registry()).all()
        monkeypatch.setattr(st, "_front", lambda: win)
        answer = await p._answer()
        assert len(seen) == 1 and paragraph in seen[0] and "irrelevant" not in seen[0]
        assert p.blocked and not answer.tool_calls

    asyncio.run(run())


def test_button_can_change_only_image_geometry():
    flow = ui.parse("Press the Magnify button")
    b = item("AXButton", "Magnify")
    img = item("AXImage")
    assert flow.decide(ui.View([b, img])).element is b
    flow.accepted()
    assert isinstance(flow.decide(ui.View([replace(b, id="new"), img])), ui.Wait)
    assert isinstance(flow.decide(ui.View([b, replace(img, w=400)])), ui.Done)
    assert isinstance(ui.parse("click the Magnify button").decide(ui.View([b, b])), ui.Wait)


def test_native_filter_needs_independent_evidence():
    flow = ui.parse("Find camellia using the search field")
    box = item("AXTextField", "Search", subrole="AXSearchField")
    base = [item("AXStaticText", "Flowers"), item("AXButton", "Search")]
    assert flow.decide(ui.View([box, *base])).value == "camellia"
    flow.accepted()
    current = [replace(box, value="camellia"), *base]
    assert isinstance(flow.decide(ui.View(current)), ui.Wait)
    assert isinstance(flow.decide(ui.View([*current, item("AXStaticText", "Camellia")])), ui.Done)


@pytest.mark.parametrize("bad", ["../Escape", "Hidden/Item", ".prefs", "A:B", "A then move it", "A\nB"])
def test_only_single_literal_folder_name(bad):
    assert wc.folder_name("Create a directory named April photos") == "April photos"
    assert not wc.folder_name("make a folder called " + bad)
    assert wc._file_url("https://invalid.example/path") is None
    assert wc._file_url("file://remote.example/path") is None


def test_folder_creation_requires_stable_destination(monkeypatch, tmp_path):
    choices = iter((tmp_path, tmp_path.parent))
    monkeypatch.setattr(wc, "_directory", lambda _: next(choices))
    monkeypatch.setattr(wc.policy, "write_risk", lambda _: "")
    assert wc._create(object(), "Archive").startswith("Error")
    assert not (tmp_path / "Archive").exists()


def test_only_automatic_screen_chains_share_transient_backoff(monkeypatch):
    from neo2.core import config, providers

    s = config.Settings(brain="cerebras", fast_brain="groq", groq_api_key="fake", cerebras_api_key="fake")
    monkeypatch.setattr(config, "_settings", s)
    isolated = providers.BrainPool()
    monkeypatch.setattr(providers, "pool", lambda: isolated)
    s.activate_preview()
    first = providers.brain("vision")
    first._slow_until["overloaded"] = 10
    assert "overloaded" in providers.brain("vision")._slow_until
    assert not providers.brain("agent")._slow_until
    monkeypatch.setattr(s, "backup_brains", ["local"])
    assert not providers.brain("vision")._slow_until


def test_do_not_replace_nonempty_documents_with_a_model_prefix(monkeypatch):
    win = st.Window("Notes editor", 35, 57, "B")
    p = st.Planner(object(), ToolContext(), "edit the note", win)
    area = item("AXTextArea", value="An existing paragraph. " * 20)
    p.controls = {area.id: area}
    monkeypatch.setattr(st, "_front", lambda: win)
    monkeypatch.setattr(st, "_valid", lambda *_: True)

    async def unexpected(*_):
        pytest.fail("whole document was replaced")

    run = p.guard("ax_set_value", unexpected)
    result = asyncio.run(run({"id": area.id, "value": area.value[:80]}, ToolContext()))
    assert "overwrite" in result


@pytest.mark.parametrize(("pid", "ls", "frontmost", "expected"), [
    (0, 12, True, True), (0, 52, True, False), (45, 12, True, False), (0, 12, False, False)
])
def test_independent_launch_evidence(monkeypatch, pid, ls, frontmost, expected):
    monkeypatch.setattr(focus, "_fast_front", lambda: None)
    monkeypatch.setattr(focus, "_ax_front_pid", lambda: pid)
    monkeypatch.setattr(focus, "_cg_front", lambda: ("Drawing", 12))
    monkeypatch.setattr(focus, "_lsappinfo_front", lambda: ("Drawing", ls))
    monkeypatch.setattr(ax, "_app_el", lambda _: object())
    monkeypatch.setattr(ax, "_attr", lambda _, k: frontmost if k == "AXFrontmost" else object())
    monkeypatch.setattr(st.prefetch, "_protected", lambda *_: False)
    monkeypatch.setattr(ax, "focused_is_secure", lambda: False)
    monkeypatch.setattr(background, "bind", lambda *a: a)
    assert bool(st._ready_target("Drawing")) == expected
