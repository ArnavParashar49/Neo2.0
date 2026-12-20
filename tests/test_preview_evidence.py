"""Offline checks of independent evidence, provider health and screen memory."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from neo2.core import config, providers
from neo2.core.agent import control_plan as cp
from neo2.core.agent import grounding
from neo2.core.agent import verification as v
from neo2.core.agent import web_read as reader
from neo2.core.providers import screen_session as sc
from neo2.core.providers.base import AllBrainsFailed, ImagePart, Message, RateLimited, ToolCall, Turn


def test_evidence_rejects_missing_and_fabricated_facts():
    assert v.supported({"complete": True, "evidence": ["violet FLOWERS"]}, "Violet\nflowers")
    for bad in ("true", '{"complete":true}', '{"complete":1,"evidence":["real"]}',
                '{"complete":true,"evidence":["real","made up"]}', '{"complete":true,"evidence":[" "]}'):
        assert not v.supported(v.decode(bad), "real")
    assert not v.supported({"complete": True, "visual": True, "evidence": []}, "")
    assert v.supported({"complete": True, "visual": True, "evidence": []}, "", True)


def test_literal_edits_must_all_be_present():
    f = NS(visible=True, subrole="", role="AXTextField", value="ab")
    assert not v.values_present('type "ab" then enter "zz"', [f])
    assert v.values_present('type "ab"', [f])


async def test_verifier_cannot_act():
    provider = NS(complete=AsyncMock(return_value=Turn(
        text='{"complete":true,"evidence":["id"]}', tool_calls=[ToolCall("1", "click", {})])))
    assert not await v.check(provider, "read id", "id", "id")
    assert "tools" not in provider.complete.call_args.kwargs
    provider.complete.side_effect = RateLimited("slow down")
    assert not await v.check(provider, "read id", "id", "id")


@pytest.mark.parametrize("goal", ["read the page and save a file", "select a date", "follow a link",
                                  'follow "One" then click a button', "find the total and submit it"])
def test_read_only_route_never_drops_requested_actions(goal):
    assert not reader.parse(goal)


def test_link_order_and_long_document():
    assert reader.parse('follow “Volumes” then open "Autumn" and tell me the author') == (
        ["Volumes", "Autumn"], "tell me the author")
    text = reader.excerpt(("Filler material\n" * 1400) + "Gosling\nRedwood", "Find Gosling")
    assert "Gosling\nRedwood" in text and len(text) <= 15800


async def test_session_only_augments_current_pixels(monkeypatch):
    session = sc.ScreenSession()
    monkeypatch.setattr(sc, "_features", lambda data, prev: (1, [data.decode()]))
    first = Message.user("first", [ImagePart(b"one")])
    current = Message.user("visible", [ImagePart(b"two")])
    for msg in (first, current, current):
        await session.observe(msg)
    assert session.revision == 2
    assert "two" in session.context([current])[0].text
    assert "two" not in current.text and "two" not in session.context([Message.user("text only")])[0].text
    assert session.context([current])[0].images == current.images
    await session.close()
    assert not session.changes and session.context([current]) == [current]


async def test_automatic_route_reuses_healthy_provider_and_respects_explicit_order(monkeypatch):
    settings = config.Settings()
    settings.activate_preview()
    monkeypatch.setattr(config, "_settings", settings)
    a, b = AsyncMock(side_effect=RateLimited("busy")), AsyncMock(return_value=Turn(text="ok"))
    chain = providers.Chain([NS(name="first", complete=a), NS(name="second", complete=b)], sticky=False)
    chain.preview_auto = True
    assert (await chain.complete([Message.user("start")])).text == "ok"
    chain._slow_until.clear()
    assert (await chain.complete([Message.user("continue")])).text == "ok"
    assert a.await_count == 1 and b.await_count == 2
    chain.preview_auto = False
    a.side_effect = None
    a.return_value = Turn(text="first")
    assert (await chain.complete([Message.user("explicit")])).text == "first"


def test_roles_do_not_share_transient_failures(monkeypatch):
    settings = config.Settings(brain="groq", fast_brain="groq", light_brain="gemini_lite")
    settings.activate_preview()
    monkeypatch.setattr(config, "_settings", settings)
    owned = providers.BrainPool()
    monkeypatch.setattr(providers, "pool", lambda: owned)
    route = providers.brain("agent")
    vision = providers.brain("vision")
    assert vision.preview_screen_session() is not vision.preview_screen_session()
    assert "gemini_lite" in route.names
    route._slow_until["busy"] = 17
    assert "busy" in providers.brain("agent")._slow_until
    assert "busy" not in providers.brain("vision")._slow_until
    settings.backup_brains = ["local"]
    assert "gemini_lite" not in providers.brain("agent").names
    assert not providers.brain("agent").preview_auto


async def test_picture_timeout_cannot_disable_text_or_another_task(monkeypatch):
    settings = config.Settings()
    settings.activate_preview()
    monkeypatch.setattr(config, "_settings", settings)
    shared = {}
    attempts = []

    async def handle(messages, **kw):
        attempts.append(bool(messages[-1].images))
        if len(attempts) == 1:
            await asyncio.sleep(.4)
        return Turn(text="ok")

    def make():
        c = providers.Chain([NS(name="remote", supports_vision=True, complete=handle)], sticky=False)
        c.step_timeouts = {"remote": .03}
        c._slow_until = shared
        c.preview_auto = True
        return c

    chain = make()
    image = [Message.user("look", [ImagePart(b"frame")])]
    with pytest.raises(AllBrainsFailed):
        await chain.complete(image)
    assert not shared
    assert (await chain.complete([Message.user("read")])).text == "ok"
    assert (await make().complete(image)).text == "ok"
    assert attempts == [True, False, True]


def test_timing_does_not_invent_overnight_or_partial_intervals():
    assert "105 minutes" in v.durations("A 12:30–14:15")
    assert not v.durations("19:40 to 01:00")
    assert not v.durations("2:30–5:45 pm")
    assert not v.durations("25:00–25:40")


def test_citations_are_scoped_to_current_evidence():
    rows = v.passages("Title\nField report " + "news " * 130 + "\nMango 75")
    assert all(0 < len(row) <= 360 for row in rows)
    assert v.cited({"complete": True, "lines": [len(rows)]}, rows, "Find fruit", "Mango")
    for refs in ([], [0], [1], [len(rows) + 1], [True], [-1], "Mango", [len(rows), "7"]):
        assert not v.cited({"complete": True, "lines": refs}, rows, "Find fruit", "Mango")


def test_unambiguous_count_contradictions():
    data = "There are 30 blue stones, 12 shells and 5 red stones. "
    assert v.contradictory(data + "More shells than blue stones were present.")
    assert v.contradictory(data + "Fewer shells than red stones.")
    assert not v.contradictory(data + "More shells than red stones.")
    assert not v.contradictory(data + "A second collection had 57 shells. More shells than blue stones.")


def test_reading_compares_document_instead_of_incidental_controls():
    from neo2.core.agent import screen_task as st
    from neo2.core.tools.computer import ax

    def element(role, label):
        return ax.Element("id", role, label, "", 0, 1, 10, 10, visible=(0, 1, 10, 10))

    paragraph = element("AXStaticText", "Original")
    latest = NS(window=1, items=[paragraph, element("AXButton", "Updated")])
    p = NS(stream=NS(latest=latest), window=1, items=[paragraph], goal="read", read_only=True, menu=None)
    assert not st.Planner._outdated(p)
    latest.items = [element("AXStaticText", "Modified")]
    assert st.Planner._outdated(p)


@pytest.mark.parametrize("actions,changed,works", [(1, False, False), (0, True, False), (0, False, True)])
async def test_only_recompute_on_an_unchanged_read_only_view(monkeypatch, actions, changed, works):
    from neo2.core.agent import screen_task as st

    window = object()
    monkeypatch.setattr(st, "_front", lambda: window)
    monkeypatch.setattr(st, "_read", lambda *args: ["altered" if changed else "same"])
    monkeypatch.setattr(st, "_content", lambda items, goal: items)
    monkeypatch.setattr(st.window_commands, "readable", lambda items: items[0])
    p = NS(read_only=True, actions=actions, model_calls=1, blocked="", picture=None, goal="read", window=window,
           _outdated=lambda: False, items=["same"], _answer=AsyncMock(return_value=Turn(text="rechecked")),
           verify_result=AsyncMock(return_value=True))
    assert await st.Planner.recheck_answer(p) == ("rechecked" if works else None)
    assert p._answer.await_count == p.verify_result.await_count == int(works)


def test_shortened_names_expand_only_with_matching_tooltips():
    body = "New library...\nOdd…\nAnother name"
    labels = [("New library...", "New library building"), ("Odd…", "Odd job"),
              ("Odd…", "Odd book"), ("Another name", "do this")]
    assert reader.full_labels(body, labels) == "New library building\nOdd…\nAnother name"


def test_form_each_step_requires_prior_postconditions():
    goal = 'Set the title field to "Spain", check both coast and river, leave city unchecked, then press Preview'
    fields = [NS(title=t, role="AX" + r, value=s, id=i, enabled=True, subrole="")
              for i, (t, r, s) in enumerate([("Title", "TextField", ""), ("Coast", "CheckBox", "0"),
                                              ("River", "CheckBox", "0"), ("City", "CheckBox", "0"),
                                              ("Preview", "Button", "")])]
    assert cp.literal_form(goal, fields).value == "Spain"
    fields[0].value = "Spain"
    assert cp.literal_form(goal, fields).element.id == 1
    fields[1].value = "1"
    assert cp.literal_form(goal, fields).element.id == 2
    fields[2].value = "1"
    assert cp.literal_form(goal, fields).element.id == 4
    fields[3].value = "1"
    assert cp.literal_form(goal, fields) is None
    fields[3].value = "0"
    fields[0].value = "different"
    assert cp.literal_form(goal, fields) is None


def test_initial_button_must_be_unique_and_unconditional():
    btn = NS(enabled=True, role="AXButton", title="Prices")
    assert cp.first_button("Click Prices then choose one", [btn])
    assert not cp.first_button("Click Prices then choose one", [btn, btn])
    assert not cp.first_button("Click Prices then choose one if approved", [btn])


def test_receipt_requires_single_confirmed_result_and_each_label():
    goal = "Press Estimate and tell me the weight and duration"
    line = NS(visible=True, role="AXStaticText", title="", value="Weight 22 kg. Duration 8 days.")
    assert cp.result_line(goal, [line]) == line.value
    assert not cp.result_line(goal + " and value", [line])
    assert not cp.result_line(goal, [line, NS(role="AXTextField")])
    assert not cp.result_line(goal, [line, NS(visible=True, role="AXStaticText", title="More")])
    line.value += " Access code 123."
    assert not cp.result_line(goal, [line])


def test_native_read_is_scoped_to_the_editor_but_can_still_describe_notices():
    from neo2.core.agent import screen_task as st
    from neo2.core.tools.computer import ax

    window = NS(document="file:///tmp/Synthetic.odt")
    editor = ax.Element("a", "AXTextArea", "", "A paragraph. " * 5, 0, 2, 10, 10, visible=(0, 2, 10, 10))
    notice = ax.Element("b", "AXStaticText", "Transient message", "", 0, 1, 10, 10, visible=(0, 1, 10, 10))
    assert st._document_text([editor, notice], window=window, goal="read the chapter") == editor.value
    assert "Transient" in st._document_text([editor, notice], window=window, goal="describe this banner")


def test_mixed_command_keeps_the_answer_visible():
    assert grounding.wants_result("Set the scale and report the new distance")
    assert grounding.wants_result("Select water, then tell me the price")
    assert not grounding.wants_result("Click the Report button")
    assert not grounding.wants_result("Open the latest annual report")
