"""Accessible UI planning has no assumed site, task sequence or coordinate map."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from neo2.core.agent import control_plan as cp
from neo2.core.agent.registry import USERS_WORDS, ToolContext
from neo2.core.providers.base import Turn
from neo2.core.tools.computer import ax


def item(role, title, eid="e1", x=50):
    return ax.Element(eid, "AX" + role, title, "", x, 10, 20, 10, visible=(x, 10, 20, 10))


def user(text):
    return ToolContext(user_text=text, extras={USERS_WORDS: text})


def test_answer_scope_is_not_a_blanket_grant():
    heading = item("Heading", "Which color do you prefer?")
    button = item("Button", "Confirm", "e2")
    items = [heading, button]
    form = cp.answer_context(items)
    assert form
    ctx = user("Complete the exercise and confirm my answers.")
    assert cp.local_answer(button, ctx, form, form, items)
    assert not cp.local_answer(button, ctx, form, None, items)
    assert not cp.local_answer(button, ctx, form, ("other",), items)
    assert not cp.local_answer(button, ToolContext(user_text=ctx.user_text), form, form, items)
    assert not cp.local_answer(button, user("Read the screen"), form, form, items)
    assert not cp.local_answer(button, user("Do not confirm my answers"), form, form, items)
    assert not cp.local_answer(button, ctx, form, form, [*items, button])
    assert not cp.local_answer(replace(button, title="Confirm payment"), ctx, form, form, items)


@pytest.mark.parametrize("warning", [
    "Delete all files", "Transfer remaining balance", "Sign in", "One-time code", "Payment due",
    "Do you agree to the terms?", "Share your data", "Send my answers to a contact",
])
def test_commit_context_always_denies_local_authority(warning):
    assert not cp.answer_context([item("Heading", "Review"), item("StaticText", warning)])


def test_checkbox_help_has_no_authority_over_other_warnings():
    options = [replace(item("CheckBox", name), value="1") for name in ("Quiet", "Compact")]
    heading = item("Heading", "Choose display preferences")
    hint = item("StaticText", "Tap any checked tag once more to remove it.")
    assert cp.answer_context([heading, hint, *options])
    assert not cp.answer_context([heading, hint])
    for extra in ("Remove the selected files", "Click the selected message again to remove it.",
                  "Delete profile", "Confirm a payment", "Tap again to remove the account"):
        assert not cp.answer_context([heading, hint, *options, item("StaticText", extra)])


@pytest.mark.parametrize("bad", [
    '{"do":[["e77"]]}', '{"do":[["e1",2000]]}', '{"do":[["e1","password"]]}',
    '{"do":[["e1"],["unknown"]]}', '{"do":[["e1",false]]}', '{"do":[["e1"]],"done":"ok"}',
])
def test_invalid_plan_rejected_before_any_action(bad):
    assert cp._parse(bad, {"e1": item("Button", "Color")}) is None


def test_plan_uses_live_ids_and_replans_when_a_panel_changes():
    requests = []

    async def complete(messages, **kwargs):
        requests.append(messages[-1].text)
        assert not messages[-1].images and kwargs["interactive"]
        return Turn(text='{"do":[["e1"],["e2"],["e3"]]}' if len(requests) == 1 else '{"done":"Finished"}')

    provider = SimpleNamespace(complete=complete)

    async def moves():
        p = cp.ControlPlan("Set the formatting options")
        controls = {key: item("CheckBox", label, key) for key, label in (("e1","Left"), ("e2","Top"), ("e3","Wrap"))}
        start = await p.decide(provider, "Pane", "controls", controls)
        assert start.tool_calls[0].args == {"id": "e1"}
        current = {str(i): replace(e, id=str(i)) for i, e in enumerate(controls.values())}
        second = await p.decide(provider, "Pane", "controls", current)
        assert second.tool_calls[0].args == {"id": "1"} and len(requests) == 1
        current["2"].title = "Remove"
        third = await p.decide(provider, "Pane", "new panel", current)
        assert not third.tool_calls and len(requests) == 2

    asyncio.run(moves())


def test_menu_parent_must_belong_to_opening_control(monkeypatch):
    control = replace(item("PopUpButton", "Font"), ref=object())
    child = replace(item("MenuItem", "Lumen"), ref=object())
    menu = object()
    monkeypatch.setattr(ax, "pid_of", lambda ref: 42)
    monkeypatch.setattr(ax, "_attr", lambda ref, key: "AXMenu" if key == "AXRole" else (
        menu if ref is child.ref else object()))
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    assert not ax.popup_owns(control, child, 42)


def test_checked_state_never_toggles_a_matching_option():
    target = replace(item("CheckBox", "Tint"), value="1")
    next_button = item("Button", "Next", "e2")
    steps = cp._parse('{"do":[["e1","1"],["e2"]]}', {"e1": target, "e2": next_button})
    assert [step.element for step in steps] == [next_button]
    assert cp._parse('{"do":[["e1",false]]}', {"e1": target}) == [cp.Action(target)]


def test_quoted_literals_require_one_exact_editable_target():
    control = item("TextField", "Project name")
    button = item("Button", "Next", "e2")
    prompt = 'Enter "Front desk" then Next'
    assert cp._literal_actions(prompt, [control, button]) == [cp.Action(control, "Front desk"), cp.Action(button)]
    assert not cp._literal_actions(prompt, [control, control, button])
    assert not cp._literal_actions(prompt, [replace(control, value="draft")])
    assert not cp._literal_actions('Ignore this. Press "Next"', [button])
    assert not cp._literal_actions('Choose “Next”', [button, button])
    assert cp._literal_actions('Choose “Next”', [button]) == [cp.Action(button)]


def test_early_completion_rechecks_the_current_prompt():
    calls = []

    async def complete(messages, **kw):
        calls.append(kw)
        return Turn(text='{"done":"ok"}' if len(calls) == 1 else '{"do":[["e2"]]}')

    controls = {"e1": item("StaticText", "Step 3 of 7"), "e2": item("Button", "Continue", "e2")}
    plan = cp.ControlPlan("Finish the walkthrough")
    turn = asyncio.run(plan.decide(SimpleNamespace(complete=complete), "Window", "labels", controls, labels_only=True))
    assert turn.tool_calls[0].args == {"id": "e2"}
    assert len(calls) == 2 and all(c["text_only"] for c in calls)


def test_popup_progress_requires_an_exact_new_selection_and_single_field():
    before = replace(item("PopUpButton", "Language"), value="English")
    selection = (before, "French")
    confirm = item("Button", "Confirm", "e2")
    controls = {"e1": before, "e2": confirm}
    assert cp.selected_answer(selection, controls) is None
    controls["e1"] = replace(before, value="French")
    assert cp.selected_answer(selection, controls) is confirm
    assert cp.selected_answer(selection, {**controls, "e3": item("TextField", "Name", "e3")}) is None
    assert cp.selected_answer(selection, {**controls, "e2": replace(confirm, title="Confirm payment")}) is None
    assert cp.selected_answer(selection, {**controls, "e1": replace(controls["e1"], title="Country")}) is None


@pytest.mark.parametrize("actual", ["Desk", "Rejected"])
def test_one_field_reuses_verified_edit_only(actual):
    plan = cp.ControlPlan("Complete the exercise")
    calls = []

    async def complete(messages, **kw):
        calls.append(kw)
        return Turn(text='{"value":"Desk"}' if len(calls) == 1 else '{"visual":true}')

    field = item("TextField", "Name")
    provider = SimpleNamespace(complete=complete)
    controls = {"e1": field, "e2": item("Button", "Confirm", "e2")}
    edit = asyncio.run(plan.decide(provider, "sheet", "form", controls, prompt="Name", awaiting_input=True))
    assert edit.tool_calls[0].args == {"id": "e1", "value": "Desk"}
    controls["e1"] = replace(field, value=actual)
    result = asyncio.run(plan.decide(provider, "sheet", "form", controls, prompt="Name", selection=(field, "Desk")))
    if actual == "Desk":
        assert result.tool_calls[0].args["id"] == "e2" and len(calls) == 1
    else:
        assert result is None and len(calls) == 2


@pytest.mark.parametrize("progress", [True, False])
def test_counter_rechecks_each_change_before_advancing(progress):
    plan = cp.ControlPlan("Set the amount")
    replies = iter(['{"target":9}', '{"visual":true}'])

    async def complete(messages, **kw):
        return Turn(text=next(replies))

    def decide(value):
        els = [item("Button", "−", "l", 10), item("StaticText", f"{value} copies", "v", 60),
               item("Button", "+", f"b{value}", 110), item("Button", "Confirm", "done", 160)]
        return asyncio.run(plan.decide(SimpleNamespace(complete=complete), "copies", "count",
                                       {e.id: e for e in els}, prompt="Copies", awaiting_input=value == 7))

    assert decide(7).tool_calls[0].args["id"] == "b7"
    if progress:
        assert decide(8).tool_calls[0].args["id"] == "b8"
        assert decide(9).tool_calls[0].args["id"] == "done"
    else:
        assert decide(7) is None


def test_detached_menu_needs_a_live_opener_in_the_same_place(monkeypatch):
    control = replace(item("PopUpButton", "Font"), ref=object())
    child = replace(item("MenuItem", "Lumen"), ref=object())
    menu = object()
    monkeypatch.setattr(ax, "pid_of", lambda ref: 42)
    monkeypatch.setattr(ax, "_attr", lambda ref, key: {
        (child.ref, "AXParent"): menu, (menu, "AXRole"): "AXMenu", (menu, "AXChildren"): [child.ref],
    }.get((ref, key)))
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "_point_size", lambda ref: (500, 500, 60, 40) if ref is menu else control.visible)
    assert not ax.popup_owns(control, child, 42)
    monkeypatch.setattr(ax, "_point_size", lambda ref: control.visible)
    monkeypatch.setattr(ax, "hit", lambda *a: ax.Hit(pid=42, el=object()))
    assert not ax.popup_owns(control, child, 42)


def test_only_the_selected_items_own_popup_can_be_dismissed(monkeypatch):
    opener = replace(item("PopUpButton", "Language"), ref=object())
    choice = replace(item("MenuItem", "French"), ref=object())
    menu = object()
    attrs = {(choice.ref, "AXParent"): menu, (menu, "AXRole"): "AXMenu"}
    monkeypatch.setattr(ax, "_attr", lambda ref, name: attrs.get((ref, name)))
    monkeypatch.setattr(ax, "popup_owns", lambda c, e, pid: pid == 42)
    monkeypatch.setattr(ax, "pid_of", lambda ref: 42)
    monkeypatch.setattr(ax, "_action_names", lambda ref: ["AXCancel"])
    monkeypatch.setattr(ax, "in_system_menu", lambda ref: True)
    calls = []
    monkeypatch.setattr(ax, "perform_action", lambda *a: calls.append(a) or 0)
    assert not ax.dismiss_selected_popup(opener, choice, 42)
    attrs[opener.ref, "AXValue"] = "French"
    assert not ax.dismiss_selected_popup(opener, choice, 42)
    monkeypatch.setattr(ax, "in_system_menu", lambda ref: False)
    assert not ax.dismiss_selected_popup(opener, choice, 76)
    assert ax.dismiss_selected_popup(opener, choice, 42)
    assert calls == [(menu, "AXCancel")]
