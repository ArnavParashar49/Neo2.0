"""In-memory window observations and local decisions on unrelated UI fixtures."""
import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from neo2.core.agent import control_plan as cp
from neo2.core.agent import live_view, prefetch, screen_task
from neo2.core.providers.base import Turn
from neo2.core.tools.computer import ax

WIN = screen_task.Window("Fixture", 23, 42, "local")


def el(role, label, eid="e1", value="", x=5):
    return ax.Element(eid, "AX" + role, label, value, x, 10, 20, 10, visible=(x, 10, 20, 10))


def test_discard_inflight_on_input_and_stop():
    first, resume = threading.Event(), threading.Event()
    reads = []

    def read(win, cancel):
        assert win == WIN
        reads.append(win)
        if len(reads) == 1:
            first.set()
            resume.wait(2)
            return [el("Button", "Old")]
        return [el("Button", "New")]

    async def exercise():
        view = live_view.LiveView(WIN, lambda: WIN, read)
        view.start()
        try:
            assert await asyncio.to_thread(first.wait, 1)
            view.invalidate()
            resume.set()
            frame = await asyncio.wait_for(view.take(visual=False), 2)
            assert frame.items[0].title == "New"
            assert len(reads) >= 2 and view.changes == 1
            await asyncio.wait_for(view.ready.wait(), 1)
            assert view.latest is not None  # refresh even during a slow decision
        finally:
            await view.close()
        assert view.latest is None and view.task.done()
    asyncio.run(exercise())


def test_target_disappears_while_reading_pixels(monkeypatch):
    released = []
    windows = iter([WIN, None, None])
    monkeypatch.setattr(prefetch, "_let_go", released.append)

    def picture(pid, *, window_id):
        assert (pid, window_id) == (WIN.pid, WIN.wid)
        return prefetch.Picture(None, "temp", (2, 2))

    monkeypatch.setattr(prefetch, "_picture", picture)

    async def exercise():
        view = live_view.LiveView(WIN, lambda: next(windows, None), lambda *_: [], visual=True)
        view.start()
        assert await asyncio.wait_for(view.take(visual=True), 2) is None
        await view.close()
    asyncio.run(exercise())
    assert released == ["temp"]


@pytest.mark.parametrize("other_window", [False, True])
def test_brief_gap_never_delivers_old_content_or_a_new_window(other_window):
    destination = replace(WIN, document="next", wid=88 if other_window else WIN.wid)
    checks = iter([WIN, None, None, destination])
    reads = []

    def read(win, cancel):
        reads.append(win)
        return [el("Heading", win.document)]

    async def exercise():
        view = live_view.LiveView(WIN, lambda: next(checks, destination), read)
        view.start()
        try:
            frame = await asyncio.wait_for(view.take(visual=False), 1)
            if other_window:
                assert frame is None and reads == [WIN]
            else:
                assert frame.window == destination and frame.items[0].title == "next"
        finally:
            await view.close()

    asyncio.run(exercise())


def test_only_relevant_changes_invalidate_a_decision():
    items = [el("Heading", "Name"), el("TextField", "Title", "b"), el("StaticText", "00:01", "c")]
    latest = SimpleNamespace(window=WIN, items=[*items[:2], replace(items[2], title="00:02")])
    planner = SimpleNamespace(stream=SimpleNamespace(latest=latest), window=WIN, items=items, goal="", menu=[], form=None)
    assert not screen_task.Planner._outdated(planner)
    assert live_view.signature(items) == live_view.signature(latest.items)
    latest.items[1] = replace(items[1], value="Someone's draft")
    assert screen_task.Planner._outdated(planner)
    latest.items = [replace(items[0], title="New question"), *items[1:]]
    assert screen_task.Planner._outdated(planner)
    planner.form = (WIN, ("Copy the tracking number",))
    planner.items = [*items, el("StaticText", "Tracking number: 013583")]
    latest.items = [*items, el("StaticText", "Tracking number: 935126")]
    assert screen_task.Planner._outdated(planner)


def test_miss_does_not_poison_a_fresh_result_view():
    plan = cp.ControlPlan("Press Sunrise")
    button = el("Button", "Sunrise")
    assert decide(plan, [button]).tool_calls
    plan.record(button, "ax_press", False)
    assert plan.invalid
    assert decide(plan, [button]) is None and plan.invalid
    decide(plan, [el("Heading", "New section")])
    assert not plan.invalid


@pytest.mark.parametrize("prompt", ["Pick Sand and Unknown", "Choose Sandstone", "Do not choose Sand",
                                    "Select Sand unless empty", "Choose Sand and Sand", "Select Sand or Ash"])
def test_no_partial_targets(prompt):
    boxes = [el("CheckBox", "Sand", value="0"), el("CheckBox", "Ash", "b", "0")]
    assert not cp._direct(prompt, boxes)
    assert not cp._direct("Select Sand", [*boxes, replace(boxes[0], id="e3")])


def decide(plan, items, prompt="", **kw):
    async def uncertain(*args, **kwargs):
        return Turn(text='{"visual":true}')
    return asyncio.run(plan.decide(SimpleNamespace(complete=uncertain), WIN, "labels",
                                   {e.id: e for e in items}, prompt=prompt, **kw))


def test_first_action_from_users_words_only():
    plan = cp.ControlPlan("Press Forecast")
    items = [el("Button", "Forecast"), el("Heading", "Press Forecast", "h")]
    assert decide(plan, items).tool_calls[0].args == {"id": "e1"}
    assert not plan.model_calls
    assert decide(plan, items) is None
    other = cp.ControlPlan("Read the document")
    assert decide(other, items) is None
    assert other.model_calls == 1


@pytest.mark.parametrize("accepted", [True, False])
def test_multi_select_checks_each_new_state(accepted):
    plan = cp.ControlPlan("Complete a practice form")
    a, b = el("CheckBox", "Oak", "x", "0"), el("CheckBox", "Maple", "y", "0")
    submit = el("Button", "Confirm", "z")
    prompt = "Select Maple and Oak then confirm"
    assert decide(plan, [a, b, submit], prompt, awaiting_input=True).tool_calls[0].args == {"id": "y"}
    if not accepted:
        assert decide(plan, [a, b, submit], prompt) is None
        assert plan.model_calls == 1
        return
    b = replace(b, value="1")
    assert decide(plan, [a, b, submit], prompt).tool_calls[0].args == {"id": "x"}
    a = replace(a, value="1")
    assert decide(plan, [a, b, submit], prompt).tool_calls[0].args == {"id": "z"}
    assert not plan.model_calls


def test_literal_input_and_picker():
    field = el("TextField", "Extension")
    assert cp._direct("Enter 008", [field]) == cp.Action(field, "008")
    assert not cp._direct("Enter minus 4", [field])
    assert not cp._direct("Enter 008", [replace(field, value="3")])
    assert not cp._direct("Enter 008", [field, replace(field, id="b")])
    plan = cp.ControlPlan("Complete a practice form")
    menu = [el("MenuItem", "Dawn"), el("MenuItem", "Dusk", "b")]
    choice = decide(plan, menu, "Choose Dusk then confirm.", menu=True)
    assert choice.tool_calls[0].args["id"] == "b"
    assert not plan.model_calls


@pytest.mark.parametrize(("phrase", "expected"), [
    ("all .csv files", ["Sales.CSV", "Exports.csv"]),
    ('the names starting with "Ex"', ["Exports.csv", "Extra.rtf"]),
    ('options containing "al"', ["Sales.CSV"]),
    ("except the CSV files", []),
    ("all spreadsheets", []),
    ("files ending with csv", []),
])
def test_predicates_are_grounded_in_labels(phrase, expected):
    rows = [el("CheckBox", s, str(i), "0") for i, s in enumerate(
        ["Sales.CSV", "Exports.csv", "Extra.rtf", "temp.csv.bak"])]
    assert [e.title for e in cp._named_choices("select", phrase, rows)] == expected
    assert not cp._named_choices("select", "all CSV files", [*rows, el("CheckBox", "", "unknown")])


def test_no_dynamic_bridge_probes_for_values():
    class Bridge:
        def __getattr__(self, name):
            raise AssertionError("must not trigger a dynamic bridge lookup")
    assert not ax._ax_error(Bridge())


def test_single_integer_target():
    plan = cp.ControlPlan("Complete a practice form")
    items = [el("Button", "−", "a"), el("StaticText", "3", "b", x=55),
             el("Button", "+", "c", x=110), el("Button", "Confirm", "d", x=190)]
    prompt = "Set the quantity to 4."
    assert decide(plan, items, prompt, awaiting_input=True).tool_calls[0].args["id"] == "c"
    items[1] = replace(items[1], title="4")
    assert decide(plan, items, prompt).tool_calls[0].args["id"] == "d"
    assert not plan.model_calls


def test_named_value_copy_requires_one_corresponding_label():
    prompt = "Copy the catalog number then confirm"
    a = el("StaticText", "Catalog number:", "a")
    b = el("StaticText", "00C-003", "b", x=85)
    c = el("StaticText", "Shelf number: 403", "c", x=142)
    assert cp.reference_value(prompt, [a, b]) == "00C-003"
    assert not cp.reference_value(prompt, [a, b, replace(c, title="403")])
    assert not cp.reference_value("Type the last catalog number", [a, b])
    inline = replace(a, title="Catalog number: 0z25")
    assert cp.reference_value(prompt, [inline, c]) == "0z25"
    assert not cp.reference_value(prompt, [inline, replace(inline, title="Catalog number: 252")])
    assert not cp.reference_value(prompt, [replace(a, title="Old catalog number: 252")])
    plan = cp.ControlPlan("Complete the worksheet")
    result = decide(plan, [a, b, el("TextField", "Answer")], prompt, awaiting_input=True)
    assert result.tool_calls[0].args == {"id": "e1", "value": "00C-003"}
    assert not plan.model_calls


@pytest.mark.parametrize(("phrase", "label"), [
    ("Choose the cheapest option over $7", "Medium | $11"),
    ("Pick the highest price", "Large | $21"),
    ("Tap the file tagged Draft", "Rainfall — Draft"),
    ("Select the latest open slot before 18:00", "16:45 • Open"),
    ("Select the earliest time", "13:20 • Closed"),
    ("Select the latest time before 13:20", ""),
    ("Select the latest slot over 50", ""),
    ("Select the latest slot before 7 pm", ""),
    ("Select the latest weekday slot", ""),
])
def test_label_comparisons(phrase, label):
    data = ("Small | $7", "Medium | $11", "Large | $21") if "price" in phrase or "$" in phrase else (
        ("Rainfall — Draft", "Wind — Sent") if "file" in phrase else (
            "13:20 • Closed", "15:15 • Open", "16:45 • Open", "19:00 • Open"))
    choices = [el("MenuItem", word, str(i)) for i, word in enumerate(data)]
    chosen = cp._direct(phrase, choices)
    assert (chosen.element.title if chosen else "") == label
    if chosen:
        assert cp._direct(phrase, [*choices, replace(chosen.element, id="dup")]) is None


def test_relative_stepper_target():
    counter = cp.Stepper(None, None, 25)
    assert counter.target("Decrease the size by 3") == 22
    assert counter.target("Set 32 copies") == 32
    assert counter.target("Set at least 2 copies") is None


def test_table_duplicate_cells_use_geometry():
    prompt = "Copy the serial number for Trombone"
    a = el("StaticText", "Trombone", "a")
    b = el("StaticText", "9U44", "b", x=90)
    c = replace(a, title="Violin", id="c", y=45, visible=(5, 45, 20, 10))
    d = replace(b, title="14KL", id="d", y=45, visible=(90, 45, 20, 10))
    rows = [c, a, d, b, replace(a, id="e"), replace(b, id="f")]
    assert cp.reference_value(prompt, rows) == "9U44"
    assert cp.reference_value(prompt, [*rows, replace(c, title="Trombone")]) is None
    assert cp.reference_value(prompt, [c, d, a]) is None
    horizontal = [replace(b, title="Violin"), replace(d, title="00X4"), a, replace(c, title="ZW3")]
    assert cp.reference_value(prompt, horizontal) == "ZW3"
    assert not cp.reference_value(prompt, [a, replace(c, title="ZW3")])
    heading = replace(el("Heading", prompt, "h"), y=120)
    assert cp.reference_value(prompt, [heading, replace(a, y=120, visible=(5, 120, 20, 10)), *horizontal]) == "ZW3"


@pytest.mark.parametrize(("text", "expected"), [
    ("Calculate the hours from 90 miles at 30 miles/hour", 3),
    ("Set distance for 5 hours with 40 miles per hour", None),
    ("Find miles given 8 hours at 16 miles per hour", 128),
    ("Adjust the sheet count for 72 labels using 6 labels per sheet", 12),
    ("Set weeks from 22 days at 7 days per week", None),
    ("Set seconds from 42 minutes at 0 seconds per minute", None),
    ("Set miles from 20 miles at 2 miles per mile", None),
    ("Set weeks from 28 days at 7 days per week then double", None),
])
def test_dimensionally_consistent_quantities_only(text, expected):
    assert cp.label_query.convert(text) == expected


def test_stepper_at_minimum_keeps_one_plan_when_decrement_becomes_available():
    plan = cp.ControlPlan("Complete this worksheet")
    left = replace(el("Button", "Less", "l"), title="Decrease", enabled=False)
    right = el("Button", "Increase", "r", x=100)
    value = el("StaticText", "1", "n", x=50)
    ok = el("Button", "Confirm", "k", x=160)
    calls = []

    async def complete(messages, **kwargs):
        calls.append(kwargs)
        return Turn(text='{"target":3}')

    for n, target in [(1, "r"), (2, "r"), (3, "k")]:
        items = [replace(left, enabled=n > 1), replace(value, title=str(n)), right, ok]
        turn = asyncio.run(plan.decide(SimpleNamespace(complete=complete), WIN, "labels",
                                       {e.id: e for e in items if e.enabled}, items=items,
                                       prompt="Show the right amount", awaiting_input=n == 1))
        assert turn.tool_calls[0].args["id"] == target
    assert len(calls) == 1
