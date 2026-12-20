"""Typed Preview jobs only. All fixtures use disposable, in-memory window state."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from neo2.core.agent import grounding, live_view, lookahead, performance, screen_task
from neo2.core.agent import ui_intent as ui
from neo2.core.agent.registry import ToolContext, ToolOutput
from neo2.core.config import settings
from neo2.core.tools.computer import ax

WIN = screen_task.Window("Workbench", 3, 4, "local")


def el(role, name, value="", **kw):
    return ax.Element(name, "AX" + role, name, value, 8, 8, 55, 20, visible=(8, 8, 55, 20), **kw)


@pytest.mark.parametrize(("words", "role", "value"), [
    ("Check the Paper checkbox", "CheckBox", "1"),
    ("Uncheck the Paper check box", "CheckBox", "0"),
    ("Turn on the Paper switch", "Switch", "1"),
    ("Turn off the Paper toggle", "CheckBox", "0"),
    ("Select the Paper radio button", "RadioButton", "1"),
])
def test_local_binary_readback(words, role, value):
    field = el(role, "Paper", str(1 - int(value)))
    flow = ui.parse(words)
    for invalid in [replace(field, value="mixed"), replace(field, enabled=False), el("Button", "Paper")]:
        assert isinstance(flow.decide(ui.View([invalid])), ui.Wait)
    assert isinstance(flow.decide(ui.View([field, field])), ui.Wait)
    assert flow.decide(ui.View([field])).element is field
    flow.accepted()
    assert isinstance(flow.decide(ui.View([field])), ui.Wait)  # don't click twice
    done = ui.View([replace(field, value=value)])
    assert isinstance(flow.decide(done), ui.Done)
    assert isinstance(ui.parse(words).decide(done), ui.Done)


def test_literal_boundaries_and_readback_across_edits():
    f = ui.parse('Enter "Mint and check the Blue checkbox" into the Ink field then check the Paper checkbox')
    view = ui.View([el("TextField", "Ink"), el("CheckBox", "Paper", "0")])
    assert len(f.edits) == 2
    assert f.decide(view).value == "Mint and check the Blue checkbox"
    f.accepted()
    assert isinstance(f.decide(view), ui.Wait)
    view.items[0].value = f.edits[0].value
    assert f.decide(view).element is view.items[1]
    f.accepted()
    view.items[1].value = "1"
    assert isinstance(f.decide(view), ui.Done)
    view.items[0].value = "Someone else's changes"
    assert isinstance(f.decide(view), ui.Wait)


@pytest.mark.parametrize("words", [
    "Check the Paper checkbox if it is available", "Do not uncheck the Paper checkbox",
    "Check the Paper checkbox then uncheck the Paper checkbox",
    "Select the Blue radio button and select the Red radio button",
    "Turn on the first item", "Enter hello into the Name field and submit",
    'Fill Name field with "Green then check the Red checkbox', "Fill the Name field with Pine and send",
])
def test_no_partial_unsafe_plans(words):
    assert ui.parse(words) is None


@pytest.mark.asyncio
async def test_prediction_does_no_input_and_rebinds_to_fresh_elements():
    flow = ui.parse("Fill Ink field with Blue and check Paper checkbox")
    items = [el("TextField", "Ink"), el("CheckBox", "Paper", "0")]
    view = ui.View(items, "https://example.com/")
    action = flow.decide(view)
    task = lookahead.start(flow, view, action)
    guess = await task
    assert not flow.finished and not items[0].value
    fresh = [replace(items[0], value="Blue"), replace(items[1], id="renewed")]
    assert lookahead.take(task, replace(view, items=fresh)).element is fresh[1]
    assert guess.resolve(replace(view, items=fresh, url="https://example.com/changed")) is None
    assert guess.resolve(view) is None
    assert not guess.resolve(replace(view, items=fresh + [items[1]]))
    assert not guess.resolve(replace(view, items=fresh, menu=(items[1],)))
    for change in [dict(value="1"), dict(enabled=False), dict(title="Private"), dict(visible=(3, 4, 5, 6))]:
        assert not guess.resolve(replace(view, items=[fresh[0], replace(fresh[1], **change)]))


@pytest.mark.asyncio
async def test_prediction_never_waits_for_late_work():
    task = asyncio.create_task(asyncio.sleep(50))
    assert lookahead.take(task, ui.View([])) is None
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_keypad_prediction_checks_current_display():
    flow = ui.parse("Calculate 6 times 5")
    items = [el("Button", c) for c in "0123456789+-*/=C"] + [el("StaticText", "", "24")]
    view = ui.View(items)
    guess = await lookahead.start(flow, view, flow.decide(view))
    assert guess and not guess.resolve(view)
    after = ui.View([*items[:-1], replace(items[-1], value="0")])
    assert guess.resolve(after).element.title == "6"
    assert flow.index == 0


@pytest.mark.asyncio
async def test_old_scan_interrupts_and_releases_worker():
    began = asyncio.Event()
    loop = asyncio.get_running_loop()
    first = True

    def read(_, cancel):
        nonlocal first
        if first:
            first = False
            loop.call_soon_threadsafe(began.set)
            assert cancel.wait(1)
            return [el("TextField", "obsolete")]
        return [el("TextField", "fresh")]

    stream = live_view.LiveView(WIN, lambda: WIN, read)
    stream.start()
    try:
        await asyncio.wait_for(began.wait(), 1)
        stream.invalidate()
        frame = await asyncio.wait_for(stream.take(visual=False), .5)
        assert frame.items[0].title == "fresh"
    finally:
        await stream.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["move", "cover", "rename", "existing", "document"])
async def test_recovery_only_before_dispatch(monkeypatch, change):
    a = el("TextField", "Ink")
    flow = ui.parse("Fill Ink field with Blue")
    planner = screen_task.Planner(object(), ToolContext(), "edit", WIN)
    planner.local = flow
    planner.proposal = flow.decide(ui.View([a], document=WIN.document))
    planner.controls = {a.id: a}
    calls = []
    valid = iter([False, change != "cover"])
    monkeypatch.setattr(screen_task, "_front", lambda: WIN)
    monkeypatch.setattr(screen_task, "_valid", lambda *_: next(valid))

    async def invoke(args, ctx):
        calls.append(args)
        return ToolOutput("ok")

    attempt = planner.guard("ax_set_value", invoke)
    await attempt({"id": a.id, "value": "Blue"}, ToolContext())
    assert not calls and planner.retry and not planner.proposal
    b = replace(a, id="fresh", visible=(50, 70, 30, 50))
    if change == "rename":
        b.title = "Other"
    if change == "existing":
        b.value = "Draft"
    if change == "document":
        planner.window = replace(WIN, document="different")
    planner.items = [b]

    async def reread(**kwargs):
        planner.used = False
        return True

    monkeypatch.setattr(planner, "observe", reread)
    old = flow.decide
    monkeypatch.setattr(flow, "decide", lambda v: ui.Wait("stop", 0) if
                        isinstance((res := old(v)), ui.Wait) else res)
    turn = await planner._resolve()
    if turn.tool_calls:
        await attempt(turn.tool_calls[0].args, ToolContext())
    assert calls == ([{"id": "fresh", "value": "Blue"}] if change == "move" else [])
    if planner.prediction:
        await planner.prediction


@pytest.mark.asyncio
async def test_metrics_are_isolated_bounded_and_content_free(monkeypatch):
    settings().activate_preview()
    reports = []
    monkeypatch.setattr(performance.log, "info", lambda _, msg: reports.append(json.loads(msg)))

    @performance.request
    async def work(n):
        with performance.span("tool"):
            for _ in range(n):
                performance.count("local_steps")
                await asyncio.sleep(0)
        with performance.span("secret payload"):
            performance.count("untrusted text")
        return SimpleNamespace(route="arbitrary reply")

    await asyncio.gather(work(2), work(3))
    assert sorted(r["local_steps"] for r in reports) == [2, 3]
    for r in reports:
        assert set(r) == {"status", "source", "tool_n", "tool_ms", "total_ms", "first_tool_ms", "local_steps"}
        assert r["status"] == "other" and r["source"] == "typed"
    assert performance._current.get() is None


def test_direct_ui_requests_are_routed_locally(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    assert grounding.explicit(grounding.request("Check the Pear checkbox"))
    assert grounding.explicit(grounding.request("In Key Counter, compute 24 plus 18"))
    assert not grounding.explicit(grounding.request("Read all the radio buttons on screen"))


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_wait_for_a_stable_window_without_switching_targets(monkeypatch, changed):
    first = SimpleNamespace(pid=WIN.pid, wid=WIN.wid, ref=object())
    second = SimpleNamespace(pid=WIN.pid, wid=123, ref=object()) if changed else first
    responses = iter([None, first, None, second, second])
    monkeypatch.setattr(screen_task, "_ready_target", lambda _: next(responses))
    monkeypatch.setattr(screen_task, "_front", lambda: WIN)
    assert await screen_task._launched_window(WIN.app) == ((None, None) if changed else (WIN, first))


@pytest.mark.asyncio
async def test_browser_refusal_cannot_double_launch(monkeypatch):
    from neo2.core.tools.computer import apps

    monkeypatch.setattr(grounding, "enabled", lambda: True)
    calls = []
    monkeypatch.setattr(apps, "_open_web", lambda url: calls.append(url) or False)
    monkeypatch.setattr(apps, "_run", lambda *args: pytest.fail("second dispatch"))
    assert (await apps.open_url("garden.test")).startswith("Error:")
    assert calls == ["https://garden.test"]


@pytest.mark.asyncio
async def test_existing_window_fast_path_never_calls_open(monkeypatch):
    from neo2.core.tools.computer import apps

    calls = []

    async def show(pid):
        calls.append(pid)
        return True, WIN.app

    monkeypatch.setattr(grounding, "enabled", lambda: True)
    monkeypatch.setattr(apps, "ready_pid", lambda app: WIN.pid)
    monkeypatch.setattr(apps, "bring_pid_front", show)
    monkeypatch.setattr(apps, "set_target", lambda name: None)
    monkeypatch.setattr(apps, "_run", lambda *args: pytest.fail("second launch"))
    assert await apps.open_app(WIN.app) == "Opened " + WIN.app
    assert calls == [WIN.pid]


@pytest.mark.parametrize("outcome", ["updated", "lost", "password", "unchanged"])
def test_timed_out_field_update_never_types_twice(monkeypatch, outcome):
    from neo2.core.tools.computer import background, wait

    writes = []
    e = el("TextField", "Draft", ref=object())
    target = SimpleNamespace(valid=lambda: outcome != "lost", owns=lambda r: r is e.ref)
    monkeypatch.setattr(background, "current", lambda: target)
    monkeypatch.setattr(ax, "secure", lambda _: bool(writes and outcome == "password"))
    monkeypatch.setattr(ax, "_attr", lambda _, key: "Pine" if key == "AXValue" and outcome != "unchanged" else None)
    monkeypatch.setattr(ax, "set_attribute", lambda *a: writes.append(a) or ax._CANNOT_COMPLETE)
    monkeypatch.setattr(wait, "until_sync", lambda fn, *a, **k: fn())
    result = ax.set_el_value(e, "Pine")
    assert result.startswith("Verified") == (outcome == "updated")
    assert writes == [(e.ref, "AXValue", "Pine")]


def test_binary_label_with_role_suffix_must_still_be_unique():
    flow = ui.parse("Check the delivery checkbox")
    plain = el("CheckBox", "Delivery", "0")
    full = el("CheckBox", "Delivery checkbox", "0")
    assert flow.decide(ui.View([full])).element is full
    assert flow.decide(ui.View([plain, full])).seconds == 0


@pytest.mark.asyncio
async def test_cancelled_request_ends_its_own_profile(monkeypatch):
    settings().activate_preview()
    reports = []
    monkeypatch.setattr(performance.log, "info", lambda _, msg: reports.append(json.loads(msg)))

    @performance.request
    async def cancelled():
        with performance.span("tool"):
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await cancelled()
    assert reports[0]["status"] == "cancelled"
    assert not performance._current.get()
