"""Preview drawing dispatch with fixed model replies and in-memory board handlers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from neo2.core.agent import (
    annotations,
    board_ink,
    drawing,
    grounding,
    local_board,
    screen_task,
    web_controls,
    web_drawing,
)
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext
from neo2.core.config import settings
from neo2.core.providers.base import Message, ProviderError, ToolCall, Turn
from neo2.core.tools.computer import background

SOURCE = {"browser_open", "open_url", "drag", "ax_tree", "screenshot"}
PLAN = '[["path","M30 60 Q100 20 170 60 L200 130 Z"]]'


@pytest.fixture(autouse=True)
def preview(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    monkeypatch.setattr(settings(), "fast_paths", True)


def context(words):
    return ToolContext(user_text=words, extras={USERS_WORDS: words})


@pytest.mark.parametrize("words", ["Draw a car in your browser", "Draw a car on the whiteboard in NEO's browser"])
async def test_explicit_browser_followup_has_no_launch_or_local_fallback(words, monkeypatch):
    task = grounding.request(words)
    assert task and not task.launch and drawing.browser_goal(task) == "Draw a car"
    assert not drawing.local(task)
    web = AsyncMock(return_value=None)
    local = AsyncMock()
    monkeypatch.setattr(screen_task.gates, "_needs_input", lambda: None)
    monkeypatch.setattr(web_controls, "perform", web)
    monkeypatch.setattr(drawing, "perform_local", local)
    result = await screen_task.run(task, context(words), None, "test", source=SOURCE)
    assert result.stopped == "needs_user"
    web.assert_awaited_once()
    local.assert_not_awaited()


@pytest.mark.parametrize("mode", ["completed", "takeover", "missing"])
async def test_managed_board_action_never_reads_after_takeover_or_uses_native_input(monkeypatch, mode):
    words = "Draw a car on the whiteboard in NEO's browser"
    source = Registry()
    for name in SOURCE:
        source.register(RegisteredTool(name, name, {}, AsyncMock()))
    url = "https://studio.example.com/board"
    page = SimpleNamespace(url=url, is_closed=lambda: False)
    owner = SimpleNamespace(current=page, shown={id(page): url}, pages=lambda: [page], cold=lambda: False)
    live = SimpleNamespace(s=SimpleNamespace(controller="agent"), claim=Mock(), ran=Mock(), leave=Mock(),
                           enter=AsyncMock(return_value=mode == "takeover"), bind=AsyncMock())
    browser = web_controls.browser
    monkeypatch.setattr(browser, "_browser", lambda: owner)
    monkeypatch.setattr(browser, "_in_chat", lambda: True)
    monkeypatch.setattr(browser, "live", live)
    reread, reopen, native = AsyncMock(), AsyncMock(), AsyncMock()
    monkeypatch.setattr(browser, "_reread", reread)
    monkeypatch.setattr(web_controls, "_open", reopen)
    monkeypatch.setattr(web_controls.browser_screen, "screen_task_for", native)
    monkeypatch.setattr(web_controls.policy, "private_host", lambda _: "")
    monkeypatch.setattr(screen_task.gates, "_needs_input", lambda: pytest.fail("macOS input requested"))
    events = AsyncMock()
    monkeypatch.setattr(web_controls, "bus", lambda: events)
    draw = AsyncMock(return_value="Verified the marks.")
    if mode == "missing":
        draw.side_effect = web_controls.browser_screen.MissingControl("Missing pen")
    monkeypatch.setattr(web_drawing, "run", draw)
    result = await screen_task.run(grounding.request(words), context(words), None, "test", source=source)
    assert result.stopped == ("done" if mode == "completed" else "needs_user")
    assert events.tool_end.await_args.args[1] is (mode == "completed")
    if mode == "takeover":
        assert "took over" in result.text
        draw.assert_not_awaited()
    else:
        draw.assert_awaited_once()
        tab, goal = draw.await_args.args[:2]
        assert tab.page is page and not tab.allow_start and goal == "Draw a car"
    live.leave.assert_called_once()
    reread.assert_not_awaited()
    reopen.assert_not_awaited()
    native.assert_not_awaited()


@pytest.mark.parametrize("change", ["tab", "navigation", "stale", "takeover"])
def test_browser_followup_checks_tab_and_user_ownership_at_each_stroke(change, monkeypatch):
    url = "https://studio.example.com/board"
    page = SimpleNamespace(url=url, is_closed=lambda: False)
    owner = SimpleNamespace(current=page, shown={id(page): url})
    state = SimpleNamespace(controller="agent")
    monkeypatch.setattr(web_controls.browser, "_in_chat", lambda: True)
    monkeypatch.setattr(web_controls.browser, "live", SimpleNamespace(s=state))
    tab = web_controls.Tab(page, url, "Draw a car", owner=owner)
    tab.check()
    if change == "tab":
        owner.current = object()
    if change == "navigation":
        page.url += "2"
    if change == "stale":
        owner.shown.clear()
    if change == "takeover":
        state.controller = "user"
    with pytest.raises(ValueError):
        tab.check()


@pytest.fixture
def boards(monkeypatch):
    io = SimpleNamespace(
        provider=SimpleNamespace(complete=AsyncMock(return_value=Turn(text=PLAN))),
        local=AsyncMock(return_value="new board"),
        append=AsyncMock(return_value="added"),
        native=AsyncMock(return_value=AgentResult("native")),
        web=AsyncMock(return_value=None),
        events=AsyncMock(),
        target=SimpleNamespace(app="Paper Studio", pid=5, wid=10),
    )
    monkeypatch.setattr(local_board, "show", io.local)
    monkeypatch.setattr(local_board, "append", io.append)
    monkeypatch.setattr(board_ink, "perform", io.native)
    monkeypatch.setattr(web_controls, "perform", io.web)
    monkeypatch.setattr(drawing, "bus", lambda: io.events)
    monkeypatch.setattr(screen_task.gates, "_needs_input", lambda: None)
    monkeypatch.setattr(screen_task, "_front", lambda: io.target)
    monkeypatch.setattr(
        screen_task, "early", lambda: SimpleNamespace(settled=AsyncMock(), claim=Mock(return_value=None))
    )
    return io


@pytest.mark.parametrize(
    "words, expected",
    [
        ("Open a new NEO whiteboard", "blank"),
        ("Could you please draw a green triangle?", "new"),
        ("Create a blank canvas and then paint a star", "new"),
        ("Sketch a blue circle on my NEO whiteboard", "append"),
    ],
)
async def test_local_needs_no_active_window_or_model(words, expected, boards):
    task = grounding.request(words)
    assert task and drawing.local(task) and grounding.explicit(task)
    result = await screen_task.run(task, context(words), boards.provider, "draw", source=SOURCE)
    assert result.stopped == "done"
    if expected == "append":
        boards.local.assert_not_awaited()
        assert boards.append.await_args.args[0]["strokes"][0]["color"] == "#2764db"
    else:
        boards.append.assert_not_awaited()
        scene = boards.local.await_args.args[0]
        if expected == "blank":
            assert scene is None
        else:
            assert scene["strokes"]
    boards.web.assert_not_awaited()
    boards.native.assert_not_awaited()
    boards.provider.complete.assert_not_awaited()
    boards.events.tool_end.assert_awaited_once()


@pytest.mark.parametrize(
    "words",
    [
        "On https://studio.example.com/, draw a maple leaf",
        "In studio.example.com/board draw a maple leaf",
        "Draw a maple leaf onto https://studio.example.com/board",
        "Draw a maple leaf at studio.example.com",
        "Open https://studio.example.com/board and draw a maple leaf",
    ],
)
async def test_explicit_url_uses_only_a_verified_web_board(words, boards):
    task = grounding.request(words)
    assert task and task.launch and not task.app and not drawing.local(task)
    assert task.launch[0] == "open_url" and task.launch[1]["url"] in words
    assert task.goal.lower() == "draw a maple leaf"
    assert web_controls._handler(task.goal) is web_drawing
    # A web board that could not be verified may never fall through to a different surface.
    result = await screen_task.run(task, context(words), boards.provider, "draw", source=SOURCE)
    assert result.stopped == "needs_user"
    boards.web.assert_awaited_once()
    boards.local.assert_not_awaited()
    boards.native.assert_not_awaited()
    boards.provider.complete.assert_not_awaited()


@pytest.mark.parametrize(
    "words, app",
    [
        ("Draw a triangle on this whiteboard", ""),
        ("On this whiteboard, draw a triangle", ""),
        ("Sketch a triangle on the current canvas", ""),
        ("In Paper Studio, sketch a triangle", "Paper Studio"),
        ("Draw a triangle in Paper Studio in the background", "Paper Studio"),
    ],
)
async def test_current_board_checks_browser_first_and_named_window_stays_bound(words, app, boards):
    task = grounding.request(words)
    assert task and task.app == app and not drawing.local(task) and drawing.matches(task.goal)
    ctx = context(words)
    ctx.extras[background.SAVED] = boards.target
    result = await screen_task.run(task, ctx, boards.provider, "draw", source=SOURCE)
    assert result.text == "native"
    assert boards.web.await_count == (0 if app else 1)
    boards.local.assert_not_awaited()
    scene, routed, _, _, _, bound, _ = boards.native.await_args.args
    assert bound is boards.target and routed == task
    assert scene["strokes"][0]["closed"] and "points" in scene["strokes"][0]


@pytest.mark.parametrize("prefix", ["", "In Paper Studio, ", "Open https://studio.example.com and "])
def test_temporary_screen_annotations_stay_in_the_guide(prefix):
    task = grounding.request(prefix + "Draw a teal circle around “My trips”")
    assert task and annotations.matches(task.goal)
    assert not drawing.matches(task.goal) and not drawing.local(task)
    assert web_controls._handler(task.goal) is not web_drawing


@pytest.mark.parametrize(
    "words",
    [
        "Type 'draw a star'",
        "Explain how to draw a star",
        "Do not draw a star",
        "Draw a conclusion",
        "Draw my signature",
        "Draw the password",
        "Draw a fox then send it",
        "Draw a fox; upload it",
        "Draw a fox using my screenshot",
        "Draw a fox on https://studio.example.com:8443/private",
        "Draw a fox on https://studio.example.com/private?token=demo",
        "Draw a fox on http://127.0.0.1:8080/private",
    ],
)
def test_unrelated_payload_or_unrecognized_address_cannot_become_a_local_drawing(words):
    task = grounding.request(words)
    assert task is None or not drawing.local(task)
    assert not drawing.matches(words)


@pytest.mark.parametrize("block", ["taint", "missing", "mismatch", "other_goal", "disabled"])
async def test_only_original_untainted_preview_requests_may_plan_or_render(boards, monkeypatch, block):
    for native in (False, True):
        words = "Draw a palm tree" + (" on this whiteboard" if native else "")
        ctx = context(words)
        task = grounding.request(words)
        assert task
        if block == "taint":
            ctx.taint.append("screen")
        elif block == "missing":
            ctx.extras.clear()
        elif block == "mismatch":
            ctx.extras[USERS_WORDS] = "Draw something else"
        elif block == "other_goal":
            task = grounding.Task("Draw a different tree")
        with monkeypatch.context() as patch:
            if block == "disabled":
                patch.setattr(settings(), "prefetch_look", False)
            if native:
                result = await drawing.perform_native(
                    task, ctx, boards.provider, SOURCE, "draw", boards.target, boards.target
                )
            else:
                result = await drawing.perform_local(task, ctx, boards.provider, SOURCE, "draw")
        assert result.stopped == "needs_user"
    boards.native.assert_not_awaited()
    boards.local.assert_not_awaited()
    boards.provider.complete.assert_not_awaited()


async def test_missing_destination_or_permission_stops_before_planning(boards):
    words = "Draw a boat"
    result = await drawing.perform_local(
        grounding.request(words), context(words), boards.provider, set(), "draw"
    )
    assert result.stopped == "needs_user"
    words = "Draw a boat on this whiteboard"
    result = await drawing.perform_native(
        grounding.request(words), context(words), boards.provider, SOURCE, "draw", None, boards.target
    )
    assert result.stopped == "needs_user"
    boards.provider.complete.assert_not_awaited()
    boards.native.assert_not_awaited()
    boards.local.assert_not_awaited()


@pytest.mark.parametrize("join", [" -> ", " → ", " => "])
async def test_explicit_flowchart_has_labels_and_connected_boxes_without_model(join):
    labels = ["Gather data", "Check", "File"]
    scene = await drawing.make_scene("Draw a flowchart of " + join.join(labels), None)
    boxes = [s for s in scene["strokes"] if s.get("closed")]
    captions = [s for s in scene["strokes"] if "text" in s]
    shafts = [s["points"] for s in scene["strokes"] if len(s.get("points", [])) == 2]
    assert [s["text"] for s in captions] == labels
    assert len(boxes) == 3 and len(shafts) == 2
    for i, (start, end) in enumerate(shafts):
        assert (
            max(x for x, _ in boxes[i]["points"])
            < start[0]
            < end[0]
            < min(x for x, _ in boxes[i + 1]["points"])
        )
        assert start[1] == end[1] == captions[i]["y"] == captions[i + 1]["y"]


async def test_only_the_subject_reaches_model_and_one_invalid_plan_can_be_repaired(boards, monkeypatch):
    monkeypatch.setattr(drawing, "_reference", lambda _: None)
    task = grounding.request("In https://studio.example.com/board, sketch a sailboat")
    assert task
    boards.provider.complete.side_effect = [
        Turn(text="not JSON"),
        Turn(text=f"```json\n{PLAN}\n```"),
    ]
    scene = await drawing.make_scene(task.goal, boards.provider, pen=True)
    assert scene["strokes"][0]["closed"]
    assert boards.provider.complete.await_count == 2
    for call in boards.provider.complete.await_args_list:
        assert call.args == ([Message.user("sketch a sailboat")],)
        assert "studio.example.com" not in call.kwargs["system"]
        assert "tools" not in call.kwargs


@pytest.mark.parametrize(
    "bad",
    [
        Turn(text="I cannot draw this."),
        Turn(text='<svg onload="alert()"></svg>'),
        Turn(text='[["line",0,0,10,10],["click",42,33]]'),
        Turn(text="[" * 2000),
        Turn(text=PLAN + " " * 36001),
        Turn(text=PLAN, tool_calls=[ToolCall("x", "open_url", {})]),
    ],
)
async def test_invalid_or_tool_bearing_replies_never_partially_render(boards, bad):
    words = "Draw a sailboat"
    task = grounding.request(words)
    boards.provider.complete.return_value = bad
    result = await drawing.perform_local(task, context(words), boards.provider, SOURCE, "draw")
    assert result.stopped == "needs_user" and result.question
    assert 1 <= boards.provider.complete.await_count <= 2
    boards.local.assert_not_awaited()
    boards.events.tool_end.assert_awaited_once()


async def test_provider_failure_does_not_retry_or_draw(boards):
    words = "Draw a sailboat"
    boards.provider.complete.side_effect = ProviderError("private provider diagnostic")
    result = await drawing.perform_local(
        grounding.request(words), context(words), boards.provider, SOURCE, "draw"
    )
    assert result.stopped == "needs_user" and "private provider diagnostic" not in result.text
    boards.provider.complete.assert_awaited_once()
    boards.local.assert_not_awaited()
