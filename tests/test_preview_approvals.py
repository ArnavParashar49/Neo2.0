"""Stop and approval races. All actions, windows and continuations are in memory."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from neo2.core import config, events
from neo2.core.agent import confirm, grants, grounding, screen_task
from neo2.core.agent import session as session_mod
from neo2.core.agent.registry import RegisteredTool, Registry
from neo2.core.app import App
from neo2.core.events import EventBus, NeoState, bus
from neo2.core.server.ws import UIServer, command_client

_TOOL = "zz_change"
_TARGET = grants.Target(app="Workspace")
_TITLE = "Change the selection"


@pytest.fixture
def env(tmp_path, monkeypatch):
    from neo2.core.tools.browser_live import live

    monkeypatch.setenv("NEO_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(events, "_bus", EventBus())
    monkeypatch.setattr(live, "user_stopped", lambda: None)
    monkeypatch.setattr(session_mod, "_camera_off", lambda *_: False)
    monkeypatch.setattr(session_mod, "_song_off", lambda *_: False)
    audit = []
    monkeypatch.setattr(confirm, "_default_gate", confirm.Gate(app=True, audit_sink=audit.append))
    app = App()
    reg = Registry()
    monkeypatch.setattr(session_mod, "registry", lambda: reg)
    monkeypatch.setattr(session_mod, "brain", lambda *_: object())
    monkeypatch.setattr(screen_task, "_front", lambda: "window")

    async def recall(*_):
        pass

    monkeypatch.setattr(app.session, "_recall", recall)
    calls = []

    async def action(args, ctx):
        check = confirm.gated(_TOOL, args, _TITLE, target=_TARGET)
        if isinstance(check, str):
            return check
        calls.append(grants.active())
        return "Changed."

    reg.register(RegisteredTool(_TOOL, "test", {"type": "object"}, action, quiet=True))

    def stage(*, screen=False, adopt=True):
        with grants.task(grants.new_task()):
            confirm.stage(_TOOL, {}, _TITLE, target=_TARGET)
            pending = confirm.peek()
        if adopt:
            extras = {grounding.RESUME: "window"} if screen else {}
            app.session._adopt(pending, [], "agent" if screen else "direct", "Make a change", extras)
        return pending

    return SimpleNamespace(app=app, stage=stage, calls=calls, audit=audit, tool=reg.get(_TOOL))


def _card(p, **kw):
    return {"cmd": "confirm", "action_id": p.action_id, "yes": True, **kw}


@pytest.mark.parametrize("stop", [{"cmd": "stop"}, {"cmd": "text", "text": "stop"}])
@pytest.mark.parametrize("during_tool", [False, True])
async def test_stop_cancels_approved_tool_and_resumed_work(env, monkeypatch, stop, during_tool):
    p = env.stage(screen=True)
    entered = asyncio.Event()
    release = asyncio.Event()
    later = []

    async def block(*_):
        entered.set()
        await release.wait()
        later.append("unexpected next step")

    if during_tool:
        original = env.tool.handler

        async def action(*args):
            await original(*args)
            await block()

        env.tool.handler = action
    monkeypatch.setattr(screen_task, "run", block)
    running = asyncio.create_task(env.app.on_command(_card(p, scope="task")))
    await asyncio.wait_for(entered.wait(), 1)
    assert grants.active(p.task) and running in env.app.session.jobs.values()
    await env.app.on_command(stop)
    assert running.cancelling() or running.cancelled()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert len(env.calls) == 1 and not later
    assert not grants.active(p.task) and not env.app.session.jobs
    assert confirm.peek() is None and not env.app.session._pending_action
    assert bus().state == NeoState.IDLE and not bus().active_jobs


async def test_stop_dismisses_unanswered_card(env):
    p = env.stage()
    await bus().set_state(NeoState.CONFIRMING, job="question")
    await env.app.on_command({"cmd": "stop"})
    await env.app.on_command(_card(p))
    assert not env.calls and confirm.peek() is None and not env.app.session._pending_action
    assert bus().state == NeoState.IDLE


async def test_a_queued_answer_cannot_approve_a_replacement_card(env):
    old = env.stage()
    session = env.app.session
    async with session._answer_lock:
        answer = asyncio.create_task(session.answer(True, text="yes"))
        await asyncio.sleep(0)
        assert answer in session.jobs.values()
        replacement = env.stage()  # same operation, separate task
        assert replacement.action_id != old.action_id
    assert await answer is None
    assert not env.calls and confirm.peek() is replacement


async def test_typed_confirmation_stays_bound_to_the_card_at_submission(env, monkeypatch):
    old = env.stage()

    async def rendering(*_, **kw):
        if kw.get("role") == "user":
            env.stage()

    monkeypatch.setattr(bus(), "say", rendering)
    await env.app.on_command({"cmd": "text", "text": "yes"})
    assert not env.calls and confirm.peek().action_id != old.action_id


async def test_malformed_decisions_never_confirm_or_discard_a_card(env):
    p = env.stage()
    for invalid in ("false", "yes", 0, 1, [], {}, None):
        await env.app.on_command(_card(p, yes=invalid))
    assert not env.calls and confirm.peek() is p


@pytest.mark.parametrize("typed", [True, False])
async def test_approval_audit_identifies_the_connection_and_input_route(env, typed):
    p = env.stage()
    cmd = {"cmd": "text", "text": "yes"} if typed else _card(p)
    cmd.update({"client": "host", "via": {"channel": "invented"}})
    await UIServer._safe(SimpleNamespace(_on_command=env.app.on_command), cmd, client="tool")
    decisions = [row for row in env.audit if row["status"] == "confirmed"]
    assert len(decisions) == 1 and len(env.calls) == 1
    assert decisions[0]["via"] == {"client": "tool", "channel": "typed" if typed else "card"}
    assert command_client.get() == "local"


async def test_unknown_task_cannot_gain_a_task_grant(env):
    p = env.stage(adopt=False)
    await env.app.on_command(_card(p, scope="task"))
    assert env.calls == [[]]
    assert not any(row["status"] == "granted for this task" for row in env.audit)


async def test_task_grant_does_not_hide_a_changed_operation_on_recheck(env):
    p = env.stage()
    with grants.task(p.task):
        grants.grant(p.task, _TOOL, p.target, p.action_id)
        with confirm.approved(p.action_id):
            changed = confirm.gated(_TOOL, {}, "Different selection", target=p.target)
        assert isinstance(changed, confirm.Halt) and changed.action_id != p.action_id


async def test_no_task_grant_if_the_approved_action_has_changed(env):
    p = env.stage()

    def changed(args, _ctx):
        return confirm.gated(_TOOL, args, "Different selection", target=p.target)

    env.tool.handler = changed
    await env.app.on_command(_card(p, scope="task"))
    assert confirm.peek().action_id != p.action_id
    assert not grants.active(p.task)


async def test_new_untrusted_read_while_waiting_for_the_user_prevents_grant(env):
    p = env.stage()
    with grants.task(p.task):
        grants.read_untrusted("document")
    await env.app.on_command(_card(p, scope="task"))
    assert env.calls == [[]]


@pytest.mark.parametrize("tool", ["ax_press", "click"])
async def test_recycled_screen_control_cannot_be_approved(env, monkeypatch, tool):
    confirm.stage(tool, {"id": "e42"}, "Press the selection")
    p = confirm.peek()
    env.app.session._adopt(p, [], "agent", "Make a change", {grounding.RESUME: "window"})
    checks = []
    element = object()

    def invalid(window, control, semantic):
        checks.append((window, control, semantic))
        return False

    monkeypatch.setattr(screen_task.ax, "get", lambda eid: element if eid == "e42" else None)
    monkeypatch.setattr(screen_task, "_valid", invalid)
    result = await env.app.session.answer(True, action_id=p.action_id)
    assert checks == [("window", element, tool != "click")]
    assert result.text == screen_task._MOVED and confirm.peek() is None
    assert not any(row["status"] == "confirmed" for row in env.audit)
