"""Purely synthetic keyboard, pointer and provider behavior. No real events or I/O."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace as NS

import pytest

from neo2.core import config
from neo2.core.agent import loop
from neo2.core.agent.registry import USERS_WORDS, Effect, RegisteredTool, Registry, ToolContext, ToolOutput
from neo2.core.events import EventBus
from neo2.core.providers import Chain
from neo2.core.providers.base import (
    AllBrainsFailed,
    BadRequest,
    Message,
    Overloaded,
    RateLimited,
    ToolCall,
    Turn,
)


@pytest.fixture
def preview(monkeypatch):
    settings = config.Settings()
    monkeypatch.setattr(config, "_settings", settings)
    settings.activate_preview()
    monkeypatch.setattr(loop.failures, "tally", lambda *_: None)
    return settings


async def play(*calls, output=None, ctx=None, job="", grouped=False, views=None):
    reg = Registry()
    seen = []

    def run(args, ctx):
        seen.append(args)
        return output(args) if output else "accepted"

    for name in ("click", "ax_press", "drag", "hotkey", "scroll", "look"):
        reg.register(RegisteredTool(name, name, {}, run, category="computer", parallel_safe=name == "look"))
    actions = [ToolCall(str(i), name, args) for i, (name, args) in enumerate(calls)]
    turns = [Turn(tool_calls=actions)] if grouped else [Turn(tool_calls=[a]) for a in actions]
    turns.append(Turn(text="finished"))
    provider = NS(supports_vision=True)
    if views:
        provider.stream = NS(prior=None)
    async def decide(messages, **kw):
        if views:
            provider.stream.prior = views[min(len(seen), len(views)-1)]
        return turns.pop(0)
    provider.complete = decide
    result = await loop.run_agent("edit", provider=provider, reg=reg, ev=EventBus(), ctx=ctx,
                                  job=job, system="", verify=False, max_steps=60)
    for current, following in zip(result.messages, result.messages[1:], strict=False):
        if current.tool_calls:
            assert [c.id for c in current.tool_calls] == [r.call_id for r in following.tool_results]
    return result, seen


@pytest.mark.parametrize("grouped", [False, True])
async def test_reissuing_drags_with_new_shots_cannot_loop(preview, grouped):
    calls = [("drag", {"shot": str(i), "x1": i}) for i in range(15)]
    result, dispatched = await play(*calls, grouped=grouped)
    assert result.stopped == "needs_user" and "drags" in result.question
    assert len(dispatched) == 4


async def test_unverified_drags_with_interleaved_observations(preview):
    calls = [op for i in range(12) for op in (("drag", {"shot": str(i)}), ("look", {}))]
    result, dispatched = await play(*calls)
    assert result.stopped == "needs_user"
    assert len(dispatched) == 8


async def test_layout_changes_prove_new_drag_targets(preview):
    calls = [("drag", {"shot": str(i)}) for i in range(12)]
    result, dispatched = await play(*calls, views=[(i,) for i in range(12)])
    assert result.stopped == "done" and len(dispatched) == 12


async def test_drag_motion_with_evidence_allowed(preview):
    calls = [("drag", {"x1": i}) for i in range(12)]
    result, dispatched = await play(*calls, output=lambda _: ToolOutput("ok", effect=Effect(changed=True)))
    assert result.stopped == "done" and len(dispatched) == 12


@pytest.mark.parametrize(("name", "args"), [("hotkey", {"keys": "right"}), ("scroll", {"dy": -4})])
async def test_navigation_can_repeat(preview, name, args):
    result, seen = await play(*[(name, args)] * 8)
    assert result.stopped == "done" and len(seen) == 8


async def test_failed_navigation_still_hits_repeat_limit(preview):
    result, seen = await play(*[("hotkey", {"keys": "right"})] * 8,
                              output=lambda _: ToolOutput("Error: unchanged", ok=False))
    assert result.stopped == "thrash" and len(seen) == 2


async def test_other_repeated_keys_still_blocked(preview):
    result, seen = await play(*[("hotkey", {"keys": "return"})] * 5)
    assert result.stopped == "thrash" and len(seen) == 2


async def test_changing_ids_does_not_hide_failed_streak(preview):
    calls = [("ax_press", {"id": str(i)}) for i in range(10)]
    result, seen = await play(*calls, output=lambda _: ToolOutput("Error: moved", ok=False))
    assert result.stopped == "needs_user" and len(seen) == 4


async def test_success_clears_failed_streak(preview):
    calls = [("ax_press", {"id": str(i)}) for i in range(12)]
    def perform(a):
        return "ok" if int(a["id"]) % 4 == 3 else ToolOutput("Error: moved", ok=False)
    result, seen = await play(*calls, output=perform)
    assert result.stopped == "done" and len(seen) == 12


async def test_regular_app_unmodified(preview):
    preview._realtime_preview = False
    result, seen = await play(*[("drag", {"shot": str(i)}) for i in range(7)])
    assert result.stopped == "done" and len(seen) == 7


async def test_failed_subtask_not_restarted_within_same_delegation(preview, monkeypatch):
    from neo2.core.reflex import outcomes

    class Relay:
        source = "live"
        calls = 1
        settled = False

    ep = Relay()
    monkeypatch.setattr(outcomes.ledger(), "_get", lambda job: ep)
    calls = [("drag", {"shot": str(i)}) for i in range(6)]
    ctx = ToolContext(user_text="Move the remaining clips")
    first, _ = await play(*calls, ctx=ctx, job="a")
    assert first.stopped == "needs_user"
    second, seen = await play(*calls, ctx=ctx, job="b")
    assert second.stopped == "needs_user" and not seen
    for context in (ToolContext(user_text="Another request"),
                    ToolContext(user_text=ctx.user_text, extras={USERS_WORDS:ctx.user_text})):
        _, seen = await play(*calls, ctx=context, job="c")
        assert seen
    ep = Relay()
    _, seen = await play(*calls, ctx=ctx, job="d")
    assert seen


def chain(*providers):
    result = Chain([NS(name=name, complete=fn) for name, fn in providers], sticky=False)
    result.step_timeouts = {name: .04 for name, _ in providers}
    return result


async def test_skip_failed_provider_across_automatic_fallback(preview):
    attempted = []

    async def overloaded(*a, **kw):
        attempted.append("bad")
        raise RateLimited("busy", retry_after=5)

    async def healthy(*a, **kw):
        attempted.append("good")
        return Turn(text="ok")

    route = chain(("bad", overloaded), ("good", healthy))
    for _ in range(2):
        assert (await route.complete([Message.user("hello")])).text == "ok"
    assert attempted == ["bad", "good", "good"]
    route._slow_until["bad"] = 0
    await route.complete([Message.user("hello")])
    assert attempted[-2:] == ["bad", "good"]


async def test_unavailable_all_does_not_sleep_or_replay_calls(preview):
    attempted = []

    async def unavailable(*a, **kw):
        attempted.append(True)
        raise Overloaded("retry later", retry_after=3)
    route = chain(("one", unavailable), ("two", unavailable))
    async with asyncio.timeout(.4):
        for _ in range(2):
            with pytest.raises(AllBrainsFailed) as error:
                await route.complete([Message.user("hello")])
            assert len(error.value.failures) == 2
    assert len(attempted) == 2


async def test_provider_reported_cooldown_is_respected(preview):
    async def unavailable(*a, **kw):
        pytest.fail("asked while cooling")
    route = chain(("one", unavailable))
    route.names[0].cooling_until = lambda: time.time() + 4
    with pytest.raises(AllBrainsFailed):
        await route.complete([Message.user("hello")])


async def test_bad_input_does_not_mark_provider_offline(preview):
    async def bad_input(*a, **kw):
        raise BadRequest("malformed input")
    route = chain(("one", bad_input))
    with pytest.raises(AllBrainsFailed):
        await route.complete([Message.user("hello")], interactive=True)
    assert not route._slow_until


async def test_final_automatic_fallback_is_bounded(preview):
    done = []
    async def hangs(*a, **kw):
        try:
            await asyncio.sleep(5)
        finally:
            done.append(True)

    route = chain(("one", hangs))
    async with asyncio.timeout(.5):
        with pytest.raises(AllBrainsFailed):
            await route.complete([Message.user("hello")])
    assert done


async def test_explicit_provider_is_not_skipped(preview):
    async def answer(*a, **kw):
        return Turn(text="ok")
    route = chain(("one", answer))
    route.lead = ["one"]
    route._slow_until["one"] = time.time() + 25
    assert (await route.complete([Message.user("hello")])).text == "ok"
