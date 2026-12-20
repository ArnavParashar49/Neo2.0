"""Streaming speech, Mac input and page readiness. No actual speech, clicks, keys or network."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from neo2.core import events
from neo2.core.agent import early, settle
from neo2.core.agent.registry import Registry, ToolOutput
from neo2.core.tools import load_all


@pytest.fixture
def speech(monkeypatch):
    load_all()
    actor = early.EarlyActor()
    calls = []
    monkeypatch.setattr(events, "_bus", events.EventBus())
    monkeypatch.setattr(early, "_actor", actor)
    monkeypatch.setattr(actor, "listening", lambda *args: False)

    async def invoke(self, name, args, ctx):
        calls.append((name, args))
        return ToolOutput("done")

    async def ready(**kw):
        return 0

    monkeypatch.setattr(Registry, "invoke", invoke)
    monkeypatch.setattr(settle, "app_ready", ready)
    return actor, calls


@pytest.mark.parametrize("local", [True, False])
def test_more_dictation_does_not_postpone_the_launch_or_type_a_partial(speech, local):
    actor, calls = speech

    async def run():
        actor.partial("open Notes and", local=local)
        deadline = actor._timer
        actor.partial("open Notes and type hello", local=local)
        assert actor._timer is deadline
        await asyncio.sleep(early._JOIN_S + 0.04)
        assert calls == [("open_app", {"target": "Notes"})]
        actor.feed("open Notes and type hello world")
        await actor.tick(final=True)
        assert calls[1:] == [("type_text", {"text": "hello world"})]
        assert not actor.remaining() and actor._timer is None

    asyncio.run(run())


def test_recognition_revisions_interrupts_and_unfinished_local_audio(speech, monkeypatch):
    actor, calls = speech
    monkeypatch.setattr(early, "_JOIN_S", 0.005)

    async def run():
        actor.partial("open Pages", local=True)
        assert actor._timer is None
        actor.partial("open Pages and")
        actor.partial("open Notes and")
        await asyncio.sleep(0.03)
        assert calls == [("open_app", {"target": "Notes"})]
        actor.new_utterance()
        actor.partial("open Mail and")
        actor.stop_stream()
        await asyncio.sleep(0.02)
        assert len(calls) == 1

    asyncio.run(run())


@pytest.mark.parametrize("text", ["type hello and", "click Send and", "press enter then", "select all and"])
def test_no_input_from_uncommitted_words(speech, monkeypatch, text):
    actor, calls = speech
    monkeypatch.setattr(early, "_JOIN_S", 0.0)

    async def run():
        actor.partial(text)
        await asyncio.sleep(0.02)
        assert not calls
        assert actor._timer is None

    asyncio.run(run())


def test_final_lane_waits_for_the_launch_and_reuses_it_once(speech, monkeypatch):
    from neo2.core.agent.session import Session

    actor, calls = speech
    started, release = asyncio.Event(), asyncio.Event()

    async def invoke(self, name, args, ctx):
        calls.append(name)
        if name == "open_app":
            started.set()
            await release.wait()
        return ToolOutput("done")

    monkeypatch.setattr(Registry, "invoke", invoke)
    monkeypatch.setattr(early, "_JOIN_S", 0.0)

    async def run():
        actor.partial("open Notes and")
        await asyncio.wait_for(started.wait(), 1)
        actor.stop_stream()
        steps = [("open_app", {"target": "Notes"}), ("type_text", {"text": "hello"})]
        task = asyncio.create_task(Session().command("open Notes and type hello", steps))
        await asyncio.sleep(0.02)
        assert calls == ["open_app"] and not task.done()
        release.set()
        await task
        assert calls == ["open_app", "type_text"]
        assert actor.claim(*steps[0]) is None

    asyncio.run(run())


def test_do_not_type_after_a_handoff_or_failure(speech, monkeypatch):
    actor, calls = speech

    async def invoke(self, name, args, ctx):
        calls.append(name)
        return ToolOutput("NEEDS_USER: Which app?", halt=True)

    monkeypatch.setattr(Registry, "invoke", invoke)
    actor.feed("open Notes and type hello")
    asyncio.run(actor.tick(final=True))
    assert calls == ["open_app"] and not actor.remaining()
    assert not actor.unclaimed()


def test_editor_wait_returns_on_focus_and_stops_on_secure_or_wrong_app(monkeypatch, fake_clock):
    from neo2.core.tools.computer import tools_keys as keys

    monkeypatch.setattr(keys.ax, "frontmost_app", lambda: ("Notes", 42))
    monkeypatch.setattr(keys.ax, "focused_is_secure", lambda: False)
    monkeypatch.setattr(keys.ax, "focused_editable", lambda: len(fake_clock.sleeps) >= 2)
    assert asyncio.run(keys._editor_ready(42, 0.7)) == (True, None)
    assert sum(fake_clock.sleeps) == pytest.approx(0.05)
    assert "changed" in asyncio.run(keys._editor_ready(123, 0.7))[1]
    monkeypatch.setattr(keys.ax, "focused_is_secure", lambda: True)
    assert "password" in asyncio.run(keys._editor_ready(42, 0.7))[1]
    assert len(fake_clock.sleeps) == 2


@pytest.mark.parametrize("ready", [True, False])
def test_navigation_waits_for_network_only_when_page_is_not_ready(ready):
    from neo2.core.tools import browser

    seen = []

    async def wait_for_load_state(state, timeout):
        seen.append(state)
        assert timeout > 0
        if state == "networkidle":
            assert timeout <= browser._IDLE_MS

    async def dispose():
        seen.append("disposed")

    async def wait_for_function(js, **kw):
        seen.append("render")
        if not ready:
            raise TimeoutError
        return SimpleNamespace(dispose=dispose)

    asyncio.run(browser._settle(SimpleNamespace(
        wait_for_load_state=wait_for_load_state, wait_for_function=wait_for_function,
    )))
    assert seen == ["domcontentloaded", "render", "disposed" if ready else "networkidle"]
