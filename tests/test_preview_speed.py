"""No real effects, model loads, microphone streams or screens."""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace as NS

import pytest

from neo2.core import config, events
from neo2.core.agent import early, fastpath
from neo2.core.agent.registry import Registry, ToolOutput
from neo2.core.tools import load_all
from neo2.core.voice import preview


def test_benchmark_resume_only_counts_matching_prior_attempts(tmp_path):
    from neo2.core.selftest import agent
    from neo2.core.selftest.preview import _previous, _ticket

    plan = agent.plan([agent.Arm("baseline"), agent.Arm("preview")], 2)
    report = tmp_path / "preview-ab-1.json"
    rows = [{"arm": arm.name, "request": req.key, "success": False} for req, arm in plan]
    report.write_text(json.dumps({"runs": rows[:2]}))
    assert _previous(tmp_path, plan) == (report.name, rows[:2])
    for invalid in (rows, rows[1:]):
        report.write_text(json.dumps({"runs": invalid}))
        with pytest.raises(ValueError):
            _previous(tmp_path, plan)
    with pytest.raises(ValueError):
        _ticket("../other")


@pytest.mark.asyncio
async def test_benchmark_rejects_menu_bar_before_pointer_motion(monkeypatch):
    from neo2.core.selftest import agent
    from neo2.core.tools.computer import pointer

    async def aim(*args):
        return NS(point=(215, 16))

    monkeypatch.setattr(pointer, "aim", aim)
    click = agent._confined("click", None, NS(ready={}, bounds=(50, 90, 600, 400)))
    assert "outside the test window" in await click({"x": 215, "y": 16}, None)


def test_preview_profile_is_ephemeral_and_respects_explicit_values():
    normal = config.Settings()
    assert (normal._realtime_preview, normal.screen_effort, normal.speech_end_ms, normal.batch_actions) == (
        False, "high", 500, False,
    )
    normal.activate_preview()
    assert (normal._realtime_preview, normal.screen_effort, normal.speech_end_ms, normal.batch_actions) == (
        True, "high", 350, False,
    )
    explicit = config.Settings(screen_effort="medium", batch_actions=False, speech_end_ms=850)
    explicit.activate_preview()
    assert (explicit.screen_effort, explicit.batch_actions, explicit.speech_end_ms) == ("medium", False, 850)
    off = config.Settings(preview_realtime=False)
    off.activate_preview()
    assert not off._realtime_preview
    assert not config.Settings()._realtime_preview


def test_only_direct_sequences_get_preview_batching_and_preferences_win(monkeypatch):
    from neo2.core.agent import batch

    s = config.Settings()
    s.activate_preview()
    monkeypatch.setattr(config, "_settings", s)
    sequence = "open the editor then click Drafts and type hello"
    with batch.commands(sequence, from_user=True):
        assert batch.enabled() and batch.effort_override() == "low"
        with batch.commands("work out the next move", from_user=True):
            assert not batch.enabled() and batch.effort_override() is None
        assert batch.enabled()
    assert not batch.enabled()
    with batch.commands(sequence, from_user=False):
        assert not batch.enabled() and batch.effort_override() is None
    s.batch_actions = False
    s.screen_effort = "medium"
    with batch.commands(sequence, from_user=True):
        assert not batch.enabled() and batch.effort_override() is None


@pytest.mark.parametrize("change", [{}, {"cloud_eyes": "off"}, {"eyes_brain": "gemini"}, {"backup_brains": ["local"]}])
def test_preview_vision_keeps_privacy_and_named_provider_order(monkeypatch, change):
    from neo2.core.providers import brain

    s = config.Settings(brain="cerebras", fast_brain="groq", groq_api_key="fake", cerebras_api_key="fake", **change)
    monkeypatch.setattr(config, "_settings", s)
    previous = brain("vision")
    s.activate_preview()
    now = brain("vision")
    if change:
        assert (now.names, now.lead) == (previous.names, previous.lead)
        assert not now.step_timeouts
    else:
        assert now.names[0] == previous.names[0]
        assert now.names.index("gemini_lite") < now.names.index("gemini")
        assert now.eyes == previous.eyes


@pytest.mark.asyncio
async def test_screen_timeout_cancels_first_call_then_uses_available_fallback():
    from neo2.core.providers import Chain, budget
    from neo2.core.providers.base import Message, Turn

    events = []

    async def slow(*args, **kwargs):
        try:
            await asyncio.sleep(2)
        finally:
            events.append("cancelled")

    async def fast(*args, **kwargs):
        events.append("answered")
        return Turn(text="ok")

    chain = Chain([NS(name="one", complete=slow), NS(name="two", complete=fast)])
    chain.step_timeouts = {"one": 0.01}
    with budget.seconds(1):
        result = await chain.complete([Message.user("test")])
    assert result.text == "ok" and events == ["cancelled", "answered"]


@pytest.mark.asyncio
async def test_late_local_decode_cannot_act_after_stop_or_next_turn(monkeypatch):
    heard = []
    decoder = preview.LocalCommands(lambda *r: heard.append(r), 350)
    decoder.model = object()
    monkeypatch.setattr(preview, "_decode", lambda *_: "open Notes")
    try:
        for _ in range(33):
            decoder.feed(bytes(640), 320)
        decoder.reset()
        await decoder.worker
        assert not heard
        for _ in range(12):
            decoder.feed(bytes(640), 320)
        for _ in range(18):
            decoder.feed(bytes(640), 0)
        await decoder.worker
        assert heard == [("open Notes", True)]
        assert not decoder.audio
        decoder.reset()
        for _ in range(33):
            decoder.feed(bytes(640), 320)
        decoder.stop_guessing()
        await decoder.worker
        assert len(heard) == 1
    finally:
        decoder.close()


def test_pause_is_adaptive_bounded_and_never_loses_words():
    decoder = preview.LocalCommands(lambda *_: None, 350)
    try:
        assert all(decoder.feed(bytes(640), 0) for _ in range(30))
        decoder.reset()
        decoder.dictating = preview.long_pause("Open Notes and type meeting at four")
        assert decoder.feed(bytes(640), 320)
        assert sum(not decoder.feed(bytes(640), 0) for _ in range(60)) in (17, 18)
        assert decoder.feed(b"\xff\x33" * 320, 0)
        assert decoder.feed(bytes(640), 320)
        assert decoder.skipped == 0
    finally:
        decoder.close()


def test_never_start_local_decoding_halfway_through_a_sentence():
    decoder = preview.LocalCommands(lambda *_: None, 350)
    try:
        decoder.feed(bytes(640), 320)
        decoder.model = object()
        for _ in range(60):
            decoder.feed(bytes(640), 320)
        assert decoder.finished and not decoder.audio and decoder.worker is None
        decoder.reset()
        assert not decoder.finished
    finally:
        decoder.close()


@pytest.mark.asyncio
async def test_local_pause_still_uses_partial_allowlist_and_claims_once(monkeypatch):
    from neo2.core.voice.live import LiveVoice

    load_all()
    actor = early.EarlyActor()
    monkeypatch.setattr(early, "_actor", actor)
    monkeypatch.setattr(actor, "listening", lambda *_: False)
    monkeypatch.setattr(events, "_bus", events.EventBus())
    calls = []

    async def fake(self, name, args, ctx):
        calls.append((name, args))
        return ToolOutput("done")

    monkeypatch.setattr(Registry, "invoke", fake)
    v = NS(_live=True, _listening=True, _mic_muted=lambda: False, _checkin_listening=False,
           _turn_open=False, _tool_tasks={}, _routine_claim=None)
    for words in ("type Hello", "click Send", "press return", "quit Notes", "email my boss", "open example.com"):
        LiveVoice._local_guess(v, words, True)
    await asyncio.sleep(.01)
    assert not calls
    LiveVoice._local_guess(v, "open Notes", True)
    await asyncio.sleep(.02)
    assert calls == [("open_app", {"target": "Notes"})]
    assert actor.claim(*calls[0]) == "done"
    assert actor.claim(*calls[0]) is None
    v._turn_open = True
    LiveVoice._local_guess(v, "open Calendar", True)
    await asyncio.sleep(.02)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sequential", [False, True])
async def test_independent_reads_overlap_and_results_stay_ordered(monkeypatch, sequential):
    from neo2.core.agent.session import Session

    load_all()
    config.settings().activate_preview()
    started, finished = [], []
    monkeypatch.setattr(events, "_bus", events.EventBus())
    monkeypatch.setattr(early, "_actor", early.EarlyActor())

    async def fake(self, name, args, ctx):
        started.append(name)
        await asyncio.sleep(.03 if name == "clock" else .001)
        finished.append(name)
        return ToolOutput(name)

    monkeypatch.setattr(Registry, "invoke", fake)
    text = "time then weather" if sequential else "time and weather"
    reply = await Session().command(text, [("clock", {}), ("weather", {})])
    assert started == ["clock", "weather"]
    assert finished == (started if sequential else started[::-1])
    assert reply.text.index("clock") < reply.text.index("weather")


@pytest.mark.asyncio
async def test_screen_observer_sleeps_at_idle_and_discards_on_focus_change(monkeypatch):
    aw = pytest.importorskip("neo2.core.tools.computer.awareness")
    active = aw.ActiveWindow()
    bus = events.EventBus()
    key = aw.Window(12, 101, 3, 0)
    front, reads = [key], []
    monkeypatch.setattr(aw, "_front", lambda: front[0])
    monkeypatch.setattr(aw, "_scan", lambda k, visual, _: reads.append((k, visual)) or ())
    active.start(bus)
    try:
        await asyncio.sleep(.03)
        assert not reads
        await bus.set_state(events.NeoState.LISTENING)
        for _ in range(100):
            if active.view:
                break
            await asyncio.sleep(.01)
        assert active.view.window == key and reads == [(key, False)]
        await bus.tool_start("ax_tree", {})
        assert active.visual
        front[0] = aw.Window(12, 101, 4, 0)
        await asyncio.to_thread(active.refresh, active.cancel)
        assert active.view.window == front[0]
        front[0] = None
        await asyncio.to_thread(active.refresh, active.cancel)
        assert active.view is None
        await bus.set_state(events.NeoState.IDLE)
        assert not active.running and not active.view
    finally:
        await active.close()
    assert not aw.enabled()


def test_hover_target_is_unique_and_rechecked_before_click(monkeypatch):
    aw = pytest.importorskip("neo2.core.tools.computer.awareness")
    from neo2.core.tools.computer import ax
    from neo2.core.tools.computer import input as inp

    load_all()
    btn = aw.Control("Save", "AXButton", (0, 0, 90, 25))
    k = aw.Window(120, 8, 3, 0)
    el = NS(ref=object())
    assert aw.View(k, (btn, btn), 0).at(25, 5) is None
    assert aw.View(k, (btn,), 0).at(25, 5) == btn
    assert aw.View(k, (btn, aw.Control("Save", "OCR", btn.box)), 0).at(25, 5) == btn
    assert aw.View(k, (btn, aw.Control("Delete", "OCR", btn.box)), 0).at(25, 5) is None
    monkeypatch.setattr(aw, "_current", NS(running=True, view=None, cancel=threading.Event()))
    assert fastpath.plan("click that") == [("click_text", {"label": aw.POINTED})]
    monkeypatch.setattr(aw, "_front", lambda: k)
    monkeypatch.setattr(aw, "_scan", lambda *a: (btn,))
    monkeypatch.setattr(inp, "mouse_position", lambda: (25, 5))
    monkeypatch.setattr(ax, "click_window_at", lambda *a: 8)
    monkeypatch.setattr(ax, "hit", lambda *a: NS(pid=120, sheet="", el=el.ref, label="Save", role="AXButton"))
    assert aw.pointed("click that") == (k, btn)
    assert aw.pointed("Hey Neo, click that.") == (k, btn)
    assert aw.still_pointed((k, btn), el)
    monkeypatch.setattr(inp, "mouse_position", lambda: (125, 5))
    assert not aw.still_pointed((k, btn), el)
    monkeypatch.setattr(inp, "mouse_position", lambda: (25, 5))
    monkeypatch.setattr(aw, "_front", lambda: aw.Window(120, 8, 4, 0))
    assert not aw.still_pointed((k, btn), el)


@pytest.mark.asyncio
async def test_navigation_after_launch_keeps_named_browser_and_requires_a_literal_address(monkeypatch):
    from neo2.core.agent.session import Session
    from neo2.core.voice.live import _command_steps

    load_all()
    config.settings().activate_preview()
    monkeypatch.setattr(events, "_bus", events.EventBus())
    monkeypatch.setattr(early, "_actor", early.EarlyActor())
    calls = []

    async def fake(self, name, args, ctx):
        calls.append((name, args))
        return ToolOutput("ok")

    monkeypatch.setattr(Registry, "invoke", fake)
    for bad in ("javascript:alert(1)", "https://name:pass@example.com", "example.com/?token=abc", "the first link"):
        assert not _command_steps(f"visit {bad}")
    text = "open Safari and go to example.com/docs"
    steps = _command_steps(text)
    assert steps == [("open_app", {"target": "Safari"}), ("open_url", {"url": "example.com/docs"})]
    await Session().command(text, steps)
    assert calls == [steps[0], ("open_url", {"browser": "Safari", "url": "example.com/docs"})]
