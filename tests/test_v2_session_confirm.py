"""Who asked, who answers: Hindi/Hinglish yes/no, cards adopted by the session (fast path and
re-staged by an approved call), `ToolOutput.say`, and the origin every tool call carries."""

from __future__ import annotations

import asyncio

import pytest

import neo2.core.agent.session as sess_mod
from neo2.core.agent import confirm
from neo2.core.agent.registry import RegisteredTool, ToolContext, ToolOutput, registry, voiced
from neo2.core.agent.session import Session, answer_of
from neo2.core.events import EventBus, NeoState, bus
from neo2.core.providers.base import ToolCall, Turn
from neo2.core.reflex.schema import Decision

_OBJ = {"type": "object", "properties": {}}


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    from neo2.core import config, events
    from neo2.core.tools import load_all

    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setenv("NEO_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(events, "_bus", EventBus())
    confirm.cancel("test")
    load_all()
    yield
    confirm.cancel("test")


def _reflex(intent="agent_task", *, screen=False):
    class R:
        async def decide(self, t):
            return Decision(intent, 0.95, False, 0.0, screen, float(screen), "laya+head", reply=False, reply_p=0.1)

    return R()


class Brain:
    name = "fake"
    supports_vision = False
    supports_tools = True

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    async def complete(self, messages, **kw):
        self.calls += 1
        return self.turns.pop(0)

    async def stream(self, messages, **kw):
        yield ""


def _add(monkeypatch, name, handler, **kw):
    monkeypatch.setitem(registry()._tools, name, RegisteredTool(name, "test tool", _OBJ, handler, **kw))


def _messenger(monkeypatch, log: list):
    """A send that can't reach the chat in the first app it was approved for and offers the
    other one on a new card — the shape of a real re-card. Each card is a pure function of its
    params, so the approved call rebuilds exactly the card the user saw."""

    def card(a):
        return (f"{a['why']}. " if a.get("why") else "") + f"send “{a['text']}” on {a['app']}"

    def zz_msg(a, c):
        log.append((a["app"], c.origin))
        p = confirm.gated("zz_msg", a, card(a))
        if isinstance(p, str):
            return p
        if a["app"] == "one":
            nxt = {**a, "app": "two", "why": "one couldn't open the chat"}
            return confirm.gated("zz_msg", nxt, card(nxt))
        return f"Sent on {a['app']}."

    _add(monkeypatch, "zz_msg", zz_msg, risk="destructive", quiet=True,
         fast_path=[(r"^zz message (?P<text>\w+)$", {"text": "<text>", "app": "one"})])


# ---- Hindi / Hinglish yes and no -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["haan", "haan ji", "ji haan", "haa ji", "ok ji", "theek hai", "thik hai", "kar do", "bhej do", "haan bhej do",
     "haan, kar do", "Haan Bhej Do!", "ok bhej do", "हाँ", "हां", "हाँ जी", "जी हाँ", "जी हां", "ठीक है", "भेज दो",
     "हाँ भेज दो", "हाँ, कर दो।", "yes", "okay do it"],
)
def test_hindi_and_hinglish_yes(text):
    assert answer_of(text) is True


@pytest.mark.parametrize(
    "text",
    ["haan, mat bhejo", "nahi", "nahin", "mat bhejo", "mat karo", "mat karna", "abhi mat", "mat", "Mat!", "ruko",
     "rehne do", "cancel karo", "haan ji ruko", "नहीं", "नही", "मत भेजो", "रुको", "रहने दो", "हाँ, मत भेजो", "नहीं।",
     "haan bhej do... nahi ruko", "kyun nahi, mat bhejo", "yes, actually no"],
)
def test_hindi_and_hinglish_no_wins_over_a_leading_yes(text):
    assert answer_of(text) is False


@pytest.mark.parametrize(
    "text",
    ["haan, text badal do", "मतलब क्या है", "format the disk", "haan but later",
     # "ji" alone is also "I'm listening" or, asked back, "pardon?"; "haa" alone is as often a sigh
     "ji", "Ji?", "जी", "haa", "Haa.",
     # "why not": agreeing, but no pure yes — and no retraction either
     "haan kyun nahi", "kyun nahi", "क्यों नहीं",
     # "mat" is also English
     "buy a yoga mat", "add a yoga mat to my shopping list", "matlab"],
)
def test_neither_yes_nor_no_is_a_new_request(text):
    assert answer_of(text) is None


# ---- the session adopts the cards it has to answer ---------------------------------------------


def test_a_fast_path_card_is_the_sessions_and_its_answer_runs_it_without_a_model(monkeypatch):
    log: list = []
    _messenger(monkeypatch, log)
    brain = Brain([])
    monkeypatch.setattr(sess_mod, "brain", lambda purpose="agent": brain)

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        r = await s.handle("zz message hello", from_user=True)
        p = confirm.peek()
        assert r.route == "quick" and not r.silent and "send “hello” on one" in r.text
        assert (s._pending_action, s._pending_origin) == (p.action_id, "direct")
        assert bus()._jobs.get(r.job) == NeoState.CONFIRMING  # the orb keeps asking
        # The approved call can't reach the chat and offers the other app: a new card, adopted.
        r = await s.handle("haan bhej do", from_user=True)
        p2 = confirm.peek()
        assert r.route == "confirm" and r.text.startswith(confirm.NEEDS_CONFIRM) and "on two" in r.text
        assert p2 is not None and p2.action_id != p.action_id
        assert (s._pending_action, s._pending_origin) == (p2.action_id, "direct")
        r = await s.handle("yes", from_user=True)
        assert r.route == "confirm" and r.text == "Sent on two." and r.silent  # done as approved
        assert confirm.peek() is None and s._pending_action == ""

    asyncio.run(go())
    assert log == [("one", "user"), ("one", "approval"), ("two", "approval")]
    assert brain.calls == 0  # nothing went to a model


@pytest.mark.parametrize("screen", [True, False])
def test_preview_live_approval_keeps_original_provider_role(monkeypatch, screen):
    """A Live goal can use the regular screen agent without a pinned-window planner."""
    from neo2.core.config import settings

    settings().activate_preview()
    calls, log = [], []
    _messenger(monkeypatch, log)
    model = Brain([Turn(tool_calls=[ToolCall("a", "zz_msg", {"text": "hi", "app": "one"})]),
                   Turn(text="Done.")])

    def select(purpose="agent"):
        calls.append(purpose)
        return model

    monkeypatch.setattr(sess_mod, "brain", select)
    monkeypatch.setattr(sess_mod.prefetch, "start", lambda *a, **kw: None)

    async def go():
        session = Session(reflex=_reflex(screen=screen))
        reply = await session.handle("tell zz hi", origin="live")
        assert reply.route == "confirm"
        assert (await session.answer(True, text="yes")).route == "confirm"
        assert (await session.answer(True, text="yes")).text == "Done."
        assert log == [("one", "agent"), ("one", "approval"), ("two", "approval")]

    asyncio.run(go())
    assert calls == ["vision" if screen else "agent"] * 2


def test_a_card_restaged_for_an_agent_stays_the_agents(monkeypatch):
    log: list = []
    _messenger(monkeypatch, log)
    brain = Brain([
        Turn(tool_calls=[ToolCall("1", "zz_msg", {"text": "hello", "app": "one"})]),
        Turn(text="Sent it on two."),
    ])
    monkeypatch.setattr(sess_mod, "brain", lambda purpose="agent": brain)

    async def go():
        s = Session(reflex=_reflex())
        r = await s.handle("tell zz hello", from_user=True)
        assert r.route == "confirm" and s._pending_origin == "agent"
        said: list = []
        bus().subscribe(lambda e: said.append(e.data["text"]) if e.type == "transcript" else None)
        r = await s.handle("haan", from_user=True)
        # Worded as the agent asks every question: the card's words, no NEEDS_CONFIRM marker.
        q = f"{confirm.peek().summary} — Should I go ahead?"
        assert r.route == "confirm" and r.text == q and "on two" in q and said[-1] == q
        assert s._pending_origin == "agent"
        assert brain.calls == 1  # no follow-up yet: the user hasn't answered the new card
        r = await s.handle("yes", from_user=True)
        assert r.route == "agent" and r.text == "Sent it on two."  # the agent finishes the job

    asyncio.run(go())
    assert log == [("one", "agent"), ("one", "approval"), ("two", "approval")]
    assert brain.calls == 2


def test_something_staged_after_a_fast_path_card_is_never_approved_by_its_yes(monkeypatch):
    log: list = []
    _messenger(monkeypatch, log)

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        await s.handle("zz message hello", from_user=True)
        confirm.stage("trash", {"path": "~/x"}, "move x to the Trash")  # not what the user heard
        return await s.handle("yes", from_user=True)

    r = asyncio.run(go())
    assert "didn't do anything" in r.text and confirm.peek() is None
    assert log == [("one", "user")]


@pytest.mark.parametrize("then", ["asks", "recards"])
def test_the_approved_call_never_adopts_a_card_another_job_staged(monkeypatch, then):
    """While the approved call runs, another job stages its own card. The approved call then
    asks the user something (no card) or re-cards — and the other job's card replaces that too.
    Neither makes the other job's card this session's question."""
    other: list = []

    def zz_send(a, c):
        p = confirm.gated("zz_send", a, "send hi")
        if isinstance(p, str):
            return p
        nxt = confirm.gated("zz_send", {**a, "app": "two"}, "send hi on two") if then == "recards" else None
        confirm.stage("zz_other", {"x": 1}, "another job's action")
        other.append(confirm.peek().action_id)
        return nxt or confirm.ask_user("Which Priya: Priya Sharma or Priya Rao?")

    _add(monkeypatch, "zz_send", zz_send, risk="destructive", fast_path=[(r"^zz send$", {})])

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        await s.handle("zz send", from_user=True)
        r = await s.handle("yes", from_user=True)
        return s, r

    s, r = asyncio.run(go())
    assert s._pending_action == "" and confirm.peek().action_id == other[0]  # still that job's own
    assert bus()._jobs.get(r.job) != NeoState.CONFIRMING


def test_a_fast_path_adopts_only_the_card_its_own_step_staged(monkeypatch):
    """A card another job stages while the step's result is reported was never this request's."""
    _add(monkeypatch, "zz_do", lambda a, c: confirm.gated("zz_do", a, "do the thing"), risk="destructive",
         fast_path=[(r"^zz do$", {})])
    b = bus()
    tool_end = b.tool_end

    async def another_job_asks_meanwhile(*a, **k):
        await tool_end(*a, **k)
        confirm.stage("zz_other", {"x": 1}, "another job's action")

    monkeypatch.setattr(b, "tool_end", another_job_asks_meanwhile)

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        return s, await s.handle("zz do", from_user=True)

    s, r = asyncio.run(go())
    assert "do the thing" in r.text and s._pending_action == "" and confirm.peek().tool == "zz_other"
    assert bus()._jobs.get(r.job) != NeoState.CONFIRMING


def test_a_card_nobody_answers_lapses_for_fast_paths_too(monkeypatch):
    log: list = []
    _messenger(monkeypatch, log)
    monkeypatch.setattr(confirm, "_TTL_S", 0.05)

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        await s.handle("zz message hello", from_user=True)
        await asyncio.sleep(0.15)
        return s

    s = asyncio.run(go())
    assert confirm.peek() is None and s._pending_action == ""


# ---- ToolOutput.say ---------------------------------------------------------------------------


def test_voiced_rules():
    assert not voiced(ToolOutput("Opened Notes"), quiet=True)
    assert voiced(ToolOutput("Set for 5 PM.", say=True), quiet=True)  # a guessed time is said
    assert not voiced(ToolOutput("Saved.", say=False), quiet=False)  # a habitual success isn't
    assert voiced(ToolOutput("Error: no", ok=False, say=False), quiet=True)  # failures always are
    assert voiced(ToolOutput("NEEDS_CONFIRM: send it — Should I go ahead?", say=False), quiet=True)
    assert voiced(ToolOutput("It's noon."), quiet=False)


@pytest.mark.parametrize(
    "quiet, out, silent",
    [
        (True, ToolOutput("Saved in Notes.", say=True), False),
        (True, ToolOutput("Saved."), True),
        (False, ToolOutput("Saved.", say=False), True),
        (True, ToolOutput(confirm.ask_user("which Priya?"), halt=True, say=False), False),
    ],
)
def test_the_quick_route_honours_say(monkeypatch, quiet, out, silent):
    _add(monkeypatch, "zz_say", lambda a, c: out, quiet=quiet, fast_path=[(r"^zz say$", {})])
    r = asyncio.run(Session(reflex=_reflex("quick_action")).handle("zz say"))
    assert r.route == "quick" and r.silent is silent


def test_an_approved_direct_card_speaks_when_the_tool_says_so(monkeypatch):
    def zz(a, c):
        p = confirm.gated("zz_first", a, "do the first thing")
        return p if isinstance(p, str) else ToolOutput("Done, in an app you haven't used before.", say=True)

    _add(monkeypatch, "zz_first", zz, quiet=True, fast_path=[(r"^zz first$", {})])

    async def go():
        s = Session(reflex=_reflex("quick_action"))
        await s.handle("zz first", from_user=True)
        return await s.handle("yes", from_user=True)

    r = asyncio.run(go())
    assert r.route == "confirm" and not r.silent and "haven't used" in r.text


# ---- origin ------------------------------------------------------------------------------------


def _recorder(monkeypatch, seen: list, **kw):
    def zz_rec(a, c):
        seen.append(c.origin)
        return "recorded"

    _add(monkeypatch, "zz_rec", zz_rec, fast_path=[(r"^zz record$", {})], **kw)


def test_origin_of_a_fast_path_and_of_a_model_call(monkeypatch):
    seen: list = []
    _recorder(monkeypatch, seen)
    asyncio.run(Session(reflex=_reflex("quick_action")).handle("zz record", from_user=True))
    asyncio.run(Session(reflex=_reflex("quick_action")).command("zz record", [("zz_rec", {})]))
    # Words Gemini Live hands over: the user's own, or (by default) the goal its model wrote.
    asyncio.run(Session(reflex=_reflex("quick_action")).handle("zz record", origin="user"))
    asyncio.run(Session(reflex=_reflex("quick_action")).handle("zz record"))
    brain = Brain([Turn(tool_calls=[ToolCall("1", "zz_rec", {})]), Turn(text="ok"), Turn(text="ok")])
    monkeypatch.setattr(sess_mod, "brain", lambda purpose="agent": brain)
    asyncio.run(Session(reflex=_reflex()).handle("please record something for me zz"))
    assert seen == ["user", "user", "user", "live", "agent"]


def test_a_model_call_is_agent_origin_whoever_started_the_run():
    from neo2.core.agent.loop import run_agent

    seen: list = []
    reg = type(registry())()

    def page(a, c):
        seen.append(c.origin)
        return "some page text"

    reg.register(RegisteredTool("zz_page", "t", _OBJ, page, untrusted=True))
    ctx = ToolContext(user_text="x", origin="user")
    brain = Brain([Turn(tool_calls=[ToolCall("1", "zz_page", {})]), Turn(text="done")])
    asyncio.run(run_agent("x", provider=brain, system="", ctx=ctx, reg=reg, ev=EventBus()))
    assert seen == ["agent"]
    assert ctx.taint == ["zz_page"]  # still the caller's taint list: what the run read counts


def _live_voice(session=None):
    """A Gemini Live voice with no connection: tool responses land in `sent`."""
    import threading
    from types import SimpleNamespace

    import neo2.core.voice.live as live_mod

    sent: list = []

    class FakeLive:
        async def send_tool_response(self, function_responses):
            sent.extend(function_responses)

    v = live_mod.LiveVoice.__new__(live_mod.LiveVoice)
    v._agent_session, v._tool_tasks, v._goals, v._server_cancelled = session, {}, {}, set()
    v._live, v._ui_lock, v._call_labels, v._taint, v._dialog = FakeLive(), asyncio.Lock(), {}, [], []
    v._utt_started, v._last_answer, v._lookups, v._seen_calls, v._recent_idem = 0.0, (0.0, ""), {}, {}, {}
    v._speaking, v.spk = False, SimpleNamespace(playing=threading.Event())
    v._result_pending = v._result_speech = v._turn_open = False
    v._asked = v._voiced_action = None
    return v, sent


def test_live_calls_are_live_origin_and_honour_say(monkeypatch):
    from types import SimpleNamespace

    import neo2.core.voice.live as live_mod

    seen: list = []

    def zz(a, c):
        seen.append(c.origin)
        return ToolOutput("Set for 5 PM.", say=True)

    _add(monkeypatch, "zz_live", zz, quiet=True)
    v, sent = _live_voice()
    asyncio.run(v._run_tool(v._live, SimpleNamespace(id="c1", name="zz_live", args={}), ""))
    assert seen == ["live"]
    # A quiet action goes back SILENT; this one asked to be heard.
    assert sent and sent[0].scheduling == live_mod.gt.FunctionResponseScheduling.WHEN_IDLE


@pytest.mark.parametrize("asked, origin", [("zz record", "user"), ("", "live")])
def test_live_hands_over_the_users_words_or_its_models_goal(monkeypatch, asked, origin):
    """agent_task runs the user's own words when fast paths cover them, else the model's goal:
    the fast path that goal matches was chosen by Live's model, not by the user."""
    from types import SimpleNamespace

    seen: list = []
    _recorder(monkeypatch, seen)
    v, _ = _live_voice(Session(reflex=_reflex("quick_action")))
    asyncio.run(v._run_tool(v._live, SimpleNamespace(id="c1", name="agent_task", args={"goal": "zz record"}), asked))
    assert seen == [origin]


def test_the_early_actor_runs_the_users_words(monkeypatch):
    from neo2.core.agent.early import EarlyActor

    seen: list = []
    _recorder(monkeypatch, seen)
    asyncio.run(EarlyActor()._run("zz_rec", {}, 0))
    assert seen == ["user"]
