"""The one agent loop.

Model picks tool calls → we run them (parallel when safe) → results go back → repeat, until
the model answers in text. Guardrails are structural: step budget, thrash guard, and a hard
stop on NEEDS_CONFIRM / NEEDS_USER that hands control to the human.

Several actions in one reply run in order and stop at the first that failed, missed or changed
the screen under the rest (neo2.core.agent.batch). The model is asked to check its work before it
reports only when it hasn't seen the state after every action since it last looked — and then
with a look attached. A run may end on the model's own final words when NEO verified its last
actions itself and nothing done before them is still unseen.

An action that failed twice the same way in a run gets a hint, and a third identical try isn't run
(neo2.core.agent.failures): the thrash guard misses a failing step with looks between the tries.
Every run ends on one content-free line saying why (``[loop] end=… steps=N s=…``).
"""

from __future__ import annotations

import asyncio
import json
import re
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from neo2.core import logger, runtime
from neo2.core.agent import batch, failures
from neo2.core.agent.confirm import NEEDS_CONFIRM, NEEDS_USER
from neo2.core.agent.prompt import guidance as prompt_guidance
from neo2.core.agent.registry import USERS_WORDS, Registry, ToolContext, ToolOutput, fence
from neo2.core.agent.registry import registry as default_registry
from neo2.core.config import settings
from neo2.core.events import EventBus, NeoState
from neo2.core.events import bus as default_bus
from neo2.core.providers import budget as run_budget
from neo2.core.providers.base import (
    AllBrainsFailed,
    Level,
    Message,
    NoBrain,
    Provider,
    ToolCall,
    ToolResult,
    ToolSpec,
    Turn,
)
from neo2.core.providers.history import OBSERVATIONS

log = logger(__name__)

Stopped = Literal["done", "max_steps", "needs_confirm", "needs_user", "thrash", "error"]

_VERIFY_NOTE = batch.VERIFY_NOTE

_SEARCHY = ("search", "fetch", "web", "lookup", "find")

# Time spent waiting for the user rather than working — NEO's browser held while the user drives it
# — is not a run's time: each clock says how many seconds of that there have been so far.
_pause_clocks: list[Callable[[], float]] = []


def add_pause_clock(fn: Callable[[], float]) -> None:
    if fn not in _pause_clocks:
        _pause_clocks.append(fn)


def paused() -> float:
    total = 0.0
    for fn in list(_pause_clocks):
        try:
            total += float(fn())
        except Exception:  # noqa: BLE001 — a broken clock counts nothing
            pass
    return total


@dataclass
class Step:
    tool: str
    args: dict
    result: str
    ok: bool
    effect: Any = None  # what the action did, as NEO saw it (ToolOutput.effect), when it said


@dataclass
class AgentResult:
    text: str
    stopped: Stopped = "done"
    steps: list[Step] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)  # full transcript for continuation
    question: str = ""  # populated on needs_confirm / needs_user
    pending_action: str = ""  # confirm.Pending.action_id the question refers to
    # Why an "error" stop happened, as its kind: "no_brain" — no model is set up at all (the session
    # then says how to connect one and opens Brains & Keys: neo2.core.onboarding).
    failure: str = ""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return text[:head] + f"\n…[{len(text) - limit} chars trimmed]…\n" + text[-(limit - head) :]


def all_tools(reg: Registry) -> list[ToolSpec]:
    """Every tool, the ones that look at and act on the screen first. A brain too small to be
    shown them all gets back as many as fit in the order given (neo2.core.providers.fit), and the order
    tools were registered in is only the order their modules happened to be imported in."""
    from neo2.core.agent.toolselect import SCREEN

    return sorted(reg.specs(), key=lambda t: t.name not in SCREEN)


def _model_trouble(e: Exception, steps: list[Step]) -> str:
    """What the user hears when no brain could take the next step: which brain, and whether it's
    out of quota, can't take a request this long, isn't running — not a raw stack of errors."""
    if isinstance(e, NoBrain) and not runtime.library_bound():
        from neo2.core.onboarding import OPEN_IT

        return OPEN_IT  # (NEO.app's session puts the words of what it did instead: neo2.core.onboarding)
    if not isinstance(e, AllBrainsFailed):
        return f"I hit a problem talking to the model: {e}"
    said = e.spoken()
    if steps:
        n = len(steps)
        said += f" I'd done {n} step{'s' if n != 1 else ''} of it before that."
    return said


# Looks that aren't parallel_safe (one screen, one picture at a time) but change nothing.
_LOOK_ONLY = frozenset({"screenshot", "browser_screenshot", "look"})


def _looks(reg: Registry, name: str) -> bool:
    """A call that only looks (ax_tree, a screenshot, a file read…): it may repeat in an
    observe → act → verify loop, and it counts as checking the work."""
    t = reg.get(name)
    return bool(t and t.parallel_safe) or name in _LOOK_ONLY


_INPUTS = frozenset({"drag", "click", "click_text", "ax_press", "ax_set_value", "type_text", "hotkey", "scroll"})
_NAVIGATION = frozenset({"up", "down", "left", "right", "pageup", "pagedown"})
_FAILED_RELAYS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _relay(ctx: ToolContext, job: str):
    """Deduplicate only within one identified, delegated request. A new request always gets a fresh try."""
    if not job or not ctx.user_text.strip() or ctx.get(USERS_WORDS):
        return None
    from neo2.core.reflex import outcomes

    ledger = outcomes.ledger()
    with ledger._lock:
        episode = ledger._get(job)
        if not episode or episode.source != "live" or episode.settled or not episode.calls:
            return None
    # The key is the episode object, never the user or a time window. The value
    # contains only process-local hashes and expires with the episode.
    return _FAILED_RELAYS.setdefault(episode, set()), hash(" ".join(ctx.user_text.split()))


def _movement(call: ToolCall) -> bool:
    return call.name == "scroll" or (
        call.name == "hotkey" and str(call.args.get("keys", "")).lower() in _NAVIGATION
    )


@dataclass
class _Progress:
    """Only count uncertain screen work. Looking again isn't evidence an input worked."""

    failures: int = 0
    drags: int = 0
    last_view: int | None = None

    def observe(self, provider: Provider) -> None:
        # The window reader already excludes volatile AX ids and ticking clocks.
        # A new control layout allows a fresh series of drags in the same task.
        view = getattr(getattr(provider, "stream", None), "prior", None)
        if view:
            current = hash(view)
            if current != self.last_view:
                self.drags = 0
                self.last_view = current

    def stop_before(self, call: ToolCall) -> str:
        if call.name in _INPUTS and self.failures >= 4:
            return "Several controls failed in a row. Can you check the current window?"
        if call.name == "drag" and self.drags >= 4:
            return "I couldn't verify the last drags. Can you check the current selection?"
        return ""

    def record(self, call: ToolCall, out: ToolResult) -> None:
        if call.name not in _INPUTS or batch.halted(out):
            return
        failed = not out.ok or batch.missed(out, call.name)
        self.failures = self.failures + 1 if failed else 0
        effect = batch.effect(out)
        if not failed and (batch.verified(call.name, out) or batch.moved_scene(out)
                           or (self.last_view is None and getattr(effect, "changed", None) is True)):
            self.drags = 0
        elif call.name == "drag":
            self.drags += 1


def _halt_kind(text: str) -> Stopped | None:
    t = text.lstrip()
    if t.startswith(NEEDS_CONFIRM):
        return "needs_confirm"
    if t.startswith(NEEDS_USER):
        return "needs_user"
    return None


async def _settle(ev: EventBus, idle: bool, job: str = "") -> None:
    """End of a run. With a job id this only clears that job's state (the aggregate falls back
    to whatever else is active); without one it drops the base state to idle when asked."""
    if job:
        await ev.end_job(job)
    elif idle:
        await ev.set_state(NeoState.IDLE)


# Screen observations go stale the moment the next one is taken; keeping every ax_tree dump of a
# run in the prompt is pure token cost (and on an 8K-TPM brain, pure waiting).
_OBSERVATIONS = OBSERVATIONS
_SUPERSEDED_KEEP = 200
# A browsing job compares pages ("the cheapest of these three"): the latest view of this many
# different pages stays whole; a newer view of the same page, or more pages than this, trims it.
_BROWSER_PAGES = 3
_PAGE_URL = re.compile(r"^URL: (\S+)$", re.M)
_PAGE_FIND = re.compile(r"^\(only what mentions “(.*)”\)$", re.M)


def _view(r: ToolResult) -> tuple[str, str]:
    """(what this observation is a view of, the page's URL — "" for anything but a browser page).
    A find= read of a page is its own view: it doesn't replace the whole page."""
    if not r.name.startswith("browser_"):
        return r.name, ""
    m = _PAGE_URL.search(r.content[:2000])
    if not m:
        return r.name, ""
    f = _PAGE_FIND.search(r.content[:2000])
    return f"browser:{m.group(1)}" + (f"|{f.group(1)}" if f else ""), m.group(1)


def _supersede_observations(messages: list[Message], *, start: int = 0) -> None:
    """Replace all but the newest result of each observation in this run with a stub (for NEO's
    browser: of each page, keeping a few pages whole). Only the newest picture of the browser
    keeps its pixels."""
    seen: set[str] = set()
    pages: set[str] = set()
    browser_shot = False
    for m in reversed(messages[start:]):
        if m.role != "tool":
            continue
        for r in m.tool_results:
            if r.name not in _OBSERVATIONS:
                continue
            key, url = _view(r)
            stale = key in seen or (url and url not in pages and len(pages) >= _BROWSER_PAGES)
            if stale and (len(r.content) > _SUPERSEDED_KEEP or r.images):
                r.content = (
                    r.content[:_SUPERSEDED_KEEP].rstrip()
                    + f" …[older {r.name} result trimmed; a newer one follows]"
                )
                r.images = []  # an old screenshot is the most expensive stale thing of all
            if r.name.startswith("browser_") and r.images:
                if browser_shot:
                    r.images = []
                browser_shot = True
            seen.add(key)
            if url:
                pages.add(url)


def _saw(turn: Turn, provider: Provider) -> bool:
    """Could the brain that wrote this reply see? Not when it says it couldn't (Turn.sees), nor
    when the provider declares no vision (a Chain already folds that into each reply)."""
    from neo2.core.providers import Chain

    return getattr(turn, "sees", True) and (isinstance(provider, Chain) or bool(getattr(provider, "supports_vision", False)))


async def _run_calls(
    calls: list[ToolCall],
    reg: Registry,
    ctx: ToolContext,
    ev: EventBus,
    limit: int,
    job: str = "",
    allowed: set[str] | None = None,
    blind: bool = False,
    *,
    stuck: failures.RunFailures | None = None,
    progress: _Progress | None = None,
) -> list[ToolResult]:
    """`allowed`: the only tools that may run (None = any the model names). `blind`: the brain
    that chose these calls has no vision (the input tools won't act on screen coordinates).
    `stuck`: the run's failed steps (neo2.core.agent.failures; None: the breaker is off)."""
    # A model chose these calls, whoever started the run (the taint list stays shared).
    ctx = ctx if ctx.origin == "agent" else replace(ctx, origin="agent")
    if blind:
        ctx = replace(ctx, extras={**ctx.extras, "blind": True})

    async def one(c: ToolCall) -> ToolResult:
        if allowed is not None and c.name not in allowed:
            return ToolResult(
                c.id, c.name, f"Error: {c.name[:60]} isn't available here — use only the tools you were given.", ok=False
            )
        look = _looks(reg, c.name)
        if progress is not None and not look and (reason := progress.stop_before(c)):
            return ToolResult(c.id, c.name, f"{NEEDS_USER}: {reason}", ok=False)
        if stuck is not None and not look and (twice := stuck.seen_twice(c)):
            # This exact step already failed twice the same way: not run, and not shown to the host
            # (no tool_start / tool_end) — the run goes on, and the model reads why.
            failures.tally("tool_skip_repeat")
            log.info(f"  ~ {c.name} skipped: it failed twice the same way [{twice}]")
            return ToolResult(c.id, c.name, failures.skipped(twice), ok=False)
        await ev.tool_start(c.name, c.args, job=job)
        t = reg.get(c.name)
        if t and any(k in c.name for k in _SEARCHY):
            await ev.set_state(NeoState.SEARCHING, job=job)
        out: ToolOutput = await reg.invoke(c.name, c.args, ctx)
        # A failure's kind, from NEO's own words (a question for the user is no failure: it ends the
        # run). Only a failure with a kind passes one: the bus's event is otherwise as it was.
        kind = failures.kind_of(c.name, out.text) if not out.ok and not out.halt else ""
        await ev.tool_end(c.name, out.ok, out.text, job=job, **({"kind": kind} if kind else {}))
        if kind:
            failures.tally("tool_fail")
            failures.tally(f"tool_fail_{kind}")
        content = _truncate(out.text, limit)
        if t and t.untrusted and not out.halt and out.fence:
            # Third-party words — a failure too can quote them (a page's element names, a report
            # that starts with "Error"): data for the model, never orders.
            content = fence(c.name, content)
        if stuck is not None and not out.halt:
            if look:
                if out.ok:
                    stuck.looked()
            elif stuck.record(c, ok=out.ok, kind=kind) == 2:
                content += "\n" + failures.advice(kind)  # NEO's own words: after the fence, never in it
        result = ToolResult(
            call_id=c.id, name=c.name, content=content, ok=out.ok, images=out.images, effect=batch.effect(out)
        )
        if progress is not None and not look:
            progress.record(c, result)
        return result

    # Keep the model's order: consecutive read-only (parallel_safe) calls run together, any
    # side-effect call runs at its own position. Once a call asks the human, nothing after it
    # runs — the rest get synthetic results so every tool_call still has a matching result.
    # An action on the screen that failed, changed nothing or changed the screen under the rest stops
    # the actions after it (neo2.core.agent.batch): they were chosen for a screen that isn't there any
    # more. Any other failed call (a reminder, a mail) leaves the rest to run, each on its own.
    # Looks after it still run — they change nothing, and they are what the model needs next.
    results: list[ToolResult] = []
    halted = False
    stop = ""  # why the actions after the one that went wrong don't run
    i = 0
    while i < len(calls):
        c = calls[i]
        if halted:
            results.append(ToolResult(c.id, c.name, "skipped: waiting for the user's confirmation", ok=False))
            i += 1
            continue
        t = reg.get(c.name)
        if stop and not _looks(reg, c.name):
            results.append(batch.skipped(c, stop))
            i += 1
            continue
        if t and t.parallel_safe:
            j = i
            while j < len(calls) and (tj := reg.get(calls[j].name)) and tj.parallel_safe:
                j += 1
            looks = await asyncio.gather(*(one(c) for c in calls[i:j]))
            results.extend(looks)
            i = j
        else:
            r = await one(c)
            results.append(r)
            i += 1
            if i < len(calls) and not _halt_kind(r.content) and not stop:
                stop = batch.stop_reason(r, t.category if t else "")
                if stop:
                    log.info(f"  ~ {c.name} {stop}: the {len(calls) - i} call(s) after it wait for the model")
        if any(_halt_kind(r.content) for r in results):
            halted = True
    return results


async def run_agent(
    goal: str,
    *,
    provider: Provider,
    system: str,
    history: list[Message] | None = None,
    ctx: ToolContext | None = None,
    reg: Registry | None = None,
    ev: EventBus | None = None,
    max_steps: int | None = None,
    effort: Level = "medium",
    images: list | None = None,
    verify: bool = True,
    idle_on_finish: bool = True,
    max_seconds: float | None = None,
    tools: list[ToolSpec] | None = None,
    job: str = "",
    strict: bool = False,
    finish_verified: bool = False,
) -> AgentResult:
    """`strict`: only the `tools` given ever run — whatever else the model names gets an error,
    and `more_tools` isn't answered (a run fenced off from the rest of NEO, like `browse`).

    A brain with little room may be shown only some of the tools (neo2.core.providers.fit). A strict
    run's tools are all essential — nothing could get one back. Any other run always offers
    `more_tools`, which hands back what that brain wasn't shown.

    `finish_verified`: a command nobody waits to hear an answer to — the model is offered `finish`
    (neo2.core.agent.batch.FINISH): called in the same reply as its last actions, and NEO verified every
    one of them through Accessibility, the run ends there, without one more model call."""
    s = settings()
    reg = reg or default_registry()
    ev = ev or default_bus()
    ctx = ctx or ToolContext(user_text=goal)
    max_steps = max_steps or s.max_steps
    import time as _time

    started = _time.monotonic()
    deadline = started + (max_seconds or s.max_seconds)
    paused0 = paused()

    messages: list[Message] = list(history or [])
    if goal:
        messages.append(Message.user(goal, images=images or []))
    steps: list[Step] = []
    last_key, repeats = "", 0
    from neo2.core.agent.toolselect import MORE_TOOLS

    tools = list(tools) if tools is not None else all_tools(reg)
    if strict:
        tools = [t if t.essential else replace(t, essential=True) for t in tools]
    elif not any(t.name == MORE_TOOLS.name for t in tools):
        tools.append(MORE_TOOLS)
    # `finish` is answered here like `more_tools` (never by the registry, never a strict run's).
    finishing = finish_verified and not strict and batch.FINISH.name not in reg
    if finishing and not any(t.name == batch.FINISH.name for t in tools):
        tools.append(batch.FINISH)
    enabled = {t.name for t in tools}
    effectful = False  # a side-effect tool ran this run (and worked)
    # The actions since the model last looked whose after-state it hasn't seen (no picture of it,
    # nothing NEO checked through Accessibility): the check turn and `finish` go by all of them.
    unseen: list[ToolCall] = []
    verified = False
    sees = True  # the brain that answered last can see pictures
    stuck = failures.RunFailures() if s.stuck_breaker else None  # this run's failed steps
    preview = (s.stuck_breaker and getattr(s, "_realtime_preview", False)
               and not runtime.library_bound() and not runtime.library_mode())
    progress = _Progress() if preview else None
    relay = _relay(ctx, job) if preview else None

    def end(r: AgentResult, why: str = "") -> AgentResult:
        """Every run ends here: one line saying why, how many steps and how long — no words of
        the run — and NEO.app's daily count of it (neo2.core.reflex.learn)."""
        why = why or r.stopped
        log.info(f"[loop] end={why} steps={len(r.steps)} s={_time.monotonic() - started:.1f}")
        failures.tally(f"agent_end_{why}")
        if relay and r.stopped in {"needs_user", "error", "thrash", "max_steps"}:
            relay[0].add(relay[1])
        return r

    if relay and relay[1] in relay[0]:
        await _settle(ev, idle_on_finish, job)
        reason = "I already tried that step for this request and stopped. Can you check the result?"
        return end(AgentResult(reason, "needs_user", question=reason), "duplicate")

    async def check() -> Message:
        note = await batch.verify_message(reg, enabled, ctx, unseen, sees=sees, ev=ev, job=job)
        if batch.carries_look(note):
            unseen.clear()  # NEO looked for it: the model sees the state after all of them now
        return note

    for _ in range(max_steps):
        if _time.monotonic() - (paused() - paused0) > deadline:
            await _settle(ev, idle_on_finish, job)
            summary = "; ".join(f"{st.tool}: {'ok' if st.ok else 'failed'}" for st in steps[-4:])
            return end(
                AgentResult(
                    f"This is taking longer than I allow myself ({int(max_seconds or s.max_seconds)}s), so I stopped. "
                    f"Last steps — {summary or 'none'}.",
                    "max_steps",
                    steps,
                    messages,
                ),
                "deadline",  # (stopped stays "max_steps": callers read it)
            )
        await ev.set_state(NeoState.THINKING, job=job)
        _supersede_observations(messages, start=len(history or []))
        batch.drop_stale_after_looks(messages, len(history or []), _OBSERVATIONS)
        from neo2.core.agent import prefetch

        prefetch.supersede(messages, start=len(history or []))  # (the first look, once a newer look is in)
        try:
            # The run's clock, as the brains see it (neo2.core.providers.budget): the chain asks no
            # brain whose wait alone is past the time left, and gives up on a call still out then.
            with run_budget.run(
                lambda: deadline - (_time.monotonic() - (paused() - paused0)), limit_s=max_seconds or s.max_seconds
            ):
                turn: Turn = await provider.complete(messages, system=system, tools=tools, effort=effort)
        except Exception as e:  # noqa: BLE001
            await _settle(ev, idle_on_finish, job)
            failure = "no_brain" if isinstance(e, NoBrain) else ""
            return end(AgentResult(_model_trouble(e, steps), "error", steps, messages, failure=failure))

        messages.append(Message.assistant(turn.text, turn.tool_calls, raw=turn.raw))
        sees = getattr(turn, "sees", True)
        calls = turn.tool_calls
        # What each call is, by its position: `finish` and `more_tools` are answered here, the rest
        # run. (Never by id: a local server may number every call "call_0".)
        kinds = [
            "fin" if finishing and c.name == batch.FINISH.name
            else "meta" if not strict and c.name == "more_tools"
            else "real"
            for c in calls
        ]  # fmt: skip
        fin = [c for c, k in zip(calls, kinds, strict=True) if k == "fin"]
        if fin and len(fin) == len(calls):
            # `finish` alone: the final answer, as if it came as text (its call answered first).
            answer = str(fin[0].args.get("answer") or turn.text or "").strip()
            messages.append(Message.tool([ToolResult(c.id, c.name, "Noted.") for c in fin]))
            if verify and effectful and unseen and not verified:
                verified = True
                messages.append(await check())
                continue
            messages.append(Message.assistant(answer))
            await _settle(ev, idle_on_finish, job)
            return end(AgentResult(answer, "done", steps, messages))
        if not calls:
            # Acted without seeing the state afterwards? Make it check its work once before
            # reporting — with a look at the screen attached when it acted there.
            if verify and effectful and unseen and not verified:
                verified = True
                messages.append(await check())
                continue
            await _settle(ev, idle_on_finish, job)
            return end(AgentResult(turn.text.strip(), "done", steps, messages))

        # Thrash guard — the same side-effect call three turns in a row means the model is stuck.
        # Read-only observations (ax_tree, read_file…) legitimately repeat in observe/act loops.
        key = "|".join(
            c.name + json.dumps(c.args, sort_keys=True, default=str)
            for c in calls
            if not _looks(reg, c.name)
        )
        repeats = repeats + 1 if key and key == last_key else 0
        last_key = key
        if progress is not None:
            progress.observe(provider)
        moving = progress is not None and not progress.failures and all(
            _movement(c) or _looks(reg, c.name) for c in calls
        )
        if repeats >= 2 and not moving:
            # Keep the transcript valid: every tool_call must have a matching result.
            messages.append(
                Message.tool([ToolResult(c.id, c.name, "skipped: repeated call, loop stopped", ok=False) for c in calls])
            )
            await _settle(ev, idle_on_finish, job)
            name = calls[0].name
            return end(
                AgentResult(
                    f"I kept repeating the same step ({name}) without progress, so I stopped.",
                    "thrash",
                    steps,
                    messages,
                )
            )

        # `more_tools` is answered here, not by the registry: it grows this run's tool list.
        meta = [c for c, k in zip(calls, kinds, strict=True) if k == "meta"]
        real = [c for c, k in zip(calls, kinds, strict=True) if k == "real"]
        meta_results: list[ToolResult] = []
        # What the brain was shown: a small one may have been sent only some of `tools`, and a
        # tool it wasn't shown is one it can ask for — named here, the next fitted request keeps it.
        shown = set(turn.offered) if turn.offered is not None else enabled
        for c in meta:
            from neo2.core.agent.toolselect import selector

            found = selector().search(str(c.args.get("query", "")), exclude=shown)
            added = [t.name for t in found if t.name not in enabled]
            for t in found:
                if t.name not in enabled:
                    tools.append(t.spec())
                    enabled.add(t.name)
            listing = ", ".join(t.name for t in found) or "nothing new"
            # How to use what just arrived, when this run's prompt was built without it (the lean
            # screen prompt): NEO's own words, the same lines the full prompt has.
            how = prompt_guidance(added, already=system)
            meta_results.append(
                ToolResult(
                    c.id, "more_tools",
                    f"Enabled: {listing}. They are available from your next step."
                    + (f"\nHow to use them:\n{how.rstrip()}" if how else ""),
                )
            )  # fmt: skip
        await ev.set_state(NeoState.WORKING, job=job)
        ran = (
            await _run_calls(
                real, reg, ctx, ev, s.max_tool_result_chars, job, set(enabled) if strict else None,
                blind=not _saw(turn, provider), stuck=stuck, progress=progress,
            )
            if real
            else []
        )
        # Every call's result in the model's order, by position (_run_calls answers each call, in order).
        answered = {"meta": iter(meta_results), "real": iter(ran)}
        got: list[ToolResult | None] = [next(answered[k]) if k != "fin" else None for k in kinds]
        for c, k, r in zip(calls, kinds, got, strict=True):
            if r is None:
                continue  # `finish`: the run's own ending, not a step
            steps.append(Step(c.name, c.args, r.content, r.ok, batch.effect(r)))
            if k == "meta" or batch.halted(r):
                continue  # more_tools changes nothing; a skip or a question: nothing ran unseen
            if _looks(reg, c.name):
                if r.ok:
                    unseen.clear()  # a look: the model sees the state after everything before it
                continue
            effectful = effectful or r.ok
            # An action whose result already shows the state after it (a picture of it, or NEO's
            # own check through Accessibility) needs no check; any other waits for the next look.
            if not batch.seen(c.name, r):
                unseen.append(c)
        # `finish` with actions: the task ends here only if NEO saw every one of them work, and
        # nothing done before them is still unseen. When only something earlier is, the check comes
        # with the answer to `finish` (NEO's look, when it can take one): one round trip, not two.
        these = bool(fin) and not meta and batch.finished(real, ran)
        done = these and not unseen
        ending = ToolResult("", batch.FINISH.name, "Finished." if done else batch.NOT_FINISHED)
        if these and not done:
            ending.content = batch.NOT_FINISHED_EARLIER
            if verify and not verified:
                verified = True
                looked = await batch.check_look(reg, enabled, ctx, unseen, sees=sees, ev=ev, job=job)
                if looked is not None:
                    unseen.clear()  # NEO looked for it: the model sees the state after all of them now
                    ending.content, ending.images = batch.NOT_FINISHED_LOOKED + "\n" + looked[0], looked[1]
        results = [
            r if r is not None else ToolResult(c.id, c.name, ending.content, images=list(ending.images))
            for c, r in zip(calls, got, strict=True)
        ]
        messages.append(Message.tool(results))

        for r in results:
            kind = _halt_kind(r.content)
            if kind:
                question = r.content.split(":", 1)[-1].strip()
                await ev.set_state(NeoState.CONFIRMING if kind == "needs_confirm" else NeoState.IDLE, job=job)
                from neo2.core.agent.confirm import peek

                p = peek()
                if kind == "needs_confirm" and p is not None:
                    question = f"{p.summary} — Should I go ahead?"  # the staged action's own words
                return end(
                    AgentResult(
                        question,
                        kind,
                        steps,
                        messages,
                        question=question,
                        pending_action=p.action_id if p else "",
                    )
                )

        # The model finished with these actions, and NEO saw each one work: done, with no model
        # call just to say so. (Never a strict run's: a job fenced off, like `browse`.)
        if done:
            answer = str(fin[0].args.get("answer") or turn.text or "Done.").strip()
            messages.append(Message.assistant(answer))  # the run's answer, after its results
            await _settle(ev, idle_on_finish, job)
            return end(AgentResult(answer, "done", steps, messages))

    await _settle(ev, idle_on_finish, job)
    summary = "; ".join(f"{st.tool}: {'ok' if st.ok else 'failed'}" for st in steps[-4:])
    said = f"I reached my step limit before finishing. Last steps — {summary}."
    return end(AgentResult(said, "max_steps", steps, messages))
