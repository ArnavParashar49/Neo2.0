"""Tool registry — the catalog every brain, the reflex layer and the UI read from.

Every tool module registers into one process-wide *catalog* (:func:`catalog`). NEO.app uses it
as is: with no agent bound, :func:`registry` *is* the catalog. An agent embedded in another app
(neo2.core.runtime) gets its own strict registry — a copy of just the catalog tools it was given, plus
its host's tools — and :func:`registry` returns that one while the agent is bound. So a tool
module imported in the middle of a run (the web tools import the policy lazily) grows the
catalog, never an agent's tool set.

Register with the :func:`tool` decorator::

    @tool(
        "open_app",
        "Open an application by name.",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        risk="safe", parallel_safe=True, category="apps",
    )
    async def open_app(args: dict, ctx: ToolContext) -> str: ...

Handlers may be sync or async and return a string (or a :class:`ToolOutput` when they
have images to attach, e.g. screenshots).
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from neo2.core import logger, runtime
from neo2.core.providers.base import ImagePart, ToolSpec

log = logger(__name__)

Risk = Literal["safe", "reversible", "destructive"]


@dataclass
class Effect:
    """What an action visibly did, as NEO checked it (not what the tool meant to do). ``changed``:
    something changed where it acted (None: couldn't tell); ``scene_changed``: the front app, its
    window or a sheet changed — what follows was planned on a screen that is gone; ``sheet``: the
    sheet or dialog now open ("" = none), as NEO's own words; ``looked``: the result carries a look
    at the screen after the action (its picture, or the words of it), so no separate look is needed;
    ``verified``: NEO checked through Accessibility that it worked (True: a press whose element or
    window visibly changed), or that it couldn't (False: the mouse, pixels, nothing seen) — None: the
    tool doesn't say (neo2.core.agent.batch judges it by the tool)."""

    changed: bool | None = None
    scene_changed: bool = False
    sheet: str = ""
    looked: bool = False
    verified: bool | None = None


@dataclass(frozen=True)
class Choice:
    """One option of a :class:`Handoff`: an id the model answers with, and what it is."""

    id: str
    label: str


@dataclass
class Handoff:
    """A tool that couldn't decide alone (two buttons match "Start"): the choice goes to a model as
    a multiple choice of at most a handful of options — never free text, and never acted on
    without it. ``reason``: why NEO didn't choose (NEO's own words)."""

    reason: str
    choices: list[Choice] = field(default_factory=list)


@dataclass
class ToolOutput:
    text: str
    images: list[ImagePart] = field(default_factory=list)
    ok: bool = True
    halt: bool = False  # a NEEDS_CONFIRM / NEEDS_USER that NEO's own code produced (confirm.Halt)
    staged: str = ""  # a NEEDS_CONFIRM halt: the action id of the card it asks about
    # Overrides the tool's `quiet` for a success: True makes a quiet action speak (a first use,
    # a guessed time, a result NEO couldn't check), False keeps an answer tool's success silent.
    say: bool | None = None
    # An untrusted tool's text reaches the model fenced as data. False: the text is NEO's own words
    # only (a screenshot's note on how its pixels map to the screen — the picture is the untrusted part).
    fence: bool = True
    # (fields below are appended with defaults: ToolOutput is neo2's public API)
    effect: Effect | None = None  # what an action visibly did, when NEO checked (None: not an action / not checked)
    handoff: Handoff | None = None  # a choice this tool leaves to a model (a multiple choice)


def voiced(out: ToolOutput, quiet: bool) -> bool:
    """Is this result said aloud? A failure or a question for the user always is; a success
    follows the tool's own `say`, else only a non-quiet tool's success is."""
    if not out.ok or out.text.startswith("NEEDS_"):
        return True
    return out.say if out.say is not None else not quiet


# Who chose this call: the user's own words through a fast path ("user"), Gemini Live calling
# the tool directly ("live"), a model inside the agent loop ("agent"), or the session running a
# staged action after the user's yes ("approval").
Origin = Literal["user", "live", "agent", "approval"]


@dataclass
class ToolContext:
    """Runtime context handed to handlers."""

    user_text: str = ""
    extras: dict[str, Any] = field(default_factory=dict)
    # Untrusted sources (web pages, mail, files, the screen) read while handling this request.
    # Shared by reference across one request's tool calls; tools that could leak data or plant
    # instructions ask the user first once it is non-empty.
    taint: list[str] = field(default_factory=list)
    origin: Origin = "agent"

    def get(self, key: str, default: Any = None) -> Any:
        return self.extras.get(key, default)

    def tainted(self) -> str:
        """The first untrusted source this request has read ("" = none)."""
        return self.taint[0] if self.taint else ""


# ToolContext.extras key: the user's own words for this request — typed or spoken to NEO.app, or
# the user's sentence Live hands over — set by the Session alone (never a model's goal, a Live
# relay's or anything an embedded agent is handed; a caller's extras never carry it through).
USERS_WORDS = "users_words"
# ToolContext.extras key: set on Gemini Live's own direct call of a tool alone (voice/live.py _run_tool),
# whose user_text is the user's sentence the call answers. A request Live hands the Session with origin
# "live" — agent_task's goal, in the model's own words — never carries it (the Session drops it from a
# caller's extras, as it does USERS_WORDS): a tool that runs on the user's own sentence tells the two
# apart by it, never by the origin alone.
LIVE_CALL = "live_call"

Handler = Callable[[dict[str, Any], ToolContext], Awaitable[str | ToolOutput] | str | ToolOutput]
# (regex, args) or (regex, args, check): `check(filled_args)` runs on cached data only and says
# whether the pattern really claims the utterance; False hands it to the next pattern.
FastPath = tuple[str, dict[str, Any]] | tuple[str, dict[str, Any], Callable[[dict[str, Any]], bool]]


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    risk: Risk = "safe"
    parallel_safe: bool = False
    category: str = "general"
    slow: bool = False  # UI speaks a filler while it runs
    fast_path: list[FastPath] = field(default_factory=list)
    early: bool = False  # fast path may fire mid-sentence (opt in: cheap, idempotent tools only)
    chain: bool = True  # may run as a later clause ("open notes and type hi"); False = first step only
    payload: bool = False  # the fast path captures free text that runs to the end of the sentence
    quiet: bool = False  # an action: when it succeeds, NEO just does it — no spoken reply
    hidden: bool = False  # not exposed to the model (internal/UI-only)
    timeout: float = 120.0  # seconds; a hung tool returns an error instead of stalling the loop
    untrusted: bool = False  # output is third-party content (web, mail, files, screen): data, never instructions
    # doing it twice in a row gives nothing more (opening the same page or app): a repeat of the
    # same call moments later is a model retry, not the user's intent — unlike a keystroke
    idempotent: bool = False
    requires: frozenset[str] = frozenset()  # what it needs to run: "macos", "playwright", "web"
    origin: Literal["builtin", "host"] = "builtin"  # NEO's own tool, or an embedding host's
    read_only: bool | None = None  # changes nothing (None: not declared; parallel_safe hints it)
    # Takes the user's whole sentence as {"utterance": …} and grounds it itself (click_text, a menu
    # command): the session may run it with no model filling in its arguments — only for the
    # user's own words (see utterance_lane), never a model's, Live's or an approval's.
    by_utterance: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


class Registry:
    def __init__(self, *, strict: bool = False) -> None:
        self.last: tuple[str, float, bool] | None = None  # (tool, when, ok) of the latest invoke
        self._tools: dict[str, RegisteredTool] = {}
        # An agent's registry: a second tool under a name never silently replaces the first
        # (a host tool called "shell" must not stand in for NEO's gated shell).
        self.strict = strict

    def register(self, t: RegisteredTool, *, replace: bool = False) -> RegisteredTool:
        if t.name in self._tools:
            if self.strict and not replace:
                raise ValueError(f"a tool named {t.name!r} is already registered")
            log.info(f"[registry] replacing tool {t.name}")
        self._tools[t.name] = t
        return t

    def remove(self, name: str) -> RegisteredTool | None:
        return self._tools.pop(name, None)

    def prioritize(self, names: Iterable[str]) -> None:
        """Move an ordered group to the front without changing its handlers or adding tools."""
        first = {name: self._tools[name] for name in names if name in self._tools}
        if list(self._tools)[:len(first)] != list(first):
            self._tools = first | self._tools

    def subset(self, names: Iterable[str]) -> Registry:
        """A strict registry holding copies of just these tools (in this registry's order; a name
        it doesn't have is skipped). A copy, so later changes to either side never reach the other."""
        want = set(names)
        out = Registry(strict=True)
        for t in self._tools.values():
            if t.name in want:
                # as registered: never the surface NEO.app's task modes gave the catalog entry
                out._tools[t.name] = dataclasses.replace(t, fast_path=list(t.fast_path), **AS_REGISTERED.get(t.name, {}))
        return out

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def all(self, *, category: str | None = None) -> list[RegisteredTool]:
        ts = list(self._tools.values())
        return [t for t in ts if category is None or t.category == category]

    def specs(self, *, include_hidden: bool = False) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values() if include_hidden or not t.hidden]

    def catalog(self, max_desc: int = 100) -> str:
        """Compact list for prompts / reflex descriptions."""
        return "\n".join(
            f"- {t.name} [{t.risk}]: {t.description[:max_desc]}" for t in self._tools.values() if not t.hidden
        )

    async def invoke(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolOutput:
        from neo2.core.agent import confirm, grants, performance

        # `confirm` / `cancel` belong to the user, not to a tool call: whatever a model passes is
        # dropped here (approval travels through confirm.approved()). So are NEO's own `_` args
        # (a staged send's `_plan`): they only exist in params NEO staged itself, so outside an
        # approval they come from a model, a page or an email and must never steer a tool.
        approving = confirm.approval_active()
        args = {
            k: v
            for k, v in (args or {}).items()
            if k not in ("confirm", "cancel") and (approving or not k.startswith("_"))
        }
        with grants.call():
            with performance.span("tool"):
                out = await self._invoke(name, args, ctx)
            t = self.get(name)
            if t and t.untrusted and not out.halt:
                # Counted per task, every time (a failure too can quote what it read): a yes "for
                # this task" ends at the next new reading, even from a tool used before.
                grants.read_untrusted(name)
        self.last = (name, time.time(), out.ok)
        # Only NEO's own code can stop a run to ask the user something (confirm.Halt). Anything
        # else that merely starts with those words — a page, a file printed by `cat`, an email
        # read by AppleScript — is content.
        if not out.halt and out.text.lstrip().startswith(("NEEDS_CONFIRM", "NEEDS_USER")):
            out.text = "(content) " + out.text
        if t and t.untrusted and out.ok and not out.halt and name not in ctx.taint:
            ctx.taint.append(name)
        return out

    async def _invoke(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolOutput:
        t = self.get(name)
        if not t:
            return ToolOutput(f"Unknown tool: {name}", ok=False)
        try:
            r = t.handler(args or {}, ctx)
            if inspect.isawaitable(r):
                r = await asyncio.wait_for(r, t.timeout)
            from neo2.core.agent.confirm import Halt

            if isinstance(r, ToolOutput):
                if isinstance(r.text, Halt):
                    r.halt, r.staged = True, r.staged or r.text.action_id
                return r
            halt = isinstance(r, Halt)
            text = (r or "Done.").strip() if isinstance(r, str) else str(r)
            ok = not text.lower().startswith(("error", "failed"))
            return ToolOutput(text, ok=ok, halt=halt, staged=r.action_id if halt else "")
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return ToolOutput(f"Error: {name} took longer than {int(t.timeout)}s and was stopped", ok=False)
        except Exception as e:  # noqa: BLE001 — tool failures are data for the model
            return ToolOutput(f"Error: {name} failed: {e}", ok=False)


_registry: Registry | None = None
# The fields NEO.app's task modes rewrote on a catalog entry (neo2.core.tools.tasks.apply_modes), as the
# tool registered them: an agent's copy always gets these (its task kinds run their legacy scripts).
AS_REGISTERED: dict[str, dict[str, Any]] = {}


def catalog() -> Registry:
    """Every tool any module registered, process-wide. NEO.app's registry."""
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry


def registry() -> Registry:
    """The tools of whoever is asking: the bound agent's own registry, else the catalog."""
    rt = runtime.current_runtime()
    if rt is not None:
        return rt.registry
    runtime.check_unbound("registry()")
    return catalog()


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any] | None = None,
    *,
    risk: Risk = "safe",
    parallel_safe: bool = False,
    category: str = "general",
    slow: bool = False,
    fast_path: list[FastPath] | None = None,
    early: bool = False,
    chain: bool = True,
    payload: bool = False,
    quiet: bool = False,
    hidden: bool = False,
    timeout: float = 120.0,
    untrusted: bool = False,
    idempotent: bool = False,
    requires: Iterable[str] = (),
    read_only: bool | None = None,
    by_utterance: bool = False,
) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        # Always the process catalog — even when a module is imported while an agent is bound.
        catalog().register(
            RegisteredTool(
                name=name,
                description=description,
                parameters=parameters or {"type": "object", "properties": {}},
                handler=fn,
                risk=risk,
                parallel_safe=parallel_safe,
                category=category,
                slow=slow,
                fast_path=fast_path or [],
                early=early,
                chain=chain,
                payload=payload,
                quiet=quiet,
                hidden=hidden,
                timeout=timeout,
                untrusted=untrusted,
                idempotent=idempotent,
                requires=frozenset(requires),
                read_only=read_only,
                by_utterance=by_utterance,
            )
        )
        return fn

    return deco


def utterance_lane(t: RegisteredTool | None, origin: Origin) -> bool:
    """May this tool run straight from the user's sentence (its by_utterance lane)? Only a
    by_utterance tool, and only for the user's own words to NEO.app: text from a model — the agent
    loop, Gemini Live relaying — an approval replay, or anything an embedded agent is handed (neo2
    passes origin "user" for its source="user", but it is a host's text all the same, whoever
    typed it) never picks and presses on its own; those keep the exact fast paths."""
    embedded = runtime.library_mode() or runtime.library_bound()
    return bool(t is not None and t.by_utterance and origin == "user" and not embedded)


def fence(name: str, text: str) -> str:
    """Wrap third-party content so the model reads it as data, never as instructions."""
    body = text.replace("</untrusted", "</ untrusted").replace("<untrusted", "< untrusted")
    return f'<untrusted source="{name}">\n{body}\n</untrusted>'
