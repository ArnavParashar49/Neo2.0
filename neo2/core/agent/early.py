"""Act while the user is still talking.

The voice layer feeds the running transcript of the current utterance in here as it grows.

* Mid-sentence (`tick()`): a clause that is finished — followed by "and"/"then"/a comma, or
  sitting unchanged for a moment at the end — runs at once *if its tool opted in*
  (`early=True`: open_app, volume, brightness — cheap, idempotent, and their patterns refuse
  to match a sentence that continues). "open youtube and …" opens YouTube before the sentence
  is over. Keystrokes, clicks and anything with a free-text payload never run mid-sentence:
  "select all" might be the start of "select all the photos from June".
* At the end (`tick(final=True)`, local cascade): the whole rest of the utterance is planned
  with the fast paths (`neo2.core.agent.fastpath.plan`) and run if it can be covered completely;
  otherwise nothing more runs and `remaining()` hands the utterance to the pipeline.

Everything that ran early leaves a one-shot *claim*: when the language model then asks for the
same thing (Gemini Live hears the whole sentence too), the claim answers it instead of running
it twice. A claim is consumed once, so a command the user repeats later still runs.

Before any of that, the moment the user starts talking to NEO (`listening()` on the wake word,
push-to-talk or the start of speech, and the first words of each utterance `feed()` sees), what the
request will need is warmed (neo2.core.agent.prefetch.prewarm): the resolver's Laya is loaded while the
user speaks, not when the words are already in. Words that ask for the camera ("what am I holding")
warm its answer's cloud brains too (neo2.core.agent.camera_words.prewarm).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

from neo2.core import runtime
from neo2.core.agent import camera_words, confirm, fastpath
from neo2.core.agent.registry import ToolContext, registry
from neo2.core.events import bus

_STABLE_S = 0.35  # a pause after an unbounded Live transcript
_JOIN_S = 0.09  # a spoken separator closes a clause, independently of the words after it
_CLAIM_S = 15.0  # how long an early run can stand in for the model's own call for it
_FILLERS = {"please", "now", "thanks", "thank you", "ok", "okay"}
_APP_TOOLS = ("open_app", "activate_app")

_KEY_ALIASES = {
    "enter": "return",
    "esc": "escape",
    "command": "cmd",
    "control": "ctrl",
    "option": "alt",
    "backspace": "delete",
}
_MOD_ORDER = ("cmd", "ctrl", "alt", "shift")


def _canon_keys(keys: str) -> str:
    parts = [_KEY_ALIASES.get(p, p) for p in str(keys).lower().replace(" ", "").split("+") if p]
    mods = sorted((p for p in parts if p in _MOD_ORDER), key=_MOD_ORDER.index)
    return "+".join(mods + [p for p in parts if p not in _MOD_ORDER])


def key(tool: str, args: dict) -> str:
    """Identity of an action, tolerant of how the model spells the same thing."""
    def canon(v) -> str:
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return str(v).strip().lower()

    norm = {k: canon(v) for k, v in args.items() if v not in (None, "")}
    if tool == "hotkey" and "keys" in norm:
        norm["keys"] = _canon_keys(norm["keys"])
    if tool == "scroll":  # pointer-relative vs absolute coordinates: same intent
        norm = {k: v for k, v in norm.items() if k in ("dy", "dx")}
    return tool + json.dumps(norm, sort_keys=True)


@dataclass
class Ran:
    tool: str
    args: dict
    ok: bool
    text: str
    halt: bool = False


class EarlyActor:
    def __init__(self) -> None:
        self._text = ""
        self._changed = 0.0
        self._consumed = 0  # chars of the current utterance already acted on
        self._utt = 0  # bumps on every new utterance
        self._ran_keys: set[str] = set()  # this utterance: never the same action twice
        self._claims: dict[str, tuple[float, Ran]] = {}  # early runs the model hasn't asked for yet
        self._lock = asyncio.Lock()
        self._timer: asyncio.TimerHandle | None = None
        self._prefix = ""
        self._due = 0.0
        self._stream = 0
        self._workers: set[asyncio.Task] = set()
        self._warmed = -1  # the utterance whose words already started a prewarm
        self._cam_warmed = -1  # the utterance whose words already warmed the camera answer's brains
        self.executed: list[Ran] = []  # this utterance, in order

    # ---- utterance lifecycle ----------------------------------------------------------------
    def new_utterance(self) -> list[Ran]:
        """Start the next utterance; returns what ran for the one that just ended."""
        self.stop_stream()
        done = self.executed
        self._text, self._changed, self._consumed = "", 0.0, 0
        self._utt += 1
        self._ran_keys = set()
        self.executed = []
        return done

    def listening(self, reason: str = "wake") -> bool:
        """The user started talking to NEO (wake word, push-to-talk, speech starting): warm what
        their request will need while they speak. Never waits; True when a prewarm started."""
        self._warmed = self._utt
        from neo2.core.agent import prefetch
        from neo2.core.providers.cerebras_hooks import prewarm_soon

        prewarm_soon()  # a paid Cerebras key's connection (~0.9 s cold), opened while they speak
        return prefetch.prewarm(reason)

    def feed(self, text: str) -> None:
        """The full transcript of the current utterance so far (may be revised)."""
        text = text.strip()
        if text and self._warmed != self._utt:
            self.listening("speech")  # the first words of an utterance NEO wasn't told about
        if text and self._cam_warmed != self._utt and camera_words.wants_camera(text):
            # "what am I holding…": the camera answer's cloud brains (Gemini, then Cerebras) warm
            # while the user is still speaking. Only a warm-up — the camera itself turns on when the
            # session routes the finished sentence (fastpath.camera), never from a partial one.
            self._cam_warmed = self._utt
            camera_words.prewarm()
        if text != self._text:
            if not text.startswith(self._text[: self._consumed]):
                self._consumed = 0  # the recogniser revised words we already acted on
            self._text, self._changed = text, time.monotonic()

    def stop_stream(self) -> None:
        """Retire pending partials. A tool already dispatched keeps its result for the final call."""
        self._stream += 1
        self._prefix = ""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def partial(self, text: str, *, local: bool = False) -> None:
        """Schedule a single look at the first unconsumed clause, off the audio loop.

        "Open Notes and type …" keeps the same deadline while the dictation grows. A revision
        to "Open Numbers …" loses that deadline. Local STT samples the buffer intermittently,
        so a gap between samples isn't evidence of silence: wait for a join or the final STT.
        """
        self.feed(text)
        self._arm(local)

    def local_pause(self, text: str) -> None:
        """Local VAD already waited for silence. Still use the partial-speech allowlist."""
        self.stop_stream()
        self.feed(text)
        self._prefix = self._text
        self._due = time.monotonic()
        self._fire(local=True)

    def _arm(self, local: bool) -> None:
        start, text = self._consumed, self._text
        join = fastpath.SPLIT.search(text, start)
        # A local STT update can be a second away even when speech hasn't paused.
        if start >= len(text) or (join is None and local):
            self.stop_stream()
            return
        prefix = text[:join.end()].rstrip() if join else text
        if self._prefix == prefix:
            return  # dictation after a completed clause doesn't reset its deadline
        self.stop_stream()
        self._prefix = prefix
        delay = _JOIN_S if join and join.group().strip() not in (",", ";") else _STABLE_S
        self._due = time.monotonic() + delay
        self._timer = asyncio.get_running_loop().call_later(delay, self._fire, local)

    def _fire(self, local: bool) -> None:
        self._timer = None
        if (left := self._due - time.monotonic()) > 0:
            self._timer = asyncio.get_running_loop().call_later(left, self._fire, local)
            return
        # A new utterance can arrive during a slow launch. Serialize with the launch in
        # tick(), checking the revision again under that lock before acting.
        worker = asyncio.create_task(self._dispatch(self._stream, local))
        self._workers.add(worker)
        worker.add_done_callback(self._workers.discard)

    async def _dispatch(self, stream: int, local: bool) -> None:
        before = self._consumed
        try:
            await self.tick(stream=stream)
        except Exception as e:  # noqa: BLE001 — a partial must never bring down the voice
            print(f"[early] {type(e).__name__}")
        finally:
            if stream == self._stream and self._consumed != before:
                self._arm(local)

    def remaining(self) -> str:
        """What the caller should still hand to the normal pipeline.

        Empty when everything ran early. Otherwise the *whole* utterance: a leftover clause
        only makes sense with its context ("open youtube and search for cat videos" is a
        YouTube search), and the agent prompt lists what already ran so it isn't repeated."""
        left = self._text[self._consumed :].strip(" ,.;!?")
        if not left or left.lower() in _FILLERS:
            return ""
        return self._text if self._consumed else left

    # ---- acting ----------------------------------------------------------------------------
    async def tick(self, *, final: bool = False, stream: int | None = None) -> list[Ran]:
        """Run whatever may run now. Returns what ran during this call."""
        if final:
            self.stop_stream()
        async with self._lock:
            if self.executed and self.executed[-1].halt:
                if final:
                    self._consumed = len(self._text)
                return []
            if not self._text or confirm.peek() is not None or fastpath.lens_takes_voice():
                return []  # the answer to a card or a question about a screen area
            if stream is not None:
                if stream != self._stream or not self._prefix:
                    return []
            elif not final and time.monotonic() - self._changed < _STABLE_S:
                return []
            utt, text, start = self._utt, self._text, self._consumed
            pending = text[start:]
            ran: list[Ran] = []
            from neo2.core.agent import command_text, grounding

            if grounding.enabled():
                if grounding.named(text) or command_text.incomplete_address(text):
                    return []  # preserve the window and any address clarification
                if final and (grounding.request(text) or command_text.prepare(text) != text):
                    return []  # the local handler needs the whole original sentence
            if final:
                if not self.executed and fastpath.lens(text, origin="user") is not None:
                    return []  # "search my screen": the session's own lane opens Search Screen (fastpath.lens)
                # The rest of the utterance, read as part of the whole ("open chess and play as
                # white": with chess opened early, "play as white" is still no song).
                steps = fastpath.plan(pending, first_index=len(self.executed), whole=text)
                if not steps:
                    return []
                for tool, args in steps:
                    ran.append(await self._run(tool, args, utt))
                    if self._utt != utt:
                        return ran
                    if ran[-1].halt or not ran[-1].ok:
                        break  # never type after a failed launch or while waiting for an answer
                if ran[-1].halt or all(r.ok for r in ran):
                    self._consumed = len(text)
                return ran
            pos = 0
            for m in list(fastpath.SPLIT.finditer(pending)) + [None]:
                end = m.start() if m else len(pending)
                clause = pending[pos:end].strip(" ,.;!?")
                nxt = m.end() if m else len(pending)
                if not clause:
                    pos = nxt
                    continue
                if stream is not None and start + end > len(self._prefix):
                    break  # only the clause whose deadline fired
                hit = fastpath.match(clause)
                t = registry().get(hit[0]) if hit else None
                if t is None or t.hidden or not t.early or t.payload:
                    break  # not a command we may run mid-sentence: the rest waits
                if hit[0] == "open_app" and grounding.enabled():
                    target = hit[1].get("target", "").casefold()
                    if "." in target or set(target.split()) & {"http", "https", "dot", "slash", "www"}:
                        break  # an address needs the complete URL and the normal launch gate
                    if m is None and not command_text.installed_name(target):
                        break  # no clause boundary yet and no matching app
                if (len(self.executed) + len(ran)) > 0 and not t.chain:
                    break
                r = await self._run(hit[0], hit[1], utt)
                if self._utt != utt or not r.ok or r.halt or confirm.peek() is not None:
                    break
                ran.append(r)
                pos = nxt
                if stream is not None:
                    break  # the next clause gets its own deadline and the latest words
            if self._utt == utt and pos and self._text.startswith(text[: start + pos]):
                self._consumed = start + pos
            return ran

    async def _run(self, tool: str, args: dict, utt: int) -> Ran:
        k = key(tool, args)
        if k in self._ran_keys:
            return next((r for r in self.executed if key(r.tool, r.args) == k), Ran(tool, args, True, ""))
        self._ran_keys.add(k)
        if self.executed and self.executed[-1].tool in _APP_TOOLS and tool not in _APP_TOOLS:
            from neo2.core.agent import settle

            await settle.app_ready(typing=tool in settle.TYPING)  # (the app just opened: ready, not 0.8 s)
        await bus().tool_start(tool, args, job="early")
        out = await registry().invoke(tool, args, ToolContext(user_text=self._text, origin="user"))
        await bus().tool_end(tool, out.ok, out.text, job="early")
        r = Ran(tool, args, out.ok, out.text, out.halt)
        if self._utt == utt:
            self.executed.append(r)
        if out.ok and not out.halt:
            self._claims[k] = (time.time(), r)
        return r

    # ---- claims: the model's own call for what already ran --------------------------------
    async def settled(self) -> None:
        """Wait only for an action already running, never for the next transcript deadline."""
        async with self._lock:
            pass

    def claim(self, tool: str, args: dict) -> str | None:
        """If this ran early and nobody has claimed it yet, claim it and return its result."""
        self._expire()
        rec = self._claims.pop(key(tool, args), None)
        return rec[1].text if rec else None

    def unclaimed(self) -> list[Ran]:
        """Everything that ran early and nobody has accounted for — consumed by the caller
        (the agent prompt says these are done, so the model doesn't redo them)."""
        self._expire()
        out = [r for _, r in sorted(self._claims.values(), key=lambda x: x[0])]
        self._claims.clear()
        return out

    def _expire(self) -> None:
        now = time.time()
        for k in [k for k, (t, _) in self._claims.items() if now - t > _CLAIM_S]:
            del self._claims[k]


_actor: EarlyActor | None = None


def early() -> EarlyActor:
    """The bound agent's early actor (neo2.core.runtime), else NEO.app's."""
    rt = runtime.current_runtime()
    if rt is not None:
        return rt.get_or_create("early", EarlyActor)
    runtime.check_unbound("early()")
    global _actor
    if _actor is None:
        _actor = EarlyActor()
    return _actor
