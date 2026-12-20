"""Local voice cascade: wake word → silero VAD → Parakeet STT → brain → Kokoro TTS.

Fully offline, no quota. The mic loop never blocks on the brain: each utterance is handled in
its own task, so the loop keeps feeding the wake spotter while NEO thinks or speaks — saying
"Neo" or "stop" mid-sentence cuts the speech off (barge-in) and re-arms listening.

With "Listen for 'Neo'" off (settings().wake_word) the microphone is closed while NEO is idle: the
loop waits, a wake by hand (the summon keys, the orb, push-to-talk) opens it, and it is closed
again as soon as the loop has nothing to do — no utterance, no reply, no follow-up window
(neo2.core.voice.audio.OnDemandMic).
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Awaitable, Callable

import numpy as np

from neo2.core.agent.early import early
from neo2.core.agent.registry import registry
from neo2.core.config import settings
from neo2.core.events import NeoState, bus
from neo2.core.voice.audio import MIC_RATE, Mic, OnDemandMic, Speaker, rms
from neo2.core.voice.wake import WakeSpotter

TextHandler = Callable[[str], Awaitable[None]]

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
# One knob for both windows — settings().listen_timeout_s: how long NEO waits for words after
# "Neo", and how long it keeps listening after a reply without needing the wake word again.
_MAX_UTTER_S = 20.0
_VAD_CHUNK = 512  # silero works on 32 ms windows at 16 kHz
_PARTIAL_EVERY_S = 0.55  # hear the opening command while the user is still talking
_LONG_PARTIAL_S = 1.2  # bound re-transcription work as the audio buffer grows


def _load_speech_model(loader, repo: str):
    """Resolve pinned weights locally while preserving the model family for MLX Audio.

    The cached path ends in a revision hash. Neither of the default models declares
    its type in config.json, so the loader needs the name from the original repo.
    """
    from neo2.core import models

    path = models.local_path(repo)
    if path == repo:
        return loader(path)
    from mlx_audio.utils import get_model_name_parts

    return loader(path, model_name_parts=get_model_name_parts(repo))


class LocalVoice(OnDemandMic):
    handles_text = False  # typed text goes through the session; we only speak replies
    # (Class defaults too, as LiveVoice has them: a voice built without __init__ still has them.)
    _listen_timeout_override: float | None = None  # one check-in reply; normal turns use settings
    _last_utterance_started_at: float | None = None  # monotonic: when the latest utterance began
    _speech_endpoint: float | None = None  # optional timing data, never required to deliver a request
    _checkin_reply: asyncio.Future[str] | None = None  # what the reply to a check-in said ("" = nothing)
    _checkin_capture = False  # hearing the reply to a check-in: its live partials are shown, never acted on

    def __init__(self, on_text: TextHandler) -> None:
        self._on_text = on_text
        self.mic = Mic()
        self.spk = Speaker()
        self._wake: WakeSpotter | None = None
        self._stt = None
        self._decode_lock = threading.Lock()
        self._tts = None
        self._loop_task: asyncio.Task | None = None
        self._handler: asyncio.Task | None = None
        self._ptt = False
        self._armed = asyncio.Event()
        self._speaking = False
        self._speaking_since = 0.0
        self._capturing = False
        self._listen_timeout_override: float | None = None
        self._last_utterance_started_at: float | None = None
        self._checkin_capture = False
        self._followup_until = 0.0  # listening after a reply until then, no wake word needed
        self._wake_source = "ui"  # what armed listening last: ui / ptt (the wake word says "voice")
        self._vad = None
        self._vad_model = None

    # ---- lifecycle -------------------------------------------------------------------
    async def start(self) -> None:
        await asyncio.to_thread(self._load_models)
        try:
            await self._mic_begin()  # open now only if "Neo" is listened for
            self.spk.start()
        except Exception:
            self.mic.stop()  # never leave the microphone open behind a voice that didn't start
            self.spk.close()
            raise
        self._loop_task = asyncio.create_task(self._loop())

    def _load_models(self) -> None:
        s = settings()
        self._wake = WakeSpotter(MIC_RATE)
        from mlx_audio.stt.utils import load as stt_load
        from mlx_audio.tts.utils import load_model as tts_load

        from neo2.core import effects

        effects.guard("model", f"load the speech-to-text model ({s.stt_model}) into memory", via=stt_load)
        self._stt = _load_speech_model(stt_load, s.stt_model)
        effects.guard("model", f"load the text-to-speech model ({s.tts_model}) into memory", via=tts_load)
        self._tts = _load_speech_model(tts_load, s.tts_model)
        try:
            from silero_vad import VADIterator, load_silero_vad

            self._vad_model = load_silero_vad()
            self._vad = VADIterator(
                self._vad_model,
                threshold=0.5,
                sampling_rate=MIC_RATE,
                min_silence_duration_ms=s.speech_end_ms,
                speech_pad_ms=200,
            )
        except Exception as e:  # noqa: BLE001 — fall back to the energy gate
            print(f"[voice] silero VAD unavailable ({e}); using energy gate")
            self._vad = None
        # Warm both so the first real utterance is fast.
        self._tts_chunks("Ready.")
        import mlx.core as mx

        self._stt.generate(mx.array(np.zeros(MIC_RATE, dtype=np.float32)))

    async def close(self) -> None:
        early().stop_stream()
        for t in (self._loop_task, self._handler):
            if t:
                t.cancel()
        self._end_checkin_reply("")
        self._mic_end()
        self.spk.close()

    # ---- external controls -----------------------------------------------------------
    async def wake(self, source: str = "ui", *, listen_timeout_s: float | None = None) -> None:
        self._wake_source = source
        self._listen_timeout_override = listen_timeout_s
        self._armed.set()
        if not await self._mic_on(source):  # (closed while idle with the wake word off)
            self._armed.clear()
            self._listen_timeout_override = None
            if not self._mic_shut:
                await bus().note("NEO couldn't open the microphone")

    async def listen_after_checkin(self, *, seconds: float = 5.0, context: str = "") -> str | None:
        """Listen locally for one short reply after a spoken check-in, and return it ("" = nothing
        said), or None when NEO couldn't listen. Only while the microphone is open anyway ("Listen
        for 'Neo'" on): a check-in never opens it. The reply goes to the session as an answer — never
        straight to the fast paths from the transcript (the early actor): a TV may be talking."""
        del context  # App.handle_speech supplies the ephemeral context to the local answer model.
        if self._mic_parked or self._mic_shut or not settings().wake_word:
            return None
        seconds = max(0.1, float(seconds))
        reply: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._checkin_reply = reply
        await self.wake("check-in", listen_timeout_s=seconds)
        if not self._armed.is_set() and not self._capturing:
            self._end_checkin_reply("")  # the microphone couldn't be opened
        try:
            return await asyncio.wait_for(asyncio.shield(reply), seconds + _MAX_UTTER_S + 5.0)
        except TimeoutError:
            return ""
        finally:
            if self._checkin_reply is reply:
                self._checkin_reply = None

    def _end_checkin_reply(self, said: str) -> None:
        waiter = self._checkin_reply
        if waiter is not None and not waiter.done():
            waiter.set_result(" ".join((said or "").split()))

    async def push_to_talk(self, on: bool) -> None:
        self._ptt = on
        if on:
            await self.wake("ptt")

    def _mic_needed(self) -> bool:
        """Summoned, hearing an utterance, answering it, or in the follow-up window after."""
        return bool(
            self._armed.is_set()
            or self._ptt
            or self._capturing
            or self._speaking
            or (self._handler is not None and not self._handler.done())
            or time.time() < self._followup_until
        )

    async def interrupt(self) -> None:
        """Stop speaking and abandon the in-flight request (barge-in / stop button)."""
        from neo2.core.reflex import outcomes

        # Cut off right as NEO started speaking: its answer was wrong (Laya learns from that).
        early().stop_stream()
        self._capturing = False
        cut_short = time.time() - self._speaking_since <= outcomes.EARLY_S if self._speaking else None
        outcomes.stop(early=cut_short)
        self.spk.interrupt()
        self._speaking = False
        self._followup_until = 0.0  # a stop ends the conversation: the next words need "Neo"
        if self._handler and not self._handler.done():
            self._handler.cancel()

    async def speak(self, text: str) -> None:
        if not text.strip() or self._tts is None or getattr(self.spk, "_closed", False):
            return  # a closed voice (being replaced) must never leave a reply waiting forever
        self._speaking = True
        self._speaking_since = time.time()
        await bus().set_state(NeoState.SPEAKING)
        try:
            for sent in _SENT_RE.split(text.strip()):
                if not self._speaking:
                    break
                for chunk in await asyncio.to_thread(self._tts_chunks, sent):
                    if not self._speaking:
                        break
                    self.spk.play(chunk)
            await self.spk.wait_done()
        finally:
            self._speaking = False
            if bus().state == NeoState.SPEAKING:
                await bus().set_state(NeoState.IDLE)

    def _tts_chunks(self, text: str) -> list[np.ndarray]:
        s = settings()
        out = []
        for r in self._tts.generate(text=text, voice=s.tts_voice, speed=1.05, lang_code="a", stream=True):
            out.append(np.array(r.audio, dtype=np.float32))
        return out

    # ---- main loop -------------------------------------------------------------------
    async def _loop(self) -> None:
        assert self._wake
        while True:
            frame = await self._mic_frame()  # (waits while the microphone is closed on purpose)
            if not frame:  # mic stopped
                return
            if self._capturing:
                continue  # _capture_utterance owns the frames right now
            hit = self._wake.feed(frame)
            busy = self._speaking or (self._handler is not None and not self._handler.done())
            if busy:
                if (
                    hit == "stop_final"
                ):  # only a committed "stop" may cut NEO off (its own voice is in the mic)
                    await self.interrupt()
                    await bus().set_state(NeoState.IDLE)
                else:
                    continue
            elif hit == "stop_final" and time.time() < self._followup_until:
                self._followup_until = 0.0  # "stop" right after an answer: the conversation is over
                print("[voice] idle")
                await bus().set_state(NeoState.IDLE)
                continue
            if self._armed.is_set():
                source = self._wake_source
            elif (hit or "").startswith("wake") and settings().wake_word:
                source = "voice"
            elif self._ptt:
                source = "ptt"
            elif time.time() < self._followup_until:
                source = ""  # the follow-up window: still listening after the reply, no new wake
            else:
                await self._mic_idle()  # nothing to do: with the wake word off the microphone closes
                continue
            self._armed.clear()
            if source:
                print(f"[voice] woke ({source})")
            early().listening("wake")  # warm what the request will need while the user speaks (never waits)
            self.mic.drain()
            # The answer to a check-in NEO started itself: nothing in it runs straight from the
            # transcript (a TV may be talking) — not its live partials either (_emit_partial).
            self._checkin_capture = source == "check-in"
            self._speech_endpoint = None
            try:
                text = await self._capture_utterance()
            finally:
                self._checkin_capture = False
            if source == "check-in":
                self._end_checkin_reply(text)
                early().new_utterance()
                if text:
                    # The answer to a check-in NEO started itself: the session answers it, but
                    # nothing in it runs straight from the transcript (a TV may be talking).
                    self._handler = asyncio.create_task(self._handle(text))
                else:
                    self._followup_until = 0.0
                    print("[voice] idle")
                    await bus().set_state(NeoState.IDLE)
                continue
            said = text
            early().feed(text)
            await early().tick(final=True)  # the whole utterance, if fast paths can cover it
            text = early().remaining()
            ran = early().new_utterance()
            if not text:
                # Everything ran without a model, and the session never sees it: it is still the
                # user's last request (as Session._handle would note it).
                if ran:
                    early().unclaimed()  # the local turn ended here, no model will claim it
                    self._note_request(said)
                # Actions stay silent; answers and failures are spoken.
                for r in ran:
                    t = registry().get(r.tool)
                    if r.text and not (r.ok and t is not None and t.quiet and not r.text.startswith("NEEDS_")):
                        await bus().say(r.text, final=True)
                        await self.speak(r.text)
                if ran:
                    self._arm_followup()
                else:
                    self._followup_until = 0.0
                    print("[voice] idle")
                await bus().set_state(NeoState.LISTENING if ran else NeoState.IDLE)
                continue
            # remaining() strips punctuation for matching. Keep the original
            # sentence when the user dictated a literal or named a window.
            from neo2.core.agent.performance import speech_ended

            with speech_ended(self._speech_endpoint):
                self._handler = asyncio.create_task(self._handle(said if settings()._realtime_preview else text))

    @staticmethod
    def _note_request(text: str) -> None:
        """A command the early actor ran entirely by itself: unless it asked to look or to listen, it
        is another request of the user's, so a bare "try again" after it retries neither the last
        look nor a song NEO couldn't name (neo2.core.agent.retry_words). Session._handle does this for
        everything it is handed, and LiveVoice._note_request for the sentences only Live's model saw."""
        from neo2.core.agent import fastpath, retry_words, song_words

        if fastpath.song(text, origin="user") is None:
            song_words.clear_retry()
            if fastpath.camera(text, origin="user") is None:
                retry_words.mark("other")

    def _arm_followup(self) -> None:
        """NEO answered: keep listening `listen_timeout_s` more without the wake word."""
        more = settings().listen_timeout_s
        self._followup_until = time.time() + more
        print(f"[voice] answered; listening {more:.0f}s more")

    async def _handle(self, text: str) -> None:
        try:
            await self._on_text(text)
            self._arm_followup()
            await bus().set_state(NeoState.LISTENING)
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001 — one bad turn must not kill the voice loop
            print(f"[voice] turn failed: {e}")
            await bus().set_state(NeoState.IDLE)

    def _decode(self, samples):
        # Cancelling to_thread drops its result but doesn't stop an in-flight MLX decode.
        # Never run a partial and the final transcript on the same model concurrently.
        with self._decode_lock:
            return self._stt.generate(samples)

    async def _capture_utterance(self) -> str:
        """Record one utterance (silero VAD; energy gate as fallback), streaming partial transcripts
        to the overlay while the user is still talking, then return the final transcript."""
        self._capturing = True
        partial_task: asyncio.Task | None = None
        silence_s = settings().speech_end_ms / 1000
        adaptive = settings()._realtime_preview and not self._checkin_capture
        self._partial_pause_s = 0.0
        self._speech_endpoint = None
        preroll = bytearray()
        pending_end = None
        captured = 0
        held = self._ptt
        no_speech_s = self._listen_timeout_override or settings().listen_timeout_s
        self._listen_timeout_override = None  # this timeout is only for the first reply
        try:
            await bus().set_state(NeoState.LISTENING)
            frames: list[bytes] = []
            started = False
            self._last_utterance_started_at = None
            t0 = time.time()
            last_voice = t0
            last_partial = t0
            noise = 0.004
            vad_buf = np.zeros(0, dtype=np.float32)
            if self._vad is not None:
                self._vad.reset_states()
            while time.time() - t0 < _MAX_UTTER_S:
                f = await self.mic.read()
                if not f or not self._capturing:
                    return ""
                was_started = started
                # Use sample time, including when a queue of frames arrives at once.
                if started:
                    captured += len(f) // 2
                pause_s = silence_s
                if adaptive:
                    from neo2.core.voice.preview import DICTATION_PAUSE_S

                    pause_s = max(silence_s, self._partial_pause_s,
                                  DICTATION_PAUSE_S if captured >= MIC_RATE * 2 else 0)
                ended = False
                if self._vad is not None:
                    vad_buf = np.concatenate(
                        [vad_buf, np.frombuffer(f, dtype=np.int16).astype(np.float32) / 32768.0]
                    )
                    while len(vad_buf) >= _VAD_CHUNK:
                        chunk, vad_buf = vad_buf[:_VAD_CHUNK], vad_buf[_VAD_CHUNK:]
                        import torch

                        ev = self._vad(torch.from_numpy(chunk.copy()), return_seconds=False)
                        if ev and "start" in ev:
                            pending_end = None
                            if not started:
                                self._last_utterance_started_at = time.monotonic()
                                early().listening("speech")
                            started = True
                            last_voice = time.time()
                        elif ev and "end" in ev and started and not self._ptt:
                            # Silero has already waited the configured minimum.
                            pending_end = captured
                    if pending_end is not None and not self._ptt:
                        ended = captured - pending_end >= round(MIC_RATE * (pause_s - silence_s))
                else:  # energy gate
                    level = rms(f)
                    if not started:
                        noise = 0.9 * noise + 0.1 * level
                    if level > max(0.012, noise * 3.5):
                        if not started:
                            self._last_utterance_started_at = time.monotonic()
                            early().listening("speech")
                        started = True
                        last_voice = time.time()
                    if started and time.time() - last_voice > pause_s and not self._ptt:
                        ended = True
                if started:
                    if not was_started and preroll:
                        frames.append(bytes(preroll))
                        preroll.clear()
                    frames.append(f)
                elif adaptive:
                    # The detector may need several frames to recognize an onset.
                    # Keep only the previous 200 ms of this active capture.
                    preroll.extend(f)
                    del preroll[:-int(2 * MIC_RATE * .2)]
                if ended or (held and not self._ptt):
                    self._speech_endpoint = time.monotonic() - (pause_s if ended else 0)
                    break  # releasing push-to-talk is an explicit end, even mid-silence
                held = self._ptt
                if not started and time.time() - t0 > no_speech_s and not self._ptt:
                    print(f"[voice] nothing said for {no_speech_s:.0f}s; idle")
                    return ""  # nobody spoke
                # Short intervals for a command, then back off for longer dictation.
                interval = _PARTIAL_EVERY_S if len(frames) * len(f) < 3 * 2 * MIC_RATE else _LONG_PARTIAL_S
                if (
                    started
                    and time.time() - last_partial > interval
                    and (partial_task is None or partial_task.done())
                ):
                    last_partial = time.time()
                    partial_task = asyncio.create_task(
                        self._emit_partial(b"".join(frames), act=not self._checkin_capture)
                    )
            if not frames:
                return ""
            early().stop_stream()
            await bus().set_state(NeoState.THINKING)
            if partial_task and not partial_task.done():
                partial_task.cancel()
            pcm = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
            if len(pcm) < MIC_RATE * 0.3:
                return ""
            import mlx.core as mx

            res = await asyncio.to_thread(self._decode, mx.array(pcm))
            return (res.text or "").strip() if self._capturing else ""
        finally:
            early().stop_stream()
            if partial_task and not partial_task.done():
                partial_task.cancel()
            self._capturing = False
            if self._wake:
                self._wake.reset()

    async def _emit_partial(self, raw: bytes, *, act: bool = True) -> None:
        """Show what the user has said so far and, unless `act` is False (the reply to a check-in),
        let the early actor run a finished clause of it."""
        try:
            import mlx.core as mx

            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            res = await asyncio.to_thread(self._decode, mx.array(pcm))
            if res.text and self._capturing:
                if act and settings()._realtime_preview:
                    from neo2.core.voice.preview import pause_seconds

                    self._partial_pause_s = max(self._partial_pause_s, pause_seconds(res.text))
                await bus().say(res.text.strip(), role="user", final=False)
                if act and self._capturing:
                    from neo2.core.tools.routines import is_setup_request

                    if is_setup_request(res.text):
                        early().stop_stream()
                    else:
                        early().partial(res.text.strip(), local=True)
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 — partials are cosmetic
            pass
