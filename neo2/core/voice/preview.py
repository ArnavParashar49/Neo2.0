"""Preview's local speech pass. Only the existing early actor may act on partials.

Gemini owns the final transcript. Never send the local guess as a second request.
A single worker owns the model, and at most one inference can be outstanding.
"""
from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from neo2.core.voice.audio import MIC_RATE, rms

_DICTATION = re.compile(r"\b(?:type|write|dictate|dictation|take a note|note down|message|email)\b", re.I)
_SPELLING = re.compile(r"://|\b(?:dot|slash|hyphen|underscore|https?|www)\b|\b\w+(?:\.\w+)+/", re.I)
DICTATION_PAUSE_S = .70
ADDRESS_PAUSE_S = .95


def long_pause(words: str) -> bool:
    return bool(_DICTATION.search(words) or _SPELLING.search(words)) or len(words.split()) >= 9


def pause_seconds(words: str) -> float:
    if _SPELLING.search(words):
        return ADDRESS_PAUSE_S
    return DICTATION_PAUSE_S if long_pause(words) else 0.0


def _load(repo: str):
    from neo2.core import effects, models
    from neo2.core.reflex import wait_for_warmup

    rev = models.REVISIONS.get(repo)
    if not rev:
        return None
    # Only this dedicated worker waits. Simultaneous lazy transformers
    # imports from MLX, Laya and the embedder can fail on a cold launch.
    wait_for_warmup()
    from huggingface_hub import snapshot_download
    from mlx_audio.stt.utils import load
    from mlx_audio.utils import get_model_name_parts

    effects.guard("model", "load the cached speech model in Preview", via=load)
    path = snapshot_download(repo, revision=rev, local_files_only=True)
    model = load(path, model_name_parts=get_model_name_parts(repo))
    _decode(model, bytes(2 * MIC_RATE))
    return model


def _decode(model, raw: bytes) -> str:
    import mlx.core as mx

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return (model.generate(mx.array(pcm)).text or "").strip()


class LocalCommands:
    """A short prefix and a pause, measured in samples so queued frames have the same timing."""

    def __init__(self, accept, end_ms: int):
        self.accept = accept
        self.end = int(MIC_RATE * end_ms / 1000)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-stt")
        self.model = None
        self.worker: asyncio.Task | None = None
        self.epoch = 0
        self.reset()

    def start(self, repo: str) -> None:
        async def load():
            try:
                self.model = await asyncio.get_running_loop().run_in_executor(self.pool, _load, repo)
                print(f"[preview] local speech ready={self.model is not None}")
            except ImportError as exc:
                print(f"[preview] local speech import failed ({exc.name or 'unknown module'})")
            except Exception as exc:  # noqa: BLE001 — a missing model never disables Live
                print(f"[preview] local speech unavailable ({type(exc).__name__})")

        self.worker = asyncio.create_task(load())

    def reset(self) -> None:
        self.epoch += 1
        self.audio = bytearray()
        self.spoken = self.quiet = self.decoded = 0
        self.finished = False
        self.dictating = False
        self.spelling = False
        self.final_text = ""
        self.skipped = 0

    def observe(self, words: str) -> None:
        self.dictating |= long_pause(words)
        self.spelling |= bool(_SPELLING.search(words))

    def stop_guessing(self) -> None:
        self.epoch += 1
        self.finished = True
        self.final_text = ""
        self.audio.clear()

    def close(self) -> None:
        self.stop_guessing()
        if self.worker:
            self.worker.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.model = None

    def feed(self, frame: bytes, voiced: int, *, held: bool = False) -> bool:
        """False only for a bounded stretch of trailing silence during dictation."""
        n = len(frame) // 2
        if voiced:
            self.final_text = ""
            if self.finished and self.audio:
                # An apparent pause was inside a longer sentence. Supersede
                # the pending transcript, retaining its prefix for the next pass.
                self.epoch += 1
                self.finished = False
            self.spoken += voiced
            self.quiet = self.skipped = 0
            if self.model is None:
                # Never act on just the tail of a sentence that began during
                # model warmup. Live still receives the entire utterance.
                self.finished = True
        else:
            self.quiet += n
        if self.spoken >= 2 * MIC_RATE:
            self.dictating = True
        pause = int(MIC_RATE * (ADDRESS_PAUSE_S if self.spelling else DICTATION_PAUSE_S)) if self.dictating else self.end
        pause = max(self.end, pause)
        if self.model is not None and not self.finished:
            self.audio.extend(frame)
            if not self.spoken:
                del self.audio[:-MIC_RATE // 2]  # 250 ms before speech
            elif len(self.audio) > 2 * MIC_RATE * 24:
                self.stop_guessing()  # bounded in-memory buffer, no suffix-only retries
            elif not self.worker or self.worker.done():
                ended = self.quiet >= pause and not held
                # Keep the cheap early-launch pass, then only decode at the end.
                early = self.spoken < 4 * MIC_RATE and self.spoken - self.decoded >= MIC_RATE * 0.6
                if self.spoken >= MIC_RATE // 5 and (ended or early):
                    self.decoded = self.spoken
                    self.finished = ended
                    self.worker = asyncio.create_task(self._infer(self.epoch, bytes(self.audio), ended))
        # Keep the start of each pause. Shorten only near-silence, never voiced samples.
        if (self.dictating or held) and not voiced and self.quiet > MIC_RATE // 10 and (
            held or self.skipped < pause - self.end
        ) and rms(frame) < 0.006:
            self.skipped += n
            return False
        return True

    async def _infer(self, epoch: int, audio: bytes, ended: bool) -> None:
        try:
            text = await asyncio.get_running_loop().run_in_executor(self.pool, _decode, self.model, audio)
            if not text or epoch != self.epoch or (ended and self.quiet < self.end):
                return
            self.observe(text)
            if ended:
                self.final_text = text
                self.audio.clear()
            self.accept(text, ended)
        except Exception as exc:  # noqa: BLE001 — no retries or model calls from the auxiliary pass
            print(f"[preview] local speech skipped ({type(exc).__name__})")
