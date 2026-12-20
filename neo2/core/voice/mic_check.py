"""Local microphone check for the preview, launched separately from the assistant.

The preview uses its own macOS permissions. Only a level, frame counts and whether
the wake word was heard leave this module. No transcript, command execution or
connection to a voice service.
"""

from __future__ import annotations

import asyncio
import math
import queue
import time
from dataclasses import dataclass

_DURATION = 15


@dataclass
class Reading:
    frames: int = 0
    nonzero: int = 0
    peak: float = 0.0
    woke: bool = False

    def add(self, level: float, hit: str | None) -> None:
        self.frames += 1
        self.nonzero += int(level > 0)
        self.peak = max(self.peak, level)
        self.woke |= hit in ("wake", "wake_final")

    def result(self) -> str:
        if not self.frames:
            return "No microphone frames arrived. Check the selected input in Sound settings."
        if not self.nonzero:
            return "The microphone returned silence. Check Microphone permission and input volume."
        if self.woke:
            return "I heard “Hey Neo”. The microphone and wake detector work."
        if self.peak < 0.005:
            return "The microphone signal was very low. Check Sound → Input → Input volume."
        return "I picked up sound but didn’t recognize “Hey Neo”."


def _measure(show) -> Reading:
    from neo2.core.voice.audio import Mic, rms
    from neo2.core.voice.wake import WakeSpotter

    mic = Mic()
    wake = WakeSpotter(offline=True)
    reading = Reading()
    end = time.monotonic() + _DURATION
    try:
        mic.start()
        tick = 0
        loudest = 0.0
        while (left := end - time.monotonic()) > 0:
            remaining = math.ceil(left)
            if remaining != tick:
                tick = remaining
                level = "▰" * min(8, int(loudest * 180))
                prompt = "Wake word detected" if reading.woke else "Say “Hey Neo”"
                show(f"Mic check  ·  {prompt}  ·  {remaining}s  {level}")
                loudest = 0.0
            try:
                frame = mic.q.get(timeout=min(0.2, left))
            except queue.Empty:
                continue
            if not frame:
                break
            level = rms(frame)
            loudest = max(loudest, level)
            reading.add(level, wake.feed(frame))
    finally:
        mic.stop()
        mic.drain()
    return reading


def run(mode: str) -> None:
    from neo2.core.server.shell_link import inherited
    from neo2.core.voice import devices

    sock = inherited()
    if sock is None:
        raise RuntimeError("Launch the microphone check from NEO Preview")
    sock.settimeout(1)

    def show(text):
        print(f"[mic-check] {text}", flush=True)

    try:
        status = devices.mic_status()
        print(f"[mic-check] permission={status} input={devices.default_input() is not None}")
        if mode == "status":
            state = {0: "not requested", 1: "restricted", 2: "denied", 3: "granted"}.get(status, "unknown")
            show(f"Microphone permission: {state}.")
            return
        if mode not in ("authorize", "listen"):
            return
        try:
            asyncio.run(devices.authorize_mic())
        except PermissionError as exc:
            show(str(exc))
            print(f"[mic-check] permission={devices.mic_status()} blocked")
        else:
            print(f"[mic-check] permission={devices.mic_status()} after authorization")
            if mode == "authorize":
                show("Microphone permission granted. NEO Preview is ready to reopen.")
            else:
                try:
                    reading = _measure(show)
                except FileNotFoundError:
                    show("The wake model is missing. Start NEO with voice enabled first.")
                    print("[mic-check] no local wake model")
                else:
                    print(f"[mic-check] {reading}")
                    show(reading.result())
    except Exception as exc:  # noqa: BLE001 — leave no test stream running
        print(f"[mic-check] failed: {type(exc).__name__}")
        show("Mic check failed. Check your input device in System Settings → Sound → Input.")
    finally:
        with sock:
            sock.sendall(b'{"t":"shell","action":"quit"}\n')
            time.sleep(3)  # let the shell close the core before the supervisor retries
