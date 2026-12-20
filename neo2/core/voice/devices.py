"""Which audio devices macOS is using right now, and whether NEO may use the microphone.

PortAudio (under sounddevice) reads the device list once and never notices when AirPods connect
or the default input changes, so NEO asks CoreAudio directly — a cheap property read, fine to
poll every second.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import struct
import sys
from contextlib import suppress

_ca = None


class _Addr(ctypes.Structure):
    _fields_ = [("mSelector", ctypes.c_uint32), ("mScope", ctypes.c_uint32), ("mElement", ctypes.c_uint32)]


def _fourcc(s: str) -> int:
    return struct.unpack(">I", s.encode())[0]


def _default(selector: str) -> int | None:
    global _ca
    if sys.platform != "darwin":
        return None
    try:
        if _ca is None:
            _ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        addr = _Addr(_fourcc(selector), _fourcc("glob"), 0)
        dev, size = ctypes.c_uint32(0), ctypes.c_uint32(4)
        err = _ca.AudioObjectGetPropertyData(
            ctypes.c_uint32(1), ctypes.byref(addr), ctypes.c_uint32(0), None, ctypes.byref(size), ctypes.byref(dev)
        )
        return int(dev.value) if err == 0 else None
    except Exception:  # noqa: BLE001
        return None


def default_input() -> int | None:
    return _default("dIn ")


def default_output() -> int | None:
    return _default("dOut")


# AVAuthorizationStatus, plus a failed query
UNKNOWN = -1
NOT_DETERMINED, RESTRICTED, DENIED, AUTHORIZED = 0, 1, 2, 3


def mic_status() -> int:
    """macOS's answer to "may NEO use the microphone?", without requesting access."""
    if sys.platform != "darwin":
        return AUTHORIZED
    try:
        import AVFoundation as av

        return int(av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeAudio))
    except Exception:  # noqa: BLE001
        return UNKNOWN


async def authorize_mic() -> None:
    """Ask once in the app that will own the stream. PortAudio can open but get zeros
    when macOS is still waiting for the app to ask for access to the microphone.
    """
    if sys.platform != "darwin" or not os.environ.get("NEO_LAUNCHED_BY_APP"):
        return
    status = mic_status()
    if status == AUTHORIZED:
        return
    if status == UNKNOWN:
        raise PermissionError("Cannot check microphone access. Check the app's AVFoundation installation.")
    if status == NOT_DETERMINED:
        import AVFoundation as av

        from neo2.core import effects

        effects.guard(effects.AUDIO, "request microphone access", via=av.AVCaptureDevice)
        loop = asyncio.get_running_loop()
        result = loop.create_future()

        def complete(allowed: bool) -> None:
            if not result.done():  # the voice may have stopped while the prompt was open
                result.set_result(allowed)

        def answered(allowed: bool) -> None:
            with suppress(RuntimeError):  # AVFoundation can reply after shutdown
                loop.call_soon_threadsafe(complete, bool(allowed))

        print("[audio] waiting for macOS microphone permission")
        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(av.AVMediaTypeAudio, answered)
        try:
            if await asyncio.wait_for(result, timeout=90):
                print("[audio] microphone permission granted")
                return
        except TimeoutError as exc:
            raise PermissionError("Waiting for microphone permission. Choose Allow in the macOS prompt.") from exc
        if mic_status() == NOT_DETERMINED:
            raise PermissionError("macOS blocked the microphone prompt. Check the app's audio input entitlement.")
    raise PermissionError("Enable this app in System Settings → Privacy & Security → Microphone, then reopen it.")
