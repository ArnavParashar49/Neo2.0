"""NEO Preview must obtain microphone access before opening the stream. No real devices."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

from neo2.core.voice import devices, mic_check


@pytest.fixture
def mac(monkeypatch):
    audio = pytest.importorskip("neo2.core.voice.audio")
    calls = []

    class Capture:
        status = devices.NOT_DETERMINED
        answer = devices.AUTHORIZED

        @classmethod
        def authorizationStatusForMediaType_(cls, media):
            assert media == "soun"
            return cls.status

        @classmethod
        def requestAccessForMediaType_completionHandler_(cls, media, callback):
            assert media == "soun"
            calls.append("prompt")
            cls.status = cls.answer
            thread = threading.Thread(target=callback, args=(cls.status == devices.AUTHORIZED,))
            thread.start()
            thread.join()

    av = SimpleNamespace(AVCaptureDevice=Capture, AVMediaTypeAudio="soun")
    monkeypatch.setitem(sys.modules, "AVFoundation", av)
    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setenv("NEO_LAUNCHED_BY_APP", "1")
    settings = SimpleNamespace(wake_word=True)
    monkeypatch.setattr(audio, "settings", lambda: settings)
    voice = audio.OnDemandMic()
    voice.mic = SimpleNamespace(start=lambda: calls.append("open"), stop=lambda: calls.append("stop"))
    return SimpleNamespace(voice=voice, calls=calls, settings=settings, capture=Capture)


def test_app_requests_permission_before_wake_stream(mac):
    asyncio.run(mac.voice._mic_begin())
    assert mac.calls == ["prompt", "open"]
    asyncio.run(devices.authorize_mic())
    assert mac.calls == ["prompt", "open"]


def test_manual_wake_defers_request_and_retries_after_settings_change(mac):
    async def run():
        mac.settings.wake_word = False
        mac.capture.answer = devices.DENIED
        await mac.voice._mic_begin()
        assert mac.calls == []
        assert not await mac.voice._mic_on("ui")
        assert mac.calls == ["prompt"]
        mac.capture.status = devices.AUTHORIZED
        assert await mac.voice._mic_on("ui")
        assert mac.calls == ["prompt", "open"]

    asyncio.run(run())


@pytest.mark.parametrize("status", [devices.DENIED, devices.RESTRICTED, devices.UNKNOWN])
def test_blocked_access_never_opens_stream(mac, status):
    mac.capture.status = status
    with pytest.raises(PermissionError):
        asyncio.run(mac.voice._mic_begin())
    assert mac.calls == []


def test_missing_entitlement_is_not_reported_as_user_refusal(mac):
    mac.capture.answer = devices.NOT_DETERMINED
    with pytest.raises(PermissionError, match="entitlement"):
        asyncio.run(mac.voice._mic_begin())
    assert mac.calls == ["prompt"]


def test_shutdown_during_prompt_never_opens_stream(mac, monkeypatch):
    async def request():
        mac.voice._mic_end()

    monkeypatch.setattr(devices, "authorize_mic", request)
    asyncio.run(mac.voice._mic_begin())
    assert mac.calls == ["stop"]


def test_mic_check_distinguishes_silence_from_a_missed_wake():
    reading = mic_check.Reading()
    assert "No microphone frames" in reading.result()
    reading.add(0, None)
    assert "silence" in reading.result()
    reading.add(0.0001, None)
    assert "very low" in reading.result()
    reading.add(0.02, "stop")
    assert "didn’t recognize" in reading.result()
    reading.add(0.01, "wake_final")
    reading.add(0, None)
    assert reading.woke and reading.nonzero == 3 and reading.peak == 0.02
    assert "I heard" in reading.result()


def test_switching_off_during_the_prompt_keeps_mic_parked(mac, monkeypatch):
    async def request():
        mac.settings.wake_word = False

    monkeypatch.setattr(devices, "authorize_mic", request)
    asyncio.run(mac.voice._mic_begin())
    assert mac.voice._mic_parked and not mac.calls


def test_mic_check_never_downloads_a_model(monkeypatch, tmp_path):
    from neo2.core.voice import wake

    monkeypatch.setitem(sys.modules, "vosk", SimpleNamespace(SetLogLevel=lambda _: None))
    monkeypatch.setattr(wake, "settings", lambda: SimpleNamespace(models_dir=tmp_path))
    monkeypatch.setattr(wake, "ensure_model", lambda: pytest.fail("unexpected download"))
    with pytest.raises(FileNotFoundError, match="wake model"):
        wake.WakeSpotter(offline=True)


def test_mic_check_stops_and_discards_frames_on_wake_failure(monkeypatch):
    audio = pytest.importorskip("neo2.core.voice.audio")
    from neo2.core.voice import wake

    calls = []
    mic = SimpleNamespace(
        start=lambda: calls.append("open"),
        stop=lambda: calls.append("close"),
        drain=lambda: calls.append("discard"),
        q=SimpleNamespace(get=lambda timeout: bytes(640)),
    )

    def fail(frame):
        raise RuntimeError("detector error")

    monkeypatch.setattr(audio, "Mic", lambda: mic)
    monkeypatch.setattr(wake, "WakeSpotter", lambda *, offline: SimpleNamespace(feed=fail))
    with pytest.raises(RuntimeError, match="detector error"):
        mic_check._measure(lambda _: None)
    assert calls == ["open", "close", "discard"]
