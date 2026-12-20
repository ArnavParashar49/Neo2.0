"""Permission preflights in the preview itself, with no audio, screenshots or agent running."""

from __future__ import annotations

import json
import time


def _read() -> tuple[bool, bool, bool, int]:
    import ApplicationServices as AS
    import Quartz as Q

    from neo2.core.voice import devices

    return (
        bool(AS.AXIsProcessTrusted()),
        bool(Q.CGPreflightPostEventAccess()),
        bool(Q.CGPreflightScreenCaptureAccess()),
        devices.mic_status(),
    )


def _request(mode: str) -> None:
    import ApplicationServices as AS
    import Quartz as Q

    from neo2.core import effects

    if mode == "accessibility" and not AS.AXIsProcessTrusted():
        effects.guard("permission", "request Accessibility", via=AS.AXIsProcessTrustedWithOptions)
        AS.AXIsProcessTrustedWithOptions({AS.kAXTrustedCheckOptionPrompt: True})
    elif mode == "screen" and not Q.CGPreflightScreenCaptureAccess():
        effects.guard("permission", "request Screen Recording", via=Q.CGRequestScreenCaptureAccess)
        Q.CGRequestScreenCaptureAccess()


def run(mode: str) -> None:
    from neo2.core.server.shell_link import inherited

    sock = inherited()
    if sock is None:
        raise RuntimeError("Open the signed NEO Preview app to check permissions")
    with sock:
        sock.settimeout(1)
        try:
            _request(mode)
            end = time.monotonic() + (100 if mode in ("accessibility", "screen") else 0)
            last = None
            while True:
                state = _read()
                ax, post, screen, mic = state
                if state != last:
                    print(f"[preview] accessibility={ax} input={post} screen={screen} mic={mic}")
                    last = state
                # A running process can keep its old AX answer until relaunched.
                if time.monotonic() >= end or (mode == "accessibility" and post) or (mode == "screen" and screen):
                    break
                time.sleep(1)
        finally:
            sock.sendall((json.dumps({"t": "shell", "action": "quit"}) + "\n").encode())
            time.sleep(3)
