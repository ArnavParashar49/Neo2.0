"""Identify Preview's isolated browser, which macOS can attribute to the NEO app.

The browser connection supplies exactly one PID before any page opens. The OS
must independently confirm this core launched that process. No renderer, driver,
other child, user profile, or restarted process inherits this identity.
"""
from __future__ import annotations

import asyncio
import ctypes
import os
import threading
from dataclasses import dataclass
from typing import Any

from neo2.core import runtime
from neo2.core.config import settings
from neo2.core.tools.computer import focus


@dataclass
class _Registration:
    browser: Any
    pid: int = 0
    identity: tuple[int, int, int] | None = None


_current: _Registration | None = None
_lock = threading.Lock()
_LIVE_STATES = {2, 3, 4}  # Darwin sys/proc.h: SRUN, SSLEEP, SSTOP


def _preview() -> bool:
    return (not runtime.library_bound() and not runtime.library_mode()
            and getattr(settings(), "_realtime_preview", False))


def _identity(pid: int) -> tuple[int, int, int] | None:
    """Parent PID and microsecond start time from one kernel snapshot."""
    lib = focus._proclib()
    if lib is None or not 1 < pid < 2**31:
        return None
    info = focus._BSDInfo()
    size = ctypes.sizeof(info)
    if lib.proc_pidinfo(pid, focus._PROC_PIDTBSDINFO, 0, ctypes.byref(info), size) != size:
        return None
    if (info.pbi_pid != pid or info.pbi_uid != os.getuid() or info.pbi_status not in _LIVE_STATES
            or not info.pbi_start_tvsec
            or info.pbi_start_tvusec >= 1_000_000 or info.pbi_ppid <= 1):
        return None
    return info.pbi_ppid, info.pbi_start_tvsec, info.pbi_start_tvusec


def _launched_here(parent: int) -> bool:
    # A driver may sit between the core and the browser. Parentage alone
    # never grants access, even for a direct child of this process.
    for _ in range(8):
        if parent == os.getpid():
            return True
        info = _identity(parent)
        if not info:
            break
        parent = info[0]
    return False


def revoke(browser=None) -> None:
    """Revoke this launch, including a pending registration, prior to shutdown."""
    global _current
    with _lock:
        if browser is None or (_current and _current.browser is browser):
            _current = None


async def register(browser) -> bool:
    """Called once, immediately after the isolated launch and before creating a context."""
    global _current
    pending = _Registration(browser)
    with _lock:
        _current = pending
    try:
        if not _preview() or not browser.is_connected() or browser.contexts:
            return False
        browser.once("disconnected", lambda *_: revoke(browser))
        async with asyncio.timeout(2):
            session = await browser.new_browser_cdp_session()
            try:
                result = await session.send("SystemInfo.getProcessInfo")
                pids = [p["id"] for p in result["processInfo"] if p["type"] == "browser"]
                if len(pids) != 1 or type(pids[0]) is not int:
                    return False
                pid = pids[0]
                from neo2.core.decide import media

                if pid in media._self_family():
                    return False
                identity = _identity(pid)
                if not identity or not _launched_here(identity[0]):
                    return False
            finally:
                async with asyncio.timeout(.5):
                    await session.detach()
        # A disconnect, shutdown or subsequent launch during the CDP round
        # trip invalidates the pending registration before it can be published.
        if not browser.is_connected() or not _preview() or _identity(pid) != identity:
            return False
        with _lock:
            if _current is not pending:
                return False
            pending.pid, pending.identity = pid, identity
        return True
    except Exception:  # noqa: BLE001 - no proof means the ordinary NEO protection remains
        return False
    finally:
        if not pending.pid:
            with _lock:
                if _current is pending:
                    _current = None


def owns(pid: int) -> bool:
    """Recheck on the calling thread before distinguishing a browser from NEO's UI."""
    global _current
    with _lock:
        entry = _current
        if not entry or not entry.identity or entry.pid != pid:
            return False
    try:
        valid = _preview() and entry.browser.is_connected() and _identity(pid) == entry.identity
    except Exception:  # noqa: BLE001 - inaccessible or stale process
        valid = False
    with _lock:
        if _current is not entry:
            return False
        if not valid:
            _current = None
        return valid
