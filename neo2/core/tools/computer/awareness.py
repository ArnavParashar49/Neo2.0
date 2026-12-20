"""Local Preview context for the active request. No history, images or model traffic.

Keep one projection of the front window, never register model element ids here.
Native AX notifications invalidate it. Refresh web views on a short deadline.
A pointed control still needs a fresh hit and the normal click_text checks.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from dataclasses import dataclass

from neo2.core.events import NeoState

_ACTIVE = {NeoState.LISTENING, NeoState.CONNECTING, NeoState.THINKING, NeoState.WORKING, NeoState.SEARCHING}
_CLICK = re.compile(
    r"^\s*(?:(?:hey\s+)?neo\b[\s,!.:-]*)?(?:please\s+)?(?:click|tap)\s+(?:on\s+)?(?:that|this)"
    r"(?:\s+(?:button|link))?[.!]?\s*$", re.I,
)
POINTED = "control under pointer"
_ACTIONABLE = {"AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXTab"}
_current: ActiveWindow | None = None


@dataclass(frozen=True)
class Window:
    pid: int
    wid: int
    generation: int | None
    sent: int


@dataclass(frozen=True)
class Control:
    label: str
    role: str
    box: tuple[float, float, float, float]

    def contains(self, x, y):
        left, top, w, h = self.box
        return left <= x < left + w and top <= y < top + h


@dataclass(frozen=True)
class View:
    window: Window
    controls: tuple[Control, ...]
    timestamp: float

    def at(self, x: float, y: float) -> Control | None:
        matches = [c for c in self.controls if c.contains(x, y)]
        # OCR often repeats the same button's caption. A second native
        # control is ambiguous, duplicate pixels of the same label are not.
        native = [c for c in matches if c.role != "OCR"]
        if len(native) == 1 and all(c.label.casefold() == native[0].label.casefold() for c in matches):
            return native[0]
        return matches[0] if len(matches) == 1 else None


def _front() -> Window | None:
    import Quartz as Q

    from neo2.core.agent.prefetch import _protected
    from neo2.core.tools.computer import ax, focus

    session = Q.CGSessionCopyCurrentDictionary()
    if not session or session.get("CGSSessionScreenIsLocked") or not ax.is_trusted():
        return None
    name, pid = ax.frontmost_app()
    if not name or not pid or _protected(name, pid) or ax.focused_is_secure():
        return None
    _, win = ax.focused_window()
    if win is None or ax.pid_of(win) != pid:
        return None
    wid = focus.front_window_id(pid, frame=ax._point_size(win))
    if not wid:
        return None
    ax._maybe_watch(pid)
    return Window(pid, wid, ax._watch_gen(pid), ax._events_sent())


def _scan(key: Window, visual: bool, cancel: threading.Event) -> tuple[Control, ...]:
    from neo2.core.tools.computer import ax, ocr, screen

    # Pin the walk to this PID even if the user changes applications before it runs.
    name, pid = ax.frontmost_app()
    if pid != key.pid or ax.pid_for_app(name) != pid or cancel.is_set():
        return ()
    _, frame, elements = ax.window_elements(name, deadline_s=0.16, cancel=cancel)
    if not frame or cancel.is_set() or _front() != key:
        return ()
    controls = [
        Control(e.title.strip()[:120], e.role, e.visible)
        for e in elements if e.enabled and e.visible and e.role in _ACTIONABLE and e.title.strip()
        and e.subrole != "AXSecureTextField"
    ]
    # Pixels only during actual screen work in a sparse window. Never keep the picture.
    if (visual and len(controls) < 2 and not any("AXSecureTextField" in (e.role, e.subrole) for e in elements)
            and screen.can_capture() and not cancel.is_set()):
        reading = ocr.read_area(frame, pid=key.pid)
        if reading:
            controls += [Control(line.text.strip()[:120], "OCR", line.box)
                         for line in reading.lines[:100] if line.text.strip()]
    return tuple(controls)


class ActiveWindow:
    def __init__(self):
        self.view: View | None = None
        self.changed = asyncio.Event()
        self.cancel = threading.Event()
        self.cancel.set()
        self.visual = False
        self.running = False
        self.pauses = 0
        self._last_pid = 0

    def start(self, events):
        global _current
        _current = self
        self.unsubscribe = events.subscribe(self.event)
        self.task = asyncio.create_task(self._loop())
        print("[preview] active window observer ready")

    def event(self, ev):
        if ev.type == "state":
            active = ev.data["state"] in _ACTIVE
            if active != self.running:
                self.running = active
                self.cancel.set()
                self.view = None
                self.visual = False
                if active:
                    self.cancel = threading.Event()
                self.changed.set()
        elif ev.type in ("tool_start", "tool_end") and self.running:
            if ev.data["name"] in {"screenshot", "look", "ax_find", "ax_tree", "click_text", "click", "scroll"}:
                self.visual = True
            self.changed.set()

    def refresh(self, cancel: threading.Event, *, only_pid: int | None = None):
        from neo2.core.decide._objc import pool
        from neo2.core.tools.computer import ax

        with pool():
            if cancel.is_set():
                return
            key = _front()
            if not key or (self.view and self.view.window != key):
                self.view = None
            if self._last_pid and (not key or key.pid != self._last_pid):
                ax.forget(self._last_pid)
                self._last_pid = 0
            if not key or (only_pid is not None and key.pid != only_pid):
                return
            self._last_pid = key.pid
            ttl = 1.0 if key.generation is not None and not self.visual else 0.24
            if self.view and time.monotonic() - self.view.timestamp < ttl:
                return
            controls = _scan(key, self.visual, cancel)
            if not cancel.is_set() and _front() == key:
                self.view = View(key, controls, time.monotonic())

    async def _loop(self):
        from neo2.core.tools.computer import ax

        while True:
            if not self.running or self.pauses:
                if self._last_pid:
                    ax.forget(self._last_pid)
                    self._last_pid = 0
                await self.changed.wait()
            self.changed.clear()
            if not self.running or self.pauses:
                continue
            try:
                await asyncio.to_thread(self.refresh, self.cancel)
            except Exception:  # noqa: BLE001 — an unavailable or busy app is looked at normally
                self.view = None
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), 0.16)

    async def close(self):
        global _current
        if _current is self:
            _current = None
        self.unsubscribe()
        self.cancel.set()
        self.view = None
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


def enabled() -> bool:
    return _current is not None


@contextlib.contextmanager
def pause_foreground():
    """The window planner reads its own window. Leave the user's new app alone."""
    observer = _current
    if observer is None:
        yield
        return
    observer.pauses += 1
    observer.cancel.set()
    observer.view = None
    observer.changed.set()
    try:
        yield
    finally:
        observer.pauses -= 1
        if not observer.pauses and observer.running:
            observer.visual = False
            observer.cancel = threading.Event()
            observer.changed.set()


def pointed(text: str) -> tuple[Window, Control] | None:
    """Only an explicit user reference. Require one visible control under the cursor."""
    from neo2.core.tools.computer import input as inp

    if not _current or not _current.running or not _CLICK.fullmatch(text.strip()):
        return None
    try:
        key = _front()
        if not key:
            return None
        view = _current.view
        if not view or view.window != key or time.monotonic() - view.timestamp > 0.35:
            view = View(key, _scan(key, True, _current.cancel), time.monotonic())
        target = view.at(*inp.mouse_position())
        if target and target.role in _ACTIONABLE and _front() == key and _current and _current.running:
            return key, target
    except Exception:  # noqa: BLE001 — ask instead of guessing
        pass
    return None


def still_pointed(target: tuple[Window, Control], element) -> bool:
    from neo2.core.tools.computer import ax
    from neo2.core.tools.computer import input as inp

    key, control = target
    try:
        x, y = inp.mouse_position()
        if not _current or not _current.running or not control.contains(x, y):
            return False
        if _front() != key or ax.click_window_at(x, y) != key.wid:
            return False
        hit = ax.hit(x, y)
        return bool(hit.pid == key.pid and not hit.sheet and hit.el is not None
                    and hit.role == control.role and ax._same(hit.el, element.ref)
                    and control.label.casefold() == hit.label.strip().casefold())
    except Exception:  # noqa: BLE001
        return False
