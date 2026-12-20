"""Preview's private cursor. The UI gets only positions and action kinds, never screen data."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

from neo2.core import logger

log = logger(__name__)
_BUNDLE_ID = "com.notchhub.app"
_active = False
_controller = None
_annotation = None


def enabled() -> bool:
    return _active


def installed(application, roots=None) -> bool:
    """Match an installed app by bundle ID, including renamed copies. Ignore build products."""
    import plistlib

    roots = (Path("/Applications"), Path.home() / "Applications") if roots is None else roots
    candidates = [root / "NotchHub.app" for root in roots]
    if application:
        path = Path(application)
        if any(path.is_relative_to(root) for root in roots):
            candidates.append(path)
    for app in candidates:
        try:
            with (app / "Contents/Info.plist").open("rb") as f:
                info = plistlib.load(f)
            if (isinstance(info, dict) and info.get("CFBundleIdentifier") == _BUNDLE_ID
                    and (app / "Contents/MacOS" / str(info.get("CFBundleExecutable", ""))).is_file()):
                return True
        except (OSError, ValueError, plistlib.InvalidFileException):
            continue
    return False


@dataclass(frozen=True)
class Frame:
    x: float
    y: float
    pose: str
    right: bool
    pulse: float
    alpha: float
    # During a rapid series of actions the marker is already at the input
    # point. Only the fox is interpolated. Moving the actual mouse is never necessary.
    anchor: tuple[float, float] | None = None
    kind: str = "move"

    @property
    def hotspot(self):
        return self.anchor or (self.x, self.y)


def sprite_offset(x, y, bounds, kind):
    """Point-space offset of the top-left sprite pixel, in top-down coordinates."""
    bx, by, width, height = bounds
    if width < 32 or height < 32:
        return None
    left = x + 39 > bx + width and x - bx > bx + width - x
    # The pointing paw is on row 10. Keep typing feedback above the caret.
    dy = -21 if kind in ("click", "drop", "point") else (-39 if y - by >= 39 else 7)
    dx = -37 if left else 5
    sx = min(max(x + dx, bx), bx + width - 32)
    sy = min(max(y + dy, by), by + height - 32)
    if sx <= x < sx + 32 and sy <= y < sy + 32:
        return None
    return round(sx - x), round(sy - y), left


class Motion:
    """Retarget from the last drawn position. Never delay an input to finish an animation."""

    def __init__(self):
        self.origin = self.dest = (0.0, 0.0)
        self.until = self.started = self.travel = 0.0
        self.kind = "move"

    def aim(self, x, y, kind, now, reduced=False):
        previous = self.frame(now)
        self.dest = x, y
        self.origin = (previous.x, previous.y) if previous else self.dest
        distance = math.dist(self.origin, self.dest)
        fast = previous and kind != "move" and now - self.started < 0.16
        limit = 0.055 if fast else 0.105
        self.travel = 0 if reduced or distance < 3 or kind in ("drag", "drop") else min(limit, 0.035 + distance / 10000)
        self.started = now
        self.until = now + self.travel + 1.35
        self.kind = kind
        self.reduced = reduced

    def frame(self, now) -> Frame | None:
        if now >= self.until:
            return None
        t = max(0.0, now - self.started)
        age = t - self.travel
        anchor = None if self.kind == "move" else self.dest
        pulse = (t / 0.30 if self.kind in ("click", "type", "drop") and t < 0.30
                 and not self.reduced else -1)
        right = self.dest[0] > self.origin[0]
        if age < 0:
            u = 1 - (1 - t / self.travel) ** 3
            x, y = (a + (b - a) * u for a, b in zip(self.origin, self.dest, strict=True))
            return Frame(x, y, f"run_{1 + int(t / 0.03) % 4}", right, pulse, 1, anchor, self.kind)
        pose = "sit"
        if self.reduced:
            pose = "sit"
        elif self.kind == "point":
            pose = "record_point"
        elif self.kind in ("click", "drop") and age < 0.07:
            pose = "jump_crouch"
        elif self.kind in ("click", "drop") and age < 0.36:
            pose = "record_point"
        elif self.kind == "type" and 0.05 <= age < 0.8:
            pose = ("code_type_1", "code_type_2", "code_type_3", "code_type_2")[int((age - .05) / .09) % 4]
        elif self.kind in ("drag", "type", "scroll") and age < 0.45:
            pose = "alert"
        elif 0.4 <= age < 0.62:
            pose = "sit_tail_1" if age < 0.51 else "sit_tail_2"
        elif 0.88 <= age < 0.98:
            pose = "sit_blink"
        return Frame(*self.dest, pose, right, pulse, min(1.0, (self.until - now) / 0.24), anchor, self.kind)


class Controller:
    def __init__(self, panel):
        self.loop = asyncio.get_running_loop()
        self.panel = panel
        self.motion = Motion()
        self.timer = None
        self.window = None
        self.checked = 0.0
        self.latest = 0.0

    def aim(self, x, y, action, window, issued):
        if self is not _controller or issued < self.latest:
            return
        self.latest = issued
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if window != self.window:
            self.motion = Motion()  # don't traverse unrelated windows
        self.window = window
        self.checked = 0.0
        self.motion.aim(x, y, action, issued, self.panel.reduced)
        self.tick()

    def tick(self):
        self.timer = None
        now = time.monotonic()
        frame = self.motion.frame(now)
        try:
            if frame is None:
                self.panel.hide()
                return
            if self.window and (not self.checked or now - self.checked >= .05 or frame.pose.startswith("run")):
                from neo2.core.tools.computer import ax

                if ax.click_window_at(*frame.hotspot) != self.window[0]:
                    self.motion = Motion()
                    self.panel.hide()
                    return
                self.checked = now
            self.panel.show(frame, self.window)
            moving = frame.pulse >= 0 or frame.pose.startswith("run") or frame.alpha < 1
            self.timer = self.loop.call_later(1 / 60 if moving else .05, self.tick)
        except Exception as error:  # a drawing error must never retry the input
            log.warning("[cursor] drawing stopped (%s)", type(error).__name__)
            self.panel.hide()

    def close(self):
        if self.timer is not None:
            self.timer.cancel()
        self.panel.close()


def start() -> None:
    """Called on the Preview core's Cocoa thread, never by a model or SDK tool."""
    global _active, _controller
    if _active:
        return
    _active = True
    try:
        from neo2.core.tools.computer._cursor_panel import CursorPanel

        panel = CursorPanel()
        _controller = Controller(panel)
        log.info("[preview] independent cursor ready (%s)", "NotchHub fox" if panel.fox else "arrow")
    except Exception as error:
        # Even with a broken renderer, never fall back to taking the user's mouse.
        log.warning("[cursor] overlay unavailable (%s)", type(error).__name__)


def stop() -> None:
    global _active, _controller
    clear_annotation()
    old, _controller = _controller, None
    if old:
        old.close()
    _active = False


def overlay_id():
    return _controller.panel.number if _controller else None


def annotation_id():
    return _annotation.number if _annotation else None


def clear_annotation(panel=None):
    global _annotation
    if _annotation and (panel is None or panel is _annotation):
        old, _annotation = _annotation, None
        old.close()


def annotate():
    """One temporary annotation at a time. Only the core's Cocoa loop can create one."""
    global _annotation
    if not _controller or not _active or asyncio.get_running_loop() is not _controller.loop:
        return None
    from neo2.core.tools.computer._annotation_panel import AnnotationPanel

    clear_annotation()
    _annotation = AnnotationPanel()
    return _annotation


def point(x, y, kind="click") -> None:
    ctl = _controller
    if ctl and math.isfinite(x) and math.isfinite(y):
        from neo2.core.tools.computer import background

        target = background.current()
        window = (target.wid, target.frame) if target else None
        # Keep AppKit hit tests on the Cocoa thread, off the input critical path.
        with contextlib.suppress(RuntimeError):  # a worker can finish during shutdown
            ctl.loop.call_soon_threadsafe(ctl.aim, x, y, kind, window, time.monotonic())
