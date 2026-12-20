"""One task, one Mac window. This is a local capability, never a tool argument."""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, field

import Quartz as Q

from neo2.core.decide._objc import pooled

SAVED = object()
LAUNCH = object()
LOST = "I can't verify that same window anymore. I paused without switching apps."

@dataclass
class _Binding:
    """One job's capability shared with its registry and provider subtasks."""
    target: Target | None


_current: ContextVar[_Binding | None] = ContextVar("neo_window", default=None)


def current():
    binding = _current.get()
    return binding.target if binding else None


def follow(previous, next_target):
    """Commit a verified transition after closing the previous window reader."""
    binding = _current.get()
    if (not binding or binding.target is not previous or previous is None
            or next_target.pid != previous.pid or next_target.app != previous.app):
        return False
    binding.target = next_target
    return True


@contextlib.contextmanager
def using(target):
    from neo2.core.tools.computer import awareness

    token = _current.set(_Binding(target))
    try:
        with awareness.pause_foreground() if target else contextlib.nullcontext():
            yield
    finally:
        _current.reset(token)


def _window(pid):
    from neo2.core.tools.computer import ax

    root = ax._app_el(pid)
    v = ax._attrs(root, ("AXFocusedWindow", "AXMainWindow"))
    win = v.get("AXFocusedWindow") or v.get("AXMainWindow")
    if win is None:
        choices = ax._seq(ax._attr(root, "AXWindows"))
        if len(choices) == 1:
            win = choices[0]
    return win


@dataclass(frozen=True)
class Target:
    app: str
    pid: int
    wid: int
    ref: object = field(repr=False)
    frame: tuple[float, float, float, float]

    def owns(self, el):
        from neo2.core.tools.computer import ax

        return bool(el is not None and ax.pid_of(el) == self.pid and (
            ax._same(el, self.ref) or ax._same(ax._attr(el, "AXWindow"), self.ref)
        ))

    def focus(self):
        from neo2.core.tools.computer import ax

        el = ax._attr(ax._app_el(self.pid), "AXFocusedUIElement")
        return el if self.owns(el) else None

    def contains(self, x, y):
        left, top, width, height = self.frame
        return left <= x < left + width and top <= y < top + height

    @pooled
    def valid(self):
        from neo2.core.tools.computer import ax, focus, gates

        session = Q.CGSessionCopyCurrentDictionary()
        if (not session or session.get("CGSSessionScreenIsLocked") or not ax.is_trusted()
                or ax.is_neo(self.pid, self.app) or gates._protected(self.app, self.pid)):
            return False
        win = _window(self.pid)
        if win is None or not ax._same(win, self.ref) or ax.pid_of(win) != self.pid:
            return False
        if (ax._point_size(win) != self.frame or ax._attr(win, "AXMinimized")
                or focus.front_window_id(self.pid, frame=self.frame) != self.wid):
            return False
        el = ax._attr(ax._app_el(self.pid), "AXFocusedUIElement")
        return el is None or (self.owns(el) and not ax.secure(el))

    def require(self):
        from neo2.core.tools.computer import ax

        if not self.valid():
            raise ax.OffLimits(LOST)

    def check_point(self, x, y):
        from neo2.core.tools.computer import ax

        self.require()
        if not self.contains(x, y):
            raise ax.OffLimits(LOST)
        hit = ax.hit(x, y)
        if hit.pid != self.pid or hit.sheet or not ax._same(hit.window, self.ref):
            raise ax.OffLimits("I couldn't verify that control in the selected window.")
        return hit


@pooled
def bind(app, pid=0, wid=0):
    """Resolve a running app exactly once. Never use a substring or a stale global app name."""
    from neo2.core.tools.computer import ax, focus, gates

    if not pid:
        want = app.casefold().removesuffix(".app")
        matches = {(n, p) for n, p in focus.pid_running(want)
                   if n.casefold() == want and ax.regular(p)}
        if len(matches) != 1:
            return None
        app, pid = matches.pop()
    if not pid or ax.is_neo(pid, app) or gates._protected(app, pid) or not ax.is_trusted():
        return None
    ref = _window(pid)
    if ref is None:
        return None
    frame = ax._point_size(ref)
    if min(frame[2:]) <= 0:
        return None
    number = wid or focus.front_window_id(pid, frame=frame)
    if not number:
        return None
    target = Target(app, pid, number, ref, frame)
    return target if target.valid() else None
