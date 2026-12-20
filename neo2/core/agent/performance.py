"""Per-request Preview timings. Only bounded categories and numbers enter the core log."""
from __future__ import annotations

import asyncio
import contextvars
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps

from neo2.core import logger, runtime

log = logger(__name__)
_PHASES = frozenset({"classify", "launch", "ready", "observe", "scan", "decide", "model", "tool",
                     "verify", "predict", "recovery", "input"})
_COUNTS = frozenset({"hits", "misses", "rescans", "recovered", "rejected", "local_steps", "skipped"})
_current = contextvars.ContextVar("preview_profile", default=None)
_endpoint = contextvars.ContextVar("preview_endpoint", default=None)


@dataclass
class Trace:
    started: float = field(default_factory=time.monotonic)
    first: dict = field(default_factory=dict)
    durations: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    closed: bool = False

    def report(self, source, status, endpoint=None):
        # Spans may overlap, particularly scan vs. observation, and tool vs. input.
        out = {"source": "voice" if source == "voice" else "typed", "total_ms": _ms(time.monotonic() - self.started)}
        out["status"] = status if status in {
            "done", "stop", "chat", "quick", "agent", "confirm", "needs_user", "needs_confirm",
            "cancelled", "error", "timeout", "max_steps", "limit", "failed",
        } else "other"
        if source == "voice" and endpoint and 0 <= self.started - endpoint < 60:
            out["speech_to_route_ms"] = _ms(self.started - endpoint)
        for label, value in self.first.items():
            out[f"first_{label}_ms"] = _ms(value)
        for label, value in self.durations.items():
            out[f"{label}_ms"] = _ms(value)
        out.update(self.counts)
        return out


def _ms(value):
    return round(value * 1000, 1)


@contextmanager
def speech_ended(when):
    """Carry only a monotonic time into the task created for this utterance."""
    token = _endpoint.set(when)
    try:
        yield
    finally:
        _endpoint.reset(token)


def count(label):
    trace = _current.get()
    if trace and not trace.closed and label in _COUNTS:
        trace.counts[label] = trace.counts.get(label, 0) + 1


@contextmanager
def span(label):
    trace = _current.get()
    if trace is None or trace.closed or label not in _PHASES:
        yield
        return
    started = time.monotonic()
    if label in {"tool", "input"}:
        trace.first.setdefault(label, started - trace.started)
    key = label + "_n"
    trace.counts[key] = trace.counts.get(key, 0) + 1
    try:
        yield
    finally:
        if not trace.closed:
            trace.durations[label] = trace.durations.get(label, 0.0) + time.monotonic() - started


def timed(label):
    def decorate(fn):
        @wraps(fn)
        async def run(*args, **kw):
            with span(label):
                return await fn(*args, **kw)
        return run
    return decorate


def request(fn):
    @wraps(fn)
    async def run(*args, **kw):
        from neo2.core.config import settings

        if (runtime.library_bound() or runtime.library_mode() or not settings()._realtime_preview
                or kw.get("checkin")):
            return await fn(*args, **kw)
        trace = Trace()
        token = _current.set(trace)
        source = kw.get("source", "voice" if fn.__name__ == "command" else "typed")
        status = "error"
        try:
            reply = await fn(*args, **kw)
            status = getattr(getattr(reply, "result", None), "stopped", None) or getattr(reply, "route", "")
            return reply
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            trace.closed = True
            _current.reset(token)
            try:
                log.info("[preview-profile] %s", json.dumps(trace.report(source, status, _endpoint.get()),
                                                           separators=(",", ":")))
            except Exception:  # never let diagnostics change a tool result
                pass
    return run
