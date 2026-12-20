"""A replaceable multimodal observation and change history for one verified Preview window."""
from __future__ import annotations

import asyncio
import contextlib
import io
import re
import threading
import time
from dataclasses import dataclass

from neo2.core import effects, logger
from neo2.core.agent import performance, prefetch
from neo2.core.agent.registry import fence
from neo2.core.config import settings
from neo2.core.providers.base import Message

log = logger(__name__)


def signature(items):
    # New AX ids and ticking clocks alone don't prove that an input took effect.
    return tuple((e.role, e.title, e.value, e.enabled, e.visible,
                  (e.w, e.h) if e.role == "AXImage" else ()) for e in items
                 if not (e.role == "AXStaticText" and _TICK.fullmatch((e.title or e.value).strip())))


_TICK = re.compile(r"(?:\d{1,2}:){1,2}\d{2}(?:[.]\d{1,3})?|[.]\d{1,3}")


def fingerprint(image):
    """Small, in-memory colour map. Cursor noise should not restart a model decision."""
    from PIL import Image

    return image.resize((48, 30), Image.Resampling.BOX).convert("RGB").tobytes()


def _difference(before, after):
    if not before or not after or len(before) != len(after) or before == after:
        return 0
    return sum(abs(a - b) > 22 for a, b in zip(before, after, strict=True)) / len(after)


def _delta(previous, current, pixels):
    """Count changes without retaining screenshots, old ids or old field contents in a prompt."""
    if previous is None:
        return ""
    old, new = set(previous), set(current)
    if old == new and pixels < .012:
        return ""
    return (f"Changed since the previous view: {len(new - old)} new or updated elements, "
            f"{len(old - new)} replaced or removed" +
            (f", {pixels:.0%} visual change" if pixels else "") + ".")


@dataclass
class Frame:
    window: object
    items: list
    picture: prefetch.Picture | None
    sampled: float
    visual: bool
    state: tuple
    pixels: bytes = b""
    delta: str = ""

    def release(self):
        if self.picture:
            prefetch._let_go(self.picture.shot)
            self.picture = None


class LiveView:
    """One reader, no backlog. A completed gesture invalidates even an in-flight read."""

    def __init__(self, window, lookup, read, *, visual=False):
        self.window = window
        self.lookup = lookup
        self.read = read
        self.visual = visual
        self.latest: Frame | None = None
        self.wake = asyncio.Event()
        self.ready = asyncio.Event()
        self.stop = threading.Event()
        self.read_cancel = threading.Event()
        self.epoch = self.scans = self.changes = 0
        self.prior = None
        self.failed = False
        self.task = None
        self.prior_pixels = b""
        self.source = self.starting = None
        self.tried_stream = False
        self.session = self.sending = self.approved = None
        self.sent = None
        self.next_update = 0.
        self.updates = self.stream_frames = 0

    def start(self):
        self.task = asyncio.create_task(self._run())

    def invalidate(self):
        self.epoch += 1
        if self.source:
            self.source.invalidate()
        # A walk in the old epoch can't be consumed. Release the worker now
        # instead of waiting for a large accessibility tree to hit its deadline.
        self.read_cancel.set()
        self.read_cancel = threading.Event()
        self._discard()
        self.wake.set()

    def _begin_capture(self, window):
        """Start in parallel with the first one-shot look. No permission prompt or display capture."""
        if self.tried_stream:
            return
        self.tried_stream = True
        from neo2.core.tools.computer.window_stream import WindowStream

        loop = asyncio.get_running_loop()
        stream = WindowStream.for_window(window, lambda: loop.call_soon_threadsafe(self.wake.set))
        if stream:
            self.source = stream
            self.starting = asyncio.create_task(self._launch(stream))

    async def _launch(self, stream):
        try:
            await asyncio.to_thread(stream.start)
        except (Exception, effects.EffectRefused) as exc:
            stream.stop()
            if self.source is stream:
                self.source = None
            log.info("[preview] using single-window snapshots (%s)", type(exc).__name__)

    def _picture(self, current, stream):
        """Return a fresh clickable image and a visual summary, both for the same instant."""
        if stream:
            with contextlib.suppress(Exception):
                capture = stream.capture()
                if capture:
                    summary = fingerprint(capture.frame.image)
                    pic = prefetch._mapped_picture(capture, current.pid, current.wid)
                    if pic:
                        return pic, summary, True
        pic = prefetch._picture(current.pid, window_id=current.wid)
        if pic:
            from PIL import Image

            with contextlib.suppress(Exception), Image.open(io.BytesIO(pic.image.data)) as img:
                return pic, fingerprint(img), False
        return pic, b"", False

    def scene_changed(self):
        return bool(self.latest and _difference(self.prior_pixels, self.latest.pixels) >= .16)

    def attach(self, provider, frame):
        """Enable optional provider updates after the planner has cleared its first visual input."""
        from neo2.core.tools.computer.window_stream import enabled

        if (self.stop.is_set() or not self.visual or not frame.picture or not self._matches(frame.window)
                or settings().cloud_eyes == "off" or not enabled()):
            return
        if self.session:
            return self.session if self.approved == frame.window else None
        if callable(getattr(type(provider), "preview_screen_session", None)):
            with contextlib.suppress(Exception):
                self.session = provider.preview_screen_session()
                self.sent = (None, b"")
                if self.session:
                    self.approved = frame.window
                    self._publish(frame)
                    return self.session

    async def detach(self):
        """Revoke the old document before waiting for pending local OCR."""
        session, sending = self.session, self.sending
        self.session = self.sending = self.approved = self.sent = None
        self.next_update = 0.
        if sending:
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)
        if session:
            with contextlib.suppress(Exception):
                async with asyncio.timeout(1):
                    await session.close()

    def _publish(self, frame):
        # No backlog: the next scan picks up the latest state after a slow update.
        if (not self.session or frame.window != self.approved or not frame.picture or self.stop.is_set()
                or time.monotonic() < self.next_update or (self.sending and not self.sending.done())
                or settings().cloud_eyes == "off"):
            return
        prior, pixels = self.sent
        delta = _delta(prior, frame.state, _difference(pixels, frame.pixels)) if prior is not None else "Initial view."
        if not delta:
            return
        self.next_update = time.monotonic() + .28
        labels = [f"{e.role}: {(e.title or e.value)[:80]}" for e in frame.items
                  if e.visible and (e.title or e.value) and e.subrole != "AXSecureTextField"]
        msg = Message.user("Background observation, for context only. " + delta + "\n" +
                           fence("screen", "\n".join(labels[:30])), [frame.picture.image])
        self.sending = asyncio.create_task(self._send(msg, frame, self.epoch, self.session))

    async def _send(self, msg, frame, epoch, session):
        try:
            current = await asyncio.to_thread(self.lookup)
            if (self.stop.is_set() or epoch != self.epoch or frame.window != current or not self.visual
                    or current != self.approved or session is not self.session
                    or settings().cloud_eyes == "off" or time.monotonic() - frame.sampled > .6):
                return
            async with asyncio.timeout(1):
                await session.observe(msg)
            if session is not self.session:
                return
            self.sent = (frame.state, frame.pixels)
            self.updates += 1
        except Exception as exc:
            # The regular, explicitly requested view remains available on the next model turn.
            log.info("[preview] skipped screen update (%s)", type(exc).__name__)

    def _discard(self):
        if self.latest:
            self.latest.release()
            self.latest = None
        self.ready.clear()

    def _matches(self, window):
        return window and (window.pid, window.wid) == (self.window.pid, self.window.wid)

    async def _run(self):
        missing_since = None
        last_window = self.window
        try:
            while not self.stop.is_set():
                self.wake.clear()
                epoch, visual, cancel = self.epoch, self.visual, self.read_cancel
                current = await asyncio.to_thread(self.lookup)
                if cancel.is_set():
                    continue
                if current is None:
                    # A renderer swap can briefly remove the focused AX node.
                    # Drop stale content and wait only for the original binding.
                    # A different window still ends the stream immediately.
                    self._discard()
                    missing_since = missing_since or time.monotonic()
                    if time.monotonic() - missing_since < 0.45:
                        await asyncio.sleep(0.04)
                        continue
                if not self._matches(current):
                    self.failed = True
                    break
                if current != last_window and self.source:
                    # A queued native sample identifies a window, not its tab.
                    self.source.invalidate()
                last_window = current
                start = time.monotonic()
                reads = [asyncio.to_thread(self.read, current, cancel)]
                if visual:
                    self._begin_capture(current)
                    reads.append(asyncio.to_thread(self._picture, current, self.source))
                with performance.span("scan"):
                    got = await asyncio.gather(*reads, return_exceptions=True)
                self.scans += 1
                pic, pixels, streamed = got[1] if visual and isinstance(got[1], tuple) else (None, b"", False)
                self.stream_frames += int(streamed)
                try:
                    if self.stop.is_set() or epoch != self.epoch:
                        continue
                    after = await asyncio.to_thread(self.lookup)
                    if after is not None and not self._matches(after):
                        self._discard()
                        break
                    if after != current or epoch != self.epoch:
                        self._discard()
                        continue
                    if not isinstance(got[0], list) and pic is None:
                        self._discard()
                        missing_since = missing_since or time.monotonic()
                        if time.monotonic() - missing_since >= 0.45:
                            break
                        await asyncio.sleep(0.04)
                        continue
                    missing_since = None
                    items = got[0] if isinstance(got[0], list) else []
                    state = signature(items)
                    self._discard()
                    self.latest = Frame(current, items, pic, start, visual, state, pixels)
                    pic = None  # now owned by the frame
                    self._publish(self.latest)
                    self.ready.set()
                finally:
                    if pic:
                        prefetch._let_go(pic.shot)
                # Poll toolkits without notifications too. A gesture wakes this immediately.
                delay = max(0.018, (0.22 if visual else 0.12) - (time.monotonic() - start))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.wake.wait(), delay)
        except Exception as exc:
            log.info("[preview] window reader stopped (%s)", type(exc).__name__)
        finally:
            if self.source:
                self.source.stop()
            self.failed = True
            self.ready.set()

    async def take(self, *, visual, changed=False):
        """Hand off one validated view. Give delayed UI updates a bounded chance to land."""
        if visual != self.visual:
            self.visual = visual
            if not visual and self.source:
                self.source.stop()
                self.source = None
                self.tried_stream = False
            self.invalidate()
        until = time.monotonic() + (0.21 if changed else 0.28)
        while not self.failed:
            if not self.latest:
                self.wake.set()
                await self.ready.wait()
                continue
            frame, self.latest = self.latest, None
            self.ready.clear()
            now = time.monotonic()
            loading = not any(e.title or e.value for e in frame.items if e.role not in {"AXWindow", "AXWebArea"})
            pixels = _difference(self.prior_pixels, frame.pixels)
            unchanged = changed and frame.state == self.prior and pixels < .012
            if now < until and (now - frame.sampled > 0.45 or ((loading or unchanged) and not frame.picture)):
                frame.release()
                await asyncio.sleep(0.018)
                self.wake.set()
                continue
            frame.delta = _delta(self.prior, frame.state, pixels)
            if frame.state != self.prior or pixels >= .012:
                self.changes += 1
            self.prior = frame.state
            self.prior_pixels = frame.pixels
            return frame
        return None

    async def close(self):
        self.stop.set()
        if self.source:
            self.source.stop()
        self.read_cancel.set()
        self.wake.set()
        self._discard()
        await self.detach()
        if self.task:
            await self.task
        if self.starting:
            await self.starting
        self.source = self.starting = self.prior = None
        self.prior_pixels = b""
        self._discard()
