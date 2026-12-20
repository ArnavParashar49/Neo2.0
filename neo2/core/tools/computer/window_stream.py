"""Preview-only, one-window ScreenCaptureKit stream. No audio, disk, or display fallback."""
from __future__ import annotations

import contextlib
import math
import threading
import time

import Quartz as Q
from PIL import Image

from neo2.core import effects, runtime
from neo2.core.config import settings
from neo2.core.decide._objc import pooled
from neo2.core.tools.computer import background, sck, screen

_output_cls = None
_output_lock = threading.Lock()


def enabled():
    cfg = settings()
    return (not runtime.library_mode() and not runtime.library_bound()
            and getattr(cfg, "_realtime_preview", False) and cfg.preview_screen
            and ("sck_stream" not in cfg.model_fields_set or cfg.sck_stream))


def _delegate(objc):
    """The protocol supplies the exact native method signature."""
    global _output_cls
    with _output_lock:
        if _output_cls is None:
            from Foundation import NSObject

            class NEOWindowFrames(NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
                def stream_didOutputSampleBuffer_ofType_(self, stream, buf, kind):  # noqa: N802
                    with objc.autorelease_pool(), contextlib.suppress(Exception):
                        callback = self._accept
                        if callback:
                            callback(buf, int(kind))

            _output_cls = NEOWindowFrames
        return _output_cls.alloc().init()


def _copy(pb, size):
    if (Q.CVPixelBufferGetPixelFormatType(pb) != sck._BGRA or
            (Q.CVPixelBufferGetWidth(pb), Q.CVPixelBufferGetHeight(pb)) != size):
        return None
    if Q.CVPixelBufferLockBaseAddress(pb, 1):
        return None
    try:
        row = Q.CVPixelBufferGetBytesPerRow(pb)
        raw = Q.CVPixelBufferGetBaseAddress(pb).as_buffer(row * size[1])
        # BGRX to RGB copies the pixels while the callback's buffer is still locked.
        return Image.frombytes("RGB", size, raw, "raw", "BGRX", row)
    finally:
        Q.CVPixelBufferUnlockBaseAddress(pb, 1)


class WindowStream:
    """The newest complete frame only. The worker rechecks ownership and geometry before use."""

    def __init__(self, target, wake):
        self.target = target
        self.wake = wake
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.sample = self.stream = self.out = self.queue = None
        self.since = time.monotonic()

    @classmethod
    def for_window(cls, window, wake):
        bound = background.current()
        if bound and (bound.pid, bound.wid) == (window.pid, window.wid) and enabled():
            return cls(bound, wake)
        return None

    @pooled
    def start(self):
        if self.stopped.is_set() or not screen.can_capture() or not self.target.valid():
            raise sck.Failed("No eligible window")
        sc = sck._framework()
        effects.guard("capture", "stream the approved Preview window", via=sc.SCStream)
        import CoreMedia as cm
        import objc

        from neo2.core.tools.camera.capture import _dispatch_queue

        target = self.target
        content = sck._content_now(time.monotonic() + .8)
        win = next((w for w in content.windows() if w.windowID() == target.wid
                    and w.owningApplication() and w.owningApplication().processID() == target.pid), None)
        if win is None or not target.valid():
            raise sck.Failed("The selected window changed")
        flt = sc.SCContentFilter.alloc().initWithDesktopIndependentWindow_(win)
        _, _, w, h = target.frame
        k = min(sck._filter_scale(sc, flt) or 1., screen._MAX_W / max(w, h), math.sqrt(screen._MAX_AREA / (w*h)))
        size = (round(w*k), round(h*k))
        cfg = sck._config(sc, *size, None)
        cfg.setIgnoreShadowsSingleWindow_(True)
        cfg.setCapturesAudio_(False)
        cfg.setQueueDepth_(3)
        cfg.setMinimumFrameInterval_(cm.CMTimeMake(1, 10))
        stream = sc.SCStream.alloc().initWithFilter_configuration_delegate_(flt, cfg, None)
        kind = sc.SCStreamOutputTypeScreen

        def accept(buf, output):
            if output != kind or self.stopped.is_set():
                return
            meta = cm.CMSampleBufferGetSampleAttachmentsArray(buf, False)
            if not meta or meta[0].get(sc.SCStreamFrameInfoStatus) != sc.SCFrameStatusComplete:
                return
            # Host clock timestamps exclude queued frames from before a gesture.
            stamp = cm.CMTimeGetSeconds(cm.CMSampleBufferGetPresentationTimeStamp(buf))
            if not self.since < stamp <= time.monotonic():
                return
            pb = cm.CMSampleBufferGetImageBuffer(buf)
            if pb is not None and (img := _copy(pb, size)) is not None:
                self.offer(stamp, img)

        out = _delegate(objc)
        out._accept = accept
        queue = _dispatch_queue(objc, b"neo.preview.window")
        ok, _ = stream.addStreamOutput_type_sampleHandlerQueue_error_(out, kind, queue, None)
        if not ok:
            out._accept = None
            raise sck.Failed("Window stream output unavailable")

        def started(err):
            if err is not None:
                self.stop()
            elif self.stopped.is_set():
                with contextlib.suppress(Exception):
                    stream.stopCaptureWithCompletionHandler_(lambda error: None)

        with self.lock:
            if self.stopped.is_set():
                out._accept = None
                return
            self.stream, self.queue, self.out = stream, queue, out
            stream.startCaptureWithCompletionHandler_(started)

    def offer(self, stamp, image):
        with self.lock:
            if self.stopped.is_set() or stamp <= self.since or (self.sample and self.sample[0] >= stamp):
                return
            notify = not self.sample
            self.sample = stamp, image
        if notify:
            self.wake()

    def invalidate(self):
        with self.lock:
            self.sample = None
            self.since = time.monotonic()

    @pooled
    def capture(self):
        with self.lock:
            sample, self.sample = self.sample, None
        if not sample or self.stopped.is_set() or not screen.can_capture():
            return None
        stamp, image = sample
        if stamp <= self.since or time.monotonic() - stamp > .35:
            return None
        t = self.target
        bounds, stack = screen._window_bounds(t.wid), screen._window_stack(t.wid)
        if not stack or stack[0] != t.pid or bounds != t.frame or not t.valid():
            return None
        x, y, w, h = bounds
        if abs(image.height - image.width * h/w) > 2:
            return None
        frame = screen.Frame(image, x, y, w / image.width, t=stamp, window_id=t.wid, pid=t.pid,
                             backend="sck", covered=screen._overlaps(stack[1], bounds))
        return screen.render(frame, "window", detail="high")

    def stop(self):
        with self.lock:
            self.stopped.set()
            stream, self.stream = self.stream, None
            if self.out is not None:
                self.out._accept = None
            self.sample = self.out = self.queue = None
        if stream:
            with contextlib.suppress(Exception):
                stream.stopCaptureWithCompletionHandler_(lambda error: None)
