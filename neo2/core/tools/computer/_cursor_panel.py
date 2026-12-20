"""Nonactivating macOS surface for the Preview cursor. Main thread only."""

import AppKit as A
import Quartz as Q

from neo2.core.tools.computer import cursor

_R = 52


def _color(rgb, alpha=1.0):
    return A.NSColor.colorWithSRGBRed_green_blue_alpha_(
        (rgb >> 16) / 255, (rgb >> 8 & 255) / 255, (rgb & 255) / 255, alpha,
    )


def _sprite(name, mirror):
    from neo2.core.tools.computer._notch_fox import FRAMES, PALETTE

    image = A.NSImage.alloc().initWithSize_((32, 32))
    image.lockFocus()
    try:
        for key, rgb in PALETTE.items():
            path = A.NSBezierPath.bezierPath()
            for row, line in enumerate(FRAMES[name]):
                for col, pixel in enumerate(line):
                    if pixel == key:
                        path.appendBezierPathWithRect_(((2 * (15 - col if mirror else col), 30 - 2 * row), (2, 2)))
            _color(rgb).setFill()
            path.fill()
    finally:
        image.unlockFocus()
    return image


def _circle(radius):
    return A.NSBezierPath.bezierPathWithOvalInRect_(((_R - radius, _R - radius), (2 * radius, 2 * radius)))


class NeoPrivateCursorView(A.NSView):
    def isOpaque(self):
        return False

    def hitTest_(self, point):
        return None

    def drawRect_(self, rect):
        A.NSRectFillUsingOperation(rect, A.NSCompositingOperationClear)
        frame = self.current
        if frame is None:
            return
        if frame.pulse >= 0 and not self.reduced:
            ring = _circle(5 + 14 * frame.pulse)
            ring.setLineWidth_(2)
            _color(0xFF883A if self.fox else 0x428BFF, 0.85 * (1 - frame.pulse)).setStroke()
            ring.stroke()
        if self.fox:
            # Keep the actual hot spot visible even on top of a tiny checkbox.
            _color(0x26211F).setFill()
            _circle(4.2).fill()
            _color(0xFFFFFF).setFill()
            _circle(3.4).fill()
            _color(0xF27E29).setFill()
            _circle(2.1).fill()
            if self.placement is None:
                return
            dx, dy, left = self.placement
            pose = "sit" if self.reduced else frame.pose
            key = (pose, frame.right if pose.startswith("run_") else left)
            if key not in self.images:
                self.images[key] = _sprite(*key)
            image = self.images[key]
            origin = (_R + dx, _R - dy - 32)
        else:
            arrow = A.NSCursor.arrowCursor()
            image, hot = arrow.image(), arrow.hotSpot()
            origin = (_R - hot.x, _R + hot.y - image.size().height)
        A.NSGraphicsContext.saveGraphicsState()
        try:
            if self.fox:
                A.NSGraphicsContext.currentContext().setImageInterpolation_(A.NSImageInterpolationNone)
            shadow = A.NSShadow.alloc().init()
            shadow.setShadowOffset_((0, -1))
            shadow.setShadowBlurRadius_(2)
            shadow.setShadowColor_(_color(0, 0.38))
            shadow.set()
            image.drawAtPoint_fromRect_operation_fraction_(origin, A.NSZeroRect, A.NSCompositingOperationSourceOver, 1)
        finally:
            A.NSGraphicsContext.restoreGraphicsState()


class NeoPrivateCursorPanel(A.NSPanel):
    def constrainFrameRect_toScreen_(self, rect, screen):
        # Keep the panel's transparent margin offscreen at display edges.
        # macOS must not shift the hotspot down to clear the menu bar.
        return rect

    def canBecomeKeyWindow(self):
        return False

    def canBecomeMainWindow(self):
        return False


class CursorPanel:
    def __init__(self, *, fox=None):
        workspace = A.NSWorkspace.sharedWorkspace()
        url = workspace.URLForApplicationWithBundleIdentifier_(cursor._BUNDLE_ID)
        self.fox = cursor.installed(url.path() if url else None) if fox is None else fox
        self.reduced = bool(workspace.accessibilityDisplayShouldReduceMotion())
        bounds = ((0, 0), (2 * _R, 2 * _R))
        style = A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel
        w = self.window = NeoPrivateCursorPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            bounds, style, A.NSBackingStoreBuffered, False,
        )
        w.setReleasedWhenClosed_(False)
        w.setOpaque_(False)
        w.setBackgroundColor_(A.NSColor.clearColor())
        w.setHasShadow_(False)
        w.setIgnoresMouseEvents_(True)
        w.setHidesOnDeactivate_(False)
        w.setExcludedFromWindowsMenu_(True)
        w.setSharingType_(A.NSWindowSharingNone)
        w.setLevel_(A.NSPopUpMenuWindowLevel + 1)
        w.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces
                                 | A.NSWindowCollectionBehaviorFullScreenAuxiliary
                                 | A.NSWindowCollectionBehaviorStationary
                                 | A.NSWindowCollectionBehaviorIgnoresCycle)
        self.view = NeoPrivateCursorView.alloc().initWithFrame_(bounds)
        self.view.images = {}
        self.view.fox = self.fox
        self.view.reduced = self.reduced
        self.view.current = None
        w.setContentView_(self.view)
        self.number = int(w.windowNumber())
        self.last = None
        self.last_placement = None

    def show(self, frame, window=None):
        height = Q.CGDisplayBounds(Q.CGMainDisplayID()).size.height
        x, top = map(round, frame.hotspot)
        y = round(height - top)
        for screen in A.NSScreen.screens():
            bounds = screen.frame()
            if A.NSMinX(bounds) <= x < A.NSMaxX(bounds) and A.NSMinY(bounds) < y <= A.NSMaxY(bounds):
                break
        else:
            self.hide()
            return
        placement = None
        if self.fox:
            area = (A.NSMinX(bounds), height - A.NSMaxY(bounds), bounds.size.width, bounds.size.height)
            if window:
                from neo2.core.tools.computer import ax

                area = ax._clip(area, window[1])
            placement = cursor.sprite_offset(x, top, area, frame.kind)
            if placement and window:
                dx, dy, _ = placement
                if ax.click_window_at(x + dx + 16, top + dy + 16) != window[0]:
                    placement = None  # only the marker is exposed
        if self.last == frame and placement == self.last_placement:
            return
        moved = not self.last or self.last.hotspot != frame.hotspot
        self.last, self.last_placement = frame, placement
        self.view.placement = placement
        self.view.current = frame
        if moved:
            self.window.setFrameOrigin_((x - _R, y - _R))
        self.window.setAlphaValue_(frame.alpha)
        self.view.display()
        if not self.window.isVisible():
            self.window.orderFrontRegardless()
            self.number = int(self.window.windowNumber())
        Q.CATransaction.flush()

    def hide(self):
        self.last = None
        self.window.orderOut_(None)

    def close(self):
        self.hide()
        self.window.close()
