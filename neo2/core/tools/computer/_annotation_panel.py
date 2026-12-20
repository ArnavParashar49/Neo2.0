"""Temporary control callouts on a non-key, click-through Cocoa panel. Main thread only."""
from __future__ import annotations

import math

import AppKit as A
import Quartz as Q

from neo2.core import effects
from neo2.core.tools.computer import ax
from neo2.core.tools.computer._cursor_panel import NeoPrivateCursorPanel, _color

COLORS = {"orange": 0xFF8B38, "red": 0xFF5964, "yellow": 0xFFD343, "green": 0x3EDC85,
          "blue": 0x479FFF, "purple": 0xB391FF, "pink": 0xFF6CB9, "white": 0xFFFFFF,
          "teal": 0x2DDBCC}


def _stroke(path, color):
    for width, ink in ((5, _color(0x121520, .66)), (3, _color(color))):
        path.setLineWidth_(width)
        ink.setStroke()
        path.stroke()


class NeoCalloutView(A.NSView):
    def isOpaque(self):
        return False

    def hitTest_(self, point):
        return None

    def drawRect_(self, rect):
        A.NSRectFillUsingOperation(rect, A.NSCompositingOperationClear)
        if self.payload is None:
            return
        shape, color, target, plaque, label, attributes = self.payload
        (x, y), (w, h) = target
        (left, bottom), (width, height) = plaque
        if shape == "circle":
            _stroke(A.NSBezierPath.bezierPathWithOvalInRect_(target), color)
        elif shape == "highlight":
            path = A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(target, 7, 7)
            _color(color, .19).setFill()
            path.fill()
            _stroke(path, color)
        else:
            sx, sy = left + width / 2, bottom + height / 2
            dx, dy = x + w / 2 - sx, y + h / 2 - sy
            length = max(1, math.hypot(dx, dy))
            ux, uy = dx / length, dy / length
            distance = length - min(w / 2 / (abs(ux) or .001), h / 2 / (abs(uy) or .001))
            tx, ty = sx + ux * distance, sy + uy * distance
            path = A.NSBezierPath.bezierPath()
            path.setLineCapStyle_(A.NSRoundLineCapStyle)
            path.moveToPoint_((sx, sy))
            path.lineToPoint_((tx, ty))
            for side in (-1, 1):
                path.moveToPoint_((tx, ty))
                path.lineToPoint_((tx - ux * 10 + side * uy * 6, ty - uy * 10 - side * ux * 6))
            _stroke(path, color)
        badge = A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(plaque, 10, 10)
        _color(0x151924, .97).setFill()
        badge.fill()
        badge.setLineWidth_(1.5)
        _color(color).setStroke()
        badge.stroke()
        label.drawInRect_withAttributes_(((left+12, bottom+9), (width-24, height-18)), attributes)
        self.painted = self.payload


def _layout(area, box, size, gap):
    """Prefer free space near the control. Never obscure the target to show the label."""
    left, t, aw, ah = area
    x, y, w, h = box
    width, height = size
    midx = min(max(x + (w - width) / 2, left + 5), left + aw - width - 5)
    midy = min(max(y + (h - height) / 2, t + 5), t + ah - height - 5)
    for px, py in ((midx, y+h+gap), (midx, y-height-gap), (x+w+gap, midy), (x-width-gap, midy)):
        if left+4 <= px and t+4 <= py and px+width <= left+aw-4 and py+height <= t+ah-4:
            yield round(px), round(py), width, height


class AnnotationPanel:
    def __init__(self):
        effects.guard("overlay", "draw a temporary visual guide")
        frame = ((0, 0), (1, 1))
        w = self.window = NeoPrivateCursorPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            frame, A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel,
            A.NSBackingStoreBuffered, False)
        w.setReleasedWhenClosed_(False)
        w.setOpaque_(False)
        w.setBackgroundColor_(A.NSColor.clearColor())
        w.setHasShadow_(False)
        w.setIgnoresMouseEvents_(True)
        w.setHidesOnDeactivate_(False)
        w.setExcludedFromWindowsMenu_(True)
        w.setSharingType_(A.NSWindowSharingNone)
        w.setLevel_(A.NSPopUpMenuWindowLevel)
        w.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces
                                 | A.NSWindowCollectionBehaviorFullScreenAuxiliary
                                 | A.NSWindowCollectionBehaviorStationary
                                 | A.NSWindowCollectionBehaviorIgnoresCycle)
        self.view = NeoCalloutView.alloc().initWithFrame_(frame)
        self.view.payload = self.view.painted = None
        w.setContentView_(self.view)
        self.number = int(w.windowNumber())
        self.last = None

    def show(self, wid, bounds, box, shape, color, text):
        x, y, w, h = box
        top = Q.CGDisplayBounds(Q.CGMainDisplayID()).size.height
        cx, cy = x + w/2, y + h/2
        for screen in A.NSScreen.screens():
            r = screen.frame()
            area = (r.origin.x, top-A.NSMaxY(r), r.size.width, r.size.height)
            if ax._inside(cx, cy, area):
                break
        else:
            return False
        area = ax._clip(area, bounds)
        if not area or area[2] < 100 or ax._clip(area, box) != box:
            return False
        label = A.NSString.stringWithString_(text)
        attrs = {A.NSFontAttributeName: A.NSFont.systemFontOfSize_weight_(13, A.NSFontWeightSemibold),
                 A.NSForegroundColorAttributeName: A.NSColor.whiteColor()}
        extent = label.boundingRectWithSize_options_attributes_(
            (min(298, area[2]-36), 1000), A.NSStringDrawingUsesLineFragmentOrigin, attrs)
        size = math.ceil(extent.size.width) + 26, math.ceil(extent.size.height) + 20
        if size[1] > 180:
            return False
        inset = 5 if shape != "circle" else min(16, 5 + w * .04)
        bx, by, bw, bh = x-inset, y-6, w+2*inset, h+12
        for px, py, pw, ph in _layout(area, (bx, by, bw, bh), size, 34 if shape == "arrow" else 10):
            if all(ax.click_window_at(a, b) == wid for a in (px+2, px+pw-2) for b in (py+2, py+ph-2)):
                break
        else:
            return False
        key = wid, box, px, py, text, shape, color
        if self.last != key:
            lo = math.floor(min(px, bx)) - 4
            hi = math.ceil(max(py+ph, by+bh)) + 4
            width = math.ceil(max(px+pw, bx+bw)) + 4 - lo
            height = hi - math.floor(min(py, by)) + 4
            self.window.setFrame_display_(((lo, top-hi), (width, height)), False)
            self.view.payload = (shape, COLORS[color], ((bx-lo, hi-by-bh), (bw, bh)),
                                 ((px-lo, hi-py-ph), (pw, ph)), label, attrs)
            self.window.orderFrontRegardless()
            self.number = int(self.window.windowNumber())
            self.view.display()
            Q.CATransaction.flush()
            self.last = key
        return self.verified()

    def verified(self):
        """Require a successful drawing pass and a visible surface with the expected properties."""
        w = self.window
        return bool(self.number > 0 and self.view.payload is not None and self.view.painted is self.view.payload
                    and w.isVisible() and w.ignoresMouseEvents() and not w.canBecomeKeyWindow()
                    and w.alphaValue() > .95)

    def close(self):
        self.window.orderOut_(None)
        self.window.close()
