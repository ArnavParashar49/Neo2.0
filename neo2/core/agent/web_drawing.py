"""Use the board's own pen. Only real pointer input on verified clear canvas pixels."""
from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, dist
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.async_api import ElementHandle, Frame

    from neo2.core.agent.web_controls import Tab

from neo2.core import effects
from neo2.core.agent import drawing, ink_verify
from neo2.core.security import policy

matches = drawing.matches
_START = re.compile(r"^(?:start|open|create|try)(?: a| the)?(?: new| blank| free| online)* (?:whiteboard|drawing board|canvas)$", re.I)
_PEN = re.compile(r"^(?:pen|pencil|(?:create )?freehand(?: drawings?)?|free draw|draw|brush|paintbrush|marker)"
                  r"(?: tool)?(?:\s*\([A-Z0-9]\))?$", re.I)
_LOST = "The board, canvas or pen changed. I stopped drawing."
_BLOCKED = "I need one blank drawing canvas and a visible pen tool. I can also draw on a new NEO whiteboard."
_NO_INK = "I couldn't verify the marks along the pen strokes. I stopped without replaying them."
# Never treat a full-page transparent overlay, input or link as a drawing canvas.
_HIT = """(el, pts) => el.isConnected && el.checkVisibility({opacityProperty:true,visibilityProperty:true})
    && !el.closest('form,button,a,input,[role=button],[role=link],[contenteditable=true]')
    && ![...document.querySelectorAll('dialog[open], [aria-modal=true]')].some(d => {
        const r=d.getBoundingClientRect();
        return d.checkVisibility({opacityProperty:true,visibilityProperty:true}) &&
            (d.matches('dialog[open]') || d.contains(el) || r.width*r.height>innerWidth*innerHeight*.02 ||
             pts.some(([x,y]) => r.left<=x && x<=r.right && r.top<=y && y<=r.bottom));
    })
    && pts.every(([x,y]) => document.elementFromPoint(x,y) === el)"""
_STATE = """e => {
    if (!e.isConnected || !e.checkVisibility({opacityProperty:true,visibilityProperty:true})) return 'lost';
    const control = e.control || e;
    if ([e, control].some(c => c.matches(':disabled') || c.form ||
            c.closest('form,a,[role=link],[aria-disabled=true]'))) return 'lost';
    const toggle = control.matches('input[type=radio],input[type=checkbox]');
    if (control !== e && !toggle) return 'lost';
    // An expanded palette says nothing about the selected tool. A visible label
    // can carry the accessible name while its associated radio carries the state.
    const states = [e.ariaPressed, e.ariaChecked, e.ariaSelected].filter(s => s != null);
    if (toggle) states.push(String(control.checked && !control.indeterminate));
    if (!states.length) return 'unknown';
    return states.every(s => s === 'true') ? 'on' : 'off';
}"""


async def _button(frame, pattern):
    loc = frame.get_by_role("button", name=pattern)
    if not await loc.count():
        loc = frame.get_by_role("radio", name=pattern)
        if await loc.count() == 1 and await loc.evaluate(
                "e => e.matches('input') && e.closest('label')?.control === e"):
            loc = loc.locator("xpath=ancestor::label[1]")
    if (await loc.count() == 1 and await loc.is_visible() and await loc.is_enabled()
            and await loc.evaluate(_STATE) != "lost"):
        return loc
    return None


async def _board(tab):
    """The top-level address stays pinned, even when the board is embedded."""
    from playwright.async_api import Error

    page = tab.page
    end = monotonic() + 12
    started = False
    while monotonic() < end:
        tab.check()
        surfaces = []
        has_canvas = False
        # Hidden tracking frames can precede the editor. Budget visible children
        # by geometry, never by frame creation order or a particular domain.
        editors = await page.locator("iframe,frame").evaluate_all("""els => els
            .map((e, i) => [e, i, e.getBoundingClientRect()])
            .filter(([e, i, r]) => r.width >= 350 && r.height >= 240 &&
                r.right > 0 && r.bottom > 0 && r.x < innerWidth && r.y < innerHeight &&
                e.checkVisibility({opacityProperty:true,visibilityProperty:true}))
            .map(([,i]) => i)""")
        if len(editors) > 12:
            raise ValueError(_BLOCKED)
        frames = [page.main_frame]
        for index in editors:
            try:
                host = await page.locator("iframe,frame").nth(index).element_handle(timeout=400)
                child = await host.content_frame() if host else None
            except Error:
                tab.check()
                continue
            if child:
                frames.append(child)
        for frame in frames:
            parent = None
            if frame != page.main_frame:
                if frame.parent_frame != page.main_frame or not frame.url.startswith("https://"):
                    continue
                try:
                    parent = await frame.frame_element()
                    area = await parent.bounding_box()
                except Error:
                    tab.check()
                    continue
                if not area or area["width"] < 350 or area["height"] < 240:
                    continue
                if await asyncio.to_thread(policy.private_host, frame.url):
                    continue
            if not await frame.locator("canvas:visible").count():
                continue
            has_canvas = True
            if not (pen := await _button(frame, _PEN)):
                continue
            canvas = await frame.evaluate_handle("""() => {
                const found = [...document.querySelectorAll('canvas')].filter(el => {
                    const r = el.getBoundingClientRect();
                    if (r.width<320 || r.height<220) return false;
                    // Welcome cards and floating palettes can cover the center before selection.
                    const x=Math.max(0,r.left), y=Math.max(0,r.top);
                    const w=Math.min(innerWidth,r.right)-x, h=Math.min(innerHeight,r.bottom)-y;
                    return w>=320 && h>=220 && [.25,.5,.75].some(a => [.25,.5,.75].some(b =>
                        document.elementFromPoint(x+w*a,y+h*b)===el));
                });
                return found.length===1 ? found[0] : null;
            }""")
            if canvas.as_element():
                surfaces.append((frame, parent, pen, canvas.as_element()))
        if len(surfaces) > 1:
            raise ValueError("I found several drawing areas. Please leave just one visible.")
        if surfaces:
            return surfaces[0]
        # A toolbar's "new canvas" action can discard the current board. Only a
        # fresh launch may enter an editor from a landing page, once.
        if not started and not has_canvas and (start := await _button(page, _START)):
            if not tab.allow_start or tab.owner is not None:
                raise ValueError("Please open the board you want me to draw on in this tab.")
            started = True
            await tab.click(start)
            continue
        await asyncio.sleep(.16)
    raise ValueError(_BLOCKED)


async def _shot(page, box):
    from PIL import Image

    clip = dict(zip(("x", "y", "width", "height"), box, strict=True))
    raw = await page.screenshot(clip=clip, scale="css", timeout=3500)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _sample(path):
    for p, q in pairwise(path):
        n = max(1, ceil(dist(p, q) / 5))
        for i in range(n):
            yield [a+(b-a)*i/n for a, b in zip(p, q, strict=True)]
    yield path[-1]


def _taper(path):
    """Slow down before sharp corners and lift-off so a smoothing brush catches up."""
    yield path[0]
    for i, (a, b) in enumerate(pairwise(path), 1):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = dist(a, b)
        if i == len(path)-1:
            turn = True
        else:
            c = path[i+1]
            turn = dx*(c[0]-b[0]) + dy*(c[1]-b[1]) < .8*length*dist(b, c)
        if turn and length > 4:
            for fraction in (.55, .18, .055):
                yield b[0]-dx*fraction, b[1]-dy*fraction
        yield b


@dataclass
class Surface:
    tab: Tab
    frame: Frame
    parent: ElementHandle | None
    pen: ElementHandle
    canvas: ElementHandle
    bounds: dict
    document: str
    top: str

    def check_document(self):
        self.tab.check()
        if (self.frame.url != self.document or self.tab.page.url != self.top
                or self.frame.is_detached()):
            raise ValueError(_LOST)

    async def check(self, points):
        self.check_document()
        if (await self.canvas.bounding_box() != self.bounds
                or await self.pen.evaluate(_STATE) != "on"):
            raise ValueError(_LOST)
        if self.parent:
            if not await self.parent.evaluate(_HIT, points):
                raise ValueError(_LOST)
            offsets = await self.parent.evaluate("""e => {
                const r=e.getBoundingClientRect();
                return [r.x+e.clientLeft,r.y+e.clientTop];
            }""")
            points = [[x-offsets[0], y-offsets[1]] for x, y in points]
        if not await self.canvas.evaluate(_HIT, points):
            raise ValueError(_LOST)

    async def place(self, scene):
        view = self.tab.page.viewport_size
        r = self.bounds
        x, y = max(0, ceil(r["x"])), max(0, ceil(r["y"]))
        w = int(min(view["width"], r["x"]+r["width"])-x)
        h = int(min(view["height"], r["y"]+r["height"])-y)
        if w < 320 or h < 220:
            raise ValueError(_BLOCKED)
        # Park a board's own hovering pen preview at the edge, away from the planned ink.
        for corner in ((x+w*.95, y+h*.20), (x+w*.95, y+h*.8), (x+w*.15, y+h*.88)):
            try:
                await self.check([corner])
            except ValueError:
                self.check_document()
                continue
            await self.tab.page.mouse.move(*corner)
            await asyncio.sleep(.06)
            break
        image = await _shot(self.tab.page, (x, y, w, h))
        box = (x, y, w, h)
        paths = await asyncio.to_thread(ink_verify.place, scene, image, box, box)
        # Crop tightly so changing UI hints cannot pass as ink.
        xs, ys = zip(*(p for line in paths for p in line), strict=True)
        left, top = int(min(xs))-10, int(min(ys))-10
        verify = (left, top, ceil(max(xs))+10-left, ceil(max(ys))+10-top)
        await self.check([p for line in paths for p in _sample(line)])
        return paths, verify

    async def trace(self, scene):
        paths, box = await self.place(scene)
        paths = [list(_taper(path)) for path in paths]
        if sum(map(len, paths)) > 7200:
            raise ValueError("The drawing is too detailed for one pen pass.")
        before = await _shot(self.tab.page, box)
        if not ink_verify.blank(before, box, paths):
            raise ValueError(_LOST)
        mouse = self.tab.page.mouse
        checked = 0.0
        self.tab.steps += 1
        for n, path in enumerate(paths, 1):
            await self.check(list(_sample(path)))
            effects.guard("browser", "draw with the selected pen")
            await mouse.move(*path[0])
            await self.check([path[0]])
            try:
                await mouse.down()
                for i, (x, y) in enumerate(path[1:], 1):
                    self.check_document()
                    if i % 12 == 0:
                        await self.check(path[i:i+12])
                    await mouse.move(x, y)
            finally:
                await asyncio.shield(mouse.up())
            if n == len(paths) or monotonic() - checked > 1.2:
                await self.check([path[-1]])
                for delay in (.04, .18):
                    await asyncio.sleep(delay)
                    after = await _shot(self.tab.page, box)
                    if await asyncio.to_thread(ink_verify.verified, before, after, box, paths[:n]):
                        break
                else:
                    raise ValueError(_NO_INK)
                checked = monotonic()
        unit = "stroke" if len(paths) == 1 else "strokes"
        return f"I drew and verified {len(paths)} {unit} using the board’s pen."


async def run(tab, goal, provider, source):
    if not matches(goal) or "drag" not in source or "screenshot" not in source:
        raise ValueError("Drawing needs permission to drag and check the result.")
    plan = asyncio.create_task(drawing.make_scene(goal, provider, pen=True))
    try:
        frame, parent, pen, canvas = await _board(tab)
        document, top = frame.url, tab.page.url
        handle = await pen.element_handle()
        scene = await plan
    finally:
        if not plan.done():
            plan.cancel()
        await asyncio.gather(plan, return_exceptions=True)
    tab.check()
    if frame.url != document or tab.page.url != top or await handle.evaluate(_STATE) == "lost":
        raise ValueError(_LOST)
    if await handle.evaluate(_STATE) != "on":
        await tab.click(pen)
    if frame.url != document or tab.page.url != top:
        raise ValueError(_LOST)
    await frame.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    end = monotonic() + .5
    while (state := await handle.evaluate(_STATE)) != "on":
        tab.check()
        if state == "lost" or monotonic() >= end or frame.url != document or tab.page.url != top:
            raise ValueError("I couldn't verify the selected pen. No marks were made.")
        await asyncio.sleep(.03)
    bounds = await canvas.bounding_box()
    if not bounds:
        raise ValueError(_LOST)
    surface = Surface(tab, frame, parent, handle, canvas, bounds, document, top)
    return await surface.trace(scene)
