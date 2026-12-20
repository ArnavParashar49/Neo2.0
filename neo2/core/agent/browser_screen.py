"""Switch controls on a verified surface, never replay a dispatched action."""
from __future__ import annotations

import asyncio
import io
import re

from PIL import Image

from neo2.core import logger
from neo2.core.tools.computer import ax, background, ocr, owned_browser

log = logger(__name__)


class MissingControl(ValueError):
    """No browser control was exposed. Ambiguity and safety refusals never use this signal."""


async def screen_task_for(tab, task, ctx, provider, job, source, *, target=None, limit=None):
    """Continue a fresh request on the same native window, without another launch."""
    from neo2.core.agent import screen_task
    from neo2.core.tools.computer import focus

    if (tab.steps or "ax_tree" not in source or "ax_press" not in source
            or not provider or screen_task.RESUME in ctx.extras):
        return None
    if target is None:
        app, pid = await asyncio.to_thread(focus.front_app)
        if not owned_browser.owns(pid):
            return None
        target = await asyncio.to_thread(background.bind, app, pid)
    matched = await active_tab(target, task.goal)
    if not matched or matched[0].page is not tab.page:
        return None
    tab.check()
    with background.using(target):
        front = await asyncio.to_thread(screen_task._front)
        if not front or (front.pid, front.wid) != (target.pid, target.wid):
            return None
        log.info("[controls] browser -> screen (no exposed control, no previous input)")
        return await screen_task._run_window(task, ctx, provider, job, task.goal, source, limit, front)


def _visible_document(target):
    """Only the active web document in the exact Mac window can be a destination."""
    if not target.valid() or not owned_browser.owns(target.pid):
        return None
    if ax._expose_web(target.pid, ax._app_el(target.pid)):
        ax._web_settle(target.ref)
    items = ax.visible_controls(target.ref, .55, content_first=True, publish=False)
    areas = [e for e in items if e.role == "AXWebArea" and e.visible]
    doc = ax._attr(target.ref, "AXDocument")
    if not areas:
        # The window document can arrive before accessibility publishes
        # the web subtree. Never synthesize element coordinates from it.
        return (str(doc), None) if doc else None
    area = max(areas, key=lambda e: e.visible[2] * e.visible[3])
    url = str(ax._attr(area.ref, "AXURL") or "")
    if not url or not target.owns(area.ref):
        return None
    if doc and str(doc) != url:
        return None
    return url, area.visible


async def active_tab(target, goal):
    """Resolve the front surface by process, AX document, URL and page focus."""
    from neo2.core.agent import web_controls

    if not target or not owned_browser.owns(target.pid):
        return None
    doc = await asyncio.to_thread(_visible_document, target)
    if not doc:
        return None
    url, bounds = doc
    found = []
    for page, start in tuple(web_controls._pages.items()):
        if (page.is_closed() or page.url != url or not web_controls.same_site(url, start)
                or page.context.browser is not web_controls._instance):
            continue
        try:
            frame = await page.evaluate("""() => document.hasFocus() && document.visibilityState === 'visible'
                                      && [window.screenX,window.screenY,window.outerWidth,window.outerHeight]""")
            if frame and all(abs(a - b) <= 2 for a, b in zip(frame, target.frame, strict=True)):
                found.append(web_controls.Tab(page, start, goal))
        except Exception:  # a closing or navigating tab cannot establish focus
            return None
    if len(found) != 1 or found[0].page.url != url or not await asyncio.to_thread(target.valid):
        return None
    return found[0], bounds


async def browser_press(element, pid, owner, ctx):
    """An AX element has no press action. Match its web role, label and location first."""
    role = {"AXButton": "button", "AXLink": "link", "AXCheckBox": "checkbox",
            "AXRadioButton": "radio", "AXTab": "tab"}.get(element.role)
    if (not role or not element.title or not element.visible or not element.enabled
            or not owned_browser.owns(pid)):
        return None
    target = background.current() or await asyncio.to_thread(background.bind, owner, pid)
    if (not target or target.pid != pid or not await asyncio.to_thread(target.owns, element.ref)
            or not (match := await active_tab(target, ctx.user_text))):
        return None
    tab, bounds = match
    if not bounds:
        return None
    x, y, w, h = bounds
    page = tab.page
    loc = page.get_by_role(role, name=element.title, exact=True)
    if await loc.count() != 1 or not await loc.is_visible():
        return None
    rect = await loc.bounding_box()
    view = page.viewport_size
    if not rect or not view or abs(view["width"] - w) > 2 or abs(view["height"] - h) > 2:
        return None
    cx, cy = element.center
    if not (x + rect["x"] <= cx <= x + rect["x"] + rect["width"]
            and y + rect["y"] <= cy <= y + rect["y"] + rect["height"]):
        return None
    if not await asyncio.to_thread(target.valid):
        return None
    log.info("[controls] screen -> browser (no AX press action)")
    await tab.click(loc)
    return f"Pressed {element.id} through the browser."


def _confirmed(png, label):
    def norm(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    plan = ocr.plan_for("", want_fast=False)
    if not plan:
        return False
    with Image.open(io.BytesIO(png)) as image:
        lines = ocr.read(ocr.Pixels(image, 0, 0, 1), plan=plan).lines
    return sum(line.conf >= .75 and norm(line.text) == norm(label) for line in lines) == 1


# A passive prompt may have pointer-events:none. Only its own plain editing
# pane may receive a click, never an overlapping link, modal or form.
_FOCUS_POINT = """hint => {
    if (!document.hasFocus() || !hint.checkVisibility({opacityProperty:true,visibilityProperty:true}) ||
        document.querySelector('dialog[open], [aria-modal=true]')) return null;
    const r = hint.getBoundingClientRect(), x = r.x + r.width/2, y = r.y + r.height/2;
    const hit = document.elementFromPoint(x,y);
    const unsafe = 'button,a,form,dialog,[role=dialog],[role=button],[role=link],iframe,select,[contenteditable]';
    if (!hit || hit.closest(unsafe) || hint.closest(unsafe) || r.left < 0 || r.top < 0 ||
        r.right > innerWidth || r.bottom > innerHeight || !r.width || !r.height) return null;
    for (let pane=hint.parentElement, n=0; pane && n<4; pane=pane.parentElement,n++) {
        if (pane.matches('body,main,[role=main]')) return null;
        if (!pane.contains(hit)) continue;
        const fields = pane.querySelectorAll('input,textarea');
        if (fields.length !== 1 || pane.querySelector(unsafe)) continue;
        const field = fields[0];
        if (field.form || field.disabled || field.readOnly || !['text','textarea'].includes(field.type)
            || !['','off'].includes(field.autocomplete)) return null;
        return [x,y,r.width,r.height,hint.innerText.trim()];
    }
    return null;
}"""


async def focus_prompt(tab, hint):
    """Use semantic input when possible, otherwise check the actual page pixels."""
    from playwright.async_api import TimeoutError as ActionTimeout

    page = tab.page
    await tab.control(hint)
    field = page.locator("input:visible, textarea:visible")
    if await field.count() != 1:
        return False
    await tab.control(field)
    point = await hint.evaluate(_FOCUS_POINT)
    if not point:
        return False
    try:
        await hint.click(trial=True, timeout=260)
    except ActionTimeout:
        x, y, w, h, text = point
        clip = dict(x=x-w/2, y=max(0, y-h), width=w, height=2*h)
        frame = await page.screenshot(clip=clip, timeout=1600)
        if not await asyncio.to_thread(_confirmed, frame, text):
            return False
        tab.check()
        if await hint.evaluate(_FOCUS_POINT) != point:
            return False
        log.info("[controls] browser -> screen (verified focus prompt)")
        # Only the isolated tab receives the screen-coordinate click.
        await page.mouse.click(x, y)
    else:
        tab.check()
        await hint.click(timeout=1200)
    tab.check()
    return True
