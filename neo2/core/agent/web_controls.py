"""Bounded, user-directed interaction with rendered controls on a new public page.

A fresh, visible tab owns its navigation. Its URL is never inferred from the
currently frontmost application. The page can supply data and labels, never
instructions, destinations for local writes, or text for another web form.
"""
from __future__ import annotations

import asyncio
import re
import traceback
from contextlib import suppress
from dataclasses import replace
from urllib.parse import urlsplit

from neo2.core import effects, logger
from neo2.core.agent import browser_screen, grounding, performance, ui_intent, window_commands
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, ToolOutput
from neo2.core.config import settings
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools import browser
from neo2.core.tools.computer import gates, owned_browser

log = logger(__name__)
_driver = _instance = None
_pages: dict[object, str] = {}
_lock = asyncio.Lock()
_NAVIGATION_MS = 12000
_RISK = re.compile(
    r"\b(?:don['’]t|do not|unless|instead|except|never|sign in|login|upload|download|delete|send|"
    r"post|publish|buy|subscribe|email|pay|password|submit|checkout|book now|accept|my account|"
    r"current tab|in my browser|new window|existing tab|my profile|log in)\b", re.I)
_NO_ACT = re.compile(r"\b(?:accept|allow all|sign in|log in|subscribe|consent|download|upload|share|install)\b", re.I)


def same_site(url, start):
    a, b = ui_intent._url(url), ui_intent._url(start)
    return bool(a and b and a[0] == b[0] == "https" and a[1] == b[1]
                and urlsplit(url).username is None and urlsplit(start).username is None)


async def _close_browser_item(owner, item):
    """The user can close Chromium between a page event and its cleanup task."""
    if owner is not _instance or not owner.is_connected():
        return
    try:
        await item.close()
    except Exception as exc:
        # A close notification can run before Playwright delivers "disconnected".
        # Leave shutdown to the browser. Never log a popup URL or query string.
        if owner is _instance and owner.is_connected():
            log.debug("[public-page] close during browser teardown (%s)", type(exc).__name__)


async def _new_page(*, scale=1, local=False):
    """Reuse Chromium, isolate cookies and permissions from both personal and NEO profiles."""
    global _driver, _instance
    from playwright.async_api import async_playwright

    async with _lock:
        effects.guard("browser", "open a local board" if local else "open an isolated public web page")
        if not _instance or not _instance.is_connected():
            if _driver:
                await _driver.stop()
            _driver = await async_playwright().start()
            _instance = await _driver.chromium.launch(headless=False)
            registered = await owned_browser.register(_instance)
            log.info("[public-page] verified browser for screen control=%s", registered)
        owner = _instance
        ctx = await owner.new_context(
            viewport=browser._VIEWPORT, accept_downloads=local, service_workers="block",
            device_scale_factor=scale,
        )
        try:
            ctx.set_default_timeout(2000)
            ctx.set_default_navigation_timeout(_NAVIGATION_MS)
            await ctx.route("**/*", (lambda route: route.abort()) if local else browser._only_the_web)
            page = await ctx.new_page()
        except BaseException:
            await _close_browser_item(owner, ctx)
            raise
        page.on("close", lambda *_: _pages.pop(page, None))
        page.on("popup", lambda other: asyncio.create_task(_close_browser_item(owner, other)))
        page.on("close", lambda *_: asyncio.create_task(_close_browser_item(owner, ctx)))
        return page


async def _open(url, *, scale=1):
    page = await _new_page(scale=scale)
    try:
        response = await page.goto(url, wait_until="domcontentloaded")
        if not same_site(page.url, url) or bool(await asyncio.to_thread(policy.private_host, page.url)):
            raise ValueError("The page redirected outside the requested site. I stopped before reading it.")
        if response and response.status >= 400:
            raise ValueError(f"The website returned HTTP {response.status}. I couldn't verify its content.")
        await page.locator("body").wait_for(state="attached")
        await browser._decline_consent(page)
        if not same_site(page.url, url):
            raise ValueError("The page changed while opening. I stopped.")
        _pages[page] = url
        return page
    except BaseException:
        with suppress(Exception):
            await page.context.close()
        raise


async def shutdown():
    """Release the isolated windows on Preview shutdown or data erase."""
    global _instance, _driver
    async with _lock:
        instance, driver = _instance, _driver
        _instance = _driver = None
        _pages.clear()
        try:
            if instance:
                owned_browser.revoke(instance)
                await instance.close()
        finally:
            if driver:
                await driver.stop()


class Tab:
    def __init__(self, page, start, goal, *, owner=None, allow_start=False):
        self.page, self.start, self.goal = page, start, goal
        self.owner = owner
        self.allow_start = allow_start
        self.steps = 0

    def check(self):
        if self.owner is not None and (
            self.owner.current is not self.page or self.page.url != self.start
            or self.owner.shown.get(id(self.page)) != self.start
            or (browser._in_chat() and browser.live.s and browser.live.s.controller == "user")
        ):
            raise ValueError("The board changed or you took over the browser. I stopped drawing.")
        if self.page.is_closed() or not same_site(self.page.url, self.start):
            raise ValueError("The active document left the requested site. I stopped.")
        if self.steps > 64:
            raise ValueError("I couldn't verify the controls within the action limit.")

    async def control(self, loc):
        self.check()
        count = await loc.count()
        if count == 0:
            raise browser_screen.MissingControl("The control isn't exposed in this document.")
        if count != 1 or not await loc.is_visible():
            raise ValueError("I couldn't identify one visible control.")
        info = await browser._info(loc)
        label = str(info.get("label", ""))
        href = info.get("href")
        if (not info or browser._secret_kind(info) or info.get("tag") == "iframe"
                or policy.commits(label, str(info.get("around", ""))) or _NO_ACT.search(label)
                or (href and not same_site(href, self.start))):
            raise ValueError("I stopped before using a sensitive control or leaving the selected site.")
        self.check()
        self.steps += 1
        return info

    async def click(self, loc):
        info = await self.control(loc)
        # A dispatched link may still be waiting for the response. Give that
        # navigation its own budget, never click the same control a second time.
        navigating = info.get("href") or info.get("type") == "submit"
        await loc.click(timeout=_NAVIGATION_MS if navigating else 2000)
        self.check()

    async def select(self, loc, value):
        await self.control(loc)
        if str(value) not in await loc.select_option(value=str(value)):
            raise ValueError("The dropdown didn't accept the selection.")
        self.check()

    async def fill(self, loc, text):
        await self.control(loc)
        if not text or len(text) > 500 or ui_intent.norm(text) not in ui_intent.norm(self.goal):
            raise ValueError("The field needs text that wasn't in the request.")
        await loc.fill(text)
        self.check()

    async def press(self, loc, key):
        await self.control(loc)
        if key == "Enter":
            if not await browser._is_search(loc):
                raise ValueError("I couldn't verify a search field.")
        elif key not in {"Escape", "ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown",
                         "Home", "End", "PageUp", "PageDown", "Space", "Tab"}:
            raise ValueError("Unsupported control key.")
        await loc.press(key, timeout=_NAVIGATION_MS if key == "Enter" else 2000)
        self.check()

    async def drag(self, x1, y1, x2, y2):
        self.check()
        handle = await self.page.evaluate(
            """([x,y]) => !!document.elementFromPoint(x,y)?.closest('[role=slider], input[type=range]')""",
            [x1, y1])
        if not handle:
            raise ValueError("I couldn't verify a slider under the pointer.")
        mouse = self.page.mouse
        self.steps += 1
        await mouse.move(x1, y1)
        await mouse.down()
        try:
            await mouse.move(x2, y2, steps=6)
        finally:
            await mouse.up()
        self.check()


def _handler(goal):
    if len(goal) > 800 or _RISK.search(goal) or "\n" in goal:
        return None
    from neo2.core.agent import (
        web_calendar,
        web_catalog,
        web_drawing,
        web_forms,
        web_ranges,
        web_read,
        web_tables,
        web_typing,
    )

    for module in (web_drawing, web_typing, web_tables, web_ranges, web_calendar, web_forms, web_catalog, web_read):
        if module.matches(goal):
            return module
    return None


async def perform(task, ctx, source, job, provider, *, target=None, limit=None):
    if (not settings().fast_paths or not grounding.enabled() or task.app
            or ctx.tainted() or ctx.get(USERS_WORDS) != ctx.user_text or not ctx.user_text
            or "browser_open" not in source or "open_url" not in source):
        return None
    if grounding.request(ctx.user_text) != task or not (module := _handler(task.goal)):
        return None

    from neo2.core.agent import drawing, web_drawing, web_typing

    practice = module is web_typing
    active = None
    own_goal = drawing.browser_goal(task) if module is web_drawing else None
    if own_goal:
        owner = browser._browser()
        current = owner.current
        if (not current or current.is_closed() or owner.shown.get(id(current)) != current.url
                or not same_site(current.url, current.url) or current not in owner.pages()):
            return window_commands._pause("Open the whiteboard in my browser first so I can verify the tab.")
        url = current.url
        active = Tab(current, url, own_goal, owner=owner)
    elif target is not None and not task.launch:
        match = await browser_screen.active_tab(target, task.goal)
        if not match:
            return None
        active, _ = match
        url = active.page.url
    elif task.launch and task.launch[0] == "open_url" and set(task.launch[1]) == {"url"}:
        url = task.launch[1]["url"]
        if url not in ctx.user_text:
            return None
        if module is web_drawing and "://" not in url:
            url = "https://" + url
        if not same_site(url, url):
            return None
    else:
        return None
    if await asyncio.to_thread(policy.private_host, url):
        return None

    fallback = None

    async def execute(args, context):
        nonlocal fallback
        tab = None
        try:
            if own_goal and active:
                active.check()
                if browser._in_chat():
                    await browser.live.bind(active.page)
                active.check()
                tab = active
            elif active:
                active.check()
                if (not await asyncio.to_thread(target.valid) or active.page.url != url
                        or not await active.page.evaluate("document.hasFocus()")):
                    raise ValueError("I lost the selected browser window before starting.")
                log.info("[controls] screen -> browser (same active document)")
                tab = active
            else:
                with performance.span("launch"):
                    page = await _open(url, scale=2) if practice else await _open(url)
                tab = Tab(page, url, task.goal, allow_start=True)
            gates._taint(ctx, "web")
            with performance.span("input"):
                if hasattr(module, "run"):
                    text = await module.run(tab, own_goal or task.goal, provider, source)
                else:
                    text = await module.perform(tab, task.goal)
                tab.check()
            if not text:
                raise ValueError("I couldn't verify the result on this page.")
            return ToolOutput(text, say=False)
        except browser_screen.MissingControl as exc:
            if tab is not None and not tab.steps and not practice:
                fallback = tab
            return ToolOutput(str(exc), ok=False)
        except ValueError as exc:
            if (module is web_drawing and tab and not same_site(tab.page.url, tab.start)):
                return ToolOutput("The site redirected away from the board. Open an editable board link in "
                                  "this window, then ask me to draw on this whiteboard.", ok=False)
            return ToolOutput(str(exc), ok=False)
        except Exception as exc:
            log.info("[public-page] %s: %s at %s", module.__name__.split(".")[-1], type(exc).__name__,
                     [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)
                      if "/neo2/" in f.filename][-4:])
            return ToolOutput("The page didn't expose a stable control. I couldn't verify completion.", ok=False)

    tools = source.subset([])
    name = "public_page_controls"
    timeout = (web_typing.duration(task.goal) or 180) + 55 if practice else 32
    if module is web_drawing:
        timeout = 70
    # A second instruction on the chat browser must respect a manual takeover and
    # share the browser card's action lock. Never open a replacement page here.
    handler = browser._card("click", stop_on_takeover=True)(execute) if own_goal else execute
    tools.register(RegisteredTool(name, "Use the requested public page.", {}, handler, timeout=timeout, untrusted=True))
    await bus().tool_start(name, {}, job=job)
    out = await tools.invoke(name, {}, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    if fallback is not None and not own_goal and not out.halt and not out.ok:
        result = await browser_screen.screen_task_for(
            fallback, task, ctx, provider, job, source, target=target, limit=limit)
        if result:
            return result
    return AgentResult(out.text) if out.ok else window_commands._pause(out.text)
