"""Browser and screen switching. No external navigation or system keystrokes."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from neo2.core.agent import browser_screen as bridge
from neo2.core.agent import grounding, screen_task, web_controls, web_typing
from neo2.core.config import settings
from neo2.core.tools import browser

URL = "https://fixture.example/practice"


@pytest.fixture
def target(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    monkeypatch.setattr(bridge.owned_browser, "owns", lambda pid: pid == 111)
    monkeypatch.setattr(bridge, "_visible_document", lambda t: (URL, (10, 40, 800, 560)))
    return SimpleNamespace(pid=111, wid=123, valid=lambda: True, frame=(10, 0, 800, 600),
                           owns=lambda ref: True, app="Isolated browser")


def candidate(monkeypatch, url=URL, frame=(10, 0, 800, 600)):
    instance = object()
    page = Mock(is_closed=lambda: False, url=url, context=SimpleNamespace(browser=instance),
                evaluate=AsyncMock(return_value=frame), viewport_size={"width": 800, "height": 560})
    monkeypatch.setattr(web_controls, "_instance", instance)
    monkeypatch.setattr(web_controls, "_pages", {page: URL})
    return page


def test_current_task(target):
    t = grounding.request("Can you take this typing test?")
    assert t and not t.launch and grounding.explicit(t)
    assert web_controls._handler(t.goal) is web_typing
    assert web_controls._handler("take this typing test and post the score") is None
    assert not web_typing.matches("Explain this typing test")


@pytest.mark.parametrize("fail", ["focus", "pid", "document", "frame", "duplicated", "invalid", "profile"])
async def test_no_other_window(target, monkeypatch, fail):
    page = candidate(monkeypatch)
    if fail == "focus":
        page.evaluate.return_value = False
    if fail == "pid":
        target.pid += 1
    if fail == "document":
        page.url += "#different"
    if fail == "frame":
        page.evaluate.return_value = [100, 0, 800, 600]
    if fail == "duplicated":
        copy = Mock(context=page.context, url=page.url, evaluate=page.evaluate, is_closed=page.is_closed)
        web_controls._pages[copy] = URL
    if fail == "invalid":
        target.valid = lambda: False
    if fail == "profile":
        page.context.browser = object()
    assert not await bridge.active_tab(target, "read")


async def test_screen_to_browser_press(target, monkeypatch):
    page = candidate(monkeypatch)
    loc = Mock(count=AsyncMock(return_value=1), is_visible=AsyncMock(return_value=True),
               bounding_box=AsyncMock(return_value=dict(x=40, y=20, width=100, height=40)))
    page.get_by_role.return_value = loc
    monkeypatch.setattr(bridge.background, "current", lambda: target)
    click = AsyncMock()
    monkeypatch.setattr(web_controls.Tab, "click", click)
    el = SimpleNamespace(role="AXButton", id="b", title="View", enabled=True,
                         visible=(50, 60, 100, 40), center=(100, 80), ref=object())
    ctx = SimpleNamespace(user_text="Click View")
    assert await bridge.browser_press(el, 111, "Browser", ctx)
    el.center = (460, 210)
    assert not await bridge.browser_press(el, 111, "Browser", ctx)
    click.assert_awaited_once_with(loc)


async def test_handoff_without_reopening_or_replay(target, monkeypatch):
    page = candidate(monkeypatch)
    tab = web_controls.Tab(page, URL, "")
    ctx = SimpleNamespace(extras={})
    monkeypatch.setattr(screen_task, "_front", lambda: target)
    run = AsyncMock(return_value="resolved")
    monkeypatch.setattr(screen_task, "_run_window", run)
    task = grounding.Task("sort records", ("open_url", {"url": URL}))
    source = {"ax_tree", "ax_press"}
    args = (tab, task, ctx, Mock(), "job", source)
    assert await bridge.screen_task_for(*args, target=target) == "resolved"
    tab.steps = 1
    assert not await bridge.screen_task_for(*args, target=target)
    tab.steps = 0
    ctx.extras[screen_task.RESUME] = target
    assert not await bridge.screen_task_for(*args, target=target)
    run.assert_awaited_once()


async def test_ambiguity_and_sensitive_rejection_are_terminal(monkeypatch):
    tab = web_controls.Tab(SimpleNamespace(url=URL, is_closed=lambda: False), URL, "")
    loc = Mock(count=AsyncMock(return_value=0), is_visible=AsyncMock(return_value=True))
    with pytest.raises(bridge.MissingControl):
        await tab.control(loc)
    loc.count.return_value = 2
    with pytest.raises(ValueError) as err:
        await tab.control(loc)
    assert not isinstance(err.value, bridge.MissingControl)
    loc.count.return_value = 1
    monkeypatch.setattr(browser, "_info", AsyncMock(return_value={"tag": "input", "type": "password"}))
    with pytest.raises(ValueError) as err:
        await tab.control(loc)
    assert not isinstance(err.value, bridge.MissingControl)


@pytest.mark.skipif(os.getenv("NEO_TEST_RENDER") != "1", reason="opt-in local Chromium")
@pytest.mark.usefixtures("real_browser")
async def test_passive_prompt_and_focus_handoff(monkeypatch):
    from playwright.async_api import async_playwright

    monkeypatch.setattr(bridge, "_confirmed", lambda data, text: bool(data and text == "Tap to focus"))
    async with async_playwright() as pw:
        client = await pw.chromium.launch()
        page = await client.new_page(offline=True)
        await page.route("**/*", lambda route: route.fulfill(content_type="text/html", body="""
        <title>Keyboarding practice</title>
        <dialog open><p>Optional tracking cookies</p><button>Accept all</button>
          <button onclick="this.parentElement.close()">Decline nonessential</button></dialog>
        <main><button aria-pressed="true">20s</button>
        <div style="position:relative;height:82px;overflow:clip" onclick="this.querySelector('textarea').focus()">
          <textarea autocomplete="off" style="opacity:0;pointer-events:none;position:absolute"></textarea>
          <div style="pointer-events:none;position:absolute;top:22px">Tap to focus</div>
          <div style="display:flex;gap:15px;font:20px monospace;line-height:45px">
            <span>We</span><span>can</span><span>see</span><span>five</span><span>mountains</span>
            <span style="position:absolute;top:150px">offscreen</span>
          </div>
        </div></main>"""))
        await page.goto(URL)
        tab = web_controls.Tab(page, URL, "")
        hint = page.get_by_text("Tap to focus")
        assert not await bridge.focus_prompt(tab, hint)
        assert "Declined" in await browser._decline_consent(page)
        await web_typing.typing_controls.start(tab, 20)
        pair, prompt = await web_typing._prepare(tab, 20)
        assert prompt.items == ["We", "can", "see", "five", "mountains"]
        assert await page.evaluate(web_typing._SAFE, pair)
        await client.close()
