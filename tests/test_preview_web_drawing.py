"""End-to-end browser drawing in a fresh, offline, headless Chromium. No provider calls."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from neo2.core.agent import web_controls, web_drawing

pytestmark = pytest.mark.skipif(os.getenv("NEO_TEST_RENDER") != "1", reason="opt-in local Chromium")
_HOME = "https://studio.example/board"
_CHILD = "https://embed.example/art"
_START = f"""
<button type="button" onclick="setTimeout(() => openBoard(this), 180)">Start a new whiteboard</button>
<script>
function openBoard(button) {{
  // Analytics and hidden frames may appear before the drawing frame.
  for (let i=0; i<16; i++) {{
    const hidden = document.createElement('iframe');
    hidden.hidden = true;
    document.body.append(hidden);
  }}
  const frame = document.createElement('iframe');
  frame.src = '{_CHILD}';
  frame.width = 790; frame.height = 570;
  frame.style = 'margin:35px 0 0 42px;border:4px solid gray';
  button.replaceWith(frame);
}}
</script>
"""
_BOARD = """
<style>
body {margin:0;padding:20px;}
button {display:block;margin-bottom:15px;}
canvas {display:block;background:white;outline:1px solid #bbb;}
</style>
<button type="button" aria-pressed="false">Pencil</button>
<canvas width="700" height="455" aria-label="Whiteboard"></canvas>
<script>
const canvas = document.querySelector('canvas'), pen = document.querySelector('button');
const ctx = canvas.getContext('2d');
const counters = window.activity = {selections:0,downs:0,ups:0,moves:0,unexpected:0,left:700};
const mode = 'MODE';
if (mode === 'active') pen.ariaPressed = 'true';
if (mode === 'expanded') pen.ariaExpanded = 'true';
if (mode === 'unknown') pen.removeAttribute('aria-pressed');
if (mode === 'create') {
  const create = document.createElement('button');
  create.textContent = 'Create a new canvas';
  create.onclick = () => counters.unexpected++;
  document.body.append(create);
}
if (mode === 'radio' || mode === 'label') {
  const label = document.createElement('label');
  label.innerHTML = '<input type="radio" aria-label="Draw" style="opacity:0">Draw';
  if (mode === 'label') label.setAttribute('role','button');
  const radio = label.querySelector('input');
  radio.onclick = () => {
    counters.selections++;
    pen.ariaPressed = String(radio.checked);
  };
  pen.replaceWith(label);
}
if (mode === 'overlay') {
  const overlay = document.createElement('button');
  overlay.textContent = 'Hidden action';
  overlay.style = 'position:absolute;left:320px;top:120px;width:100px;height:60px;opacity:0';
  overlay.onclick = () => counters.unexpected++;
  document.body.append(overlay);
}
if (mode === 'occupied' || mode === 'partial') {
  ctx.fillStyle = '#008c68';
  for (let x=0; x<(mode === 'occupied' ? 700 : 205); x+=15) ctx.fillRect(x,0,6,455);
}
pen.addEventListener('click', event => {
  if (!event.isTrusted) counters.unexpected++;
  counters.selections++;
  if (mode === 'delayed') setTimeout(() => pen.ariaPressed = 'true', 160);
  else if (!['disabled','unknown','expanded'].includes(mode)) pen.ariaPressed = String(pen.ariaPressed !== 'true');
  if (mode === 'replace') history.replaceState(null,'','/other');
});
ctx.lineWidth = 4;
ctx.lineJoin = ctx.lineCap = 'round';
ctx.strokeStyle = '#2255dd';
canvas.addEventListener('pointerdown', e => {
  if (!e.isTrusted || pen.ariaPressed !== 'true' || e.button !== 0) counters.unexpected++;
  counters.downs++;
  ctx.beginPath();
  ctx.moveTo(e.offsetX,e.offsetY);
});
canvas.addEventListener('pointermove', e => {
  if (!e.buttons) return;
  if (!e.isTrusted || pen.ariaPressed !== 'true') counters.unexpected++;
  counters.left = Math.min(counters.left,e.offsetX);
  counters.moves++;
  if (counters.moves === 1 && mode === 'navigate') history.replaceState(null,'','/another-board');
  if (counters.moves === 1 && mode === 'deselect') pen.removeAttribute('aria-pressed');
  if (mode !== 'no-ink' && pen.ariaPressed === 'true') {
    ctx.lineTo(e.offsetX,e.offsetY);
    ctx.stroke();
  }
});
document.addEventListener('pointerup', e => {if (e.target === canvas) counters.ups++;});
</script>
"""


@pytest.fixture
async def board(real_browser, monkeypatch):
    from playwright.async_api import async_playwright

    # Frame DNS checks must stay local too. Only the explicitly routed frame is eligible.
    monkeypatch.setattr(web_drawing.policy, "private_host", lambda url: "" if url == _CHILD else "unmapped")
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page(offline=True, service_workers="block", viewport={"width": 1060, "height": 760})
            page.set_default_timeout(3500)
            failures = []
            page.on("pageerror", lambda exc: failures.append(str(exc)))

            async def open_page(mode="blank", *, embedded=False, goal="Draw a triangle", fresh=True, navigate=True):
                html = _BOARD.replace("MODE", mode)
                documents = {_HOME: _START if embedded else html, _CHILD: html}

                async def reply(route):
                    if route.request.url not in documents:
                        failures.append(route.request.url)
                        return await route.abort()
                    await route.fulfill(content_type="text/html", body=documents[route.request.url])

                await page.route("**/*", reply)
                if navigate:
                    await page.goto(_HOME)
                return web_controls.Tab(page, _HOME, goal, allow_start=fresh)

            yield open_page
            assert not failures
        finally:
            await browser.close()


async def _run(tab):
    return await web_drawing.run(tab, tab.goal, None, {"drag", "screenshot"})


@pytest.mark.parametrize("mode", ["blank", "partial", "active", "create", "radio", "label", "delayed"])
async def test_real_pointer_and_pen_selection(board, mode):
    tab = await board(mode)
    result = await _run(tab)
    counts = await tab.page.evaluate("activity")
    assert "verified" in result
    assert counts["selections"] == (0 if mode == "active" else 1)
    assert counts["downs"] == counts["ups"] == 1
    assert counts["moves"] > 3 and counts["unexpected"] == 0
    if mode == "partial":
        assert counts["left"] > 205  # stayed clear of the existing work


@pytest.mark.parametrize("mode", ["occupied", "disabled", "overlay", "replace", "expanded", "unknown"])
async def test_no_strokes_on_unverified_board(board, mode):
    tab = await board(mode)
    with pytest.raises(ValueError):
        await _run(tab)
    counts = await tab.page.evaluate("activity")
    assert counts["downs"] == counts["moves"] == counts["unexpected"] == 0


async def test_no_visible_ink_stops_before_second_stroke(board):
    tab = await board("no-ink", goal="Draw an arrow")
    with pytest.raises(ValueError, match="marks"):
        await _run(tab)
    counts = await tab.page.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 1
    assert counts["moves"] > 3 and counts["unexpected"] == 0


async def test_losing_selection_during_a_stroke_releases_the_button(board):
    tab = await board("deselect", goal="Draw an arrow")
    with pytest.raises(ValueError, match="pen changed"):
        await _run(tab)
    counts = await tab.page.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 1


async def test_embedded_board_appears_after_start(board):
    tab = await board(embedded=True, goal="Draw an arrow")
    result = await _run(tab)
    assert "verified" in result and tab.page.url == _HOME
    counts = await tab.page.frame(url=_CHILD).evaluate("activity")
    assert counts["selections"] == 1 and counts["unexpected"] == 0
    assert counts["downs"] == counts["ups"] == 2
    assert counts["moves"] > 3


@pytest.mark.parametrize("owned", [True, False])
async def test_follow_up_never_starts_another_board(board, owned):
    tab = await board(embedded=True, fresh=False)
    if owned:
        tab.owner = SimpleNamespace(current=tab.page, shown={id(tab.page): tab.start})
    with pytest.raises(ValueError, match="open the board"):
        await _run(tab)
    assert tab.steps == 0
    assert await tab.page.locator("iframe").count() == 0


async def test_second_request_finds_space_around_existing_strokes(board):
    tab = await board("create", fresh=False)
    await _run(tab)
    tab.goal = "Draw a circle"
    await _run(tab)
    counts = await tab.page.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 2
    assert counts["selections"] == 1 and not counts["unexpected"]


async def test_separate_open_and_drawing_commands_on_one_managed_tab(board, monkeypatch):
    """An offline browser, with NEO's real open, tab ownership, pen and verification code."""
    from neo2.core.agent import fastpath, grounding, screen_task
    from neo2.core.agent.registry import USERS_WORDS, ToolContext, registry
    from neo2.core.config import settings
    from neo2.core.tools import browser, load_all

    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    monkeypatch.setattr(settings(), "fast_paths", True)
    monkeypatch.setattr(settings(), "browser_view", "window")
    load_all()
    page = (await board("create", navigate=False)).page
    owner = browser._Browser()
    owner._ctx = page.context
    monkeypatch.setattr(browser, "_b", owner)
    monkeypatch.setattr(web_drawing.policy, "private_host", lambda url: "" if url == _HOME else "unmapped")
    monkeypatch.setattr(screen_task.gates, "_needs_input", lambda: pytest.fail("unexpected native input"))

    def command(words):
        return ToolContext(user_text=words, origin="user", extras={USERS_WORDS: words})

    words = f"Open {_HOME} in your browser"
    name, args = fastpath.match(words)
    assert name == "browser_open"
    opened = await registry().invoke(name, args, command(words))
    assert opened.ok and owner.current is page and owner.shown[id(page)] == _HOME
    assert (await page.evaluate("activity"))["downs"] == 0
    for shape in ("triangle", "circle"):
        words = f"Draw a {shape} on the whiteboard in your browser"
        result = await screen_task.run(grounding.request(words), command(words), None, "test")
        assert result.stopped == "done" and "verified" in result.text, result.text
        assert owner.pages() == [page] and page.url == _HOME
    counts = await page.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 2
    assert counts["selections"] == 1 and not counts["unexpected"]


async def test_cancel_mid_stroke_releases_button(board):
    tab = await board()
    task = asyncio.create_task(_run(tab))
    try:
        await tab.page.wait_for_function("activity.moves >= 1")
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    counts = await tab.page.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 1 and counts["unexpected"] == 0
    await tab.page.mouse.move(55, 112)
    assert await tab.page.evaluate("activity.moves") == counts["moves"]


@pytest.mark.parametrize("embedded", [False, True])
async def test_url_change_during_drag_stops_in_flight(board, embedded):
    tab = await board("navigate", embedded=embedded)
    with pytest.raises(ValueError):
        await _run(tab)
    frame = tab.page.frames[-1] if embedded else tab.page
    counts = await frame.evaluate("activity")
    assert counts["downs"] == counts["ups"] == 1
    assert counts["moves"] <= 3  # stop as soon as navigation is observable, even on the same origin
