"""Offline checks for buffered, focus-bound transcription in Preview."""
from __future__ import annotations

import asyncio
import io
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from neo2.core.agent import grounding, passage, web_controls, web_typing
from neo2.core.config import settings
from neo2.core.tools.computer.ocr import Line

GOAL = "Take the 25-second English typing test. Type the passage using real keys. Tell me the score."
ROWS = ("Fresh red cherries", "glow on the table.", "Will you take some?", "There are dozens.", "Take a few more.")


def test_explicit_practice(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    task = grounding.request("Open https://example.org/ and " + GOAL)
    assert grounding.explicit(task)
    assert web_controls._handler(task.goal) is web_typing
    assert web_controls._handler("Run a 1 minute keyboarding drill") is web_typing


@pytest.mark.parametrize("goal", [
    "Explain a 25-second typing test", "Take a typing test", "Run a 15 second contest",
    "Take a 20-second typing test or the 45s typing test", "Take a 25-second typing test and submit the score",
    "Do not take the 30s typing test", "Take a 10s typing test and log in", "Do the 1 min typing exam",
])
def test_scope(goal):
    assert web_controls._handler(goal) is not web_typing


@pytest.mark.parametrize("text", ["a\nb", "\t", "\b", "a\x1bZ", "ab\u202ec", "x" * 4097])
def test_no_commands(text):
    with pytest.raises(ValueError):
        passage.printable(text)


def frame(*labels):
    buf = io.BytesIO()
    image = Image.new("RGB", (440, 240), "white")
    pen = ImageDraw.Draw(image)
    for n, text in enumerate(labels):
        pen.text((20, 41 + n * 65), text, fill="black", font_size=20)
    image.save(buf, "PNG")
    return buf.getvalue()


def test_overlapping_lines_read_once(monkeypatch):
    header = Line("Active mode", 1, (185, 1, 130, 18))
    echo = Line("Fresh red", 1, (20, 73, 104, 18))
    rows = [Line(s, .96, (20, y, 205, 20)) for s, y in zip(ROWS[:3], (43, 110, 172), strict=True)]
    last = Line(ROWS[3], 1, (20, 7, 204, 20))
    reads = Mock(side_effect=[[header, *rows, echo], [last]])
    monkeypatch.setattr(passage, "_read", reads)
    prompt = passage.Passage.read(frame(*ROWS[:3]))
    assert prompt.rows == ROWS[:3]
    assert prompt.advance(frame(*ROWS[:3]), 2) == 0
    assert prompt.advance(frame(*reversed(ROWS[:3])), 1) == 0
    assert prompt.advance(frame(*ROWS[1:4]), 1) == 1
    assert prompt.rows == ROWS[1:4]
    assert reads.call_count == 2
    assert reads.call_args.args[0].height < 50


def test_play():
    page = Mock()
    page.evaluate = AsyncMock(return_value=True)
    page.keyboard.type = AsyncMock()
    tab = SimpleNamespace(page=page, check=Mock())
    pair = [SimpleNamespace(screenshot=AsyncMock(return_value=b"frame"))]
    prompt = SimpleNamespace(rows=ROWS[:3])

    def advance(shot, consumed):
        assert consumed == 2
        prompt.rows = ROWS[2:5]
        return 2

    prompt.advance = advance
    page.evaluate.side_effect = [True] * (len(" ".join(ROWS[:3])) + 2) + [False]
    count = asyncio.run(web_typing._play(tab, pair, prompt, float("inf")))
    expected = " ".join(ROWS[:3]) + " "
    assert count == len(expected)
    assert [args.args[0] for args in page.keyboard.type.call_args_list] == list(expected)
    assert not asyncio.run(web_typing._send(tab, pair, "expired", 0))


def test_full_page_and_partial_last_line(monkeypatch):
    rows = [Line(s, .96, (20, 43 + 65 * i, 205, 20)) for i, s in enumerate(ROWS[:3])]
    next_lines = [Line(s, 1, (20, 6 + 65 * i, 200, 20)) for i, s in enumerate(ROWS[3:])]
    reads = Mock(side_effect=[rows, next_lines])
    monkeypatch.setattr(passage, "_read", reads)
    prompt = passage.Passage.read(frame(*ROWS[:3]))
    shot = frame(*ROWS[3:])
    assert prompt.advance(shot, 2) == 0
    assert prompt.advance(shot, 3) == 3
    assert prompt.rows == ROWS[3:]
    assert not prompt.advance(shot, 2)
    assert reads.call_count == 2


def test_new_words_only():
    words = web_typing.Words(["Capers", "olives", "nuts", "dates", "walnuts", "pickles", "ham", "cake"])
    assert not words.append("please replace this with something else")
    assert not words.append("dates walnuts pickles ham cake dates walnuts pickles ham cake fruit")
    assert words.append("nuts dates walnuts pickles ham cake bread fruit")
    assert not words.append("nuts dates walnuts pickles ham cake bread fruit")
    assert words.items == ["Capers", "olives", "nuts", "dates", "walnuts", "pickles", "ham", "cake", "bread", "fruit"]


@pytest.mark.skipif(os.environ.get("NEO_TEST_RENDER") != "1", reason="opt-in local Chromium")
def test_grouped_words(real_browser):
    from playwright.async_api import async_playwright

    async def run():
        address = "https://exercise.example/"
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            page = await browser.new_page()
            await page.route("**/*", lambda r: r.fulfill(content_type="text/html", body="""
            <meta charset="utf-8"><main><h1>Typing practice</h1><button aria-pressed="true">12s</button>
            <div style="position:relative;width:480px;height:90px">
            <div style="padding:5px;font-size:18px"></div>
            <textarea autofocus style="position:absolute;inset:0;width:100%;height:100%;opacity:0"></textarea>
            </div></main>
            <script>
                const box=document.querySelector('div div'), field=document.querySelector('textarea');
                let s='Cats like sitting on a high chair or a low couch. ';
                const draw=()=>box.replaceChildren(...Array.from(s,c=>{
                    let span=document.createElement('span');span.innerText=c===' '?'\u00a0':c;return span;
                }));
                draw();
                field.oninput=()=>{
                  if(field.value==='Cats like ') {s=s.substring(10)+'Dogs like toys. ';draw();}
                };
            </script>"""))
            await page.goto(address)
            tab = web_controls.Tab(page, address, "")
            await web_typing.typing_controls.start(tab, 12)
            pair, prompt = await web_typing._prepare(tab, 12)
            await web_typing._play(tab, pair, prompt, float("inf"))
            expected = "Cats like sitting on a high chair or a low couch. Dogs like toys. "
            assert await page.locator("textarea").input_value() == expected
            await browser.close()

    asyncio.run(run())


@pytest.mark.skipif(os.environ.get("NEO_TEST_RENDER") != "1", reason="opt-in local Chromium")
@pytest.mark.parametrize("steal", [False, True])
def test_keydown_only(real_browser, steal):
    from playwright.async_api import async_playwright

    async def run():
        address = "https://fixture.example/"
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            page = await browser.new_page()
            await page.route("**/*", lambda r: r.fulfill(content_type="text/html", body="""
            <main><label>Duration<select><option>1 min</option><option>12 sec</option></select></label>
            <button onclick="this.parentElement.hidden=true; document.querySelector('section').hidden=false;
               document.querySelector('textarea').focus()">Begin exercise</button></main>
            <section hidden><h1>12s keyboarding drill</h1>
            <blockquote>Five bright stars lit the evening sky!</blockquote>
            <textarea></textarea><input type=password><output></output></section>
            <script>
              const out=document.querySelector('output');
              document.querySelector('textarea').onkeydown=e=>{
                e.preventDefault();
                if(e.key.length===1) out.textContent+=e.key;
                if(out.textContent.length===5 && STEAL) document.querySelector('input').focus();
              };
            </script>""".replace("STEAL", "true" if steal else "false")))
            await page.goto(address)
            tab = web_controls.Tab(page, address, "")
            await web_typing.typing_controls.start(tab, 12)
            pair, prompt = await web_typing._prepare(tab, 12)
            assert prompt == "Five bright stars lit the evening sky!"
            count = await web_typing._play(tab, pair, prompt, float("inf"))
            assert count == (5 if steal else len(prompt))
            assert await page.locator("output").text_content() == prompt[:count]
            assert not await page.locator("input").input_value()
            await browser.close()

    asyncio.run(run())
