"""Exercise real local canvas, input and downloads without a live model or network."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from xml.etree import ElementTree

import pytest

from neo2.core import effects
from neo2.core.agent import local_board, web_controls

pytestmark = pytest.mark.skipif(os.getenv("NEO_TEST_RENDER") != "1", reason="opt-in local Chromium")
HTML = Path(__file__).parents[1] / "neo2/core/agent/whiteboard.html"
SHAPE = dict(points=[[100, 100], [300, 100], [300, 300], [100, 300]], color="#222222",
             closed=True, fill="#aaffff", width=4)
LABEL = dict(x=200, y=400, color="#111111", size=24, text="A & B </text><script>1</script>", align="left")


def scene(*strokes):
    return dict(width=1200, height=800, strokes=list(strokes))


@pytest.fixture
async def page(real_browser):
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        client = await pw.chromium.launch()
        try:
            page = await client.new_page(offline=True, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: errors.append(request.url))
            await page.set_content(HTML.read_text(encoding="utf-8"))
            assert await page.evaluate("neoBoard.ready")
            yield page
            assert not errors
        finally:
            await client.close()


async def test_apply_batch_verify_ink_and_undo(page):
    assert await page.evaluate("neoBoard.snapshot()") == dict(
        revision=0, count=0, ink=0, bounds=None, scene=scene()
    )
    await page.emulate_media(reduced_motion="no-preference")
    result = await page.evaluate("""async input => {
        const p = neoBoard.apply(input);
        const before = neoBoard.snapshot();
        return [before.count, await p];
    }""", scene(SHAPE, LABEL))
    assert result[0] == 0
    assert result[1]["revision"] == 1
    assert result[1]["count"] == 2 and result[1]["ink"] > 40000
    assert result[1]["bounds"][:2] == [98, 98]
    await page.keyboard.press("Control+z")
    cleared = await page.evaluate("neoBoard.snapshot()")
    assert cleared["count"] == cleared["ink"] == 0
    await page.keyboard.press("Control+Shift+z")
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(SHAPE, LABEL)
    await page.emulate_media(reduced_motion="reduce")
    result = await page.evaluate("s => neoBoard.apply(s)", scene(SHAPE))
    assert result["count"] == 3
    await page.locator("#undo").click()
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(SHAPE, LABEL)
    assert not await page.evaluate("""async batch => {
        try { await neoBoard.apply(batch); return true; } catch { return false; }
    }""", scene(SHAPE, dict(SHAPE, color="url(fake)")))
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(SHAPE, LABEL)


async def test_manual_editing_zoom_and_keyboard(page):
    await page.evaluate("s => neoBoard.apply(s)", scene(SHAPE))
    rect = await page.locator("#ink").bounding_box()

    def pos(x, y):
        return rect["x"] + x * rect["width"] / 1200, rect["y"] + y * rect["height"] / 800

    async def drag(start, end):
        await page.mouse.move(*pos(*start))
        await page.mouse.down()
        await page.mouse.move(*pos(*end), steps=8)
        await page.mouse.up()

    initial_ink = await page.evaluate("neoBoard.snapshot().ink")
    await page.mouse.click(*pos(700, 100))
    assert await page.evaluate("neoBoard.snapshot().ink") > initial_ink
    await page.locator("#undo").click()
    await page.keyboard.press("v")
    await drag((200, 200), (400, 400))
    moved = await page.evaluate("neoBoard.snapshot().scene.strokes[0].points[0]")
    assert moved == pytest.approx([300, 300], abs=2)
    await page.keyboard.press("Shift+ArrowRight")
    assert await page.evaluate("neoBoard.snapshot().scene.strokes[0].points[0][0]") == moved[0] + 10
    await page.get_by_role("button", name="Blue").click()
    await drag((600, 600), (1000, 600))
    manual = await page.evaluate("neoBoard.snapshot().scene.strokes[1]")
    assert manual["color"] == "#2563dc" and len(manual["points"]) >= 8
    await page.keyboard.press("e")
    await page.mouse.click(*pos(750, 600))
    assert await page.evaluate("neoBoard.snapshot().count") == 1
    await page.locator("#undo").click()
    await page.keyboard.press("v")
    await page.keyboard.press("Tab")
    await page.keyboard.press("Delete")
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(manual)
    await page.locator("#in").click()
    assert (await page.locator("#ink").bounding_box())["width"] > rect["width"]
    await page.locator("#fit").click()
    assert (await page.locator("#ink").bounding_box())["width"] == rect["width"]


async def test_download_escapes_labels_and_preserves_geometry(page):
    await page.evaluate("s => neoBoard.apply(s)", scene(SHAPE, LABEL))

    async def export(ext):
        await page.locator("#export").click()
        async with page.expect_download(timeout=5000) as download:
            await page.locator("#" + ext).click()
        return (await (await download.value).path()).read_bytes()

    svg = ElementTree.fromstring(await export("svg"))
    assert [node.tag.split("}")[-1] for node in svg] == ["path", "text"]
    assert svg[0].get("d").endswith("Z") and svg[1].text == LABEL["text"]
    png = await export("png")
    assert png.startswith(b"\x89PNG") and struct.unpack(">II", png[16:24]) == (2400, 1600)


@pytest.fixture
async def boards(real_browser, monkeypatch, tmp_path):
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        monkeypatch.setattr(web_controls, "_instance", browser)
        monkeypatch.setattr(local_board, "_boards", {})
        monkeypatch.setenv("HOME", str(tmp_path))
        try:
            yield local_board._boards
        finally:
            monkeypatch.setattr(web_controls, "_instance", None)
            await browser.close()


async def test_host_append_requires_one_original_document(boards):
    with pytest.raises(ValueError, match="exactly one"):
        await local_board.append(scene(SHAPE))
    assert "blank" in await local_board.show(None)
    page, = boards
    assert page.url == "about:blank"
    assert "Added" in await local_board.append(scene(SHAPE))
    await local_board.show(scene(LABEL))
    assert len(boards) == 2
    with pytest.raises(ValueError, match="exactly one"):
        await local_board.append(scene(SHAPE))
    other = next(p for p in boards if p != page)
    await other.close()
    assert list(boards) == [page]
    with pytest.raises(ValueError, match="verify"):
        await local_board.append(scene(dict(LABEL, x=-2000)))
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(SHAPE)
    await local_board.append(scene(LABEL))
    assert await page.evaluate("neoBoard.snapshot().scene") == scene(SHAPE, LABEL)
    await page.goto("about:blank")
    assert not boards
    with pytest.raises(ValueError, match="exactly one"):
        await local_board.append(scene(SHAPE))
    with pytest.raises(ValueError, match="verify"):
        await local_board.show(scene(dict(SHAPE, points=[])))
    assert not boards


async def test_host_exports_only_trusted_clicks_and_never_overwrites(boards, tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    original = downloads / "Whiteboard.svg"
    original.write_text("keep")
    await local_board.show(scene(LABEL))
    page, = boards
    assert list(downloads.iterdir()) == [original]
    with effects.allow("filesystem"):
        # A synthetic click and an unrelated blob with the expected name must not be saved.
        await page.evaluate("document.getElementById('svg').click()")
        async with page.expect_download(timeout=3000):
            await page.evaluate("""() => {
                const link = document.createElement('a');
                link.href = URL.createObjectURL(new Blob(['<svg/>'], {type:'image/svg+xml'}));
                link.download = 'Whiteboard.svg';
                link.click();
            }""")
        for ext, filename in (("svg", "Whiteboard (2).svg"), ("png", "Whiteboard.png")):
            await page.locator("#export").click()
            await page.locator("#" + ext).click()
            await page.locator("#status").filter(has_text=filename).wait_for(state="visible", timeout=4000)
    assert original.read_text() == "keep"
    assert ElementTree.parse(downloads / "Whiteboard (2).svg").getroot()[0].text == LABEL["text"]
    assert (downloads / "Whiteboard.png").read_bytes().startswith(b"\x89PNG")
    assert len(list(downloads.iterdir())) == 3


async def test_host_missing_downloads_never_creates_folders(boards, tmp_path):
    await local_board.show(scene(SHAPE))
    page, = boards
    with effects.allow("filesystem"):
        await page.locator("#export").click()
        await page.locator("#svg").click()
        await page.locator("#status").filter(has_text="save to Downloads").wait_for(state="visible")
    assert not (tmp_path / "Downloads").exists()


async def test_offline_flowchart_from_drawing_prompt(boards):
    from neo2.core.agent import drawing

    plan = await drawing.make_scene("draw a flowchart Draft -> Review -> Publish", provider=None)
    await local_board.show(plan)
    page, = boards
    rendered = await page.evaluate("neoBoard.snapshot()")
    assert [s["text"] for s in rendered["scene"]["strokes"] if "text" in s] == ["Draft", "Review", "Publish"]
    assert rendered["count"] == len(plan["strokes"]) and rendered["ink"] > 100000
    await page.keyboard.press("Control+z")
    assert await page.evaluate("neoBoard.snapshot().ink") == 0
