"""NEO's offline, editable whiteboard. The page owns the drawing and its undo history."""
from __future__ import annotations

import asyncio
import os
from contextlib import suppress
from pathlib import Path

from neo2.core import effects
from neo2.core.agent import web_controls

_HTML = Path(__file__).with_name("whiteboard.html")
_boards: dict = {}
# A JSHandle pins the original board object to its own execution context. Never look up
# a replacement API on a subsequent page, even one at the same about:blank URL.
_RENDER = """async (board, scene) => {
    if (board !== window.neoBoard || !board.ready || location.href !== 'about:blank') return false;
    const before = board.snapshot();
    if (scene === null)
        return !before.revision && !before.count && !before.ink && before.bounds === null;
    if (!scene.strokes.length) return false;
    const result = await board.apply(scene);
    const after = board.snapshot();
    const [l,t,r,b] = after.bounds || [];
    return after.revision === before.revision + 1 && result.revision === after.revision &&
        after.count === before.count + scene.strokes.length && after.count === result.count &&
        after.scene.strokes.length === after.count && after.ink === result.ink && after.ink > 0 &&
        0 <= l && l < r && r <= scene.width && 0 <= t && t < b && b <= scene.height;
}"""


def _save(path: Path, ext: str) -> str:
    """Only a browser-managed file and a fixed format. User files are never opened for writing."""
    signature = {"png": b"\x89PNG\r\n\x1a\n", "svg": b"<svg"}.get(ext)
    if not signature or not 0 < path.stat().st_size <= 64 * 1024 * 1024:
        raise ValueError("Invalid export.")
    data = path.read_bytes()
    if not data.startswith(signature):
        raise ValueError("Invalid image format.")
    effects.guard("filesystem", "export a whiteboard drawing to Downloads")
    folder = os.open(Path.home() / "Downloads", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for n in range(1, 1001):
            suffix = "" if n == 1 else f" ({n})"
            name = f"Whiteboard{suffix}.{ext}"
            try:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
            except FileExistsError:
                continue
            original = os.fstat(fd)
            try:
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                saved = os.stat(name, dir_fd=folder, follow_symlinks=False)
                if os.path.samestat(original, saved) and saved.st_size == len(data):
                    return name
                raise OSError("Export changed during save.")
            except OSError:
                with suppress(OSError):
                    if os.path.samestat(original, os.stat(name, dir_fd=folder, follow_symlinks=False)):
                        os.unlink(name, dir_fd=folder)
                raise
        raise FileExistsError("No unused filename.")
    finally:
        os.close(folder)


def _live(page):
    return not page.is_closed() and page.url == "about:blank" and page in _boards


async def _download(download):
    """Do not accept filenames, blob URLs or messages from general web content."""
    page = download.page
    try:
        if not _live(page) or not download.url.startswith("blob:"):
            return
        board = _boards[page]
        ext = await board.evaluate(
            "(b,url) => b === window.neoBoard && location.href === 'about:blank' && b.claimExport(url)",
            download.url,
        )
        if ext not in ("svg", "png") or download.suggested_filename != f"Whiteboard.{ext}":
            return
        path = await download.path()
        if not path or not _live(page) or _boards[page] is not board:
            return
        name = await asyncio.to_thread(_save, path, ext)
        message = f"Saved {name} in Downloads"
    except Exception:
        message = "Couldn’t save to Downloads."
    finally:
        with suppress(Exception):
            await download.delete()
    if _live(page):
        with suppress(Exception):
            await _boards[page].evaluate(
                """(b,msg) => {
                    if (b === window.neoBoard) document.getElementById('status').textContent = msg;
                }""", message,
            )


async def _render(page, scene):
    try:
        board = _boards[page]
        if not await board.evaluate(_RENDER, scene) or not _live(page) or _boards[page] is not board:
            raise ValueError
    except Exception as exc:
        raise ValueError("I couldn't verify the drawing. Check that the NEO whiteboard is open and idle.") from exc


async def show(scene) -> str:
    """Open a fresh isolated board. Explicitly passing None requests a blank page."""
    page = None
    try:
        page = await web_controls._new_page(local=True)
        if page.url != "about:blank":
            raise ValueError("I couldn't open a local whiteboard.")
        await page.set_content(_HTML.read_text(encoding="utf-8"))
        board = await page.evaluate_handle("window.neoBoard")
        _boards[page] = board
        page.on("close", lambda *_: _boards.pop(page, None))
        page.on("framenavigated", lambda frame: _boards.pop(page, None) if frame == page.main_frame else None)
        page.on("download", _download)
        await _render(page, scene)
        return "Opened a blank NEO whiteboard." if scene is None else "Drew it on a new NEO whiteboard."
    except BaseException as exc:
        if page is not None:
            _boards.pop(page, None)
            with suppress(Exception):
                await page.context.close()
        if isinstance(exc, Exception) and not isinstance(exc, ValueError):
            raise ValueError("I couldn't open the local NEO whiteboard.") from exc
        raise


async def append(scene) -> str:
    """Continue only on the single live board, without activating the user's window."""
    pages = [page for page in _boards if _live(page)]
    if len(pages) != 1 or scene is None:
        raise ValueError("I need exactly one open NEO whiteboard to add to it.")
    await _render(pages[0], scene)
    return "Added the drawing to your NEO whiteboard."
