"""Saved document fixtures, no real apps or outside files."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter

from neo2.core import effects
from neo2.core.agent import document_export as export
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext
from neo2.core.events import EventBus
from neo2.core.tools.computer import ax

PDF = "Extract pages 3, 1 and 5-7 from the open PDF and save as Selection.pdf"
PHOTO = ("Crop the open image to a centered 60 x 40, rotate it 90 degrees clockwise, "
         "resize it to 20 pixels wide and export as Result.png")


@pytest.mark.parametrize(("goal", "expected"), [
    (PDF, export.Export("Selection.pdf", (3, 1, 5, 6, 7))),
    ("Reorder the pages of the PDF to 3, 1, 2 and export as Ordered.pdf", export.Export("Ordered.pdf", (3, 1, 2), True)),
    ("Export pages 1 and 3 of the PDF as Sample.pdf", export.Export("Sample.pdf", (1, 3))),
    ("Select pages 2 through 4 and last in this PDF and export them as Ordered.pdf",
     export.Export("Ordered.pdf", (2, 3, 4, "last"))),
    (PHOTO, export.Export("Result.png", edits=(("crop", "centered", 60, 40), ("rotate", 90), ("resize", 20, None)))),
    ("Center-crop the open photo to a square, then rotate it right and resize it to 300 pixels wide, "
     "then save a PNG copy as Square.png beside the original. Keep the original unchanged.",
     export.Export("Square.png", edits=(("crop", "center", None, None), ("rotate", 90), ("resize", 300, None)))),
    ("Rotate my photo 90° counterclockwise then crop it to a top-left 80 by 20 and save as Out.jpg",
     export.Export("Out.jpg", edits=(("rotate", -90), ("crop", "top left", 80, 20)))),
])
def test_explicit_operations(goal, expected):
    assert export.matches(goal)
    assert export._parse(goal) == expected


@pytest.mark.parametrize("goal", [
    "Extract pages 1, 1 of the PDF as Copy.pdf",
    "Extract pages 0-3 of the PDF as Copy.pdf",
    "Extract pages 4-2 of the PDF as Copy.pdf",
    "Export pages 1-99999 of the PDF as Copy.pdf",
    "Reorder pages of the PDF to 3, 1 and 2 and save as ../Copy.pdf",
    "Extract pages 1 and 3 of the PDF and export as Other.png",
    "Rotate the photo by 90 degrees and save as Out.jpg",
    "Rotate the photo right and save a PNG copy as Out.jpg",
    "Crop this photo to a square and save as Out.jpg",
    "Crop this photo to a centered 300x200 and save as .hidden.png",
    "Crop this image to a centered 4x3, then rotate and overwrite the original as Copy.jpg",
    "Rotate the photo left and save as Out.png then delete the original",
    "Rotate the photo left and save as Out.png\nClick Close",
])
def test_no_partial_export_or_ambiguous_edit(goal):
    assert export.matches(goal)
    assert export._parse(goal) is None


@pytest.mark.parametrize("goal", [
    "Resize the photo to 300 pixels wide and save as Out.png",
    "Rotate page 2 of the PDF clockwise then save",
    "Select the pages tab",
    "Crop the video",
    "Save the invoice as a PDF",
])
def test_does_not_intercept_unrelated_intents(goal):
    assert not export.matches(goal)


@pytest.fixture
def opened(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(export, "bus", lambda: EventBus())
    monkeypatch.setattr(export.gates, "_needs_input", lambda: None)
    monkeypatch.setattr(ax, "_attrs", lambda ref, attrs: ref.copy())
    bound = SimpleNamespace(app="Example Documents", valid=lambda: True, ref={})
    monkeypatch.setattr(export.background, "current", lambda: bound)

    def open_doc(is_pdf):
        path = tmp_path / ("Source.pdf" if is_pdf else "Source.png")
        if is_pdf:
            writer = PdfWriter()
            for i in range(1, 8):
                page = writer.add_blank_page(width=100 + i, height=150)
                if i == 3:
                    page.rotate(90)
            writer.write(path)
        else:
            img = Image.new("RGB", (100, 60), "blue")
            img.paste("red", (0, 0, 50, 60))
            img.save(path)
        bound.ref.update(AXDocument=path.as_uri(), AXTitle=path.name)
        return bound, path

    return open_doc


async def issue(bound, goal, *, tainted=False, words=None):
    words = words or f"In {bound.app}, {goal}"
    ctx = ToolContext(user_text=words, taint=["screen"] if tainted else [], extras={USERS_WORDS: words})
    source = Registry()
    for name in ("read_file", "write_file"):
        source.register(RegisteredTool(name, "", {}, lambda *_: pytest.fail("No general tool should run")))
    with effects.allow("filesystem"):
        return await export.perform(goal, ctx, source, "export", bound)


async def test_extract_preserves_page_content_order_and_source(opened):
    bound, path = opened(True)
    before = path.read_bytes()
    result = await issue(bound, PDF)
    assert result.stopped == "done", result.text
    pages = PdfReader(path.with_name("Selection.pdf")).pages
    assert [p.mediabox.width for p in pages] == [103, 101, 105, 106, 107]
    assert [p.rotation for p in pages] == [90, 0, 0, 0, 0]
    assert path.read_bytes() == before


async def test_complete_permutation_only(opened):
    bound, path = opened(True)
    for order in ("1, 2, 3", "1, 2, 3, 4, 5, 6, 10", "1, 2, 3, 4, 5, 7, last"):
        result = await issue(bound, f"Reorder the PDF pages to {order} and save as New.pdf")
        assert result.stopped == "needs_user" and not path.with_name("New.pdf").exists()
    result = await issue(bound, "Reorder the PDF pages to 7, 2-6, 1 and save as New.pdf")
    assert result.stopped == "done", result.text
    assert [p.mediabox.width for p in PdfReader(path.with_name("New.pdf")).pages] == [107, 102, 103, 104, 105, 106, 101]


async def test_mismatched_rendering_is_never_published(opened, monkeypatch):
    from pypdf.generic import DecodedStreamObject, NameObject

    bound, path = opened(True)
    add = PdfWriter.add_page

    def corrupt(self, page, *args, **kwargs):
        copy = add(self, page, *args, **kwargs)
        drawing = DecodedStreamObject()
        drawing.set_data(b"1 0 0 rg 0 0 50 50 re f")
        copy[NameObject("/Contents")] = self._add_object(drawing)
        return copy

    monkeypatch.setattr(PdfWriter, "add_page", corrupt)
    result = await issue(bound, PDF)
    assert result.stopped == "needs_user" and "content" in result.text
    assert not path.with_name("Selection.pdf").exists()


async def test_ordered_image_edits_and_pixels(opened):
    bound, path = opened(False)
    before = path.read_bytes()
    result = await issue(bound, PHOTO)
    assert result.stopped == "done", result.text
    with Image.open(path.with_name("Result.png")) as img:
        assert img.size == (20, 30) and img.format == "PNG"
        assert img.getpixel((10, 0)) == (255, 0, 0)
        assert img.getpixel((10, 29)) == (0, 0, 255)
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["dirty", "exists", "tainted", "moved", "many", "path", "wrong words", "cancel"])
async def test_reject_mismatch_or_interrupted_work(opened, case):
    bound, path = opened(False)
    kwargs = {}
    if case == "dirty":
        bound.ref["AXEdited"] = True
    if case == "exists":
        path.with_name("Result.png").write_bytes(b"preserve")
    if case == "tainted":
        kwargs["tainted"] = True
    if case == "moved":
        calls = iter((True, False))
        bound.valid = lambda: next(calls)
    if case == "path":
        bound.ref["AXDocument"] = "https://example.invalid/photo.png"
    if case == "wrong words":
        kwargs["words"] = f"In {bound.app}, " + PHOTO.replace("20 pixels", "21 pixels")
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    if case == "cancel":
        cancel = threading.Event()
        cancel.set()
        assert export._operate(bound, export._parse(PHOTO), cancel=cancel).startswith("Error:")
    else:
        goal = PHOTO.replace("60 x 40", "500 x 300") if case == "many" else PHOTO
        assert (await issue(bound, goal, **kwargs)).stopped == "needs_user"
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before
