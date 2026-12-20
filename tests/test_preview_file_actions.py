"""Offline-only file operations with generated files and a fake AX document."""
from __future__ import annotations

import io
import os
import threading
import zipfile
from types import SimpleNamespace

import pytest
from pypdf import PdfReader, PdfWriter

from neo2.core import effects
from neo2.core.agent import file_actions as fa
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext


def _sample(path, encrypted=False):
    writer = PdfWriter()
    for n in range(5):
        writer.add_blank_page(100 + n, 180 + n)
    writer.pages[3].rotate(90)
    if encrypted:
        writer.encrypt("example")
    writer.add_metadata({"/Title": "Temporary portfolio"})
    data = io.BytesIO()
    writer.write(data)
    path.write_bytes(data.getvalue())
    return data.getvalue()


@pytest.fixture
def scene(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(fa.gates, "_needs_input", lambda: None)
    path = tmp_path / "Sample pages.pdf"
    _sample(path)
    window = {"AXTitle": path.name, "AXDocument": path.as_uri()}
    target = SimpleNamespace(valid=lambda: True, ref=window, app="Studio")
    monkeypatch.setattr(fa.ax, "_attrs", lambda w, _: w.copy())
    monkeypatch.setattr(fa.window_commands, "_directory", lambda bound: tmp_path)
    monkeypatch.setattr(fa.background, "current", lambda: target)
    return target, path


async def issue(scene, goal, *, taint=False, author=True, tools=("read_file", "write_file", "edit_file")):
    target, _ = scene
    words = f"In {target.app}, {goal}."
    ctx = ToolContext(user_text=words, taint=["screen"] if taint else [], extras={USERS_WORDS: words} if author else {})
    source = Registry()
    for name in tools:
        source.register(RegisteredTool(name, "", {}, lambda *_: pytest.fail("unexpected general tool")))
    with effects.allow("filesystem"):
        result = await fa.perform(goal, ctx, source, "fixture", target)
    assert {t.name for t in source.all()} == set(tools)
    return result


@pytest.mark.parametrize(("goal", "page", "angle"), [
    ("select the fourth page of this five-page document, rotate it clockwise by 90 degrees and save it. "
     "Leave pages one, two, three and five unchanged", 4, 180),
    ("rotate page 4 counterclockwise and save", 4, 0),
    ("turn the last page 180 degrees and save the document", 5, 180),
    ("rotate page three to the right and save it", 3, 90),
    ("choose page number 1, then rotate it 270° clockwise and save changes", 1, 270),
])
async def test_verified_pdf_change_is_only_one_page(scene, goal, page, angle):
    _, path = scene
    before = path.read_bytes()
    assert fa.matches(goal)
    result = await issue(scene, goal)
    assert result.stopped == "done", result.text
    data = path.read_bytes()
    assert data.startswith(before)
    pdf = PdfReader(io.BytesIO(data), strict=True)
    expected = [0, 0, 0, 90, 0]
    expected[page - 1] = angle
    assert [p.rotation for p in pdf.pages] == expected
    assert [p.mediabox.width for p in pdf.pages] == list(range(100, 105))
    assert pdf.metadata.title == "Temporary portfolio"
    # The native PDF engine should see the same revision without UI automation.
    import Quartz as Q

    native = Q.CGPDFDocumentCreateWithProvider(Q.CGDataProviderCreateWithCFData(data))
    assert [Q.CGPDFPageGetRotationAngle(Q.CGPDFDocumentGetPage(native, n + 1)) % 360 for n in range(5)] == expected


@pytest.mark.parametrize("goal", [
    "select page 4 and rotate it clockwise", "select page 4 then rotate page 1 clockwise and save",
    "rotate the first page of this six-page PDF right and save", "turn page 8 left and save",
    "rotate page 1 clockwise and save it and share it", "rotate page 1 by 90 degrees and save",
    "rotate page 3 clockwise and save. Keep page three unchanged",
    "rotate page five left and save. Leave the last page unchanged",
    "rotate page 4 left and save a copy", "rotate page 4 left and save it in my downloads",
])
async def test_ambiguous_rotation_wont_start_other_actions(scene, goal):
    _, path = scene
    original = path.read_bytes()
    result = await issue(scene, goal)
    assert result.stopped == "needs_user"
    assert path.read_bytes() == original


@pytest.mark.parametrize("case", [
    "foreign", "locked", "encrypted", "edited", "sheet", "moved", "tainted", "denied", "abridged", "signed", "link"
])
async def test_recheck_identity_and_refuse_unsafe_writes(scene, case, monkeypatch):
    target, path = scene
    if case == "foreign":
        target.ref["AXDocument"] = "https://books.invalid/example.pdf"
    if case == "locked":
        target.valid = lambda: False
    if case == "encrypted":
        _sample(path, encrypted=True)
    if case == "edited":
        target.ref["AXDocumentEdited"] = True
    if case == "sheet":
        target.ref["AXSheets"] = ["modal"]
    if case == "moved":
        check = iter([True, True, False])
        target.valid = lambda: next(check)
    if case == "signed":
        path.write_bytes(path.read_bytes() + b"/ByteRange")
    if case == "link":
        other = path.with_name("Private.pdf")
        path.rename(other)
        path.symlink_to(other)
    if case == "denied":
        monkeypatch.setattr(fa.policy, "write_risk", lambda _: "protected")
    original = path.read_bytes()
    result = await issue(scene, "rotate page 3 right and save", taint=case == "tainted", author=case != "abridged")
    assert result.stopped == "needs_user"
    assert path.read_bytes() == original


@pytest.mark.parametrize("goal", [
    "select just the three CSV files in this folder and compress them together into a single ZIP here. Keep the originals",
    "zip all .csv files", "compress 3 csv documents into one archive", "archive CSV files here",
])
async def test_compress_only_requested_regular_files(scene, goal):
    folder = scene[1].parent
    entries = {"a.csv": b"12", "Current ledger.CSV": b"43", "b.CsV": b"57"}
    for name, data in {**entries, ".hidden.csv": b"hidden", "extra.csv.txt": b"extra"}.items():
        (folder / name).write_bytes(data)
    assert fa.matches(goal)
    result = await issue(scene, goal)
    assert result.stopped == "done", result.text
    with zipfile.ZipFile(folder / "Archive.zip") as z:
        assert {name: z.read(name) for name in z.namelist()} == entries
    assert all((folder / key).read_bytes() == value for key, value in entries.items())


@pytest.mark.parametrize("case", ["exists", "link", "wrong_count", "secret", "race", "absent", "limits", "untrusted"])
async def test_zip_never_replaces_or_includes_uncertain_items(scene, case, monkeypatch):
    folder = scene[1].parent
    dest = folder / "Archive.zip"
    one = folder / "1.txt"
    one.write_text("test")
    if case == "exists":
        dest.write_text("other user's file")
    if case == "link":
        (folder / "2.txt").symlink_to(one)
    if case == "wrong_count":
        (folder / "2.txt").write_text("test")
    if case == "secret":
        monkeypatch.setattr(fa.policy, "is_secret", lambda path, *a: path == one)
    if case == "race":
        locations = iter((folder, folder.parent))
        monkeypatch.setattr(fa.window_commands, "_directory", lambda bound: next(locations))
    if case == "absent":
        one.unlink()
    if case == "limits":
        monkeypatch.setattr(fa, "_MAX_BYTES", 2)
    result = await issue(scene, "compress one TXT file", tools=() if case == "untrusted" else ("read_file", "write_file"))
    assert result.stopped == "needs_user"
    if case == "exists":
        assert dest.read_text() == "other user's file"
    else:
        assert not os.path.lexists(dest)


def test_cancellation_during_preparation_prevents_late_save(scene, monkeypatch):
    target, path = scene
    original = path.read_bytes()
    stop = threading.Event()
    compute = fa._revision

    def cancel(*args):
        data = compute(*args)
        stop.set()
        return data

    monkeypatch.setattr(fa, "_revision", cancel)
    out = fa._operate(target, fa.Rotation(3, 90, 5), stop)
    assert out.startswith("Error:") and path.read_bytes() == original


@pytest.mark.parametrize("goal", [
    "turn on page notifications", "select the archive link", "select the ZIP code field",
    "archive all messages", "archive the conversation", "select these messages and archive them",
    "type rotate the last page clockwise and save", "read the instructions on how to rotate page two",
])
def test_unrelated_commands_fall_through(goal):
    assert not fa.matches(goal)


@pytest.mark.parametrize("goal", ["select the PDF files and compress them", "zip .bin", "archive .txt files"])
def test_file_groups_still_match(goal):
    assert fa.matches(goal)


async def test_multiple_saves_preserve_prior_rotations(scene):
    _, path = scene
    assert (await issue(scene, "rotate page 1 right and save")).stopped == "done"
    before = path.read_bytes()
    assert (await issue(scene, "rotate page 3 left and save")).stopped == "done"
    assert path.read_bytes().startswith(before)
    assert [p.rotation for p in PdfReader(path, strict=True).pages] == [90, 0, 270, 90, 0]


async def test_partial_pdf_write_restores_original(scene, monkeypatch):
    _, path = scene
    before = path.read_bytes()
    write = os.write
    monkeypatch.setattr(fa.os, "write", lambda fd, buf: write(fd, buf[:15]))
    result = await issue(scene, "rotate page 1 clockwise and save")
    assert result.stopped == "needs_user" and path.read_bytes() == before


@pytest.mark.parametrize("case", ["source_changed", "out_of_space", "competing_writer"])
async def test_zip_failures_leave_no_partial_archive(scene, monkeypatch, case):
    folder = scene[1].parent
    original = folder / "reading.txt"
    original.write_text("before")
    destination = folder / "Archive.zip"
    expected = set(folder.iterdir())

    def during_save(_fd):
        if case == "out_of_space":
            raise OSError("simulated disk full")
        if case == "source_changed":
            original.write_text("after")
        if case == "competing_writer":
            destination.write_text("keep")

    monkeypatch.setattr(fa.os, "fsync", during_save)
    result = await issue(scene, "zip the TXT files")
    assert result.stopped == "needs_user"
    if case == "competing_writer":
        assert destination.read_text() == "keep"
        expected.add(destination)
    assert set(folder.iterdir()) == expected
