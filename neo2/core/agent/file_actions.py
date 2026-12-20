"""Explicit operations on local files identified by a pinned window.

No provider receives file names or bytes. ZIP publication is create-only. A PDF
save adds a single page revision to the open document, never rewrites the file
or sends editing shortcuts to the viewer. Reject ambiguous requests here.
"""
from __future__ import annotations

import asyncio
import fcntl
import io
import os
import re
import secrets
import stat
import threading
import zipfile
from dataclasses import dataclass, replace

from neo2.core import effects
from neo2.core.agent import grounding, performance, ui_intent, window_commands
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools.computer import ax, background, gates

_MAX_BYTES = 64 * 1024 * 1024
_ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"]
_INDEX = r"(?:[a-z]+|\d{1,5}(?:st|nd|rd|th)?)"
_PAGE = rf"(?:the )?(?:(?P<ordinal>{_INDEX}) page|page (?:number )?(?P<number>{_INDEX}))"
_DOCUMENT = r"(?: (?:in|of|on) (?:this|the|my|this open|the open) (?:(?P<count>[a-z]+|\d+)[ -]page )?(?:pdf|document|file))?"
_ANGLE = (r"(?: (?:to the )?(?P<before>counter[ -]?clockwise|anticlockwise|clockwise|right|left))?"
          r"(?: (?:by )?(?P<angle>90|180|270)(?: ?degrees?|°)?)?"
          r"(?: (?:to the )?(?P<after>counter[ -]?clockwise|anticlockwise|clockwise|right|left))?")
_SAVE = r"(?:,? (?:and |then |and then )?|\. )save(?: (?:it|the (?:file|pdf|document)|changes))?"
_KEEP = r"(?:[,\.]? (?:and )?(?:leave|keep) (?:the )?(?P<keep>.+?) (?:unchanged|intact|alone|as is))?"
_ROTATE = re.compile(
    rf"(?P<verb>select|choose|pick|go to|rotate|turn) {_PAGE}{_DOCUMENT}"
    rf"(?P<combine>,? (?:and |then |and then )?(?:rotate|turn)(?: it)?)?{_ANGLE}{_SAVE}{_KEEP}"
)
_CARDINAL = r"(?:\d{1,4}|" + "|".join(ui_intent._NUMBERS) + ")"
_ARCHIVE = re.compile(
    r"(?P<verb>select|choose|pick|compress|zip|archive) (?:(?:only|just) )?(?:all )?(?:the )?"
    rf"(?:(?P<count>{_CARDINAL}) )?" r"\.?(?P<ext>[a-z][a-z0-9]{0,11})"
    r"(?: (?:files?|images?|photos?|pictures?|documents?))?(?: (?:in (?:this|the current) (?:folder|directory)|here))?"
    r"(?P<combine>,? (?:and |then |and then )?(?:compress|zip|archive)(?: (?:them|these|the selection))?)?"
    r"(?: together)?(?: (?:into|as|in) (?:a |one |a single |a new )?(?:zip(?: (?:file|archive))?|archive))?"
    r"(?: here)?(?:[,\.]? (?:and )?(?:keep|preserve|leave) (?:the )?(?:originals|original files)(?: intact| unchanged)?)?"
)
_ROTATION_GOAL = re.compile(r"^(?:rotate|turn|select|choose|pick|go to) .*\b(?:pages?|pdf)\b")
_ARCHIVE_GOAL = re.compile(r"^(?:zip|compress|archive) |^(?:select|choose|pick) .+(?:,| and| then) (?:zip|compress|archive)\b")
_FILE_GROUP = re.compile(r"(?:^| )\.[a-z0-9]+\b|\b(?:files?|photos?|images?|pictures?|documents?|folder|directory)\b")


@dataclass(frozen=True)
class Rotation:
    page: int | str
    degrees: int
    count: int | None
    keep: tuple = ()


@dataclass(frozen=True)
class Archive:
    extension: str
    count: int | None


def _index(token):
    if token == "last":
        return token
    if token in _ORDINALS:
        return _ORDINALS.index(token) + 1
    n = ui_intent._operand(re.sub(r"(?<=\d)(?:st|nd|rd|th)$", "", token))
    return int(n) if n else None


def _rotation(text):
    m = _ROTATE.fullmatch(text)
    if not m or (m["verb"] in {"select", "choose", "pick", "go to"}) != bool(m["combine"]):
        return None
    page = _index(m["ordinal"] or m["number"])
    count = _index(m["count"]) if m["count"] else None
    direction = m["before"] or m["after"]
    if (not page or (m["count"] and not isinstance(count, int)) or (m["before"] and m["after"])
            or (not direction and m["angle"] != "180")):
        return None
    degrees = int(m["angle"] or 90)
    if direction and direction not in {"clockwise", "right"}:
        degrees = 360 - degrees
    keep = ()
    if m["keep"] and m["keep"] not in {"other pages", "all other pages", "rest", "everything else"}:
        if not m["keep"].startswith(("pages ", "page ")):
            return None
        keep = tuple(_index(v) for v in re.split(r",? and |, ", m["keep"].split(" ", 1)[1]))
        if not all(keep) or page in keep:
            return None
    return Rotation(page, degrees, count, keep)


def _archive(text):
    m = _ARCHIVE.fullmatch(text)
    if not m or (m["verb"] in {"select", "choose", "pick"}) != bool(m["combine"]):
        return None
    count = ui_intent._operand(m["count"]) if m["count"] else None
    if m["count"] and not (count and int(count)):
        return None
    if m["ext"] in ui_intent._NUMBERS or m["ext"] in {
        "all", "selected", "any", "the", "files", "photos", "documents", "images", "pictures"
    }:
        return None
    return Archive(m["ext"], int(count) if count else None)


def _text(goal):
    return " ".join(goal.casefold().split()).rstrip(".!")


def matches(goal):
    text = _text(goal)
    if _ROTATION_GOAL.match(text) and (
        re.search(r"\brotate\b", text)
        or (re.search(r"\bturn\b", text) and re.search(r"clockwise|degrees?|°|\bsave\b", text))
    ):
        return True
    return bool(_FILE_GROUP.search(text) and (_ARCHIVE_GOAL.match(text) or _archive(text)))


class Refuse(Exception):
    pass


def _require(ok, explanation="The document or selection changed. I stopped."):
    if not ok:
        raise Refuse(explanation)


def _source(path):
    """Reject special files, symlinks, hard links and credentials before opening."""
    meta = path.lstat()
    _require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1 and meta.st_uid == os.getuid()
             and meta.st_size <= _MAX_BYTES and not policy.is_secret(path),
             "I can't safely use that source file.")
    return meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns


def _read(path, identity):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        _require(_source(path) == identity and os.path.samestat(path.lstat(), os.fstat(fd)))
        data = stream.read(identity[2] + 1)
        _require(len(data) == identity[2] and _source(path) == identity)
        return data


def _members(folder, op):
    suffix = "." + op.extension
    entries = sorted(p for p in folder.iterdir() if not p.name.startswith(".") and p.suffix.casefold() == suffix)
    _require(0 < len(entries) <= 512 and (op.count is None or len(entries) == op.count),
             "The number of matching files is missing, too large, or different from the requested count.")
    _require(all(not re.search(r"[:\\\x00-\x1f]", p.name) for p in entries), "A file name isn't safe to archive.")
    info = {p: _source(p) for p in entries}
    _require(sum(meta[2] for meta in info.values()) <= _MAX_BYTES, "The selected files are too large.")
    return info


def _publish(destination, folder_stat, data, stop, validate):
    """Only expose a complete archive. A hard link cannot replace another file."""
    temp = destination.with_name(f"Archive-{secrets.token_hex(12)}-tmp")
    _require(not policy.write_risk(temp) and not stop.is_set())
    fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _require(os.path.samestat(os.fstat(fd), folder_stat))
        effects.guard("filesystem", "create a verified ZIP of selected files")
        out = os.open(temp.name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        with os.fdopen(out, "w+b") as stream:
            try:
                stream.write(data)
                stream.flush()
                os.fsync(out)
                stream.seek(0)
                _require(stream.read(len(data) + 1) == data)
                _require(validate())
                _require(os.path.samestat(os.fstat(out), temp.lstat()) and not policy.write_risk(destination))
                _require(not stop.is_set())
                os.link(temp.name, destination.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                _require(os.path.samestat(os.fstat(out), destination.lstat()))
            finally:
                if os.path.samestat(os.fstat(out), os.stat(temp.name, dir_fd=fd, follow_symlinks=False)):
                    os.unlink(temp.name, dir_fd=fd)
    finally:
        os.close(fd)


def _zip(bound, op, stop):
    folder = window_commands._directory(bound)
    _require(folder and not policy.is_secret(folder), "I couldn't verify an open local folder.")
    destination = folder / "Archive.zip"
    _require(not policy.write_risk(destination), "I can't create Archive.zip here without replacing a file or changing permissions.")
    folder_stat = folder.lstat()
    _require(stat.S_ISDIR(folder_stat.st_mode))
    original = _members(folder, op)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        for path, identity in original.items():
            _require(not stop.is_set())
            archive.writestr(path.name, _read(path, identity))
    with zipfile.ZipFile(data) as archive:
        _require(archive.namelist() == [p.name for p in original] and archive.testzip() is None)
    _require(len(data.getbuffer()) <= _MAX_BYTES)
    _require(window_commands._directory(bound) == folder and not policy.write_risk(destination))
    _publish(destination, folder_stat, data.getbuffer(), stop,
             lambda: _members(folder, op) == original and bound.valid())
    return f"Created and verified Archive.zip with {len(original)} files. The originals are intact."


def _document(bound):
    _require(bound.valid())
    win = ax._attrs(bound.ref, ("AXDocument", "AXTitle", "AXCloseButton", "AXSheets", "AXModal",
                                "AXEdited", "AXDocumentEdited"))
    path = window_commands._file_url(win.get("AXDocument"))
    title = re.sub(r"\s+[–—-]\s+(?:page\s+\d+\s+(?:of|/)\s+\d+|\d+\s+pages?)$", "",
                   str(win.get("AXTitle") or ""), flags=re.I)
    _require(path and path.suffix.casefold() == ".pdf" and not path.name.startswith(".")
             and title in {path.name, path.stem}, "I couldn't identify a single open local PDF.")
    close = win.get("AXCloseButton")
    _require(not any(win.get(k) for k in ("AXSheets", "AXModal", "AXEdited", "AXDocumentEdited"))
             and not (close and ax._attr(close, "AXEdited")), "Please finish or save the pending edit first.")
    return path


def _reveal(bound, path, number, count, stop):
    """Find a complete, ordered group of page objects inside this document only."""
    if not count or stop.is_set() or _document(bound) != path:
        return
    todo, groups = [bound.ref], []
    for _ in range(80):
        if not todo:
            break
        node = todo.pop()
        children = ax._seq(ax._attrs(node, ("AXChildren",)).get("AXChildren"))
        if len(children) > max(100, count):
            return
        pages = []
        for child in children:
            role = ax._attr(child, "AXRole")
            if role == "AXPage":
                pages.append(child)
            elif role in {"AXGroup", "AXSplitGroup", "AXScrollArea"}:
                todo.append(child)
        if pages:
            groups.append(pages)
    if todo or len(groups) != 1 or len(groups[0]) != count:
        return
    el = groups[0][number - 1]
    if ("AXScrollToVisible" in ax._action_names(el) and bound.owns(el)
            and _document(bound) == path and not stop.is_set()):
        ax.perform_action(el, "AXScrollToVisible")


def _revision(original, op):
    """Build a single new page object and its incremental cross-reference section.

    Keep the underlying streams, original document, page order and earlier
    revisions intact. A classic xref table also works with pre-1.5 readers.
    """
    from pypdf import PdfReader
    from pypdf.generic import DictionaryObject, NameObject, NumberObject

    tail = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", original[-1024:])
    _require(tail and original.startswith(b"%PDF-") and b"/ByteRange" not in original,
             "I can't rotate an incomplete or signed PDF.")
    reader = PdfReader(io.BytesIO(original), strict=True)
    _require(not reader.is_encrypted and "/Perms" not in reader.root_object
             and "/AcroForm" not in reader.root_object, "I won't modify a protected or interactive PDF.")
    count = len(reader.pages)
    number = count if op.page == "last" else op.page
    protected = {count if n == "last" else n for n in op.keep}
    _require(1 <= number <= count and (op.count is None or count == op.count)
             and all(1 <= n <= count for n in protected) and number not in protected,
             "The requested pages do not match this document.")
    page = reader.pages[number - 1]
    ref = page.indirect_reference
    angles = [p.rotation % 360 for p in reader.pages]
    _require(ref and all(a % 90 == 0 for a in angles))
    angles[number - 1] = (angles[number - 1] + op.degrees) % 360
    page.rotation = angles[number - 1]
    trailer = DictionaryObject({NameObject(k): reader.trailer.raw_get(k)
                                for k in ("/Root", "/Size", "/ID", "/Info") if k in reader.trailer})
    trailer[NameObject("/Prev")] = NumberObject(int(tail[1]))
    offset = len(original) + 1
    buf = io.BytesIO()
    buf.write(f"\n{ref.idnum} {ref.generation} obj\n".encode())
    page.write_to_stream(buf)
    buf.write(b"\nendobj\n")
    xref = len(original) + buf.tell()
    buf.write(b"xref\n0 1\n0000000000 65535 f \n")
    buf.write(f"{ref.idnum} 1\n{offset:010} {ref.generation:05} n \ntrailer\n".encode())
    trailer.write_to_stream(buf)
    buf.write(f"\nstartxref\n{xref}\n%%EOF\n".encode())
    delta = buf.getvalue()
    saved = PdfReader(io.BytesIO(original + delta), strict=True)
    _require([p.rotation % 360 for p in saved.pages] == angles, "The requested rotation could not be verified.")
    return number, delta


def _rotate(bound, op, stop):
    path = _document(bound)
    identity = _source(path)
    # Only append a revision to the live, named document. Check the policy for
    # a new sibling too, because an existing file masks disallowed parent paths.
    sibling = path.with_name(path.name + ".revision")
    _require(not policy.write_risk(sibling), "This location doesn't allow a local PDF revision.")
    original = _read(path, identity)
    number, delta = _revision(original, op)
    _require(len(original) + len(delta) <= _MAX_BYTES)
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_APPEND | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _require(_document(bound) == path and not policy.write_risk(sibling))
        _require(_source(path) == identity and os.path.samestat(os.fstat(fd), path.lstat()))
        _require(not stop.is_set())
        effects.guard("filesystem", "save one page rotation in the verified open PDF")
        written = os.write(fd, delta)
        if written != len(delta):
            # Remove only our own incomplete suffix, never a concurrent writer's data.
            if (os.fstat(fd).st_size == len(original) + written
                    and os.pread(fd, written, len(original)) == delta[:written]):
                os.ftruncate(fd, len(original))
            raise Refuse("I couldn't finish saving the rotation.")
        os.fsync(fd)
        _require(_read(path, _source(path)) == original + delta, "The file changed while verifying the save.")
    finally:
        os.close(fd)
    if op.count and not stop.is_set():
        try:
            _reveal(bound, path, number, op.count, stop)
        except (ax.OffLimits, Refuse, OSError):
            # The durable revision was verified. Do not repeat it on a viewer refresh.
            pass
    return f"Saved and verified the rotation of page {number}. All other page rotations are unchanged."


@pooled
def _operate(bound, op, stop):
    try:
        _require(not stop.is_set() and bound.valid() and not gates._needs_input())
        return _rotate(bound, op, stop) if isinstance(op, Rotation) else _zip(bound, op, stop)
    except Refuse as exc:
        return f"Error: {exc}"
    except Exception:
        return "Error: I couldn't safely finish this file operation. I stopped without retrying."


async def perform(goal, ctx, source, job, bound):
    """Never accept a path, page or file selector from a planner or document."""
    if not matches(goal):
        return None
    text = _text(goal)
    op = _rotation(text) or _archive(text)
    if op is None:
        return window_commands._pause("Please specify one page rotation and save, or the file type to compress.")
    words = ctx.get(USERS_WORDS)
    named = grounding.named(words) if words else None
    if (not bound or background.current() is not bound or ctx.tainted() or not words or words != ctx.user_text
            or not named or _text(named.goal) != text or named.app.casefold() != bound.app.casefold()
            or "read_file" not in source or "write_file" not in source
            or (isinstance(op, Rotation) and "edit_file" not in source)):
        return window_commands._pause("I need an explicit request in one verified window with file access.")

    name = "rotate_pdf_page" if isinstance(op, Rotation) else "compress_files"

    async def run(args, context):
        stop = threading.Event()
        try:
            return await asyncio.to_thread(_operate, bound, op, stop)
        finally:
            stop.set()

    local = source.subset([])
    local.register(RegisteredTool(name, "Apply the requested file operation to this verified window.", {},
                                  run, risk="reversible"))
    await bus().tool_start(name, {}, job=job)
    with performance.span("input"):
        out = await local.invoke(name, {}, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    return AgentResult(out.text) if out.ok and not out.halt else window_commands._pause(out.text)
