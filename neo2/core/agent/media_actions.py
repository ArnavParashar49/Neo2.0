"""Explicit, create-only media copies of a saved document in a named local window."""

from __future__ import annotations

import io
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from neo2.core import effects
from neo2.core.agent import file_actions, grounding, performance, ui_intent, window_commands
from neo2.core.agent.file_actions import Refuse, _require
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools.computer import ax, background, gates, wait

_IMAGE = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
_MOVIE = {".mov": "mov", ".mp4": "mp4"}
_PIXELS = 40_000_000
_NUMBER = r"(?:\d{1,5}(?:\.\d{1,3})?|[a-z-]+(?: [a-z-]+){0,3}?)"
_DOC = r"(?:(?:the|this|my) )?(?:(?:open|current|original) )?"
_VIDEO = _DOC + r"(?:video|movie|clip|recording|film)"
_SECONDS = r"\s*(?:seconds?|secs?|s)"
_TRIM = re.compile(
    rf"trim (?:{_VIDEO} (?:by )?)?(?P<n>{_NUMBER}){_SECONDS} (?:off|from|at) "
    rf"(?:the )?(?P<edge>each end|both ends|start|beginning|end)(?: of {_VIDEO})?", re.I)
_RANGE = re.compile(
    rf"trim {_VIDEO} (?:from |to )?(?P<a>{_NUMBER})(?:{_SECONDS})? (?:to|through) (?P<b>{_NUMBER}){_SECONDS}", re.I)
_SIZE = re.compile(
    rf"(?:resize|scale) {_DOC}(?:image|photo|picture|photograph|jpeg|jpg|png)(?: proportionally)? to "
    rf"(?:(?:a )?(?P<axis>width|height) of )?(?P<n>{_NUMBER})\s*(?:pixels?|px)"
    r"(?: (?:in )?(?P<side>wide|tall|high|width|height))?"
    r"(?:,? (?:proportionally|without (?:stretching|distorting)(?: it)?|"
    r"(?:preserving|keeping) (?:its |the |the original )?(?:aspect ratio|proportions)))?", re.I)
_SAVE = re.compile(
    r"(?P<operation>.+?)(?:,? (?:and then |and |then )?|\. )(?:save|export) "
    r"(?:(?:the|a|an) )?(?:(?:shortened|resized|new|trimmed|smaller|scaled) )?"
    r"(?:(?P<format>PNG|JPEG|JPG|MOV|MP4) )?(?:(?:copy|file|clip|image|video|it) )?"
    r"(?:as|called|named) (?P<name>[\w][\w &()'’-]{0,94}\.(?:png|jpe?g|mov|mp4))"
    r"(?: (?:in (?:the )?same (?:folder|directory)|(?:beside|next to) (?:the )?(?:original|source)(?: file)?))?"
    r"(?:[,.]? (?:and )?(?:keep|leave|preserve) (?:the )?(?:original|source)"
    r"(?: (?:image|file|photo|video|movie|clip|jpg|jpeg|png|mov|mp4))?(?: unchanged| intact| untouched| as is)?)?", re.I)


@dataclass(frozen=True)
class Resize:
    name: str
    pixels: int
    width: bool


@dataclass(frozen=True)
class Trim:
    name: str
    start: float
    remove_end: float = 0
    until: float | None = None


def matches(goal):
    return bool(re.match(r"^(?:trim|resize|scale)\b", goal.strip(), re.I)
                and re.search(r"\b(?:image|picture|photo|photograph|video|movie|clip|film|recording|"
                              r"pixels?|seconds?|jpeg|jpg|png|mov|mp4)\b", goal, re.I))


def _amount(token):
    return float(token) if token[0].isdigit() else float(ui_intent._operand(token.lower()) or 0)


def _parse(goal):
    if len(goal) > 500 or any(ord(c) < 32 for c in goal):
        return None
    save = _SAVE.fullmatch(goal.strip().rstrip(".!"))
    if not save:
        return None
    name, operation = save["name"], save["operation"]
    suffix = Path(name).suffix.lower()
    if save["format"] and save["format"].lower().replace("jpeg", "jpg") != suffix[1:].replace("jpeg", "jpg"):
        return None
    if suffix in _IMAGE:
        m = _SIZE.fullmatch(operation)
        if not m or bool(m["axis"]) == bool(m["side"]):
            return None
        pixels = _amount(m["n"])
        if pixels.is_integer() and 1 <= pixels <= 16384:
            return Resize(name, int(pixels), (m["axis"] or m["side"]).lower() in {"wide", "width"})
    if suffix in _MOVIE:
        if m := _TRIM.fullmatch(operation):
            seconds = _amount(m["n"])
            if seconds > 0:
                edge = m["edge"].lower()
                return Trim(name, seconds if edge != "end" else 0,
                            seconds if edge not in {"start", "beginning"} else 0)
        if m := _RANGE.fullmatch(operation):
            start, end = _amount(m["a"]), _amount(m["b"])
            if (start or m["a"].lower() in {"0", "zero"}) and end > start:
                return Trim(name, start, until=end)
    return None


def _document(bound, op):
    return _document_for_formats(bound, _IMAGE if isinstance(op, Resize) else _MOVIE)


def _document_for_formats(bound, formats):
    _require(bound.valid() and not gates._needs_input())
    win = ax._attrs(bound.ref, ("AXDocument", "AXTitle", "AXCloseButton", "AXSheets", "AXModal",
                                 "AXEdited", "AXDocumentEdited"))
    path = window_commands._file_url(win.get("AXDocument"))
    _require(path and path.is_absolute() and ".." not in path.parts and not path.name.startswith(".")
             and path.suffix.lower() in formats and win.get("AXTitle") in {path.name, path.stem},
             "I couldn't identify a single open local media file.")
    close = win.get("AXCloseButton")
    _require(not any(win.get(k) for k in ("AXSheets", "AXModal", "AXEdited", "AXDocumentEdited"))
             and not (close and ax._attr(close, "AXEdited")), "Please finish or save the pending edit first.")
    return path


def _resize(path, identity, op, cancel):
    from PIL import Image, ImageOps

    original = file_actions._read(path, identity)
    fmt = _IMAGE[Path(op.name).suffix.lower()]
    with Image.open(io.BytesIO(original), formats=[_IMAGE[path.suffix.lower()]]) as image:
        _require(image.width * image.height <= _PIXELS and getattr(image, "n_frames", 1) == 1
                 and image.mode in {"RGB", "RGBA", "L", "LA", "P"}, "I need a single supported still image.")
        image = ImageOps.exif_transpose(image)
        w, h = image.size
        size = (op.pixels, round(h * op.pixels / w)) if op.width else (round(w * op.pixels / h), op.pixels)
        _require(min(size) >= 1 and max(size) <= 16384 and size[0] * size[1] <= _PIXELS,
                 "The requested dimensions are outside the supported range.")
        alpha = "A" in image.mode or "transparency" in image.info
        _require(not alpha or fmt == "PNG", "Please use a PNG copy to preserve transparency.")
        _require(not cancel.is_set())
        output = image.convert("RGBA" if alpha else "RGB").resize(size, Image.Resampling.LANCZOS)
        output.info.clear()
        buf = io.BytesIO()
        output.save(buf, format=fmt, quality=95)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data), formats=[fmt]) as check:
        check.load()
        _require(check.size == size and (fmt != "PNG" or check.tobytes() == output.tobytes()))
    return data, f"{size[0]} × {size[1]} pixels"


def _binary(name):
    # Never search the caller's PATH or execute a program from the document folder.
    roots = []
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
        roots.append(Path(sys._MEIPASS))
    for parent in Path(sys.executable).parents:
        if parent.name == "Contents" and parent.parent.suffix == ".app":
            roots.extend(parent / folder for folder in ("Helpers", "MacOS", "Resources/bin", "Resources"))
            break
    roots.extend(Path(p) for p in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"))
    for root in roots:
        path = root / name
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise Refuse("I need a local FFmpeg installation to trim a video.")


def _run(program, options, stream, cancel, *, output=subprocess.PIPE):
    """Only inherited, seekable descriptors. No media paths, shell, network protocols or external tracks."""
    stream.seek(0)
    _require(not cancel.is_set())
    effects.guard("process", "process a local movie through file descriptors")
    with subprocess.Popen([_binary(program), "-v", "error", *options], stdin=stream, stdout=output,
                          stderr=subprocess.DEVNULL, cwd="/", env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}) as proc:
        deadline = time.monotonic() + 45
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    data, _ = proc.communicate(timeout=.05)
                except subprocess.TimeoutExpired:
                    continue
                _require(proc.returncode == 0 and not cancel.is_set(), "I couldn't decode or export this video.")
                return data
            raise Refuse("The video export was stopped.")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


_INPUT = ["-protocol_whitelist", "fd", "-enable_drefs", "0", "-use_absolute_path", "0", "-f", "mov", "-i", "fd:"]


def _probe(stream, cancel):
    fields = ("stream=codec_type,width,height,duration,avg_frame_rate,start_time:"
              "stream_side_data=rotation:stream_disposition=attached_pic:format=duration")
    report = json.loads(_run("ffprobe", [*_INPUT, "-show_entries", fields, "-of", "json"], stream, cancel))
    tracks = report["streams"]
    videos = [s for s in tracks if s["codec_type"] == "video"]
    audio = [s for s in tracks if s["codec_type"] == "audio"]
    _require(len(videos) == 1 and len(audio) <= 1 and len(tracks) == 1 + len(audio)
             and not videos[0]["disposition"]["attached_pic"], "I need one video and at most one audio track.")
    video = videos[0]
    duration = float(video["duration"])
    fps = float(Fraction(video["avg_frame_rate"]))
    width, height = video["width"], video["height"]
    _require(0 < duration <= 3600 and 1 <= fps <= 120 and width * height <= 4096 * 2160
             and abs(float(video["start_time"])) < .05
             and abs(float(report["format"]["duration"]) - duration) <= .1)
    if audio:
        _require(abs(float(audio[0]["duration"]) - duration) < .1 and abs(float(audio[0]["start_time"])) < .1)
    for item in video.get("side_data_list", []):
        if item.get("rotation", 0) % 180:
            width, height = height, width
    return duration, fps, (width, height), bool(audio)


def _trim(path, identity, op, cancel):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as original, tempfile.TemporaryFile() as output:
        _require(file_actions._source(path) == identity and os.path.samestat(os.fstat(fd), path.lstat()))
        duration, fps, size, audio = _probe(original, cancel)
        end = op.until if op.until is not None else duration - op.remove_end
        length = end - op.start
        _require(length >= 1 / fps and end <= duration, "The requested trim doesn't fit this video.")
        fmt = _MOVIE[Path(op.name).suffix.lower()]
        args = [
            "-nostdin", "-xerror", "-threads", "2", "-ss", f"{op.start:.6f}", *_INPUT,
            "-t", f"{length:.6f}", "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
            "-map_chapters", "-1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-threads:v", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-fs", str(file_actions._MAX_BYTES), "-f", fmt, "-protocol_whitelist", "fd", "fd:",
        ]
        _run("ffmpeg", args, original, cancel, output=output)
        saved, rate, dimensions, sound = _probe(output, cancel)
        _require(dimensions == size and sound == audio and abs(saved - length) <= 1 / fps + .001
                 and abs(rate - fps) < .1, "I couldn't verify the trimmed video's duration or tracks.")
        output.seek(0)
        return output.read(file_actions._MAX_BYTES + 1), f"{saved:g} seconds"


@pooled
def _operate(bound, op, *, cancel):
    try:
        path = _document(bound, op)
        identity = file_actions._source(path)
        folder = path.parent.lstat()
        destination = path.with_name(op.name)
        _require(stat.S_ISDIR(folder.st_mode) and not policy.write_risk(destination)
                 and not destination.is_symlink(), "Please choose a new filename beside the original.")
        _require(not cancel.is_set())
        effects.guard("filesystem", "create a verified sibling media copy")
        convert = _resize if isinstance(op, Resize) else _trim
        data, properties = convert(path, identity, op, cancel)
        _require(0 < len(data) <= file_actions._MAX_BYTES, "The exported copy is too large.")

        def unchanged():
            return (not cancel.is_set() and _document(bound, op) == path and file_actions._source(path) == identity)

        file_actions._publish(destination, folder, data, cancel, unchanged)
        return f"Saved and verified {op.name} ({properties}) beside the unchanged original."
    except Refuse as exc:
        return f"Error: {exc}"
    except Exception:
        return "Error: I couldn't verify a safe export of this file. I stopped without retrying."


async def perform(goal, ctx, source, job, bound):
    if not matches(goal):
        return None
    op = _parse(goal)
    if not op:
        return window_commands._pause("Please give one trim or image dimension and a new filename beside the original.")
    words = ctx.get(USERS_WORDS)
    named = grounding.named(words) if words else None
    if (not bound or background.current() is not bound or ctx.tainted() or not words or words != ctx.user_text
            or not named or _parse(named.goal) != op or named.app.casefold() != bound.app.casefold()
            or "read_file" not in source or "write_file" not in source):
        return window_commands._pause("I need a direct request for one open document with local file access.")

    async def run(_args, _context):
        return await wait.in_thread(_operate, bound, op)

    name = "resize_image_copy" if isinstance(op, Resize) else "trim_video_copy"
    local = source.subset([])
    local.register(RegisteredTool(name, "Create a verified sibling copy.", {}, run, risk="reversible"))
    await bus().tool_start(name, {}, job=job)
    with performance.span("input"):
        out = await local.invoke(name, {}, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    return AgentResult(out.text) if out.ok and not out.halt else window_commands._pause(out.text)
