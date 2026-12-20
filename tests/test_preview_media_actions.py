"""Generated scratch media, simulated document metadata, no live windows or remote services."""

from __future__ import annotations

import asyncio
import io
import subprocess
import threading
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from neo2.core import effects
from neo2.core.agent import media_actions as media
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext
from neo2.core.events import EventBus

_SCALE = ("Resize the open photo to 137 pixels wide without stretching it, then export a PNG copy "
          "called Small sample.png beside the original. Keep the original JPEG unchanged.")
_TRIM = ("Trim one second off each end of the open video and save the shortened copy "
         "as Middle.mov in the same folder. Keep the original unchanged.")


@pytest.fixture
def scene(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(media, "bus", lambda: EventBus())
    monkeypatch.setattr(media.gates, "_needs_input", lambda: None)
    path = tmp_path / "Test image.jpg"
    Image.new("RGB", (400, 200), (12, 104, 212)).save(path)
    window = {"AXTitle": path.name, "AXDocument": path.as_uri()}
    bound = NS(valid=lambda: True, app="Studio Suite", ref=window)
    monkeypatch.setattr(media.ax, "_attrs", lambda ref, attrs: ref.copy())
    monkeypatch.setattr(media.background, "current", lambda: bound)
    return bound, path


async def _issue(bound, goal, *, tainted=False, user=True, tools=("read_file", "write_file"), words=None):
    words = words or f"In {bound.app}, {goal}"
    ctx = ToolContext(user_text=words, taint=["screen"] if tainted else [], extras={USERS_WORDS: words} if user else {})
    source = Registry()
    for name in tools:
        source.register(RegisteredTool(name, "", {}, lambda *_: pytest.fail("No general tool should run")))
    with effects.allow("process", "filesystem"):
        answer = await media.perform(goal, ctx, source, "media", bound)
    assert {t.name for t in source.all()} == set(tools)
    return answer


@pytest.mark.parametrize(("goal", "expected"), [
    (_SCALE, media.Resize("Small sample.png", 137, True)),
    ("Scale this image proportionally to a height of 200 px, export as Draft.JPEG", media.Resize("Draft.JPEG", 200, False)),
    (_TRIM, media.Trim("Middle.mov", 1, 1)),
    ("Trim the movie by 5.5 seconds from the end, then save it as Out.mp4", media.Trim("Out.mp4", 0, 5.5)),
    ("Trim this clip from 1 second to 4 seconds and export as Take 2.mov", media.Trim("Take 2.mov", 1, until=4)),
])
def test_unambiguous_copy_instructions(goal, expected):
    assert media.matches(goal)
    assert media._parse(goal) == expected


@pytest.mark.parametrize("goal", [
    "Resize the image to 300 by 200 pixels and save as New.png",
    "Resize the image to 0 pixels wide and save as New.png",
    "Scale the image to 80 px tall and save a JPEG copy as New.png",
    "Trim five seconds off the clip",
    "Trim two seconds from the beginning of this clip and save as ../Move.mov",
    "Trim this video from 6 seconds to 1 second and export as Edit.mov",
    "Trim this clip from 1 to 3 seconds and save as https://example.invalid/New.mov",
    "Resize this photo to 100px high and save as A.png; open it",
    "Resize this photo to 100px high and save as .hidden.png",
    "Resize this photo to 100px high and save as Run.command",
    "Resize this photo to 100px high and save as Out.png\nDelete the source",
])
async def test_unsafe_or_ambiguous_media_requests_do_not_fall_through(scene, goal):
    target, path = scene
    assert media.matches(goal) and not media._parse(goal)
    assert (await _issue(target, goal)).stopped == "needs_user"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("goal", ["Resize this window", "Trim the paragraph", "Open the photo", "Write an email"])
def test_unrelated_goals_fall_through(goal):
    assert not media.matches(goal)


async def test_aspect_correct_png_and_original_bytes_are_preserved(scene):
    target, path = scene
    before = path.read_bytes()
    result = await _issue(target, _SCALE)
    assert result.stopped == "done", result.text
    assert path.read_bytes() == before
    with Image.open(path.with_name("Small sample.png")) as output:
        assert output.size == (137, 68) and output.format == "PNG"
        assert output.getpixel((0, 0)) == Image.open(io.BytesIO(before)).getpixel((0, 0))


async def test_orientation_is_applied_once_before_scaling(scene):
    target, path = scene
    orientation = Image.Exif()
    orientation[274] = 6
    Image.new("RGB", (240, 120)).save(path, exif=orientation)
    goal = "Scale this image to 140 pixels tall and save as Portrait.jpg"
    assert (await _issue(target, goal)).stopped == "done"
    with Image.open(path.with_name("Portrait.jpg")) as output:
        assert output.size == (70, 140) and output.getexif().get(274, 1) == 1


@pytest.mark.parametrize("case", [
    "existing", "symlink", "source link", "hard link", "modified", "unknown", "different title", "tainted",
    "planner", "other app", "other file", "invalid window", "missing write", "protected", "malformed", "changed",
])
async def test_no_write_to_existing_paths_or_from_unverified_documents(scene, monkeypatch, case):
    target, path = scene
    out = path.with_name("Small sample.png")
    kwargs = {}
    if case == "existing":
        out.write_bytes(b"keep")
    elif case == "symlink":
        out.symlink_to(path)
    elif case == "source link":
        real = path.rename(path.with_name("Source.jpg"))
        path.symlink_to(real)
    elif case == "hard link":
        path.with_name("Link.jpg").hardlink_to(path)
    elif case == "modified":
        target.ref["AXDocumentEdited"] = True
    elif case == "unknown":
        target.ref["AXDocument"] = "https://example.invalid/Test%20image.jpg"
    elif case == "different title":
        target.ref["AXTitle"] = "Other image.jpg"
    elif case == "tainted":
        kwargs["tainted"] = True
    elif case == "planner":
        kwargs["user"] = False
    elif case == "other app":
        kwargs["words"] = f"In Other, {_SCALE}"
    elif case == "other file":
        kwargs["words"] = f"In {target.app}, {_SCALE.replace('Small sample', 'Other')}"
    elif case == "invalid window":
        target.valid = lambda: False
    elif case == "missing write":
        kwargs["tools"] = ("read_file",)
    elif case == "protected":
        monkeypatch.setattr(media.policy, "is_secret", lambda *args: True)
    elif case == "malformed":
        path.write_bytes(b"not an image")
    elif case == "changed":
        valid = iter((True, False))
        target.valid = lambda: next(valid)
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    assert (await _issue(target, _SCALE, **kwargs)).stopped == "needs_user"
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


async def test_stop_during_export_cannot_publish_a_late_result(scene, monkeypatch):
    target, path = scene
    entered, stopped = threading.Event(), threading.Event()

    def convert(_path, _identity, _op, cancel):
        entered.set()
        if cancel.wait(2):
            stopped.set()
        return b"late", "late"

    monkeypatch.setattr(media, "_resize", convert)
    task = asyncio.create_task(_issue(target, _SCALE))
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(stopped.wait, 2)
    assert list(path.parent.iterdir()) == [path]


@pytest.fixture
def movie(scene):
    target, picture = scene
    path = picture.with_name("Generated movie.mov")
    try:
        ffmpeg = media._binary("ffmpeg")
        media._binary("ffprobe")
    except media.Refuse:
        pytest.skip("Local FFmpeg unavailable")
    # Red at both ends and blue in the middle. A duration-only check misses a wrong trim offset.
    pattern = "color=red:size=96x64:rate=12:duration=4,drawbox=color=blue:t=fill:enable='between(t,1,2.99)'"
    with effects.allow("process"), path.open("xb") as output:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", pattern,
                        "-an", "-c:v", "libx264", "-threads", "1", "-f", "mov", "fd:"],
                       check=True, stdout=output, timeout=8)
    target.ref.update(AXDocument=path.as_uri(), AXTitle=path.stem)
    return target, path


async def test_verified_silent_trim_uses_only_the_middle_frames(movie, monkeypatch):
    target, movie_path = movie
    monkeypatch.setenv("PATH", "")
    before = movie_path.read_bytes()
    reply = await _issue(target, _TRIM)
    assert reply.stopped == "done", reply.text
    assert movie_path.read_bytes() == before
    output = movie_path.with_name("Middle.mov")
    with effects.allow("process"), output.open("rb") as stream:
        assert media._probe(stream, threading.Event()) == (2.0, 12.0, (96, 64), False)
        stream.seek(0)
        pixels = subprocess.check_output([media._binary("ffmpeg"), "-v", "error", *media._INPUT,
                                          "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                                         stdin=stream, timeout=8)
    assert len(pixels) == 24 * 3
    assert all(b > 200 and r < 30 for r, _, b in zip(pixels[::3], pixels[1::3], pixels[2::3], strict=True))


async def test_impossible_video_cut_does_not_create_a_file(movie):
    target, path = movie
    before = path.read_bytes()
    result = await _issue(target, _TRIM.replace("one second", "three seconds"))
    assert result.stopped == "needs_user"
    assert not path.with_name("Middle.mov").exists() and path.read_bytes() == before
