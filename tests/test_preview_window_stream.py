"""Synthetic frames only. Never capture a display, post input or contact a model."""
import asyncio
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from neo2.core.agent import live_view, prefetch
from neo2.core.providers.base import ImagePart
from neo2.core.tools.computer import ax
from neo2.core.tools.computer import window_stream as ws


def target():
    return SimpleNamespace(pid=101, wid=20, frame=(10, 10, 80, 40), valid=lambda: True)


def test_requires_preview_and_the_original_binding(monkeypatch):
    cfg = SimpleNamespace(_realtime_preview=False, preview_screen=True, model_fields_set=set(), sck_stream=False)
    monkeypatch.setattr(ws, "settings", lambda: cfg)
    win = target()
    monkeypatch.setattr(ws.background, "current", lambda: win)
    assert ws.WindowStream.for_window(win, None) is None
    cfg._realtime_preview = True
    assert ws.WindowStream.for_window(win, None)
    assert not ws.WindowStream.for_window(SimpleNamespace(pid=win.pid, wid=99), None)
    cfg.model_fields_set.add("sck_stream")
    assert not ws.WindowStream.for_window(win, None)


def test_newest_only_and_no_reuse_after_input():
    wakes = []
    stream = ws.WindowStream(target(), lambda: wakes.append(True))
    stamp = time.monotonic()
    stream.offer(stamp, "a")
    stream.offer(stamp + .001, "b")
    stream.offer(stamp, "late")
    assert stream.sample[1] == "b" and len(wakes) == 1
    stream.invalidate()
    stream.offer(stamp, "from prior gesture")
    assert stream.sample is None
    stream.stop()
    stream.stop()
    stream.offer(time.monotonic(), "after cancellation")
    assert stream.sample is None


@pytest.mark.parametrize("change", ["owner", "bounds", "permission", "invalid", "none"])
def test_validate_map_and_ownership_again_at_consumption(monkeypatch, change):
    win = target()
    stream = ws.WindowStream(win, lambda: None)
    monkeypatch.setattr(ws.screen, "can_capture", lambda: change != "permission")
    monkeypatch.setattr(ws.screen, "_window_stack", lambda _: (0 if change == "owner" else win.pid, [(11, 11, 5, 5)]))
    monkeypatch.setattr(ws.screen, "_window_bounds", lambda _: None if change == "bounds" else win.frame)
    win.valid = lambda: change != "invalid"
    stream.offer(time.monotonic(), Image.new("RGB", (160, 80)))
    result = stream.capture()
    if change == "none":
        assert result.pid == win.pid and result.window_id == win.wid
        assert result.w * result.ppp == 80 and result.covered
    else:
        assert not result
    assert stream.capture() is None


def test_context_only_after_approval_and_only_for_a_changed_scene(monkeypatch):
    monkeypatch.setattr(ws, "enabled", lambda: True)
    cfg = SimpleNamespace(cloud_eyes="off")
    monkeypatch.setattr(live_view, "settings", lambda: cfg)
    win = target()
    sent = []
    calls = []

    class Provider:
        def preview_screen_session(self):
            calls.append("opened")
            return self

        async def observe(self, msg):
            sent.append(msg)

        async def close(self):
            calls.append("closed")

    def frame(colour):
        pic = prefetch.Picture(ImagePart(b"fixture"), "untrusted-id", (96, 60))
        secure = ax.Element("x", "AXTextField", "", "private", *win.frame, visible=win.frame, subrole="AXSecureTextField")
        pixels = live_view.fingerprint(Image.new("RGB", (96, 60), colour))
        return live_view.Frame(win, [secure], pic, time.monotonic(), True, live_view.signature([secure]), pixels)

    async def exercise():
        view = live_view.LiveView(win, lambda: win, None, visual=True)
        first = frame("black")
        view.attach(Provider(), first)
        assert not calls
        cfg.cloud_eyes = "auto"
        view.attach(Provider(), first)
        await view.sending
        assert len(sent) == 1 and "private" not in sent[0].text and "untrusted-id" not in sent[0].text
        view.prior_pixels = first.pixels
        view.next_update = 0
        view._publish(first)
        assert view.sending.done()
        view.latest = frame("white")
        assert view.scene_changed()
        view._publish(view.latest)
        await view.sending
        assert len(sent) == 2 and "visual change" in sent[-1].text
        view.latest = None
        view.next_update = 0
        view._publish(first)
        view.invalidate()
        await view.sending
        assert len(sent) == 2
        await view.close()
        assert calls == ["opened", "closed"] and view.sent is None

    asyncio.run(exercise())


async def test_visual_context_survives_label_only_planning_without_leaking_a_shot(monkeypatch):
    from neo2.core.agent import screen_task
    from neo2.core.agent.registry import ToolContext

    win = screen_task.Window("Editor", 101, 20, "saved document")
    monkeypatch.setattr(screen_task, "_front", lambda: win)
    monkeypatch.setattr(screen_task.ui_intent, "page", lambda _: "")
    monkeypatch.setattr(screen_task, "settings", lambda: SimpleNamespace(cloud_eyes="auto", model_fields_set=set(),
                                                                        screen_effort="low"))
    monkeypatch.setattr(ax, "_issue", lambda _: None)
    released, requested = [], []
    monkeypatch.setattr(prefetch, "_let_go", released.append)

    async def take(*, visual, changed):
        requested.append(visual)
        element = ax.Element("a1", "AXButton", "Finish", "", 1, 1, 5, 5, visible=(1, 1, 5, 5))
        pic = prefetch.Picture(ImagePart(b"pixels"), "unused-shot", (96, 60)) if visual else None
        return live_view.Frame(win, [element], pic, time.monotonic(), visual, ())

    p = screen_task.Planner(SimpleNamespace(supports_vision=True), ToolContext(), "Click Finish", win)
    p.stream = SimpleNamespace(take=take, session=None, approved=win)
    p.plan = object()
    first = await p.observe(capture=False)
    p.stream.session = object()
    second = await p.observe(capture=False)
    assert requested == [False, True] and released == ["unused-shot"]
    assert not first.images and not second.images and "unused-shot" not in second.text and p.picture is None


async def test_unapproved_tab_never_feeds_ocr_and_new_document_drops_old_context(monkeypatch):
    from dataclasses import replace

    from neo2.core.agent import screen_task
    from neo2.core.agent.registry import ToolContext
    from neo2.core.providers.screen_session import ScreenSession

    first = screen_task.Window("Editor", 101, 20, "first")
    other = replace(first, document="other")
    current = first
    monkeypatch.setattr(screen_task, "_front", lambda: current)
    monkeypatch.setattr(screen_task.ui_intent, "page", lambda _: "")
    monkeypatch.setattr(ws, "enabled", lambda: True)
    monkeypatch.setattr(live_view, "settings", lambda: SimpleNamespace(cloud_eyes="auto"))
    monkeypatch.setattr(prefetch, "_let_go", lambda _: None)
    monkeypatch.setattr(ax, "_issue", lambda _: None)
    calls = []

    class Memory(ScreenSession):
        async def observe(self, msg):
            calls.append(msg.images[0].data)

    class Provider:
        supports_vision = True

        def preview_screen_session(self):
            return Memory()

    async def take(*, visual, changed):
        pic = prefetch.Picture(ImagePart(current.document.encode()), "shot", (96, 60))
        return live_view.Frame(current, [], pic, time.monotonic(), visual, (), current.document.encode())

    planner = screen_task.Planner(Provider(), ToolContext(), "Click Finish", first)
    view = planner.stream = live_view.LiveView(first, lambda: current, None, visual=True)
    view.take = take
    await planner.observe()
    await view.sending
    old = view.session
    old.changes.append((time.monotonic(), "previous-document-only"))
    current = other
    view.next_update = 0
    sample = await take(visual=True, changed=True)
    sample.state = (("different",),)
    view._publish(sample)
    await view.sending
    assert calls == [b"first"]
    current = first
    assert "previous-document-only" in (await planner.observe()).text
    current = other
    planner.transition = True
    message = await planner.observe()
    await view.sending
    assert old.closed and not old.changes and view.approved == other
    assert "previous-document-only" not in message.text and calls == [b"first", b"other"]
    planner.release()
    await view.close()
    assert not view.session and not view.approved
