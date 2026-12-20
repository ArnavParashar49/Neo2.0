"""Exercise the Preview cursor without posting input or showing any windows."""

import plistlib

import pytest
import Quartz as Q
from AppKit import NSEvent

from neo2.core.tools.computer import ax, cursor
from neo2.core.tools.computer import input as inp


def test_fox_needs_an_installed_notchhub(tmp_path):
    apps = tmp_path / "Applications"
    root = apps / "NotchHub.app"
    dev = tmp_path / "dist" / root.name
    binary = dev / "Contents/MacOS/NotchHub"
    binary.parent.mkdir(parents=True)
    binary.touch()
    info = {"CFBundleIdentifier": "com.notchhub.app", "CFBundleExecutable": "NotchHub"}
    (dev / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    assert not cursor.installed(dev, [apps])
    apps.mkdir()
    dev.rename(root)
    assert cursor.installed(None, [apps])
    renamed = root.rename(apps / "Renamed.app")
    assert cursor.installed(renamed, [apps])
    plist = renamed / "Contents/Info.plist"
    plist.write_bytes(plistlib.dumps(dict(info, CFBundleIdentifier="com.example.fake")))
    assert not cursor.installed(renamed, [apps])
    plist.write_bytes(b"broken")
    assert not cursor.installed(renamed, [apps])
    plist.write_bytes(plistlib.dumps(info))
    (renamed / "Contents/MacOS/NotchHub").unlink()
    assert not cursor.installed(renamed, [apps])


def test_cursor_appears_retargets_and_fades():
    m = cursor.Motion()
    assert m.frame(1) is None
    m.aim(0, 40, "click", 1)
    assert m.frame(1).pulse == 0
    m.aim(1000, 40, "move", 1.1)
    running = m.frame(1.16)
    assert running.pose.startswith("run_") and running.right and 0 < running.x < 1000
    m.aim(-200, 45, "click", 1.16)
    assert m.frame(1.16).x == running.x and not m.frame(1.16).right
    assert m.frame(1.31).x == -200 and m.frame(1.31).pulse >= 0
    assert 0 < m.frame(2.55).alpha < 1
    assert m.frame(2.7) is None
    m.aim(10, 11, "type", 3)
    assert m.frame(3).x == 10 and m.frame(3).pose == "alert"


def test_reduced_motion_and_drag_track_the_point_immediately():
    m = cursor.Motion()
    m.aim(100, 100, "move", 1)
    m.aim(-500, -100, "click", 1.1, reduced=True)
    assert m.frame(1.1).x == -500
    m.aim(500, 70, "drag", 1.2)
    assert m.frame(1.2).x == 500


@pytest.fixture
def private(monkeypatch):
    posts, points = [], []
    monkeypatch.setattr(cursor, "_active", True)
    monkeypatch.setattr(cursor, "point", lambda *args: points.append(args))
    monkeypatch.setattr(ax, "click_window_at", lambda x, y: 15233)
    monkeypatch.setattr(ax, "refuse_off_limits", lambda pid: None)
    monkeypatch.setattr(inp, "_pause", lambda seconds: None)
    monkeypatch.setattr(inp, "_post", lambda ev: pytest.fail("event sent to system pointer"))
    monkeypatch.setattr(Q, "CGWindowListCopyWindowInfo", lambda flags, wid: [
        {"kCGWindowNumber": 15233, "kCGWindowOwnerPID": 314,
         "kCGWindowBounds": {"X": -350, "Y": 120}},
    ])

    def record(pid, event):
        assert pid == 314
        assert NSEvent.eventWithCGEvent_(event).windowNumber() == 15233
        posts.append(Q.CGEventCreateCopy(event))

    monkeypatch.setattr(inp, "_post_to_pid", record)
    return posts, points


def test_double_click_stays_in_one_window(private):
    posts, points = private
    inp.click(-300, 210, count=2, mods="cmd")
    assert points == [(-300, 210, "click")]
    assert [Q.CGEventGetType(e) for e in posts] == [
        Q.kCGEventMouseMoved, *[Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp] * 2,
    ]
    assert all(tuple(Q.CGEventGetLocation(e)) == (50, 90) for e in posts)
    assert all(Q.CGEventGetFlags(e) & Q.kCGEventFlagMaskCommand for e in posts[1:])
    assert [Q.CGEventGetIntegerValueField(e, Q.kCGMouseEventClickState) for e in posts[1:]] == [1, 1, 2, 2]


def test_wheel_preserves_both_axes(private):
    posts, points = private
    inp.scroll(-200, 210, dy=-3, dx=2)
    wheel = posts[-1]
    assert points == [(-200, 210, "scroll")]
    assert Q.CGEventGetType(wheel) == Q.kCGEventScrollWheel
    assert tuple(Q.CGEventGetLocation(wheel)) == (150, 90)
    assert Q.CGEventGetIntegerValueField(wheel, Q.kCGScrollWheelEventDeltaAxis1) == -3
    assert Q.CGEventGetIntegerValueField(wheel, Q.kCGScrollWheelEventDeltaAxis2) == 2


def test_drag_keeps_original_recipient(private, monkeypatch):
    posts, points = private
    monkeypatch.setattr(ax, "click_window_at", lambda x, y: 987 if posts else 15233)
    inp.drag(-300, 210, 80, 230, steps=3)
    assert Q.CGEventGetType(posts[-1]) == Q.kCGEventLeftMouseUp
    assert tuple(Q.CGEventGetLocation(posts[-1])) == (430, 110)
    assert points[-1] == (80, 230, "drop")


@pytest.mark.parametrize("targets", [(None,), (0,), (15233, 15234), (15234,)])
def test_unverified_target_never_falls_back_to_system_mouse(private, monkeypatch, targets):
    it = iter(targets)
    monkeypatch.setattr(ax, "click_window_at", lambda x, y: next(it))
    with pytest.raises(ax.OffLimits):
        inp.click(-290, 250)
    assert private == ([], [])


def test_typing_uses_only_focus_geometry(private, monkeypatch):
    _, points = private
    monkeypatch.setattr(ax, "_focused", lambda: object())
    data = {"AXRole": "AXTextField", "AXSubrole": "", "AXPosition": (100, 150), "AXSize": (100, 28),
            "AXSelectedTextRange": None}
    monkeypatch.setattr(ax, "_attrs", lambda el, fields: {k: data[k] for k in fields})
    monkeypatch.setattr(ax, "_pair", lambda v, point: v)
    assert ax.typing_role() == ("AXTextField", "")
    assert points == [(114, 164, "type")]
    data["AXSubrole"] = "AXSecureTextField"
    ax.typing_role()
    data["AXPosition"] = None
    ax._indicate(object(), "click")
    assert len(points) == 1


def test_typing_follows_caret_without_reading_text(private, monkeypatch):
    _, points = private
    selection = object()
    data = {"AXRole": "AXTextArea", "AXSubrole": "", "AXPosition": (-900, 40), "AXSize": (600, 400),
            "AXSelectedTextRange": selection}
    monkeypatch.setattr(ax, "_attrs", lambda el, fields: {k: data[k] for k in fields})
    monkeypatch.setattr(ax, "_pair", lambda v, point: v)
    monkeypatch.setattr(ax.AS, "AXUIElementCopyParameterizedAttributeValue",
                        lambda el, key, value, _: (0, 1) if value is selection and key == "AXBoundsForRange" else (1, None))
    monkeypatch.setattr(ax.AS, "AXValueGetValue", lambda *_: (True, Q.CGRectMake(-736, 121, 0, 18)))
    ax._indicate(object(), "type")
    assert points == [(-736, 130, "type")]
    data["AXSubrole"] = "AXSecureTextField"
    ax._indicate(object(), "type")
    assert len(points) == 1


def test_every_action_marks_its_real_target_during_fast_retargeting():
    motion = cursor.Motion()
    for i in range(10):
        t = 1 + i * .035
        location = 250 * (-1) ** i, 50 + i
        motion.aim(*location, "click", t)
        frame = motion.frame(t)
        assert frame.hotspot == location and frame.pulse == 0
    assert motion.frame(1.45).pose == "record_point"
    motion.aim(45, 72, "type", 3)
    poses = {motion.frame(3 + i * .05).pose for i in range(1, 12)}
    assert {"code_type_1", "code_type_2", "code_type_3"} <= poses
    motion.aim(-110, -15, "type", 4, reduced=True)
    assert all(motion.frame(4 + i * .1).pose == "sit" for i in range(11))
    assert motion.frame(4).pulse < 0


@pytest.mark.parametrize("kind", ["click", "scroll", "type"])
def test_sprite_stays_inside_negative_coordinate_window(kind):
    bounds = (-600, -250, 320, 140)
    for x in [-600, -560, -350, -281]:
        for y in [-250, -225, -111]:
            dx, dy, _ = cursor.sprite_offset(x, y, bounds, kind)
            assert -600 <= x + dx <= -312 and -250 <= y + dy <= -142
            assert not (dx <= 0 < dx + 32 and dy <= 0 < dy + 32)
    assert cursor.sprite_offset(-500, -150, (-500, -150, 32, 32), kind) is None


@pytest.mark.asyncio
async def test_covered_window_retires_cursor_and_rejects_stale_points(monkeypatch):
    import time
    from types import SimpleNamespace

    frames = []
    panel = SimpleNamespace(reduced=False, show=lambda f, w: frames.append(f.hotspot),
                            hide=lambda: frames.append(None), close=lambda: None)
    ctl = cursor.Controller(panel)
    monkeypatch.setattr(cursor, "_controller", ctl)
    monkeypatch.setattr(ax, "click_window_at", lambda *a: 17)
    now = time.monotonic()
    target = 17, (0, 0, 200, 200)
    ctl.aim(45, 60, "click", target, now)
    ctl.aim(16, 60, "click", target, now - 1)
    assert frames == [(45, 60)]
    ctl.timer.cancel()
    monkeypatch.setattr(ax, "click_window_at", lambda *a: 333)
    ctl.checked = 0
    ctl.tick()
    assert not ctl.timer and frames[-1] is None
    ctl.close()
