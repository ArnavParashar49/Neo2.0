"""Preview guide tests. No system input, capture or live application."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from neo2.core.agent import annotations as guide
from neo2.core.agent import grounding
from neo2.core.agent.registry import USERS_WORDS, ToolContext
from neo2.core.config import settings
from neo2.core.tools.computer import ax, cursor
from neo2.core.tools.computer._annotation_panel import _layout


@pytest.fixture
def preview(monkeypatch):
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    monkeypatch.setattr(settings(), "fast_paths", True)
    monkeypatch.setattr(guide.gates, "_needs_ax", lambda: None)
    monkeypatch.setattr(cursor, "_active", True)


@pytest.mark.parametrize(("goal", "shape", "name", "color", "seconds"), [
    ("Draw a temporary blue arrow pointing to the “Tides” link for 10 seconds", "arrow", "Tides", "blue", 10),
    ("Circle the Projects button in orange and explain what it does", "circle", "Projects", "orange", 7),
    ("Temporarily highlight the search field in yellow", "highlight", "search", "yellow", 7),
    ('Point to the button labeled "Save and exit"', "arrow", "Save and exit", "orange", 7),
    ("Draw a teal circle around “My trips”", "circle", "My trips", "teal", 7),
])
def test_commands(preview, goal, shape, name, color, seconds):
    req = guide.parse(goal)
    assert (req.shape, req.name, req.color, req.seconds) == (shape, name, color, seconds)
    for prefix in ("", "In Draft Window, ", "Open https://example.com/ and "):
        task = grounding.request(prefix + goal)
        assert task and grounding.explicit(task)
        assert guide.matches(task.goal)


def test_caption_and_question():
    g = guide.parse('Circle the “Flights” link in red and label it “Departure”, then explain what it does')
    assert g.explain and g.label == "Departure"
    g = guide.parse('Point to the “Flights” link and ask “Where should I go?”')
    assert g.question == "Where should I go?" and not g.explain


@pytest.mark.parametrize("bad", [
    "Click Submit", "Draw a picture of the sea", "Highlight selected text", "Circle the password field",
    "Point to the approval button", "Point to Orders and then press it", "Highlight a row and delete it",
    "Highlight the Stories tab for 0 seconds", "Circle the title for 600 seconds", "Do not circle a menu",
    'Draw a green arrow to “OK” in red', "Circle Save and label it Close and press it",
])
def test_keep_edits_and_unsafe_targets_out(bad):
    assert not guide.matches(bad)


def item(title="About", role="AXButton", pos=140):
    return ax.Element("e1", role, title, "", pos, 84, 80, 32, visible=(pos, 84, 80, 32), ref=object())


def test_exact_visible():
    g = guide.parse("Point to About")
    i = item()
    assert guide._unique(g, [i, item(role="AXStaticText")]) is i
    assert not guide._unique(g, [item("About our team")])
    with pytest.raises(ValueError):
        guide._unique(g, [i, item(pos=400)])
    i.subrole = "AXSecureTextField"
    assert not guide._unique(g, [i])


def test_placement_keeps_label_off_control():
    box = (5, 22, 60, 42)
    for x, y, width, height in _layout((0, 0, 380, 144), box, (122, 51), 10):
        assert min(ax._clip((x, y, width, height), box)[2:]) == 0
        assert 0 <= x <= 380-width and 0 <= y <= 144-height


def test_fox_points_without_a_click_pulse():
    motion = cursor.Motion()
    motion.aim(2, 3, "point", 1)
    assert motion.frame(1.15).pose == "record_point" and motion.frame(1.15).pulse < 0


@pytest.mark.parametrize("block", ["identity", "verification", "occlusion", "source", "stale", "ok", "question"])
async def test_checked_drawing(preview, monkeypatch, block):
    words = "Circle the About button in blue for 5 seconds"
    if block == "question":
        words += ' and ask me “Where next?”'
    task = grounding.request(words)
    ctx = ToolContext(user_text=words, extras={USERS_WORDS: "" if block == "source" else words})
    bound = SimpleNamespace(pid=10, wid=77, frame=(0, 0, 400, 320))
    front = SimpleNamespace(pid=10, wid=11 if block == "identity" else 77)
    panel = Mock(number=11)
    panel.show.return_value = True
    panel.verified.return_value = block != "verification"
    marker = guide.Anchor(item().visible, "Doc", item())
    monkeypatch.setattr(guide, "bus", lambda: SimpleNamespace(tool_start=AsyncMock(), tool_end=AsyncMock()))
    monkeypatch.setattr(guide, "_locate", lambda *args: marker)
    monkeypatch.setattr(guide, "_current", Mock(side_effect=[marker.box, None if block == "stale" else marker.box]))
    monkeypatch.setattr(ax, "click_window_at", lambda *_: 12 if block == "occlusion" else 77)
    monkeypatch.setattr(cursor, "annotate", Mock(return_value=panel))
    monkeypatch.setattr(cursor, "point", Mock())
    monkeypatch.setattr(cursor, "clear_annotation", Mock())
    monkeypatch.setattr(guide, "_tracker", None)
    result = await guide.perform(task, ctx, {"ax_tree"}, "test", bound, front)
    if block in ("ok", "question"):
        assert (result.stopped == "done") == (block == "ok")
        assert "About" in result.text and (result.question == "Where next?") == (block == "question")
        cursor.point.assert_called_once()
        guide._tracker.cancel()
        await asyncio.gather(guide._tracker, return_exceptions=True)
    else:
        assert result.stopped == "needs_user"
        cursor.point.assert_not_called()
        if block in ("verification", "occlusion", "stale"):
            cursor.clear_annotation.assert_called_with(panel)
        else:
            cursor.annotate.assert_not_called()


async def test_watch_stops_on_replacement(preview, monkeypatch):
    panel = Mock(number=1)
    monkeypatch.setattr(cursor, "annotation_id", lambda: 9)
    monkeypatch.setattr(cursor, "clear_annotation", Mock())
    await guide._watch(panel, Mock(), guide.Anchor(item().visible, "Doc", item()), guide.parse("Circle About"), "About")
    cursor.clear_annotation.assert_called_once_with(panel)
    panel.show.assert_not_called()
