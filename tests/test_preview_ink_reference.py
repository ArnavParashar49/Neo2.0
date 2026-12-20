"""Local line-art quality checks. No board, model, mouse or network access."""
from __future__ import annotations

import math
from unittest.mock import AsyncMock

import pytest

from neo2.core.agent import drawing, ink_reference, ink_verify
from neo2.core.providers.base import Turn


@pytest.mark.parametrize("subject", ["a landscape at night", "a dog wearing a cape", "a yacht and a tree",
                                     "an owl in flight", ":dog:", "a bicycle from the front"])
def test_custom_descriptions_are_preserved_for_the_model(subject):
    assert drawing._reference("Draw " + subject) is None


@pytest.mark.skipif(not ink_reference._FONT.is_file(), reason="uses system color font")
@pytest.mark.parametrize("subject", ["a black and white car", "a guitar", "an airplane", "a sailboat", "a bicycle"])
async def test_supported_subjects_use_only_local_strokes(subject):
    pytest.importorskip("scipy")
    pytest.importorskip("rich")
    provider = AsyncMock()
    scene = await drawing.make_scene("Draw " + subject + " on this whiteboard", provider, pen=True)
    provider.complete.assert_not_awaited()
    paths = ink_verify.paths(scene, (-600, 100, 1100, 800))
    assert 4 <= len(paths) <= 125
    assert all(-600 < x < 500 and 100 < y < 900 for path in paths for x, y in path)
    assert all(len(p) >= 2 and math.dist(p[0], p[1]) > 0 for p in paths)
    assert all("text" not in stroke for stroke in scene["strokes"])


def test_circle_inference_requires_both_a_closed_ring_and_multiple_concentric_arcs():
    def arc(r, end):
        return [(74+r*math.cos(i/r), 96+r*math.sin(i/r)) for i in range(round(r*end))]
    assert not ink_reference._rings([arc(18, 6.28)])
    outlines = [arc(18, 6.28), arc(28, 3), arc(13, 3), arc(11, 3)]
    ring, = ink_reference._rings(outlines)
    assert ring == pytest.approx((74, 96, 28))


def test_grouped_subjects_keep_their_proportions_and_never_drop_unknown_items(monkeypatch):
    from neo2.core.agent import ink_geometry

    item = ink_geometry.compile_scene([["ellipse", 200, 200, 150, 120]])
    monkeypatch.setattr(ink_reference, "trace", lambda s: item if s in {"a bowl", "a cup"} else None)
    scene = ink_reference.compose("a bowl and a cup")
    a, b = scene["strokes"]
    assert max(x for x, y in a["points"]) < 600 < min(x for x, y in b["points"])
    assert a["width"] == b["width"] == item["strokes"][0]["width"]
    assert ink_reference.compose("a bowl and a mountain") is None


async def test_no_font_uses_planner_and_clips_unseen_strokes(tmp_path, monkeypatch):
    monkeypatch.setattr(ink_reference, "_FONT", tmp_path/"absent.ttc")
    provider = AsyncMock()
    provider.complete.return_value = Turn(text='[["line",0,400,1200,400],["fill","#fff"],["circle",600,400,200]]')
    scene = await drawing.make_scene("Draw an airplane", provider, pen=True)
    provider.complete.assert_awaited_once()
    assert len(scene["strokes"]) == 3
    assert scene["strokes"][-1]["closed"]
