"""Offline, invented page labels and files only."""
import asyncio
import os
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from neo2.core.agent import web_catalog as catalog
from neo2.core.agent import web_controls as controls
from neo2.core.agent import web_forms as forms
from neo2.core.agent import web_output as output

URL = "https://catalog.example/stories"
SENTENCE = "Translate “Les fleurs sont prêtes.” from French to Portuguese. Swap languages."
SELECTION = "Copy the first four authors and dates into the open Small Writer file Festival.txt and save it."


async def test_page_cleanup_handles_browser_exit_and_never_follows_a_replacement(monkeypatch):
    owner = Mock()
    owner.is_connected.return_value = True
    monkeypatch.setattr(controls, "_instance", owner)
    item = Mock(close=AsyncMock(side_effect=RuntimeError("browser already closed")))
    await controls._close_browser_item(owner, item)
    item.close.assert_awaited_once()
    owner.is_connected.return_value = False
    await controls._close_browser_item(owner, item)
    owner.is_connected.return_value = True
    monkeypatch.setattr(controls, "_instance", Mock())
    await controls._close_browser_item(owner, item)
    item.close.assert_awaited_once()


@pytest.mark.parametrize("url,allowed", [
    ("https://catalog.example/home/index?locale=fr", True),
    ("https://catalog.example:8181/stories", False), ("https://attacker.example/", False),
    ("http://catalog.example/", False), ("file:///Users/a", False),
    ("https://catalog.example@evil.example/", False), ("https://a@catalog.example/", False),
    ("https://catalog.example.evil.example/", False),
])
def test_bounded_navigation(url, allowed):
    assert controls.same_site(url, URL) == allowed


def test_language_and_quantity():
    assert forms.matches(SENTENCE)
    assert forms._PAIR.search(SENTENCE).groups() == ("French", "Portuguese")
    assert forms._QUOTE.search(SENTENCE)[1] == "Les fleurs sont prêtes."
    assert forms._multiplier("Scale this recipe to 4×") == 4
    assert forms._multiplier("Triple the portions") == 3
    assert forms._yield("Makes 4 servings", "Makes 4 servings", 3) == "Makes 12 servings"
    assert forms._yield("Yield 3", "Yield 6", 2) == "Yield 6"
    with pytest.raises(ValueError):
        forms._yield("Servings 6", "Servings 9", 2)
    assert forms._amounts("Yield: 6 bowls\n1½ cups rice\n4 cups water\n3 g pepper",
                          "give me rice and water") == ("Yield: 6 bowls", ["1½ cups rice", "4 cups water"])
    assert not controls._handler("Don't double the servings")
    assert not controls._handler("double the servings and send the list to a friend")


def test_filter_images():
    assert catalog._relevance("Sunset", "Sunset") > catalog._relevance("River fishing at sunset", "Sunset")
    assert not catalog._relevance("Hillside", "Hill")
    goal = "Find a portrait photo of blue mountains over 800 px. Tell me the author and license."
    q = catalog._IMAGE.search(goal)
    assert catalog.matches(goal)
    assert not catalog._dimensions("900 × 400 pixels", q, goal)
    assert not catalog._dimensions("800 × 950 px", q, goal)
    assert catalog._dimensions("900 × 1,000 pixels", q, goal) == (900, 1000)
    rows = [["Author", "A. Person"]]
    body = "1,200 × 1,600 pixels CC BY 4.0"
    assert "A. Person" in catalog._credit(body, rows, "Blue Mountains", q, goal)
    assert not catalog._credit(body, [], "Blue Mountains", q, goal)
    assert not catalog._credit(body, rows, "Sailboats", q, goal)


def test_original_beats_large_preview_even_when_both_qualify():
    goal = "Find a landscape photo of clouds over 1600 pixels with credit."
    query = catalog._IMAGE.search(goal)
    preview = "Sizes available: 2,000 × 1000 px. "
    assert catalog._dimensions(preview + "Original file\n(6,432 × 3,216 pixels, 5MB)", query, goal) == (6432, 3216)
    assert not catalog._dimensions(preview + "Original size: 800 × 400 px", query, goal)
    assert not catalog._dimensions(preview + "4,000 × 2000 pixels", query, goal)


def test_numbered_durations():
    rows = [["1", "A Song", "4:08"], ["2", "Days End", "3:13"], ["3", "Time Flies", "2:59"]]
    goal = "Search for Sunlight by The Group. Open the 3-track album. Give lengths of tracks A Song and Time Flies."
    assert catalog.matches(goal)
    assert "7:07" in catalog._track_rows(rows, goal)
    rows[2][1] = "Time Flies\nProducer: A Song\nAnother detail"
    assert "7:07" in catalog._track_rows(rows, goal)
    with pytest.raises(ValueError):
        catalog._track_rows(rows[:-1], goal)
    with pytest.raises(ValueError):
        catalog._track_rows(rows, goal.replace("A Song", "Not Here"))


def test_unique_row():
    assert catalog._row_choice(["Finland", "Poland"], "Poland data") == 1
    with pytest.raises(ValueError):
        catalog._row_choice(["North", "North"], "North")


@pytest.mark.parametrize("bad", ["if allowed, ", "don't ", "never ", "email me and ", "upload this and "])
def test_output_permission(bad):
    assert output.parse(SELECTION).groups() == ("Small Writer", "Festival.txt")
    assert not output.parse(bad + SELECTION)
    assert not output.parse(SELECTION.replace(".txt", ".sh"))
    assert not output.parse(SELECTION.replace("and save it.", ""))


def test_no_clobber(tmp_path, monkeypatch):
    monkeypatch.setattr(output.effects, "guard", Mock())
    p = tmp_path / "report.txt"
    p.touch()
    dest = output.OpenText(1, 2, p, output._identity(p.lstat()))
    monkeypatch.setattr(output, "locate", lambda goal: dest)
    stop = Event()
    stop.set()
    with pytest.raises(ValueError):
        output._write(dest, SELECTION, "ABC", stop)
    assert not p.read_bytes()
    stop.clear()
    p.write_text("edited")
    with pytest.raises(ValueError):
        output._write(dest, SELECTION, "DEF", stop)
    assert p.read_text() == "edited"
    os.link(p, tmp_path / "other")
    with pytest.raises(ValueError):
        output._identity(p.stat())


@pytest.mark.parametrize("info", [
    {"type": "password"}, {"tag": "input", "words": "verification code"},
    {"tag": "button", "label": "Buy now"}, {"tag": "a", "href": "https://elsewhere.example/"},
    {"tag": "button", "label": "Accept all cookies"}, {},
])
def test_sensitive_controls_are_blocked(info, monkeypatch):
    page = Mock(url=URL)
    page.is_closed.return_value = False
    field = AsyncMock()
    field.count.return_value = 1
    field.is_visible.return_value = True
    monkeypatch.setattr(controls.browser, "_info", AsyncMock(return_value=info))
    with pytest.raises(ValueError):
        asyncio.run(controls.Tab(page, URL, SENTENCE).click(field))
    field.click.assert_not_called()
