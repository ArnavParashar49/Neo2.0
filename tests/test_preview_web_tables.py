"""Synthetic HTML and ARIA locator doubles. No browser, live data, or model calls."""
import asyncio

import pytest

from neo2.core.agent import web_tables as wt


class Element:
    def __init__(self, text="", **attrs):
        self.text = text
        self.attrs = attrs
        self.children = {}

    def locator(self, selector):
        return Locator(self, self.children.get(selector, []))


class Locator:
    def __init__(self, page, elements):
        self.page = page
        self.elements = elements

    @property
    def one(self):
        [node] = self.elements
        return node

    def locator(self, selector):
        return Locator(self.page, [n for el in self.elements for n in el.children.get(selector, [])])

    async def all_inner_texts(self):
        return [e.text for e in self.elements]

    async def count(self):
        return len(self.elements)

    def nth(self, i):
        return Locator(self.page, self.elements[i:i+1])

    @property
    def first(self):
        return self.nth(0)

    async def get_attribute(self, name):
        return self.one.attrs.get(name)

    async def input_value(self):
        return self.one.attrs["value"]

    async def inner_text(self):
        return self.one.text


GOAL = ("Filter the table for Lisbon, then sort by Net revenue, highest first. "
        "Give the two largest accounts and the difference.")
HEADERS = ("Account", "City", "Net revenue")
SAMPLE = [("Ivy", "Lisbon", "€90.00"), ("Oak", "Nice", "€8,000.00"),
          ("Elm", "Lisbon", "€125.25"), ("Ash", "Lisbon", "€2,000.40")]


class Tab:
    def __init__(self, names=HEADERS, rows=SAMPLE):
        self.page, self.table, self.head = Element(), Element(id="visible"), Element()
        self.page.children[wt._TABLES] = [self.table]
        self.sorted = Element()
        self.headers = [Element(s) for s in names]
        self.head.children[wt._COLUMNS] = self.headers
        self.table.children[wt._HEAD] = [self.head]
        self.headers[-1].children['button:visible, [role="button"]:visible'] = [self.sorted]
        self.filter = Element(value="", **{"aria-controls": "visible"})
        self.page.children[wt._SEARCH] = [Element(value=""), self.filter]
        self.actions = []
        self.rows = list(rows)
        self.render()

    def render(self):
        body = [self.head]  # includes a role=row columnheader row
        for values in self.rows:
            r = Element()
            r.children[wt._CELLS] = [Element(v) for v in values]
            body.append(r)
        self.table.children[wt._ROWS] = body

    def check(self):
        pass

    async def fill(self, loc, text):
        assert loc.one is self.filter
        self.actions.append(text)
        self.filter.attrs["value"] = text
        self.rows = [row for row in self.rows if row[1].casefold() == text]
        self.render()

    async def click(self, loc):
        assert loc.one in [self.sorted, self.headers[-1]]
        attrs = self.headers[-1].attrs
        desc = attrs.get("aria-sort") == "ascending"
        attrs["aria-sort"] = "descending" if desc else "ascending"
        self.actions.append(attrs["aria-sort"])
        self.rows.sort(key=lambda row: float(row[2][1:].replace(",", "")), reverse=desc)
        self.render()


def test_filter_sort_and_read_back_numeric_gap():
    tab = Tab()
    assert wt.matches(GOAL)
    assert asyncio.run(wt.perform(tab, GOAL)) == "Ash (€2,000.40)\nElm (€125.25)\nDifference €1,875.15."
    assert tab.actions == ["lisbon", "ascending", "descending"]


def test_unfiltered_ascending_and_already_sorted():
    tab = Tab()
    goal = "Sort the table by Net revenue, lowest first. List the first 2."
    assert asyncio.run(wt.perform(tab, goal)).splitlines() == ["Ivy (€90.00)", "Elm (€125.25)"]
    assert asyncio.run(wt.perform(tab, goal)).startswith("Ivy")
    assert tab.actions == ["ascending"]


@pytest.mark.parametrize("goal", [
    "Open a table and sort by price.",
    "Sort by score, highest first. Top three.",
    "Sort the grid by duration, lowest and highest first, top two rows.",
    "Sort the table by downloads, highest first, top forty.",
    GOAL + " Then delete the last row.",
    GOAL + " Show the top three too.",
    GOAL + " Never click on a column.",
])
def test_declines_ambiguous_or_unsafe(goal):
    assert not wt.matches(goal)


@pytest.mark.parametrize("case", ["multiple", "no_field", "uncertain", "unseen", "mismatch"])
def test_ambiguous_or_unknown_no_input(case):
    tab = Tab()
    goal = GOAL
    if case == "multiple":
        tab.page.children[wt._TABLES].append(tab.table)
    if case == "no_field":
        tab.filter.attrs["aria-controls"] = "unrelated"
    if case == "uncertain":
        tab.page.children[wt._SEARCH].append(tab.filter)
    if case == "unseen":
        goal = GOAL.replace("Lisbon", "Cairo")
    if case == "mismatch":
        goal = GOAL.replace("Lisbon", "Lisbon or Nice")
    with pytest.raises(ValueError):
        asyncio.run(wt.perform(tab, goal))
    assert not tab.actions


@pytest.mark.parametrize("values", [
    ["£3", "$2", "$1"],
    ["4%", "3%", "N/A"],
    ["10", "9", "9"],
    ["200", "9", "100"],
    ["300", "-11", "-10"],
    ["8", "6,0", "5"],
    ["8"],
])
def test_no_unverified_ranking_or_mixed_units(values):
    table = wt.Table(None, None, ("name", "score"), [(str(i), s) for i, s in enumerate(values)], "")
    with pytest.raises(ValueError):
        wt._summary(table, 1, 2, True, True)


def test_unsortable_header_is_never_clicked():
    tab = Tab()
    tab.headers[-1].children.clear()
    with pytest.raises(ValueError, match="sort action"):
        asyncio.run(wt.perform(tab, GOAL))
    assert tab.actions == ["lisbon"]


def test_header_sort_without_button():
    tab = Tab()
    tab.headers[-1].children.clear()
    tab.headers[-1].attrs["aria-sort"] = "none"
    assert asyncio.run(wt.perform(tab, GOAL)).startswith("Ash")
    assert tab.actions == ["lisbon", "ascending", "descending"]


COLUMNS = ("Rank", "Participant", "Club", "Time")
RESULTS = [("1st", "Tea\nH.", "North", "8"), ("2.", "Jo", "Side", "9"), ("3", "Lin", "High", "10")]
TRANSFER = "Copy the first two athletes and their clubs in order, one per line, into my document."


def test_read_visible_ranked_projection_only():
    tab = Tab(COLUMNS, RESULTS)
    assert asyncio.run(wt.ranked(tab, TRANSFER)) == "Tea H. — North\nJo — Side"
    assert not tab.actions


def test_ranked_arbitrary_requested_fields_and_order():
    tab = Tab(("Position", "Region", "Category", "Studio"), RESULTS)
    goal = "Write the top 2 studios, regions and categories into this text file."
    assert asyncio.run(wt.ranked(tab, goal)) == "8 — Tea H. — North\n9 — Jo — Side"


@pytest.mark.parametrize("case", ["gap", "missing", "unsafe", "duplicate", "not_label", "long"])
def test_reject_ranked_uncertain_rows(case):
    rows = [list(r) for r in RESULTS]
    if case == "gap":
        rows[1][0] = "3rd"
    if case == "missing":
        rows[0][2] = ""
    if case == "unsafe":
        rows[0][2] = "=A1+43"
    if case == "duplicate":
        rows[1][1:] = rows[0][1:]
    if case == "not_label":
        rows[0][2] = "https://example.invalid/h"
    if case == "long":
        rows[1][1] = "X" * 145
    tab = Tab(COLUMNS, rows)
    with pytest.raises(ValueError):
        asyncio.run(wt.ranked(tab, TRANSFER))
    assert not tab.actions


def test_second_read_guard(monkeypatch):
    tab = Tab(COLUMNS, RESULTS)
    orig = wt._read

    async def changing(loc, *, limit):
        data = await orig(loc, limit=limit)
        tab.rows[0] = ("1", "New", "Data", "5")
        tab.render()
        return data

    monkeypatch.setattr(wt, "_read", changing)
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(wt.ranked(tab, TRANSFER))
