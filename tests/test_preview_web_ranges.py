"""Offline range-chart checks with in-memory controls. No browser or model."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from neo2.core.agent import web_ranges as wr

_GOAL = "Plot only Cedar Park and The Glen from 1992 through 2016. In the table, which gained more?"
_ROWS = [
    ["Area", "Population", "Population", "Population", "Population"],
    ["Area", "1992", "2016", "Absolute\nchange", "Relative change"],
    ["Cedar Park", "1,075", "1,574", "+499", "46%"],
    ["The Glen", "321", "285", "−36", "−11%"],
    ["The Glen West", "321", "1,285", "964", "300%"],
]


def test_range_goal():
    assert wr._parse(_GOAL) == wr.Comparison(("Cedar Park", "The Glen"), 1992, 2016, True)
    other = "Between 1971 and 1985, compare A, B and C. Show growth in the data table."
    assert wr._parse(other) == wr.Comparison(("A", "B", "C"), 1971, 1985, False)


@pytest.mark.parametrize("change", [
    ("through 2016", "through 1930"), ("through 2016", "through 2016 or 2018"),
    ("gained", "gained by percentage"), ("The Glen", "Cedar Park"),
    ("table", "graphic"), ("gained more", "was bigger"),
])
def test_declines_ambiguous_or_unrelated_requests(change):
    assert not wr.matches(_GOAL.replace(*change))


def test_compare_requires_both_columns_and_matching_rows():
    request = wr._parse(_GOAL)
    report = wr._compare(_ROWS, request, _GOAL)
    assert "Cedar Park gained more" in report and "(+499)" in report and "(-36)" in report
    assert not wr._compare(_ROWS[1:3] + _ROWS[4:], request, _GOAL)
    assert not wr._compare(_ROWS, wr.Comparison(request.names, 1991, 2016, True), _GOAL)
    with pytest.raises(ValueError, match="conflicting"):
        wr._compare([*_ROWS, ["The Glen", "321", "278"]], request, _GOAL)
    with pytest.raises(ValueError, match="disagrees"):
        wr._compare([*_ROWS[:3], ["The Glen", "10", "11", "+50"]], request, _GOAL)


def test_requested_units_when_displayed_values_are_plain_numbers():
    goal = _GOAL.replace("which gained more", "how many residents each gained")
    assert "(+499 residents)" in wr._compare(_ROWS, wr._parse(goal), goal)


def test_table_heading_order_and_unrounded_gain():
    rows = [["Series", "2016", "1992", "Absolute Change"],
            ["Cedar Park", "6.2 kg", "5.6 kg", "+0.5 kg"],
            ["The Glen", "6.1 kg", "5.8 kg", "+0.3 kg"]]
    assert "(+0.5 kg)" in wr._compare(rows, wr._parse(_GOAL), _GOAL)
    rows[1][2] = "5.6 kg (1993)"
    with pytest.raises(ValueError, match="unambiguous"):
        wr._compare(rows, wr._parse(_GOAL), _GOAL)
    rows[1][2] = "5.6 miles"
    with pytest.raises(ValueError, match="units"):
        wr._compare(rows, wr._parse(_GOAL), _GOAL)


class Sliders:
    def __init__(self):
        self.years = [1900, 2024]
        self.first = SimpleNamespace(scroll_into_view_if_needed=AsyncMock())
        self.moves = []

    def nth(self, i):
        return i

    async def evaluate_all(self, js):
        return [[None, f"Year {y}", str(i), 75 + (y-1900)*3, 220] for i, y in enumerate(self.years)]

    async def drag(self, x, y, tx, ty):
        assert ty == y == 220
        i = self.years.index(1900 + (x-75)/3)
        self.moves.append(("drag", i))
        # One endpoint lands slightly off because of snapping.
        self.years[i] = 1900 + round((tx-75)/3) - i

    async def press(self, i, key):
        self.moves.append((key, i))
        if key in ("Home", "End"):
            self.years[i] = 1900 if key == "Home" else 2024
        else:
            self.years[i] += 1 if key == "ArrowRight" else -1


async def test_observes_both_handles_on_every_action():
    sliders = Sliders()
    await wr._set_range(sliders, sliders, wr._parse(_GOAL))
    assert sliders.years == [1992, 2016]
    assert sliders.moves == [("drag", 0), ("drag", 1), ("ArrowRight", 1)]
    with pytest.raises(ValueError, match="outside"):
        await wr._set_range(sliders, sliders, wr._parse(_GOAL.replace("1992", "1899")))


async def test_wrong_thumb_fails_closed():
    sliders = Sliders()

    async def wrong(*args):
        sliders.years[1] -= 2

    sliders.drag = wrong
    with pytest.raises(ValueError, match="changed the other"):
        await wr._set_range(sliders, sliders, wr._parse(_GOAL))


class Chart(Sliders):
    def __init__(self):
        super().__init__()
        self.available = {"Cedar Park", "The Glen", "Other"}
        self.checked = {"Other"}
        self.table = False
        self.page = self

    def check(self):
        pass

    def get_by_role(self, role, *, name=None, checked=None):
        if role == "slider":
            return SimpleNamespace(count=AsyncMock(return_value=2), first=self.first,
                                   nth=self.nth, evaluate_all=self.evaluate_all)
        if role == "figure":
            return self
        if role == "checkbox":
            def matching():
                return [x for x in (self.checked if checked else self.available) if not name or name.search(x)]

            async def count():
                return len(matching()) * (2 if checked else 1)

            def label(_):
                return SimpleNamespace(is_visible=AsyncMock(return_value=True), item=matching()[0])

            return SimpleNamespace(count=count, locator=label)
        text = {"tab": "Data Table", "button": "Clear selection"}[role]
        assert name.search(text)
        return SimpleNamespace(count=AsyncMock(return_value=1), item=text, evaluate=AsyncMock(return_value=True))

    async def count(self):
        return 1

    def locator(self, selector):
        assert self.table and ":visible" in selector
        if selector == "select:visible":
            option = SimpleNamespace(count=self.count, is_disabled=AsyncMock(return_value=False),
                                     get_attribute=AsyncMock(return_value="picked"))
            control = SimpleNamespace(get_by_role=lambda role, name, **fields: (
                option if role == "option" and name.search("Selected items (2)") else None))
            return SimpleNamespace(count=self.count, nth=lambda i: control)
        table = SimpleNamespace(evaluate=AsyncMock(return_value=_ROWS))
        return SimpleNamespace(count=self.count, nth=lambda i: table)

    async def select(self, loc, value):
        self.filter = value

    async def click(self, control):
        if control.item == "Clear selection":
            self.checked.clear()
        elif control.item == "Data Table":
            self.table = True
            self.years[0] = self.years[1]
        else:
            self.checked.add(control.item)


async def test_end_to_end_comparison():
    chart = Chart()
    report = await wr.perform(chart, _GOAL)
    assert "Cedar Park gained more." in report and chart.table
    assert chart.checked == {"Cedar Park", "The Glen"} and chart.years == [1992, 2016]
    assert ("Home", 0) in chart.moves and chart.filter == "picked"


def test_visible_text_grid_requires_adjacent_years_and_numeric_rows():
    text = "Population\n1992\n2016\nTrend\nCedar Park\n1,075\n1,574\nThe Glen\n321\n285\n"
    request = wr._parse(_GOAL)
    assert "Cedar Park gained more." in wr._compare(wr._text_rows(text, request), request, _GOAL)
    assert not wr._text_rows(text.replace("1992\n", ""), request)
    rows = wr._text_rows(text.replace("321", "words and 321"), request)
    assert not wr._compare(rows, request, _GOAL)


async def test_missing_entity_does_not_modify_chart():
    chart = Chart()
    with pytest.raises(ValueError, match="available choices"):
        await wr.perform(chart, _GOAL.replace("The Glen", "North"))
    assert chart.checked == {"Other"} and not chart.moves
