"""Local zoneinfo and synthetic form/table tests. No browser or external requests."""

from dataclasses import replace
from datetime import date

import pytest

from neo2.core.agent import web_calendar as planner

_GOAL = ("Use the meeting planner to compare Paris, Helsinki and Toronto on February 8, 2027. "
         "Find the earliest 30-minute slot between 09:00 and 18:00 in every city.")
_REQUEST = planner.Request(("Paris", "Helsinki", "Toronto"), date(2027, 2, 8), 30, 540, 1080)
_STARTS = (900, 960, 540)
_GRID = [
    ["Time", "Toronto (Canada)", "Paris", "Helsinki"],
    ["1", "Mon 8:00 am", "Mon 14:00", "Mon 3:00 pm"],
    ["2", "Mon 9:00 am", "Mon 15:00", "Mon 4:00 pm"],
]


def test_direct_request_extracts_every_constraint():
    assert planner.matches(_GOAL)
    assert planner._parse(_GOAL) == _REQUEST
    assert planner._overlap(_REQUEST) == _STARTS
    assert not planner.matches("Compare the prices in this table.")


def test_request_also_accepts_written_hours_and_dates():
    words = ("Compare the times in Paris and Toronto on 8th February 2027. "
             "Find the first one-hour meeting between 9 a.m. and 5 p.m.")
    assert planner.matches(words)
    request = planner._parse(words)
    assert request == replace(_REQUEST, cities=("Paris", "Toronto"), duration=60, latest=1020)
    assert planner._overlap(request) == (900, 540)


def test_local_day_and_daylight_saving_are_independent_per_city():
    # North America has switched to summer time, Europe has not.
    assert planner._overlap(replace(_REQUEST, day=date(2027, 3, 16))) == (840, 900, 540)
    assert planner._overlap(replace(_REQUEST, day=date(2027, 6, 16))) == _STARTS
    with pytest.raises(ValueError):
        planner._overlap(replace(_REQUEST, latest=965))
    assert planner._overlap(replace(_REQUEST, latest=990)) == _STARTS


@pytest.mark.parametrize("change", [
    ("February 8, 2027", "February 31, 2027"),
    ("Paris", "Toronto"),
    ("30-minute", "0-minute"),
    ("09:00 and 18:00", "9 and 7"),
    ("09:00 and 18:00", "9 am and 9 am"),
    ("09:00 and 18:00", "09:00 and 09:15"),
    ("slot", "slot and invite the team"),
])
def test_invalid_or_unsafe_constraints_do_not_trigger_a_comparison(change):
    with pytest.raises(ValueError):
        planner._parse(_GOAL.replace(*change))


def test_missing_or_ambiguous_zone_never_guessed(monkeypatch):
    for mapping in ({}, {"paris": ["Example/Paris", "Other/Paris"]}):
        monkeypatch.setattr(planner, "_locations", lambda mapping=mapping: mapping)
        with pytest.raises(ValueError, match="unique"):
            planner._overlap(_REQUEST)


def test_month_numbers_are_verified_even_when_option_names_are_localized():
    choices = [(f"local {n}", str(n)) for n in range(1, 13)]
    assert planner._value(choices, 2, month=True) == "2"
    assert planner._value([(k, str(n)) for n, (k, _) in enumerate(choices)], 2, month=True) == "1"
    with pytest.raises(ValueError):
        planner._value(choices[:10], 2, month=True)
    assert planner._value([("City", "a"), ("City", "a")], "City") == "a"
    with pytest.raises(ValueError):
        planner._value([("City", "a"), ("City", "b")], "City")


@pytest.mark.parametrize("text", [
    "Dates for 2027-02-08", "8 February 2027", "Feb 8, 2027", "Monday, 8 février 2027",
])
def test_results_must_display_the_date(text):
    assert planner._shows_day(text, _REQUEST.day, "février")
    assert not planner._shows_day(text, date(2027, 2, 9), "février")
    assert not planner._shows_day(text, date(2028, 2, 8), "février")


def test_result_evidence_requires_all_cities_in_the_same_aligned_slot():
    cities = _REQUEST.cities
    assert planner._shown([_GRID], cities, _STARTS)
    assert planner._shown([list(zip(*_GRID, strict=True))], cities, _STARTS)
    assert not planner._shown([_GRID[:2]], cities, _STARTS)
    assert not planner._shown([_GRID], cities, (900, 960, 480))
    assert not planner._shown([_GRID], cities, (960, 900, 540))
    assert not planner._shown([_GRID], ("Paris", "Helsinki", "Tokyo"), _STARTS)
    assert not planner._shown([[["Paris", "Paris", "Helsinki", "Toronto"], *_GRID[1:]]], cities, _STARTS)


class Select:
    def __init__(self, name, options):
        self.name, self.options = name, options
        self.value = options[0][1]

    async def count(self):
        return 1

    async def input_value(self):
        return self.value

    def locator(self, selector):
        assert selector == "option"
        return self

    async def evaluate_all(self, _):
        return self.options


class Group:
    def __init__(self, fields):
        self.fields = fields

    async def count(self):
        return len(self.fields)

    def nth(self, i):
        return self.fields[i]


class FakePage:
    def __init__(self):
        self.fields = [
            Select("Day:", [(str(n), str(n)) for n in range(1, 32)]),
            Select("Month:", [(f"localized {n}", str(n)) for n in range(1, 13)]),
            Select("Year:", [("2026", "y1"), ("2027", "y2")]),
        ]
        for n in range(1, 4):
            self.fields.append(Select(f"Location {n}:", [("None", "-1"), ("Toronto", "t"),
                                                         ("Helsinki", "h"), ("Paris", "p")]))
        self.show = Select("Show Timetable", [("", "")])
        self.output = _GRID
        self.submitted = False

    def get_by_role(self, role, *, name):
        choices = [self.show] if role == "button" else self.fields
        matches = [c for c in choices if name.search(c.name)]
        return matches[0] if len(matches) == 1 else Group(matches)

    def locator(self, selector):
        assert selector in {"form", "body"} or "table" in selector
        return self

    def filter(self, *, has):
        assert has
        return self

    async def count(self):
        return 1

    async def inner_text(self):
        return "Monday, 8 February 2027" if self.submitted else ""

    async def evaluate_all(self, _):
        return [self.output]


class FakeTab:
    def __init__(self):
        self.page = FakePage()

    def check(self):
        pass

    async def select(self, loc, value):
        assert loc in self.page.fields and value in dict(loc.options).values()
        loc.value = value

    async def click(self, loc):
        assert loc is self.page.show and not self.page.submitted
        assert [f.value for f in self.page.fields] == ["8", "2", "y2", "p", "h", "t"]
        self.page.submitted = True


async def test_only_comparison_controls_are_used_and_results_are_checked():
    tab = FakeTab()
    result = await planner.perform(tab, _GOAL)
    assert tab.page.submitted
    assert all(phrase in result for phrase in ("15:00 in Paris", "16:00 in Helsinki", "09:00 in Toronto"))


async def test_no_ambiguous_city_or_invitation_action_is_accepted():
    tab = FakeTab()
    tab.page.fields[3].options.append(("Paris", "other"))
    with pytest.raises(ValueError, match="unambiguous"):
        await planner.perform(tab, _GOAL)
    assert not tab.page.submitted
    tab = FakeTab()
    tab.page.show.name = "Schedule and invite"
    with pytest.raises(ValueError, match="timetable"):
        await planner.perform(tab, _GOAL)
    assert not tab.page.submitted
