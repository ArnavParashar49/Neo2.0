"""Compare public time-zone timetables. Never create events or invite participants."""

from __future__ import annotations

import asyncio
import calendar
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo, available_timezones

from neo2.core.agent import ui_intent
from neo2.core.agent.browser_screen import MissingControl

_DATES = (r"\d{4}-\d\d-\d\d|[a-z]{3,9} \d{1,2}(?:st|nd|rd|th)?,? \d{4}|"
          r"\d{1,2}(?:st|nd|rd|th)? [a-z]{3,9},? \d{4}")
_COMPARE = re.compile(rf"\bcompare (?:the times? (?:in|for) )?(.+?) (?:on|for) ({_DATES})\b", re.I)
_SLOT = re.compile(r"\b(?:earliest|first) (?:available )?(\d{1,3}|[a-z-]+)[ -](hours?|minutes?)\b", re.I)
_TIME = r"\d{1,2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?"
_BOUNDS = re.compile(rf"\bbetween ({_TIME}) and ({_TIME})(?!\w)", re.I)
_LOCATION = re.compile(r"^(?:location|city|place|time ?zone)(?:\s*#?\s*\d+)?\s*:?$", re.I)
_SHOW = re.compile(
    r"^(?:show|view|find|compare|calculate|display|see) (?:a |the )?"
    r"(?:time ?table|times?|time zones?|schedule|results?|availability|meeting times?|time slots?)$",
    re.I,
)


def _norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().replace("_", " ").split())


def matches(goal):
    return bool(re.search(r"\b(?:meeting|time ?zones?|planner|time ?table)\b", goal, re.I)
                and _COMPARE.search(goal) and _SLOT.search(goal) and _BOUNDS.search(goal))


def _date(value):
    value = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b|,", "", value, flags=re.I)
    for fmt in ("%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError("I couldn't verify the requested calendar date.")


def _minutes(value):
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?([ap]m)?", value.lower().replace(" ", "").replace(".", ""))
    if m:
        h, minute = int(m[1]), int(m[2] or 0)
        if m[3] and 1 <= h <= 12:
            h = h % 12 + (12 if m[3] == "pm" else 0)
        elif m[3] or not m[2]:
            raise ValueError("Please specify both times in 24-hour notation or include AM and PM.")
        if h < 24 and minute < 60:
            return h * 60 + minute
    raise ValueError("I couldn't read the requested time.")


@lru_cache(maxsize=1)
def _locations():
    by_name = {}
    for key in available_timezones():
        if "/" in key:
            by_name.setdefault(_norm(key.rsplit("/", 1)[-1]), []).append(key)
    return by_name


@dataclass(frozen=True)
class Request:
    cities: tuple[str, ...]
    day: date
    duration: int
    earliest: int
    latest: int


def _parse(goal):
    places, slot, hours = _COMPARE.search(goal), _SLOT.search(goal), _BOUNDS.search(goal)
    if (not places or not slot or not hours or len(_BOUNDS.findall(goal)) != 1
            or re.search(r"\b(?:book|invite|register|reserve|create|save|share|send|except|unless|instead)\b", goal, re.I)):
        raise ValueError("I need one date, a duration and one shared time range for comparison only.")
    cities = tuple(re.split(r",\s*(?:and )?|\s+(?:and|&)\s+", places[1], flags=re.I))
    if not 2 <= len(cities) <= 8 or len(set(map(_norm, cities))) != len(cities):
        raise ValueError("Please specify distinct cities to compare.")
    duration = int(ui_intent._operand(slot[1].lower()) or 0) * (60 if slot[2].lower().startswith("hour") else 1)
    start, end = map(_minutes, hours.groups())
    if not 0 < duration <= end - start:
        raise ValueError("The meeting doesn't fit inside the given daily hours.")
    return Request(cities, _date(places[2]), duration, start, end)


def _overlap(request):
    """Walk real minutes in UTC. A slot must fit on the given local date in every city."""
    zones = []
    for city in request.cities:
        keys = _locations().get(_norm(city), [])
        if len(keys) != 1:
            raise ValueError("I couldn't identify a unique local time zone for every city.")
        zones.append(ZoneInfo(keys[0]))
    origin = datetime.combine(request.day, datetime.min.time(), UTC) - timedelta(days=1)
    run = 0
    for offset in range(3 * 1440):
        moment = origin + timedelta(minutes=offset)
        local = [moment.astimezone(z) for z in zones]
        if not all(t.date() == request.day and request.earliest <= t.hour * 60 + t.minute < request.latest
                   for t in local):
            run = 0
            continue
        run += 1
        if run == request.duration:
            start = moment - timedelta(minutes=run - 1)
            starts = [start.astimezone(z) for z in zones]
            if any(t.fold or t.utcoffset() != end.utcoffset() for t, end in zip(starts, local, strict=True)):
                raise ValueError("A clock change makes the requested slot ambiguous.")
            return tuple(t.hour * 60 + t.minute for t in starts)
    raise ValueError("No complete slot fits those hours in every city on the requested date.")


async def _options(control):
    return await control.locator("option").evaluate_all(
        "options => options.filter(o=>!o.disabled).map(o=>[o.label.trim(),o.value])")


def _value(options, wanted, *, month=False):
    values = {str(value) for label, value in options if _norm(label) == _norm(str(wanted))}
    if month:
        names = {_norm(calendar.month_name[wanted]), _norm(calendar.month_abbr[wanted])}
        values = {str(value) for label, value in options if _norm(label) in names}
        if not values:
            # A month list may be localized independently of the form labels.
            numbers = [int(v) for _, v in options if str(v).isdigit()]
            if numbers in (list(range(1, 13)), list(range(12))):
                values = {str(v) for _, v in options if str(v).isdigit() and int(v) == numbers[wanted - 1]}
    if len(values) != 1:
        raise ValueError("I couldn't match one unambiguous option for a requested city or date.")
    return values.pop()


async def _fill(tab, request):
    page = tab.page
    form = page.locator("form").filter(has=page.get_by_role("combobox", name=_LOCATION))
    count = await form.count()
    if count == 0:
        raise MissingControl("There is no accessible location comparison form.")
    if count != 1:
        raise ValueError("I couldn't identify one location comparison form.")
    locations = form.get_by_role("combobox", name=_LOCATION)
    count = await locations.count()
    submit = form.get_by_role("button", name=_SHOW)
    if count < len(request.cities) or count > 12 or await submit.count() != 1:
        raise ValueError("I couldn't identify all the location fields and one timetable action.")
    checks = []
    month_label = ""
    for key in ("year", "month", "day"):
        loc = form.get_by_role("combobox", name=re.compile(rf"^{key}\s*:?$", re.I))
        if await loc.count() != 1:
            raise ValueError("I couldn't identify the planner's date fields.")
        options = await _options(loc)
        value = _value(options, getattr(request.day, key), month=key == "month")
        if key == "month":
            month_label = next(label for label, v in options if v == value)
        if await loc.input_value() != value:
            await tab.select(loc, value)
        checks.append((loc, value))
    for i in range(count):
        loc = locations.nth(i)
        options = await _options(loc)
        if i >= len(request.cities):
            current = await loc.input_value()
            if not any(value == current and _norm(label) in {"", "none", "select", "choose a city"}
                       for label, value in options):
                raise ValueError("The planner includes an additional city I couldn't verify.")
            continue
        value = _value(options, request.cities[i])
        if await loc.input_value() != value:
            await tab.select(loc, value)
        checks.append((loc, value))
    for loc, value in checks:
        if await loc.input_value() != value:
            raise ValueError("A selected city or date changed before the comparison.")
    await tab.click(submit)
    return month_label


def _shows_day(text, day, month_label):
    # The date can be localized separately from the planner's form labels.
    months = {calendar.month_name[day.month], calendar.month_abbr[day.month], " ".join(month_label.split())}
    if month_label.strip():
        months.add(month_label.split()[0])
    month = "(?:" + "|".join(re.escape(m) for m in months if len(m) >= 3) + ")"
    text = re.sub(r"[\s,،]+", " ", text)
    d, y = day.day, day.year
    return bool(re.search(rf"(?<!\d)(?:{day.isoformat()}|0?{d} {month} {y}|{month} 0?{d} {y})(?!\d)", text, re.I))


def _time_in(cell, expected):
    clocks = re.findall(r"(?<!\d)(?:\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?|\d{1,2}\s*[ap]\.?m\.?)(?!\d)", cell, re.I)
    try:
        return len(clocks) == 1 and _minutes(clocks[0]) == expected
    except ValueError:
        return False


def _row_match(rows, cities, starts):
    names = [re.compile(r"(?<!\w)" + re.escape(_norm(city)) + r"(?!\w)") for city in cities]
    for i, row in enumerate(rows):
        positions = [[n for n, cell in enumerate(row) if name.search(_norm(cell))] for name in names]
        if any(len(p) != 1 for p in positions):
            continue
        columns = [p[0] for p in positions]
        if len(set(columns)) != len(names):
            continue
        if any(all(n < len(r) and _time_in(r[n], t) for n, t in zip(columns, starts, strict=True))
               for r in rows[i + 1:]):
            return True
    return False


def _shown(tables, cities, starts):
    for rows in tables:
        if not rows or len(rows) > 512:
            continue
        if _row_match(rows, cities, starts):
            return True
        if len(set(map(len, rows))) == 1 and _row_match(list(zip(*rows, strict=True)), cities, starts):
            return True
    return False


async def perform(tab, goal):
    request = _parse(goal)
    starts = await asyncio.to_thread(_overlap, request)
    month_label = await _fill(tab, request)
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        tab.check()
        text = await tab.page.locator("body").inner_text()
        if _shows_day(text, request.day, month_label):
            tables = await tab.page.locator("table:visible, [role=table]:visible, [role=grid]:visible").evaluate_all(
                """tables => tables.slice(0,32).map(table =>
                    [...table.querySelectorAll('tr,[role=row]')].filter(r=>r.getClientRects().length
                        && r.closest('table,[role=table],[role=grid]')===table)
                    .slice(0,512).map(r=>[...r.querySelectorAll(':scope > th,:scope > td,:scope > [role=cell],'
                    + ':scope > [role=gridcell],:scope > [role=columnheader],:scope > [role=rowheader]')]
                    .slice(0,64).map(c=>c.getClientRects().length && getComputedStyle(c).visibility==='visible'
                        ? c.innerText.slice(0,300) : '')) )""")
            if _shown(tables, request.cities, starts):
                tab.check()
                times = ", ".join(f"{v // 60:02d}:{v % 60:02d} in {city}"
                                  for city, v in zip(request.cities, starts, strict=True))
                return f"Earliest {request.duration}-minute slot on {request.day:%d %B %Y} starts at {times}."
        await asyncio.sleep(.09)
    raise ValueError("I couldn't verify the requested date and all city times together in the displayed timetable.")
