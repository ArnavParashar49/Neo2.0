"""Read visible HTML and ARIA tables. All input goes through the owning tab's gates."""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from decimal import Decimal

from neo2.core.agent.browser_screen import MissingControl
from neo2.core.agent.ui_intent import _operand, norm

_TABLES = 'table:visible, [role="table"]:visible, [role="grid"]:visible'
_HEAD = 'tr:visible, [role="row"]:visible'
_COLUMNS = 'th:visible, [role="columnheader"]:visible'
_ROWS = 'tbody > tr:visible, [role="row"]:visible'
_CELLS = ('td:visible, th[scope="row"]:visible, [role="cell"]:visible, '
          '[role="gridcell"]:visible, [role="rowheader"]:visible')
_SEARCH = ('input[type="search"]:visible, input[role="searchbox"]:visible, '
           'input[aria-controls]:visible:not([type]), input[type="text"][aria-controls]:visible, '
           'input[placeholder*="search" i]:visible:not([type="password"])')
_SORT = re.compile(r"\b(?:sort|order|rank)(?:ed|ing)?\s+(?:the\s+(?:rows|table|results)\s+)?by\s+(?:the\s+)?")
_DESC = re.compile(r"\b(?:highest|largest|biggest|longest|most expensive|descending|high to low|greatest)\b")
_ASC = re.compile(r"\b(?:lowest|smallest|shortest|cheapest|ascending|low to high|least expensive)\b")
_GAP = re.compile(r"\b(?:gap|difference|how much|how far|margin|spread)\b")
_FIND = re.compile(r"\b(?:show(?:ing)? (?:only|just)|filter(?: the (?:table|rows|results))? (?:by|for|to)|"
                   r"search(?: (?:the table|box|field))? for|narrow (?:the )?(?:rows|table|results) to)\s+")
_NUM = r"(\d{1,2}|[a-z]{3,12})"
_COUNTS = (
    re.compile(r"\b(?:first|top|bottom|last|leading)\s+" + _NUM + r"\b"),
    re.compile(r"\b" + _NUM + r"\s+(?:best|highest|lowest|most|least|top|largest|smallest|leading|cheapest)\b"),
)
_MONEY = re.compile(r"([$€£¥₹]?)\s*(-?(?:\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.\d{1,6})?)\s*(%|[a-zA-Z]{1,6})?")
_PLACE = {"pos", "position", "place", "rank", "ranking", "finish", "standing", "#"}
_PERSON = {"name", "player", "competitor", "participant", "athlete", "runner", "driver", "rider",
           "entrant", "finisher", "contestant", "pilot", "performer", "winner", "student", "employee"}
_BAD = re.compile(r"\b(?:delete|erase|purchase|transfer|submit|send|share|publish|login|upload|remove|download|"
                  r"subscribe|without|ignore|except|exclude|unless|not|never|instead)\b")


def _line(text):
    return " ".join(text.split())


def _key(text):
    return norm(text).strip(" .:↓↑▾▴▼▲↕")


def _count(goal):
    counts = {_operand(x) for rule in _COUNTS for x in rule.findall(goal)} - {None}
    if len(counts) != 1:
        return None
    n = int(counts.pop())
    return n if 1 <= n <= 20 else None


def matches(goal):
    text = norm(goal)
    return bool(len(text) <= 800 and _SORT.search(text) and not _BAD.search(text)
                and bool(_DESC.search(text)) != bool(_ASC.search(text)) and _count(text)
                and (_FIND.search(text) or re.search(r"\b(?:table|grid|rows)\b", text)))


@dataclass
class Table:
    locator: object
    columns: object
    names: tuple[str, ...]
    rows: list[tuple[str, ...]]
    identity: str


async def _read(loc, *, limit=60):
    head = loc.locator(_HEAD).first
    headers = head.locator(_COLUMNS)
    names = tuple(_key(n) for n in await headers.all_inner_texts())
    if not 2 <= len(names) <= 32 or not any(names) or any(len(n) > 160 for n in names):
        return None
    rows = loc.locator(_ROWS)
    values = []
    for i in range(min(await rows.count(), limit + 2)):
        cells = await rows.nth(i).locator(_CELLS).all_inner_texts()
        if not cells:  # ARIA header row
            continue
        if len(cells) != len(names) or any(len(c) > 600 for c in cells):
            return None
        values.append(tuple(map(_line, cells)))
        if len(values) == limit:
            break
    if not values:
        return None
    return Table(loc, headers, names, values, await loc.get_attribute("id") or "")


async def _table(tab, compatible, *, limit=60):
    deadline = time.monotonic() + 3
    while True:
        tab.check()
        tables = tab.page.locator(_TABLES)
        count = await tables.count()
        if count > 12:
            raise ValueError("There are too many tables to identify the requested one.")
        found = []
        for i in range(count):
            data = await _read(tables.nth(i), limit=limit)
            if data and compatible(data):
                found.append(data)
        if len(found) > 1:
            raise ValueError("More than one visible table matches.")
        if found:
            tab.check()
            return found[0]
        if time.monotonic() >= deadline:
            if not count:
                raise MissingControl("There is no accessible table in the document.")
            raise ValueError("I couldn't verify the column headings and visible rows.")
        await asyncio.sleep(.07)


def _sort_column(table, goal):
    match = _SORT.search(goal)
    expression = goal[match.end():] if match else ""
    options = [i for i, name in enumerate(table.names) if name and re.match(re.escape(name) + r"(?!\w)", expression)]
    return options[0] if len(options) == 1 else None


def _filter(table, goal):
    """Bind a literal from the user's request to values seen in just one column."""
    match = _FIND.search(goal)
    if not match:
        return None
    phrase = re.split(r"[,.;!?]|\s+(?:and|then)\b", goal[match.end():], maxsplit=1)[0].strip(" ’'\"“”")
    phrase = re.sub(r"^(?:just|only|the)\s+", "", phrase)
    hits = {(i, norm(v)) for row in table.rows for i, v in enumerate(row)
            if 0 < len(v) < 100 and norm(v) and
            re.search(r"(?<!\w)" + re.escape(norm(v)) + r"(?!\w)", phrase)}
    if len(hits) != 1:
        raise ValueError("I couldn't tie that search to just one column in the table.")
    return hits.pop()


async def _search(table):
    """Prefer explicit aria-controls. Never type into a page-wide search by proximity alone."""
    fields = table.locator.page.locator(_SEARCH)
    exact = []
    if table.identity and await fields.count() <= 16:
        for i in range(await fields.count()):
            box = fields.nth(i)
            controls = (await box.get_attribute("aria-controls") or "").split()
            if controls == [table.identity]:
                exact.append(box)
    if len(exact) == 1:
        return exact[0]
    if not exact:
        # Plain tables often use one labelled search field in the same section.
        parent = table.locator
        for _ in range(3):
            parent = parent.locator("xpath=..")
            if await parent.locator(_TABLES).count() != 1:
                break
            local = parent.locator(_SEARCH)
            if await local.count() == 1 and not await local.get_attribute("aria-controls"):
                return local
    raise ValueError("I couldn't verify a single search field for that table.")


def _numbers(table, metric):
    fields = [_MONEY.fullmatch(row[metric]) for row in table.rows]
    if any(m is None for m in fields) or len({(m[1], m[3]) for m in fields}) != 1:
        raise ValueError("The column doesn't have comparable numbers in every visible row.")
    return [Decimal(m[2].replace(",", "")) for m in fields], fields[0][1], fields[0][3] or ""


def _summary(table, metric, count, desc, gap):
    values, prefix, suffix = _numbers(table, metric)
    if len(table.rows) < count or values != sorted(values, reverse=desc):
        raise ValueError("I couldn't verify all the requested rows in the right order.")
    if len(values) > count and values[count - 1] == values[count]:
        raise ValueError("There's a tie at the requested cutoff.")
    identity = [i for i, h in enumerate(table.names) if i != metric and h in {"name", "full name"}]
    key = identity[0] if len(identity) == 1 else next(
        (i for i, h in enumerate(table.names) if i != metric and h and h not in _PLACE), None)
    chosen = table.rows[:count]
    if key is None or any(not row[key] for row in chosen) or len({row[key] for row in chosen}) < len(chosen):
        raise ValueError("The result labels are ambiguous.")
    lines = [f"{row[key]} ({row[metric]})" for row in chosen]
    if gap:
        if count != 2:
            raise ValueError("Which two values should I compare?")
        delta = abs(values[0] - values[1])
        lines.append(f"Difference {prefix}{delta:,f}{suffix}.")
    return "\n".join(lines)


async def _direction(table, metric):
    value = norm(await table.columns.nth(metric).get_attribute("aria-sort") or "")
    return value if value in {"ascending", "descending"} else ""


async def _refresh(tab, table, metric, condition, previous=None):
    deadline = time.monotonic() + 3
    while True:
        tab.check()
        current = await _read(table.locator)
        if current:
            if current.names != table.names or current.identity != table.identity:
                raise ValueError("The table changed while I was reading the rows.")
            filtered = not condition or all(norm(r[condition[0]]) == condition[1] for r in current.rows)
            if filtered:
                direction = await _direction(current, metric)
                if previous is None:
                    return current, direction
                if previous != (current.rows, direction):
                    values = _numbers(current, metric)[0]
                    if not direction or values == sorted(values, reverse=direction == "descending"):
                        return current, direction
        if time.monotonic() >= deadline:
            raise ValueError("The table didn't show a verified filter or sort change.")
        await asyncio.sleep(.06)


async def perform(tab, goal):
    """Apply the filter and numeric sort, then verify the rendered results."""
    if not matches(goal):
        raise ValueError("I need a column name, direction and number of results.")
    goal = norm(goal)
    count = _count(goal)
    desc = bool(_DESC.search(goal))
    table = await _table(tab, lambda t: _sort_column(t, goal) is not None)
    metric = _sort_column(table, goal)
    condition = _filter(table, goal)
    field = None
    if condition:
        field = await _search(table)
        if norm(await field.input_value()) != condition[1]:
            await tab.fill(field, condition[1])
    table, direction = await _refresh(tab, table, metric, condition)
    wanted = "descending" if desc else "ascending"
    for _ in range(2):
        if direction == wanted:
            break
        header = table.columns.nth(metric)
        buttons = header.locator('button:visible, [role="button"]:visible')
        if await buttons.count() > 1 or await header.locator("a:visible").count():
            raise ValueError("I couldn't verify the sort control for that column.")
        control = buttons.first if await buttons.count() else header
        if control is header and not (await header.get_attribute("aria-sort") or
                                      "sort" in norm(await header.get_attribute("aria-label") or "") or
                                      await header.locator('[role="button"][aria-label*="sort" i]').count() == 1):
            raise ValueError("This column does not expose a sort action.")
        if _key(await header.inner_text()) != table.names[metric]:
            raise ValueError("The column moved before sorting.")
        await tab.click(control)
        table, direction = await _refresh(tab, table, metric, condition, (table.rows, direction))
        if not direction:
            values = _numbers(table, metric)[0]
            if values == sorted(values, reverse=desc):
                break
    if (direction and direction != wanted) or (field and norm(await field.input_value()) != condition[1]):
        raise ValueError("I couldn't verify the final table state.")
    tab.check()
    return _summary(table, metric, count, desc, bool(_GAP.search(goal)))


def _singular(text):
    if text.endswith("ies") and len(text) > 4:
        return text[:-3] + "y"
    return text[:-1] if text.endswith("s") and len(text) > 3 else text


def _requested(goal):
    """Read projected fields from a top-N request, separately from destination instructions."""
    m = _COUNTS[0].search(goal)
    if not m or m[0].startswith(("last ", "bottom ")):
        return []
    part = re.split(r"(?:\s+(?:in|into|to|from|on|one per|each on|by|as)\s+|[,;]\s*one\b|[.!?])",
                    goal[m.end():].strip(), maxsplit=1)[0]
    fields = re.split(r",\s*(?:and\s+)?|\s+(?:and|with|plus)\s+", part)
    return [_singular(re.sub(r"^(?:(?:their|its|the|each|corresponding) )+", "", field.strip(" ,")))
            for field in fields if field.strip(" ,")]


def _project(names, requested):
    columns = []
    for field in requested:
        matching = [i for i, h in enumerate(names) if _singular(h) == field]
        if not matching and field in _PERSON:
            matching = [i for i, h in enumerate(names) if _singular(h) in _PERSON or h == "full name"]
        if not matching and field in {"team", "club", "organization"}:
            matching = [i for i, h in enumerate(names) if _singular(h) in {"team", "club", "organization"}]
        if len(matching) != 1 or matching[0] in columns:
            return None
        columns.append(matching[0])
    return columns


def _lines(table, requested, count):
    positions = [i for i, name in enumerate(table.names) if name in _PLACE]
    columns = _project(table.names, requested)
    if not columns or len(positions) != 1 or len(table.rows) < count:
        raise ValueError("I couldn't verify the ranking or all of the requested fields.")
    lines = []
    for i, row in enumerate(table.rows[:count], 1):
        if not re.fullmatch(rf"(?:#|p)?{i}(?:st|nd|rd|th|[.)])?", norm(row[positions[0]])):
            raise ValueError("The top rows aren't in consecutive ranked order.")
        values = [row[j] for j in columns]
        if any(not re.fullmatch(r"[\w][\w '’.,/()+&–-]{0,139}", text) for text in values):
            raise ValueError("A requested field is empty or isn't a plain label.")
        lines.append(" — ".join(values))
    if len(set(lines)) != len(lines):
        raise ValueError("The requested ranked entries are ambiguous.")
    return "\n".join(lines)


async def ranked(tab, goal):
    """Extract requested fields only from the current visible ranked table, with a second read."""
    goal = norm(goal)
    count = _count(goal)
    fields = _requested(goal)
    if not count or not fields or len(fields) > 5 or _BAD.search(goal):
        raise ValueError("I couldn't identify the number of rows and the fields to extract.")
    table = await _table(tab, lambda t: any(h in _PLACE for h in t.names) and _project(t.names, fields),
                         limit=count)
    lines = _lines(table, fields, count)
    current = await _read(table.locator, limit=count)
    if (not current or current.identity != table.identity or current.names != table.names
            or _lines(current, fields, count) != lines):
        raise ValueError("The ranked rows changed before I could verify them.")
    tab.check()
    return lines
