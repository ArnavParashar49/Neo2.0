"""Compare changes using a chart's visible range controls and rendered data table."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from decimal import Decimal
from time import monotonic


@dataclass(frozen=True)
class Comparison:
    names: tuple[str, ...]
    start: int
    end: int
    only: bool


_RANGE = re.compile(r"\b(?:from\s+|between\s+)?(\d{4})\s*(?:to|through|and|[-–—])\s*(\d{4})\b", re.I)
_ENTITIES = re.compile(
    r"\b(?:show|display|plot|select|include|filter to|compare)\s+(?:(just|only)\s+)?"
    r"([^:;!?/]{3,180}?)\s*[,.:;]?$", re.I)
_TABLE = re.compile(r"^(?:show |view |switch to )?(?:data )?table(?: view)?$", re.I)


def _parse(goal):
    if (not re.search(r"\btable\b", goal, re.I)
            or not re.search(r"\b(?:gain(?:s|ed)?|increas(?:e[ds]?|es)|grew|growth|change[ds]?)\b", goal, re.I)
            or re.search(r"\b(?:percent(?:age)?|relative|decrease|except|without|not|never)\b|%", goal, re.I)
            or len(re.findall(r"\b\d{4}\b", goal)) != 2 or not (period := _RANGE.search(goal))):
        return None
    start, end = map(int, period.groups())
    items = _ENTITIES.search(goal[:period.start()].rstrip())
    if not items:
        items = _ENTITIES.search(re.split(r"[.;!?]", goal[period.end():], maxsplit=1)[0].strip())
    if not items or start >= end:
        return None
    names = tuple(s.strip(" \t'\"“”") for s in re.split(
        r"\s*,\s*(?:and\s+)?|\s+(?:and|versus|vs\.?|&)\s+", items[2], flags=re.I))
    if (not 2 <= len(names) <= 8 or len(set(s.casefold() for s in names)) != len(names)
            or not all(re.fullmatch(r"[\w][\w .’'()-]{0,54}", s) for s in names)):
        return None
    return Comparison(names, start, end, bool(items[1]))


def matches(goal):
    return _parse(goal) is not None


async def _until(read, reason, seconds=1.5):
    deadline = monotonic() + seconds
    while True:
        result = await read()
        if result:
            return result
        if monotonic() >= deadline:
            raise ValueError(reason)
        await asyncio.sleep(.05)


async def _scope(page):
    sliders = page.get_by_role("slider")
    for role in ("figure", "main", "region"):
        root = page.get_by_role(role)
        if await root.count() > 1:
            root = root.filter(has=sliders)
        if await root.count() != 1 or await root.get_by_role("slider").count() != 2:
            continue
        for mode in ("tab", "button"):
            table = root.get_by_role(mode, name=_TABLE)
            if await table.count() == 1 and await root.get_by_role("checkbox").count():
                return root, table


def _named(root, name, **kwargs):
    return root.get_by_role("checkbox", name=re.compile("^" + re.escape(name) + "$", re.I), **kwargs)


async def _verified_selection(root, request):
    count = 0
    for name in request.names:
        n = await _named(root, name, checked=True).count()
        if not n:
            return False
        # A selected item may also be listed in the full catalog.
        count += n
    return not request.only or await root.get_by_role("checkbox", checked=True).count() == count


async def _select(tab, root, request):
    for name in request.names:
        if not await _named(root, name).count():
            raise ValueError(f"I couldn't identify {name} among the available choices.")
    if await _verified_selection(root, request):
        return
    if request.only:
        selected = root.get_by_role("checkbox", checked=True)
        clear = root.get_by_role("button", name=re.compile(r"^(?:clear(?: selection)?|deselect all)$", re.I))
        if await selected.count():
            if await clear.count() != 1 or not await clear.evaluate(
                    "el => !el.closest('form') && !!el.closest('figure,[role=figure],[role=group]')"):
                raise ValueError("I couldn't isolate the chart selection controls.")
            await tab.click(clear)

            async def cleared():
                return not await selected.count()

            await _until(cleared, "I couldn't confirm that the earlier selections cleared.")
    for name in request.names:
        if await _named(root, name, checked=True).count():
            continue
        box = _named(root, name)
        if await box.count() != 1:
            raise ValueError(f"I couldn't identify one checkbox for {name}.")
        label = box.locator("xpath=ancestor::label[1]")
        if await label.is_visible():
            await tab.click(label)
        else:
            await tab.press(box, "Space")
        await _until(_named(root, name, checked=True).count, f"I couldn't verify the selection for {name}.")
    if not await _verified_selection(root, request):
        raise ValueError("I couldn't confirm the requested selection.")


_HANDLES = """els => els.map(el => {
  const box = el.getBoundingClientRect();
  return [el.getAttribute('aria-valuetext'), el.getAttribute('aria-label'),
          el.getAttribute('aria-valuenow') || el.value,
          box.left + box.width / 2, box.top + box.height / 2];
})"""


async def _handles(sliders):
    handles = []
    for text, label, value, x, y in await sliders.evaluate_all(_HANDLES):
        for source in (text, label, value):
            dates = re.findall(r"\b\d{4}\b", source or "")
            if len(dates) == 1:
                handles.append((int(dates[0]), x, y))
                break
    if len(handles) != 2 or handles[0][0] > handles[1][0]:
        raise ValueError("I couldn't read two ordered years from the range controls.")
    return handles


async def _set_range(tab, sliders, request, *, restore=False):
    await sliders.first.scroll_into_view_if_needed()
    handles = await _handles(sliders)
    targets = request.start, request.end
    # Changing views can collapse an interval to the last point. Separate
    # overlapping handles by keyboard, then recalibrate against the new scale.
    if restore:
        for i, key in ((0, "Home"), (1, "End")):
            if (handles[i][0] > targets[i] if i == 0 else handles[i][0] < targets[i]):
                await tab.press(sliders.nth(i), key)

                async def expanded(i=i, previous=handles[i][0]):
                    new = await _handles(sliders)
                    return new if new[i][0] != previous else None

                handles = await _until(expanded, "The table didn't restore its date range.")
    if not handles[0][0] <= request.start < request.end <= handles[1][0]:
        raise ValueError("The requested interval falls outside the displayed range.")
    # Use observed thumb geometry. Non-uniform or sparse years can make a
    # linear estimate imprecise, so read back after every move and correct.
    for i, target in enumerate(targets):
        for step in range(9):
            year, x, y = handles[i]
            if year == target:
                break
            other, ox, _ = handles[1 - i]
            if step < 3 and abs(ox - x) > 8 and abs(target - year) > 3:
                tx = x + (ox - x) * (target - year) / (other - year)
                await tab.drag(x, y, tx, y)
            elif abs(target - year) <= 8:
                await tab.press(sliders.nth(i), "ArrowRight" if target > year else "ArrowLeft")
            else:
                raise ValueError(f"I couldn't reach {target} with the chart slider.")

            async def moved(i=i, other=other, year=year):
                new = await _handles(sliders)
                if new[1 - i][0] != other:
                    raise ValueError("Moving one range control changed the other endpoint.")
                return new if new[i][0] != year else None

            handles = await _until(moved, f"The chart didn't move toward {target}.")
    if tuple(h[0] for h in handles) != targets:
        raise ValueError("I couldn't verify the requested years on the chart.")


_SELECTED = re.compile(
    r"^(?:my |current |show )?(?:selection|selected)(?: [a-z]+){0,4}(?:\s*\(\d+\))?$", re.I)


async def _filter_selection(tab, root):
    """Prefer a visible selection filter if the table exposes one."""
    selects = root.locator("select:visible")
    options = []
    for i in range(min(8, await selects.count())):
        select = selects.nth(i)
        option = select.get_by_role("option", name=_SELECTED, include_hidden=True)
        if await option.count() == 1 and not await option.is_disabled():
            value = await option.get_attribute("value")
            if value:
                options.append((select, value))
    if len(options) == 1:
        await tab.select(*options[0])
        return
    button = root.get_by_role("button", name=re.compile(r"^filter(?: by)?\b", re.I))
    if await button.count() != 1 or await button.get_attribute("aria-haspopup") not in ("menu", "listbox", "true"):
        return
    await tab.click(button)
    for role in ("option", "menuitem", "menuitemradio", "radio", "button"):
        selected = root.get_by_role(role, name=_SELECTED)
        if await selected.count() == 1:
            await tab.click(selected)
            return
    await tab.press(button, "Escape")


# Expand spanning headers into a rectangular grid so a second header row
# cannot shift a year's data into the wrong column. Read only rendered text.
_GRID = """table => {
  const type = 'table,[role=table],[role=grid]';
  const rows = table.querySelectorAll('tr,[role=row]');
  if (rows.length > 1500) return [];
  const grid = [];
  for (const [i, row] of rows.entries()) {
    if (!row.getClientRects().length || row.closest(type) !== table) continue;
    const cells = row.querySelectorAll('td,th,[role=cell],[role=gridcell],[role=columnheader],[role=rowheader]');
    let j = 0;
    grid[i] ??= [];
    for (const el of cells) {
      if (el.closest('tr,[role=row]') !== row || !el.getClientRects().length ||
          getComputedStyle(el).visibility !== 'visible') continue;
      while (grid[i][j] != null) j++;
      const h = Number(el.getAttribute('aria-rowspan') || el.rowSpan || 1);
      const w = Number(el.getAttribute('aria-colspan') || el.colSpan || 1);
      if (!(h >= 1 && h <= 10 && w >= 1 && j+w <= 50)) return [];
      const text = el.innerText.trim();
      if (text.length > 500) return [];
      for (let k = i; k < i+h; k++) {
        grid[k] ??= [];
        for (let l = j; l < j+w; l++) grid[k][l] = text;
      }
      j += w;
    }
  }
  return grid.filter(row => row.length).map(row => Array.from(row, text => text ?? ''));
}"""


def _number(text):
    value = re.fullmatch(r"([+-]?\s*(?:\d{1,3}(?:,\d{3})+|\d{1,18})(?:\.\d{1,12})?)\s*([a-zA-Z]{0,20})",
                         text.strip().replace("−", "-"))
    if not value:
        raise ValueError("A data cell didn't contain one unambiguous value.")
    return Decimal(re.sub(r"[,\s]", "", value[1])), value[2]


def _compare(rows, request, goal):
    headers = set()
    for row in rows:
        dates = [re.findall(r"\b\d{4}\b", label) for label in row]
        start, end = [str(request.start)], [str(request.end)]
        if dates.count(start) == dates.count(end) == 1:
            change = [i for i, label in enumerate(row)
                      if re.fullmatch(r"absolute\s+change", label.strip(), re.I)]
            headers.add((dates.index(start), dates.index(end), change[0] if len(change) == 1 else None))
    if len(headers) != 1:
        return None
    a, b, change = headers.pop()
    results = []
    units = set()
    for name in request.names:
        data = {tuple(row) for row in rows if len(row) > max(a, b)
                and name.casefold() in (s.strip().casefold() for s in row[:min(a, b)])}
        if not data:
            return None
        if len(data) != 1:
            raise ValueError(f"The table has conflicting rows for {name}.")
        row = data.pop()
        first, u = _number(row[a])
        last, v = _number(row[b])
        units.update((u, v))
        gain = last - first
        if change is not None and change < len(row) and row[change].strip():
            displayed, unit = _number(row[change])
            units.add(unit)
            # Endpoints may have been rounded separately from the reported gain.
            tolerance = sum(Decimal(1).scaleb(x.as_tuple().exponent) / 2 for x in (first, last, displayed))
            if abs(displayed - gain) > tolerance:
                raise ValueError("The table's reported change disagrees with its endpoints.")
            gain = displayed
        results.append((name, first, last, gain))
    units.discard("")
    if len(units) > 1:
        raise ValueError("The data table mixes different units.")
    requested_unit = re.search(r"\bhow (?:many|much)\s+([A-Za-z]{1,20})\s+(?:each|they)\b", goal, re.I)
    unit = units.pop() if units else (requested_unit[1] if requested_unit else "")
    suffix = f" {unit}" if unit else ""
    values = [f"{name} went from {first:f} to {last:f} ({gain:+f}{suffix})"
              for name, first, last, gain in results]
    top = max(r[-1] for r in results)
    winners = [r[0] for r in results if r[-1] == top]
    verdict = (" and ".join(winners) + " tied for the largest change." if len(winners) > 1
               else f"{winners[0]} gained more." if top > 0 and len(results) == 2
               else f"{winners[0]} had the largest signed change.")
    return f"From {request.start} to {request.end}, " + ", ".join(values) + ". " + verdict


def _text_rows(text, request):
    """Handle a visual grid rendered as lines rather than table elements.

    Require adjacent date headings and two adjacent values per exact row
    label. A date slider and two numbers elsewhere aren't evidence of a row.
    """
    lines = [" ".join(line.split()) for line in re.split(r"[\t\n]", text) if line.strip()]
    dates = [str(request.start), str(request.end)]
    labels = {name.casefold() for name in request.names}
    headers = [i for i in range(len(lines) - 1) if lines[i:i+2] in (dates, dates[::-1])]
    if not headers:
        return []
    i = headers[0]
    result = [["", *lines[i:i+2]]]
    stop = headers[1] if len(headers) > 1 else len(lines)
    for j in range(i + 2, stop - 2):
        if lines[j].casefold() in labels:
            try:
                _number(lines[j + 1])
                _number(lines[j + 2])
            except ValueError:
                continue
            result.append(lines[j:j+3])
    return result


async def perform(tab, goal):
    request = _parse(goal)
    if not request:
        raise ValueError("I couldn't identify the two years and comparison subjects.")
    tab.check()
    root, table = await _until(lambda: _scope(tab.page), "I couldn't identify a single range chart.", 5)
    await _select(tab, root, request)
    await _set_range(tab, root.get_by_role("slider"), request)
    if not await _verified_selection(root, request):
        raise ValueError("The selection changed while setting the range.")
    await tab.click(table)
    if request.only:
        await _filter_selection(tab, root)
    sliders = root.get_by_role("slider")
    if await sliders.count() == 2:
        await _set_range(tab, sliders, request, restore=True)

    async def read():
        tab.check()
        tables = root.locator('table:visible, [role="table"]:visible, [role="grid"]:visible')
        count = await tables.count()
        if count > 8:
            raise ValueError("I couldn't identify one data table.")
        answers = set()
        for i in range(count):
            answer = _compare(await tables.nth(i).evaluate(_GRID), request, goal)
            if answer:
                answers.add(answer)
        if len(answers) > 1:
            raise ValueError("The visible tables disagree about the requested range.")
        if answers:
            return answers.pop()
        return _compare(_text_rows(await root.inner_text(), request), request, goal)

    return await _until(read, "I couldn't verify the requested years and entities in one visible table.", 3)
