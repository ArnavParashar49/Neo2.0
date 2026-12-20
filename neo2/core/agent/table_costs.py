"""Read-only comparisons of complete, labelled price tables. No tool or provider access."""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from neo2.core.agent.ui_intent import _operand

_WEEK = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY = "(" + "|".join(_WEEK) + ")"
_PRICE = re.compile(r"([$£€₹¥])\s*(\d{1,9}(?:,\d{3})*(?:\.\d{1,2})?)$")
_SPLIT = re.compile(r"(?:\s*\|\s*| *\t[ \t]*| {2,})")
_PER = re.compile(r"(?:unit (?:cost|price|rate)|price per unit|each|(?:cost|price|rate) each|"
                  r"(?:(?:price|cost|rate) )?(?:each|per) (\w+)|(\w+) price)")
_FIXED = re.compile(r"(?:(?:flat|fixed|one[- ]time) )?(?:delivery|shipping|handling|postage|freight|setup|"
                    r"service|fixed)(?: fee| cost| charge)?(?: per (?:order|shipment|booking))?")
_ARRIVAL = re.compile(r"(?:arrives?|arrival|delivery|deliver by|completion|available)(?: day| date)?")
_LABEL = re.compile(r"(?:name|supplier|company|provider|shop|store|option|product|item|plan|vendor|seller|carrier|offer)")
_LIMIT = re.compile(r"\b(no later than|by|after|before|through|on or before)\s+(?:this |next )?" + _DAY + r"\b")
_SKIP = re.compile(r"\b(?:discount|coupon|surcharge|minimum|maximum|excluding|waive[ds]?|"
                   r"extra|unless|instead|ignore|refund|unavailable|up to|tax not included|per cent)\b|%")
_QUANTITY = re.compile(r"\b(?:for|buy|buying|need|order|ordering|purchase|purchasing|of)\s+([\w-]+)\s+(\w+)\b")


def _table(body):
    lines = body.splitlines()
    tables = []
    for start, line in enumerate(lines):
        headers = _SPLIT.split(line.strip(" |").casefold())
        if not 2 <= len(headers) <= 5 or len(set(headers)) != len(headers):
            continue
        if not any(_PER.fullmatch(col) for col in headers):
            continue
        data = []
        for line in lines[start + 1:]:
            if not line.strip():
                break
            if re.fullmatch(r"[ :|\t-]+", line):
                continue
            row = _SPLIT.split(line.strip(" |"))
            if len(row) != len(headers):
                return None
            data.append(row)
        if len(data) >= 2:
            tables.append((headers, data))
    if len(tables) != 1:
        return None
    headers, rows = tables[0]
    # Reject any other prices. Never silently omit an offer or a qualifier.
    if sum(body.count(c) for c in "$£€₹¥") != sum(cell[:1] in "$£€₹¥" for row in rows for cell in row):
        return None
    return headers, rows


def _format(amount):
    return str(int(amount)) if amount == int(amount) else f"{amount:.2f}"


def compare(goal: str, body: str, *, today: date | None = None) -> str:
    """Calculate extended prices and one-time fees only for fully recognized tables.

    Weekday-only deadlines use the upcoming seven days, including today.
    A missing value or unknown column invalidates the entire calculation.
    """
    goal = " ".join(goal.casefold().split())
    if (not re.search(r"\b(?:cheapest|least expensive|lowest (?:cost|price|total)|most affordable)\b", goal)
            or _SKIP.search(goal + "\n" + body.casefold())
            or re.search(r"\b(?:without|not|except|only|exclude (?:shipping|fees)|currency conversion)\b", goal)
            or re.search(r"\[(?:More text|Remaining text)", body)):
        return ""
    quantities = [(int(n), unit) for raw, unit in _QUANTITY.findall(goal) if (n := _operand(raw))]
    if len(quantities) != 1 or quantities[0][0] < 1:
        return ""
    count, unit = quantities[0]
    limits = _LIMIT.findall(goal)
    if len(limits) > 1 or (limits and limits[0][0] == "after" and not re.search(
            r"\b(?:rule out|exclude|reject|skip|discard|avoid|eliminate|disqualify)\b", goal)):
        return ""
    start = (today or date.today()).weekday()
    if limits:
        relation, day = limits[0]
        deadline = (_WEEK.index(day) - start) % 7 - int(relation == "before")
    table = _table(body)
    if not table:
        return ""
    headers, rows = table
    cols = {}
    fixed = []
    for i, col in enumerate(headers):
        if _LABEL.fullmatch(col):
            key = "name"
        elif match := _PER.fullmatch(col):
            singular = match[1] or match[2]
            if singular and singular != "unit" and unit not in {singular, singular + "s", singular + "es"}:
                return ""
            key = "per"
        elif _ARRIVAL.fullmatch(col) and all(row[i].casefold() in _WEEK for row in rows):
            key = "day"
        elif _FIXED.fullmatch(col):
            fixed.append(i)
            continue
        else:
            return ""
        if key in cols:
            return ""
        cols[key] = i
    if not {"name", "per"} <= cols.keys() or (limits and "day" not in cols):
        return ""
    if re.search(r"\b(?:shipping|freight|delivery fee|postage)\b", goal) and not fixed:
        return ""
    costs, names, currency = [], set(), set()
    for row in rows:
        name = row[cols["name"]]
        if not re.fullmatch(r"[\w][\w .&’'()-]{0,63}", name) or name.casefold() in names:
            return ""
        names.add(name.casefold())
        total = Decimal(0)
        for col in [cols["per"], *fixed]:
            if not (amount := _PRICE.fullmatch(row[col])):
                return ""
            currency.add(amount[1])
            total += Decimal(amount[2].replace(",", "")) * (count if col == cols["per"] else 1)
        day = row[cols["day"]].casefold() if "day" in cols else ""
        if not limits or (_WEEK.index(day) - start) % 7 <= deadline:
            costs.append((total, name, day))
    if len(currency) != 1 or len(costs) < 2:
        return ""
    costs.sort()
    (best, winner, weekday), (second, other, _) = costs[:2]
    if best == second or (len(costs) > 2 and second == costs[2][0]):
        return ""
    symbol = currency.pop()
    when = f", arriving {weekday.title()}" if weekday else ""
    return (f"{winner} is cheapest at {symbol}{_format(best)} for {count} {unit}{when}. "
            f"That saves {symbol}{_format(second - best)} over {other} at {symbol}{_format(second)}.")
