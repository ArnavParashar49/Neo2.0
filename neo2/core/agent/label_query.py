"""Conservative comparisons on visible, structured control labels.

No page access. Infer a column only from peers of the same role with a common
format. Unsupported units, partial constraints and ties go back to the planner.
"""
from __future__ import annotations

import operator
import re
from decimal import Decimal

_PARTS = re.compile(r"\s*[·|•]\s*|\s+[—–-]\s+")
_OF = r"(?:(?:the|a|an)\s+)?"
_STATUS = re.compile(_OF + r"(?:[\w-]+\s+){0,2}(?:marked|labelled|labeled|tagged|with status)\s+(.+)", re.I)
_RANK = re.compile(_OF + r"(earliest|lowest|cheapest|smallest|shortest|latest|highest|largest|longest)"
                   r"(?:\s+([a-z-]+(?:\s+[a-z-]+)?))?"
                   r"(?:\s+(before|after|below|above|under|over|at most|at least)\s+(.+))?", re.I)
_DIRECTIONS = {"before": "lt", "after": "gt", "above": "gt", "below": "lt", "under": "lt",
               "over": "gt", "at most": "le", "at least": "ge"}
_GENERIC = {"time", "price", "option", "number", "value", "amount", "slot", "item", "duration", "cost"}
_LOW = {"earliest", "lowest", "cheapest", "smallest", "shortest"}


def _measure(text):
    if m := re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)(?:\s*(am|pm))?", text, re.I):
        h = int(m[1])
        if m[3]:
            if not 1 <= h <= 12:
                return None
            h = h % 12 + (12 if m[3].lower() == "pm" else 0)
        return ("clock12" if m[3] else "clock24"), h * 60 + int(m[2])
    if m := re.fullmatch(r"([$€£¥]?)\s*(\d{1,9}(?:\.\d{1,5})?)\s*([a-zA-Z%]{0,6})", text):
        return m[1] + m[3], Decimal(m[2])
    return None


def _rank(query, rows):
    direction, words, op, bound = query.groups()
    # Exactly one comparable measurement per row, in the same column and units.
    measured = []
    for element, parts in rows:
        values = [(i, measurement) for i, s in enumerate(parts) if (measurement := _measure(s))]
        if len(values) == 1:
            col, (unit, value) = values[0]
            measured.append((element, parts, col, unit, value))
        elif values:
            return None
    if len(measured) < 2 or len({(e.role, col, unit, len(parts)) for e, parts, col, unit, _ in measured}) != 1:
        return None
    unit = measured[0][3]
    if direction in {"earliest", "latest"} and not unit.startswith("clock"):
        return None
    if bound:
        threshold = _measure(bound)
        if not threshold or threshold[0] != unit:
            return None
        comparison = getattr(operator, _DIRECTIONS[op])
        measured = [row for row in measured if comparison(row[-1], threshold[1])]
    modifiers = [word for word in (words or "").split() if word not in _GENERIC]
    if modifiers:
        measured = [row for row in measured if " ".join(modifiers) in row[1]]
    if not measured:
        return None
    best = (min if direction in _LOW else max)(row[-1] for row in measured)
    winners = [e for e, _, _, _, value in measured if value == best]
    return winners[0] if len(winners) == 1 else None


def resolve(phrase, controls):
    phrase = phrase.strip().casefold()
    if re.search(r"\b(?:not|except|without|or|and|unless|ignore|never|other|avoid)\b", phrase):
        return None
    rows = [(e, _PARTS.split((e.title or e.value).strip().casefold())) for e in controls
            if e.role in {"AXButton", "AXRadioButton", "AXMenuItem", "AXTab"} and (e.title or e.value)]
    if m := _STATUS.fullmatch(phrase):
        status = m[1].strip('"“”')
        matches = [e for e, parts in rows if len(parts) > 1 and status in parts]
        if len(matches) == 1 and matches[0].enabled:
            return matches[0]
    if m := _RANK.fullmatch(phrase):
        result = _rank(m, [(e, parts) for e, parts in rows if e.enabled])
        if result and (result.role != "AXRadioButton" or result.value == "0"):
            return result
    return None


def convert(text):
    """Convert one quantity at one explicit rate. Only exact integer results.

    Names for units come from the request itself. The source must cancel one
    side of the rate and the other side must be the requested unit.
    """
    goal = re.fullmatch(r"(?:set|adjust|calculate|find|enter)\s+(?:the\s+)?(?:number of\s+)?"
                        r"([a-z]+)(?:\s+(?:count|quantity|needed))?\s+(?:for|from|given|using)\s+"
                        r"([1-9]\d{0,5})\s+([a-z]+)(?:,\s*|\s+(?:at|with|using)\s+)"
                        r"([1-9]\d{0,5})\s+([a-z]+)(?:\s+per\s+|\s*/\s*)([a-z]+)", text.casefold())
    if not goal:
        return None
    dest, number, source, factor, numerator, denominator = goal.groups()

    def same(a, b):
        return a == b or (min(len(a), len(b)) >= 3 and (a + "s" == b or b + "s" == a))

    if same(source, dest) or same(numerator, denominator):
        return None
    if same(source, numerator) and same(dest, denominator):
        count, remainder = divmod(int(number), int(factor))
        return count if not remainder else None
    if same(source, denominator) and same(dest, numerator):
        return int(number) * int(factor)
    return None
