"""Read-only statistics over complete, ordered, labelled numeric sequences."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

_ROW = re.compile(r"([^\W_][\w &.'’()/+-]{0,59}):\s*(.+)")
_VALUE = re.compile(r"([£€$₹]?)([+-]?(?:\d{1,12}(?:\.\d{1,6})?|\.\d{1,6}))\s*([a-zA-Z°%]{0,15})")
_UNITS = re.compile(r"\b(?:(?:units?|measurements?|readings?|values?)\s*:|(?:are|is)(?: measured)?(?: in)?|in)"
                    r"\s+([a-zA-Z°%]{1,15})(?=[.,)]|$)", re.I)
_UNIT = re.compile(r"(?:[kcmµ]?m|[kcm]?g|[kcm]?l|[kmg]?w(?:h)?|k?pa|mph|kmh|ft|yd|in|h|ms|s|hz|"
                   r"°[cf]|%|[a-z]*met(?:er|re)s?|[a-z]*grams?|[a-z]*lit(?:er|re)s?|"
                   r"feet|inches|miles?|yards?|pounds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
                   r"points?|units?|degrees?|percent|dollars?|euros?|cents?|[a-z]*watts?)", re.I)
_UP = r"(?:ascents?|climbs?|(?:upward|positive) (?:steps?|changes?|differences?|deltas?|moves?)|increases?|rises?|gains?)"
_DOWN = r"(?:descents?|declines?|drops?|falls?|(?:downward|negative) (?:steps?|changes?|differences?|deltas?|moves?)|decreases?|loss(?:es)?)"
_IGNORE = re.compile(rf"\b(?:ignor(?:e|ing)|excluding|exclude|without|skip(?:ping)?|do not count)\s+"
                     rf"(?:(?:all|any|the) )?({_DOWN}|{_UP})\b")
_UNSUPPORTED = re.compile(
    r"\b(?:ignore|ignoring|exclude|excluding|except|without|skip|unless|break even|adjust|filter|"
    r"before|after|convert|round(?:ed|ing)?|threshold|weighted|standard deviation|variance|"
    r"forecast|predict|trend|correlation|interpolate|per|moving average|rolling|annualized|"
    r"write|save|paste|copy|edit|replace|create|delete|rename|send|submit|fill|plot|chart|"
    r"format|draft|translate|explain why|recommend|ordered by|at least|at most|top \d+|"
    r"how many|number of|fewest|count|first \d+|last \d+|signed sum|best fit)\b|[<>]")
_SMALLER = re.compile(r"\b(?:lower|lowest|minimum|least|less|smaller|smallest|easier|fewest|shorter|cheaper)\b")
_LARGER = re.compile(r"\b(?:higher|highest|maximum|most|more|larger|largest|greater|greatest|biggest|longer)\b")
_RANK = re.compile(r"\b(?:rank|sort|order (?:the|them|by))\b")
_NAMES = {
    "up": "total gain", "down": "total loss", "net": "net change", "movement": "total absolute change",
    "peak": "maximum", "low": "minimum", "span": "range", "sum": "sum", "mean": "mean",
    "median": "median", "rise": "largest single rise", "fall": "largest single drop",
    "pct": "percentage change", "ratio": "ratio",
}


@dataclass(frozen=True)
class _Row:
    name: str
    values: tuple[Decimal, ...]


def _read(text):
    rows, units, symbols, header = [], set(), set(), []
    for raw in text.replace("−", "-").splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        match = _ROW.fullmatch(line.removesuffix("."))
        if not match or not re.search(r"\d", match[2]):
            if rows or len(header) >= 4 or len(line) > 200 or re.search(r"[\d\[\]<>]", line):
                return None
            header.append(line)
            for unit in _UNITS.findall(line):
                if _UNIT.fullmatch(unit):
                    units.add(unit)
            continue
        name, data = match.groups()
        if label := re.fullmatch(r"(.+?)\s*\(([^()]+)\)", name):
            if not _UNIT.fullmatch(label[2]):
                return None
            units.add(label[2])
            name = label[1]
        if not any(c.isalpha() for c in name) or any(r.name.casefold() == name.casefold() for r in rows):
            return None
        if not 2 <= data.count(",") + 1 <= 128 or re.search(r",\d{3}(?:,|$)", data):
            return None  # e.g. 1,200 can mean one thousand two hundred
        values = []
        for cell in data.split(","):
            value = _VALUE.fullmatch(cell.strip())
            if not value or (value[3] and (value[1] or not _UNIT.fullmatch(value[3]))):
                return None
            symbols.add((value[1], value[3]))
            values.append(Decimal(value[2]))
        rows.append(_Row(name, tuple(values)))
    if (not 1 <= len(rows) <= 12 or len(symbols) != 1 or _UNSUPPORTED.search(" ".join(header).casefold())
            or re.search(r"\b(?:missing|omitted|estimated|reverse|unordered|incomplete|adjusted|not recorded)\b",
                         " ".join(header), re.I)):
        return None
    prefix, suffix = symbols.pop()
    if suffix:
        units.add(suffix)
    if len(units) > 1 or (prefix and units):
        return None
    return rows, prefix, next(iter(units), "")


def _measures(goal):
    """Choose the user's requested quantities, never the order of the readings."""
    keys = []
    relative = r"(?<!\w)(?:percentage|percent|%) (?:changes?|increases?|decreases?|growth)\b"
    net = r"\b(?:net|overall|first[- ]to[- ]last|start[- ]to[- ]end) (?:changes?|gains?|loss(?:es)?|differences?)\b"
    if re.search(relative, goal):
        keys.append("pct")
        goal = re.sub(relative, "", goal)
    if re.search(net, goal):
        keys.append("net")
        goal = re.sub(net, "", goal)
    if re.search(r"\b(?:absolute changes?|total movement|total variation)\b", goal):
        keys.append("movement")
    for word, total, single in ((_UP, "up", "rise"), (_DOWN, "down", "fall")):
        one = rf"\b(?:largest|greatest|biggest|steepest) (?:single[- ](?:step )?|individual ){word}\b"
        if re.search(one, goal):
            keys.append(single)
            goal = re.sub(one, "", goal)
        if re.search(rf"\b{word}\b", goal):
            keys.append(total)
    if keys:
        if re.search(r"\b(?:average|mean|median|range|sum of (?:all )?(?:readings|values))s?\b", goal):
            return None
        return keys
    for key, pattern in (("mean", "means?|averages?"), ("median", "medians?"), ("span", "ranges?|spreads?"),
                         ("sum", "sums?|totals?"), ("peak", "peaks?|maximum|maxima|max"), ("low", "minimum|minima|min")):
        if re.search(rf"\b(?:{pattern})\b", goal):
            keys.append(key)
    if not keys and re.search(r"\b(?:highest|largest|greatest|best)\b", goal):
        keys.append("peak")
    if ("peak" in keys or not keys) and re.search(r"\b(?:lowest|smallest|worst)\b", goal):
        keys.append("low")
    return keys


def _stats(values):
    delta = [b - a for a, b in zip(values, values[1:], strict=False)]
    gain = sum(x for x in delta if x > 0)
    loss = -sum(x for x in delta if x < 0)
    net = values[-1] - values[0]
    ordered = sorted(values)
    n = len(values)
    return {"up": gain, "down": loss, "net": net, "movement": sum(map(abs, delta)),
            "rise": max(0, *delta), "fall": -min(0, *delta),
            "sum": sum(values), "mean": sum(values) / n, "low": ordered[0], "peak": ordered[-1],
            "span": ordered[-1] - ordered[0], "median": (ordered[(n - 1) // 2] + ordered[n // 2]) / 2,
            "pct": net * 100 / values[0] if values[0] > 0 else None}


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _checked(row):
    results = _stats(tuple(map(Fraction, row.values)))
    check = _stats(row.values)
    if (results["up"] - results["down"] != results["net"]
            or results["up"] + results["down"] != results["movement"]
            or any(_decimal(value) != check[key] for key, value in results.items() if value is not None)):
        return None
    return results


def _display(value):
    number = _decimal(value)
    if number == number.quantize(Decimal(".000001")):
        return format(number, "f").rstrip("0").rstrip(".") if number % 1 else str(int(number))
    return f"{value.numerator}/{value.denominator} (≈{number:.4f})"


def _answer(goal, rows, prefix, unit, keys):
    results = [_checked(row) for row in rows]
    if not all(results) or any(stats[key] is None for key in keys for stats in results):
        return None
    metrics = [(key, _NAMES[key], [stats[key] for stats in results]) for key in keys]
    ratio = re.search(r"\bratios?\b", goal)
    if ratio:
        if len(keys) == 2 and set(keys) == {"up", "down"}:
            if re.search(_DOWN, goal).start() < re.search(_UP, goal).start():
                metrics.reverse()
            (_, name, nums), (_, other, dens) = metrics
            if any(not d for d in dens):
                return None
            metrics.append(("ratio", f"{name} / {other}", [x / y for x, y in zip(nums, dens, strict=True)]))
        elif len(keys) != 1 or len(rows) != 2:
            return None
    lower, higher = bool(_SMALLER.search(goal)), bool(_LARGER.search(goal))
    lines = []
    for key, name, values in metrics:
        def show(value, key=key):
            if key == "ratio":
                return _display(value)
            if key == "pct":
                return _display(value) + "%"
            return prefix + _display(value) + (f" {unit}" if unit else "")

        low, high = min(values), max(values)
        gap = high - low
        if len(rows) > 1 and (not ratio or len(metrics) == 1 or key == "ratio"):
            if not gap:
                lines.append(f"All {len(rows)} series tie on {name} at {show(low)}.")
            else:
                smallest = " and ".join(r.name for r, n in zip(rows, values, strict=True) if n == low)
                largest = " and ".join(r.name for r, n in zip(rows, values, strict=True) if n == high)
                gap_text = show(gap) if key != "pct" else _display(gap) + " percentage points"
                if len(rows) == 2 and lower and not higher:
                    if "easier" in goal:
                        lines.append(f"{smallest} is easier, with {gap_text} less {name} than {largest}.")
                    else:
                        lines.append(f"{smallest} has the lower {name} by {gap_text}.")
                elif len(rows) == 2 and higher and not lower:
                    lines.append(f"{largest} has the higher {name} by {gap_text}.")
                else:
                    lines.append(f"For {name}, {largest} ranks highest and {smallest} lowest. The gap is {gap_text}.")
        if ratio and len(metrics) == 1:
            i, j = 0, 1
            positions = [re.search(rf"(?<!\w){re.escape(row.name.casefold())}(?!\w)", goal) for row in rows]
            if all(positions) and positions[1].start() < positions[0].start():
                i, j = 1, 0
            if not values[j]:
                return None
            lines.append(f"{rows[i].name} / {rows[j].name} = {_display(values[i] / values[j])}.")
        pairs = list(zip(rows, values, strict=True))
        if _RANK.search(goal):
            pairs.sort(key=lambda p: p[1], reverse=not lower)
        for row, value in pairs:
            calculation = ""
            if key in {"up", "down"} and len(row.values) <= 16:
                sign = 1 if key == "up" else -1
                steps = [sign * (b - a) for a, b in zip(row.values, row.values[1:], strict=False)]
                calculation = " + ".join(_display(Fraction(x)) for x in steps if x > 0)
                if calculation:
                    calculation += " = "
            signed = f" (signed change {show(-value)})" if key == "down" and "negative" in goal else ""
            lines.append(f"{row.name} · {name} {calculation}{show(value)}{signed}.")
    return "\n".join(lines)


def compare(goal: str, text: str) -> str | None:
    """Return a checked answer, or defer when any unit, constraint or calculation is uncertain."""
    if len(text) > 12000 or len(goal) > 900:
        return None
    goal = " ".join(goal.casefold().split())
    goal = re.sub(r"\b(?:do not|don['’]t) (?:edit|change|save|modify|write)\b", "", goal)
    goal = re.sub(r"\b(positive|negative|upward|downward) and (positive|negative|upward|downward) "
                  r"(changes?|differences?|steps?|deltas?)\b", r"\1 \3 and \2 \3", goal)
    ignored = _IGNORE.findall(goal)
    goal = _IGNORE.sub("", goal)
    if (_UNSUPPORTED.search(goal) or not (keys := _measures(goal)) or len(keys) > 4
            or not re.search(r"\b(?:compare|calculate|find|identify|tell|which|what|work out|compute|"
                             r"determine|give|report|how|rank|show|measure|sum)\b", goal)):
        return None
    if any(("up" if re.fullmatch(_UP, word) else "down") in keys for word in ignored):
        return None
    if not (parsed := _read(text)):
        return None
    rows, prefix, unit = parsed
    if ((len(rows) == 1 and re.search(r"\b(?:compare|difference between|which|two|both)\b", goal))
            or (len(rows) != 2 and re.search(r"\b(?:two|both|pair)\b", goal))
            or (unit == "%" and "pct" in keys)):
        return None
    with localcontext() as context:
        context.prec = 64
        return _answer(goal, rows, prefix, unit, keys)
