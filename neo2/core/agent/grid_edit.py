"""Verified arithmetic on a visible addressable spreadsheet. Never execute a supplied formula."""
from __future__ import annotations

import operator
import os
import re
import stat
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from neo2.core.agent import grounding, performance
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS
from neo2.core.agent.window_commands import _file_url, _pause
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools.computer import ax, background, gates, wait
from neo2.core.tools.computer import input as inp

_ADDRESS = re.compile(r"([A-Z]{1,2})([1-9]\d{0,4})$")
_COLUMN = r"(?:fill|populate|complete|calculate|set|enter)(?: (?:in|the|output))* column (?P<column>[a-z]{1,2})\b"
_OPS = {"times": ("*", operator.mul), "multiplied by": ("*", operator.mul), "*": ("*", operator.mul),
        "×": ("*", operator.mul), "plus": ("+", operator.add), "+": ("+", operator.add),
        "minus": ("-", operator.sub), "-": ("-", operator.sub), "divided by": ("/", operator.truediv),
        "/": ("/", operator.truediv)}
_OP = re.compile(r" (times|multiplied by|minus|plus|divided by|[×*+/-]) ")
_LABEL = r"[a-z][\w '-]{0,60}"
_THEN = r"(?:,|\.)? (?:and |then |and then )?"
_REQUEST = re.compile(
    _COLUMN
    + r"(?: (?:of|in|on) (?:this|the|my) (?:[\w'-]+ ){0,4}(?:sheet|table|spreadsheet|workbook))?"
    + r" (?:with|using) (?:a |the )?formulas? (?:for |to calculate |calculating )?"
    + rf"(?P<expression>{_LABEL} (?:times|multiplied by|plus|minus|divided by|[×*+/-]) {_LABEL}?)"
    + r"(?: (?:for each row|in each row|per row))?"
    + _THEN + r"(?:put|enter|set|show|add|write|calculate|compute|include|place|insert) (?:the )?"
    + r"(?:(?:grand|overall|column) )?(?:total|sum) (?:in(?:to)?|at|to) (?:cell )?(?P<total>[a-z]{1,2}\d+)"
    + r"(?: (?:using|with|as) (?:a |the )?(?:sum )?formula)?"
    + rf"(?:{_THEN}(?P<save>save)(?: (?:the |this )?(?:file|spreadsheet|sheet|workbook|changes|it))?)?"
)
_FORMATS = {".ods", ".fods", ".xlsx", ".numbers"}


@dataclass(frozen=True)
class Calculation:
    address: str
    expression: str
    result: Decimal


def _text(goal):
    return " ".join(goal.casefold().split()).rstrip(" .!")


def matches(goal):
    text = _text(goal)
    return bool(re.match(_COLUMN, text) and re.search(r"\bformulas?\b", text))


def number(value):
    token = value.strip() if isinstance(value, str) else ""
    if not re.fullmatch(r"[$£€]?\s*-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", token):
        return None
    n = Decimal(token.lstrip("$£€").replace(",", ""))
    return n if len(n.as_tuple().digits) <= 15 else None


def _column_no(name):
    n = 0
    for c in name:
        n = n * 26 + ord(c) - ord("A") + 1
    return n


def plan(goal, values):
    """Require two uniquely named operands, a single output column and a blank total cell."""
    request = _REQUEST.fullmatch(_text(goal))
    if not request or len(_OP.findall(request["expression"])) != 1:
        return []
    before, op, after = _OP.split(request["expression"])
    if before == after:
        return []
    output = request["column"].upper()
    dest = request["total"].upper()
    coord = _ADDRESS.fullmatch(dest)
    if not coord or coord[1] != output or values.get(dest) != "":
        return []
    end = int(coord[2])
    rows = {}
    for address, raw in values.items():
        a = _ADDRESS.fullmatch(address)
        if not a or a[1] == output or int(a[2]) >= end:
            continue
        label = " ".join(raw.casefold().split()) if isinstance(raw, str) else ""
        if label not in (before, after):
            continue
        row = rows.setdefault(int(a[2]), ([], []))
        row[int(label == after)].append(a[1])
    headers = [(idx, lhs[0], rhs[0]) for idx, (lhs, rhs) in rows.items()
               if len(lhs) == len(rhs) == 1 and lhs != rhs]
    if len(headers) != 1:
        return []
    header, left, right = headers[0]
    if not 1 <= end - header - 1 <= 40:
        return []
    steps = []
    symbol, operation = _OPS[op]
    for row in range(header + 1, end):
        out, a, b = (f"{name}{row}" for name in (output, left, right))
        x, y = number(values.get(a, "")), number(values.get(b, ""))
        if x is None or y is None or (symbol == "/" and not y) or values.get(out) != "":
            return []
        steps.append(Calculation(out, f"={a}{symbol}{b}", operation(x, y)))
    steps.append(Calculation(dest, f"=SUM({steps[0].address}:{steps[-1].address})", sum(s.result for s in steps)))
    return steps


def _stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def _active(bound, path, stamp, cancel):
    if cancel.is_set() or background.current() is not bound or not bound.valid():
        return False
    info = ax._attrs(bound.ref, ("AXDocument", "AXSheets", "AXModal"))
    return (_file_url(info.get("AXDocument")) == path and not info.get("AXSheets") and not info.get("AXModal")
            and _stamp(path) == stamp and not cancel.is_set())


def _fields(bound, cancel):
    fields = {}
    for e in ax.visible_controls(bound.ref, .85, publish=False, cancel=cancel):
        if e.role in {"AXDialog", "AXSheet", "AXWebArea"}:
            return {}
        if e.role not in {"AXTextField", "AXCell"} or not _ADDRESS.fullmatch(e.title):
            continue
        if e.title in fields or e.subrole == "AXSecureTextField":
            return {}
        fields[e.title] = e
    return fields


@pooled
def _prepare(bound, goal, *, cancel):
    info = ax._attrs(bound.ref, ("AXDocument", "AXEdited", "AXDocumentEdited", "AXCloseButton"))
    path = _file_url(info.get("AXDocument"))
    close = info.get("AXCloseButton")
    if (not path or path.suffix.lower() not in _FORMATS or policy.is_secret(path)
            or info.get("AXEdited") or info.get("AXDocumentEdited") or (close and ax._attr(close, "AXEdited"))
            or policy.write_risk(path.with_name(path.name + ".revision"))):
        return None
    stamp = _stamp(path)
    if not stamp or not _active(bound, path, stamp, cancel):
        return None
    fields = _fields(bound, cancel)
    values = {name: e.value for name, e in fields.items()}
    steps = plan(goal, values)
    if not steps or any(not fields[s.address].enabled for s in steps):
        return None
    return path, stamp, fields, steps


def _focused(bound, fields):
    el = bound.focus()
    if el is not None and not ax.secure(el):
        name = ax._attr(el, "AXTitle")
        if name in fields and ax._same(el, fields[name].ref):
            return name
    return ""


def _move(bound, path, stamp, fields, address, cancel):
    """Revalidate the exact cell after each arrow, aborting on a skipped or redirected move."""
    current = _focused(bound, fields)
    src, dest = _ADDRESS.fullmatch(current), _ADDRESS.fullmatch(address)
    if not src or not dest:
        return False
    dx = _column_no(dest[1]) - _column_no(src[1])
    dy = int(dest[2]) - int(src[2])
    if abs(dx) + abs(dy) > 45:
        return False
    for key, n in (("left" if dx < 0 else "right", abs(dx)), ("up" if dy < 0 else "down", abs(dy))):
        for _ in range(n):
            if (not _active(bound, path, stamp, cancel) or _focused(bound, fields) != current
                    or cancel.is_set()):
                return False
            inp.hotkey(key)

            def changed(last=current):
                new = _focused(bound, fields)
                return new if new != last else None

            new = wait.until_sync(changed, .3, every=.012, stop=cancel)
            moved = _ADDRESS.fullmatch(new or "")
            if not moved or cancel.is_set():
                return False
            change = (_column_no(moved[1]) - _column_no(src[1]), int(moved[2]) - int(src[2]))
            if change != {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[key]:
                return False
            current, src = new, moved
    return current == address


@pooled
def _enter(bound, path, stamp, fields, step, *, cancel):
    if not _move(bound, path, stamp, fields, step.address, cancel):
        return False
    el = fields[step.address].ref
    if (not _active(bound, path, stamp, cancel) or _focused(bound, fields) != step.address
            or ax._attr(el, "AXValue") != "" or ax._attr(el, "AXEnabled") is False or cancel.is_set()):
        return False
    inp.type_text(step.expression)

    def editing():
        focus = bound.focus()
        return (focus is not None and ax._attr(focus, "AXRole") in {"AXTextField", "AXTextArea"}
                and not ax.secure(focus) and ax._attr(focus, "AXValue") == step.expression)

    if (not wait.until_sync(editing, .4, every=.012, stop=cancel)
            or not _active(bound, path, stamp, cancel) or not editing() or cancel.is_set()):
        return False
    inp.hotkey("return")

    def committed():
        return (_focused(bound, fields) and ax._attr(el, "AXTitle") == step.address
                and number(ax._str(ax._attr(el, "AXValue"))) == step.result)
    return bool(wait.until_sync(committed, .5, every=.02, stop=cancel))


@pooled
def _save(bound, path, stamp, steps, *, cancel):
    if not _active(bound, path, stamp, cancel):
        return False
    fields = _fields(bound, cancel)
    if not _focused(bound, fields) or not all(
        s.address in fields and number(fields[s.address].value) == s.result for s in steps
    ):
        return False
    if (not _active(bound, path, stamp, cancel) or policy.write_risk(path.with_name(path.name + ".revision"))
            or cancel.is_set()):
        return False
    inp.hotkey("cmd+s")

    def saved():
        after = _stamp(path)
        return bool(after and after != stamp and _active(bound, path, after, cancel))
    return bool(wait.until_sync(saved, 1.5, every=.05, stop=cancel))


async def perform(goal, ctx, source, job, bound):
    if not matches(goal):
        return None
    words = ctx.get(USERS_WORDS)
    named = grounding.named(words) if words else None
    request = _REQUEST.fullmatch(_text(goal))
    if (not request or not named or not bound or not words or ctx.user_text != words or ctx.tainted()
            or named.app.casefold() != bound.app.casefold() or _text(named.goal) != _text(goal)
            or not {"hotkey", "type_text"}.issubset(t.name for t in source.all())
            or gates._needs_input() or background.current() is not bound
            or await gates._return_runs_or_sends(bound.pid, bound.app)):
        return _pause("I can't verify a safe sheet for that calculation.")
    started = False
    try:
        # Each worker gets its own threading.Event, set by wait.in_thread on cancellation.
        # An interrupted AX read must never resume typing or save a partially filled sheet.
        data = await wait.in_thread(_prepare, bound, goal)
        if not data:
            return _pause("I couldn't identify the column headers, blank cells and total in one visible sheet.")
        path, stamp, fields, steps = data
        await bus().tool_start("fill_formulas", {"count": len(steps)}, job=job)
        started = True
        for step in steps:
            with performance.span("input"):
                if not await wait.in_thread(_enter, bound, path, stamp, fields, step):
                    note = f"I couldn't verify {step.address}. I stopped before any further edits."
                    await bus().tool_end("fill_formulas", False, note, job=job)
                    return _pause(note)
        if request["save"] and not await wait.in_thread(_save, bound, path, stamp, steps):
            note = "The cells were calculated but I couldn't verify the save."
            await bus().tool_end("fill_formulas", False, note, job=job)
            return _pause(note)
        note = f"Verified {len(steps)} formulas. Total {steps[-1].result}." + (" Saved." if request["save"] else "")
        await bus().tool_end("fill_formulas", True, note, job=job)
        return AgentResult(note)
    except (ax.OffLimits, OSError, InvalidOperation, ValueError):
        note = "The spreadsheet changed or stopped responding. Please check the last cell."
        if started:
            await bus().tool_end("fill_formulas", False, note, job=job)
        return _pause(note)
