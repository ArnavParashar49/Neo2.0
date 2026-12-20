"""Local questions about a saved table in a pinned document. No tool calls or code evaluation."""
from __future__ import annotations

import csv
import io
import re
import zipfile
import zlib
from decimal import Decimal
from pathlib import Path

from lxml import etree as xml

from neo2.core.agent import file_actions, grounding, performance
from neo2.core.agent.grid_edit import number
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS
from neo2.core.agent.window_commands import _file_url, _pause
from neo2.core.decide._objc import pooled
from neo2.core.tools.computer import ax, background, gates, wait

_FORMATS = {".xlsx", ".csv", ".tsv", ".ods", ".fods"}
_LIMIT = 4 * 1024 * 1024
_ROWS, _COLS, _CELLS = 1001, 40, 12000
_SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_OD = "{urn:oasis:names:tc:opendocument:xmlns:"
_TABLE, _OFFICE, _TEXT = (_OD + k + ":1.0}" for k in ("table", "office", "text"))


class UnsafeTable(ValueError):
    """A table that cannot be read completely or does not match the live window."""


def _require(ok):
    if not ok:
        raise UnsafeTable


def _xml(data):
    # No DTD, external references, network access, entity substitution or recovery.
    _require(0 < len(data) <= _LIMIT and b"\0" not in data and b"<!DOCTYPE" not in data)
    parser = xml.XMLParser(load_dtd=False, resolve_entities=False, no_network=True,
                           huge_tree=False, remove_comments=True, remove_pis=True)
    root = xml.fromstring(data, parser)
    _require(not root.getroottree().docinfo.doctype and sum(1 for _ in root.iter()) <= 65000)
    return root


def _part(archive, name):
    info = archive.getinfo(name)
    _require(0 < info.file_size <= _LIMIT and not info.flag_bits & 1
             and info.compress_type in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED))
    with archive.open(info) as stream:
        data = stream.read(_LIMIT + 1)
    _require(len(data) == info.file_size)
    return _xml(data)


def _inline(el):
    return "".join(t.text or "" for t in el.iter(_SHEET + "t"))


def _xlsx(z):
    """Require a single visible sheet. Resolve the referenced part, never assume sheet order."""
    book = _part(z, "xl/workbook.xml")
    sheets = book.findall(f"{_SHEET}sheets/{_SHEET}sheet")
    _require(len(sheets) == 1 and sheets[0].get("state", "visible") == "visible")
    rid = sheets[0].get(_REL + "id")
    links = _part(z, "xl/_rels/workbook.xml.rels")
    hits = [r for r in links if r.get("Id") == rid]
    _require(rid and len(hits) == 1 and hits[0].get("Type", "").endswith("/worksheet")
             and hits[0].get("TargetMode", "Internal") == "Internal")
    target = hits[0].get("Target", "")
    _require(re.fullmatch(r"(?:/xl/)?worksheets/[\w -]+\.xml", target))
    sheet = _part(z, target.lstrip("/") if target.startswith("/") else "xl/" + target)
    _require(sheet.tag == _SHEET + "worksheet")
    for tag in ("f", "mergeCells", "sheetProtection", "filterColumn", "tableParts"):
        _require(sheet.find(".//" + _SHEET + tag) is None)
    for col in sheet.iter(_SHEET + "col"):
        _require(col.get("hidden", "0") in {"0", "false"} and float(col.get("width", "1")) > 0)
    fmt = sheet.find(_SHEET + "sheetFormatPr")
    _require(fmt is None or fmt.get("zeroHeight", "0") in {"0", "false"})
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = [_inline(s) for s in _part(z, "xl/sharedStrings.xml").findall(_SHEET + "si")]
    rows = sheet.find(_SHEET + "sheetData")
    _require(rows is not None and len(rows) <= _ROWS)
    for i, row in enumerate(rows, 1):
        _require(row.tag == _SHEET + "row" and row.get("r", str(i)) == str(i) and len(row) <= _COLS
                 and row.get("hidden", "0") in {"0", "false"} and float(row.get("ht", "1")) > 0)
        values = []
        for j, cell in enumerate(row):
            col = (chr(64 + j // 26) if j >= 26 else "") + chr(65 + j % 26)
            _require(cell.tag == _SHEET + "c" and cell.get("r", col + str(i)) == col + str(i))
            kind = cell.get("t", "n")
            val = cell.findtext(_SHEET + "v", "")
            if kind == "inlineStr":
                val = _inline(cell)
            elif kind == "s":
                _require(val.isdigit() and len(val) <= 7 and int(val) < len(shared))
                val = shared[int(val)]
            else:
                # A styled numeric cell can be a date, a percentage, or a hidden value.
                _require(kind == "n" and cell.get("s", "0") == "0" and number(val) is not None)
            values.append(val)
        yield values


def _ods(root):
    sheets = root.findall(f"{_OFFICE}body/{_OFFICE}spreadsheet/{_TABLE}table")
    _require(len(sheets) == 1 and sheets[0].get(_TABLE + "display", "true") == "true")
    sheet = sheets[0]
    for child in sheet.iter():
        _require(child.get(_TABLE + "visibility", "visible") == "visible"
                 and child.get(_TABLE + "formula") is None)
    for row in sheet:
        if row.tag == _TABLE + "table-column":
            continue
        _require(row.tag == _TABLE + "table-row" and row.get(_TABLE + "number-rows-repeated", "1") == "1")
        values = []
        for cell in row:
            _require(cell.tag == _TABLE + "table-cell" and cell.get(_TABLE + "number-columns-repeated", "1") == "1")
            kind = cell.get(_OFFICE + "value-type")
            if kind == "float":
                value = cell.get(_OFFICE + "value", "")
                _require(number(value) is not None)
            else:
                _require(kind == "string" and len(cell) == 1 and cell[0].tag == _TEXT + "p" and not len(cell[0]))
                value = cell[0].text or ""
            values.append(value)
        yield values


def _rows(data, suffix):
    if suffix in {".csv", ".tsv"}:
        delim = "," if suffix == ".csv" else "\t"
        yield from csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter=delim, strict=True)
    elif suffix == ".fods":
        yield from _ods(_xml(data))
    else:
        _require(suffix in {".xlsx", ".ods"})
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            _require(len(names) == len(set(names)) <= 128 and sum(i.file_size for i in z.infolist()) <= 4 * _LIMIT)
            if suffix == ".xlsx":
                yield from _xlsx(z)
            else:
                yield from _ods(_part(z, "content.xml"))


def parse(data: bytes, suffix: str) -> list[list[str]]:
    """Parse one complete, dense rectangular table, never a prefix or cached formulas."""
    _require(0 < len(data) <= _LIMIT)
    rows = []
    for row in _rows(data, suffix.casefold()):
        _require(2 <= len(row) <= _COLS and (not rows or len(row) == len(rows[0])))
        _require(len(rows) < _ROWS and (len(rows) + 1) * len(row) <= _CELLS)
        row = [s.strip() for s in row]
        _require(all(0 < len(s) <= 256 and s.isprintable() and not s.startswith(("=", "@"))
                     and (not s.startswith(("-", "+")) or number(s) is not None) for s in row))
        rows.append(row)
    _require(len(rows) > 1 and len({_norm(h) for h in rows[0]}) == len(rows[0]))
    return rows


_START = re.compile(r"^(?:compare|read|tell me|find|show|list|rank|calculate|compute|what|which|how many|count)\b")
_MEASURE = re.compile(r"\b(?:total|sum|combined|add up|shortfall|short|gap|target|deficit|surplus)\b")
_COUNT = re.compile(r"\b(?:count|how many|number of)\b")
_WANT_ROWS = re.compile(r"\b(?:list|rank|sort|ordered|ids?|ascending|descending|lowest|highest|longest|shortest)\b")
_NO_EDITS = re.compile(r"\b(?:(?:leave|keep) (?:the |this )?\w+ (?:unchanged|untouched|intact|as is)"
                       r"|(?:do not|don't|without) (?:chang(?:e|ing)|modif(?:y|ying)|edit(?:ing)?) (?:the |this )?\w+)\b")
_UNSUPPORTED = re.compile(
    r"\b(?:save|send|share|insert|modify|edit|change|write|delete|remove|export|post|upload|submit|download|"
    r"not|excluding|exclude|except|or|without|ignore|unless|skip|average|percent|ratio|median|top|bottom|"
    r"maximum|minimum|greater|less|between|under|over|more than|at least|at most|first \d|last \d)\b|[<>%]"
)
_NUMBER = re.compile(r"(?<![\w.-])\d{1,12}(?:\.\d{1,6})?(?![\w.])")
_DELTA = re.compile(r"\b(?:shortfall|short|gap|target|deficit|surplus|goal|difference|against|need(?:ed)?)\b")
_DIRECTION = re.compile(r"\b(ascending|descending|longest|shortest|largest|smallest|highest|lowest|fewest|most)\b")
_DESC = {"descending", "longest", "largest", "highest", "most"}
_WORDS = set("""
a an the these those this that all by for of on in at to and with from is it them their they are we our me my
be please how what which where far much many do does left there come as also then followed just only matching
against versus vs up any per tell give calculate compute compare show list find read ordered order rank sort
total totals sum add combined combine short shortfall gap goal target deficit difference need needed reach surplus
ascending descending longest shortest largest smallest highest lowest fewest most count number id ids name names
identifier identifiers value values item items row rows record records column columns sheet spreadsheet table workbook
file data entry entries each time duration remaining overall grand
""".split())  # noqa: SIM905


def _norm(text):
    return " ".join(text.casefold().split()).rstrip(" .?!")


def matches(goal):
    query = _NO_EDITS.sub("", _norm(goal))
    return bool(len(query) <= 800 and _START.search(query) and not _UNSUPPORTED.search(query)
                and (_MEASURE.search(query) or _COUNT.search(query) or _WANT_ROWS.search(query)))


def _tokens(text):
    return re.findall(r"[\w]+", text.casefold())


def _filters(query, columns, names):
    """Match categorical phrases, exactly once, across independent columns.

    Reject conflicting values, unknown filters and ambiguous substrings instead
    of dropping part of a condition and summing a different population.
    """
    spoken = _tokens(query)
    vocabulary = _WORDS.copy()
    for name in names:
        vocabulary.update(_tokens(name))
    values = {}
    for i, column in enumerate(columns):
        for cell in column:
            tokens = tuple(_tokens(cell))
            if tokens and not all(t in vocabulary or t.isdigit() for t in tokens):
                values.setdefault(tokens, set()).add((i, _norm(cell)))
    chosen = {}
    terms = set()
    index = 0
    while index < len(spoken):
        for size in range(min(8, len(spoken) - index), 0, -1):
            hits = values.get(tuple(spoken[index:index+size]))
            if hits:
                if len(hits) != 1:
                    return None
                col, val = next(iter(hits))
                if col in chosen and chosen[col] != val:
                    return None
                chosen[col] = val
                index += size
                break
        else:
            token = spoken[index]
            if token not in vocabulary and token.removesuffix("s") not in vocabulary:
                terms.add(token)
            index += 1
    # A descriptive noun in "on this <document>" is not a filter. The
    # ranked entity can differ from its unit (e.g. "shortest race" vs minutes).
    if description := re.search(r"\b(?:on|in) this ((?:[\w-]+ ){0,4}[\w-]+)[.!?]", query):
        terms.difference_update(_tokens(description[1]))
    if _DIRECTION.search(query) and (ranked := re.search(
            r"\b(?:longest|shortest|largest|smallest|highest|lowest) to "
            r"(?:longest|shortest|largest|smallest|highest|lowest) (\w+)\b", query)):
        terms.difference_update({ranked[1], ranked[1] + "s"})
    if terms:
        return None
    return chosen


def _fmt(x):
    return str(int(x)) if x == int(x) else format(x.normalize(), "f")


def answer(goal, rows):
    """Project a unique identifier, filter by equality, order by a numeric column, and aggregate."""
    if not matches(goal) or len(rows) < 2:
        return ""
    query = _norm(_NO_EDITS.sub("", _norm(goal)))
    targets = _NUMBER.findall(query)
    if targets and (len(targets) != 1 or not _DELTA.search(query)):
        return ""
    if not targets and _DELTA.search(query):
        return ""
    clean = _NUMBER.sub("", query)
    if re.search(r"(?<!\w)\d", clean):
        return ""
    names = [_norm(name) for name in rows[0]]
    columns = list(zip(*rows[1:], strict=True))
    selected = _filters(clean, columns, names)
    if selected is None:
        return ""
    mentioned = [i for i, name in enumerate(names) if re.search(r"(?<!\w)" + re.escape(name) + r"s?\b", clean)]
    measured = [i for i, col in enumerate(columns) if all(number(v) is not None for v in col)
                and i not in selected and not re.search(r"\b(?:ids?|code|serial)\b", names[i])]
    explicit = [i for i in measured if i in mentioned]
    measured = explicit or measured
    matches_rows = [row for row in rows[1:] if all(_norm(row[i]) == val for i, val in selected.items())]
    if not matches_rows:
        return ""
    wants_rows = bool(_WANT_ROWS.search(query))
    if len(measured) != 1:
        return f"{len(matches_rows)} matching rows." if _COUNT.search(query) and not (
            wants_rows or _MEASURE.search(query)) else ""
    metric = measured[0]
    amounts = [number(r[metric]) for r in matches_rows]
    symbols = {s[0] if s[0] in "$£€" else "" for s in columns[metric]}
    if len(symbols) != 1:
        return ""
    unit, currency = names[metric], symbols.pop()
    parts = [f"{len(matches_rows)} matching rows."]
    if wants_rows:
        if len(matches_rows) > 40:
            return ""
        unique = [i for i, col in enumerate(columns) if i != metric and i not in selected
                  and len(set(map(_norm, col))) == len(col)]
        keys = [i for i in unique if i in mentioned] or [
            i for i in unique if re.search(r"\b(?:id|code|name|identifier)\b", names[i])]
        keys = keys or unique
        if len(keys) != 1:
            return ""
        key = keys[0]
        order = _DIRECTION.findall(query)
        if not order and re.search(r"\b(?:rank|sort|ordered)\b", query):
            return ""
        pairs = list(zip(matches_rows, amounts, strict=True))
        if order:
            pairs.sort(key=lambda pair: pair[1], reverse=order[0] in _DESC)
        items = [f"{row[key]} ({currency}{_fmt(n)} {unit})" for row, n in pairs]
        parts.append(", ".join(items) + ".")
    if _MEASURE.search(query) or targets:
        total = sum(amounts, Decimal(0))
        parts.append(f"Total {currency}{_fmt(total)} {unit}.")
        if targets:
            target = Decimal(targets[0])
            diff = total - target
            direction = "short of" if diff < 0 else "above"
            parts.append(f"{currency}{_fmt(abs(diff))} {unit} {direction} {currency}{_fmt(target)}."
                         if diff else "The target is met exactly.")
    result = " ".join(parts)
    return result if len(result) <= 1800 else ""


def _window(bound):
    attrs = ax._attrs(bound.ref, ("AXDocument", "AXURL", "AXProxy", "AXCloseButton", "AXEdited",
                                  "AXDocumentEdited", "AXModal", "AXSheets"))
    link = attrs.get("AXDocument") or attrs.get("AXURL")
    proxy = attrs.get("AXProxy")
    if not link and proxy and bound.owns(proxy):
        link = ax._attr(proxy, "AXURL")
    path = _file_url(link)
    if path is None and isinstance(link, str) and link.startswith("/") and not link.startswith("//"):
        path = Path(link)
    if path is None or path.suffix.casefold() not in _FORMATS:
        return None
    close = attrs.get("AXCloseButton")
    _require(not any(attrs.get(k) for k in ("AXModal", "AXSheets", "AXEdited", "AXDocumentEdited"))
             and not (close and ax._attr(close, "AXEdited")))
    return path


@pooled
def _inspect(goal, bound, *, cancel):
    _require(not cancel.is_set() and bound.valid())
    path = _window(bound)
    if path is None:
        return None
    with performance.span("observe"):
        identity = file_actions._source(path)
        _require(0 < identity[2] <= _LIMIT and not cancel.is_set())
        data = file_actions._read(path, identity)
        rows = parse(data, path.suffix)
    with performance.span("decide"):
        result = answer(goal, rows)
    with performance.span("verify"):
        _require(not cancel.is_set() and bound.valid() and _window(bound) == path
                 and file_actions._source(path) == identity)
    return result


async def perform(goal, ctx, source, job, bound) -> AgentResult | None:
    """Accept only the direct user's read request in an already bound native window."""
    if not matches(goal):
        return None
    words = ctx.get(USERS_WORDS)
    named = grounding.named(words) if words else None
    if (not named or not bound or words != ctx.user_text or ctx.tainted() or "read_file" not in source
            or named.app.casefold() != bound.app.casefold() or _norm(named.goal) != _norm(goal)
            or background.current() is not bound):
        return None
    try:
        text = await wait.in_thread(_inspect, goal, bound)
    except (UnsafeTable, file_actions.Refuse, OSError, ValueError, KeyError, xml.XMLSyntaxError,
            csv.Error, zipfile.BadZipFile, zlib.error, ax.OffLimits):
        return _pause("I couldn't verify one complete saved table in that window. Can you check the file?")
    if not text:
        return None
    gates._taint(ctx, "read_file")
    performance.count("local_steps")
    return AgentResult(text)
