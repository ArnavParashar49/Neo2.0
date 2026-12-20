"""Resolve explicit instructions against the current accessible controls.

Only the user's sentence is parsed. A step proposes an ordinary tool call, never
performs input. Each subsequent step must observe the effect of the previous one.
"""
from __future__ import annotations

import operator
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from urllib.parse import unquote, urlsplit

from neo2.core.agent.control_plan import Action
from neo2.core.decide._objc import pooled
from neo2.core.tools.computer import ax


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(text.split()).strip(" \t:")


def _literal(text):
    text = text.strip()
    if (text[:1], text[-1:]) in {('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")}:
        return text[1:-1]
    return text


def _one(items):
    matches = list(items)
    if len(matches) == 1 and matches[0].enabled:
        return matches[0]
    return None


def _label(e):
    return norm(e.title or e.value)


def _url(url):
    try:
        parts = urlsplit(str(url))
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username
                or parts.password or parts.port is not None):
            return None
        return (parts.scheme, parts.hostname.removeprefix("www."), unquote(parts.path).rstrip("/"), parts.query)
    except ValueError:
        return None


def destination(url, expected):
    """Allow canonical hosts, trailing slashes and an upgrade to HTTPS."""
    want = _url(expected if "://" in expected else "https://" + expected)
    got = _url(url)
    return bool(want and got and want[1:] == got[1:] and (want[0] == got[0] or got[0] == "https"))


@pooled
def page(items):
    areas = [e for e in items if e.role == "AXWebArea" and e.visible]
    if not areas:
        return ""
    area = max(areas, key=lambda e: e.visible[2] * e.visible[3])
    return str(ax._attr(area.ref, "AXURL") or "")


@dataclass(frozen=True)
class Wait:
    reason: str
    seconds: float = 1.4


@dataclass(frozen=True)
class Done:
    text: str


@dataclass(frozen=True)
class View:
    items: list
    url: str = ""
    document: str = ""
    menu: tuple = ()


class Steps:
    """State moves forward only after the tool handler has succeeded."""
    def __init__(self):
        self.index = 0

    def accepted(self):
        self.index += 1


@dataclass(frozen=True)
class Move:
    kind: str
    label: str
    value: str = ""


class Press(Steps):
    """A single unambiguous named button, with no second press on uncertain success."""

    def __init__(self, label):
        super().__init__()
        self.label = label
        self.before = None

    def decide(self, view):
        from neo2.core.agent.live_view import signature

        match = _one(e for e in view.items if e.role == "AXButton" and _label(e) == norm(self.label))
        state = view.url, view.document, signature(view.items)
        if self.index:
            if view.items and self.before != state:
                return Done(f"Pressed {self.label}.")
            return Wait("The button was pressed once but I couldn't verify a change.", .85)
        if not match:
            return Wait("I couldn't identify a unique button.")
        self.before = state
        return Action(match)


class Navigation(Steps):
    def __init__(self, moves):
        super().__init__()
        self.moves = moves
        self.destination = ""
        self.pending_url = ""

    def accepted(self):
        super().accepted()
        self.destination, self.pending_url = self.pending_url, ""

    @pooled
    def decide(self, view):
        if self.index and self.destination and not destination(view.url, self.destination):
            return Wait("The expected page hasn't appeared.", 4)
        if self.index == len(self.moves):
            last = self.moves[-1]
            if last.kind == "tab":
                return _selected(view, last)
            if not self.destination or not view.items:
                return Wait("I couldn't verify the destination.")
            return Done(f"Opened {last.label}.")
        if self.index and self.moves[self.index - 1].kind == "tab":
            result = _selected(view, self.moves[self.index - 1])
            if isinstance(result, Wait):
                return result
        move = self.moves[self.index]
        if move.kind == "tab":
            item = _tab(view, move.label)
            if not item:
                return Wait("I couldn't identify one matching tab.")
            if item.value == "1":
                self.accepted()
                return self.decide(view)
            return Action(item)
        matches = [e for e in view.items if e.role == "AXLink" and _label(e) == norm(move.label)]
        if not matches:
            return Wait("I couldn't identify that link.")
        # Repeated links in a header and footer are equivalent only if they have the same destination.
        urls = {str(ax._attr(e.ref, "AXURL") or "") for e in matches}
        if len(urls) != 1 or not all(e.enabled for e in matches):
            return Wait("The matching links have different destinations.")
        url = urls.pop()
        if not _url(url):
            return Wait("I couldn't verify the link address.")
        if self.pending_url and url != self.pending_url:
            return Wait("That link changed while the page was loading.", 0)
        self.pending_url = url
        return Action(matches[0])


def _tab(view, label):
    return _one(e for e in view.items if e.role in {"AXTab", "AXRadioButton"} and _label(e) == norm(label))


def _selected(view, move):
    selected = _tab(view, move.label)
    if not selected or selected.value != "1":
        return Wait("I couldn't verify the tab selection.")
    if move.value == "stopped":
        buttons = {_label(e) for e in view.items if e.enabled and e.role == "AXButton"}
        if not buttons.intersection({"start", "resume", "play"}) or buttons.intersection({"pause", "stop"}):
            return Wait("I couldn't verify the stopped state.")
    return Done(f"{move.label} is selected" + (" and stopped." if move.value else "."))


_OPERATORS = {
    "+": (operator.add, {"plus", "add", "+"}),
    "-": (operator.sub, {"minus", "subtract", "-", "−"}),
    "*": (operator.mul, {"times", "multiply", "multiplied by", "*", "×", "x"}),
    "/": (operator.truediv, {"divided by", "divide", "÷", "/"}),
}
_CALC = re.compile(r"(?:(?:use|press)\s+(?:the\s+)?(?:keypad|buttons|keys)\s+to\s+)?"
                   r"(?:calculate|compute|evaluate)\s+", re.I)
_EXPR = re.compile(r"(\d{1,8})\s*([a-z ]+|[+×÷*/−-])\s*(\d{1,8})", re.I)
_SMALL = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_NUMBERS = {name: i for i, name in enumerate(_SMALL)}
for _decade, _name in enumerate(_TENS, 2):
    _NUMBERS[_name] = _decade * 10
    _NUMBERS.update({_name + " " + u: _decade * 10 + i for i, u in enumerate(_SMALL[1:10], 1)})


def _operand(value):
    """Only unambiguous complete cardinals. Never infer digits from a sequence of words."""
    if re.fullmatch(r"\d{1,8}", value):
        return value
    words = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", value)
    if words in _NUMBERS:
        return str(_NUMBERS[words])
    lead, sep, tail = words.partition(" hundred")
    if not sep or lead not in _SMALL[1:10]:
        return None
    hundreds = _NUMBERS[lead] * 100
    if not tail:
        return str(hundreds)
    if tail.startswith(" "):
        tens = _NUMBERS.get(tail[1:].removeprefix("and "))
        if tens:
            return str(hundreds + tens)
    return None


def _expression(text):
    if len(text) > 160 or not (start := _CALC.match(text)):
        return None
    body = " ".join(text[start.end():].casefold().split())
    if m := _EXPR.fullmatch(body):
        return m[1], norm(m[2]), m[3]
    for _, aliases in _OPERATORS.values():
        for alias in aliases:
            lhs, sep, rhs = body.partition(f" {alias} ")
            if sep and (a := _operand(lhs)) and (b := _operand(rhs)):
                return a, alias, b
    return None


def _display(text):
    text = re.sub(r"[\s,\u200e\u200f\u2066-\u2069]", "", text)
    return text.replace("−", "-").replace("×", "*").replace("÷", "/")


class Arithmetic(Steps):
    """Recognize a numeric keypad by its complete set of keys, with a separate result display."""
    def __init__(self, a, op, b):
        super().__init__()
        self.op = op
        self.expr = a + op + b
        self.keys = "C" + self.expr + "="
        self.result = _OPERATORS[op][0](Fraction(a), Fraction(b))

    def expected(self):
        prefix = self.expr[:self.index - 1]
        values = {prefix or "0"}
        if self.op in prefix:
            values.add(prefix.split(self.op)[1] or prefix[:-1])
        return values

    def decide(self, view):
        buttons = [e for e in view.items if e.role == "AXButton" and e.enabled]
        available = {_label(e) for e in buttons}
        if (not set("0123456789").issubset(available)
                or not available.intersection({"=", "equals", "equal"})
                or not all(available.intersection(names) for _, names in _OPERATORS.values())):
            return Wait("I couldn't verify a full numeric keypad.")
        numbers = [_display(e.value or e.title) for e in view.items
                   if e.role in {"AXStaticText", "AXTextField", "AXTextArea"}]
        if not self.index and not any(re.fullmatch(r"-?\d+(?:\.\d+)?", s) for s in numbers):
            return Wait("I couldn't read the number display.")
        if self.index == len(self.keys):
            # Do not count a number in history or an unmodified operand as a verified result.
            displays = [s for s in numbers if re.fullmatch(r"-?\d{1,32}(?:\.\d{1,32})?", s)]
            if len(displays) == 1 and Fraction(displays[0]) == self.result:
                return Done(f"The displayed result is {displays[0]}.")
            return Wait("The displayed result doesn't match the calculation.")
        if self.index and not self.expected().intersection(numbers):
            return Wait("The keypad didn't display the expected input.", 0.65)
        key = self.keys[self.index]
        names = {"C": {"clear", "all clear", "ac", "c"}, "=": {"=", "equals", "equal"},
                 self.op: _OPERATORS[self.op][1]}.get(key, {key})
        item = _one(e for e in buttons if _label(e) in names)
        return Action(item) if item else Wait("A keypad button is missing or ambiguous.")


_INPUTS = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}


def _search_field(items):
    fields = [e for e in items if e.role in _INPUTS and e.subrole != "AXSecureTextField"]
    named = [e for e in fields if "SearchField" in (e.role + e.subrole) or re.search(r"\bsearch\b", e.title, re.I)]
    if not named and any(e.role == "AXButton" and _label(e) == "search" for e in items):
        named = fields
    return _one(named)


class Search(Steps):
    def __init__(self, query):
        super().__init__()
        self.query = query
        self.original = ""
        self.baseline = ()
        self.already = False

    def decide(self, view):
        wanted = norm(self.query)
        field = _search_field(view.items)
        labels = [norm(e.title or e.value) for e in view.items if e.role == "AXStaticText"]
        if self.index == 0:
            if not field:
                return Wait("I couldn't identify a search field.")
            self.original = view.url
            self.baseline = tuple(labels)
            if field.value != self.query:
                return Action(field, self.query)
            self.already = True
            self.accepted()
        # Require the actual content, not a query echoed in a field or a list of suggestions.
        headings = [norm(e.title or e.value) for e in view.items if e.role == "AXHeading"]
        entries = [norm(e.title) for e in view.items if e.role == "AXWebArea"]
        if (not view.url and not self.original and field and field.value == self.query
                and wanted in labels and len(labels) > 1 and (self.already or tuple(labels) != self.baseline)):
            return Done(f"Found {self.query}.")
        if (wanted in headings or (wanted in entries and wanted in labels and any(len(s) > 45 for s in labels)
                                   and not _url(view.url))):
            return Done(f"Opened the entry for {self.query}.")
        if self.index > 1:
            return Wait("I couldn't verify the matching entry.", 4)
        if not field or field.value != self.query or self.original != view.url:
            return Wait("I couldn't verify the search text.")
        if not view.url and field.subrole == "AXSearchField":
            # Native filter fields update their list as the user types. Their
            # magnifying glass can open a menu instead of submitting a query.
            return Wait("I couldn't verify a filtered result.", 2)
        search = _one(e for e in view.items if e.role == "AXButton" and _label(e) == "search")
        if search:
            return Action(search)
        return Wait("I couldn't verify the lookup result.", 3)


_BINARY = {"check": {"AXCheckBox"}, "radio": {"AXRadioButton"}, "switch": {"AXSwitch", "AXCheckBox"}}


class Form(Steps):
    """Edits only. Never submit, press Return or replace an existing nonempty field."""
    def __init__(self, edits):
        super().__init__()
        self.edits = edits
        self.opened = False
        self.finished = 0
        self.origin = None
        self.selected = {}

    def accepted(self):
        if self.edits[self.finished].kind == "select" and not self.opened:
            self.opened = True
        else:
            self.finished += 1
            self.opened = False

    def decide(self, view):
        if self.origin is None:
            self.origin = view.url or view.document
        if self.origin != (view.url or view.document):
            return Wait("The form moved to another document.", 0)
        for i, edit in enumerate(self.edits):
            if edit.kind == "select":
                candidates = [e for e in view.items if e.role == "AXPopUpButton"]
            elif edit.kind in _BINARY:
                candidates = [e for e in view.items if e.role in _BINARY[edit.kind]]
            else:
                candidates = [e for e in view.items if e.role in _INPUTS and e.subrole != "AXSecureTextField"]
            if edit.label:
                labels = {norm(edit.label)}
                # Toolkits may include the role in the accessible name.
                if edit.kind in _BINARY:
                    labels.add(norm(edit.label) + " " + {"check": "checkbox", "radio": "radio",
                                                         "switch": "switch"}[edit.kind])
                candidates = [e for e in candidates if norm(e.title) in labels]
            if len(candidates) > 1:
                return Wait("I found more than one matching field.", 0)
            field = _one(candidates)
            if not field:
                return Wait("I couldn't identify one matching field.")
            expected = self.selected.get(i, edit.value)
            if i < self.finished:
                if field.value != expected:
                    return Wait("The form hasn't accepted the requested value.")
                continue
            if field.value == edit.value and not self.opened:
                self.finished += 1
                continue
            if edit.kind in _BINARY:
                if field.value not in {"0", "1"}:
                    return Wait("I couldn't verify the current selection.")
                return Action(field)
            if edit.kind == "fill":
                if field.value:
                    return Wait("The field already contains other text.", 0)
                return Action(field, edit.value)
            if not self.opened:
                return Action(field)
            match = _one(e for e in view.menu if e.role == "AXMenuItem" and _label(e) == norm(edit.value))
            if not match:
                return Wait("I couldn't identify one matching menu option.")
            # Match a spoken label case-insensitively, then verify its actual value exactly.
            self.selected[i] = match.title or match.value
            return Action(match)
        return Done("Verified the requested field values. The form is unsubmitted.")


_TAIL = re.compile(r"[.,]\s+leave\s+(?:the\s+)?(?:it|result|entry|page|tab|form|definition|answer|window)"
                   r"\s+(visible|displayed|open|stopped|unsubmitted)$", re.I)
_JOIN = re.compile(r"(?:,\s*|\.\s+|\s+)(?:and then|then|and)\s+(?=(?:open|click|select|choose|fill|"
                   r"switch|tap|press|follow|set|type|enter|check|uncheck|turn)\b)", re.I)
_LINK = re.compile(r"(?:click|tap|press|open|follow|select|switch to)\s+(?:on\s+)?(?:the\s+)?(.{1,100}?)"
                   r"(?:\s+(link|tab))?", re.I)
_SEARCH = re.compile(r"(?:(?:look up|search for|find)\s+(.{1,100}?)\s+(?:in|using|with)\s+(?:the\s+)?search (?:field|box|bar)|"
                     r"use (?:the )?search (?:field|box|bar) to (?:find|open|search for|look up) "
                     r"(?:(?:the )?(?:article|page|entry|result) (?:for|on|about) )?(?:the )?(.{1,100}))", re.I)
_FILL = re.compile(r"(?:fill|fill in|set)\s+(?:the\s+)?(.{1,70}?)\s+(?:field|box)\s+(?:with|to)\s+(.{1,160})", re.I)
_INTO = re.compile(r"(?:type|enter)\s+(.{1,160}?)\s+(?:into|in)\s+(?:the\s+)?(.{1,70}?)\s+(?:field|box)", re.I)
_CHECK = re.compile(r"(check|uncheck)\s+(?:the\s+)?(.{1,70}?)\s+check\s?box", re.I)
_RADIO = re.compile(r"(?:choose|select)\s+(?:the\s+)?(.{1,70}?)\s+radio\s+(?:button|option)", re.I)
_SWITCH = re.compile(r"turn\s+(on|off)\s+(?:the\s+)?(.{1,70}?)\s+(switch|toggle|checkbox)", re.I)
_QUOTED = re.compile(r'''"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^']*'(?!\w)''')
_UNPARSED = re.compile(r"\b(?:then|and\s+(?:submit|save|send|delete|press|run|click|type|open|go|check|select))\b", re.I)
_SELECT = re.compile(r"(?:select|choose)\s+(.{1,70}?)\s+(?:from|in)\s+(?:the\s+)?(?:(.{1,70})\s+)?"
                     r"(?:drop[ -]?down|menu|list)", re.I)


def parse(goal):
    """Only explicit, wholly understood commands. No action is derived from page instructions."""
    text = goal.strip().rstrip(".!")
    tail = _TAIL.search(text)
    state = tail[1].lower() if tail else ""
    text = _TAIL.sub("", text)
    if re.search(r"\b(?:except|unless|don't|never|instead|without|do not|before|after|if)\b|[;\n]", text, re.I):
        return None
    if state in {"", "visible", "displayed"} and (expr := _expression(text)):
        a, symbol, b = expr
        for op, (_, aliases) in _OPERATORS.items():
            if symbol in aliases and (op != "/" or int(b)):
                return Arithmetic(a, op, b)
    if not state and (m := re.fullmatch(r"(?:click|press|tap)(?: on)? (?:the )?(.{1,80}?) button", text, re.I)):
        label = _literal(m[1])
        if label and not re.search(r"\b(?:then|and|first|second|third|next to|last|leftmost|rightmost)\b", label, re.I):
            return Press(label)
    if (m := _SEARCH.fullmatch(text)) and state in {"", "visible", "open", "displayed"}:
        value = _literal(m[1] or m[2])
        if value and not re.search(r"\s+(?:and|then)\s+", value, re.I):
            return Search(value)
    # Never split a literal into commands. Match boundaries on a masked copy,
    # retaining offsets into the exact original text for all values.
    masked = _QUOTED.sub(lambda m: "_" * len(m[0]), text)
    if any(mark in masked for mark in '"“”‘') or re.search(r"(?<!\w)'", masked):
        return None
    parts, start = [], 0
    for join in _JOIN.finditer(masked):
        parts.append(text[start:join.start()])
        start = join.end()
    parts.append(text[start:])
    moves = []
    for part in parts:
        if _UNPARSED.search(_QUOTED.sub("", part)):
            return None
        if m := _FILL.fullmatch(part):
            moves.append(Move("fill", _literal(m[1]), _literal(m[2])))
        elif m := _INTO.fullmatch(part):
            moves.append(Move("fill", _literal(m[2]), _literal(m[1])))
        elif m := _CHECK.fullmatch(part):
            moves.append(Move("check", _literal(m[2]), "1" if m[1].lower() == "check" else "0"))
        elif m := _RADIO.fullmatch(part):
            moves.append(Move("radio", _literal(m[1]), "1"))
        elif m := _SWITCH.fullmatch(part):
            kind = "check" if m[3].lower() == "checkbox" else "switch"
            moves.append(Move(kind, _literal(m[2]), "1" if m[1].lower() == "on" else "0"))
        elif m := _SELECT.fullmatch(part):
            moves.append(Move("select", _literal(m[2] or ""), _literal(m[1])))
        elif m := _LINK.fullmatch(part):
            kind = (m[2] or "link").lower()
            if not m[2] and not (moves and moves[-1].kind == "link" and part.lower().startswith("open ")):
                return None
            if re.search(r"\b(?:first|second|third|last|next|previous|rightmost|leftmost|highlighted)\b", m[1], re.I):
                return None
            moves.append(Move(kind, _literal(m[1]), state))
        else:
            return None
    if not 1 <= len(moves) <= 8:
        return None
    kinds = {m.kind for m in moves}
    if kinds <= {"link", "tab"} and state in {"", "open", "visible", "stopped"}:
        return Navigation(moves)
    if kinds <= {"fill", "select", *_BINARY} and state in {"", "unsubmitted"}:
        targets = [(m.kind, norm(m.label)) for m in moves]
        if (len(set(targets)) != len(targets) or sum(m.kind == "radio" for m in moves) > 1
                or any(not m.value or (not m.label and m.kind != "select") for m in moves)):
            return None
        return Form(moves)
    return None
