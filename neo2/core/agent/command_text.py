"""Resolve explicitly named targets in a completed spoken command.

Only command words and host syntax are normalized. The user's typed input,
the journal, model-generated goals and screen content never go through here.
"""
from __future__ import annotations

import re

from neo2.core.agent import grounding

_END_MARKS = {
    "period": ".", "full stop": ".", "question mark": "?", "exclamation mark": "!",
    "exclamation point": "!", "comma": ",",
}
_PUNCTUATION = re.compile(
    r"(?:,\s*|\s+)(" + "|".join(_END_MARKS) + r")[.!?]*$", re.I
)
_DICTATE = re.compile(r"^(type|write|dictate)\s+(.+)$", re.I)
_PREFIX = re.compile(r"^(?:(in the background[, ]+)?in\s+)?(.{1,62}?)[,: ]+\s*(type|write|dictate)\s+(.+)$", re.I)
_ADDRESS_PARTS = {"dot": ".", "slash": "/", "forward slash": "/", "dash": "-",
                  "hyphen": "-", "underscore": "_", "colon": ":"}
_SEP = re.compile(r"(?<!\S)(" + "|".join(_ADDRESS_PARTS) + r")(?!\S)", re.I)
_BOUNDARY = re.compile(r"(?:[,.]\s+|\s+)(?:and then|and|then)\s+|[,;]\s+", re.I)
_SPELLED = re.compile(r"\b[a-z](?:\s+[a-z]\b){1,7}", re.I)
_WEB_PREFIX = re.compile(r"^(?:h\s*t\s*t\s*p(?:\s*s)?\b|w\s*w\s*w\b)", re.I)
ASK_ADDRESS = "I missed part of the web address. Can you repeat the full address?"


def _app_key(name):
    return "".join(name.casefold().split())


def installed_name(words, apps=None):
    """Only a unique full bundle display name. No substring or fuzzy matching."""
    if apps is None:
        from neo2.core.decide.inventory import snapshot

        apps = snapshot() or ()
    key = _app_key(words)
    matches = {a.name for a in apps if a.kind == "app" and key == _app_key(a.name)}
    return next(iter(matches)) if len(matches) == 1 else ""


def _address_tokens(words):
    value = words.strip().rstrip(".!")
    value = re.sub(r"^h\s*t\s*t\s*p(\s*s)?(?=[: ]|colon\b)",
                   lambda m: "https" if m[1] else "http", value, flags=re.I)
    if re.search(r"\s", value):
        value = _SEP.sub(lambda m: _ADDRESS_PARTS[m[1].lower()], value)
        value = re.sub(r"\s*([-_])\s*", r"\1", value)
        value = re.sub(r"\s*([.:/])\s*", r"\1", value)
        value = re.sub(r"^(https?://)?w\s*w\s*w(?=\.)", r"\1www", value, flags=re.I)
        value = _SPELLED.sub(lambda m: "".join(m[0].lower().split()), value)
    return value


def incomplete_address(text):
    """Guard strong address cues only. Never guess a suffix or append a later turn."""
    words = grounding._LEAD.sub("", text.strip(), count=1)
    if len(words) > 2048 or not (launch := grounding._LAUNCH.match(words)):
        return False
    head = _BOUNDARY.split(words[launch.end():], maxsplit=1)[0].strip()
    if re.search(r"\s+dot[.!]?$", head, re.I):
        return True
    if not _WEB_PREFIX.match(head):
        return False
    value = re.sub(r"^https?://", "", _address_tokens(head), flags=re.I)
    host = value.split("/", 1)[0].casefold().removeprefix("www.")
    return "." not in host or host.endswith(".") or bool(re.search(r"\s", host))


def _address(words):
    """Accept spoken separators inside one address, never search words or a query."""
    from neo2.core.agent import fastpath

    if not re.search(r"\.|\bdot\b", words, re.I):
        return ""
    value = _address_tokens(words)
    if not value or any(c in value for c in "?@#&=%"):
        return ""
    if len(value) > 512 or re.search(r"\s", value):
        return ""
    step = fastpath.match("go to " + value)
    return value if step and step[0] == "open_url" and step[1]["url"] == value else ""


def _dictation(body):
    # Preserve quoted literals, including a literal terminal word like "period".
    if not body.startswith(('"', "'", "“", "‘")) and (m := _PUNCTUATION.search(body)):
        prefix = body[:m.start()].rstrip()
        if prefix and not prefix.casefold().endswith(("the word", "the literal", "literal")):
            return prefix + _END_MARKS[m[1].casefold()]
    return body


def prepare(text, apps=None):
    """Normalize the target of a user command, never instructions embedded in its payload."""
    if not text or len(text) > 2048 or "\n" in text:
        return text
    words = grounding._LEAD.sub("", text.strip(), count=1)
    if m := _DICTATE.match(words):
        return f"type {_dictation(m[2])}" if m[1].lower() == "type" else text
    if m := _PREFIX.match(words):
        app = installed_name(m[2], apps)
        if app:
            verb = "write" if m[3].lower() == "write" else "type"
            return f"In {app}, {verb} {_dictation(m[4])}"
    if words.lower().startswith("in "):
        # Try each command boundary. An app name can itself contain a verb.
        boundaries = list(re.finditer(r"[,: ]+(?=" + grounding._COMMAND + r"\b)", words[3:66], re.I))
        for split in reversed(boundaries):
            name = installed_name(words[3:3 + split.start()], apps)
            if name:
                return f"In {name}, " + words[3 + split.end():]
    if launch := grounding._LAUNCH.match(words):
        rest = words[launch.end():]
        split = _BOUNDARY.search(rest)
        head = rest[:split.start()] if split else rest
        tail = rest[split.end():] if split else ""
        if address := _address(head):
            if tail:
                return f"Open {address} and {tail}"
            return "Go to " + address
        if tail and (app := installed_name(head, apps)):
            if m := _DICTATE.match(tail):
                verb = "write" if m[1].lower() == "write" else "type"
                tail = f"{verb} {_dictation(m[2])}"
            return f"Open {app} and {tail}"
    return text


def disagreement(command, local):
    """A second reading may veto a mismatched literal, never authorize another action."""
    if not local:
        return ""
    from neo2.core.agent import fastpath, ui_intent

    local = prepare(local)
    first, other = grounding.request(command), grounding.request(local)
    ask_text = "I heard two different versions. What exact text should I type?"
    if not first and not other:
        # Plain dictation and launch-then-type use the ordinary command path.
        # Compare only complete plans with the same target and one final literal.
        left, right = fastpath.plan(command), fastpath.plan(local)
        if (left and right and left[:-1] == right[:-1] and left[-1][0] == right[-1][0] == "type_text"):
            a_args, b_args = dict(left[-1][1]), dict(right[-1][1])
            a_text, b_text = a_args.pop("text", ""), b_args.pop("text", "")
            if (a_args == b_args and a_text and b_text and
                    ui_intent.norm(a_text).rstrip(".,!?") != ui_intent.norm(b_text).rstrip(".,!?")):
                return ask_text
        return ""
    if not first or not other or (first.app, first.launch) != (other.app, other.launch):
        return ""
    if first.app:
        a, b = _DICTATE.match(first.goal), _DICTATE.match(other.goal)
        if a and b and ui_intent.norm(a[2]).rstrip(".,!?") != ui_intent.norm(b[2]).rstrip(".,!?"):
            return ask_text
    a, b = ui_intent.parse(first.goal), ui_intent.parse(other.goal)
    if isinstance(a, ui_intent.Arithmetic) and isinstance(b, ui_intent.Arithmetic) and a.expr != b.expr:
        return "I heard different numbers. Can you repeat the calculation?"
    if (isinstance(a, ui_intent.Form) and isinstance(b, ui_intent.Form)
            and [ui_intent.norm(e.value) for e in a.edits] != [ui_intent.norm(e.value) for e in b.edits]):
        return "I heard different field values. Can you repeat the edits?"
    return ""
