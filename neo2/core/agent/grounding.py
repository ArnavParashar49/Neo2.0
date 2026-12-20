"""Identify a request about the current UI. The live view determines what to act on."""
from __future__ import annotations

import re
from dataclasses import dataclass

from neo2.core import runtime
from neo2.core.config import settings

RESUME = object()  # private in-memory key, not a tool parameter

_LEAD = re.compile(
    r"^(?:(?:hey\s+)?neo\b[\s,.:!-]*)?(?:(?:can|could|would|will) you )?(?:please )?", re.I,
)
_JOIN = re.compile(r"[,.;]\s+(?:(?:and )?(?:then )?)|\s+(?:and(?: then)?|then)\s+", re.I)
_LAUNCH = re.compile(r"^(?:open|launch|visit|go to|navigate to)\s+", re.I)
_GUIDED = re.compile(
    r"^(?:run|take|do|finish|complete|work through|continue|start|follow|solve)\b.{0,90}"
    r"\b(?:quiz|test|exercise|walkthrough|tutorial|checklist|questionnaire|wizard|form|instructions|steps)\b", re.I,
)
_CURRENT_FLOW = re.compile(
    r"^(?:run|take|do|finish|complete|work through|continue|start|follow|solve)\s+"
    r"(?:this|the current|the visible)\s+(?:quiz|test|exercise|walkthrough|tutorial|checklist|"
    r"questionnaire|wizard|form)\b", re.I,
)
# These cues route a sentence. No action, position or target is inferred from an ordinal.
_POSITION = re.compile(
    r"\b(?:first|second|third|fourth|fifth|last|next|previous|\d+(?:st|nd|rd|th)|leftmost|rightmost|"
    r"top|bottom|middle|upper|lower|left|right|above|below|under|beside|next to|between|closest|"
    r"highlighted|selected|visible|currently|on screen|in front of me)\b", re.I,
)
_SURFACE = re.compile(
    r"\b(?:on (?:my |the |this )?screen|in (?:this|the active|the current) (?:app|window|tab)|"
    r"on (?:this|the current) (?:page|site)|this (?:page|screen|window|dialog|form|chart|table|image)|"
    r"right here|what (?:i see|you see))\b", re.I,
)
_DO = re.compile(
    r"^(?:open|play|watch|start|choose|select|pick|click|tap|press|expand|collapse|check|uncheck|"
    r"toggle|turn on|turn off|sort|filter|fill|drag|move|resize|switch|show|find|locate|change|"
    r"set|edit|compare|read|explain|describe|summari[sz]e|translate|tell me|scroll|go to|use|make|look up|search)\b", re.I,
)
_UI = re.compile(
    r"\b(?:button|checkbox|toggle|dropdown|drop-down|slider|field|text box|search bar|icon|menu|"
    r"sidebar|toolbar|row|column|cell|thumbnail|card|result|panel|dialog|banner|heading|tab|link|switch)s?\b", re.I,
)
_POINTING = re.compile(r"\b(?:this|that|these|those|here|there|the one)\b", re.I)
_LITERAL = re.compile(r"^(?:type|write|paste|dictate|say|remember|remind|search for|play (?:the )?(?:song|album) called)\b", re.I)
_FIELD = re.compile(r"^(?:type|write|paste|enter)\b.+\b(?:in|into|inside) (?:the |this |that )?.*\b(?:field|box|bar|cell|column)\b", re.I)
_CHOICE = re.compile(r"\bthe (?:.{1,48} (?:one|ones)|(?:[a-z]+est|most|least) \w+)\b", re.I)
_SHORTCUT = re.compile(
    r"^(?:scroll (?:up|down|left|right)|(?:go to|switch to|open) (?:the )?\w+ tab|"
    r"press (?:the )?(?:right|left|up|down)(?: arrow)?(?: key)?|(?:next|previous) tab)$", re.I,
)

# Reserve a named window only from the user's own command. A quoted payload
# that happens to contain "in X" stays literal.
_APP_NAME = r"[\w][\w .&+()'’-]{0,60}?"
_COMMAND = (r"(?:type|write|press|click|tap|select|scroll|choose|check|uncheck|play|read|"
            r"open|find|go|search|summari[sz]e|complete|run|fill|finish|drag|edit|change|use|"
            r"switch|set|start|sort|filter|continue|compare|show|pick|toggle|do|make|enter|turn|look up|"
            r"calculate|compute|evaluate|create|replace|rename|describe|explain|translate|tell me|audit|"
            r"draw|sketch|doodle|paint|illustrate|point|circle|highlight|annotate|temporarily|"
            r"remove|deduplicate|number|join|format|convert|prefix|suffix|reverse|extract|reorder|center-crop|"
            r"trim|shorten|resize|scale|crop|export|rotate|zip|compress|archive|populate|put|copy|transfer)")
_NAMED_PREFIX = rf"^(?:in the background[, ]+)?in (?P<app>{_APP_NAME})(?: in the background)?"
_NAMED_GOAL = rf"(?:please )?(?P<goal>{_COMMAND}\b.+)$"
# A delimiter disambiguates bundle names containing command words.
_IN_APP_DELIMITED = re.compile(_NAMED_PREFIX + r"[,:]\s*" + _NAMED_GOAL, re.I)
_IN_APP = re.compile(_NAMED_PREFIX + r"\s+" + _NAMED_GOAL, re.I)
_IN_BACK = re.compile(
    rf"^(?P<goal>{_COMMAND}\b.+?) (?:in|into) (?P<app>{_APP_NAME}) in the background$", re.I,
)
_OPEN_BACK = re.compile(
    rf"^(?:open|launch) (?P<app>{_APP_NAME}) in the background(?:[, ]+(?:and then |and |then )?(?P<goal>.+))?$", re.I,
)
_BACKGROUND_FIRST = re.compile(
    rf"^in the background[, ]+(?:open|launch) (?P<app>{_APP_NAME})(?:[, ]+(?:and then |and |then )(?P<goal>.+))?$",
    re.I,
)


@dataclass(frozen=True)
class Task:
    goal: str
    launch: tuple[str, dict] | None = None
    app: str = ""


def named(words: str) -> Task | None:
    words = _LEAD.sub("", words.strip())
    plain = words.rstrip(" .!?")
    if m := _OPEN_BACK.match(words) or _BACKGROUND_FIRST.match(words):
        app = m["app"].strip()
        if not m["goal"]:
            app = app.rstrip(" .!?")
        return Task(m["goal"] or "", ("open_app", {"target": app}), app)
    if m := _IN_APP_DELIMITED.match(words) or _IN_APP.match(words) or _IN_BACK.match(plain):
        if re.match(r"^(?:(?:the|this|my) )?(?:current |active )?(?:app|browser|window|page|tab|document|background)$",
                    m["app"], re.I):
            return None
        goal = m["goal"]
        if not re.match(r"^(?:type|write|paste)\s", goal, re.I):
            goal = goal.rstrip(" .!?")
        return Task(goal, app=m["app"].strip())
    return None


def enabled() -> bool:
    if runtime.library_bound() or runtime.library_mode():
        return False
    s = settings()
    return bool(getattr(s, "_realtime_preview", False) and s.preview_screen and s.prefetch_look)


def literal_step(goal):
    """One named-window action. Preserve punctuation in the user's text."""
    from neo2.core.agent import fastpath

    step = fastpath.match(goal)
    if not step or step[0] not in {"type_text", "hotkey", "scroll"}:
        return None
    name, args = step
    if (args.get("field") or args.get("app") or
            re.search(r"\b(?:and then|then|and (?:click|press|open|select|type|scroll))\b", goal, re.I)):
        return None
    if name == "type_text":
        punctuation = re.search(r"[.!]+$", goal)
        if punctuation and goal.endswith(args["text"] + punctuation[0]):
            args = {**args, "text": args["text"] + punctuation[0]}
    return name, args


def wants_result(goal):
    """An action can end in a separate information request, even without a question mark."""
    return bool(re.search(r"(?:^|[,.;]\s*|\b(?:then|and|also)\s+)(?:please\s+)?"
                          r"(?:report(?: back)?|tell me|give me|explain|describe|summari[sz]e|let me know|"
                          r"read (?:back|out)|show me)\s+\S", goal, re.I))


def explicit(task):
    """Can the user's complete instruction be routed without a classifier?"""
    if not task or not settings().fast_paths:
        return False
    from neo2.core.agent import (
        annotations,
        document_export,
        drawing,
        file_actions,
        grid_edit,
        handoff,
        media_actions,
        sheet_read,
        text_edits,
        ui_intent,
        web_flow,
        web_read,
        web_typing,
        window_commands,
    )

    return bool(handoff.parse(task.goal) or annotations.matches(task.goal)
                or drawing.local(task) or drawing.matches(task.goal)
                or (not task.launch and not task.app and web_typing.matches(task.goal))
                or (task.launch and task.launch[0] == "open_url" and (
                    web_flow.parse(task.goal) or web_typing.matches(task.goal) or web_read.matches(task.goal)
                    or _DO.match(task.goal)))
                or (task.app and (file_actions.matches(task.goal) or grid_edit.matches(task.goal)
                               or document_export.matches(task.goal) or text_edits.matches(task.goal)
                               or (wants_result(task.goal) and re.match(
                                   r"^(?:set|fill|click|press|check|select|choose|tap)\b", task.goal, re.I))
                               or media_actions.matches(task.goal) or sheet_read.matches(task.goal)
                               or literal_step(task.goal) or window_commands.replacement(task.goal)
                               or window_commands.folder_name(task.goal) or window_commands.reading(task.goal)))
                or ui_intent.parse(task.goal))


def _visible(words: str) -> bool:
    from neo2.core.agent import annotations, drawing

    if annotations.matches(words) or drawing.matches(words):
        return True
    if _FIELD.search(words):
        return True
    if _LITERAL.match(words):
        return False
    if _SURFACE.search(words):
        return True
    if not _DO.match(words) or _SHORTCUT.match(words):
        return False
    if re.fullmatch(r"(?:click|tap)(?: on)? (?:this|that)(?: (?:button|link))?", words, re.I):
        return False  # use the existing local pointer check
    # Preserve named music requests, including song titles starting with "Last".
    if re.match(r"^(?:play|watch) (?!(?:the|my|\d+(?:st|nd|rd|th)|first|second|third) )", words, re.I):
        return bool(_POINTING.search(words) or _UI.search(words))
    return bool(_POSITION.search(words) or _POINTING.search(words) or _UI.search(words) or _CHOICE.search(words))


def request(text: str, *, needs_screen: bool = False) -> Task | None:
    """Only whole user sentences. Leave dictation, saved routines and shortcuts to their owners."""
    if not enabled():
        return None
    words = _LEAD.sub("", " ".join(text.split())).strip(" .!?")
    if not words:
        return None
    from neo2.core.agent import drawing

    if task := drawing.request(words) or named(text):
        return task
    if _LAUNCH.match(words) and (join := _JOIN.search(words)):
        from neo2.core.agent import fastpath, ui_intent, web_read, web_typing

        lead = words[:join.start()]
        rest = _LEAD.sub("", words[join.end():])
        # Parse a literal web address before looking for UI nouns in its path.
        # Use the same URL parser and launch gates for every verb.
        address = _LAUNCH.sub("", lead, count=1)
        opening = fastpath.match("go to " + address)
        if not opening or opening[0] != "open_url":
            if _visible(lead):
                return Task(words)  # "open the shortest class" is a selection, not an app launch
            opening = fastpath.match(lead)
        if re.match(r"^(?:https?://|www\.)", address, re.I) and not opening:
            return None  # never aim an unsupported URL request at the previous document
        if (opening and opening[0] in {"open_app", "open_url"}
                and (_visible(rest) or _GUIDED.match(rest) or ui_intent.parse(rest)
                     or (opening[0] == "open_url" and (web_typing.matches(rest) or web_read.matches(rest)
                         or re.match(r"^search for .+?[.?!,] ", rest, re.I))))):
            return Task(rest, opening)
        if opening:
            return None
    from neo2.core.agent import web_typing
    if _visible(words) or _CURRENT_FLOW.match(words) or web_typing.matches(words):
        return Task(words)
    # The local intent model can recognize requests outside the command grammar. Limit this
    # route to the active surface. Other tasks retain the full multi-app tool set.
    if (needs_screen and not _LITERAL.match(words) and not _LAUNCH.match(words)
            and not _SHORTCUT.match(words) and (_UI.search(words) or _POINTING.search(words))):
        return Task(words)
    return None
