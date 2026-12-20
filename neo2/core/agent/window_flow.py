"""Evidence for a one-shot, same-process transition after a dispatched action."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import Quartz as Q

from neo2.core.agent import ui_intent
from neo2.core.decide._objc import pooled
from neo2.core.tools.computer import ax, background, gates

_CREATE = re.compile(r"\b(?:new|create|make|compose|blank|untitled)\b", re.I)
_DIALOG = re.compile(r"\b(?:open|choose|browse|settings|preferences|properties|details|options|"
                     r"export|save as|print|format|configure|edit|customize)\b|(?:…|\.\.\.)$", re.I)
_RETURN = re.compile(r"^(?:done|ok|cancel|close|back|apply|save|open|continue)$", re.I)
_LIMIT = 1.8


@dataclass(frozen=True)
class Expected:
    target: background.Target
    purpose: str
    before: tuple
    windows: frozenset[int]
    href: str
    document: str
    expires: float


def _inventory(pid):
    refs = tuple(ax._seq(ax._attr(ax._app_el(pid), "AXWindows")))
    wins = Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionAll, Q.kCGNullWindowID) or ()
    ids = frozenset(int(w["kCGWindowNumber"]) for w in wins if w.get("kCGWindowOwnerPID") == pid)
    return refs, ids


def _includes(refs, item):
    return any(ax._same(ref, item) for ref in refs)


@pooled
def before(target, goal, name, args, el, href, parent):
    """Read inventory only for actions capable of opening or dismissing a window."""
    chord = gates._chord(str(args.get("keys", ""))) if name == "hotkey" else set()
    label = (el.title or el.value).strip() if el and name in {"click", "ax_press"} else ""
    if parent and (chord in ({"escape"}, {"return"}, {"cmd", "w"}) or _RETURN.fullmatch(label)):
        purpose = "return"
    elif href and ui_intent._url(href):
        purpose = "link"
    elif _CREATE.search(goal) and (chord == {"cmd", "n"} or _CREATE.search(label)):
        purpose = "new"
    elif (_DIALOG.search(label) or chord in ({"cmd", "o"}, {"cmd", "p"}, {"cmd", "shift", "s"},
                                             {"cmd", ","})):
        purpose = "dialog"
    else:
        return None
    if not target.valid():
        return None
    refs, ids = _inventory(target.pid)
    if target.wid not in ids or not _includes(refs, target.ref):
        return None
    return Expected(target, purpose, refs, ids, href or "", document(target), time.monotonic() + _LIMIT)


def document(target):
    return str(ax._attr(target.ref, "AXDocument") or "")


def same(a, b):
    return (a.pid == b.pid and a.wid == b.wid and ax._same(a.ref, b.ref))


@pooled
def successor(target, window, expected, parent):
    """Never recover by selecting whichever window happens to be frontmost."""
    if (target.pid, target.wid) != (window.pid, window.wid):
        return None
    candidate = background.bind(target.app, target.pid)
    if not candidate or candidate.pid != target.pid or candidate.app != target.app:
        return None
    if same(candidate, target):
        # A resize changes the usable geometry. It does not grant access to a
        # different tab, or allow an old click location to carry over.
        label = str(document(candidate) or ax._attr(candidate.ref, "AXTitle") or "")
        if candidate.frame != target.frame and label == window.document:
            return candidate, "resize", None
        return None
    if (not expected or expected.target is not target or time.monotonic() > expected.expires
            or ax._attr(candidate.ref, "AXSubrole") in {"AXSystemDialog", "AXFloatingWindow"}):
        return None
    refs, ids = _inventory(target.pid)
    if not _includes(refs, candidate.ref) or candidate.wid not in ids:
        return None
    if expected.purpose == "return":
        if (parent and same(parent[0], candidate) and parent[1] == document(candidate)
                and not _includes(refs, target.ref) and target.wid not in ids):
            return candidate, "return", None
        return None
    if candidate.wid in expected.windows or _includes(expected.before, candidate.ref):
        return None
    if _includes(refs, target.ref) and document(target) != expected.document:
        return None
    new = [ref for ref in refs if not _includes(expected.before, ref)]
    if len(new) != 1 or not ax._same(new[0], candidate.ref):
        return None
    attrs = ax._attrs(candidate.ref, ("AXRole", "AXSubrole", "AXModal", "AXParent"))
    if attrs.get("AXRole") not in {"AXSheet", "AXWindow", "AXDialog"}:
        return None
    dialog = (attrs.get("AXModal") is True or attrs.get("AXRole") in {"AXDialog", "AXSheet"}
              or attrs.get("AXSubrole") == "AXDialog")
    if dialog:
        # A system permission prompt belongs to the user. A modal must be
        # attached to the original document or have it as the app's main window.
        main = ax._attr(ax._app_el(target.pid), "AXMainWindow")
        if (not _includes(refs, target.ref)
                or not (ax._same(main, target.ref) or ax._same(attrs.get("AXParent"), target.ref))):
            return None
        if expected.purpose not in {"dialog", "new"}:
            return None
        return candidate, "dialog", (target, expected.document)
    if expected.purpose == "new" and not document(candidate) and attrs.get("AXSubrole") == "AXStandardWindow":
        return candidate, "new", None
    if expected.purpose == "link" and ui_intent.destination(document(candidate), expected.href):
        return candidate, "link", None
    return None
