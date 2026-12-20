"""Narrow operations on a bound document. No instructions or paths from a model."""
from __future__ import annotations

import asyncio
import os
import re
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlsplit

from neo2.core import effects
from neo2.core.agent import performance
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools.computer import ax, gates

_READ = re.compile(r"^(?:summari[sz]e|explain|describe|read|compare|translate|tell me|what|which|when|how many|audit)\b", re.I)
_CREATE = re.compile(r"(?:create|make|add) (?:a )?(?:new )?(?:folder|directory)(?: here)? "
                     r"(?:named|called|with the name) (.{1,128}?)(?: here)?", re.I)
_CHANGE = re.compile(r"(?:(?:change|update|switch|edit|set)(?: .{1,100}?)? from (.{1,180}?) to (.{1,180}?)"
                     r"|replace (.{1,180}?) with (.{1,180}?)|change (.{1,180}?) to (.{1,180}?))", re.I)
_KEEP = re.compile(r"[ ,]+(?:and )?(?:leave|keep) (?:the rest(?: of (?:the |this )?\w+)?|everything else)"
                   r" (?:alone|unchanged|as is|intact)$", re.I)
_EXTRA = re.compile(r"(?:\b(?:and|then|except|unless|instead|without|never|before|after|if)\b|[;\n\r])", re.I)


def reading(goal):
    return bool(_READ.match(goal.strip()))


def readable(items):
    """Preserve complete paragraphs and reading order, separate from the compact control labels."""
    rows = []
    seen = set()
    for e in sorted((e for e in items if e.visible), key=lambda e: (round(e.y / 8), e.x)):
        if e.role not in {"AXStaticText", "AXHeading", "AXTextArea"}:
            continue
        text = e.value or e.title
        if not text or e.subrole == "AXSecureTextField" or (text, e.visible) in seen:
            continue
        seen.add((text, e.visible))
        # Don't silently turn an AX prefix into an apparently complete document.
        if len(text) >= ax._TEXT_MAX:
            text += "\n[More text may be outside the view.]"
        rows.append(text)
    body = "\n".join(rows)
    return body if len(body) <= 12000 else body[:12000] + "\n[Remaining text omitted.]"


def _literal(value):
    value = value.strip()
    if (value[:1], value[-1:]) in {('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")}:
        return value[1:-1]
    return value


def replacement(goal):
    text = _KEEP.sub("", goal.strip().rstrip(".!"))
    match = _CHANGE.fullmatch(text)
    if not match or _EXTRA.search(text):
        return None
    old, new = (_literal(x) for x in match.groups() if x is not None)
    if old and new and old != new and not any(ord(c) < 32 for c in old + new):
        return old, new
    return None


def folder_name(goal):
    m = _CREATE.fullmatch(goal.strip().rstrip(".!"))
    if not m or _EXTRA.search(m[1]):
        return None
    name = _literal(m[1])
    if name and not name.startswith(".") and not re.search(r'[/\\:\x00-\x1f"]', name):
        return name
    return None


def locate(text, old):
    """One exact occurrence. Avoid substrings such as '5' inside '15'."""
    left = r"(?<!\w)" if old[0].isalnum() else ""
    right = r"(?!\w)" if old[-1].isalnum() else ""
    matches = list(re.finditer(left + re.escape(old) + right, text))
    return matches[0].start() if len(matches) == 1 else None


@pooled
def _span(bound, old):
    items = ax.visible_controls(bound.ref, .6, publish=False)
    areas = [e for e in items if e.role == "AXTextArea" and e.enabled]
    if len(areas) != 1 or any(e.role in {"AXSheet", "AXDialog", "AXWebArea"} for e in items):
        return None
    el = areas[0]
    if not bound.owns(el.ref) or ax.secure(el.ref):
        return None
    text = ax._attr(el.ref, "AXValue")
    if not isinstance(text, str) or len(text) > 200_000 or ax._clip_text(text) != el.value:
        return None
    offset = locate(text, old)
    if offset is None:
        return None
    ax._issue([el])
    return el, text, offset, old


def _file_url(value):
    if not value:
        return None
    if hasattr(value, "isFileURL"):
        if not value.isFileURL() or value.host() not in (None, "", "localhost"):
            return None
        value = value.path()
        return Path(str(value)) if value and str(value).startswith("/") else None
    try:
        parts = urlsplit(str(value))
    except ValueError:
        return None
    if (parts.scheme == "file" and parts.netloc in ("", "localhost") and parts.path.startswith("/")
            and not parts.query and not parts.fragment):
        return Path(unquote(parts.path))
    return None


@pooled
def _directory(bound):
    """Require a directory document or a native file listing with one verified parent."""
    if not bound.valid():
        return None
    win = bound.ref
    meta = ax._attrs(win, ("AXDocument", "AXURL", "AXTitle", "AXSheets", "AXModal"))
    if meta.get("AXSheets") or meta.get("AXModal"):
        return None
    doc = meta.get("AXDocument") or meta.get("AXURL")
    if doc:
        path = _file_url(doc)
        return path if path and path.is_dir() else None
    entries = ax.visible_controls(win, .45, publish=False)
    if any(e.role in {"AXWebArea", "AXSheet", "AXDialog", "AXTextArea"} for e in entries):
        return None
    parents = set()
    for e in entries:
        if e.role not in {"AXImage", "AXStaticText", "AXRow", "AXCell"} or not bound.owns(e.ref):
            continue
        item = ax._attrs(e.ref, ("AXFilename", "AXURL"))
        if not item.get("AXFilename"):
            continue
        path = _file_url(item.get("AXURL"))
        if not path or path.name != item["AXFilename"] or not path.exists():
            return None
        parents.add(path.parent)
    if len(parents) == 1:
        parent = parents.pop()
        if parent.name == meta.get("AXTitle") and parent.is_dir():
            return parent
    return None


def _create(bound, name):
    parent = _directory(bound)
    if not parent:
        return "Error: I couldn't verify a local folder for this window."
    destination = parent / name
    if reason := policy.write_risk(destination):
        return f"Error: I didn't create the folder because {reason}."
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(parent, flags)
    try:
        if (_directory(bound) != parent or not os.path.samestat(os.fstat(fd), parent.stat())
                or policy.write_risk(destination)):
            return "Error: the destination changed."
        effects.guard("filesystem", "create the requested empty folder", via=os.mkdir)
        os.mkdir(name, mode=0o755, dir_fd=fd)
        if destination.is_symlink() or not destination.is_dir():
            return "Error: I couldn't verify the new folder."
        return f"Created {name}."
    finally:
        os.close(fd)


def _pause(reason):
    return AgentResult(reason, "needs_user", question=reason)


async def perform(goal, ctx, source, job, bound):
    """One local invocation, restricted to a direct request and a revalidated window."""
    edit, folder = replacement(goal), folder_name(goal)
    if not (edit or folder):
        if _CREATE.fullmatch(goal) or _CHANGE.fullmatch(goal):
            return _pause("Can you give me one exact change without any other instructions?")
        return None
    if not bound or not ctx.user_text or ctx.get(USERS_WORDS) != ctx.user_text:
        return _pause("I need a direct request and a verified window.")
    if edit:
        old, new = edit
        span = await asyncio.to_thread(_span, bound, old)
        if not span:
            return _pause("I couldn't identify one exact match in a single editable document.")
        name, args = "ax_set_value", {"id": span[0].id, "value": new}
        ctx = replace(ctx, extras={**ctx.extras, gates._EDIT_SPAN: span})
    else:
        if "write_file" not in source or ctx.tainted():
            return _pause("I can't create a folder from this window.")
        name, args = "create_folder", {"name": folder}

        async def create(a, c):
            if gates._needs_input() or a.get("name") != folder:
                return "Error: I couldn't verify this request."
            return await asyncio.to_thread(_create, bound, folder)

        source = source.subset([])
        source.register(RegisteredTool(name, "Create one empty folder here.", {}, create, risk="reversible"))
    await bus().tool_start(name, args, job=job)
    with performance.span("input"):
        out = await source.invoke(name, args, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    if out.staged:
        return AgentResult(out.text, "needs_confirm", question=out.text, pending_action=out.staged)
    return AgentResult(out.text) if out.ok and not out.halt else _pause(out.text)
