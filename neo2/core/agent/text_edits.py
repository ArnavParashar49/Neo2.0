"""Combine explicit plain-text edits locally, then make one verified range edit."""
from __future__ import annotations

import re
from dataclasses import replace

from neo2.core.agent import grounding, performance, window_commands
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.tools.computer import ax, background, gates, wait

_LIMIT = 200_000
_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ufffc]")
_QUOTE = re.compile(r""""[^"\n]{0,256}"|'[^'\n]{0,256}'|“[^”\n]{0,256}”|‘[^’\n]{0,256}’""")
_NEXT = re.compile(r"\s*[,;]\s*(?:(?:and then|and|then) +)?| +(?:and then|and|then) +", re.I)
_REPLACE = re.compile(r"replace (all (?:occurrences of )?)?@(\d+)@ with @(\d+)@")
_LINE = re.compile(r"(join|prefix|suffix) (?:the |each |every |all )?lines? with @(\d+)@")
_SORT = re.compile(r"(?:sort|alphabetize) (?:the |all )?(unique )?lines"
                   r"(?: (?:in )?(alphabetically|ascending|descending|reverse alphabetical|a-z|z-a)(?: order)?)?")
_CASE = re.compile(r"(?:convert|change|make) (?:the |all )?(?:text|lines|document|everything) "
                   r"(?:to )?(uppercase|lowercase|upper case|lower case)")
_SIMPLE = {
    "trim": r"trim (?:the )?(?:whitespace|spaces)(?: (?:from|on) (?:each|every|all) lines?)?|trim (?:the |each )?lines?",
    "unique": r"(?:remove|delete) (?:the |all )?duplicate(?: lines|s)|deduplicate (?:the )?lines",
    "compact": r"(?:remove|delete) (?:the |all )?(?:blank|empty) lines",
    "reverse": r"reverse (?:the )?(?:order of (?:the )?)?lines",
    "bullet": r"(?:format (?:the )?lines as (?:a bulleted list|bullet points)|bullet (?:the )?lines)",
    "number": r"(?:format (?:the )?lines as a numbered list|number (?:the )?lines)",
}


def _parse(goal):
    """Replace complete quoted literals with tokens before interpreting separators."""
    if not goal or len(goal) > 2048 or any(c in goal for c in "\n\r\x00"):
        return None
    strings = []

    def literal(m):
        strings.append(m[0][1:-1])
        return f"@{len(strings) - 1}@"

    text = goal.strip().rstrip(" .!")
    if "@" in _QUOTE.sub("", text):
        return None
    text = _QUOTE.sub(literal, text).casefold()
    ops = []
    for part in _NEXT.split(text):
        if m := _SORT.fullmatch(part):
            if m[1]:
                ops.append(("unique",))
            ops.append(("sort", m[2] in {"descending", "reverse alphabetical", "z-a"}))
        elif m := _CASE.fullmatch(part):
            ops.append(("upper" if m[1].startswith("upper") else "lower",))
        elif m := _REPLACE.fullmatch(part):
            old, new = strings[int(m[2])], strings[int(m[3])]
            if not old or not new or old == new:
                return None
            ops.append(("all" if m[1] else "replace", old, new))
        elif m := _LINE.fullmatch(part):
            ops.append((m[1], strings[int(m[2])]))
        elif op := next((k for k, pattern in _SIMPLE.items() if re.fullmatch(pattern, part)), None):
            ops.append((op,))
        else:
            return None
    if len(ops) > 12 or len(ops) == 1 and ops[0][0] == "replace":
        return None  # Single literal replacements already use window_commands.
    return ops


def matches(goal):
    return bool(_parse(goal))


def _transform(text, ops):
    """Compute every intermediate state or fail before touching the document."""
    if not ops or not text or len(text) > _LIMIT or _UNSAFE.search(text):
        return None
    for op, *args in ops:
        if op == "replace":
            old, new = args
            pos = window_commands.locate(text, old)
            if pos is None:
                return None
            text = text[:pos] + new + text[pos + len(old):]
        elif op == "all":
            old, new = args
            count = text.count(old)
            if not count or len(text) + count * (len(new) - len(old)) > _LIMIT:
                return None
            text = text.replace(old, new)
        elif op in {"upper", "lower"}:
            text = text.upper() if op == "upper" else text.lower()
        else:
            end = "\n" if text.endswith("\n") else ""
            rows = text.removesuffix(end).split("\n")
            if op == "trim":
                rows = [s.strip() for s in rows]
            elif op == "unique":
                rows = list(dict.fromkeys(rows))
            elif op == "compact":
                rows = [s for s in rows if s.strip()]
            elif op == "sort":
                rows.sort(key=str.casefold, reverse=args[0])
            elif op == "reverse":
                rows.reverse()
            elif op == "number":
                rows = [f"{i}. {s}" for i, s in enumerate(rows, 1)]
            elif op == "bullet":
                rows = ["• " + s for s in rows]
            elif op in {"join", "prefix", "suffix"}:
                token = args[0]
                if len(text) + len(token) * (len(rows) - (op == "join")) > _LIMIT:
                    return None
                if op == "join":
                    rows = [token.join(rows)]
                else:
                    rows = [token + s if op == "prefix" else s + token for s in rows]
            else:
                return None
            text = "\n".join(rows) + end
        if not text.strip() or len(text) > _LIMIT or _UNSAFE.search(text):
            return None
    return text


def _range(original, new):
    """Keep the unchanged prefix and suffix outside the selection."""
    lo = hi = 0
    n = min(len(original), len(new))
    while lo < n and original[lo] == new[lo]:
        lo += 1
    while hi < n - lo and original[-1-hi] == new[-1-hi]:
        hi += 1
    # Include one adjacent character for pure insertions/deletions. Some
    # editors cannot report a zero-length selection reliably.
    if lo + hi == n:
        if lo:
            lo -= 1
        else:
            hi -= 1
    return lo, original[lo:len(original)-hi], new[lo:len(new)-hi]


def _document(bound):
    attrs = ax._attrs(bound.ref, ("AXDocument", "AXURL", "AXTitle", "AXModal", "AXSheets"))
    doc = attrs.get("AXDocument") or attrs.get("AXURL")
    if (not attrs or attrs.get("AXModal") or attrs.get("AXSheets")
            or doc and not window_commands._file_url(doc)):
        return None
    return str(doc or attrs.get("AXTitle") or "") or None


@pooled
def _prepare(bound, ops, *, cancel):
    if not bound.valid() or not (doc := _document(bound)):
        return None
    items = ax.visible_controls(bound.ref, .6, publish=False, cancel=cancel)
    areas = [e for e in items if e.role == "AXTextArea" and e.enabled and e.visible]
    if (len(areas) != 1 or cancel.is_set() or any(
            e.role in {"AXSheet", "AXDialog", "AXWebArea"} or e.subrole in {"AXDialog", "AXSystemDialog"}
            for e in items)):
        return None
    area = areas[0]
    if not bound.owns(area.ref) or ax.secure(area.ref):
        return None
    original = ax._attr(area.ref, "AXValue")
    if not isinstance(original, str) or ax._clip_text(original) != area.value:
        return None
    total = ax._attr(area.ref, "AXNumberOfCharacters")
    if total is not None and total != len(original.encode("utf-16-le")) // 2:
        return None
    updated = _transform(original, ops)
    if updated:
        return doc, area, original, updated
    return None


@pooled
def _apply(bound, doc, area, original, updated, *, cancel):
    ref = area.ref

    def intact(value):
        return (not cancel.is_set() and bound is background.current() and bound.valid() and bound.owns(ref)
                and not ax.secure(ref) and ax._attr(ref, "AXRole") == "AXTextArea"
                and ax._attr(ref, "AXEnabled") is not False and _document(bound) == doc
                and ax._attr(ref, "AXValue") == value)

    if not intact(original):
        return "Error: the document changed before the edit."
    if updated == original:
        return "The document already matches the requested changes."
    for attr in ("AXSelectedTextRange", "AXSelectedText"):
        err, writable = ax.AS.AXUIElementIsAttributeSettable(ref, attr, None)
        if err or not writable:
            return "Error: this editor doesn't support a verified text selection."
    start, old, new = _range(original, updated)
    span = ax._utf16_span(original, start, old)
    selection = ax.AS.AXValueCreate(ax.AS.kAXValueCFRangeType, span)
    if (cancel.is_set() or ax.set_attribute(ref, "AXSelectedTextRange", selection)
            or ax._text_range(ax._attr(ref, "AXSelectedTextRange")) != span
            or ax._attr(ref, "AXSelectedText") != old or not intact(original) or cancel.is_set()):
        return "Error: I couldn't verify the selection. I left the text unchanged."
    ax.set_attribute(ref, "AXSelectedText", new)
    if not wait.until_sync(lambda: intact(updated), .5, every=.03, stop=cancel):
        return "Error: I couldn't verify the complete result. I stopped without repeating the edit."
    return "Applied the text changes in one edit and verified the whole document."


async def perform(goal, ctx, source, job, bound):
    ops = _parse(goal)
    if not ops:
        return None
    from neo2.core.tools.computer import tools_ax

    words = ctx.get(USERS_WORDS)
    task = grounding.named(words) if words else None
    if (not bound or background.current() is not bound or not words or ctx.user_text != words
            or ctx.tainted() or "ax_set_value" not in source or gates._needs_input()
            or (task and (task.launch or task.app.casefold() != bound.app.casefold()))
            or _parse(task.goal if task else words) != ops):
        return window_commands._pause("I need a direct text-edit request for this document.")

    async def edit(args, context):
        data = await wait.in_thread(_prepare, bound, ops)
        if (not data or await gates._off_limits_el(data[1], bound.pid, bound.app)
                or await tools_ax._one_line_only(data[1], bound.pid) or gates._needs_input()):
            return "Error: I couldn't verify every change in a single editable document."
        return await wait.in_thread(_apply, bound, *data)

    name = "edit_text"
    local = source.subset([])
    local.register(RegisteredTool(name, "Apply one verified text edit.", {}, edit, risk="reversible"))
    await bus().tool_start(name, {"steps": len(ops)}, job=job)
    with performance.span("input"):
        out = await local.invoke(name, {}, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    return AgentResult(out.text) if out.ok and not out.halt else window_commands._pause(out.text)
