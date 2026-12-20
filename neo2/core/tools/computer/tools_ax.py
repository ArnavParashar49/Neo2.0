"""The Accessibility tools: read an app's UI as a tree (ax_tree, ax_find), press an element and
set a text field's value by its id (ax_press, ax_set_value). Every gate they pass is in gates.py."""

from __future__ import annotations

import asyncio

from neo2.core.agent.registry import Effect, ToolContext, ToolOutput, fence
from neo2.core.tools.computer import apps, ax, gates, observe, wait
from neo2.core.tools.computer._catalog import _p, tool


@tool(
    "ax_tree",
    ax.AX_TREE_DESCRIPTION,
    ax.AX_TREE_PARAMS,
    parallel_safe=True,
    category="computer",
    untrusted=True,
    read_only=True,
    timeout=10.0,
)
async def ax_tree(a: dict, c: ToolContext) -> str:
    if err := gates._needs_ax():
        return err
    # (stopped with the call: a cancelled look ends its walk; a blind brain's has no coordinates)
    return await ax.tree(a.get("app"), a.get("window"), blind=bool(c.get("blind")))


@tool(
    observe.LOOK_NAME,
    observe.LOOK_DESCRIPTION,
    observe.LOOK_PARAMETERS,
    category="computer",
    slow=True,
    untrusted=True,
    read_only=True,
)
async def look(a: dict, c: ToolContext) -> ToolOutput:
    """One look at an app: its window, what blocks it, its controls with ids (and, asked, a picture)."""
    return await observe.look_tool(a, c)


@tool(
    "ax_find",
    "Search the current UI tree for elements whose title or value contains the text.",
    _p({"query": {"type": "string"}, "app": {"type": "string"}}, ["query"]),
    parallel_safe=True,
    category="computer",
    untrusted=True,
    read_only=True,
    timeout=10.0,
)
async def ax_find(a: dict, c: ToolContext) -> str:
    if err := gates._needs_ax():
        return err
    return await ax.find_async(a["query"], a.get("app"), blind=bool(c.get("blind")))


def _element_pid(e: ax.Element) -> int:
    return ax.pid_of(e.ref) if e.ref is not None else 0


@tool(
    "ax_press",
    "Activate a UI element by id from ax_tree (button, link, menu item, checkbox, tab).",
    _p({"id": {"type": "string"}}, ["id"]),
    category="computer",
    quiet=True,
    timeout=10.0,
)
async def ax_press(a: dict, c: ToolContext) -> str | ToolOutput:
    if err := gates._needs_ax():
        return err
    e = ax.get(str(a.get("id") or ""))  # resolved once: the element gated is the element pressed
    if not e:
        return f"Error: unknown element {a.get('id')} — ids come from the latest ax_tree; call it again."
    pid = await asyncio.to_thread(_element_pid, e)
    owner = await asyncio.to_thread(ax.app_of, e.ref) if e.ref is not None else ""
    # The app that owns the element, not whatever is in front: clicking NEO's own card to
    # approve brings NEO forward, and the question must stay the same.
    if await gates._off_limits_el(e, pid, owner, popup=c.extras.get(gates._POPUP_CONTROL)):
        return gates._protected_out()
    if c.extras.get(gates._ANSWER_ELEMENT) is not e and (
        gate := await gates._ask_first("ax_press", a, e.title or e.value, owner)
    ):
        return gate
    # The look before a press a model chose (the user's own commands aren't second-guessed: they
    # are watching): the element's state and the scene, then watched until the first change.
    watch = (await asyncio.to_thread(ax.press_watch, e, pid)
             if c.origin == "agent" and not c.extras.get(gates._LIVE_VIEW) else None)
    out = None
    if not ax.press_action(e) and pid and not c.extras.get(gates._POPUP_CONTROL):
        from neo2.core.agent import browser_screen

        out = await browser_screen.browser_press(e, pid, owner, c)
    if out is None:
        out = await asyncio.to_thread(ax.press_el, e)
    if not out.startswith("Error") and owner and await asyncio.to_thread(ax.regular, pid):
        apps.set_target(owner)  # "press the field, then type": the typing goes to that app
    effect = None
    if watch is not None and not out.startswith("Error"):
        ch = await wait.in_thread(ax.press_change, watch, e)
        effect = Effect(changed=ch.changed, scene_changed=ch.scene_changed, sheet=ch.sheet, looked=False)
        if ch.changed:
            out += " " + ch.said
            if ch.details:
                gates._taint(c, "screen")
                out += "\n" + fence("screen", ch.details)
    return ToolOutput(out, ok=not out.startswith("Error"), effect=effect)


@tool(
    "ax_set_value",
    "Put text into a text field or area by element id (read back; typed into it when the field "
    "ignores a direct set). Only for text inputs — press or click checkboxes, sliders and popups.",
    _p({"id": {"type": "string"}, "value": {"type": "string"}}, ["id", "value"]),
    category="computer",
    quiet=True,
    timeout=10.0,
)
async def ax_set_value(a: dict, c: ToolContext) -> str:
    if err := gates._needs_input():
        return err
    e = ax.get(str(a.get("id") or ""))
    if not e:
        return f"Error: unknown element {a.get('id')} — ids come from the latest ax_tree; call it again."
    pid = await asyncio.to_thread(_element_pid, e)
    owner = await asyncio.to_thread(ax.app_of, e.ref) if e.ref is not None else ""
    if await gates._off_limits_el(e, pid, owner):  # NEO's own field, or a protected app's
        return gates._protected_out()
    value = str(a.get("value") or "").replace("\r\n", "\n").replace("\r", "\n")
    if edit := c.extras.get(gates._EDIT_SPAN):
        if edit[0] is not e or await _one_line_only(e, pid):
            return "Error: I couldn't confirm a safe document edit."
        return await asyncio.to_thread(ax.replace_span, e, *edit[1:], value)
    if c.extras.get(gates._SEARCH_INPUT) is e:
        return await wait.in_thread(ax.search_input, e, value)
    if c.extras.get(gates._WEB_QUERY) is e:
        return await wait.in_thread(ax.search_input, e, value, web=True)
    if destination := c.extras.get(gates._EMPTY_DOCUMENT):
        from neo2.core.agent.window_commands import _file_url
        from neo2.core.tools.computer import background

        if destination[0] is not e or e.role != "AXTextArea" or await _one_line_only(e, pid):
            return "Error: I couldn't verify a safe destination."

        def put(*, cancel):
            target = background.current()
            if (not target or not target.valid() or not target.owns(e.ref) or ax.secure(e.ref)
                    or _file_url(ax._attr(target.ref, "AXDocument")) != destination[1]
                    or ax._attr(e.ref, "AXValue") != "" or cancel.is_set()):
                return "Error: the destination changed or already contains text."
            return ax.set_el_value(e, value)

        return await wait.in_thread(put)
    joined = "\n" in value and await _one_line_only(e, pid)
    if joined:
        value = " ".join(part.strip() for part in value.split("\n") if part.strip())
    if c.extras.get(gates._LIVE_VIEW) and e.role in ax._SINGLE_LINE:
        out = await wait.in_thread(ax.set_el_value, e, value)
    else:
        out = await asyncio.to_thread(ax.set_el_value, e, value)
    return out + _JOINED if joined and not out.startswith("Error") else out


_JOINED = " (as one line: a line break there would run or submit it)"


async def _one_line_only(e: ax.Element, pid: int) -> bool:
    """Would a line break in this field run or submit what is in it? A one-line field; a field of
    an app that can't be told; a command line — a terminal app, or an app's terminal pane with the
    keyboard in it or this field in it (by what the field or the pane around it says it is)."""
    if e.role in ax._SINGLE_LINE or not pid or await gates._command_line(pid):
        return True
    from neo2.core.tools.computer.focus import hosts_shell

    return await asyncio.to_thread(hosts_shell, pid) == "pane" and await asyncio.to_thread(ax.is_terminal, e.ref)
