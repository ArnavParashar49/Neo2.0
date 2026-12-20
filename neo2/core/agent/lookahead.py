"""Prepare one local step against a hypothetical view. No AX reads, model calls or input."""
from __future__ import annotations

import asyncio
from copy import copy
from dataclasses import dataclass, replace

from neo2.core.agent import performance
from neo2.core.agent import ui_intent as ui
from neo2.core.agent.control_plan import Action


def _state(view):
    # Never cache an AX id. Match the ordered controls and their observable values
    # exactly, then use the new reference and the normal pre-dispatch validation.
    def key(e):
        return e.role, e.subrole, e.title, e.value, e.enabled, e.visible

    return view.url, view.document, tuple(key(e) for e in view.items)


@dataclass(frozen=True)
class Prediction:
    state: tuple
    slot: int
    value: str | None

    def resolve(self, view):
        if view.menu or self.state != _state(view):
            return None
        return Action(view.items[self.slot], self.value)


_KEYS = set("0123456789") | {"=", "equals", "equal"}
for _, _aliases in ui._OPERATORS.values():
    _KEYS.update(_aliases)


def _buttons(view):
    return [e for e in view.items if e.role == "AXButton" and ui._label(e) in _KEYS]


@dataclass(frozen=True)
class KeyPrediction:
    state: tuple
    slot: int
    expected: frozenset

    def resolve(self, view):
        buttons = _buttons(view)
        if view.menu or self.state != _state(replace(view, items=buttons)):
            return None
        displays = [ui._display(e.value or e.title) for e in view.items
                    if e.role in {"AXStaticText", "AXTextField", "AXTextArea"}]
        return Action(buttons[self.slot]) if self.expected.intersection(displays) else None


def _prepare(flow, view, action):
    if view.menu or action is None:
        return None
    items = list(view.items)
    target, value = action.element, action.value
    if isinstance(flow, ui.Arithmetic):
        # A result can have a history row and a changing clear key. The numeric
        # layout and the expected live operand are the relevant dependencies.
        if flow.index >= len(flow.keys) - 1:
            return None
        flow.accepted()
        buttons = _buttons(view)
        display = next((e for e in items if e.role in {"AXStaticText", "AXTextArea", "AXTextField"}), None)
        if display is None:
            return None
        predicted = replace(display, value=flow.expr[:flow.index - 1] or "0")
        candidate = flow.decide(replace(view, items=[*buttons, predicted]))
        if not isinstance(candidate, Action):
            return None
        slot = next(i for i, e in enumerate(buttons) if e is candidate.element)
        return KeyPrediction(_state(replace(view, items=buttons)), slot, frozenset(flow.expected()))
    elif isinstance(flow, ui.Form):
        if flow.opened or flow.finished + 1 >= len(flow.edits):
            return None
        edit = flow.edits[flow.finished]
        if edit.kind == "select":
            return None
        value = edit.value
    elif not isinstance(flow, ui.Search) or flow.index or value is None:
        return None
    projected = [replace(e, value=value) if e is target else e for e in items]
    expected = replace(view, items=projected)
    flow.accepted()
    before = vars(flow).copy()
    candidate = flow.decide(expected)
    if not isinstance(candidate, Action) or vars(flow) != before:
        return None  # never skip an intermediate step on a speculative branch
    slot = next((i for i, e in enumerate(projected) if e is candidate.element), None)
    if slot is None or not candidate.element.visible:
        return None
    return Prediction(_state(expected), slot, candidate.value)


def start(flow, view, action):
    if not isinstance(flow, (ui.Arithmetic, ui.Form, ui.Search)) or view.menu or not action:
        return None
    branch = copy(flow)
    if isinstance(branch, ui.Form):
        branch.selected = dict(flow.selected)

    async def generate():
        try:
            with performance.span("predict"):
                return await asyncio.to_thread(_prepare, branch, view, action)
        except Exception:  # a missed prediction must never interfere with an actual input
            return None

    return asyncio.create_task(generate())


def take(future, view):
    """Predictions have no latency budget. Drop late work and do normal resolution."""
    if not future or future.cancelled():
        return None
    if not future.done():
        future.cancel()
        performance.count("misses")
        return None
    guess = future.result()
    if not guess:
        return None
    result = guess.resolve(view)
    performance.count("hits" if result else "misses")
    return result
