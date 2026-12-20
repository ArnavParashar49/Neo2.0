"""Offline fixtures for checked formula entry. No system input or real AX elements."""
from __future__ import annotations

import asyncio
import threading
from decimal import Decimal
from types import SimpleNamespace

import pytest

from neo2.core.agent import grid_edit as grid
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext

_GOAL = ("populate column C of this timesheet table with formulas for worked hours times rate, "
         "then enter the overall sum in C4 using a formula and save the workbook")
_VALUES = {
    "A1": "Worked Hours", "B1": "Rate", "C1": "Pay",
    "A2": "3", "B2": "5.50", "C2": "",
    "A3": "4", "B3": "2", "C3": "",
    "A4": "Total", "B4": "", "C4": "",
}


@pytest.mark.parametrize(("words", "symbol", "result"), [
    ("times", "*", "16.50"), ("multiplied by", "*", "16.50"), ("×", "*", "16.50"),
    ("plus", "+", "8.50"), ("minus", "-", "-2.50"), ("divided by", "/", Decimal(3) / Decimal("5.5")),
])
def test_plan_uses_exact_headers_and_generated_arithmetic(words, symbol, result):
    steps = grid.plan(_GOAL.replace("times rate", f"{words} rate"), _VALUES)
    assert [s.expression for s in steps] == [f"=A2{symbol}B2", f"=A3{symbol}B3", "=SUM(C2:C3)"]
    assert steps[0].result == Decimal(result)


def test_other_start_row_mixed_case_and_two_letter_columns():
    goal = "fill column AB with formulas for Base plus Bonus, and add the total in cell AB9"
    cells = {"Y7": "Bonus", "AA7": "BASE", "Y8": "$15.50", "AA8": "2,000", "AB8": "", "AB9": ""}
    steps = grid.plan(goal, cells)
    assert [s.expression for s in steps] == ["=AA8+Y8", "=SUM(AB8:AB8)"]
    assert steps[-1].result == Decimal("2015.50")


@pytest.mark.parametrize("change", [
    {"A1": "Hours"}, {"B1": "Rate per hour"}, {"F1": "Rate"}, {"D1": "Worked Hours"},
    {"A2": "n/a"}, {"A2": "2,5"}, {"A2": "0.5e+3"}, {"A2": "££3"}, {"A2": None},
    {"B3": "=1+2"}, {"B3": ""}, {"C2": " "}, {"C3": "already there"}, {"C4": "0"},
])
def test_rejects_ambiguous_or_nonblank_cells(change):
    assert not grid.plan(_GOAL, {**_VALUES, **change})


@pytest.mark.parametrize(("old", "new"), [
    ("C4", "J4"), ("C4", "C44"), ("C4", "C2"), ("C4", "C4 and another total in C3"),
    ("times rate", "times rate times worked hours"), ("times rate", "times rate but skip row 3"),
    ("times rate", "times worked hours"), ("times rate", "times =HYPERLINK(A1)"),
    ("populate", "do not populate"), ("save the workbook", "save as personal.xlsx"),
    ("save the workbook", "email the results"), ("the workbook", "the workbook then clear column D"),
])
def test_rejects_extra_instructions_and_untrusted_expressions(old, new):
    assert not grid.plan(_GOAL.replace(old, new), _VALUES)


def test_rejects_zero_divisor():
    assert not grid.plan(_GOAL.replace("times rate", "divided by rate"), {**_VALUES, "B3": "0"})


@pytest.fixture
def scene(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    path = tmp_path / "Hours.xlsx"
    path.write_bytes(b"synthetic")
    fields = {key: SimpleNamespace(ref={"AXValue": value, "AXTitle": key, "AXRole": "AXTextField"},
                                  value=value, enabled=True, title=key, role="AXTextField", subrole="")
              for key, value in _VALUES.items()}
    state = SimpleNamespace(cursor="A1", events=[], fields=fields, path=path)
    state.bound = SimpleNamespace(pid=3, app="Workbook", ref={"AXDocument": path.as_uri()}, valid=lambda: True,
                                  focus=lambda: fields[state.cursor].ref)
    monkeypatch.setattr(grid.background, "current", lambda: state.bound)
    monkeypatch.setattr(grid.ax, "_attrs", lambda ref, names: {k: ref.get(k) for k in names})
    monkeypatch.setattr(grid.ax, "_attr", lambda ref, name: ref.get(name))
    monkeypatch.setattr(grid.ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(grid.ax, "secure", lambda ref: bool(ref.get("private")))
    monkeypatch.setattr(grid.ax, "visible_controls", lambda *a, **kw: list(fields.values()))
    monkeypatch.setattr(grid.gates, "_needs_input", lambda: None)

    async def safe(*args):
        return ""

    monkeypatch.setattr(grid.gates, "_return_runs_or_sends", safe)

    def hotkey(key):
        state.events.append(key)
        col, row = state.cursor
        if key == "cmd+s":
            state.path.write_bytes(b"saved")
        elif key == "right":
            state.cursor = chr(ord(col) + 1) + row
        elif key == "down":
            state.cursor = col + str(int(row) + 1)
        else:
            assert key == "return"
            current = fields[state.cursor]
            current.ref["AXValue"] = current.value = {"C2": "16.50", "C3": "8", "C4": "24.50"}[state.cursor]
            if row != "4":
                state.cursor = col + str(int(row) + 1)

    def type_text(text):
        state.events.append(text)
        fields[state.cursor].ref["AXValue"] = text

    monkeypatch.setattr(grid.inp, "hotkey", hotkey)
    monkeypatch.setattr(grid.inp, "type_text", type_text)
    return state


async def run(scene, goal=_GOAL, *, words="", taint=False, trusted=True):
    words = words or f"In {scene.bound.app}, {goal}."
    ctx = ToolContext(user_text=words, taint=["web"] if taint else [], extras={USERS_WORDS: words})
    source = Registry()
    if trusted:
        for name in ("hotkey", "type_text"):
            source.register(RegisteredTool(name, "", {}, lambda *_: pytest.fail("unexpected tool")))
    return await grid.perform(goal, ctx, source, "fake", scene.bound)


@pytest.mark.parametrize("save", [True, False])
async def test_enter_only_verified_formula_and_optional_save(scene, save):
    result = await run(scene, _GOAL if save else _GOAL.split(" and save")[0])
    assert result.stopped == "done" and "24.50" in result.text
    assert scene.events == [
        "right", "right", "down", "=A2*B2", "return", "=A3*B3", "return", "=SUM(C2:C3)", "return",
    ] + (["cmd+s"] if save else [])


@pytest.mark.parametrize("case", [
    "different_app", "different_goal", "locked", "edited", "private", "modal", "denied", "tainted",
    "local_link", "wrong_type", "missing_tools", "blocked_return", "disabled", "duplicate",
])
async def test_unsafe_or_unverified_target_never_receives_input(scene, monkeypatch, case):
    words = ""
    if case == "different_app":
        words = f"In Other, {_GOAL}."
    if case == "different_goal":
        words = "In Workbook, " + _GOAL.replace("times rate", "plus rate")
    if case == "locked":
        scene.bound.valid = lambda: False
    if case == "edited":
        scene.bound.ref["AXDocumentEdited"] = True
    if case == "private":
        scene.fields["A1"].ref["private"] = True
    if case == "modal":
        scene.bound.ref["AXModal"] = True
    if case == "denied":
        monkeypatch.setattr(grid.policy, "write_risk", lambda _: "protected")
    if case == "local_link":
        target = scene.path.with_name("other.xlsx")
        scene.path.rename(target)
        scene.path.symlink_to(target)
    if case == "wrong_type":
        scene.bound.ref["AXDocument"] = "https://docs.invalid/sheet.ods"
    if case == "disabled":
        scene.fields["C3"].enabled = False
    if case == "duplicate":
        scene.fields["extra"] = scene.fields["A2"]
    if case == "blocked_return":
        async def risky(*args):
            return "sends"
        monkeypatch.setattr(grid.gates, "_return_runs_or_sends", risky)
    result = await run(scene, words=words, taint=case == "tainted", trusted=case != "missing_tools")
    assert result.stopped == "needs_user" and not scene.events


@pytest.mark.parametrize("interrupt", ["right", "=A2*B2", "return"])
async def test_cancelled_input_worker_cannot_type_commit_or_save_later(scene, monkeypatch, interrupt):
    started, resume, exited = threading.Event(), threading.Event(), threading.Event()
    fn = "type_text" if interrupt.startswith("=") else "hotkey"
    send = getattr(grid.inp, fn)
    enter = grid._enter

    def pause(value):
        send(value)
        if value == interrupt:
            started.set()
            assert resume.wait(2)

    def worker(*args, **kwargs):
        try:
            return enter(*args, **kwargs)
        finally:
            exited.set()

    monkeypatch.setattr(grid.inp, fn, pause)
    monkeypatch.setattr(grid, "_enter", worker)
    task = asyncio.create_task(run(scene))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        so_far = scene.events.copy()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    assert await asyncio.to_thread(exited.wait, 2)
    assert scene.events == so_far and "cmd+s" not in scene.events


async def test_cancel_during_verification_prevents_late_save(scene, monkeypatch):
    started, resume, exited = threading.Event(), threading.Event(), threading.Event()
    verify = grid._fields
    save = grid._save

    def read(bound, cancel):
        fields = verify(bound, cancel)
        if scene.events:
            started.set()
            assert resume.wait(2)
        return fields

    def worker(*args, **kwargs):
        try:
            return save(*args, **kwargs)
        finally:
            exited.set()

    monkeypatch.setattr(grid, "_fields", read)
    monkeypatch.setattr(grid, "_save", worker)
    task = asyncio.create_task(run(scene))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    assert await asyncio.to_thread(exited.wait, 2)
    assert "cmd+s" not in scene.events and scene.path.read_bytes() == b"synthetic"


@pytest.mark.parametrize("case", ["jump", "document_changed", "file_changed", "sheet_opened"])
async def test_navigation_aborts_on_any_interference(scene, monkeypatch, case):
    send = grid.inp.hotkey

    def disrupt(key):
        send(key)
        if case == "jump":
            scene.cursor = "C1"
        if case == "document_changed":
            scene.bound.ref["AXDocument"] = scene.path.with_name("another.xlsx").as_uri()
        if case == "file_changed":
            scene.path.write_bytes(b"external changes")
        if case == "sheet_opened":
            scene.bound.ref["AXSheets"] = [object()]

    monkeypatch.setattr(grid.inp, "hotkey", disrupt)
    result = await run(scene)
    assert result.stopped == "needs_user" and scene.events == ["right"]
