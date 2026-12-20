"""Plain-text transformations use one selection in a simulated document."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from neo2.core.agent import text_edits as edit
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool, Registry, ToolContext
from neo2.core.tools.computer import ax, background, gates

CLEAN = "trim whitespace from each line, remove blank lines, remove duplicate lines, and sort the lines alphabetically"
COMPOUND = 'replace all "North" with "East" then replace "A1" with "B2" and join the lines with ", "'


@pytest.mark.parametrize(("words", "before", "after"), [
    (CLEAN, "B \n\n a\nB\n A \n", "a\nA\nB\n"),
    (COMPOUND, "North\nA1\nNorth", "East, B2, East"),
    ('replace all "X, then Y" with "Paul and Ana" and join lines with "; "', "X, then Y\nZ", "Paul and Ana; Z"),
    ('sort unique lines then format the lines as a bulleted list', "z\na\nz", "• a\n• z"),
    ('sort the lines descending then number the lines', "甲\né\nABC\n", "1. 甲\n2. é\n3. ABC\n"),
    ('prefix each line with "[" and suffix each line with "]"', "a\nb", "[a]\n[b]"),
    ('convert the text to uppercase and reverse the lines', "alpha\nbeta", "BETA\nALPHA"),
    ('replace all “@0” with “@1”', "@0#@0", "@1#@1"),
    ('sort lines and replace "a" with "b"', "a a\nz", None),
    ('sort lines and replace "a" with "b"', "cat\nz", None),
    (COMPOUND, "North\nA2\nNorth", None),
    (CLEAN, "B\nA\0", None),
    (CLEAN, "B\nA\ufffc", None),
    (CLEAN, "\n \n", None),
])
def test_transform(words, before, after):
    assert edit.matches(words)
    assert edit._transform(before, edit._parse(words)) == after


@pytest.mark.parametrize("goal", [
    "sort lines and send", "sort lines except the heading", "sort lines and save as file",
    "do not remove blank lines", "remove blank lines if needed", 'replace "a" with "b"',
    'replace all "a"1 with "b"', 'join lines with "@0" and replace @1 with "s"',
    'join lines with "unterminated', 'replace all "" with "new"', "trim the video",
    "sort lines and " * 15 + "trim lines",
])
def test_no_partial_or_unrelated_operations(goal):
    assert not edit.matches(goal)


@pytest.mark.parametrize(("before", "after"), [
    ("01234", "012345"), ("01234", "001234"), ("xx\nabc", "abc"), ("cat", "C"),
    ("🌱 green\n", "🌱 blue\n"), ("a\nb\nc", "a\nc"),
])
def test_range_preserves_untouched_characters(before, after):
    start, old, new = edit._range(before, after)
    assert old and new
    assert before[start:start+len(old)] == old
    assert before[:start] + new + before[start+len(old):] == after


@pytest.fixture
def doc(monkeypatch):
    text = "  beta \nalpha\nbeta\n"
    item = ax.Element("a", "AXTextArea", "", text, 0, 0, 200, 90, visible=(0, 0, 200, 90), ref=object())
    target = SimpleNamespace(app="Paper", pid=15, ref=object(), owns=lambda x: x is item.ref, valid=lambda: True)
    state = SimpleNamespace(target=target, items=[item], writes=[], change="", cancel=Event(),
                            attrs={"AXValue": text, "AXRole": item.role, "AXNumberOfCharacters": len(text)},
                            win={"AXDocument": "file:///tmp/document.txt"})
    monkeypatch.setattr(background, "current", lambda: target)
    monkeypatch.setattr(ax, "visible_controls", lambda *a, **kw: state.items)
    monkeypatch.setattr(ax, "secure", lambda _: False)
    monkeypatch.setattr(ax, "_attrs", lambda ref, keys: state.win)
    monkeypatch.setattr(ax, "_attr", lambda ref, key: state.attrs.get(key))
    monkeypatch.setattr(ax.AS, "AXUIElementIsAttributeSettable", lambda *_: (0, True))
    monkeypatch.setattr(edit.wait, "until_sync", lambda fn, *a, **kw: fn())

    def write(ref, key, value):
        assert ref is item.ref
        state.writes.append(key)
        if key == "AXSelectedTextRange":
            state.attrs[key] = value
            start, size = ax._text_range(value)
            state.attrs["AXSelectedText"] = text[start:start+size]
            if state.change == "concurrent":
                state.attrs["AXValue"] = "User edit"
            if state.change == "switched":
                state.win["AXDocument"] = "file:///tmp/other.txt"
            if state.change == "cancel":
                state.cancel.set()
        elif key == "AXSelectedText":
            start, size = ax._text_range(state.attrs["AXSelectedTextRange"])
            if state.change != "ignored":
                state.attrs["AXValue"] = text[:start] + value + text[start+size:]
        return 0

    monkeypatch.setattr(ax, "set_attribute", write)
    return state


@pytest.mark.parametrize("change", ["concurrent", "switched", "cancel", "ignored", "ok"])
def test_one_input_only_after_stable_selection(doc, change):
    doc.change = change
    args = edit._prepare(doc.target, edit._parse(CLEAN), cancel=doc.cancel)
    result = edit._apply(doc.target, *args, cancel=doc.cancel)
    assert result.startswith("Error") == (change != "ok")
    assert doc.writes.count("AXSelectedText") == int(change in {"ignored", "ok"})
    assert "AXValue" not in doc.writes
    if change == "ok":
        assert doc.attrs["AXValue"] == "alpha\nbeta\n"


@pytest.mark.parametrize("reason", ["web", "ambiguous", "modal", "partial", "remote", "sensitive"])
def test_block_unsafe_document(monkeypatch, doc, reason):
    if reason == "web":
        doc.items.append(SimpleNamespace(role="AXWebArea", subrole=""))
    if reason == "ambiguous":
        doc.items *= 2
    if reason == "modal":
        doc.win["AXModal"] = True
    if reason == "partial":
        doc.attrs["AXNumberOfCharacters"] = 820
    if reason == "remote":
        doc.win["AXDocument"] = "https://example.org/"
    if reason == "sensitive":
        monkeypatch.setattr(ax, "secure", lambda ref: True)
    assert not edit._prepare(doc.target, edit._parse(CLEAN), cancel=doc.cancel)
    assert not doc.writes


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["wrong-app", "different-request", "taint", "shell", "ok"])
async def test_perform_requires_direct_request_and_safe_editor(doc, monkeypatch, mode):
    from neo2.core.tools.computer import tools_ax

    bus = AsyncMock()
    monkeypatch.setattr(edit, "bus", lambda: bus)
    monkeypatch.setattr(gates, "_needs_input", lambda: "")
    monkeypatch.setattr(gates, "_off_limits_el", AsyncMock(return_value=False))
    monkeypatch.setattr(tools_ax, "_one_line_only", AsyncMock(return_value=mode == "shell"))
    app = "Another" if mode == "wrong-app" else doc.target.app
    words = f"In {app}, " + ("sort lines" if mode == "different-request" else CLEAN)
    ctx = ToolContext(user_text=words, extras={USERS_WORDS: words}, taint=["mail"] if mode == "taint" else [])
    source = Registry()
    source.register(RegisteredTool("ax_set_value", "", {}, AsyncMock()))
    result = await edit.perform(CLEAN, ctx, source, "task", doc.target)
    assert bool(doc.writes) == (mode == "ok")
    assert bool(result.question) == (mode != "ok")
    if mode == "ok":
        assert bus.tool_start.await_args.args[1] == {"steps": 4}
