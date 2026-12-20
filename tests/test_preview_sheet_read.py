"""Bound document questions, using synthetic containers and offline window doubles."""
import io
import threading
import zipfile
from types import SimpleNamespace

import pytest

from neo2.core.agent import sheet_read as sr
from neo2.core.agent.registry import USERS_WORDS, ToolContext

DATA = """Runner,Pool,Class,State,Minutes
A1,West,Relay,Accepted,7.75
A2,East,Relay,Accepted,8
A3,West,Relay,Pending,4
A4,West,Relay,Accepted,12
A5,West,Open,Accepted,15
A6,West,Relay,Accepted,5.25
"""
GOAL = ("Compare the races in this regional calendar. List accepted West relay runners by ID from "
        "shortest to longest race with minutes, total their minutes and show the gap to 30. Keep this file untouched.")
ROWS = [line.split(",") for line in DATA.splitlines()]


def package(**files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for part, body in files.items():
            z.writestr(part, body)
    return out.getvalue()


def xlsx(*, state="visible", target="worksheets/sheet7.xml", change=None):
    sheet_ns = sr._SHEET[1:-1]
    strings, lines = [], []
    for i, row in enumerate(ROWS, 1):
        cells = []
        for col, value in zip("ABCDE", row, strict=True):
            ref = col + str(i)
            if i == 1:
                cell = f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'
            elif col == "E":
                cell = f'<c r="{ref}"><v>{value}</v></c>'
            else:
                cell = f'<c r="{ref}" t="s"><v>{len(strings)}</v></c>'
                strings.append(f"<si><t>{value}</t></si>")
            cells.append(cell)
        lines.append(f'<row r="{i}">{"".join(cells)}</row>')
    sheet = f'<worksheet xmlns="{sheet_ns}"><sheetData>{"".join(lines)}</sheetData></worksheet>'
    if change:
        assert change[0] in sheet
        sheet = sheet.replace(*change)
    return package(**{
        "xl/workbook.xml": (f'<workbook xmlns="{sheet_ns}" xmlns:r="{sr._REL[1:-1]}"><sheets>'
                            f'<sheet state="{state}" r:id="ref4"/></sheets></workbook>'),
        "xl/_rels/workbook.xml.rels": (f'<Relationships><Relationship Id="ref4" Target="{target}" '
                                        f'Type="{sr._REL[1:-1]}/worksheet"/></Relationships>'),
        "xl/worksheets/sheet7.xml": sheet,
        "xl/sharedStrings.xml": f'<sst xmlns="{sheet_ns}">{"".join(strings)}</sst>',
    })


def ods():
    body = []
    for row in ROWS:
        cells = "".join(f'<t:table-cell o:value-type="string"><x:p>{v}</x:p></t:table-cell>' for v in row)
        body.append(f"<t:table-row>{cells}</t:table-row>")
    return (f'<o:document-content xmlns:o="{sr._OFFICE[1:-1]}" xmlns:t="{sr._TABLE[1:-1]}" '
            f'xmlns:x="{sr._TEXT[1:-1]}"><o:body><o:spreadsheet><t:table>{"".join(body)}</t:table>'
            '</o:spreadsheet></o:body></o:document-content>').encode()


@pytest.mark.parametrize("suffix,body", [
    (".csv", DATA.encode("utf-8-sig")), (".tsv", DATA.replace(",", "\t").encode()),
    (".XLSX", xlsx()), (".fods", ods()), (".ods", package(**{"content.xml": ods()})),
])
def test_formats_derive_the_same_result(suffix, body):
    rows = sr.parse(body, suffix)
    assert rows == ROWS
    assert sr.answer(GOAL, rows) == (
        "3 matching rows. A6 (5.25 minutes), A1 (7.75 minutes), A4 (12 minutes). Total 25 minutes. 5 minutes short of 30."
    )


def test_other_headers_and_a_second_numeric_column():
    rows = sr.parse(b"Depot,Area,Cost,Orders\nAspen,Valley,8,12\nFig,Valley,14,4\nPalm,Lake,8,1", ".csv")
    answer = sr.answer("Show valley depots by cost descending, sum the cost against 20", rows)
    assert answer.index("Fig") < answer.index("Aspen")
    assert "22 cost" in answer and "2 cost above 20" in answer
    assert sr.answer("How many valley depots", rows) == "2 matching rows."
    assert not sr.answer("List valley depots, total the values", rows)


@pytest.mark.parametrize("goal", [
    "List West or East runners by minutes ascending", "Calculate the median minutes", "List unknown relay runners",
    "List relay runners and delete the rest", "List West runners except open", "Compare the sum excluding West",
    "List relay runners and save it", "List accepted pending runners", "List the top 2 runners", "List all over 10",
])
def test_incomplete_or_conflicting_request(goal):
    assert not sr.answer(goal, ROWS)


@pytest.mark.parametrize("suffix,body", [
    (".csv", b"A,B,C\nBob,1"), (".csv", b"A,a\n1,2"), (".csv", b"A,B\n=XYZ,54"),
    (".csv", b"A,B\n1,\n2,3"), (".xlsx", xlsx(state="veryHidden")), (".xlsx", xlsx(target="../wrong.xml")),
    (".xlsx", xlsx(change=('<row r="2">', '<row r="2" hidden="1">'))),
    (".xlsx", xlsx(change=('<c r="E2">', '<c r="E2"><f>99</f>'))),
    (".xlsx", xlsx(change=('<c r="C4"', '<c r="D4"'))),
    (".xlsx", xlsx(change=('<c r="E2">', '<c r="E2" s="4">'))),
    (".xlsx", xlsx(change=("<sheetData>", '<cols><col hidden="true"/></cols><sheetData>'))),
    (".fods", b'<!DOCTYPE a [<!ENTITY b "x">]><a>&b;</a>'),
    (".fods", ods().replace(b"<t:table-row>", b'<t:table-row t:visibility="collapse">')),
    (".ods", package(**{"content.xml": b" " * (sr._LIMIT + 1)})),
    (".csv", (b"A,B\n" + b"x,2\n" * sr._ROWS)),
])
def test_hidden_incomplete_or_unsafe_tables_are_rejected(suffix, body):
    with pytest.raises(sr.UnsafeTable):
        sr.parse(body, suffix)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    path = tmp_path / "Schedule.xlsx"
    path.write_bytes(xlsx())
    ref = {"AXDocument": path.as_uri(), "AXTitle": path.stem}
    bound = SimpleNamespace(valid=lambda: True, app="Workbook Editor", ref=ref)
    monkeypatch.setattr(sr.ax, "_attrs", lambda ref, _: dict(ref))
    monkeypatch.setattr(sr.background, "current", lambda: bound)
    monkeypatch.setattr(sr.gates, "_taint", lambda c, k: c.taint.append(k))
    return bound, path


@pytest.mark.parametrize("issue", ["valid", "secret", "unsaved", "sheet", "link", "swap", "redirect", "no-url"])
async def test_checked_local_read(scene, monkeypatch, issue):
    bound, path = scene
    saved = path.read_bytes()
    if issue == "secret":
        monkeypatch.setattr(sr.file_actions.policy, "is_secret", lambda path: True)
    if issue == "unsaved":
        bound.ref["AXEdited"] = True
    if issue == "sheet":
        bound.ref["AXSheets"] = ["cover"]
    if issue == "link":
        alias = path.with_name("symlink.xlsx")
        alias.symlink_to(path)
        bound.ref["AXDocument"] = alias.as_uri()
    if issue == "no-url":
        bound.ref.pop("AXDocument")
    if issue in {"swap", "redirect"}:
        def changed(*_):
            if issue == "swap":
                path.write_bytes(b"replaced")
            else:
                bound.ref["AXDocument"] = path.with_name("another.xlsx").as_uri()
            return "stale"
        monkeypatch.setattr(sr, "answer", changed)
    words = f"In {bound.app}, {GOAL}"
    ctx = ToolContext(user_text=words, extras={USERS_WORDS: words})
    result = await sr.perform(GOAL, ctx, {"read_file"}, "sample", bound)
    if issue == "valid":
        assert result.stopped == "done" and "Total 25" in result.text and ctx.taint == ["read_file"]
    elif issue == "no-url":
        assert result is None
    else:
        assert result.stopped == "needs_user" and "stale" not in result.text
    if issue != "swap":
        assert path.read_bytes() == saved


def test_cancellation_before_read(scene):
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(sr.UnsafeTable):
        sr._inspect(GOAL, scene[0], cancel=cancelled)


@pytest.mark.parametrize("issue", ["origin", "wrong", "tainted", "other", "denied", "task"])
async def test_skip_unauthorized_questions(scene, issue, monkeypatch):
    bound, _ = scene
    words = f"In {bound.app}, {GOAL}"
    ctx = ToolContext(user_text=words, extras={} if issue == "origin" else {USERS_WORDS: words})
    source = {"read_file"}
    if issue == "wrong":
        ctx.user_text = "read a spreadsheet"
    if issue == "tainted":
        ctx.taint.append("screen")
    if issue == "other":
        bound.app = "other"
    if issue == "denied":
        source = set()
    monkeypatch.setattr(sr, "_inspect", lambda *a, **kw: pytest.fail("unexpected read"))
    assert await sr.perform("List totals" if issue == "task" else GOAL, ctx, source, "sample", bound) is None
