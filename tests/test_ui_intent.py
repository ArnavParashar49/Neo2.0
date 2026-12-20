"""Portable, user-directed UI operations on generated control trees."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from neo2.core.agent import grounding, screen_task
from neo2.core.agent import ui_intent as ui
from neo2.core.agent.registry import ToolContext
from neo2.core.config import settings
from neo2.core.tools.computer import ax


def item(role, title, value="", **kw):
    return ax.Element(title, "AX" + role, title, value, 10, 20, 54, 16,
                      visible=(10, 20, 54, 16), **kw)


@pytest.fixture
def preview(monkeypatch):
    from neo2.core.tools import load_all

    load_all()
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)


@pytest.mark.parametrize("lead", ["Visit", "Open", "Navigate to", "Go to"])
def test_launch_before_ui_words_in_address(preview, lead):
    url = "https://books.example.net/search/menu/catalog.v2.htm"
    task = grounding.request(f"{lead} {url} and click the Archive link.")
    assert task == grounding.Task("click the Archive link", ("open_url", {"url": url}))


def test_unsupported_url_not_reinterpreted_as_a_current_window_action(preview):
    for url in ["https://a:b@host.invalid/", "https://host.invalid:117/", "https://host.invalid/?key=value"]:
        assert not grounding.request(f"Open {url} and click the Archive link.")


def test_search_and_punctuation(preview):
    task = grounding.request("Open Books and look up hyacinth in the search field.")
    assert task.launch == ("open_app", {"target": "Books"})
    assert ui.parse(task.goal).query == "hyacinth"
    task = grounding.request("In Blank Paper, type Bright sunshine!!")
    typed = []

    async def invoke(name, args, ctx):
        typed.append(args["text"])
        return SimpleNamespace(text="ok", ok=True, staged=False, halt=False)

    asyncio.run(screen_task._literal(task, ToolContext(), SimpleNamespace(invoke=invoke), "local", None))
    assert typed == ["Bright sunshine!!"]


@pytest.mark.parametrize(("url", "allowed"), [
    ("https://www.books.example.net/list/", True),
    ("https://books.example.net/other", False),
    ("https://books.example.net.attacker.invalid/list", False),
    ("http://books.example.net/list", False),
    ("https://books.example.net:999/list", False),
    ("https://user@books.example.net/list", False),
    ("file:///list", False),
])
def test_canonical_destinations(url, allowed):
    assert ui.destination(url, "books.example.net/list") == allowed


def test_link_followed_only_when_route_is_verified(monkeypatch):
    one, two = "https://shop.example.net/guide", "https://help.example.net/garden"
    links = [item("Link", "Guide", ref=one), item("Link", "Gardener’s Tips", ref=two)]
    monkeypatch.setattr(ax, "_attr", lambda ref, name: ref)
    flow = ui.parse("Click the Guide link, then open Gardener's Tips")
    assert flow.decide(ui.View(links)).element is links[0]
    flow.accepted()
    assert isinstance(flow.decide(ui.View(links, two)), ui.Wait)
    assert flow.decide(ui.View(links, one)).element is links[1]
    flow.accepted()
    assert isinstance(flow.decide(ui.View(links, one)), ui.Wait)
    assert isinstance(flow.decide(ui.View(links, two)), ui.Done)


def test_duplicate_links_need_matching_destinations(monkeypatch):
    monkeypatch.setattr(ax, "_attr", lambda ref, name: ref)
    a = item("Link", "Recipes", ref="https://cook.example.net/food")
    b = replace(a, ref="https://cook.example.net/other")
    flow = ui.parse("Open the Recipes link")
    assert isinstance(flow.decide(ui.View([a, b])), ui.Wait)
    assert flow.decide(ui.View([a, a])).element is a


@pytest.mark.parametrize("separator", [". Then ", ",then ", " and then "])
def test_link_sequence_keeps_each_target(separator):
    flow = ui.parse("Open the Plans link" + separator + "open Annual pricing")
    assert [m.label for m in flow.moves] == ["Plans", "Annual pricing"]


def test_explicit_app_delimiter_takes_precedence(preview):
    task = grounding.request("In Paper Edit, type Copy.")
    assert task == grounding.Task("type Copy.", app="Paper Edit")


def test_menu_lookup_requires_one_case_insensitive_match_and_exact_readback():
    selector = item("PopUpButton", "Section")
    option = item("MenuItem", "South Wing")
    flow = ui.parse("Choose south wing from the Section drop down")
    view = ui.View([selector])
    assert flow.decide(view).element is selector
    flow.accepted()
    assert isinstance(flow.decide(replace(view, menu=(option, item("MenuItem", "SOUTH WING")))), ui.Wait)
    assert flow.decide(replace(view, menu=(option,))).element is option
    flow.accepted()
    assert isinstance(flow.decide(ui.View([replace(selector, value="south wing")])), ui.Wait)
    assert isinstance(flow.decide(ui.View([replace(selector, value="South Wing")])), ui.Done)


def test_radio_tab_verifies_it_was_selected():
    tab = item("RadioButton", "Podcasts", "0")
    flow = ui.parse("Switch to the Podcasts tab")
    assert flow.decide(ui.View([tab])).element is tab
    flow.accepted()
    assert isinstance(flow.decide(ui.View([tab])), ui.Wait)
    assert isinstance(flow.decide(ui.View([replace(tab, value="1")])), ui.Done)
    flow = ui.parse("Switch to the Podcasts tab. Leave it stopped")
    assert isinstance(flow.decide(ui.View([replace(tab, value="1")])), ui.Wait)


def test_verified_non_submitting_edits():
    field = item("TextField", "City")
    selector = item("PopUpButton", "Zone")
    menu = item("MenuItem", "East")
    submit = item("Button", "Submit")
    flow = ui.parse("Fill the City field with Green Lake and choose East from the Zone menu")
    view = ui.View([field, selector, submit])
    assert flow.decide(view).value == "Green Lake"
    flow.accepted()
    assert isinstance(flow.decide(view), ui.Wait)
    view.items[0] = replace(field, value="Green Lake")
    assert flow.decide(view).element is selector
    flow.accepted()
    assert isinstance(flow.decide(view), ui.Wait)
    assert flow.decide(replace(view, menu=(menu,))).element is menu
    flow.accepted()
    assert isinstance(flow.decide(view), ui.Wait)
    view.items[1] = replace(selector, value="East")
    assert isinstance(flow.decide(view), ui.Done)


def test_search_needs_content_not_just_a_field():
    flow = ui.parse("Search for jay in the search box")
    field = item("SearchField", "Search")
    button = item("Button", "Search")
    view = ui.View([field, button])
    assert flow.decide(view).value == "jay"
    flow.accepted()
    assert isinstance(flow.decide(view), ui.Wait)
    view.items[0] = replace(field, value="jay")
    assert flow.decide(view).element is button
    flow.accepted()
    assert isinstance(flow.decide(view), ui.Wait)
    assert isinstance(flow.decide(ui.View([item("Heading", "Jay")])), ui.Done)


@pytest.mark.parametrize(("words", "expr", "value"), [
    ("123 plus 34", "123+34", "157"), ("61 minus 25", "61-25", "36"),
    ("17 × 12", "17*12", "204"), ("15 divided by 4", "15/4", "3.75"),
])
def test_numeric_keypad_checks_the_display(words, expr, value):
    flow = ui.parse("Use the keypad to compute " + words)
    buttons = [item("Button", k) for k in "0123456789+-*/="] + [item("Button", "AC")]

    def read(text):
        return flow.decide(ui.View([*buttons, item("StaticText", "", text)]))

    current = "42"
    for key in ["AC", *expr, "="]:
        assert read(current).element.title == key
        flow.accepted()
        current = "" if key == "AC" else (current + key)
        if not current:
            assert isinstance(read("42"), ui.Wait)
            assert read("0").element.title == expr[0]
        elif key == "=":
            assert isinstance(read("98"), ui.Wait)
            assert isinstance(read(value), ui.Done)
        if key == "AC":
            current = "0"
        elif current.startswith("0"):
            current = current[1:]


def test_uncertain_requests_and_incomplete_keypads():
    assert ui.parse("Click the download link unless already installed") is None
    assert ui.parse("Calculate 10 / 0") is None
    assert ui.parse("Describe the selected tab") is None
    flow = ui.parse("Calculate 3 plus 8")
    assert isinstance(flow.decide(ui.View([item("Button", "C")])), ui.Wait)


def test_keypad_requires_complete_cardinals():
    assert ui.parse("Calculate two hundred and thirty-six minus 7").expr == "236-7"
    assert ui.parse("Evaluate four times ninety nine").expr == "4*99"
    assert ui.parse("Calculate one seven plus 8") is None
    assert ui.parse("Calculate seven divided by zero") is None
    assert ui.parse("Calculate three plus four then subtract 5") is None


def test_parser_and_router_agree_on_direct_controls(preview):
    for phrase in ("use the keypad to compute 24 divided by 8", "switch to the Reports tab",
                   "follow the Archive link", "find climbing using the search box"):
        assert ui.parse(phrase)
        task = grounding.request("Open Blue Paper and " + phrase)
        assert task.goal == phrase and task.launch == ("open_app", {"target": "Blue Paper"})
    assert ui.parse("click the last link") is None


def test_stale_form_cannot_continue_after_document_change():
    flow = ui.parse("Fill the Name field with Elm and choose Leaf from the dropdown")
    field = item("TextField", "Name")
    view = ui.View([field, item("PopUpButton", "Type")], "https://example.net/one")
    assert flow.decide(view).element is field
    flow.accepted()
    view.items[0] = replace(field, value="Elm")
    assert isinstance(flow.decide(replace(view, url="https://example.net/two")), ui.Wait)


def test_reissued_ids_do_not_hide_cycles():
    state = SimpleNamespace(local=None, window="panel", tried={}, items=[])
    for i in range(3):
        button = replace(item("Button", "More"), id=str(i))
        state.items = [button, item("StaticText", "", f"00:0{i}")]
        assert screen_task.Planner._cycling(state, "ax_press", {"id": str(i)}, button) == (i == 2)
    state.items.append(item("Heading", "A new screen"))
    assert not screen_task.Planner._cycling(state, "ax_press", {"id": "fresh"}, button)


@pytest.mark.parametrize("target", ["credit", "amount", "account"])
def test_no_keypad_clear_without_full_layout(target):
    buttons = [item("Button", k) for k in "0123456789C"]
    flow = ui.parse("Compute 42 plus 90")
    assert isinstance(flow.decide(ui.View([*buttons, item("TextField", target, "55")])), ui.Wait)


def test_reflow_keeps_source_and_destination_pinned(monkeypatch):
    monkeypatch.setattr(ax, "_attr", lambda ref, name: ref)
    first = item("Link", "Start", ref="https://books.example.net/start")
    second = item("Link", "Index", ref="https://books.example.net/index")
    flow = ui.parse("Click the Start link, then open Index")
    assert flow.decide(ui.View([first])).element is first
    flow.accepted()
    assert flow.decide(ui.View([second], first.ref)).element is second
    moved = replace(second, id="fresh", visible=(60, 90, 54, 16))
    wrong = replace(moved, ref="https://books.example.net/different")
    assert isinstance(flow.decide(ui.View([wrong], first.ref)), ui.Wait)
    assert isinstance(flow.decide(ui.View([moved], wrong.ref)), ui.Wait)
    assert flow.decide(ui.View([moved], first.ref)).element is moved
    flow.accepted()
    assert isinstance(flow.decide(ui.View([moved], second.ref)), ui.Done)


def test_only_retry_rejected_link_before_dispatch_once(monkeypatch):
    win = screen_task.Window("viewer", 42, 10, "doc")
    flow = ui.parse("Open the Index link")
    ctx = ToolContext()
    planner = screen_task.Planner(object(), ctx, "open", win)
    planner.local = flow
    fresh = []
    planner.stream = SimpleNamespace(invalidate=lambda: fresh.append(True))
    monkeypatch.setattr(screen_task, "_front", lambda: win)
    monkeypatch.setattr(screen_task, "_valid", lambda *args: False)
    monkeypatch.setattr(ax, "_attr", lambda ref, name: ref)
    press = planner.guard("ax_press", None)
    for i in range(2):
        el = replace(item("Link", "Index", ref="https://example.net/index"), visible=(i, 8, 30, 12))
        planner.used = False
        planner.controls[el.id] = el
        planner.proposal = flow.decide(ui.View([el]))
        asyncio.run(press({"id": el.id}, ctx))
        assert (planner.proposal is None) == (i == 0)
    assert fresh == [True] and flow.index == planner.actions == 0


def test_tracking_menu_requires_matching_live_selection(monkeypatch):
    control = item("PopUpButton", "Direction", ref=object())
    choice = item("MenuItem", "North", ref=object())
    inline, native, hit, sibling, other = (object() for _ in range(5))
    target = SimpleNamespace(pid=12, focus=lambda: choice.ref, owns=lambda e: e in {control.ref, choice.ref})
    attrs = {
        control.ref: dict(AXValue="North", AXExpanded=True),
        choice.ref: dict(AXParent=inline, AXValue="North"),
        inline: dict(AXChildren=[choice.ref, sibling]),
        sibling: dict(AXValue="South"),
        hit: dict(AXRole="AXMenuItem", AXParent=native, AXTitle="North"),
        native: dict(AXRole="AXMenu", AXChildren=[hit, other]),
        other: dict(AXTitle="South"),
    }
    monkeypatch.setattr(ax, "_attr", lambda ref, name: attrs[ref].get(name))
    monkeypatch.setattr(ax, "_element_at", lambda *args: hit)
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "_point_size", lambda ref: control.visible)
    monkeypatch.setattr(ax, "_action_names", lambda ref: ["AXCancel"])
    monkeypatch.setattr(ax, "pid_of", lambda ref: 12)
    monkeypatch.setattr(ax, "in_system_menu", lambda ref: False)
    monkeypatch.setattr(ax, "popup_owns", lambda *args: True)
    pair = control, choice
    assert ax._tracking_menu(target, pair) is native
    for ref, key, value in [(other, "AXTitle", "East"), (control.ref, "AXValue", "South"),
                            (control.ref, "AXExpanded", False)]:
        with monkeypatch.context() as mod:
            mod.setitem(attrs[ref], key, value)
            assert ax._tracking_menu(target, pair) is None
    with monkeypatch.context() as mod:
        mod.setattr(target, "focus", lambda: sibling)
        assert ax._tracking_menu(target, pair) is None
    monkeypatch.setattr(ax, "in_system_menu", lambda ref: True)
    assert ax._tracking_menu(target, pair) is None


@pytest.mark.parametrize("role", ["Link", "PopUpButton", "TextField"])
def test_partial_control_only_allows_verified_semantic_action(monkeypatch, role):
    win = screen_task.Window("viewer", 42, 10, "doc")
    link = item(role, "Library", ref=object())
    empty = ax.Hit()
    exposed = ax.Hit(pid=42, el=link.ref, window=win)
    monkeypatch.setattr(ax, "pid_of", lambda ref: win.pid)
    monkeypatch.setattr(ax, "_read_text", lambda *a: {"AXRole": link.role})
    monkeypatch.setattr(ax, "_attr", lambda *a: None)
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "_label_words", lambda attrs: link.title)
    monkeypatch.setattr(ax, "_frame_of", lambda attrs: link.visible)
    monkeypatch.setattr(ax, "focused_window", lambda: ("viewer", win))
    monkeypatch.setattr(screen_task, "_at", lambda *args: True)
    monkeypatch.setattr(ax.background, "current", lambda: win)
    monkeypatch.setattr(ax, "hit", lambda x, y: empty if (x, y) == link.center else exposed)
    assert not screen_task._valid(win, link)
    assert screen_task._valid(win, link, True)
    for mismatch in (empty, replace(exposed, window=object()), replace(exposed, pid=2),
                     replace(exposed, sheet="modal"), replace(exposed, el=object())):
        monkeypatch.setattr(ax, "hit", lambda x, y, hit=mismatch: hit)
        assert not screen_task._valid(win, link, True)


def test_detached_menu_accepts_only_its_own_verified_cancel(monkeypatch):
    target = SimpleNamespace(pid=12, require=lambda: None, owns=lambda ref: False)
    menu, pair = object(), (object(), object())
    monkeypatch.setattr(ax.background, "current", lambda: target)
    monkeypatch.setattr(ax, "_tracking_menu", lambda t, v: menu if v == pair else None)
    monkeypatch.setattr(ax, "_same", lambda a, b: a is b)
    monkeypatch.setattr(ax, "secure", lambda ref: False)
    monkeypatch.setattr(ax, "_watch", None)
    monkeypatch.setattr(ax, "pid_of", lambda ref: 12)
    monkeypatch.setattr(ax, "refuse_off_limits", lambda pid: None)
    ax._through("perform", menu, "AXCancel", pair)
    for ref, action, proof in [(menu, "AXPress", pair), (menu, "AXCancel", None),
                               (object(), "AXCancel", pair), (menu, "AXCancel", ())]:
        with pytest.raises(ax.OffLimits):
            ax._through("perform", ref, action, proof)
