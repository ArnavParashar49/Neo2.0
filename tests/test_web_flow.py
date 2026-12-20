"""Cross-layout web task planning. Pure synthetic views, no live input or model calls."""
from dataclasses import replace
from itertools import count

import pytest

from neo2.core.agent import ui_intent as ui
from neo2.core.agent import web_flow as web
from neo2.core.tools.computer import ax

SITE = "https://library.example.org/"
ids = count()


def el(role, title="", value="", *, x=5, y=15, href=None, **kw):
    box = x, y, 64, 22
    return ax.Element("e" + str(next(ids)), "AX" + role, title, value, *box,
                      ref=href, visible=box, **kw)


def view(*items, url=SITE, menu=()):
    return ui.View(list(items), url=url, menu=tuple(menu))


@pytest.fixture(autouse=True)
def attrs(monkeypatch):
    monkeypatch.setattr(ax, "_attr", lambda ref, key: ref if key == "AXURL" else None)


@pytest.mark.parametrize("query,credit", [("Midsummer Wind", "G. Roe"), ("Cloud and Sea", "A River")])
def test_search_credits_and_verify_detail(query, credit):
    flow = web.parse(f"Use the search bar to look up {query} by {credit}, then open a result and show its formats.")
    box = el("TextField", "Search the collection")
    submit = el("Button", "Find")
    action = flow.decide(view(box, submit))
    assert action.element is box and action.value == query
    assert flow.index == 0
    flow.accepted()
    assert isinstance(flow.decide(view(box, submit)), ui.Wait)
    assert flow.decide(view(replace(box, value=query), submit)).element is submit
    flow.accepted()
    matching = el("Link", f"{query} {credit} 25 ratings", href=SITE + "show")
    results = view(
        el("Link", f"{query} — an adaptation {credit}", href=SITE + "play"),
        el("Link", f"{query} {credit} 12 ratings", href=SITE + "item"),
        el("Link", f"{query} {credit} 55 ratings", href="https://other.invalid/"),
        matching, url=SITE + "list",
    )
    assert flow.decide(results).element == matching
    assert flow.pending_url == matching.ref
    flow.accepted()
    assert isinstance(flow.decide(results), ui.Wait)
    assert isinstance(flow.decide(view(
        el("Heading", query), el("StaticText", credit), el("Link", "Read HTML"), el("Link", "Get PDF"),
        url=matching.ref)), ui.Done)


def test_budget_limit_comes_from_instruction_and_product_page_must_match():
    flow = web.parse("Find a red notebook under £14.50. Pick one and tell me the price.")
    box = el("SearchField", "Search", value="red notebook", focused=True)
    enter = flow.decide(view(box))
    assert isinstance(enter, web.Enter) and enter.call("k", 4).args == {"keys": "return"}
    flow.accepted()
    target = el("Link", "Pearl red notebook £9.50", href=SITE + "product")
    assert flow.decide(view(
        el("Button", "Accept"),
        el("Link", "Red notebook £14.50", href=SITE + "same"),
        el("Link", "Blue notebook £5", href=SITE + "blue"),
        el("Link", "Buy red notebook £6", href=SITE + "unsafe"),
        el("Link", "Red notebook $2", href=SITE + "wrong-region"),
        target, url=SITE + "search",
    )).element is target
    flow.accepted()
    title = el("Heading", "Pearl red notebook")
    assert isinstance(flow.decide(view(title, el("StaticText", "£17.99"), url=target.ref)), ui.Wait)
    result = flow.decide(view(title, el("StaticText", "£9.50"), url=target.ref))
    assert result.text == "Pearl red notebook — £9.50."


def test_prices_separate_from_links_and_detail_heading_requires_matching_product():
    flow = web.parse("Look up a green scarf under €20 and choose a result to show me its price.")
    box = el("SearchField", "Search", value="green scarf", focused=True)
    assert isinstance(flow.decide(view(box)), web.Enter)
    flow.accepted()
    candidate = el("Link", "Juniper green scarf", x=145, href=SITE + "juniper")
    action = flow.decide(view(
        el("Link", "Pine green scarf", href=SITE + "pine"), el("StaticText", "€48", y=42),
        candidate, el("StaticText", "€16.50", x=145, y=42), url=SITE + "list",
    ))
    assert action.element is candidate
    flow.accepted()
    detail = [el("StaticText", "green scarf"), el("StaticText", "€16.50")]
    assert isinstance(flow.decide(view(el("Heading", "Pine"), *detail, url=candidate.ref)), ui.Wait)
    assert "Juniper" in flow.decide(view(el("Heading", "Juniper"), *detail, url=candidate.ref)).text


def test_search_can_submit_nonempty_unfocused_field_and_pair_linked_results():
    flow = web.parse("Find a garden stool below ₹450 and open its details.")
    field = el("ComboBox", "Search for items", value="garden stool", focused=False)
    assert isinstance(flow.decide(view(field)), web.Enter)
    flow.accepted()
    photo = el("Link", "A garden stool on the patio", href=SITE + "fern")
    title = el("Link", "Fern seat", y=50, href=photo.ref)
    price = replace(el("StaticText", "₹390", y=83), w=190)
    other = replace(title, ref=SITE + "different")
    # Just after submission this could still be a suggestion on the original page.
    assert isinstance(flow.decide(view(photo, title, price)), ui.Wait)
    flow.started -= 1.8
    assert isinstance(flow.decide(view(photo, other, price)), ui.Wait)
    assert flow.decide(view(photo, title, price)).element is photo
    flow.accepted()
    assert "₹390" in flow.decide(view(el("Heading", "Fern seat"), price, url=title.ref)).text


def test_scrolling_requires_a_verified_page_and_current_format_links(monkeypatch):
    flow = web.parse("Search for Harbor by N. Vale and open the details and show formats.")
    box = el("SearchField", "Search", value="Harbor", focused=True)
    assert isinstance(flow.decide(view(box)), web.Enter)
    flow.accepted()
    candidate = el("Link", "Harbor N. Vale", href=SITE + "entry")
    assert flow.decide(view(candidate)).element is candidate
    flow.accepted()
    monkeypatch.setattr(flow, "loading", lambda *_: False)
    formats = [el("Link", "HTML5"), el("Link", "EPUB2")]
    assert isinstance(flow.decide(view(*formats, url=candidate.ref)), ui.Wait)
    first = view(el("Heading", "Harbor N. Vale"), el("StaticText", "PDF and MP3"), url=candidate.ref)
    scroll = flow.decide(first)
    assert isinstance(scroll, web.Scroll) and scroll.call("k", 1).args["id"] == "k"
    assert flow.scrolls == 0
    flow.accepted()
    assert flow.scrolls == 1
    assert isinstance(flow.decide(view(*formats, url=candidate.ref)), ui.Done)


def test_hours_follow_visible_section_verify_days():
    flow = web.parse("Open the Branches link to see Riverview Library hours. "
                     "When does it close on Thursdays and which day is it closed?")
    link = el("Link", "Branches", href=SITE + "branches")
    assert flow.decide(view(link)).element is link
    flow.accepted()
    content = [el("Heading", "Riverview Library", y=6)]
    for i, day in enumerate(web._DAYS):
        y = 60 + 42 * i
        content += [el("StaticText", day.title(), y=y),
                    el("StaticText", "Closed" if i == 1 else "8:15 am–7 pm", x=150, y=y)]
    result = flow.decide(view(*content, url=link.ref))
    assert isinstance(result, ui.Done)
    assert "7 pm" in result.text and "Tuesday" in result.text
    assert not isinstance(flow.decide(view(*content[:-2], url=link.ref)), ui.Done)


def test_schedule_continues_when_rows_are_below_the_fold(monkeypatch):
    flow = web.parse("Select the Info section to find South Pool opening hours. "
                     "When does it open on Sundays and which day is closed?")
    monkeypatch.setattr(flow, "loading", lambda *_: False)
    link = el("Link", "Info", href=SITE + "info")
    assert flow.decide(view(link)).element is link
    flow.accepted()
    rows = [el("StaticText", day.title() + (" closed" if i == 3 else " 9 am–4 pm"), y=70 + i * 35)
            for i, day in enumerate(web._DAYS)]
    first = view(el("Heading", "South Pool"), *rows[:4], url=link.ref)
    assert isinstance(flow.decide(first), web.Scroll)
    flow.accepted()
    result = flow.decide(view(*rows[3:], url=link.ref))
    assert "9 am" in result.text and "Thursday" in result.text


def test_follow_nested_menu_then_jump_to_schedule(monkeypatch):
    flow = web.parse("Use the Recreation menu to view Pine Rink hours. When does it close on Monday?")
    monkeypatch.setattr(flow, "loading", lambda *_: False)
    opener = el("Button", "Recreation")
    topic = el("Link", "Outdoor recreation", href=SITE + "winter")
    jump = el("Button", "Opening hours and tickets")
    for button in (opener, topic, jump):
        assert flow.decide(view(button, url=topic.ref if button is jump else SITE)).element is button
        flow.accepted()
    answer = flow.decide(view(el("Heading", "Pine Rink"), el("StaticText", "Monday 8am–1pm"), url=topic.ref))
    assert "1pm" in answer.text


@pytest.mark.parametrize("named", [True, False])
def test_repartition_by_caption_and_financial_readback(named):
    flow = web.parse("Divide a €54 check plus 10 percent gratuity between 2 guests. Show each amount.")
    items = [el("Button", "Clear"), el("TextField", "Search", x=600, y=12)]
    units = [("Number of guests", "2"), ("Subtotal", "54"), ("Gratuity", "10")]
    for i, (label, _) in enumerate(units):
        y = 52 + i * 34
        if not named:
            items.append(el("StaticText", label, y=y))
        items.append(el("TextField", label if named else "", "1", x=108, y=y))
    button = el("Button", "Compute", y=178)
    items.append(button)
    for _ in range(len(units)):
        action = flow.decide(view(*items))
        assert action.element.role == "AXTextField"
        i = (action.element.y - 52) // 34
        assert action.value == units[i][1]
        items[items.index(action.element)] = replace(action.element, value=action.value)
        flow.accepted()
    assert flow.decide(view(*items)).element is button
    flow.accepted()
    assert isinstance(flow.decide(view(*items, el("StaticText", "€59.40"))), ui.Wait)
    result = flow.decide(view(el("StaticText", "€59.40"), el("StaticText", "€29.70")))
    assert "€59.40" in result.text and "€29.70" in result.text


def test_do_not_combine_different_calculator_forms():
    flow = web.parse("Split a $50 bill with 12% tip for four people.")
    items = [
        el("TextField", "Price", y=25), el("Button", "Calculate", y=66),
        el("TextField", "Tip %", y=100), el("TextField", "People", y=130), el("Button", "Calculate", y=168),
    ]
    assert not isinstance(flow.decide(view(*items)), web.Action)


def test_multiple_views_route_requires_matching_travel_mode_and_both_endpoints():
    flow = web.parse("Show cycling directions from East Station to Hill Park. Show the distance.")
    toolbar = el("Link", "Directions", href=SITE + "map")
    assert flow.decide(view(toolbar)).element == toolbar
    flow.accepted()
    start, end = el("TextField", "Origin"), el("TextField", "Destination")
    menu, go = el("PopUpButton", "", "Car"), el("Button", "Go")
    assert flow.decide(view(start, end, menu, go, url=toolbar.ref)).element is menu
    flow.accepted()
    mode = el("MenuItem", "Bike via greenways")
    assert flow.decide(view(start, end, menu, go, menu=[el("MenuItem", "Foot"), mode])).element is mode
    flow.accepted()
    option = replace(menu, value=mode.title)
    action = flow.decide(view(start, end, option, go))
    assert action.element is start and action.value == "East Station"
    flow.accepted()
    start = replace(start, value=action.value)
    action = flow.decide(view(start, end, option, go))
    assert action.element is end and action.value == "Hill Park"
    flow.accepted()
    end = replace(end, value=action.value)
    assert flow.decide(view(start, end, option, go)).element is go
    flow.accepted()
    assert isinstance(flow.decide(view(start, end, option, go, el("StaticText", "2 km"))), ui.Wait)
    trip = el("StaticText", "Distance: 3.2 km. Time: 19 min")
    assert isinstance(flow.decide(view(start, end, menu, trip)), ui.Wait)
    assert "3.2 km" in flow.decide(view(start, end, option, trip)).text
    details = [el("StaticText", "Distance:"), el("StaticText", "2.7 km", x=72)]
    assert "2.7 km" in flow.decide(view(start, end, option, *details)).text
    duration = el("StaticText", "15 minutes · 1.6 miles")
    assert "1.6 miles" in flow.decide(view(start, end, option, duration)).text


@pytest.mark.parametrize(("x", "y", "valid"), [(67, 15, True), (68, 16, True), (49, 15, False), (70, 39, False)])
def test_nearby_distance_must_share_a_baseline(x, y, valid):
    labels = [el("StaticText", "Length: "), el("StaticText", "8.1mi", x=x, y=y)]
    assert web._route_distance(labels) == ("8.1mi" if valid else None)


def test_retry_only_one_unresolved_endpoint_after_an_expanded_address():
    flow = web.parse("Show walking directions from Pier Theatre in Cork to Hill Park.")
    flow.state = "route"
    flow.entered = {0, 1}
    flow.committed = {0, 1}
    start, end = el("TextField", "Origin", flow.endpoints[0]), el("TextField", "Destination", flow.endpoints[1])
    mode = el("RadioButton", "Walking", "1")
    assert isinstance(flow.decide(view(start, end, mode)), ui.Wait)
    flow.started -= 2
    assert isinstance(flow.decide(view(start, end, mode)), ui.Wait)
    assert isinstance(flow.decide(view(start, replace(end, value="Hill Park, West, York"), mode)), ui.Wait)
    dest = replace(end, value="Hill Park, South, Cork")
    retry = flow.decide(view(start, dest, mode))
    assert isinstance(retry, web.Enter) and retry.element is start
    flow.accepted()
    flow.started -= 2
    assert isinstance(flow.decide(view(start, dest, mode)), ui.Wait)
    leg = el("StaticText", "Distance 1.2 km")
    assert isinstance(flow.decide(view(replace(start, value="Pier Theatre, Quay, Cork"), dest, mode, leg)), ui.Done)


def test_icon_radio_label_association_and_implicit_route_submission(monkeypatch):
    flow = web.parse("Get driving directions from West Hill to Cedar Lane.")
    monkeypatch.setattr(flow, "loading", lambda *_: False)
    def attrs(ref, names):
        data = {"AXTitleUIElement": "associated"} if ref == "icon" else {"AXHelp": "Driving"}
        return {key: data.get(key) for key in names}
    monkeypatch.setattr(ax, "_attrs", attrs)
    selector = el("RadioButton", value="0", href="icon")
    origin, dest = el("TextField", "Start"), el("TextField", "End")
    assert flow.decide(view(selector, origin, dest)).element is selector
    flow.accepted()
    selector = replace(selector, value="1")
    assert flow.decide(view(selector, origin, dest)).value == "West Hill"
    flow.accepted()
    origin = replace(origin, value="West Hill")
    result = flow.decide(view(selector, origin, dest))
    assert isinstance(result, web.Enter) and result.element is origin
    flow.accepted()
    origin = replace(origin, value="West Hill, North Street")
    assert flow.decide(view(selector, origin, dest)).value == "Cedar Lane"
    flow.accepted()
    dest = replace(dest, value="Cedar Lane")
    result = flow.decide(view(selector, origin, dest))
    assert isinstance(result, web.Enter) and result.element is dest


def test_icon_group_uses_current_sibling_caption_over_stale_identifier(monkeypatch):
    flow = web.parse("Find cycling directions from Blue Hill to Plaza Road.")
    icon, group, caption = object(), object(), object()
    selector = el("RadioButton", value="0", href=icon)
    metadata = {icon: {"AXParent": group, "AXDOMIdentifier": "switch_TravelByBike"},
                group: {"AXChildren": [icon, caption]},
                caption: {"AXRole": "AXGroup", "AXTitle": ""}}
    monkeypatch.setattr(ax, "_attr", lambda ref, key: metadata[ref].get(key))
    monkeypatch.setattr(ax, "_attrs", lambda ref, keys: {k: metadata[ref].get(k) for k in keys})
    assert flow._mode(selector)
    metadata[caption]["AXTitle"] = "Drive"
    assert not flow._mode(selector)
    metadata[caption]["AXTitle"] = "Bicycle"
    assert flow._mode(selector)
    metadata[caption]["AXTitle"] = "Bicycle or car"
    assert not flow._mode(selector)


def test_no_submit_form_accepts_only_an_unambiguous_nearby_suggestion():
    flow = web.parse("Find cycling directions from Blue Hill to Plaza Road.")
    selector = el("RadioButton", "Bike", "1")
    origin, dest = el("TextField", "Start"), el("TextField", "End")
    assert flow.decide(view(selector, origin, dest)).value == "Blue Hill"
    flow.accepted()
    origin = replace(origin, value="Blue Hill")
    choice = el("Option", "Blue Hill, Northside", y=53)
    other = el("Option", "Blue Hill, Eastside", y=73)
    assert isinstance(flow.decide(view(selector, origin, dest, choice, other)), ui.Wait)
    assert flow.decide(view(selector, origin, dest, choice)).element is choice
    flow.accepted()
    origin = replace(origin, value=choice.title)
    assert flow.decide(view(selector, origin, dest)).value == "Plaza Road"


def test_combobox_return_reveals_new_submit_button_only_once(monkeypatch):
    flow = web.parse("Find a notebook under €18 and choose one.")
    field = el("ComboBox", "Search", "notebook")
    assert isinstance(flow.decide(view(field)), web.Enter)
    flow.accepted()
    monkeypatch.setattr(flow, "loading", lambda *_: False)
    submit = el("Button", "Search")
    assert flow.decide(view(field, submit)).element is submit
    flow.accepted()
    assert flow.decide(view(field, submit)) is None


@pytest.mark.parametrize("goal, expected", [
    ("Show walking directions from Central Market in Porto to River Walk", ("Central Market, Porto", "River Walk, Porto")),
    ("Get a pedestrian route from Pier in Cardiff to City Hall in Newport", ("Pier, Cardiff", "City Hall, Newport")),
    ("Show walking directions from Gallery in York to North Pier, Leeds", ("Gallery, York", "North Pier, Leeds")),
    ("Get a driving route from Dock in Vancouver to Vista Point", ("Dock, Vancouver", "Vista Point")),
])
def test_locality_is_shared_only_with_unqualified_walking_destinations(goal, expected):
    assert web.parse(goal).endpoints == expected


def test_geocoded_locality_is_required_and_allows_diacritics():
    assert web._contains_place("Art Gallery, Bogota", "Art Gallery, Central Square, Bogotá, West")
    assert not web._contains_place("Art Gallery, Bogota", "Art Gallery, Bogota Street, Wembley")
    assert not web._contains_place("Art Gallery, Bogota", "Art Gallery, New Town")


def test_missing_document_or_domain_change_never_send_fields():
    flow = web.parse("Find a cotton rug below $48 then pick one.")
    box = el("TextField", "Search")
    assert isinstance(flow.decide(view(box, url="")), ui.Wait)
    assert flow.decide(view(box)).value == "cotton rug"
    flow.accepted()
    assert isinstance(flow.decide(view(box, url="https://library.example.org.evil.invalid")), ui.Wait)


@pytest.mark.parametrize("goal", [
    "Find an alarm under €18 and buy it", "Choose the cheapest product and check out",
    "Show directions from Oak to Pine", "Split $30 with a 12% tip among two guests and submit payment",
    "Split a $25.00 bill and charge a credit card", "Open the Support link",
    "Open every item and download it", "Select Accounts, then save", "Find a card with a $25 limit",
])
def test_does_not_take_incomplete_or_risky_workflows(goal):
    assert web.parse(goal) is None
