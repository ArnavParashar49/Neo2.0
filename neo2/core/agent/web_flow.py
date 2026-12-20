"""Small, verifiable web interactions on the live accessibility tree.

Only the user's words supply values. Page content can evidence an outcome or
locate an action, never authorize a new one. Actions are proposals to the normal
screen-task guard, not keyboard/browser APIs. Missing evidence yields Wait;
an unsupported layout can fall back to the ordinary planner before dispatch.
"""
from __future__ import annotations

import calendar
import re
import time
import unicodedata
from decimal import ROUND_HALF_UP, Decimal

from neo2.core.agent import ui_intent as ui
from neo2.core.agent.control_plan import Action
from neo2.core.decide._objc import pooled
from neo2.core.providers.base import ToolCall
from neo2.core.tools.computer import ax

_FIELDS = {"AXTextField", "AXSearchField", "AXComboBox"}
_LINKS = {"AXLink", "AXButton", "AXMenuButton", "AXPopUpButton", "AXMenuItem", "AXTab"}
_TEXT = {"AXStaticText", "AXHeading", "AXCell"}
_SIDE_EFFECT = re.compile(
    r"\b(accept|agree|add to|cart|basket|subscribe|sign in|sign up|log in|register|checkout|"
    r"donate|buy|pay|order now|share|submit|upload|publish|delete|install|email|send)\b", re.I,
)
_PRICE = re.compile(r"([$€£₹])\s*(\d{1,9}(?:,\d{3})*(?:\s*\.\s*\d{1,2})?)(?![\d.])")
_FORMATS = re.compile(r"\b(?:epub|pdf|kindle|html|plain text|audio|mp3|flac|zip|formats?)"
                      r"(?:\d+(?:\.\d+)*)?\b", re.I)


class Scroll(Action):
    dy = -8

    def call(self, eid, serial):
        return ToolCall(f"ui{serial}", "scroll", {"id": eid, "dy": self.dy})


class Enter(Action):
    def call(self, eid, serial):
        return ToolCall(f"ui{serial}", "hotkey", {"keys": "return"})


def _label(e):
    return (e.title or e.value).strip()


def _norm(e):
    return ui.norm(_label(e))


def _words(s):
    return re.findall(r"\w+", ui.norm(s))


def _phrase(hay, needle):
    return bool(needle) and (" " + " ".join(_words(needle)) + " ") in (" " + " ".join(_words(hay)) + " ")


def _visible(v, roles):
    return sorted((e for e in v.items if e.role in roles and e.visible and e.subrole != "AXSecureTextField"),
                  key=lambda e: (round(e.y / 6), e.x))


def _near(a, b):
    """Prefer a caption on the same row or immediately above this control."""
    horizontal = max(0, a.x - b.x - b.w, b.x - a.x - a.w)
    return 3 * abs(a.center[1] - b.center[1]) + horizontal


def _hint(e):
    """Some icon controls expose their label on a tooltip or an associated caption."""
    if not e.ref:
        return ""
    attrs = ax._attrs(e.ref, ("AXHelp", "AXLabel", "AXTitleUIElement", "AXParent"))
    names = [ax._str(attrs[k]) for k in ("AXHelp", "AXLabel")]
    for key in ("AXTitleUIElement", "AXParent"):
        if node := attrs[key]:
            labels = ax._attrs(node, ("AXTitle", "AXDescription", "AXHelp", "AXLabel"))
            names.extend(ax._str(value) for value in labels.values())
    return ui.norm(" ".join(names))


def _radio_caption(e):
    """Read the adjacent visible label of a custom radio group, when present."""
    if e.ref is None:
        return ""
    parent = ax._attr(e.ref, "AXParent")
    children = list(ax._attr(parent, "AXChildren") or ()) if parent else []
    for current, following in zip(children, children[1:], strict=False):
        if ax._same(current, e.ref):
            label = ax._attrs(following, ("AXRole", "AXTitle", "AXDescription", "AXValue"))
            if label["AXRole"] in {"AXGroup", "AXStaticText", "AXImage"}:
                text = ax._label_words(label) or ax._str(label["AXValue"])
                if text:
                    return text
            break
    # A custom icon's only semantic hint can be a descriptive identifier.
    # Read words only, never query a node by its id or assume a group order.
    info = ax._attrs(e.ref, ("AXDOMIdentifier", "AXIdentifier"))
    raw = " ".join(ax._str(value) for value in info.values())
    return re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", raw)


def _amount(text):
    return Decimal(text.replace(",", "").replace(" ", ""))


def _money(s):
    return [(currency, _amount("".join(value.split()))) for currency, value in _PRICE.findall(s)]


def _same_site(here, there):
    a, b = ui._url(here), ui._url(there)
    if not a or not b or (a[0] == "https" and b[0] != "https"):
        return False
    return b[1] == a[1] or b[1].endswith("." + a[1])


class WebFlow(ui.Steps):
    """State only advances on accepted operations. No repeat press while loading."""
    def __init__(self):
        super().__init__()
        self.origin = self.pending_url = self.last_url = ""
        self.state = self.pending = "start"
        self.started = None
        self.visited = set()
        self.scrolls = 0
        self.pending_scroll = False

    def accepted(self):
        super().accepted()
        if self.pending != self.state:
            self.scrolls = 0
        elif self.pending_scroll:
            self.scrolls += 1
        self.state = self.pending
        self.last_url, self.pending_url = self.pending_url, ""
        if self.last_url:
            self.visited.add(self.last_url)
        self.started = time.monotonic()

    @pooled
    def decide(self, view):
        self.pending_scroll = False
        if not ui._url(view.url) or not view.items:
            return ui.Wait("I couldn't verify the web page.", 4)
        if not self.origin:
            self.origin = view.url
            self.started = time.monotonic()
        if not _same_site(self.origin, view.url):
            return ui.Wait("The page moved to another site.", 0)
        if self.index >= 18:
            return ui.Wait("I couldn't verify the requested outcome.", 0)
        return self.next(view)

    def propose(self, e, state, value=None):
        if not e.enabled or not e.visible:
            return ui.Wait("The requested control is unavailable.")
        if e.role == "AXLink":
            url = str(ax._attr(e.ref, "AXURL") or "") if e.ref is not None else ""
            if (not _same_site(self.origin, url) or url in self.visited
                    or (self.pending_url and self.pending_url != url)):
                return ui.Wait("I couldn't verify the destination.", .8)
            self.pending_url = url
        if value is None and _SIDE_EFFECT.search(_label(e)):
            return ui.Wait("This action requires a different instruction.", 0)
        self.pending = state
        return Action(e, value)

    def loading(self, seconds=.55):
        return time.monotonic() - self.started < seconds

    def more(self, view, limit=3):
        """Search later portions of a long page. Scroll only from a visible page element."""
        if self.loading(.28):
            return ui.Wait("The page is still loading.", 3)
        anchors = [e for e in _visible(view, _TEXT | {"AXImage", "AXLink"}) if e.enabled
                   and ax._inside(*e.center, e.visible)]
        if self.scrolls >= limit or not anchors:
            return None
        x, y, w, h = max((e.visible for e in view.items if e.visible), key=lambda box: box[2] * box[3])
        if not any(e.role in {"AXWindow", "AXWebArea"} and e.visible == (x, y, w, h) for e in view.items):
            x, y = min(e.x for e in anchors), min(e.y for e in anchors)
            w, h = max(e.x + e.w for e in anchors) - x, max(e.y + e.h for e in anchors) - y
        center = x + w / 2, y + h / 2
        self.pending_scroll = True
        self.pending = self.state
        return Scroll(min(anchors, key=lambda e: (e.center[0] - center[0])**2 + (e.center[1] - center[1])**2))


def _submit(view, field, verbs):
    buttons = [b for b in _visible(view, {"AXButton"}) if b.enabled and not _SIDE_EFFECT.search(_label(b))]
    candidates = [b for b in buttons if _norm(b).strip("!.… ") in verbs]
    if not candidates:
        candidates = [b for b in buttons if not re.search("[a-z]", _norm(b))
                      and _near(field, b) < max(200, field.h * 9) and _hint(b).strip("!.… ") in verbs]
    if candidates:
        nearest = min(candidates, key=lambda e: _near(field, e))
        if _near(field, nearest) <= max(200, field.h * 9):
            return nearest
    return None


def _split_detail(goal):
    return re.split(r"(?:[.!?]+\s+|,\s*(?:and )?(?:then )?|\s+(?:and then|then|and)\s+(?="
                    r"open|choose|show|tell|select|click|leave|pick))", goal, maxsplit=1, flags=re.I)[0]


def _card_text(link, labels, links):
    """A price may be a separate, split text label immediately under its link."""
    x, y, width, height = link.visible
    bottom = min((e.y for e in links if e.y >= y + height and x <= e.center[0] < x + width),
                 default=float("inf"))
    bottom = min(bottom, y + height + 160)
    # A short linked title may be narrower than its price label. Require
    # substantial column overlap with either label, never just touching edges.
    def aligned(e):
        overlap = min(e.x + e.w, x + width) - max(e.x, x)
        return overlap >= .65 * min(width, e.w)
    return " ".join(_label(e) for e in labels if aligned(e) and y <= e.center[1] < bottom)


class BrowseResults(WebFlow):
    """Search → choose a matching visible result → check the detail page."""
    def __init__(self, query, author, ceiling, formats):
        super().__init__()
        self.query, self.author = query, author
        self.ceiling, self.formats = ceiling, formats
        self.choice = self.description = ""
        self.price = None
        self.verified = False

    def next(self, v):
        if self.state in {"start", "filled"}:
            field = ui._search_field(v.items)
            if not field:
                field = ui._one(e for e in _visible(v, _FIELDS)
                                if re.search(r"\bsearch\b", _hint(e)))
            if not field:
                return ui.Wait("The search field isn't ready yet.", 3) if self.loading(2.3) else None
            if field.value != self.query:
                if self.state == "filled":
                    return ui.Wait("I couldn't verify the search terms.")
                return self.propose(field, "filled", self.query)
            button = _submit(v, field, {"search", "find", "go", "look up", "submit search"})
            if button:
                return self.propose(button, "results")
            if self.state == "filled" and field.role == "AXComboBox" and self.loading(1.5):
                return ui.Wait("Waiting for the search suggestions.", 3)
            if field.value and ("SearchField" in field.role + field.subrole
                                or re.search(r"\bsearch\b", ui.norm(field.title) + " " + _hint(field))):
                self.pending = "return"
                return Enter(field)
            return ui.Wait("I couldn't identify a safe search action.", 4) if self.loading(3) else None
        if self.state in {"return", "results"}:
            candidate = self._match(v)
            if candidate:
                if (self.ceiling and self.origin == v.url and self.loading(1.5)):
                    return ui.Wait("Checking that the result belongs to the new search.", 3)
                return self.propose(candidate, "detail")
            if self.state == "return" and self.origin == v.url and not self.loading(.9):
                # Return may only expand a combobox. Submit with the newly
                # revealed button if the filled box and suggestions are still open.
                field = ui._search_field(v.items)
                if (field and field.role == "AXComboBox" and field.value == self.query
                        and not any(_phrase(_label(e), self.query) for e in _visible(v, {"AXHeading"}))
                        and (button := _submit(v, field, {"search", "find", "go", "submit search"}))):
                    return self.propose(button, "results")
            if self.loading(5 if v.url == self.origin else 2.5):
                return ui.Wait("The matching results haven't appeared.", 6)
            return self.more(v) if v.url != self.origin else None
        if not ui.destination(v.url, self.choice):
            return ui.Wait("The chosen detail page hasn't opened.", 5)
        labels = [_label(e) for e in _visible(v, _TEXT | {"AXLink", "AXImage"})]
        content = " ".join(labels)
        if self.ceiling:
            return self._priced_detail(v)
        if not self.verified or not self.scrolls:
            if not _phrase(content, self.query) or (self.author and not _phrase(content, self.author)):
                return ui.Wait("I couldn't verify the requested detail page.", 3)
            self.verified = True
        if self.formats:
            options = [e for e in _visible(v, {"AXLink", "AXButton"}) if _FORMATS.search(_label(e))]
            if len({_norm(e) for e in options}) < 2:
                return self.more(v)
        return ui.Done(f"Opened the details for {self.query}.")

    def _match(self, v):
        options = []
        links, labels = _visible(v, {"AXLink"}), _visible(v, _TEXT)
        for e in links:
            label = _label(e)
            if not e.enabled or _SIDE_EFFECT.search(label) or not _phrase(label, self.query):
                continue
            if self.author and not _phrase(label.replace(" by ", " "), self.query + " " + self.author):
                continue
            href = str(ax._attr(e.ref, "AXURL") or "") if e.ref is not None else ""
            if not _same_site(self.origin, href) or ui.destination(href, v.url):
                continue
            if self.ceiling:
                # Many grids have distinct photo and title links. Join only when
                # the live URLs are identical and the labels are in the same column.
                siblings = [s for s in links if s is not e and s.enabled and s.ref and
                            e.x <= s.center[0] <= e.x + e.w and 0 < s.y - e.y < e.h + 150
                            and not _SIDE_EFFECT.search(_label(s)) and str(ax._attr(s.ref, "AXURL")) == href]
                caption = e
                if siblings:
                    caption = min(siblings, key=lambda s: s.y)
                    label = _label(caption) + " " + label
                amounts = [m for m in _money(label) if m[0] == self.ceiling[0]]
                if not amounts:
                    amounts = [m for m in _money(_card_text(caption, labels, links)) if m[0] == self.ceiling[0]]
                if len(set(amounts)) != 1 or not 0 < amounts[0][1] < self.ceiling[1]:
                    continue
            # Equivalent matches can include a popularity indicator. Prefer the most-used edition.
            popularity = re.search(r"\b([\d,]+)\s*(?:downloads|views|ratings|reviews)\b", label, re.I)
            rank = int(popularity[1].replace(",", "")) if popularity and popularity[1].replace(",", "") else 0
            options.append((rank, e, href, amounts[0] if self.ceiling else None, label))
        if not options:
            return None
        _, e, self.choice, self.price, self.description = max(options, key=lambda x: x[0])
        return e

    def _priced_detail(self, view):
        labels = _visible(view, _TEXT)
        for h in labels:
            if h.role != "AXHeading" or not _label(h):
                continue
            # A product heading may just be a model name. Require that the same
            # name appears on the chosen result, with its category and price close by.
            if not (_phrase(_label(h), self.query) or _phrase(self.description, _label(h))):
                continue
            nearby = " ".join(_label(e) for e in labels if _near(h, e) < max(450, 15 * h.h))
            same_item = len(_words(_label(h))) >= 2 and _phrase(self.description, _label(h))
            if (_phrase(nearby, self.query) or same_item) and self.price in _money(nearby):
                return ui.Done(f"{_label(h)[:120]} — {self.price[0]}{self.price[1]:.2f}.")
        return ui.Wait("The advertised name and price could not be verified.", 3)


_DAYS = [d.casefold() for d in calendar.day_name]
_RANGE = re.compile(
    r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|[–—-])\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", re.I,
)


def _schedule(items, top):
    """Read a day and its adjacent time range in either a list or a table."""
    days = {}
    labels = [e for e in items if e.y >= top and e.role in _TEXT]
    for e in labels:
        day = next((d for d in _DAYS if _norm(e) == d or _norm(e).startswith(d + " ")), None)
        if not day:
            continue
        candidates = [s for s in labels if s is e or (
            abs(s.center[1] - e.center[1]) <= max(s.h, e.h) * .65 and s.x >= e.x)]
        for s in sorted(candidates, key=lambda s: _near(e, s)):
            value = _norm(s).removeprefix(day).strip(": ")
            if timing := _RANGE.search(value):
                hours = timing.groups()
            elif value == "closed":
                hours = ()
            else:
                continue
            if day in days and days[day] != hours:
                return {}
            days[day] = hours
            break
    return days


class Schedule(WebFlow):
    """Navigate via a named section, then answer from a verified weekly schedule."""
    def __init__(self, menu, subject, day, closing, need_closed):
        super().__init__()
        self.menu, self.subject, self.day = menu, subject, day
        self.closing, self.need_closed = closing, need_closed
        self.section = ""
        self.previous = self.days = {}

    def accepted(self):
        super().accepted()
        self.previous = self.days if self.pending_scroll else {}

    def next(self, v):
        labels = _visible(v, _TEXT)
        headings = [e for e in labels if _phrase(_label(e), self.subject)]
        top = next((e.y for e in headings if e.role == "AXHeading"), headings[0].y if headings else None)
        if self.section != v.url:
            self.section, self.days, self.previous = "", {}, {}
        if top is not None and self.state != "start":
            self.section = v.url
        if top is not None or self.section == v.url:
            rows = _schedule(labels, top if top is not None else float("-inf"))
            if any(day in self.previous and self.previous[day] != times for day, times in rows.items()):
                return None
            self.days = self.previous | rows
            if self.day in self.days and (not self.need_closed or len(self.days) == len(_DAYS)):
                times = self.days[self.day]
                answer = self.day.title() + " "
                if not times:
                    answer += "is closed."
                elif self.closing:
                    answer += "closing time is " + times[1] + "."
                else:
                    answer += "opening time is " + times[0] + "."
                if self.need_closed:
                    closed = [day.title() for day, hours in self.days.items() if not hours]
                    answer += " Closed on " + ", ".join(closed) + "." if closed else " Open daily."
                return ui.Done(answer)
        if self.state == "start":
            controls = [e for e in _visible(v, _LINKS) if _norm(e) == self.menu and e.enabled]
            if controls:
                return self.propose(controls[0], "section")
        if self.state != "start" and self.loading(.45):
            return ui.Wait("Waiting for the requested section.", 3)
        if not self.days and self.state != "hours":
            links = [e for e in _visible(v, {"AXLink", "AXButton", "AXMenuItem"}) if e.enabled
                     and not _SIDE_EFFECT.search(_label(e)) and _norm(e) != self.menu]
            terms = ("hours",) if self.section or self.state == "topic" else ("hours", self.subject, self.menu)
            for term in terms:
                choices = [e for e in links if _phrase(_label(e), term)]
                if choices:
                    destination = "hours" if term == "hours" else "topic"
                    return self.propose(min(choices, key=lambda e: len(_label(e))), destination)
        return self.more(v, 5)


def _caption(field, labels):
    if field.title.strip() and field.title.strip() != field.value.strip():
        return ui.norm(field.title)
    scores = []
    for e in labels:
        if e.role not in _TEXT or not _label(e) or len(_label(e)) > 65:
            continue
        gap = field.x - e.x - e.w
        height = max(e.h, field.h)
        dy = abs(e.center[1] - field.center[1])
        if -4 <= gap <= max(175, 7 * height) and dy < height * .6:
            scores.append((gap + 5 * dy, e))
        elif 0 <= field.y - e.y - e.h < 1.2 * height and e.x < field.x + field.w and field.x < e.x + e.w:
            scores.append((3 * dy + abs(e.x - field.x), e))
    return _norm(min(scores, key=lambda pair: pair[0])[1]) if scores else ""


class Calculation(WebFlow):
    """Bind quantities to labelled numeric controls, verify all inputs and independently check totals."""
    def __init__(self, amount, percent, count):
        super().__init__()
        self.amount, self.percent, self.count = amount, percent, count
        self.edits = set()
        self.changed = None

    def accepted(self):
        super().accepted()
        if self.changed is not None:
            self.edits.add(self.changed)
            self.changed = None

    def next(self, v):
        if self.state == "result":
            unit, amount = self.amount
            total = amount * (1 + self.percent / 100)
            each = (total / self.count).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            total = total.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
            values = [m for e in _visible(v, _TEXT) for m in _money(_label(e))]
            if (unit, total) in values and (unit, each) in values:
                return ui.Done(f"Total {unit}{total:.2f}, {unit}{each:.2f} per person.")
            return ui.Wait("I couldn't verify both totals on the page.", 4)

        labels = _visible(v, _TEXT)
        fields = [e for e in _visible(v, _FIELDS) if e.enabled and
                  (not e.value or re.fullmatch(r"\d+(?:\.\d+)?", e.value))]
        bindings = []
        for field in fields:
            title = _caption(field, labels)
            if re.search(r"\b(people|persons?|guests?|participants?|diners?|party size)\b", title):
                bindings.append((field, "count", self.count))
            elif "%" in title or re.search(r"\b(rate|percent(?:age)?|tip|gratuity)\b", title):
                bindings.append((field, "rate", self.percent))
            elif re.search(r"\b(amount|cost|price|bill|subtotal|check)\b", title):
                bindings.append((field, "amount", self.amount[1]))
        actions = [b for b in _visible(v, {"AXButton"}) if b.enabled
                   and re.fullmatch(r"(?:calculate|compute|recalculate|split)(?: (?:tip|total|bill|cost))?", _norm(b))]
        for button in actions:
            cluster = {}
            top = max((b.y + b.h for b in actions if b.y + b.h < button.y
                       and abs(b.x - button.x) < max(button.w, b.w)), default=0)
            for field, role, value in sorted(bindings, key=lambda b: _near(button, b[0])):
                if top <= field.y <= button.y + button.h and abs(field.x - button.x) < 600:
                    cluster.setdefault(role, (field, value))
            if len(cluster) < 3:
                continue
            for role, (field, value) in cluster.items():
                if field.value and Decimal(field.value) == value:
                    continue
                if role in self.edits:
                    return ui.Wait("The form did not retain the previous value.", .7)
                self.changed = role
                return self.propose(field, "edit", str(value))
            return self.propose(button, "result")
        if self.edits:
            return ui.Wait("The calculation fields moved out of view.", 1)
        return self.more(v, 6)


_MODES = (
    {"walking", "walk", "foot", "pedestrian"},
    {"biking", "bike", "cycling", "bicycle", "cycle"},
    {"driving", "drive", "car", "motorcar"},
)


def _contains_place(expected, value):
    def folded(s):
        return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    name, _, locality = folded(expected).partition(",")
    address = folded(value)
    words = set(_words(name)) - {"the", "in", "at"}
    if not words or not words.issubset(_words(address)):
        return False
    if not locality:
        return True
    # A city name on a street in a different town isn't evidence of the
    # requested locality. Check the geocoder's address components separately.
    components = {_place_component(part) for part in address.split(",")[1:]}
    return all(_place_component(part) in components for part in locality.split(","))


def _place_component(name):
    return " ".join(_words(re.sub(r"^(?:city of|town of)\s+", "", name.strip(), flags=re.I)))


def _route_endpoints(start, end, mode):
    """Scope an unqualified nearby landmark to a locality named in the walking request."""
    start = re.sub(r"\s+in\s+", ", ", start, flags=re.I)
    end = re.sub(r"\s+in\s+", ", ", end, flags=re.I)
    if ("walking" in mode and "," in start and not re.search(
            r"[,;/\d]|\b(?:near|at|outside|within|past|opposite|via|through|across)\b", end, re.I)):
        locality = start.partition(",")[2].strip()
        if locality and not re.search(r"\d", locality):
            end += ", " + locality
    return start, end


_DISTANCE = re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:mi|km|miles?|met(?:er|re)s?|kilomet(?:er|re)s?|m))\b", re.I)


def _route_distance(labels):
    """A map ruler alone is not evidence of a computed distance."""
    for caption in labels:
        label = _norm(caption)
        if not re.search(r"\b(?:distance|length)\b", label):
            continue
        if match := _DISTANCE.search(label):
            return match[1]
        # Inline fragments have independently rounded glyph bounds. Allow
        # a small overlap on the same baseline, never a value on another row.
        beside = sorted((e for e in labels if e is not caption
                         and e.x >= caption.x + caption.w - 2
                         and abs(e.center[1] - caption.center[1]) <= min(e.h, caption.h) / 2
                         and _near(caption, e) < 90),
                        key=lambda e: _near(caption, e))
        if beside and (match := _DISTANCE.fullmatch(_norm(beside[0]))):
            return match[1]
    for e in labels:
        label = _norm(e)
        if re.search(r"\b\d+\s*(?:mins?|minutes?|hours?|hrs?)\b", label) and (match := _DISTANCE.search(label)):
            return match[1]
    return None


class Route(WebFlow):
    """Only choose a route when both endpoint controls and the selected mode are verifiable."""
    def __init__(self, start, end, mode):
        super().__init__()
        self.endpoints = start, end
        self.mode = mode
        self.entered = set()
        self.committed = set()
        self.recommitted = set()
        self.changed = self.confirming = None

    def accepted(self):
        super().accepted()
        if self.changed is not None:
            self.entered.add(self.changed)
            self.changed = None
        if self.confirming is not None:
            if self.confirming in self.committed:
                self.recommitted.add(self.confirming)
            self.committed.add(self.confirming)
            self.confirming = None

    def _locate(self, view, i, field):
        """Some route forms geocode each endpoint and have no submit button."""
        place = self.endpoints[i]
        choices = [e for e in _visible(view, {"AXOption", "AXListBoxOption", "AXButton", "AXLink", "AXMenuItem"})
                   if e.enabled and not _SIDE_EFFECT.search(_label(e))
                   and field.x <= e.center[0] <= field.x + field.w
                   and field.y + field.h <= e.center[1] <= field.y + field.h * 8
                   and _contains_place(place, _label(e))]
        if len(choices) > 1:
            return ui.Wait("I found several possible matches for that endpoint.", 2)
        if not choices and self.loading(.4):
            return ui.Wait("Waiting for address suggestions.", 2)
        self.confirming = i
        self.pending = "route" if i else "locate"
        if choices:
            return self.propose(choices[0], self.pending)
        return Enter(field)

    def _mode(self, e):
        words = set(_words(e.title + " " + e.value))
        if e.role == "AXRadioButton" and not any(m.intersection(words) for m in _MODES):
            words.update(_words(_hint(e)))
            if not any(m.intersection(words) for m in _MODES):
                words.update(_words(_radio_caption(e)))
        return bool(self.mode.intersection(words)) and sum(bool(m & words) for m in _MODES) == 1

    def next(self, v):
        if self.state == "options":
            modes = [e for e in v.menu if e.enabled and self._mode(e)]
            if not modes:
                return ui.Wait("I couldn't verify the requested travel mode.")
            return self.propose(modes[0], "mode")

        labels = _visible(v, _TEXT)
        fields = _visible(v, _FIELDS)
        inputs = []
        for pattern in (r"\b(from|start|origin|starting point)\b", r"\b(to|end|destination|ending point)\b"):
            inputs.append(ui._one(e for e in fields if re.search(pattern, _caption(e, labels))))
        if None in inputs or inputs[0] is inputs[1]:
            if self.state != "start":
                return ui.Wait("I couldn't verify both route fields.", 4)
            match = [e for e in _visible(v, _LINKS) if e.enabled and not _SIDE_EFFECT.search(_label(e))
                     and re.search(r"\b(directions|route planner)\b", _norm(e))]
            if not match:
                return ui.Wait("The route planner isn't visible yet.", 3) if self.loading(.8) else None
            return self.propose(min(match, key=lambda e: len(_label(e))), "form")

        selectors = [e for e in _visible(v, {"AXPopUpButton", "AXComboBox"}) if e not in inputs]
        switches = _visible(v, {"AXRadioButton", "AXTab", "AXButton"})
        candidates = [e for e in switches if self._mode(e)]
        active = any(self._mode(e) for e in selectors) or any(e.value == "1" for e in candidates)
        endpoints = all(_contains_place(p, e.value) for p, e in zip(self.endpoints, inputs, strict=True))
        if (self.state in {"edit", "route"} and active and endpoints and (distance := _route_distance(labels))):
            return ui.Done(f"The route is visible. Distance is {distance}.")
        if self.state == "route":
            # An asynchronous geocoder can cancel the previous lookup when
            # the next one starts. Retry just the unresolved, unchanged query
            # once, only after its peer has become a verified, expanded address.
            if (active and endpoints and not self.loading(1.5)
                    and self.entered == self.committed == {0, 1} and not self.recommitted):
                pending = [i for i in (0, 1) if inputs[i].value == self.endpoints[i]]
                if len(pending) == 1:
                    i = pending[0]
                    if (len(inputs[1-i].value) > len(self.endpoints[1-i])
                            and not _submit(v, inputs[-1], {"go", "search", "route", "find route"})):
                        action = self._locate(v, i, inputs[i])
                        if isinstance(action, Action):
                            self.pending = "route"
                        return action
            return ui.Wait("I couldn't verify the selected route and distance.", 6)
        if not active:
            if self.state == "mode":
                return ui.Wait("The travel mode didn't update.")
            if len(candidates) == 1:
                return self.propose(candidates[0], "mode")
            options = [e for e in selectors if any(m.intersection(_words(e.title + " " + e.value))
                                                   for m in _MODES)]
            if len(options) != 1:
                return ui.Wait("The travel mode selector isn't ready yet.", 4) if self.loading(1.6) else None
            return self.propose(options[0], "options")
        go = _submit(v, inputs[-1], {"go", "search", "get directions", "route", "find route", "show route"})
        for i, (place, field) in enumerate(zip(self.endpoints, inputs, strict=True)):
            if _contains_place(place, field.value):
                if not go and field.value == place:
                    if i not in self.committed:
                        return self._locate(v, i, field)
                    if self.state == "locate" and self.loading(2.2):
                        return ui.Wait("Waiting for the address to resolve.", 3)
                continue
            if i in self.entered:
                return ui.Wait("The route endpoints changed before I could verify them.")
            self.changed = i
            return self.propose(field, "edit", place)
        if not go:
            return ui.Wait("I couldn't identify the route action.", 4)
        return self.propose(go, "route")


_SEARCH = re.compile(r"(?:(?:use|using)\s+(?:the\s+)?search\s+(?:box|bar|field)\s+to\s+)?"
                     r"(?:search for|look up|find|locate)\s+(.+)", re.I)
_LIMIT = re.compile(r"\s+(?:under|below|less than|cheaper than)\s+([$€£₹]\s*\d{1,9}(?:\.\d{1,2})?)$", re.I)
_SECTION = re.compile(r"\b(?:open|use|click|select|follow)\s+(?:the\s+)?(.{1,48}?)\s+(?:link|menu|section|tab)\b", re.I)
_HOURS = re.compile(r"\b(?:find|see|check|show|view|look up)\s+(.{1,80}?)\s+(?:opening|business|visiting)?\s*hours\b", re.I)
_PERCENT = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)\s*(?:%|percent\b)", re.I)
_COUNT = re.compile(r"\b([\w-]+)\s+(?:people|persons?|guests?|participants?|diners?)\b", re.I)
_ROUTE = re.compile(r"\bfrom\s+(?:the\s+)?(.+?)\s+to\s+(?:the\s+)?(.+)$", re.I)


def parse(goal):
    """Parse user-specified entities, constraints and requested outcomes, never site instructions."""
    if len(goal) > 500 or re.search(r"[\r\n;]", goal):
        return None
    text = re.sub(r"\b(?:don't|do not|never)\s+(?:add|buy|purchase|order)\b[^.]*[.]?$", "", goal, flags=re.I)
    if re.search(r"\b(?:if|unless|don't|never|except|do not|instead|before|after|without)\b", text, re.I):
        return None
    text = text.strip().rstrip(".!")
    words = set(_words(text))
    if _SIDE_EFFECT.search(text):
        return None

    if {"hours", "closed", "opens", "closes"}.intersection(words):
        menu, venue = _SECTION.search(text), _HOURS.search(text)
        days = [day for day in _DAYS if day in words or day + "s" in words]
        if menu and venue and len(days) == 1:
            return Schedule(ui.norm(menu[1]), ui._literal(venue[1]), days[0],
                            bool(words.intersection({"closes", "close", "closing"})), "closed" in words)
    if words.intersection({"split", "divide"}):
        prices, rates = _money(text), _PERCENT.findall(text)
        counts = [n for n in _COUNT.findall(text) if n.lower() != "per"]
        if len(prices) == len(rates) == len(counts) == 1:
            count = ui._operand(counts[0].lower())
            if count and int(count) > 1 and Decimal(rates[0]) <= 100 and prices[0][1] > 0:
                return Calculation(prices[0], Decimal(rates[0]), int(count))
    if words.intersection({"directions", "route"}):
        mode = [values for values in _MODES if values.intersection(words)]
        pair = _ROUTE.search(re.split(r"[.!?]\s+", text, maxsplit=1)[0])
        if len(mode) == 1 and pair:
            return Route(*_route_endpoints(*pair.groups(), mode[0]), mode[0])
    search = _SEARCH.fullmatch(_split_detail(text))
    if search and words.intersection({"open", "choose", "pick", "select", "details", "price", "formats"}):
        value = search[1]
        limit = _LIMIT.search(value)
        if limit:
            query = re.sub("^(?:a|an|the) ", "", value[:limit.start()], flags=re.I)
            if query:
                return BrowseResults(ui._literal(query), "", _money(limit[1])[0], False)
        elif match := re.fullmatch(r"(.+?)\s+by\s+(.+)", value, re.I):
            return BrowseResults(ui._literal(match[1]), ui._literal(match[2]), None,
                                 bool(words.intersection({"download", "formats", "downloads"})))
    return None
