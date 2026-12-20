"""Duration selection and score readback for timed typing practice."""
from __future__ import annotations

import asyncio
import re
from time import monotonic

_WORDS = {"one": 1, "two": 2, "three": 3, "thirty": 30, "sixty": 60}
_DURATION = re.compile(
    r"(?<![\w.+-])(?<!\d:)(?:(\d{1,6}(?:\.\d{1,3})?|one|two|three|thirty|sixty)\s*[-‐‑–]?\s*"
    r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)|(\d{1,3}):(\d\d))\b", re.I)
_RANGE = re.compile(r"\d\s*(?:[-–—/]|to|or)\s*\d", re.I)


def duration(text: str) -> int | None:
    """A single requested interval in whole seconds, or None on conflicting constraints."""
    if _RANGE.search(text):
        return None
    intervals = set()
    for n, unit, minutes, seconds in _DURATION.findall(text.casefold()):
        if n:
            count = _WORDS[n] if n in _WORDS else float(n)
            value = count * {"s": 1, "m": 60, "h": 3600}[unit[0]]
        elif int(seconds) < 60:
            value = 60 * int(minutes) + int(seconds)
        else:
            return None
        if not 1 <= value <= 180 or int(value) != value:
            return None
        intervals.add(int(value))
    return intervals.pop() if len(intervals) == 1 else None


_START = re.compile(
    r"^(?:start|begin)(?: (?:my |the |your )?(?:typing )?(?:speed )?(?:test|practice|exercise|typing))?"
    r"(?: now)?[\s!›»→▶>]*$", re.I)
_SHOW = re.compile(
    r"^(?:show|see|view|display) (?:my |the |your )?(?:typing )?(?:test )?(?:results?|scores?)[\s!›»→>]*$", re.I)


async def _scope(page):
    main = page.get_by_role("main")
    if await main.count() == 1:
        return main
    return page.locator("body")


async def _action(root, name):
    matches = root.get_by_role("button", name=name).or_(root.get_by_role("link", name=name))
    count = await matches.count()
    if count > 1:
        raise ValueError("I found more than one matching practice control.")
    if count and await matches.is_visible() and await matches.is_enabled():
        return matches


# Read the labels offered by native pickers. Values are opaque handles for
# Tab.select, never a source of timing information.
_PICKERS = """selects => selects.map(s => Array.from(s.options, o => [
    o.label, o.value, o.selected,
    s.disabled || s.multiple || o.matches(':disabled') || !!o.closest('[hidden]') ||
    getComputedStyle(o).display === 'none'
]))"""


async def _pickers(root):
    selects = root.locator("select:visible")
    choices = []
    for i, options in enumerate(await selects.evaluate_all(_PICKERS)):
        for label, value, selected, unavailable in options:
            if not unavailable and _INTERVAL.fullmatch(label.strip()) and (seconds := duration(label)):
                if sum(opt[1] == value for opt in options) != 1:
                    raise ValueError("Two durations have the same selection value.")
                choices.append((seconds, selects.nth(i), value, selected))
    return choices


_DIAL = ("button, input[type=radio], label, [role=button], [role=radio], [role=tab], "
         "[role=timer], [role=heading], h1, h2, h3, h4, output, time, div, span, li, p")
# Inspect standard states and the rendered labels in one pass. A custom pill
# may be a plain element with a pointer cursor. Ignore its nested text nodes.
_OBSERVE = r"""els => {
    const shown = el => el && el.getClientRects().length &&
        el.checkVisibility({opacityProperty:true, visibilityProperty:true});
    const text = el => (el.innerText || '').replace(/\s+/g, ' ').trim();
    const control = 'button,input[type=radio],label,[role=button],[role=tab],[role=radio]';
    const chosen = el => el.matches(':checked,[aria-selected=true],[aria-checked=true],[aria-pressed=true],'
        + '[aria-current=true],[aria-current=page],[aria-current=step]');
    const name = el => el.getAttribute('aria-label') || el.title ||
        (el.getAttribute('aria-labelledby') || '').split(/\s+/).map(id => document.getElementById(id))
        .filter(shown).map(text).join(' ');
    const button = el => el.matches(control) ||
        (getComputedStyle(el).cursor === 'pointer' && !el.closest(control) &&
         getComputedStyle(el.parentElement).cursor !== 'pointer');
    // An accent must distinguish exactly one control from multiple uniform
    // peers in the same row. Hover and explicit negative ARIA states veto it.
    const numeric = /^\d{1,3}(?:\s*(?:s|sec|seconds?|min|minutes?))?$/i;
    const accent = el => {
        if (!button(el) || el.matches(':hover,:disabled,[aria-disabled=true]')) return '';
        const numbers = numeric.test(text(el));
        const peers = [...el.parentElement.children].filter(p =>
            button(p) && shown(p) && text(p) && numeric.test(text(p)) === numbers);
        if (peers.length < 3 || peers.some(p => p.matches(
            'input,[aria-current],[aria-selected],[aria-checked],[aria-pressed]'))) return '';
        const others = peers.filter(p => p !== el).map(p => getComputedStyle(p));
        const own = getComputedStyle(el);
        for (const key of ['color', 'backgroundColor', 'borderColor', 'fontWeight']) {
            if (own[key] !== others[0][key] && others.every(s => s[key] === others[0][key]))
                return key + ':' + own[key];
        }
        return '';
    };
    const group = el => {
        for (let p = el.parentElement, n = 0; p && n < 5; p = p.parentElement, n++) {
            if (p.matches('body,main,[role=main]')) break;
            const legend = p.querySelector(':scope > legend, :scope > h2, :scope > h3, :scope > [role=heading]');
            const title = name(p) || (shown(legend) && text(legend));
            if (title && /\b(?:time|words?|duration|seconds?|minutes?|wpm)\b/i.test(title))
                return [title.slice(0, 80), ''];
            const modes = [...p.querySelectorAll('button,[role=button],[role=tab],[role=radio],div,span,li')]
                .filter(x => x.textContent.length < 40 && shown(x) && button(x) &&
                    /^(?:time|words?|duration|seconds?|minutes?)$/i.test(text(x)));
            const active = modes.filter(x => chosen(x) || accent(x));
            if (active.length === 1) return [text(active[0]), chosen(active[0]) ? '' : accent(active[0])];
            if (active.length > 1) break;
            const first = p.firstElementChild;
            if (shown(first) && first !== el && !first.matches(control) &&
                getComputedStyle(first).cursor !== 'pointer' &&
                /^(?:time|duration|seconds?|minutes?)\s*:?$/i.test(text(first))) return [text(first), ''];
        }
        return ['', ''];
    };
    const options = [], indicators = [];
    for (let i = 0; i < els.length; i++) {
        const e = els[i];
        if (e.childElementCount > 24 || e.textContent.length > 120 ||
            !/\d|\b(?:one|two|three|thirty|sixty)\b/i.test(e.textContent) && !e.matches(control)) continue;
        if (!shown(e) || e.closest('nav,footer,aside,[role=navigation],[role=complementary],[aria-hidden=true],a[href]')) continue;
        const c = e.control || e;
        if (e.matches('label') && (!c.matches('input[type=radio]') || shown(c))) continue;
        if (!e.matches(control) && e.closest(control)) continue;
        const label = c.matches('input[type=radio]') ? [...c.labels].filter(shown).map(text).join(' ') : text(e);
        const title = name(c);
        if (!label && !title) continue;
        if (button(e)) {
            if (c.matches(':disabled,[aria-disabled=true]') || (c.form && c.type === 'submit')) continue;
            const [unit, modeAccent] = /^\d+$/.test(label) ? group(e) : ['', ''];
            const highlight = numeric.test(label) ? accent(e) : '';
            const selected = chosen(c) || !!(highlight && (!modeAccent || modeAccent === highlight));
            options.push([i, label, title, unit, selected]);
        } else if (e.matches('[role=timer]') ||
            (e.matches('h1,h2,h3,h4,[role=heading]') && /\b(?:typing|keyboarding|exercise|practice)\b/i.test(label)) ||
            /^(?:timer?|duration|time left|time remaining)\s*:?\s*\d+(?::\d\d|\s*(?:s|sec|seconds?|min|minutes?))?$/i.test(label) ||
            (/^\d{1,2}:\d\d$/.test(label) && e.parentElement.querySelector('canvas,textarea,[role=textbox]'))) {
            indicators.push([label, title, e.matches('[role=timer]')]);
        }
    }
    return [options, indicators];
}"""
_INTERVAL = re.compile(
    r"(?:(?:time|duration|length|test)\s*:?\s*)?"
    r"(?:\d{1,3}:\d\d|(?:\d{1,3}(?:\.\d+)?|one|two|three|thirty|sixty)\s*[-‐‑–]?\s*"
    r"(?:seconds?|secs?|s|minutes?|mins?|m))(?: (?:typing )?test)?", re.I)
_TIME_GROUP = re.compile(
    r"(?:(?:test|typing|select|choose) )?(?:timer?|duration|seconds?|minutes?)"
    r"(?: (?:in )?\(?(?:seconds?|minutes?|s|min)\)?)?\s*:?", re.I)


def _interval(label, title, group):
    """A bare number can just as easily be a word count or a speed target."""
    if _INTERVAL.fullmatch(label or title):
        return duration(label or title)
    if not re.fullmatch(r"\d{1,3}", label):
        return None
    if _INTERVAL.fullmatch(title) and re.search(rf"\b{label}(?!\d)", title):
        return duration(title)
    if re.search(r"\b(?:words?|characters?|wpm)\b", title, re.I) or not _TIME_GROUP.fullmatch(group.strip()):
        return None
    unit = "minutes" if re.search(r"\bmin", group, re.I) else "seconds"
    return duration(f"{label} {unit}")


async def _options(root):
    choices = await _pickers(root)
    controls = root.locator(_DIAL)
    options, indicators = await controls.evaluate_all(_OBSERVE)
    for i, label, title, group, active in options:
        if value := _interval(label, title, group):
            choices.append((value, controls.nth(i), None, active))
    clocks = set()
    for label, title, timer in indicators:
        if timer and label.isdigit():
            label += "s"
        if re.fullmatch(r"(?:timer?|duration|time left|time remaining)\s*:?\s*\d+", label, re.I):
            label += "s"
        if current := duration(label or title):
            clocks.add(current)
    return choices, clocks


async def _state(root, seconds):
    options, clocks = await _options(root)
    choices = [(loc, value, active) for n, loc, value, active in options if n == seconds]
    if len(choices) > 1:
        raise ValueError("I found more than one matching duration.")
    marked = {n for n, _, _, active in options if active}
    # A countdown elsewhere in the document cannot overrule a selected interval.
    verified = (clocks | marked) == {seconds} and (not options or bool(choices))
    return choices[0] if choices else None, verified


async def current_duration(tab) -> int | None:
    """An explicitly active choice in the current exercise, never a running clock."""
    tab.check()
    try:
        options, clocks = await _options(await _scope(tab.page))
    except ValueError:
        tab.check()
        return None
    tab.check()
    marked = [n for n, _, _, active in options if active]
    if len(marked) == 1 and not clocks - set(marked):
        return marked[0]
    return None


async def selected(tab, seconds: int) -> bool:
    """Check the visible duration again after a launch or a change of page."""
    tab.check()
    _, verified = await _state(await _scope(tab.page), seconds)
    tab.check()
    return verified


async def start(tab, seconds: int) -> None:
    """Select and verify just the requested duration. Dispatch Start at most once."""
    if not 1 <= seconds <= 180:
        raise ValueError("I need a duration between one second and three minutes.")
    deadline = monotonic() + 4
    changed = False
    while monotonic() < deadline:
        tab.check()
        root = await _scope(tab.page)
        choice, verified = await _state(root, seconds)
        if verified:
            action = await _action(root, _START)
            if action:
                await tab.click(action)
            # Some exercises start on the first keystroke. The caller checks
            # for the practice surface before any input is dispatched.
            return
        if choice and not choice[2] and not changed:
            changed = True
            selector, value, _ = choice
            if value is None:
                await tab.click(selector)
                # Only the isolated page's virtual pointer. A hovered button
                # can look selected even when the request was ignored.
                tab.check()
                await tab.page.mouse.move(-1, -1)
                tab.check()
            else:
                await tab.select(selector, value)
            continue
        await asyncio.sleep(.08)
    raise ValueError("I couldn't verify the requested duration on the exercise.")


_NUM = r"(?<![\d.,/])(?<!\d:)(\d{1,6}(?:,\d{3})?(?:\.\d{1,3})?)(?!\d|[.,/:]\d)"
_WPM = r"(?:wpm|words\s+(?:per|a)\s+minute)\b"
_NET = r"(?:net|adjusted|effective|final|overall|actual)"
_GROSS = r"(?:gross|raw)"
_GAP = r"\s*[:=–-]?\s*"
_RATE = re.compile(_NUM + r"\s*" + _WPM, re.I)
_LABELED = re.compile(_WPM + _GAP + _NUM + r"(?!\s*%)", re.I)
_ERRORS = r"(?:\s*\(?\s*\d+\s*(?:typos?|mistakes?|errors?)\s*\)?)?"
_ACC = r"\bacc(?:uracy)?\b\.?"
_ACCURACY = re.compile(
    _ACC + _GAP + _NUM + r"\s*%|" + _NUM + r"\s*%" + _ERRORS + r"\s*" + _ACC, re.I)
_RAW = re.compile(r"\braw\b" + _GAP + _NUM + r"(?!\s*(?:%|\d|seconds?\b|s\b))", re.I)
_REJECTED = re.compile(
    r"\b(?:test|run|result|score|speed|wpm)\s*(?:is|was|marked)?\s*[:=-]?\s*"
    r"(?:invalid(?:ated)?|disqualified|rejected)\b|"
    r"\b(?:invalid|disqualified|rejected)\s*[(\[: -]*\s*(?:wpm|raw|speed|test|run|result|score)\b", re.I)
_NO_RATE = re.compile(r"\bwpm\s*[:=-]?\s*(?:infinite\b|infinity\b|nan\b|∞|n/a\b)", re.I)
_LIVE = re.compile(r"\b(?:time left|remaining time|time remaining|countdown|timer)\b\s*:?\s*\d", re.I)
_FINISHED = re.compile(r"\b(?:results?|scores?|completed?|finished|net speed|test over|time['’]s up)\b", re.I)
_REFERENCE = re.compile(
    r"\b(?:goals?|target|recommended|average|(?:your |personal )?best|previous|minimum|benchmark|"
    r"time(?: left| remaining)?|timer)"
    r"(?: (?:typing|speed|accuracy|of|is|net|gross)){0,3}\s*[:=–-]?\s*$", re.I)


def _measured(pattern, text):
    for match in re.finditer(pattern, text):
        if not _REFERENCE.search(text[max(0, match.start() - 60):match.start()]):
            yield match


def _speed(text, kind):
    label = rf"\b{kind}(?: typing)?(?: speed)?"
    for pattern in (label + _GAP + _NUM + r"\s*" + _WPM,
                    label + r"\s+" + _WPM + _GAP + _NUM + r"(?!\s*%)",
                    _NUM + r"\s*" + _WPM + r"\s+" + label):
        numbers = {m[1] for m in _measured(re.compile(pattern, re.I), text)}
        if numbers:
            return numbers.pop() if len(numbers) == 1 else None


def _invalid_score(text):
    """A validity notice takes precedence over rates, menus and chart labels."""
    rejected = _REJECTED.search(text)
    if not rejected and not _NO_RATE.search(text):
        return None
    notice = "The site marked the test invalid." if rejected else "No valid WPM score was displayed."
    raw = {m[1] for m in _measured(_RAW, text)}
    accuracy = {m[1] or m[2] for m in _measured(_ACCURACY, text)
                if float((m[1] or m[2]).replace(",", "")) <= 100}
    details = []
    if len(raw) == 1:
        details.append(f"{raw.pop()} raw WPM")
    if len(accuracy) == 1:
        details.append(f"{accuracy.pop()}% accuracy")
    if details:
        return notice + " It displayed " + " and ".join(details) + "."
    return notice


def _score(text: str, *, opened=False) -> str | None:
    """Only displayed metrics. Never estimate speed from the number of events sent."""
    text = " ".join(text.split())
    if invalid := _invalid_score(text):
        return invalid
    net, gross = _speed(text, _NET), _speed(text, _GROSS)
    # A numeric menu may precede the WPM heading. When the heading has a
    # numeric value of its own, never take the last menu choice as the rate.
    rates = {m[1] for m in _measured(_RATE, text) if not re.match(
        _GAP + _NUM + r"(?!\s*%)", text[m.end():])} or {m[1] for m in _measured(_LABELED, text)}
    accuracy = {m[1] or m[2] for m in _measured(_ACCURACY, text)
                if float((m[1] or m[2]).replace(",", "")) <= 100}
    if not (opened or _FINISHED.search(text)) and (not accuracy or _LIVE.search(text)):
        return None
    if net:
        parts = [f"{net} net WPM"]
        if gross:
            parts.append(f"{gross} gross WPM")
    elif len(rates) == 1:
        parts = [f"{rates.pop()} WPM"]
        raw = {m[1] for m in _measured(_RAW, text)}
        if len(raw) == 1 and accuracy:
            parts.append(f"{raw.pop()} raw WPM")
    else:
        return None
    if len(accuracy) == 1:
        parts.append(f"{accuracy.pop()}% accuracy")
    return ", ".join(parts) + "."


# Keep the final score together. Flattening a complete page can turn a timer
# followed by a rate label into a second WPM value, or include sample results.
_CARDS = r"""root => {
    const blocks = [];
    for (const e of root.querySelectorAll('section,article,div,dl,table,[role=region],[role=status]')) {
        const r = e.getBoundingClientRect();
        if (r.bottom <= 0 || r.top >= innerHeight || !r.width || !r.height ||
            e.querySelector('input,textarea,select') || !e.checkVisibility({opacityProperty:true})) continue;
        const text = e.innerText || '';
        if (text.length < 1400 && /\bacc(?:uracy)?\b/i.test(text) && /\d\s*%/.test(text) &&
            /(?:\d\s*wpm\b|\bwpm\s*:?\s*\d)/i.test(text) &&
            /\b(?:errors?|typos?|characters?|raw|net|gross|finished|results?)\b/i.test(text) &&
            !/\b(?:example|recommended|sample|goal)\b/i.test(text)) blocks.push(text);
    }
    return [...new Set(blocks)].sort((a,b)=>a.length-b.length);
}"""


async def _read_results(tab):
    opened = False
    previous = None
    while True:
        tab.check()
        dialog = tab.page.get_by_role("dialog")
        root = dialog if await dialog.count() == 1 else await _scope(tab.page)
        # A completion prompt can be rendered as a sibling of the main region.
        if not opened and (show := await _action(tab.page, _SHOW)):
            opened = True
            await tab.click(show)
            continue
        cards = await root.evaluate(_CARDS)
        # Prefer a block containing the main score as well as the raw rate.
        complete = [text for text in cards if _RATE.search(text)]
        scores = {_score(card, opened=opened) for card in (complete or cards)}
        scores.discard(None)
        visible = await root.inner_text()
        score = _invalid_score(visible) or (
            scores.pop() if len(scores) == 1 else _score(visible, opened=opened))
        tab.check()
        if score and score == previous:
            return score
        previous = score
        await asyncio.sleep(.18)


async def results(tab) -> str | None:
    """Allow asynchronous navigation and animated score counters a bounded time to settle."""
    try:
        async with asyncio.timeout(10):
            return await _read_results(tab)
    except TimeoutError:
        return None
