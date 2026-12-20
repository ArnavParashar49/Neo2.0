"""Find a detail page using a visible search field or results table, then verify its metadata."""
from __future__ import annotations

import asyncio
import re
import time
from difflib import SequenceMatcher

from neo2.core.agent import web_output, web_tables
from neo2.core.agent.ui_intent import norm

_IMAGE = re.compile(r"\b(?:photo(?:graph)?|image|picture)\s+(?:of|showing)\s+(.+?)\s+"
                    r"(wider than|at least|over|above|greater than)\s+([\d,]+)\s*(?:pixels?|px)\b", re.I)
_WORK = re.compile(r"\b(?:search for|find|look up)\s+(.+?) by (.+?)(?:[.!?]|,? (?:and |then )open\b)", re.I)
_COUNT = re.compile(r"\b(\d{1,3})[ -](?:track|song|chapter)s?\b", re.I)
_DIMS = re.compile(r"(?<!\d)(\d[\d,]{1,6})\s*[×x]\s*(\d[\d,]{1,6})\s*(?:pixels?|px)\b", re.I)
_DURATION = re.compile(r"^(?:\d+:)?\d{1,2}:[0-5]\d$")
_ROWS = "table:visible tr:visible, [role=row]:visible"
_CELLS = """els=>els.slice(0,400).map(e=>Array.from(e.querySelectorAll(
    'td,th,[role=cell],[role=gridcell],[role=rowheader]')).filter(n=>
    n.getClientRects().length && getComputedStyle(n).visibility==='visible'
    && n.closest('tr,[role=row]')===e).map(n=>n.innerText.trim().slice(0,250)))"""


def matches(goal):
    return bool((_IMAGE.search(goal) and re.search(r"\b(?:licen[cs]e|credit|creator|author)\b", goal, re.I))
                or (_WORK.search(goal) and _COUNT.search(goal) and re.search(r"length|duration|playing time", goal, re.I))
                or (web_output.parse(goal) and re.search(r"\btable\b", goal, re.I)))


async def _search(tab, query, goal, *, categories=()):
    page = tab.page
    fields = page.locator("input[type=search]:visible, input[type=text]:visible, input:not([type]):visible")
    visible = [field for field in (await fields.all())[:20] if await _search_field(field)]
    if not await fields.count():
        from neo2.core.agent.browser_screen import MissingControl

        raise MissingControl("There is no exposed search field.")
    if len(visible) > 1:
        visible = [f for f in visible if not await f.input_value()]
    if len(visible) != 1:
        raise ValueError("I couldn't identify one search field.")
    field = visible[0]
    options = await field.evaluate("""e=>Array.from(e.form?.querySelectorAll('select') || [])
        .filter(s=>s.getClientRects().length).map(s=>Array.from(s.options,o=>[o.label,o.value]))""")
    if len(options) == 1:
        kinds = [(label, value) for label, value in options[0] if label and
                 (norm(label) in categories if categories else re.search(
                     r"\b" + re.escape(norm(label)) + r"s?\b", norm(goal)))]
        if kinds:
            pick = max(kinds, key=lambda p: len(p[0]))
            await tab.select(field.locator("xpath=ancestor::form[1]").locator("select:visible"), pick[1])
    url = page.url
    await tab.fill(field, query)
    await tab.press(field, "Enter")
    until = time.monotonic() + 4
    while time.monotonic() < until:
        if page.url != url:
            await page.wait_for_load_state("domcontentloaded", timeout=6000)
            break
        await asyncio.sleep(.05)
    tab.check()


async def _search_field(field):
    from neo2.core.tools import browser
    return await browser._is_search(field)


def _track_rows(rows, goal):
    found = []
    count = _COUNT.search(goal)
    for row in rows:
        # Many catalogs embed liner notes, contributors and links on additional
        # lines below each title. Match the heading, never those credits.
        cells = [" ".join(s.strip().splitlines()[0].split()) for s in row if s.strip()]
        if len(cells) < 3:
            continue
        index = re.fullmatch(r"(\d{1,3})\.?", cells[0])
        length = next((s for s in reversed(cells) if _DURATION.fullmatch(s)), None)
        if index and length:
            found.append((int(index[1]), cells[1], length))
    if not count or [n for n, _, _ in found] != list(range(1, int(count[1])+1)):
        raise ValueError("The track count or numbering didn't match the request.")
    requested = re.split(r"\b(?:tracks|songs|chapters)\s+", goal, maxsplit=1, flags=re.I)[-1]
    selected = [(n, title, length) for n, title, length in found
                if title and re.search(r"(?<!\w)" + re.escape(norm(title)) + r"(?!\w)", norm(requested))]
    if len({norm(title) for _, title, _ in selected}) != len(selected):
        raise ValueError("More than one item has a requested title.")
    if len(selected) < 2:
        raise ValueError("I couldn't match the requested titles to individual durations.")
    seconds = sum(sum(int(v)*60**i for i, v in enumerate(reversed(length.split(":")))) for _, _, length in selected)
    return "\n".join([f"{n}. {title} — {length}" for n, title, length in selected]
                     + [f"Combined time {seconds//60}:{seconds%60:02d}."])


async def _tracks(tab, goal):
    work, creator = _WORK.search(goal).groups()
    count = _COUNT.search(goal)[1]
    page = tab.page
    # A name alone may return thousands of editions. Prefer the creator index
    # when the search form offers one, then narrow by title and item count.
    categories = {"artist", "author", "creator", "performer", "composer"}
    choices = await page.locator("select:visible option").all_text_contents()
    by_creator = any(norm(choice) in categories for choice in choices)
    if by_creator:
        await _search(tab, creator, goal, categories=categories)
        matches = page.locator(_ROWS).get_by_role("link", name=creator, exact=True)
        await matches.first.wait_for(timeout=3500)
        await tab.click(matches.first)
        await page.wait_for_load_state("domcontentloaded")
        entries = page.locator(_ROWS).get_by_role("link", name=work, exact=True)
        await entries.first.wait_for(timeout=3500)
        await tab.click(entries.first)
        await page.wait_for_load_state("domcontentloaded")
        if norm(creator) not in norm(await page.locator("body").inner_text()):
            raise ValueError("I couldn't confirm the creator on the detail page.")
        rows = page.locator(_ROWS)
    else:
        await _search(tab, work, goal)
        rows = page.locator(_ROWS).filter(has_text=re.compile(re.escape(creator), re.I))
    await rows.first.wait_for(timeout=2500)
    data = await rows.evaluate_all(_CELLS)
    for i, row in enumerate(data):
        if count not in row or not any(norm(t.splitlines()[0]) == norm(work) for t in row if t):
            continue
        if re.search(r"\b(deluxe|bonus|expanded|remix|bootleg)\b", " ".join(row), re.I):
            continue
        link = rows.nth(i).get_by_role("link", name=work, exact=True)
        if await link.count() == 1:
            await tab.click(link)
            break
    else:
        raise ValueError("I couldn't verify a matching edition and item count in the search results.")
    await page.wait_for_load_state("domcontentloaded")
    await page.locator(_ROWS).first.wait_for(timeout=3000)
    data = await page.locator(_ROWS).evaluate_all(_CELLS)
    return _track_rows(data, goal)


def _dimensions(text, query, goal):
    # The first dimensions on a file page may be a resized preview. Prefer an
    # explicit original. Don't guess when several unlabeled sizes disagree.
    originals, sizes = set(), set()
    for match in _DIMS.finditer(text):
        pair = tuple(int(value.replace(",", "")) for value in match.groups())
        sizes.add(pair)
        before = text[max(0, match.start() - 85):match.start()]
        if re.search(r"\b(?:original(?: file| size| image| resolution| dimensions)?|"
                     r"full (?:size|resolution)|image dimensions)\s*[:(–-]*\s*$", before, re.I):
            originals.add(pair)
    pixels = originals or sizes
    if len(pixels) != 1:
        return None
    minimum = int(query[3].replace(",", "")) + (0 if query[2].lower() == "at least" else 1)
    return next(((w, h) for w, h in pixels if w >= minimum
                 and ("landscape" not in norm(goal) or w > h)
                 and ("portrait" not in norm(goal) or w < h)), None)


def _credit(body, rows, title, query, goal):
    dims = _dimensions(body, query, goal)
    if not dims or not all(token in norm(title + " " + body[:3000]) for token in norm(query[1]).split()):
        return ""
    author = next((" ".join(row[1].split()) for row in rows if len(row) == 2 and norm(row[0]) in
                   {"author", "photographer", "creator", "artist", "credit"} and 1 <= len(row[1]) < 125), "")
    licence = re.search(r"\bCC[ -]BY(?:[ -](?:SA|NC|ND)){0,2}\s*\d\.\d\b|"
                        r"\bCreative Commons Attribution(?:[- ]Share Alike)?\s+\d\.\d\b|"
                        r"\bCC0(?: 1.0)?\b|\bpublic domain\b", body, re.I)
    if not author or not licence:
        return ""
    return f"{dims[0]} × {dims[1]} pixels.\n{title} — {author} — {licence[0]}."


def _relevance(name, subject):
    """Favor captions centered on the subject over incidental mentions."""
    tokens = set(re.findall(r"[^\W\d_]+", norm(name)))
    wanted = set(re.findall(r"[^\W\d_]+", norm(subject)))
    if not wanted or not wanted.intersection(tokens):
        return 0
    caption = re.sub(r"^\w+:\s*", "", norm(name)).replace("_", " ")
    return len(wanted & tokens) / len(wanted) + .25 * caption.startswith(norm(subject))


async def _photo(tab, goal):
    page, query = tab.page, _IMAGE.search(goal)
    await _search(tab, query[1], goal)
    # Inspect the rendered image results. A thumbnail's own display size is never
    # used as evidence of the original resolution.
    candidates = page.locator("a:visible").filter(has=page.locator("img"))
    until = time.monotonic() + 5
    while time.monotonic() < until:
        options = await candidates.evaluate_all("""links=>links.slice(0,150).map(a=>{
            const img=a.querySelector("img");return [a.title,img.alt,a.innerText,img.width,img.height,
            a.parentElement.innerText.slice(0,500),a.getAttribute("aria-label")||"",a.href]})""")
        shortlist = []
        for i, (title, alt, text, w, h, around, label, href) in enumerate(options):
            name = " ".join((title, alt, text, label))
            if (w < 70 or h < 45 or ("landscape" in norm(goal) and w <= h)
                    or ("portrait" in norm(goal) and h <= w)):
                continue
            relevance = _relevance(name, query[1])
            if not relevance or not href:
                continue
            score = relevance + 2 * bool(_dimensions(around, query, goal))
            shortlist.append((score, -i, href))
        if shortlist:
            break
        await asyncio.sleep(.12)
    if not shortlist:
        raise ValueError("I couldn't identify a matching image among the visible results.")
    # Balance precise caption matches with the search engine's own ordering.
    # Results can reorder after going back. Re-resolve by link before clicking.
    ranked = [s[2] for s in sorted(shortlist, reverse=True)]
    order = list(dict.fromkeys([ranked[0], shortlist[0][2], *ranked[1:]]))
    for href in order[:4]:
        before = page.url
        links = await candidates.evaluate_all("links=>links.slice(0,150).map(a=>a.href)")
        if href not in links:
            continue
        candidate = candidates.nth(links.index(href))
        if await candidate.evaluate("a=>a.href") != href:
            continue
        await tab.click(candidate)
        await page.wait_for_load_state("domcontentloaded")
        for _ in range(12):
            link = page.get_by_role("link", name=re.compile(
                r"^(?:(?:go to|open|view|visit) (?:the )?)?(?:file page|full details|more details|file details)$", re.I))
            if await link.count() == 1:
                await tab.click(link)
                await page.wait_for_load_state("domcontentloaded")
                break
            if await page.locator("h1:visible").count() and _DIMS.search(await page.locator("body").inner_text()):
                break
            await asyncio.sleep(.1)
        body = await page.locator("body").inner_text()
        data = await page.locator(_ROWS).evaluate_all(_CELLS)
        heading = await page.locator("h1:visible").all_inner_texts()
        if heading and (credit := _credit(body, data, heading[0], query, goal)):
            return credit
        if before == page.url:
            break
        await page.go_back(wait_until="domcontentloaded", timeout=4500)
        tab.check()
        if page.url != before:
            break
        await candidates.first.wait_for()
    raise ValueError("I couldn't verify the original resolution, creator and licence together.")


def _row_choice(names, desired):
    # A country, region or adjective can be part of a longer named event.
    words = norm(desired).split()
    scored = []
    for i, name in enumerate(names):
        if not name or len(name) > 90:
            continue
        label = norm(name)
        exact = re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", norm(desired))
        score = 1.0 if exact else max((SequenceMatcher(None, label, w).ratio() for w in words
                                     if len(w) >= 5 and w[:4] == label[:4]), default=0)
        if score >= .65:
            scored.append((score, i))
    scored.sort(reverse=True)
    if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
        raise ValueError("I couldn't uniquely match a link in the results table.")
    return scored[0][1]


async def _transfer(tab, goal, source):
    if "write_file" not in source or "read_file" not in source:
        raise ValueError("File access is unavailable.")
    dest = await asyncio.to_thread(web_output.locate, goal)
    target = re.search(r"\b(?:open|choose|select|find) (?:the )?(.+?)(?:\. |,? (?:and |then )put)", goal, re.I)
    if not target:
        raise ValueError("I couldn't identify the requested detail page.")
    page = tab.page
    links = page.locator("table:visible tbody tr a:visible, [role=row] a:visible")
    await links.first.wait_for()
    i = _row_choice(await links.all_inner_texts(), target[1])
    await tab.click(links.nth(i))
    await page.wait_for_load_state("domcontentloaded")
    specific = re.search(r"\b(?:at|in) (.+)$", target[1], re.I)
    if specific:
        await page.get_by_text(re.compile(re.escape(specific[1]), re.I)).first.wait_for(timeout=3500)
    rows = await web_tables.ranked(tab, goal)
    tab.check()
    return await web_output.save(dest, goal, rows)


async def run(tab, goal, provider, source):
    if web_output.parse(goal):
        return await _transfer(tab, goal, source)
    if _IMAGE.search(goal):
        return await _photo(tab, goal)
    return await _tracks(tab, goal)
