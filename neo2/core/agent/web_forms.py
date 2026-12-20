"""Language pickers and quantity multipliers. Verify both selected state and updated content."""
from __future__ import annotations

import asyncio
import re
import time

from neo2.core.agent import handoff
from neo2.core.agent.ui_intent import norm

_PAIR = re.compile(
    r"\b(?:source(?: language)? (?:to |as )?|from )([^\W\d_]+(?: [A-Z]\w+)?)(?:,? and (?:the )?"
    r"(?:target|destination)(?: language)?(?: to| as)?| to) ([^\W\d_]+)\b", re.I)
_QUOTE = re.compile(r'\btranslate\s+[“"]([^"”]{1,480})[”"]', re.I)
_SCALE = re.compile(r"\b(double|triple|quadruple|halve|half|[1-9]\d?\s?[×x])(?!\w)", re.I)


def matches(goal):
    return bool((_QUOTE.search(goal) and _PAIR.search(goal)) or (
        _SCALE.search(goal) and re.search(r"\b(?:ingredient|serving|portion|batch|recipe|yield)s?\b", goal, re.I)))


async def _language(tab, language, index):
    page = tab.page
    group = page.get_by_role("tablist").nth(index)
    name = re.compile("^" + re.escape(language) + "$", re.I)
    option = group.get_by_role("tab", name=name)
    side = "source|input|from" if not index else "target|output|destination|to"
    picker = re.compile(r"\b(?:" + side + r")\b.*\blanguages?\b|\blanguages?\b.*\b(?:" + side + r")\b", re.I)
    if await option.count() == 1:
        if await option.get_attribute("aria-selected") != "true":
            await tab.click(option)
    else:
        combo = page.get_by_role("combobox", name=picker)
        if await combo.count() == 1 and await combo.evaluate("e=>e.tagName==='SELECT'"):
            value = await combo.get_by_role("option", name=name).get_attribute("value")
            await tab.select(combo, value)
            if await combo.input_value() == value:
                return
        button = page.get_by_role("button", name=picker)
        await tab.click(button)
        search = page.get_by_role("textbox", name=re.compile("search.*language", re.I))
        if await search.count() == 1:
            await tab.fill(search, language)
        opt = page.get_by_role("option", name=name)
        if not await opt.count():
            opt = page.get_by_text(name).filter(visible=True)
            await opt.first.wait_for(state="visible", timeout=1200)
        if await opt.count() > 1:
            # Menus sometimes repeat the translated and native name within one list item.
            item = page.get_by_role("listitem").filter(has=opt)
            if await item.count() == 1:
                opt = item
            elif await opt.evaluate_all("""els=>els.every(e=>e.parentElement===els[0].parentElement)"""):
                opt = opt.first
        await tab.click(opt)
    await group.get_by_role("tab", name=name, selected=True).wait_for(timeout=1500)


async def _translation(page, exclude):
    region = page.get_by_role("region", name=re.compile("translation|result|output", re.I))
    if not await region.count():
        region = page.locator("output:visible,[aria-live=polite]:visible")
    until = time.monotonic() + 5
    last = ""
    while time.monotonic() < until:
        if await region.count() == 1:
            lines = await region.evaluate(
                """el=>Array.from(el.innerText.split('\\n'),s=>s.trim()).filter(s=>s &&
                ![...el.querySelectorAll('h1,h2,h3,button,[role=button]')].some(n=>n.innerText.trim()===s))""")
            valid = [s for s in lines if norm(s) not in {"translation", "translation results", norm(exclude)}
                     and not re.search(r"\.{3}|…|translating|^loading", s, re.I) and len(s) <= 1000]
            if valid and valid[0] == last:
                return last
            last = valid[0] if valid else ""
        await asyncio.sleep(.075)
    raise ValueError("I couldn't verify a new translation.")


def _words(text):
    return re.findall(r"\w+", norm(text))


async def _translate(tab, goal, provider):
    languages, text = _PAIR.search(goal), _QUOTE.search(goal)[1]
    page = tab.page
    for i, name in enumerate(languages.groups()):
        await _language(tab, name, i)
    field = page.get_by_role("combobox", name=re.compile("source|input|original", re.I))
    if not await field.count():
        field = page.locator("textarea:visible")
    await tab.fill(field, text)
    translated = await _translation(page, text)
    reply = f"{languages[2]} — {translated}"
    if not re.search(r"\b(?:swap|reverse|back|round[- ]trip)\b", goal, re.I):
        return reply
    await tab.click(page.get_by_role("button", name=re.compile(r"\b(swap|reverse|switch)\b.*language", re.I)))
    if _words(await field.input_value()) != _words(translated):
        raise ValueError("The language swap didn't preserve the translation.")
    back = await _translation(page, translated)
    if _words(back) == _words(text):
        comparison = "The meaning survived. The words match the original."
    else:
        comparison = await handoff._answer(
            provider, "Compare the original with the returned sentence. If a claim became broader, narrower, "
            "or changed meaning, say 'Partly' or 'No' and identify the change. Say 'Yes' only for equivalent "
            "meanings. Answer briefly in English.", f"Original: {text}\nReturned: {back}")
    if not comparison:
        raise ValueError(f"{reply}\n{languages[1]} — {back}\nI couldn't verify equivalence.")
    return f"{reply}\n{languages[1]} — {back}\n{comparison}"


def _multiplier(goal):
    token = _SCALE.search(goal)[1].lower()
    if token[0].isdigit():
        return float(token[:-1].strip())
    return {"double": 2, "triple": 3, "quadruple": 4, "half": .5, "halve": .5}[token]


def _amounts(text, goal):
    # Keep the rendered fractions. Only include measured lines whose ingredients were requested.
    lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
    measure = r"\d|[¼-¾⅐-⅞]"
    result = []
    for line in lines:
        if not re.match(measure, line) or not 3 < len(line) <= 130:
            continue
        words = re.findall(r"[^\W\d_]{3,}", norm(line))
        if any(re.search(r"\b" + re.escape(word) + r"\b", goal, re.I) for word in words
               if word not in {"and", "the", "for", "with", "from", "cups", "cup", "all", "use", "servings"}):
            result.append(line)
    yield_line = re.search(r"(?:yield|makes|servings?|portions?)\s*:?\s*(\d+[^.\n]{0,48})|\b\d+ (?:servings?|portions?)\b",
                           text, re.I)
    return " ".join(yield_line[0].split()) if yield_line else "", result


async def _scale(tab, goal):
    page = tab.page
    factor = _multiplier(goal)
    name = re.compile(rf"^\s*(?:{factor:g}\s*[x×]|[x×]\s*{factor:g})\s*$", re.I)
    option = page.get_by_text(name)
    await option.first.wait_for(timeout=2500)
    before = _amounts(await page.locator("body").inner_text(), goal)
    await tab.click(option)
    for _ in range(22):
        current = _amounts(await page.locator("body").inner_text(), goal)
        if current != before and current[1] and current[0] and current[1] != before[1]:
            await page.get_by_text(current[1][0], exact=False).first.scroll_into_view_if_needed(timeout=1000)
            return f"{factor:g}× — {_yield(before[0], current[0], factor)}. " + ", ".join(current[1])
        await asyncio.sleep(.065)
    raise ValueError("I couldn't verify the updated quantities and yield.")


def _yield(original, rendered, multiplier):
    match = re.search(r"\d+(?:\.\d+)?", original)
    if not match or not rendered:
        raise ValueError("I couldn't verify the original yield.")
    expected = float(match[0]) * multiplier
    if original != rendered and not re.search(rf"(?<!\d){re.escape(f'{expected:g}')}(?!\d)", rendered):
        raise ValueError("The reported yield disagrees with the selected multiplier.")
    return original[:match.start()] + f"{expected:g}" + original[match.end():]


async def run(tab, goal, provider, source):
    if _QUOTE.search(goal) and _PAIR.search(goal):
        return await _translate(tab, goal, provider)
    return await _scale(tab, goal)
