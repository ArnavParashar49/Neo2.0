"""Timed transcription in an isolated, user-requested typing exercise."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from time import monotonic

from neo2.core import logger
from neo2.core.agent import browser_screen, typing_controls
from neo2.core.agent.passage import Passage, printable
from neo2.core.agent.typing_controls import duration

log = logger(__name__)

_EXERCISE = re.compile(r"\b(?:typing|keyboarding)(?: speed)? (?:test|practice|exercise|drill|challenge)\b", re.I)
_ACTION = re.compile(r"^(?:take|do|run|complete|start|finish|try|work through)\b", re.I)
_CURRENT = re.compile(r"^(?:take|do|run|complete|start|try) (?:this|the (?:visible|current)) "
                      r"(?:typing|keyboarding)(?: speed)? (?:test|practice|exercise|drill|challenge)$", re.I)
_FOCUS = re.compile(r"^(?:click|tap)(?: here)?(?: or press (?:any |a )?key)? to "
                    r"(?:focus|begin|start(?: typing)?|type)[.!]?$", re.I)
_OTHER = re.compile(
    r"\b(?:unless|instead|before|after|except|stop|only|not|certificate|ranked|captcha|qualifying|"
    r"proctored|exam|assessment|save|copy|share|register|signup|account|sign up|scoreboard)\b", re.I)


def matches(goal):
    return bool(_CURRENT.fullmatch(goal) or (_ACTION.match(goal) and _EXERCISE.search(goal)
                and duration(goal) and not _OTHER.search(goal)))


# A canvas may own a plain keyboard proxy (including one offscreen). Never
# assign focus to a hidden input, use a form, or send text to a different node.
_SAFE = """([panel, field]) => {
    if (!panel.isConnected || !field.isConnected || document.activeElement !== field ||
        !document.hasFocus() || field.closest('form, [role=dialog], [role=alertdialog]') ||
        field.form || field.disabled || field.readOnly || field.isContentEditable ||
        document.querySelector('dialog[open], [aria-modal=true]')) return false;
    const r = panel.getBoundingClientRect();
    if (r.left < 0 || r.top < 0 || r.right > innerWidth || r.bottom > innerHeight ||
        !panel.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))) return false;
    if (field === document.body || field === panel && panel.matches('canvas')) {
        return panel.matches('canvas');
    }
    return field.matches('textarea,input') && ['text','textarea'].includes(field.type) &&
        ['', 'off'].includes(field.autocomplete);
}"""


async def _binding(tab, panel):
    page = tab.page
    tab.check()
    focus = page.locator(":focus")
    if not await focus.count():
        focus = page.locator("body")
    info = await tab.control(focus)
    if info.get("tag") not in {"body", "canvas", "input", "textarea"}:
        raise ValueError("The exercise isn't ready for typing.")
    pair = [await panel.element_handle(), await focus.element_handle()]
    if not await page.evaluate(_SAFE, pair):
        raise ValueError("I couldn't verify a focused practice area.")
    return pair


# Word drills often paint each glyph in a separate span under the typing
# field. Read only rendered text in the same pane; never inspect app state,
# attributes containing answers, input values, or offscreen words.
_WORDS = r"""field => {
    if (!field.matches('input[type=text],input:not([type]),textarea')) return null;
    const style = getComputedStyle(field), pane = field.parentElement;
    const proxy = +style.opacity === 0 && style.pointerEvents === 'none';
    const box = (proxy ? pane : field).getBoundingClientRect();
    if (proxy && (pane.matches('form,body,main') || pane.querySelectorAll('input,textarea').length !== 1 ||
        pane.querySelector('button,a,iframe,select,[role=button]'))) return null;
    if (box.width < 100 || box.height < 20) return null;
    const visible = e => e.checkVisibility({opacityProperty:true,visibilityProperty:true}) &&
        !e.closest('[aria-hidden=true],[hidden],button,a,nav,form,label,[role=button]');
    const inside = r => r.left >= box.left - 1 && r.right <= box.right + 1 &&
        r.top >= box.top - 1 && r.bottom <= box.bottom + 1 && r.height && r.width;
    const groups = [];
    for (const node of pane.children) {
        if (node === field || !visible(node) || (!proxy && !inside(node.getBoundingClientRect())) ||
            node.querySelector('button,a,input,textarea,select,[contenteditable]')) continue;
        const walk = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        let text = '', last = null;
        while (walk.nextNode()) {
            const t = walk.currentNode;
            range.selectNodeContents(t);
            const r = range.getBoundingClientRect();
            if (!inside(r) || !visible(t.parentElement)) continue;
            if (last && (r.top >= last.bottom || r.left - last.right > r.height * .15)) text += ' ';
            text += t.textContent;
            last = r;
            if (text.length > 4096) return null;
        }
        if (text.trim().split(/\s+/).length >= 5) groups.push(text);
    }
    return groups.length === 1 ? groups[0] : null;
}"""


@dataclass
class Words:
    """Anchor each newly revealed batch to the end of the previous one."""
    items: list[str]

    def append(self, visible):
        if not visible:
            return False
        words = printable(visible).split()
        tail = self.items[-min(5, len(self.items)):]
        matches = [i for i in range(len(tail), len(words)+1) if words[i-len(tail):i] == tail]
        if len(matches) != 1 or matches[0] == len(words):
            return False
        self.items.extend(words[matches[0]:])
        return True


async def _word_stream(tab, pair, words, deadline):
    count = 0
    while words.items and monotonic() < deadline:
        # Leave a short lookahead while the view advances. It remains in
        # memory even if its words leave the viewport before the next read.
        n = max(1, len(words.items) - 6)
        text = " ".join(words.items[:n]) + " "
        sent = await _send(tab, pair, text, deadline)
        count += sent
        if sent != len(text) or not await tab.page.evaluate(_SAFE, pair):
            break
        extended = words.append(await pair[1].evaluate(_WORDS))
        del words.items[:n]
        if not extended and words.items:
            text = " ".join(words.items) + " "
            sent = await _send(tab, pair, text, deadline)
            count += sent
            if sent != len(text) or not await tab.page.evaluate(_SAFE, pair):
                break
            n = len(words.items)
            if not words.append(await pair[1].evaluate(_WORDS)):
                break
            del words.items[:n]
    return count


async def _prepare(tab, seconds):
    """Only start from a visible practice heading and one unambiguous passage."""
    page = tab.page
    deadline = monotonic() + 7
    focused = False
    while monotonic() < deadline:
        tab.check()
        headings = await page.get_by_role("heading", name=_EXERCISE).all_inner_texts()
        practice = headings or re.search(r"\b(?:typing|keyboarding)\b", await page.title(), re.I)
        if practice and (any(duration(h) == seconds for h in headings)
                         or await typing_controls.selected(tab, seconds)):
            focus = page.locator("input:focus,textarea:focus")
            if await focus.count() and (raw := await focus.evaluate(_WORDS)):
                pair = await _binding(tab, focus.locator(".."))
                if focused:
                    log.info("[controls] screen -> browser (focused practice input)")
                return pair, Words(printable(raw).split())
            hint = page.get_by_text(_FOCUS)
            if not focused and await hint.count() == 1 and await hint.is_visible():
                if not await browser_screen.focus_prompt(tab, hint):
                    raise ValueError("I couldn't verify a safe focus point inside the typing area.")
                focused = True
                await asyncio.sleep(.15)
                continue
            panels = page.locator("canvas:visible")
            if (await panels.count() == 1 and
                    await panels.evaluate("e => getComputedStyle(e).pointerEvents !== 'none'")):
                shot = await panels.screenshot(timeout=2000)
                prompt = await asyncio.to_thread(Passage.read, shot)
                if prompt:
                    return await _binding(tab, panels), prompt
            elif headings and await focus.count() and not await panels.count():
                # On ordinary text-based exercises use the rendered prompt
                # directly, without re-recognizing its glyphs.
                prompt = page.locator("blockquote:visible,pre:visible,[role=paragraph]:visible,p:visible").filter(
                    has_text=re.compile(r"(?:\S+\s+){5}"))
                if await prompt.count() == 1:
                    text = printable(" ".join((await prompt.inner_text()).splitlines()))
                    return await _binding(tab, prompt), text
        await asyncio.sleep(.09)
    raise ValueError("I couldn't verify a visible timed passage to type.")


async def _send(tab, pair, text, deadline):
    """One local key down/up at a time. No pending batch survives cancellation."""
    page = tab.page
    count = 0
    for char in text:
        tab.check()
        if monotonic() >= deadline or not await page.evaluate(_SAFE, pair):
            break
        if monotonic() >= deadline:
            break
        await page.keyboard.type(char)
        count += 1
    return count


async def _play(tab, pair, prompt, deadline):
    if isinstance(prompt, Words):
        return await _word_stream(tab, pair, prompt, deadline)
    if isinstance(prompt, str):
        return await _send(tab, pair, prompt, deadline)
    consumed = count = 0
    paged = False
    while monotonic() < deadline:
        # Keep one visible row for overlap with the next frame when possible.
        end = len(prompt.rows) if paged else max(len(prompt.rows) - 1, consumed + 1)
        text = " ".join(prompt.rows[consumed:end]) + " "
        sent = await _send(tab, pair, text, deadline)
        count += sent
        if sent != len(text):
            break
        consumed = end
        settle = min(deadline, monotonic() + .65)
        while monotonic() < settle:
            tab.check()
            if not await tab.page.evaluate(_SAFE, pair):
                return count
            shot = await pair[0].screenshot(timeout=1200)
            old = len(prompt.rows)
            moved = await asyncio.to_thread(prompt.advance, shot, consumed)
            if moved:
                paged = moved == old
                consumed -= moved
                log.debug("[typing] read %d fresh lines (%d key events)", moved, count)
                break
            if consumed < len(prompt.rows):
                break
            await asyncio.sleep(.025)
        if consumed == len(prompt.rows):
            break
    return count


async def perform(tab, goal):
    from playwright.async_api import Error

    seconds = duration(goal)
    if not seconds and _CURRENT.fullmatch(goal):
        seconds = await typing_controls.current_duration(tab)
    if not seconds or not matches(goal):
        raise ValueError("I need a clear, timed typing practice request.")
    if await tab.page.get_by_role("dialog").filter(has_text=re.compile(r"\bcookies?\b", re.I)).count():
        from neo2.core.tools import browser
        await browser._decline_consent(tab.page)
        tab.check()
    await typing_controls.start(tab, seconds)
    pair, prompt = await _prepare(tab, seconds)
    deadline = monotonic() + seconds
    try:
        count = await _play(tab, pair, prompt, deadline)
        log.info("[typing] %d keys in %.2fs", count, seconds - (deadline - monotonic()))
    except Error:
        # Results may replace the document during the last key.
        tab.check()
        if monotonic() < deadline - 1:
            raise
    # Allow a completed buffer to sit without typing into a subsequent page.
    while monotonic() < deadline:
        tab.check()
        try:
            active = await tab.page.evaluate(_SAFE, pair)
        except Error:
            break
        if not active:
            break
        await asyncio.sleep(min(.25, max(0, deadline - monotonic())))
    score = await typing_controls.results(tab)
    if not score:
        raise ValueError("I stopped typing and couldn't verify a final score.")
    return score
