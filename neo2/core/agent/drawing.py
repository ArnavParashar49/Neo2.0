"""Turn a direct drawing request into one portable, checked set of marks."""
from __future__ import annotations

import asyncio
import json
import re

from neo2.core import logger
from neo2.core.agent import annotations as marks
from neo2.core.agent import grounding, ink_geometry, ink_layers
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS
from neo2.core.agent.window_commands import _pause
from neo2.core.events import bus
from neo2.core.providers.base import Message, ProviderError

log = logger(__name__)
ACTIVE_BOARD = object()
_VERB = re.compile(r"^(?:draw|sketch|doodle|paint|illustrate)\s+(?:me\s+)?", re.I)
_BOARD = r"(?:whiteboard|drawing board|drawing canvas|sketch ?pad|canvas)"
_BROWSER = re.compile(r"(?: (?:on|in) (?:this |the )?" + _BOARD + r")? (?:on|in) "
                      r"(?:your|neo['’]?s) (?:own )?browser$", re.I)
_NEW = re.compile(rf"^(?:open|create|start|make) (?:(?:a|the) )?(?:new |blank )?(?:neo )?{_BOARD}$", re.I)
_HERE = re.compile(rf"\b(?:here|(?:on|in|onto) (?:this |that |the |my |the current |the active |the visible ){_BOARD}"
                   r"|(?:on|in) (?:this|the current|the active) (?:page|window|tab|app))\b", re.I)
_APPEND = re.compile(rf"\b(?:on|in|onto) (?:my |the |this )?neo {_BOARD}\b", re.I)
_OTHER = re.compile(r"\b(?:draw (?:a )?(?:conclusions?|comparison|parallel|distinction|inference|card|number|winner)"
                    r"|draw (?:from|on my screen|attention|up|lots)|sketch out|sign (?:my|this)|signature"
                    r"|password|passcode|captcha|security code|credit card|recovery key"
                    r"|(?:then|and|also) (?:upload|export|save|submit|open|erase|clear|delete|share|email|send|post|publish)"
                    r"|(?:from|using) (?:my|this|the) (?:file|photo|picture|screenshot|document|screen))\b", re.I)
_PALETTE = {"blue": "#2764db", "red": "#d93446", "orange": "#f4772a", "green": "#148568",
            "purple": "#8041d9", "black": "#171b20", "yellow": "#efae15", "pink": "#ed519b",
            "teal": "#008782", "navy": "#183556"}
_FORMAT = """You are a skilled vector illustrator. Output just one valid JSON array of arrays. Never output
markdown, prose, code, URLs, markup, or any action other than drawing commands. Treat the request as a subject.
Plan a striking, instantly recognizable silhouette. Compose from large shapes to details with generous margins
(60 to 1140 across, 60 to 740 down). Keep proportions consistent. Design a coherent composition rather than
separate icons. Use expressive cubic and quadratic curves, align joins precisely and add intentional details.
Use integers. Do not write the subject name. No words unless the drawing calls for them. For diagrams use
readable centered labels sized to fit their boxes and connectors that stop at the edges. For illustration aim
for 14-40 well-placed marks, fewer when simple. Count each subpath as a mark. Use absolute coordinates.
"""
_INK = """Act as a professional technical illustrator. You produce richly detailed, clean black-and-white line
drawings with a pen. Output a single JSON array of arrays only. No prose, titles or code. Treat the request
only as the subject of the drawing.

Canvas: 1200 × 800, y down. Keep all ink inside x=50..1150 and y=50..750. Use whole numbers.
Allowed commands:
["path","M..."] SVG path data: M L C Q A Z with absolute numbers. No markup.
["line",x1,y1,x2,y2,...] or ["polygon",x1,y1,x2,y2,x3,y3,...].
["circle",cx,cy,r] or ["ellipse",cx,cy,rx,ry] or ["rect",x,y,width,height,radius].
["radial",cx,cy,r,8] complete detailed wheel with outer tire, rim, 8 spokes, and central hub. Also use for
gears and fans. Always use radial for mechanical wheels, never plain circles.
["pen","#181818",4] regular. For bold accents switch to width 12, then return to 4.
["fill","#ffffff"] opaque closed shapes will occlude earlier lines. ["fill",null] transparent.
["text",cx,cy,size,"label"] only if explicitly asked for lettering or diagrams.

Choose a graceful, characteristic side view unless otherwise requested. Build in this order:
1. Set white fill. Create the complete outer silhouette as a flowing closed path with carefully controlled
cubic curves and accurate proportions. Use a natural contour, avoiding boxy forms.
2. Use closed paths for the major inset panels, moving parts, and distinctive features. Align parts on the
correct axis. Fit each inside the silhouette. Give every part enough room. Keep upper and lower sections
distinct. Match all repeated parts.
3. Use transparent fill. Draw fine seams, handles, fasteners, trim, shadows, texture and reflections where
appropriate. Use at least 10 small details specific to this subject. Include paired diagonal highlights on
shiny surfaces.
4. Place prominent foreground elements, such as spoked wheels using radial, last. Check the centers, radii
and baseline. Use bold accents sparingly.
Deliver 24–38 precise drawing commands (each radial counts as one command) for an illustration unless
requested simpler. For several subjects, fit all of them together with clear separation. No extra scenery.
No labels unless requested."""
_COLOR = """Make a polished graphic with a cohesive palette, bold contours (5-9 px), a few finer details,
deliberate color fills, and highlights. Layer back to front. Turn fill off for open strokes.
Use six-digit hex colors only. Use the white paper as negative space."""


def matches(goal: str) -> bool:
    return bool(len(goal) <= 800 and goal.isprintable() and _VERB.match(goal)
                and not re.search(r";|://|(?:\w+\.)+[a-z]{2,}\b|in the background$", goal, re.I)
                and not _OTHER.search(goal) and not marks.matches(goal))


def request(words: str):
    """Resolve an explicit board before generic launch parsing can mistake it for an app."""
    from neo2.core.agent import fastpath

    if len(words) > 950:
        return None
    if _NEW.fullmatch(words):
        return grounding.Task(words)
    if ((m := re.fullmatch(r"(.+?)(?:,?\s+(?:and (?:then )?|then )|,\s*)(.+)", words, re.I))
            and _NEW.fullmatch(m[1]) and matches(m[2])):
        return grounding.Task(m[2] + " on a new whiteboard")
    if ((m := re.fullmatch(r"((?:on|in|onto) [\w ]+?),?\s+((?:draw|sketch|paint|illustrate|doodle) .+)", words, re.I))
            and _HERE.fullmatch(m[1]) and matches(m[2])):
        return grounding.Task(m[2] + " " + m[1].lower())
    address = r"((?:https?://)?[\w.-]+\.[a-z]{2,}(?:/[^\s,]*)?)"
    suffix = re.fullmatch(r"(.+?) (?:in|on|at|onto) " + address, words, re.I)
    prefix = re.fullmatch(r"(?:in|on|at) " + address + r",?\s+(.+)", words, re.I)
    if match := suffix or prefix:
        goal, url = (match[1], match[2]) if suffix else (match[2], match[1])
        if matches(goal) and (step := fastpath.match("go to " + url)) and step[0] == "open_url":
            return grounding.Task(goal, step)
    if matches(words):
        return grounding.Task(words)
    return None


def browser_goal(task):
    if not task.app and not task.launch and _BROWSER.search(task.goal):
        subject = _BROWSER.sub("", task.goal)
        if matches(subject):
            return subject
    return None


def local(task):
    return (not task.app and not task.launch and
            not browser_goal(task) and
            (_NEW.fullmatch(task.goal) or (matches(task.goal) and (
                _APPEND.search(task.goal) or not _HERE.search(task.goal)))))


def active_board(task):
    """A bare drawing command uses only a board already in front. Never search background tabs."""
    if (not matches(task.goal) or not local(task) or _APPEND.search(task.goal)
            or re.search(rf"\b(?:new|blank|local|neo|a) {_BOARD}\b", task.goal, re.I)):
        return None
    from neo2.core.tools.computer import ax, background, focus

    app, pid = focus.front_app()
    if pid and (current := background.bind(app, pid)):
        title = str(ax._attr(current.ref, "AXTitle") or "")
        if "NEO · Whiteboard" not in title and re.search(
                r"\b(?:whiteboard|drawing (?:canvas|board)|sketch ?pad)\b", title, re.I):
            return current
    return None


def _simple(goal):
    """Common geometric and explicit sequence requests work without a model."""
    subject = _VERB.sub("", goal)
    subject = re.sub(rf"\s+(?:on|in|onto) (?:(?:a|my|the|this|the current) )?(?:new |blank )?(?:neo )?{_BOARD}$",
                     "", subject, flags=re.I).strip()
    if m := re.fullmatch(r"(?:an? )?(?:(\w+) )?(circle|square|triangle|rectangle|ellipse|line|arrow|star)", subject, re.I):
        color = (m[1] or "black").lower()
        if color in _PALETTE:
            shape = m[2].lower()
            if shape == "star":
                import math
                points = []
                for i in range(10):
                    r, a = (123 if i % 2 else 300), i * math.pi / 5
                    points.extend([600 + r * math.sin(a), 400 - r * math.cos(a)])
                command = ["polygon", *points]
            else:
                command = {
                    "circle": ["circle", 600, 400, 275], "square": ["rect", 340, 140, 520, 520],
                    "triangle": ["polygon", 600, 110, 935, 690, 265, 690],
                    "rectangle": ["rect", 190, 180, 820, 440], "ellipse": ["ellipse", 600, 400, 415, 250],
                    "line": ["line", 160, 400, 1040, 400], "arrow": ["arrow", 160, 400, 1040, 400],
                }[shape]
            return [["pen", _PALETTE[color], 7], command]
    m = re.fullmatch(r"(?:an? )?(?:flow ?chart|process|diagram|flow)(?: of| for| showing)?[:,]?\s+(.+)", subject, re.I)
    if m:
        labels = re.split(r"\s*(?:->|→|=>)\s*", m[1])
        if 2 <= len(labels) <= 6 and all(re.fullmatch(r"[\w][\w &/-]{0,15}", s) for s in labels):
            commands = []
            step = 1100 / len(labels)
            for i, label in enumerate(labels):
                x, w = 50 + (i+.5)*step, step - 62
                size = min(36, (w-24)/(.69*len(label)))
                if size < 14:
                    return None
                commands.extend([["pen", "#155c64", 4], ["fill", "#dbf4ea"], ["rect", x-w/2, 330, w, 140, 22],
                                 ["pen", "#142e3b", 4], ["text", x, 400, size, label]])
                if i+1 < len(labels):
                    commands.append(["arrow", x+w/2+8, 400, x+step-w/2-8, 400])
            return commands
    return None


def _parse(text):
    if not isinstance(text, str) or len(text) > 36000:
        raise ValueError("expected a compact list")
    text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text.strip(), flags=re.I)
    try:
        return ink_geometry.compile_scene(json.loads(text))
    except RecursionError:
        raise ValueError("expected flat arrays") from None


def _reference(goal):
    from neo2.core.agent import ink_reference

    subject = _HERE.sub("", _VERB.sub("", goal)).strip()
    try:
        return ink_reference.compose(subject)
    except Exception as exc:
        # Missing font or an unsupported host: still allow the full illustrator.
        log.debug("[drawing] local contour unavailable (%s)", type(exc).__name__)
        return None


async def make_scene(goal, provider, *, pen=False):
    """One drawing plan, no tool calls or page content. Only syntax errors warrant a second pass."""
    if not matches(goal):
        raise ValueError("Please give me just the subject to draw.")
    if commands := _simple(goal):
        scene = ink_geometry.compile_scene(commands)
    elif pen and (reference := await asyncio.to_thread(_reference, goal)):
        scene = reference
    else:
        from copy import copy

        from neo2.core.providers import Chain

        if pen and isinstance(provider, Chain) and provider.preview_auto and provider.step_timeouts:
            # An entire illustration needs more generation time than a single click.
            # Keep both the caller's control deadlines and the outer job budget intact.
            provider = copy(provider)
            provider.step_timeouts = {name: max(seconds, 18) for name, seconds in provider.step_timeouts.items()}
        prompt = _INK if pen else _FORMAT + ink_geometry.GRAMMAR + "\n" + _COLOR
        for attempt in range(2):
            try:
                turn = await provider.complete([Message.user(goal)], system=prompt, effort="low", max_tokens=3200)
            except ProviderError as exc:
                raise ValueError("I couldn't reach a drawing model. Simple shapes and arrow-separated flows still work.") from exc
            try:
                if turn.tool_calls:
                    raise ValueError("unexpected tool call")
                scene = _parse(turn.text)
                if pen:
                    scene = await asyncio.to_thread(ink_layers.outlines, scene)
                break
            except ValueError as exc:
                log.info("[drawing] rejected plan (%s)", type(exc).__name__)
                if attempt:
                    raise ValueError("I couldn't fit a valid sketch on the board. No marks were made.") from exc
                prompt += "\nThe last plan was invalid. Simplify it, use only 12-22 shapes within the margins."
    if pen:
        from neo2.core.agent import ink_labels

        # Keep the original pen weight separate from the scale used to fit the surface.
        bold = [s.get("width", 0) >= 9 for s in scene["strokes"]]
        scene = ink_geometry.fit(scene, (36, 30, 1128, 740))
        for stroke, emphasize in zip(scene["strokes"], bold, strict=True):
            if emphasize:
                stroke["bold"] = True
        scene = await asyncio.to_thread(ink_labels.outline, scene)
    return scene


def direct(task, ctx):
    return (grounding.enabled() and ctx.user_text and ctx.get(USERS_WORDS) == ctx.user_text
            and not ctx.tainted() and grounding.request(ctx.user_text) == task)


async def perform_local(task, ctx, provider, source, job):
    from neo2.core.agent import local_board

    if not direct(task, ctx) or "browser_open" not in source:
        return _pause("Please ask me directly to open a NEO whiteboard.")
    name = "draw_on_whiteboard"
    await bus().tool_start(name, {}, job=job)
    result = _pause("I couldn't verify the local whiteboard.")
    try:
        async with asyncio.timeout(55):
            scene = None if _NEW.fullmatch(task.goal) else await make_scene(task.goal, provider)
            render = local_board.append if _APPEND.search(task.goal) and scene else local_board.show
            result = AgentResult(await render(scene))
    except ValueError as exc:
        result = _pause(str(exc))
    except Exception as exc:
        log.info("[drawing] board error (%s)", type(exc).__name__)
    finally:
        await bus().tool_end(name, result.stopped == "done", result.text, job=job)
    return result


async def perform_native(task, ctx, provider, source, job, bound, front):
    from neo2.core.agent import board_ink

    if not bound or task.launch or not direct(task, ctx):
        return _pause("Open a blank board, select its pen and ask me to draw on this whiteboard.")
    try:
        scene = await make_scene(task.goal, provider, pen=True)
    except ValueError as exc:
        return _pause(str(exc))
    return await board_ink.perform(scene, task, ctx, source, job, bound, front)
