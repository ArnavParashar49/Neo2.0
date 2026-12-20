"""Trace a bounded scene with the selected pen of an already open whiteboard.

The local runtime selects the surface and maps the paths into window coordinates.
The scene lives in its own coordinate space. All AX and pixel checks stay local.
"""
from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass, replace
from time import monotonic

from neo2.core import logger
from neo2.core.agent import annotations as marks
from neo2.core.agent import drawing
from neo2.core.agent.ink_verify import blank as _blank
from neo2.core.agent.ink_verify import paths as _paths
from neo2.core.agent.ink_verify import place as _place
from neo2.core.agent.ink_verify import verified as _verified
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.window_commands import _pause
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.tools.computer import ax, background, focus, gates, pointer, screen
from neo2.core.tools.computer import input as inp

log = logger(__name__)
_CANVAS = re.compile(r"\b(?:whiteboard|canvas|drawing (?:surface|board|area|pad)|sketch ?pad)\b", re.I)
_PEN = re.compile(r"(?:(?:create|make|start|use) (?:a |the )?)?"
                  r"(?:freehand(?: draw(?:ings?)?)?|pencil|pen|draw(?: freehand)?|brush|marker|paintbrush)"
                  r"(?: tool)?(?: selected)?", re.I)
_TOOL_ROLES = {"AXButton", "AXCheckBox", "AXSwitch", "AXRadioButton", "AXToggleButton"}
_SURFACE_ROLES = {"AXImage", "AXCanvas", "AXGroup", "AXLayoutArea"}
_LOST = "The canvas, document or selected pen changed. Please check the board before continuing."
_BLANK = "I couldn't verify a clear drawing area. Leave a blank part of the canvas in view."
_NO_INK = "I couldn't verify the pen marks. Please check the selected pen and the board before retrying."


@dataclass(frozen=True)
class _Board:
    surface: object
    pen: object
    box: tuple
    document: str
    label: str
    canvas: object | None = None
    palette: object | None = None


def _web_parent(el):
    """Find a tool's own document, including the document in a full-size embedded frame."""
    for _ in range(40):
        if el is None:
            break
        item = ax._attrs(el, ("AXRole", "AXParent", "AXHidden"))
        if item.get("AXHidden") or item.get("AXRole") in {"AXWindow", "AXDialog", "AXLink", "AXSheet"}:
            break
        if item.get("AXRole") == "AXWebArea":
            return el
        el = item.get("AXParent")
    return None


def _drawing_area(ref):
    info = ax._attrs(ref, ("AXRole", "AXTitle", "AXDescription", "AXRoleDescription", "AXDOMIdentifier",
                           "AXDOMClassList", "AXHidden"))
    words = " ".join(str(value or "") for value in info.values()).replace("_", " ")
    return (not info.get("AXHidden") and info.get("AXRole") in _SURFACE_ROLES
            and _CANVAS.search(re.sub(r"([a-z])([A-Z])", r"\1 \2", words)) is not None)


def _canvas_in(frame, box):
    # The browser can expose the whole web area as the hit for a drawn pixel.
    # Require a separate, coextensive drawing container inside the pen's own frame.
    pending = [frame]
    for _ in range(64):
        if not pending:
            break
        el = pending.pop(0)
        for child in ax._seq(ax._attr(el, "AXChildren"))[:64]:
            if ax.visible_frame(child) != box:
                continue
            if _drawing_area(child):
                return child
            if ax._attr(child, "AXRole") == "AXGroup":
                pending.append(child)
    return None


def _icon_match(image, frame, pen_box, tool_box):
    """Compare the selected palette glyph with the labeled button in the same window."""
    from PIL import ImageChops, ImageStat

    x, y, w, h = frame
    sx, sy = image.width/w, image.height/h

    def glyph(rect):
        a, b, width, height = rect
        if (min(width, height) < 12 or ax._clip(frame, rect) != rect
                or not .7 <= width/height <= 1.4):
            return None
        area = ((a-x+.15*width)*sx, (b-y+.15*height)*sy, (a-x+.85*width)*sx, (b-y+.85*height)*sy)
        pic = image.crop(area).convert("L").resize((28, 28))
        return pic if ImageStat.Stat(pic).stddev[0] > 26 else None

    pen, choice = glyph(pen_box), glyph(tool_box)
    if pen is None or choice is None:
        return False
    diff = ImageStat.Stat(ImageChops.difference(pen, choice))
    return diff.mean[0] < 17 and diff.rms[0] < 38


def _checked(ref):
    data = ax._attrs(ref, ("AXRole", "AXValue", "AXSelected", "AXPressed", "AXEnabled", "AXHidden"))
    return (data.get("AXRole") in _TOOL_ROLES and data.get("AXEnabled") != 0 and not data.get("AXHidden")
            and any(str(data.get(k, "")).lower() in {"1", "true", "on"} for k in ("AXValue","AXSelected","AXPressed")))


def _palette_pen(bound, tools, frame, pen):
    # A palette with the eraser selected is not evidence of an active drawing tool.
    choices = [e for e in tools if not ax._same(e.ref, pen.ref) and _checked(e.ref)
               and (not e.title or _PEN.fullmatch(e.title.strip()))
               and ax._same(_web_parent(e.ref), frame)]
    if not choices:
        return None
    bound.require()
    image, _ = screen._grab_window(bound.wid)
    selected = [e.ref for e in choices if _icon_match(image, bound.frame, pen.visible, e.visible)]
    return selected[0] if len(selected) == 1 else None


@pooled
def _web_board(bound, document):
    bound.require()
    if marks._document(bound) != document:
        raise ValueError(_LOST)
    items = ax.visible_controls(bound.ref, .85, content_first=True, publish=False)
    if any(e.role in {"AXSheet", "AXDialog", "AXMenu"} or e.subrole == "AXDialog" for e in items):
        raise ValueError(_LOST)
    x, y, w, h = bound.frame
    hit = ax._element_at(x+w/2, y+h/2)
    if not hit:
        return None
    direct = _drawing_area(hit)
    frame_hit = _web_parent(hit) if direct else hit
    area = next((e for e in items if e.role == "AXWebArea" and e.visible
                 and (direct or _CANVAS.search(e.title)) and ax._same(e.ref, frame_hit)), None)
    if not area or not area.visible or not bound.owns(hit) or min(area.visible[2:]) < 260:
        return None
    tools = [e for e in items if e.visible and e.enabled and e.role in _TOOL_ROLES and bound.owns(e.ref)]
    pens = [e for e in tools if _PEN.fullmatch(e.title.strip()) and "AXPress" in e.actions]
    if not pens:
        return None
    # A secondary brush palette may also have an identically named pen.
    pen = pens[0]
    frame = _web_parent(pen.ref)
    if not frame or ax.secure(pen.ref):
        return None
    if direct:
        box = ax.visible_frame(hit)
        if (not ax._same(frame, frame_hit) or not box or min(box[2:]) < 260
                or ax._clip(area.visible, box) != box):
            return None
        canvas, label = hit, ax._attr(hit, "AXTitle")
    else:
        parent = ax._attr(frame, "AXParent")
        if (ax.visible_frame(frame) != area.visible
                or not (ax._same(frame, hit) or ax._same(_web_parent(parent), hit))):
            return None
        box, label = area.visible, area.title
        canvas = _canvas_in(frame, box)
    if not canvas or not bound.owns(canvas):
        return None
    palette = _palette_pen(bound, tools, frame, pen)
    if len(pens) != 1 and not palette:
        raise ValueError("I couldn't identify a unique pen on the board.")
    return _Board(hit, pen.ref, box, document, label, canvas, palette), pen


async def _prepare(bound, document, ctx, source):
    try:
        located = await asyncio.to_thread(_locate, bound, document)
    except ValueError:
        if "ax_press" not in source or not (match := await asyncio.to_thread(_web_board, bound, document)):
            raise
    else:
        if not await asyncio.to_thread(_web_parent, located.surface):
            return located
        match = await asyncio.to_thread(_web_board, bound, document)
        if not match or not ax._same(match[0].surface, located.surface):
            raise ValueError(_LOST)
    if focus.front_app()[1] != bound.pid:
        raise ValueError("Please keep this whiteboard in front while I draw with its pen.")
    board, pen = match
    if not _selected(pen.ref) and not board.palette:
        ax._issue([pen])
        out = await source.invoke("ax_press", {"id": pen.id}, replace(ctx, origin="user"))
        if out.halt or not out.ok:
            raise ValueError("I couldn't activate the drawing pen.")
        for delay in (.14, .22, .35):
            await asyncio.sleep(delay)
            match = await asyncio.to_thread(_web_board, bound, document)
            if match and (match[0].palette or _selected(match[1].ref)):
                if not ax._same(match[0].canvas, board.canvas) or not ax._same(match[0].surface, board.surface):
                    raise ValueError(_LOST)
                board = match[0]
                break
        else:
            raise ValueError("The drawing app didn't confirm its pen tool. I left the board untouched.")
    await asyncio.to_thread(_validate, bound, board)
    return board


def _selected(ref):
    data = ax._attrs(ref, ("AXRole", "AXTitle", "AXDescription", "AXLabel", "AXValue",
                           "AXSelected", "AXPressed", "AXEnabled", "AXHidden"))
    name = ax._label_words(data).strip()
    states = {str(data[k]).casefold() for k in ("AXSelected", "AXPressed", "AXValue") if data.get(k) is not None}
    states.discard("")
    active = bool(states & {"1", "1.0", "true", "on"}) if states else name.casefold().endswith(" selected")
    return (data.get("AXRole") in _TOOL_ROLES and _PEN.fullmatch(name)
            and data.get("AXEnabled") != 0 and not data.get("AXHidden") and active)


def _label(ref):
    data = ax._attrs(ref, ("AXRole", "AXTitle", "AXLabel", "AXDescription", "AXHidden", "AXEnabled"))
    title = ax._label_words(data).strip()
    if (data.get("AXRole") in _SURFACE_ROLES and not data.get("AXHidden") and data.get("AXEnabled") != 0
            and _CANVAS.search(title)):
        return title
    return ""


def _validate(bound, board):
    if (background.current() is not bound or not bound.valid()
            or marks._document(bound) != board.document
            or not bound.owns(board.surface) or not bound.owns(board.pen)
            or ax.secure(board.surface) or ax.secure(board.pen)
            or ax.visible_frame(board.surface) != board.box or not ax.visible_frame(board.pen)):
        raise ValueError(_LOST)
    if board.canvas is not None:
        if (focus.front_app()[1] != bound.pid or not bound.owns(board.canvas)
                or ax.visible_frame(board.canvas) != board.box
                or not _drawing_area(board.canvas) or ax._attr(board.surface, "AXTitle") != board.label
                or not _PEN.fullmatch(str(ax._attr(board.pen, "AXTitle") or ""))
                or not (_selected(board.pen) or (board.palette and bound.owns(board.palette)
                        and ax.visible_frame(board.palette)
                        and _checked(board.palette)))):
            raise ValueError(_LOST)
    elif _label(board.surface) != board.label or not _selected(board.pen):
        raise ValueError(_LOST)


@pooled
def _locate(bound, document):
    bound.require()
    if ax._expose_web(bound.pid, ax._app_el(bound.pid)):
        ax._web_settle(bound.ref)
    items = ax.visible_controls(bound.ref, .85, publish=False)
    if any(e.role in {"AXSheet", "AXDialog", "AXMenu"} or e.subrole == "AXDialog" for e in items):
        raise ValueError("Close the dialog or menu covering the whiteboard first.")
    pens = [e.ref for e in items if e.role in _TOOL_ROLES and _PEN.fullmatch(e.title.strip()) and _selected(e.ref)]
    if len(pens) != 1:
        raise ValueError("Select a pen or pencil on the board so I can verify the active drawing tool.")
    candidates = [e.ref for e in items if e.role in _SURFACE_ROLES and _CANVAS.search(e.title)]
    # AX walks list images but omit containers. Native and web drawing surfaces
    # can identify themselves as groups when hit tested directly.
    x, y, w, h = bound.frame
    center = ax._element_at(x + w/2, y + h/2)
    if center is not None and not any(ax._same(center, ref) for ref in candidates) and _label(center):
        candidates.append(center)
    boards = []
    for ref in candidates:
        box, label = ax.visible_frame(ref), _label(ref)
        if box and min(box[2:]) >= 160 and label and ax._clip(bound.frame, box) == box:
            boards.append(_Board(ref, pens[0], box, document, label))
    if len(boards) != 1:
        raise ValueError("I need one visible drawing canvas identified by Accessibility in this window.")
    _validate(bound, boards[0])
    return boards[0]


@pooled
def _pixels(bound, board):
    _validate(bound, board)
    image, _ = screen._grab_window(bound.wid)
    x, y, w, h = bound.frame
    left, top, width, height = board.box
    sx, sy = image.width/w, image.height/h
    if abs(sx-sy) > .02 or min(sx, sy) < .95:
        raise ValueError("I couldn't map the window pixels back to this canvas.")
    region = ((left-x)*sx, (top-y)*sy, (left+width-x)*sx, (top+height-y)*sy)
    return image.crop(region).convert("RGB")


async def _stroke(bound, board, path, pen=None):
    target = await pointer.probe([path[0], path[-1]])
    if not all(ax._same(h.el, board.surface) for h in target.hits):
        raise ValueError(_LOST)
    labels = [(h.label, h.app) for h in target.hits] + [(board.label, bound.app)]
    if await gates._gate_drop({}, target) or await gates._gate_click({}, labels, "drag"):
        raise ValueError("I can't verify this as a safe drawing surface.")
    cancel = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(
        pooled(inp.ink_stroke), bound, board.surface, path, cancel, lambda: _validate(bound, board), pen=pen))
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel.set()
        await asyncio.gather(worker, return_exceptions=True)  # release before leaving the bound window
        raise


async def perform(scene, task, ctx, source, job, bound, front):
    """Only the user's own direct instruction on a previously bound, visible drawing surface."""
    if (not bound or not front or background.current() is not bound or task.launch
            or (bound.pid, bound.wid) != (front.pid, front.wid)
            or (task.app and task.app.casefold() != bound.app.casefold())
            or not drawing.direct(task, ctx) or not drawing.matches(task.goal)
            or (drawing.local(task) and ctx.extras.get(drawing.ACTIVE_BOARD) is not bound)
            or any(tool not in source for tool in ("drag", "ax_tree", "screenshot"))):
        return _pause("I need a direct drawing request on the current whiteboard and permission to read and drag there.")
    if error := gates._needs_input():
        return _pause(error)
    if not screen.can_capture():
        return _pause("Enable Screen Recording so I can check for existing work and verify each drawing.")
    name = "draw_on_canvas"
    await bus().tool_start(name, {}, job=job)
    result = _pause("I couldn't verify the board. Please check it before trying again.")
    try:
        gates._taint(ctx, "screen")
        board = await _prepare(bound, front.document, ctx, source)
        box = board.box
        if board.canvas is not None:
            x, y, w, h = box
            box = x+.1*w, y+.1*h, .8*w, .8*h
        before = await asyncio.to_thread(_pixels, bound, board)
        pen = None
        if board.canvas is not None:
            paths = await asyncio.to_thread(_place, scene, before, board.box, box)
            pen = inp.ForegroundPen(bound, board.surface, box)
        else:
            paths = _paths(scene, box)
            if not _blank(before, board.box, paths):
                raise ValueError(_BLANK)
        checked = 0.0
        for n, path in enumerate(paths, 1):
            await _stroke(bound, board, path, pen)
            if n in (1, len(paths)) or monotonic() - checked > 1.25:
                for delay in (.05, .16):
                    await asyncio.sleep(delay)
                    after = await asyncio.to_thread(_pixels, bound, board)
                    if await asyncio.to_thread(_verify_ink, before, after, board, paths[:n]):
                        break
                else:
                    raise ValueError(_NO_INK + gates._input_doubt())
                checked = monotonic()
        result = AgentResult("I drew and verified the outlines on the board using its selected pen.")
    except ValueError as exc:
        result = _pause(str(exc))
    except (ax.OffLimits, pointer.Refused):
        result = _pause(_LOST)
    except Exception as exc:
        log.info("[board] unable to verify drawing (%s)", type(exc).__name__)
    finally:
        await bus().tool_end(name, result.stopped == "done", result.text, job=job)
    return result


def _verify_ink(before, after, board, paths):
    if board.canvas is None:
        return _verified(before, after, board.box, paths)
    # Exclude toolbar state changes such as the Undo button becoming enabled.
    x, y, w, h = board.box
    u, v = round(before.width * .1), round(before.height * .1)
    rect = u, v, before.width-u, before.height-v
    return _verified(before.crop(rect), after.crop(rect), (x+w*.1, y+h*.1, .8*w, .8*h), paths)
