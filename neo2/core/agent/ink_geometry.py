"""Compile a small, data-only drawing language into bounded, portable strokes."""

import math
import re
import unicodedata
from collections.abc import Iterator, Mapping
from itertools import pairwise
from typing import Any

_WIDTH, _HEIGHT = 1200, 800
_MAX_COMMANDS, _MAX_STROKES, _MAX_POINTS = 240, 256, 8192
_TOLERANCE = 0.45  # maximum curve-to-chord deviation in canvas units
type Point = tuple[float, float]

GRAMMAR = """Draw on a 1200 by 800 canvas, origin top left, y increases down. Stay inside the canvas.
Use a JSON array of command arrays, in paint order. Replace parameters with numbers or strings:
["pen","#223344",4] sets outline/text color and stroke width (1-48).
["fill","#aabbcc"] sets fill for closed shapes only. ["fill",null] turns fill off (default).
["line",x1,y1,x2,y2,...] polyline. ["polygon",x1,y1,x2,y2,x3,y3,...] closed polygon.
["rect",x,y,width,height] optional final corner radius. ["circle",cx,cy,r] or ["ellipse",cx,cy,rx,ry].
["rays",cx,cy,innerRadius,outerRadius,count] draws 3-24 evenly spaced radial segments around a center.
["radial",cx,cy,r,count] complete spoked disc with outer contour, inset rim, hub and 3-16 spokes.
["arrow",x1,y1,x2,y2]. ["path","M 20 30 Q 70 5 100 30 L 90 80 Z"] SVG path data, no markup.
Paths support M L H V Q T C S A Z and lowercase relative commands. End closed shapes with Z.
["text",x,y,size,"label"] short single line (size 8-144), centered vertically and horizontally.
Optional final text alignment "left", "center" or "right". At most 240 commands, 256 strokes, 8192 points."""

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "Q": 4, "T": 2, "C": 6, "S": 4, "A": 7, "Z": 0}
_ALIGN = {"left": 0.0, "center": 0.5, "right": 1.0}


def _number(value: Any, low: float = -4800, high: float = 4800) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"expected a number in [{low}, {high}]")
    return float(value)


def _color(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?", value):
        raise ValueError("expected a hex color")
    if len(value) == 4:
        value = "#" + "".join(c * 2 for c in value[1:])
    return value.lower()


def _label(text: Any, align: Any) -> None:
    if not isinstance(text, str) or not 1 <= len(text) <= 120 or not text.strip() or not text.isprintable():
        raise ValueError("expected a single printable label of up to 120 characters")
    if not isinstance(align, str) or align not in _ALIGN:
        raise ValueError("invalid text alignment")


def _point(x: float, y: float) -> Point:
    # Allow only floating-point noise at the edges.
    if not (-1e-7 <= x <= _WIDTH + 1e-7 and -1e-7 <= y <= _HEIGHT + 1e-7):
        raise ValueError("stroke outside the 1200 by 800 canvas")
    return max(0.0, min(x, _WIDTH)), max(0.0, min(y, _HEIGHT))


def _curve(points: tuple[Point, ...], depth: int = 0) -> Iterator[Point]:
    """Subdivide with de Casteljau until every control is close to the finite chord."""
    (x, y), (u, v) = points[0], points[-1]
    dx, dy = u - x, v - y
    length2 = dx * dx + dy * dy
    for a, b in points[1:-1]:
        t = max(0.0, min(1.0, ((a - x) * dx + (b - y) * dy) / length2)) if length2 else 0.0
        if math.hypot(a - x - t * dx, b - y - t * dy) > _TOLERANCE:
            break
    else:
        yield points[-1]
        return
    if depth >= 12:
        raise ValueError("curve too complex")
    left, right = [points[0]], [points[-1]]
    while len(points) > 1:
        points = tuple(((a + u) / 2, (b + v) / 2) for (a, b), (u, v) in pairwise(points))
        left.append(points[0])
        right.append(points[-1])
    yield from _curve(tuple(left), depth + 1)
    yield from _curve(tuple(reversed(right)), depth + 1)


def _arc(
    start: Point, end: Point, rx: float, ry: float, angle: float, large: float, sweep: float
) -> Iterator[Point]:
    """Convert SVG endpoint arc parameters to a rotated ellipse and sample by sagitta."""
    if start == end:
        return
    if not rx or not ry:
        yield end
        return
    if min(rx, ry) < 1e-6:
        raise ValueError("arc radius too small")
    rad = math.radians(angle % 360)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = (start[0] - end[0]) / 2, (start[1] - end[1]) / 2
    x, y = (c * dx + s * dy) / rx, (c * dy - s * dx) / ry
    distance = math.hypot(x, y)
    if distance < 1e-12:
        raise ValueError("arc endpoints too close")
    # SVG scales radii that cannot span the endpoints.
    scale = max(1.0, distance)
    rx, ry, x, y = rx * scale, ry * scale, x / scale, y / scale
    h = math.sqrt(max(0.0, 1 - x * x - y * y)) / min(1.0, distance)
    if large == sweep:
        h = -h
    ox, oy = y * h, -x * h
    cx = (start[0] + end[0]) / 2 + c * rx * ox - s * ry * oy
    cy = (start[1] + end[1]) / 2 + s * rx * ox + c * ry * oy
    theta = math.atan2(y - oy, x - ox)
    span = (math.atan2(-y - oy, -x - ox) - theta) % math.tau
    if not sweep:
        span -= math.tau
    steps = max(2, math.ceil(abs(span) / _angle_step(max(rx, ry))))
    if steps > _MAX_POINTS:
        raise ValueError("arc too complex")
    for i in range(1, steps):
        t = theta + span * i / steps
        u, v = rx * math.cos(t), ry * math.sin(t)
        yield cx + c * u - s * v, cy + s * u + c * v
    yield end


def _angle_step(radius: float) -> float:
    return min(math.pi / 4, math.sqrt(8 * _TOLERANCE / radius))


def _path_segments(data: str) -> Iterator[tuple[str, list[float]]]:
    """Read exactly one segment at a time, including implicit repetitions and compact arc flags."""
    if not isinstance(data, str) or not 0 < len(data) <= 16384:
        raise ValueError("expected bounded SVG path data")
    data = data.strip()
    pos, op = 0, ""
    while pos < len(data):
        explicit = data[pos].isalpha()
        if explicit:
            op = data[pos]
            pos += 1
        if not op.isascii() or op.upper() not in _ARITY:
            raise ValueError("unknown or missing path command")
        values = []
        for i in range(_ARITY[op.upper()]):
            while pos < len(data) and data[pos].isspace():
                pos += 1
            if (i or not explicit) and data.startswith(",", pos):
                pos += 1
                while pos < len(data) and data[pos].isspace():
                    pos += 1
            if op.upper() == "A" and i in (3, 4):
                if pos >= len(data) or data[pos] not in "01":
                    raise ValueError("invalid arc flag")
                values.append(float(data[pos]))
                pos += 1
            else:
                match = _NUMBER.match(data, pos)
                if not match or len(match[0]) > 40:
                    raise ValueError("invalid or missing path number")
                values.append(_number(float(match[0])))
                pos = match.end()
        yield op, values
        if op.upper() == "M":
            op = "l" if op == "m" else "L"
        elif op.upper() == "Z":
            op = ""
        while pos < len(data) and data[pos].isspace():
            pos += 1


def _path(data: str) -> Iterator[tuple[list[Point], bool]]:
    cursor = (0.0, 0.0)
    points: list[Point] = []
    reflected: Point = cursor
    previous = ""
    for op, args in _path_segments(data):
        cmd = op.upper()
        if not previous and cmd != "M":
            raise ValueError("a path must start with M")
        if cmd == "Z":
            if not points:
                raise ValueError("nothing to close")
            cursor = points[0]
            yield points, True
            points = []
        else:
            x, y = cursor
            if cmd == "H":
                end = (args[0] + (x if op.islower() else 0), y)
            elif cmd == "V":
                end = (x, args[0] + (y if op.islower() else 0))
            else:
                if op.islower():
                    for i in range(5 if cmd == "A" else 0, len(args), 2):
                        args[i] += x
                        args[i + 1] += y
                end = args[-2], args[-1]
            if cmd == "M":
                if points:
                    yield points, False
                points = [end]
            else:
                if not points:
                    points = [cursor]
                if cmd in ("C", "Q", "S", "T"):
                    controls = [(args[i], args[i + 1]) for i in range(0, len(args) - 2, 2)]
                    if cmd in ("S", "T"):
                        smooth = previous in (("C", "S") if cmd == "S" else ("Q", "T"))
                        controls.insert(0, reflected if smooth else cursor)
                    reflected = (2 * end[0] - controls[-1][0], 2 * end[1] - controls[-1][1])
                    points.extend(_curve((cursor, *controls, end)))
                elif cmd == "A":
                    if args[0] < 0 or args[1] < 0:
                        raise ValueError("negative arc radius")
                    points.extend(_arc(cursor, end, args[0], args[1], args[2], args[3], args[4]))
                else:
                    points.append(end)
            cursor = end
            if len(points) > _MAX_POINTS:
                raise ValueError("too many path points")
        previous = cmd
    if points:
        yield points, False
    if not previous:
        raise ValueError("empty path")


def _shapes(op: str, args: list, width: float) -> Iterator[tuple[list[Point], bool]]:
    if op == "path" and len(args) == 1:
        yield from _path(args[0])
        return
    a = [_number(value) for value in args]
    if op in ("line", "polygon") and len(a) % 2 == 0:
        yield list(zip(a[::2], a[1::2], strict=True)), op == "polygon"
    elif op == "radial" and len(a) == 4:
        x, y, radius, n = a
        if radius < 15 or not (3 <= n <= 16 and n.is_integer()):
            raise ValueError("invalid spoked disc")
        for ratio in (1, .73, .17):
            yield from _shapes("circle", [x, y, radius*ratio], width)
        yield from _shapes("rays", [x, y, radius*.17, radius*.73, n], width)
    elif op == "rays" and len(a) == 5:
        x, y, inside, outside, n = a
        if not (0 <= inside < outside and 3 <= n <= 24 and n.is_integer()):
            raise ValueError("invalid radial segments")
        for i in range(int(n)):
            t = math.tau*i/n
            yield [(x+r*math.cos(t), y+r*math.sin(t)) for r in (inside, outside)], False
    elif (op == "circle" and len(a) == 3) or (op == "ellipse" and len(a) == 4):
        x, y, rx = a[:3]
        ry = a[-1]
        if min(rx, ry) <= 0:
            raise ValueError("radii must be positive")
        count = 4 * math.ceil((math.pi / 2) / _angle_step(max(rx, ry)))
        angles = (math.tau * i / count for i in range(count))
        yield [(x + rx * math.cos(t), y + ry * math.sin(t)) for t in angles], True
    elif op == "rect" and len(a) in (4, 5):
        x, y, w, h = a[:4]
        r = a[4] if len(a) == 5 else 0
        if min(w, h) <= 0 or r < 0:
            raise ValueError("invalid rectangle dimensions")
        if not r:
            yield [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], True
            return
        r = min(r, w / 2, h / 2)
        corners = [(x + w - r, y + r), (x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r)]
        count = math.ceil((math.pi / 2) / _angle_step(r))
        points = []
        for i, (cx, cy) in enumerate(corners):
            for j in range(count + 1):
                t = (i - 1 + j / count) * math.pi / 2
                points.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        yield points, True
    elif op == "arrow" and len(a) == 4:
        x, y, u, v = a
        length = math.hypot(u - x, v - y)
        if not length:
            raise ValueError("zero-length arrow")
        size = min(length * 0.4, max(14.0, width * 4.0))
        dx, dy = size * (u - x) / length, size * (v - y) / length
        yield [(x, y), (u, v)], False
        yield [(u - dx - dy / 2, v - dy + dx / 2), (u, v), (u - dx + dy / 2, v - dy - dx / 2)], False
    else:
        raise ValueError("unknown shape or wrong number of parameters")


def compile_scene(commands: list) -> dict:
    """Validate the entire plan before the caller performs any drawing."""
    if not isinstance(commands, list) or not 1 <= len(commands) <= _MAX_COMMANDS:
        raise ValueError("expected 1 to 240 drawing commands")
    color, width, fill = "#223344", 4.0, None
    strokes: list[dict] = []
    count = 0
    for index, command in enumerate(commands, 1):
        try:
            if not isinstance(command, list) or not 1 <= len(command) <= 2 * _MAX_POINTS + 1:
                raise ValueError("expected a command array")
            op, *args = command
            if not isinstance(op, str):
                raise ValueError("expected a command name")
            if op == "pen" and len(args) == 2:
                color, width = _color(args[0]), _number(args[1], 1, 48)
            elif op == "fill" and len(args) == 1:
                fill = None if args[0] is None else _color(args[0])
            elif op == "text" and len(args) in (4, 5):
                x, y = _point(_number(args[0]), _number(args[1]))
                size, text = _number(args[2], 8, 144), args[3]
                align = args[4] if len(args) == 5 else "center"
                _label(text, align)
                strokes.append(dict(text=text, x=x, y=y, size=size, color=color, align=align))
            else:
                for part, (vertices, closed) in enumerate(_shapes(op, args, width)):
                    points: list[list[float]] = []
                    for vertex in vertices:
                        p = list(_point(*vertex))
                        if not points or points[-1] != p:
                            points.append(p)
                    if closed and len(points) > 1 and points[0] == points[-1]:
                        points.pop()
                    if len(points) < 2 or (closed and len(set(map(tuple, points))) < 3):
                        raise ValueError("too few distinct points")
                    count += len(points)
                    if count > _MAX_POINTS:
                        raise ValueError("too many drawing points")
                    strokes.append(
                        dict(
                            points=points,
                            color=color,
                            width=(min(4, width) if part else max(10, width)) if op == "radial" else width,
                            closed=closed,
                            fill=(fill or "#ffffff") if op == "radial" and not part else fill if closed else None,
                        )
                    )
            if len(strokes) > _MAX_STROKES:
                raise ValueError("too many strokes")
        except ValueError as exc:
            raise ValueError(f"command {index}: {exc}") from exc
    if not strokes:
        raise ValueError("drawing has no strokes")
    return {"width": _WIDTH, "height": _HEIGHT, "strokes": strokes}


def _bounds(stroke: dict) -> tuple[float, float, float, float]:
    if "text" in stroke:
        # Conservative estimate without a dependency on a specific font or graphics system.
        width = (
            sum(
                1.0 if unicodedata.east_asian_width(c) in ("W", "F") or c in "MW@%" else 0.7
                for c in stroke["text"]
            )
            * stroke["size"]
        )
        left = stroke["x"] - width * _ALIGN[stroke["align"]]
        pad = stroke["size"] * 0.65
        return left, stroke["y"] - pad, left + width, stroke["y"] + pad
    xs, ys = zip(*stroke["points"], strict=True)
    pad = stroke["width"] / 2
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def fit(scene: dict, box: tuple | list | Mapping) -> dict:
    """Uniformly fit the painted extents in (left, top, width, height), preserving the input."""
    if isinstance(box, Mapping):
        box = [box.get(k) for k in ("left", "top", "width", "height")]
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        raise ValueError("expected left, top, width, height")
    left, top, width, height = (_number(v, -1e6, 1e6) for v in box)
    if width <= 0 or height <= 0 or not scene.get("strokes"):
        raise ValueError("expected positive dimensions and a nonempty drawing")
    x1, y1, x2, y2 = zip(*(_bounds(s) for s in scene["strokes"]), strict=True)
    xmin, ymin, xmax, ymax = min(x1), min(y1), max(x2), max(y2)
    scale = min(width / (xmax - xmin), height / (ymax - ymin))
    dx = left + (width - (xmax + xmin) * scale) / 2
    dy = top + (height - (ymax + ymin) * scale) / 2
    strokes = []
    for s in scene["strokes"]:
        if "text" in s:
            strokes.append(dict(s, x=dx + scale * s["x"], y=dy + scale * s["y"], size=s["size"] * scale))
        else:
            points = [[dx + scale * x, dy + scale * y] for x, y in s["points"]]
            strokes.append(dict(s, points=points, width=s["width"] * scale))
    return dict(scene, strokes=strokes)
