"""Convert short labels to pen contours for boards without a text tool."""

from collections.abc import Iterator

from neo2.core.agent.ink_geometry import _ALIGN, Point, _color, _curve, _label, _number
from neo2.core.decide._objc import pooled

# Match the external pen's limits. Its final board-space interpolation has a separate step budget.
_MAX_STROKES, _MAX_POINTS = 240, 6400
_NO_GLYPH = "A character in this label has no drawable font outline."
_TOO_LARGE = "The lettering or drawing is too detailed for one whiteboard pass."


def _contours(path, position) -> Iterator[list[Point]]:
    import Quartz as q

    # CGPathElement's point array is valid only inside the callback.
    operations = []
    sizes = {
        q.kCGPathElementMoveToPoint: 1,
        q.kCGPathElementAddLineToPoint: 1,
        q.kCGPathElementAddQuadCurveToPoint: 2,
        q.kCGPathElementAddCurveToPoint: 3,
        q.kCGPathElementCloseSubpath: 0,
    }

    def visit(_, element):
        vertices = []
        for i in range(sizes[element.type]):
            p = element.points[i]
            vertices.append((position.x + p.x, -position.y - p.y))  # font y increases upward
        operations.append((element.type, vertices))

    q.CGPathApply(path, None, visit)
    points: list[Point] = []
    for op, vertices in operations:
        if op == q.kCGPathElementMoveToPoint:
            if points:
                raise ValueError(_NO_GLYPH)
            points = vertices
        elif not points:
            raise ValueError(_NO_GLYPH)
        elif op == q.kCGPathElementCloseSubpath:
            if points[-1] == points[0]:
                points.pop()
            if len(set(points)) < 3:
                raise ValueError(_NO_GLYPH)
            yield points
            points = []
        elif op == q.kCGPathElementAddLineToPoint:
            if points[-1] != vertices[0]:
                points.extend(vertices)
        else:
            points.extend(_curve((points[-1], *vertices)))
        if len(points) > _MAX_POINTS:
            raise ValueError(_TOO_LARGE)
    if points or not operations:
        raise ValueError(_NO_GLYPH)


def _shape(text: str, size: float) -> Iterator[list[Point]]:
    """Use the system shaper, retaining kerning, ligatures, fallback fonts and script order."""
    try:
        import CoreText as ct
        from Foundation import NSAttributedString
    except ImportError as exc:
        raise ValueError("Drawing lettering requires macOS CoreText.") from exc

    font = ct.CTFontCreateWithName("HelveticaNeue", size, None)
    attributed = NSAttributedString.alloc().initWithString_attributes_(text, {ct.kCTFontAttributeName: font})
    line = ct.CTLineCreateWithAttributedString(attributed)
    # Core Text indices count UTF-16 code units, including both halves of a surrogate pair.
    utf16 = text.encode("utf-16-le")
    for run in ct.CTLineGetGlyphRuns(line):
        font = ct.CTRunGetAttributes(run)[ct.kCTFontAttributeName]
        if (
            ct.CTFontCopyPostScriptName(font) == "LastResort"
            or ct.CTFontGetSymbolicTraits(font) & ct.kCTFontColorGlyphsTrait
        ):
            raise ValueError(_NO_GLYPH)
        span = (0, ct.CTRunGetGlyphCount(run))
        glyphs = ct.CTRunGetGlyphs(run, span, None)
        positions = ct.CTRunGetPositions(run, span, None)
        indices = ct.CTRunGetStringIndices(run, span, None)
        for glyph, pos, index in zip(glyphs, positions, indices, strict=True):
            if utf16[index * 2 : index * 2 + 2] == b" \x00":
                continue
            path = ct.CTFontCreatePathForGlyph(font, glyph, None) if glyph else None
            if path is None:
                raise ValueError(_NO_GLYPH)
            yield from _contours(path, pos)


def _lettering(stroke: dict) -> Iterator[dict]:
    text, align = stroke["text"], stroke.get("align", "center")
    _label(text, align)
    size = _number(stroke.get("size"), 1, 4096)
    x, y = _number(stroke.get("x"), 0, 16384), _number(stroke.get("y"), 0, 16384)
    color = _color(stroke.get("color"))
    contours: list[list[Point]] = []
    count = 0
    for contour in _shape(text, size):
        count += len(contour)
        if count > _MAX_POINTS or len(contours) >= _MAX_STROKES:
            raise ValueError(_TOO_LARGE)
        contours.append(contour)
    if not contours:
        raise ValueError(_NO_GLYPH)
    xs, ys = zip(*(p for contour in contours for p in contour), strict=True)
    dx = x - min(xs) - _ALIGN[align] * (max(xs) - min(xs))
    dy = y - (max(ys) + min(ys)) / 2
    for contour in contours:
        points = [[a + dx, b + dy] for a, b in contour]
        yield dict(points=points, color=color, width=max(1.0, size / 22), closed=True, fill=None)


@pooled
def outline(scene: dict) -> dict:
    """Turn a compiled scene into all-pen strokes, or reject it before any input is sent."""
    width = _number(scene.get("width"), 1, 16384)
    height = _number(scene.get("height"), 1, 16384)
    source = scene.get("strokes")
    if not isinstance(source, list) or not 1 <= len(source) <= _MAX_STROKES:
        raise ValueError("Expected 1 to 240 strokes.")
    count = 0
    strokes: list[dict] = []
    for item in source:
        if not isinstance(item, dict):
            raise ValueError("Invalid drawing stroke.")
        for stroke in _lettering(item) if "text" in item else (item,):
            points = stroke.get("points")
            if not isinstance(points, list) or len(points) < 2:
                raise ValueError("Expected a complete pen stroke.")
            count += len(points)
            if count > _MAX_POINTS or len(strokes) >= _MAX_STROKES:
                raise ValueError(_TOO_LARGE)
            for p in points:
                if not isinstance(p, (tuple, list)) or len(p) != 2:
                    raise ValueError("Invalid drawing point.")
                _number(p[0], 0, width)
                _number(p[1], 0, height)
            strokes.append(stroke)
    return dict(scene, strokes=strokes)
