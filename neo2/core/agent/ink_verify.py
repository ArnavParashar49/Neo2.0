"""Map local scene coordinates into a bounded drawing area and verify the resulting pen marks."""
from __future__ import annotations

import math
from itertools import pairwise

from PIL import ImageChops, ImageDraw


def _offset(path, amount):
    """Parallel pen pass. Use the bisector at joins and a shared normal at a closed seam."""
    closed = path[0] == path[-1]
    result = []
    for i, (x, y) in enumerate(path):
        a = path[i-1] if i else path[-2] if closed else path[0]
        b = path[i+1] if i+1 < len(path) else path[1] if closed else path[-1]
        dx, dy = b[0]-a[0], b[1]-a[1]
        scale = amount/max(.001, math.hypot(dx, dy))
        result.append((x-dy*scale, y+dx*scale))
    return result


def paths(scene, box):
    """Fit one scene, never interpreting its coordinates as window or desktop positions."""
    x, y, w, h = box
    width, height = float(scene["width"]), float(scene["height"])
    strokes = scene["strokes"]
    if not (all(math.isfinite(c) for c in box) and min(w, h) > 0
            and 1 <= width <= 16384 and 1 <= height <= 16384 and 1 <= len(strokes) <= 240):
        raise ValueError("I can't safely fit that drawing on the board.")
    scale = .86 * min(w / width, h / height)
    left, top = x + (w - width * scale)/2, y + (h - height * scale)/2
    paths = []
    count = 0
    for stroke in strokes:
        if "text" in stroke:
            raise ValueError("I need pen outlines for lettering on an external board.")
        points: list[tuple[float, float]] = []
        for a, b in stroke["points"]:
            if not (type(a) in (float, int) and type(b) in (float, int) and 0 <= a <= width and 0 <= b <= height):
                raise ValueError("Part of the drawing lies outside the canvas.")
            p = (left + a * scale, top + b * scale)
            if not points or p != points[-1]:
                points.append(p)
        if len(points) < 2:
            raise ValueError("I couldn't verify a complete pen stroke.")
        if stroke.get("closed") and points[-1] != points[0]:
            points.append(points[0])
        path = [points[0]]
        for (u, v), (a, b) in pairwise(points):
            steps = math.ceil(math.hypot(a-u, b-v)/28)
            count += steps
            if count > 6400:
                raise ValueError("The sketch is too detailed for a single drawing pass.")
            path.extend((u + (a-u)*i/steps, v + (b-v)*i/steps) for i in range(1, steps + 1))
        paths.append(path)
        # Add emphasis with adjacent ink, leaving the user's brush settings untouched.
        if stroke.get("bold") and min(w, h) >= 180:
            offset = min(2.6, 3.2*scale)
            if count + 2*len(path) <= 6400 and len(paths) <= 238:
                paths.extend([_offset(path, offset), _offset(path, -offset)])
                count += 2*len(path)
    if len(paths) > 240:
        raise ValueError("The sketch is too detailed for a single drawing pass.")
    # Check one substantial, real stroke before continuing. Never add a test mark.
    def span(path):
        return max(max(axis) - min(axis) for axis in zip(*path, strict=True))
    first = max(paths, key=span)
    if span(first) < 32:
        raise ValueError("The drawing is too small to verify on this board.")
    paths.remove(first)
    return [first, *paths]


def mapped(image, box, paths):
    x, y, w, h = box
    return [[((a-x)*image.width/w, (b-y)*image.height/h) for a, b in path] for path in paths]


def blank(image, box, paths):
    # Preserve existing work and avoid tool palettes, handles or controls inside the canvas.
    if not paths:
        return False
    xs, ys = zip(*(p for path in mapped(image, box, paths) for p in path), strict=True)
    pad = max(4, round(7 * image.width / box[2]))
    region = (min(xs)-pad, min(ys)-pad, max(xs)+pad, max(ys)+pad)
    crop = image.crop(region).convert("RGB")
    limits = crop.getextrema()
    if all(high-low <= 12 for low, high in limits):
        return True
    # Neutral graph paper can have slightly darker intersections. Require a repeated
    # pattern in both axes, mostly paper, no colored pixels and no high-contrast ink.
    lo, hi = min(a for a, _ in limits), max(b for _, b in limits)
    if hi-lo > 34:
        return False
    r, g, b = crop.split()
    if max(ImageChops.difference(r, c).getextrema()[1] for c in (g, b)) > 2:
        return False
    hist = g.histogram()
    paper = max(range(256), key=hist.__getitem__)
    w, h = crop.size
    if hist[paper] < .70*w*h:
        return False

    def ruled(axis, size, length):
        peaks = [i for i in range(size) if sum(abs(g.getpixel(axis(i, int(j*length/13)))-paper) > 3
                 for j in range(13)) >= 10]
        starts = [v for i, v in enumerate(peaks) if not i or v-peaks[i-1] > 1]
        gaps = sorted(b-a for a, b in pairwise(starts))
        if len(gaps) < 2 or len(peaks) > size*.23:
            return False
        period = gaps[len(gaps)//2]
        return period >= 6 and sum(abs(v-period) <= 2 for v in gaps) >= .7*len(gaps)

    return ruled(lambda i, j: (i, j), w, h) and ruled(lambda i, j: (j, i), h, w)


def _spaces(image, box):
    """Largest empty rectangles on a coarse occupancy map. Only proposes positions."""
    from PIL import Image

    x, y, w, h = box
    cols, rows = min(52, int(w/10)), min(40, int(h/10))
    if min(cols, rows) < 2:
        return
    bands = image.convert("RGB").split()
    masks = []
    for band in bands:
        hist = band.histogram()
        paper = max(range(256), key=hist.__getitem__)
        masks.append(band.point([255 if abs(n-paper) > 34 else 0 for n in range(256)]))
    mask = ImageChops.lighter(ImageChops.lighter(*masks[:2]), masks[2])
    small = mask.resize((cols, rows), Image.Resampling.BOX)
    heights = [0]*cols
    for j in range(rows):
        stack: list[tuple[int, int]] = []
        for i in range(cols+1):
            value = 0
            if i < cols:
                value = heights[i] = 0 if small.getpixel((i, j)) else heights[i]+1
            start = i
            while stack and stack[-1][1] > value:
                start, high = stack.pop()
                yield x+w*start/cols, y+h*(j+1-high)/rows, w*(i-start)/cols, h*high/rows
            if value and (not stack or stack[-1][1] < value):
                stack.append((start, value))


def place(scene, image, canvas_box, inner_box):
    """Keep existing work intact. Fit the actual ink, including bold passes, into free space."""
    original = paths(scene, inner_box)
    if blank(image, canvas_box, original):
        return original
    x, y, w, h = inner_box
    left, top, wide, high = canvas_box
    sx, sy = image.width/wide, image.height/high
    area = image.crop(((x-left)*sx, (y-top)*sy, (x+w-left)*sx, (y+h-top)*sy))
    xs, ys = zip(*(p for line in original for p in line), strict=True)
    cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
    dx, dy = max(xs)-min(xs), max(ys)-min(ys)
    candidates = []
    for a, b, width, height in _spaces(area, inner_box):
        scale = min(1, (width-26)/max(dx, 1), (height-26)/max(dy, 1))
        if scale < .24 or max(dx, dy)*scale < min(135, max(dx, dy)):
            continue
        u, v = a+width/2, b+height/2
        candidates.append((scale, -math.hypot(u-cx, v-cy), u, v))
    for scale, _, u, v in sorted(candidates, reverse=True)[:16]:
        shifted = [[(u+(a-cx)*scale, v+(b-cy)*scale) for a, b in line] for line in original]
        if blank(image, canvas_box, shifted):
            return shifted
    raise ValueError("I couldn't find a clear area large enough. Move to an empty part of the board.")


def verified(before, after, box, paths):
    """Require actual changed pixels along the whole trajectory."""
    if before.size != after.size or not paths or any(len(path) < 2 for path in paths):
        return False
    r, g, b = ImageChops.difference(before.convert("RGB"), after.convert("RGB")).split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point([255 if n >= 25 else 0 for n in range(256)])
    if mask.getbbox() is None:
        return False
    radius = max(3, round(4 * after.width / box[2]))
    scaled = mapped(after, box, paths)
    for path in scaled:
        seen = total = 0
        for (x, y), (u, v) in pairwise(path):
            steps = max(1, math.ceil(math.hypot(u-x, v-y) / radius))
            total += steps
            for i in range(steps):
                a, b = x+(u-x)*i/steps, y+(v-y)*i/steps
                seen += bool(mask.crop((a-radius, b-radius, a+radius, b+radius)).getbbox())
        if seen < .84 * total:
            return False
    # Fail if a page transition, pan or other unexpected changes accompanied the strokes.
    draw = ImageDraw.Draw(mask)
    for path in scaled:
        draw.line(path, fill=0, width=6*radius, joint="curve")
        # A round brush leaves a semicircle of ink beyond each endpoint.
        for x, y in (path[0], path[-1]):
            draw.ellipse((x-2*radius, y-2*radius, x+2*radius, y+2*radius), fill=0)
    return mask.histogram()[255] < 4*radius**2
