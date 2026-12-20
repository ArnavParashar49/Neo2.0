"""Trace a matching system glyph for a single familiar subject, entirely on-device.

No downloaded pictures or stored paths. Only an exact noun match can use this
shortcut. Scene composition, style and viewing instructions stay with the planner.
"""
from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_FONT = Path("/System/Library/Fonts/Apple Color Emoji.ttc")
_SUBJECT = re.compile(r"(?:an? |the )?(?:(?:black[- ]and[- ]white|monochrome) )?([a-z]+(?: [a-z]+){0,3})$")


def _glyph(subject):
    from rich.emoji import Emoji

    m = _SUBJECT.fullmatch(subject.lower())
    if not m or not _FONT.is_file():
        return None
    alias = ":" + m[1].replace(" ", "_") + ":"
    symbol = Emoji.replace(alias)
    if symbol == alias or len(symbol.rstrip("\ufe0f")) != 1:
        return None
    font = ImageFont.truetype(str(_FONT), 160)
    stamp = Image.new("RGBA", (160, 160))
    ImageDraw.Draw(stamp).text((0, 0), symbol, font=font, embedded_color=True)
    return stamp


def _edges(stamp):
    """Follow ridges of local color contrast, preserving the silhouette separately."""
    import numpy as np
    from scipy import ndimage as nd

    rgba = np.pad(np.asarray(stamp, dtype=np.float32), ((5, 5), (5, 5), (0, 0)))
    alpha = rgba[..., 3:]/255
    image = nd.gaussian_filter(rgba[..., :3]*alpha + 255*(1-alpha), (.74, .74, 0))
    image = np.concatenate([image, nd.gaussian_filter(215*alpha, (1, 1, 0))], axis=2)
    gy, gx = np.gradient(image, axis=(0, 1))
    # The dominant direction of the local RGB contrast tensor is the edge normal.
    xx, yy, xy = ((a*b).sum(axis=-1) for a, b in ((gx, gx), (gy, gy), (gx, gy)))
    theta = .5*np.arctan2(2*xy, xx-yy)
    strength = np.sqrt((xx+yy+np.hypot(xx-yy, 2*xy))*.5)
    n = np.stack((np.sin(theta), np.cos(theta)))
    grid = np.indices(strength.shape)
    lo, hi = (nd.map_coordinates(strength, grid+direction*n, order=1) for direction in (-1, 1))
    ridge = (strength > lo) & (strength >= hi)
    good = nd.binary_propagation(ridge & (strength > 26), mask=ridge & (strength > 12))
    # Interpolate the peak across pixels to avoid stair steps on diagonals.
    shift = .5*(hi-lo)/np.maximum(2*strength-lo-hi, .001)
    positions = grid+n*np.clip(shift, -.5, .5)
    return {tuple(p): tuple(map(float, q[::-1])) for p, q in zip(np.argwhere(good), positions[:, good].T, strict=True)}


def _chains(points):
    """Link each edge once. Continue tangent to the last segment through junctions."""
    remaining = set(points)
    def around(p):
        y, x = p
        return [(y+i, x+j) for i in (-1, 0, 1) for j in (-1, 0, 1)
                if (i or j) and (y+i, x+j) in remaining]

    for start in sorted(points, key=lambda p: len(around(p))):
        if start not in remaining:
            continue
        remaining.remove(start)
        path = [points[start]]
        for _ in range(2):
            p = start
            while choices := around(p):
                x, y = path[-1]
                a, b = path[max(0, len(path)-4)]
                length = max(1, math.hypot(x-a, y-b))
                aim = x+.85*(x-a)/length, y+.85*(y-b)/length
                p = min(choices, key=lambda q: math.dist(points[q], aim))
                path.append(points[p])
                remaining.remove(p)
            path.reverse()
        if len(path) >= 5:
            yield path


def _reduce(points, error=.5):
    """Simplify nearly straight sections while retaining corners and smooth arcs."""
    keep = {0, len(points)-1}
    stack = [(0, len(points)-1)]
    while stack:
        a, b = stack.pop()
        x, y = points[a]
        dx, dy = points[b][0]-x, points[b][1]-y
        norm = dx*dx+dy*dy or 1
        peak, index = error, None
        for i in range(a+1, b):
            u, v = points[i][0]-x, points[i][1]-y
            t = max(0, min(1, (u*dx+v*dy)/norm))
            dist = math.hypot(u-dx*t, v-dy*t)
            if dist > peak:
                peak, index = dist, i
        if index is not None:
            keep.add(index)
            stack.extend(((a, index), (index, b)))
    return [points[i] for i in sorted(keep)]


def _rings(paths):
    """Recover concentric circular parts from partial arcs broken up by lighting."""
    import numpy as np

    arcs = []
    for path in paths:
        if len(path) < 15:
            continue
        xy = np.asarray(path)
        # Least squares on x² + y² = 2cx*x + 2cy*y + k.
        (x, y, _), _, rank, _ = np.linalg.lstsq(np.c_[xy*2, np.ones(len(xy))],
                                                 (xy*xy).sum(axis=1), rcond=None)
        radii = np.linalg.norm(xy-[x, y], axis=1)
        radius = float(radii.mean())
        if rank == 3 and radius >= 6 and radii.std() < .38 and len(path) >= 1.8*radius:
            arcs.append((float(x), float(y), radius, len(path)/radius))
    found: list[tuple[float, float, float]] = []
    for x, y, r, span in arcs:
        if span < 5.6 or any(math.dist((x, y), (a, b)) < size for a, b, size in found):
            continue
        group = [s for a, b, s, _ in arcs if math.hypot(a-x, b-y) < 1.7 and .5*r < s < 2*r]
        if len(group) >= 4 and min(group) < .8*r and max(group) > 1.35*r:
            outer = max(group)
            if min(x, y, 170-x, 170-y) >= outer:
                found.append((x, y, outer))
    return found


def trace(subject):
    from neo2.core.agent.ink_geometry import compile_scene

    stamp = _glyph(subject)
    if not stamp:
        return None
    paths = list(_chains(_edges(stamp)))
    rings = _rings(paths)
    contours = []
    for path in paths:
        if any(all(math.hypot(a-x, b-y) < r+1.5 for a, b in path) for x, y, r in rings):
            continue
        length = sum(math.dist(a, b) for a, b in pairwise(path))
        if length < 6:
            continue
        closed = math.dist(path[0], path[-1]) < 2.5
        smooth = [path[0], *[((a[0]+2*b[0]+c[0])/4, (a[1]+2*b[1]+c[1])/4)
                           for a, b, c in zip(path, path[1:], path[2:], strict=False)], path[-1]]
        points = _reduce(smooth)
        if closed and len(points) > 3 and math.dist(points[-1], points[0]) < 1:
            points.pop()
        if len(points) > (2 if closed else 1):
            contours.append((length, points, closed))
    contours.sort(reverse=True)
    if not 3 <= len(contours) <= 95 or contours[0][0] < 65:
        return None
    strokes: list[dict] = [dict(points=[[x*4, y*4] for x, y in ps], closed=c, width=4,
                               fill=None, color="#181818") for _, ps, c in contours]
    for x, y, radius in rings:
        part = compile_scene([["radial", x*4, y*4, radius*4, 8]])
        strokes.extend(part["strokes"])
    if len(strokes) > 100 or sum(len(s["points"]) for s in strokes) > 3000:
        return None
    return dict(width=1200, height=800, strokes=strokes)


def compose(subject):
    """Lay out short lists only when every item has a matching contour."""
    from neo2.core.agent import ink_geometry

    single = trace(subject)
    if single:
        return single
    names = re.split(r"\s*,\s*(?:and )?|\s+(?:and|&)\s+", subject, flags=re.I)
    if not 2 <= len(names) <= 4:
        return None
    if not all(_SUBJECT.fullmatch(name.lower()) for name in names):
        return None
    rows = math.ceil(len(names)/2)
    strokes = []
    for i, name in enumerate(names):
        part = trace(name)
        if not part:
            return None
        height = 800/rows
        left = 300 if len(names) == 3 and i == 2 else 600*(i % 2)
        layout = ink_geometry.fit(part, (left+30, (i//2)*height+30, 540, height-60))
        for original, stroke in zip(part["strokes"], layout["strokes"], strict=True):
            stroke["width"] = original["width"]
            strokes.append(stroke)
    if len(strokes) > 130 or sum(len(s["points"]) for s in strokes) > 3600:
        return None
    return dict(width=1200, height=800, strokes=strokes)
