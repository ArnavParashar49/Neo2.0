"""Resolve opaque foreground contours before a physical pen touches the board."""

from __future__ import annotations

import math
from itertools import pairwise


def _visible(path, mask, remaining):
    """Keep original vertices, sampling only to find transitions across a silhouette."""
    points = path["points"]
    if path["closed"]:
        points = [*points, points[0]]
    parts, run = [], []
    last = None
    for a, b in pairwise(points):
        count = max(1, math.ceil(math.dist(a, b)))
        remaining -= count
        if remaining < 0:
            raise ValueError("too many outline intersections")
        if last is None:
            last = bool(mask[round(a[0]), round(a[1])])
            if not last:
                run.append(a)
        for i in range(1, count+1):
            x, y = a[0]+(b[0]-a[0])*i/count, a[1]+(b[1]-a[1])*i/count
            covered = bool(mask[round(x), round(y)])
            if covered != last:
                if covered:
                    run.append([x, y])
                    parts.append(run)
                    run = []
                else:
                    run = [[x, y]]
            last = covered
        if not last and run[-1] != b:
            run.append(b)
    if run:
        if not parts and run == points:
            return [path], remaining
        if parts and path["closed"] and run[-1] == parts[0][0]:
            parts[0] = run + parts[0][1:]
        else:
            parts.append(run)
    return [dict(path, closed=False, fill=None, points=line) for line in parts
            if sum(math.dist(a, b) for a, b in pairwise(line)) >= 3], remaining


def outlines(scene):
    """The mask belongs to this newly generated illustration, never to existing board pixels."""
    from PIL import Image, ImageDraw

    mask = Image.new("1", (scene["width"]+1, scene["height"]+1))
    paint = ImageDraw.Draw(mask)
    front = []
    opaque = False
    remaining = 320_000
    for stroke in reversed(scene["strokes"]):
        if opaque and "points" in stroke:
            parts, remaining = _visible(stroke, mask.load(), remaining)
            front.extend(reversed(parts))
        else:
            front.append(stroke)
        if len(front) > 240:
            raise ValueError("too many visible strokes")
        if stroke.get("fill") and stroke.get("closed"):
            paint.polygon([tuple(p) for p in stroke["points"]], fill=1)
            opaque = True
    return dict(scene, strokes=front[::-1])
