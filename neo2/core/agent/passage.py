"""A local, read-once buffer for visible, line-wrapped transcription prompts."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from itertools import combinations
from statistics import median

from PIL import Image, ImageChops

from neo2.core.tools.computer import ocr


def printable(text: str) -> str:
    # Only a wrapped space can be synthesized. Never replay shortcuts, Return,
    # tabs, zero-width characters or formatting controls from the screen.
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    if not text or not text.isprintable() or len(text) > 4096:
        raise ValueError("The reading contains unsupported keystrokes.")
    return text.strip()


def _read(image):
    plan = ocr.plan_for("", want_fast=False)
    if not plan:
        raise ValueError("Local text recognition isn't available.")
    return ocr.read(ocr.Pixels(image, 0, 0, 1), plan=plan).lines


def _layout(lines):
    """Find aligned, regularly spaced lines. Ignore controls and interleaved answer rows."""
    candidates = [line for line in lines if line.conf >= .65 and len(line.text.split()) >= 2 and
                  len(line.text) >= 9 and line.box[2] >= 4 * line.box[3] and re.search(r"\w", line.text)]
    if not 2 <= len(candidates) <= 40:
        return ()
    candidates.sort(key=lambda line: line.center[1])
    best = ()
    for a, b in combinations(candidates, 2):
        h = max(a.box[3], b.box[3])
        gap = b.center[1] - a.center[1]
        if (gap < .95 * h or gap > h * 8 or abs(a.box[0] - b.box[0]) > .8 * h
                or min(a.box[3], b.box[3]) < .55 * h):
            continue
        rows = [a, b]
        for line in sorted(lines, key=lambda row: row.center[1]):
            if (abs(line.center[1] - rows[-1].center[1] - gap) < .45 * h
                    and abs(line.box[0] - a.box[0]) < .8 * h and .55 * h <= line.box[3] <= 1.55 * h
                    and line.conf >= .65 and re.search(r"\w", line.text)):
                rows.append(line)
        if (len(rows), sum(len(r.text) for r in rows)) > (len(best), sum(len(r.text) for r in best)):
            best = tuple(rows)
    return best


def _ink(strip):
    # Compare glyph shapes even when the active word changes colour.
    gray = strip.convert("L")
    background = max(range(256), key=gray.histogram().__getitem__)
    mask = gray.point([255 if abs(i - background) > 35 else 0 for i in range(256)])
    bounds = mask.getbbox()
    if bounds:
        # The OCR baseline is only approximate, even for identical lines.
        mask = ImageChops.offset(mask, 0, (mask.height - bounds[1] - bounds[3]) // 2)
    return mask


def _similar(a, b):
    if a.size != b.size:
        return False
    same = ImageChops.darker(a, b).histogram()[-1]
    return same > 0 and 2 * same >= .90 * (a.histogram()[-1] + b.histogram()[-1])


@dataclass
class Passage:
    size: tuple
    bands: tuple
    masks: tuple
    rows: tuple[str, ...]

    @classmethod
    def read(cls, png: bytes):
        """Read an entire visible panel before the clock starts."""
        with Image.open(io.BytesIO(png)) as image:
            lines = _layout(_read(image))
            if not lines:
                return None
            pitch = median(b.center[1] - a.center[1] for a, b in zip(lines, lines[1:], strict=False))
            radius = min(.49 * pitch, .84 * median(line.box[3] for line in lines))
            # Equal heights allow comparing an old line with its scrolled copy.
            starts = [round(line.center[1] - radius) for line in lines]
            bands = tuple((0, y, image.width, y + round(2 * radius)) for y in starts)
            return cls(image.size, bands, tuple(_ink(image.crop(r)) for r in bands),
                       tuple(printable(line.text) for line in lines))

    def advance(self, png: bytes, consumed: int) -> int:
        """Return the number of lines scrolled. Never enqueue a guessed continuation."""
        with Image.open(io.BytesIO(png)) as image:
            if image.size != self.size:
                raise ValueError("The passage moved or changed size.")
            masks = tuple(_ink(image.crop(r)) for r in self.bands)
            old = len(self.rows)
            if _similar(self.masks[old-1], masks[old-1]):
                return 0
            for n in range(1, min(consumed, old) + 1):
                if n < old and not _similar(self.masks[old-1], masks[old-1-n]):
                    continue
                # Some exercises page instead of scrolling. Accept an entirely
                # new panel only after the previous buffer has been exhausted.
                if n == old and any(_similar(a, b) for a in self.masks[:old] for b in masks):
                    return 0
                # Only the newly exposed strip goes to the recognizer.
                bands = self.bands[old-n:]
                top = bands[0][1]
                region = image.crop((0, top, image.width, self.bands[-1][3]))
                new_lines = _read(region)
                new = []
                for i, (_, y, _, end) in enumerate(bands):
                    hits = sorted((line for line in new_lines if y <= top + line.center[1] < end and line.conf >= .65),
                                  key=lambda line: line.box[0])
                    if not hits:
                        if any(m.getbbox() for m in masks[old-n+i:]):
                            return 0
                        break
                    new.append(printable(" ".join(line.text for line in hits)))
                if not new or (n == old and (len(new[0].split()) < 2 or new[0] in self.rows)):
                    return 0
                self.rows = self.rows[n:] + tuple(new)
                self.masks = masks
                return n
        return 0
