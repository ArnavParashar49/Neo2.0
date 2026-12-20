"""Create one independently checked sibling copy of a named window's saved document."""

from __future__ import annotations

import io
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path

from neo2.core import effects
from neo2.core.agent import file_actions, grounding, media_actions, performance, window_commands
from neo2.core.agent.file_actions import Refuse, _require
from neo2.core.agent.loop import AgentResult
from neo2.core.agent.registry import USERS_WORDS, RegisteredTool
from neo2.core.decide._objc import pooled
from neo2.core.events import bus
from neo2.core.security import policy
from neo2.core.tools.computer import background, gates, wait

_DOC = r"(?:(?:the|this|my) )?(?:(?:open|current|original|active) )?"
_PDF = _DOC + r"pdf(?: document| file)?"
_IMAGE = _DOC + r"(?:image|photo|photograph|picture|jpeg|jpg|png)"
_SAVE = re.compile(
    r"(?P<operation>.+?)(?:(?:,? (?:and then |then |and )?|\. )(?:save|export) "
    r"(?:(?:a |an |the )?(?:new |edited |cropped |rotated |resized |resulting )?"
    r"(?:(?P<format>png|jpe?g|pdf) )?(?:copy|file|result|selection|pages|image|it|them|this|pdf) )?| )"
    r"(?:as|named|called) (?P<name>[\w][\w &()'’-]{0,94}\.(?:png|jpe?g|pdf))"
    r"(?: (?:in (?:the )?same (?:folder|directory)|(?:beside|next to) (?:the )?(?:original|source)(?: file)?))?"
    r"(?:[,.]? (?:and )?(?:keep|leave|preserve) (?:the )?(?:original|source)"
    r"(?: (?:image|file|photo|pdf|document))?(?: unchanged| intact| untouched| as is)?)?", re.I)
_PICK = re.compile(rf"(?:extract|select|copy|keep|export|save) (?:only )?(?:the )?pages? (.+?)"
                   rf"(?: (?:from|of|in) {_PDF})?(?: in (?:that|this) order)?")
_ORDER = re.compile(rf"(?:reorder|rearrange) (?:{_PDF} pages|(?:the )?pages (?:of|in) {_PDF}|{_PDF})"
                    r" (?:to|as|in)(?: the)?(?: following)?(?: order)?(?: of)?:? (?:pages? )?(.+)")
_SIZE = r"(?P<w>\d{1,5})\s*(?:px|pixels?)?\s*(?:by|×|x)\s*(?P<h>\d{1,5})(?:\s*(?:pixels?|px))?"
_CROP = re.compile(
    r"(?:(?P<lead>cent(?:er|re))[- ])?crop(?: it)? to (?:a )?"
    r"(?:(?P<anchor>centered|centred|center|centre|top[- ]left|top[- ]right|bottom[- ]left|bottom[- ]right) )?"
    rf"(?:(?P<square>square)|{_SIZE})(?: (?:rectangle|crop|region))?"
    r"(?: (?P<trail>centered|centred|from the cent(?:er|re)))?")
_TURN = re.compile(r"(?:turn|rotate)(?: it)?(?: by)?(?: (?P<n>90|180|270)(?: ?degrees?|°)?)?"
                   r"(?: (?:to the )?(?P<direction>clockwise|counter[ -]?clockwise|anticlockwise|left|right))?")
_DIM = re.compile(r"(?:resize|scale)(?: it)?(?: proportionally)? to (?P<n>\d{1,5})\s*(?:pixels?|px)"
                  r" (?:in )?(?P<side>wide|width|height|high|tall)(?: proportionally)?")
_EXACT = re.compile(rf"(?:resize|scale)(?: it)? to {_SIZE}")
_MAX_PAGES = 256


@dataclass(frozen=True)
class Export:
    name: str
    pages: tuple = ()
    reorder: bool = False
    edits: tuple = ()


def matches(goal):
    text = goal.strip().lower()
    if re.match(r"^(?:extract|select|copy|keep|export|save|reorder|rearrange) ", text):
        return bool(re.search(r"\b(?:pages?|reorder|rearrange)\b", text) and re.search(r"\bpdf\b", text))
    return bool(re.match(r"^(?:cent(?:er|re)[ -]crop|crop|rotate|turn|resize|scale) ", text)
                and re.search(rf"\b{_IMAGE}\b", text)
                and re.search(r"\b(?:crop|rotate|turn)\b", text))


def _page_list(text):
    pages = []
    for token in re.split(r"\s*,\s*(?:and )?| and ", text):
        if m := re.fullmatch(r"(\d{1,5})\s*(?:-|–|to|through)\s*(\d{1,5})", token):
            start, end = int(m[1]), int(m[2])
            if not 1 <= start <= end < start + _MAX_PAGES:
                return ()
            pages.extend(range(start, end + 1))
        elif re.fullmatch(r"\d{1,5}|[a-z]+", token) and (n := file_actions._index(token)):
            pages.append(n)
        else:
            return ()
        if len(pages) > _MAX_PAGES:
            return ()
    return tuple(pages) if len(set(pages)) == len(pages) else ()


def _edit(step):
    if m := _CROP.fullmatch(step):
        if sum(bool(m[k]) for k in ("lead", "anchor", "trail")) != 1:
            return None
        anchor = (m["anchor"] or "center").replace("-", " ")
        if m["square"]:
            return ("crop", anchor, None, None)
        if min(int(m["w"]), int(m["h"])) > 0:
            return ("crop", anchor, int(m["w"]), int(m["h"]))
    if (m := _TURN.fullmatch(step)) and (m["direction"] or m["n"] == "180"):
        degrees = int(m["n"] or 90)
        return ("rotate", degrees if m["direction"] in {"right", "clockwise"} else -degrees)
    if (m := _DIM.fullmatch(step)) and int(m["n"]):
        n = int(m["n"])
        return ("resize", n, None) if m["side"] in {"wide", "width"} else ("resize", None, n)
    if (m := _EXACT.fullmatch(step)) and min(int(m["w"]), int(m["h"])):
        return ("resize", int(m["w"]), int(m["h"]))
    return None


def _parse(goal):
    if len(goal) > 500 or any(ord(c) < 32 for c in goal):
        return None
    save = _SAVE.fullmatch(goal.strip().rstrip(".!"))
    if not save:
        return None
    name, operation = save["name"], save["operation"].lower()
    fmt = Path(name).suffix.lower()[1:].replace("jpeg", "jpg")
    if save["format"] and save["format"].lower().replace("jpeg", "jpg") != fmt:
        return None
    if fmt == "pdf":
        reorder = _ORDER.fullmatch(operation)
        if (m := reorder or _PICK.fullmatch(operation)) and (pages := _page_list(m[1])):
            return Export(name, pages=pages, reorder=bool(reorder))
        return None
    steps = re.split(r",\s*(?:and then |then |and )?| (?:and then|and|then) ", operation)
    if len(steps) > 6 or not re.search(rf"\b{_IMAGE}\b", steps[0]):
        return None
    steps[0] = re.sub(rf"\b{_IMAGE}\b", "it", steps[0], count=1)
    edits = tuple(_edit(step) for step in steps)
    return Export(name, edits=edits) if all(edits) else None


def _page_signature(doc, index):
    """Compare rendered content and geometry using an independent PDF engine."""
    import Quartz as q

    page = q.CGPDFDocumentGetPage(doc, index)
    _require(page)
    rect = ((0, 0), (192, 192))
    pixels = bytearray(192 * 192 * 4)
    ctx = q.CGBitmapContextCreate(pixels, 192, 192, 8, 192 * 4, q.CGColorSpaceCreateDeviceRGB(),
                                  q.kCGImageAlphaPremultipliedLast)
    q.CGContextConcatCTM(ctx, q.CGPDFPageGetDrawingTransform(page, q.kCGPDFCropBox, rect, 0, True))
    q.CGContextDrawPDFPage(ctx, page)
    return (q.CGPDFPageGetBoxRect(page, q.kCGPDFMediaBox), q.CGPDFPageGetBoxRect(page, q.kCGPDFCropBox),
            q.CGPDFPageGetRotationAngle(page), pixels)


def _pdf(data, op, cancel):
    import Quartz as q
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(io.BytesIO(data), strict=True)
    _require(not reader.is_encrypted and b"/ByteRange" not in data and
             not any(k in reader.root_object for k in ("/AcroForm", "/Perms", "/AA")),
             "I can't export a protected or interactive PDF.")
    count = len(reader.pages)
    pages = [count if n == "last" else n for n in op.pages]
    _require(len(pages) == len(set(pages)) and all(1 <= n <= count for n in pages)
             and (not op.reorder or len(pages) == count), "The page list doesn't match the open PDF.")
    writer = PdfWriter()
    for n in pages:
        _require(not cancel.is_set())
        page = reader.pages[n - 1]
        _require(not page.get("/Annots") and "/AA" not in page,
                 "I can't guarantee a separate copy of pages with interactive annotations.")
        writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    saved = buf.getvalue()
    _require(len(saved) <= file_actions._MAX_BYTES)
    original = q.CGPDFDocumentCreateWithProvider(q.CGDataProviderCreateWithCFData(data))
    copy = q.CGPDFDocumentCreateWithProvider(q.CGDataProviderCreateWithCFData(saved))
    _require(original and copy and q.CGPDFDocumentGetNumberOfPages(original) == count
             and q.CGPDFDocumentGetNumberOfPages(copy) == len(pages))
    for i, n in enumerate(pages, 1):
        _require(not cancel.is_set() and _page_signature(original, n) == _page_signature(copy, i),
                 "The exported page order or content couldn't be verified.")
    return saved, "1 page" if len(pages) == 1 else f"{len(pages)} pages"


def _transform(image, edit):
    from PIL import Image

    w, h = image.size
    if edit[0] == "rotate":
        return image.rotate(-edit[1], expand=True)
    if edit[0] == "crop":
        _, anchor, width, height = edit
        width, height = width or min(w, h), height or min(w, h)
        _require(width <= w and height <= h, "The crop extends beyond the image.")
        x = 0 if "left" in anchor else w - width if "right" in anchor else (w - width) // 2
        y = 0 if "top" in anchor else h - height if "bottom" in anchor else (h - height) // 2
        return image.crop((x, y, x + width, y + height))
    _, width, height = edit
    width, height = width or round(w * height / h), height or round(h * width / w)
    _require(min(width, height) >= 1 and max(width, height) <= 16384 and width * height <= media_actions._PIXELS,
             "Those dimensions are outside the supported range.")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _image(data, path, op, cancel):
    from PIL import Image, ImageChops, ImageOps, ImageStat

    fmt = media_actions._IMAGE[Path(op.name).suffix.lower()]
    with Image.open(io.BytesIO(data), formats=[media_actions._IMAGE[path.suffix.lower()]]) as src:
        _require(src.width * src.height <= media_actions._PIXELS and getattr(src, "n_frames", 1) == 1
                 and src.mode in {"RGB", "RGBA", "L", "LA", "P"}, "I need a single supported still image.")
        alpha = "A" in src.mode or "transparency" in src.info
        _require(not alpha or fmt == "PNG", "Please use PNG to preserve transparency.")
        result = ImageOps.exif_transpose(src).convert("RGBA" if alpha else "RGB")
    for edit in op.edits:
        _require(not cancel.is_set())
        result = _transform(result, edit)
    result.info.clear()
    buf = io.BytesIO()
    result.save(buf, format=fmt, quality=95, subsampling=0)
    saved = buf.getvalue()
    with Image.open(io.BytesIO(saved), formats=[fmt]) as check:
        check.load()
        _require(check.size == result.size and check.mode == result.mode)
        difference = ImageChops.difference(result, check)
        _require(max(ImageStat.Stat(difference).mean) <= (0 if fmt == "PNG" else 12))
    return saved, f"{result.width} × {result.height} pixels"


@pooled
def _operate(bound, op, *, cancel):
    def document():
        _require(not cancel.is_set() and not gates._needs_input())
        return (file_actions._document(bound) if op.pages else
                media_actions._document_for_formats(bound, media_actions._IMAGE))

    try:
        path = document()
        _require(path.is_absolute() and ".." not in path.parts)
        identity = file_actions._source(path)
        folder, destination = path.parent.lstat(), path.with_name(op.name)
        _require(stat.S_ISDIR(folder.st_mode) and not policy.write_risk(destination)
                 and not destination.is_symlink() and not destination.exists(),
                 "Please choose a new filename beside the original.")
        effects.guard("filesystem", "create a verified sibling document copy")
        data = file_actions._read(path, identity)
        saved, details = _pdf(data, op, cancel) if op.pages else _image(data, path, op, cancel)
        _require(0 < len(saved) <= file_actions._MAX_BYTES, "The exported copy is too large.")

        def unchanged():
            return document() == path and file_actions._source(path) == identity

        file_actions._publish(destination, folder, saved, cancel, unchanged)
        return f"Saved and verified {op.name} ({details}) beside the unchanged original."
    except Refuse as exc:
        return f"Error: {exc}"
    except Exception:
        return "Error: I couldn't verify this export. I stopped without retrying."


async def perform(goal, ctx, source, job, bound):
    if not matches(goal):
        return None
    op = _parse(goal)
    if not op:
        return window_commands._pause("Please specify the page order or image edits and a new filename.")
    words = ctx.get(USERS_WORDS)
    named = grounding.named(words) if words else None
    if (not bound or background.current() is not bound or ctx.tainted() or not words or words != ctx.user_text
            or not named or _parse(named.goal) != op or named.app.casefold() != bound.app.casefold()
            or "read_file" not in source or "write_file" not in source):
        return window_commands._pause("I need a direct request for one open document with local file access.")

    async def run(_args, _context):
        return await wait.in_thread(_operate, bound, op)

    name = "export_pdf_pages" if op.pages else "export_image_copy"
    local = source.subset([])
    local.register(RegisteredTool(name, "Create a verified document copy.", {}, run, risk="reversible"))
    await bus().tool_start(name, {}, job=job)
    with performance.span("input"):
        out = await local.invoke(name, {}, replace(ctx, origin="user"))
    await bus().tool_end(name, out.ok, out.text, job=job)
    return AgentResult(out.text) if out.ok and not out.halt else window_commands._pause(out.text)
