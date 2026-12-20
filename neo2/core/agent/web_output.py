"""Save explicitly requested plain rows to an already open empty text file."""
from __future__ import annotations

import fcntl
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from neo2.core import effects
from neo2.core.agent import handoff
from neo2.core.decide._objc import pooled
from neo2.core.security import policy
from neo2.core.tools.computer import ax, background, wait

_SAVE = re.compile(
    r"\b(?:put|write|copy|transfer)\s+.+?\s+(?:into|in|to)\s+(?:the\s+)?open\s+"
    r"(?P<app>[\w][\w .&'’()-]{0,50}?)\s+(?:document|file)\s+(?:(?:named|called|titled)\s+)?"
    r"[“\"]?(?P<name>[\w][\w .&'’()-]{0,90}?\.(?:txt|md))[”\"]?,?\s+(?:and |then )save(?: it)?[.!]?$", re.I)
_BLOCK = re.compile(r"\b(?:unless|except|instead|don['’]t|do not|not|never|without|if|email|submit|publish|send|"
                    r"upload|overwrite|replace|append|delete|remove|run|execute)\b|[\n;]", re.I)
_ERROR = "I couldn't verify one unchanged, empty, open text file in the requested application."


def parse(goal):
    return None if _BLOCK.search(goal) else _SAVE.search(goal)


@dataclass(frozen=True)
class OpenText:
    pid: int
    wid: int
    path: Path
    identity: tuple


def _identity(s):
    if (not stat.S_ISREG(s.st_mode) or s.st_size or s.st_nlink != 1 or s.st_uid != os.getuid()
            or s.st_mode & 0o111):
        raise ValueError(_ERROR)
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns


@pooled
def locate(goal):
    from AppKit import NSWorkspace

    spec = parse(goal)
    if not spec:
        raise ValueError(_ERROR)
    found = []
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        if app.activationPolicy() != 0 or not app.bundleURL():
            continue
        name = str(app.localizedName())
        if spec["app"].casefold() not in {name.casefold(), Path(str(app.bundleURL().path())).stem.casefold()}:
            continue
        target = background.bind(name, int(app.processIdentifier()))
        if not target:
            continue
        path = handoff._path(target)
        if (not path or path.name != spec["name"] or policy.is_secret(path)
                or policy.open_risk(str(path)) or path.is_symlink()):
            continue
        ref = target.ref
        title = str(ax._attr(ref, "AXTitle") or "")
        if (path.name not in title or re.search(r"●|•|\*|edited|unsaved", title, re.I)
                or ax._attr(ref, "AXEdited") or ax._attr(ref, "AXSheets")
                or ax._attr(ax._attr(ref, "AXCloseButton"), "AXEdited")):
            raise ValueError(_ERROR)
        found.append(OpenText(target.pid, target.wid, path, _identity(path.lstat())))
    if len(found) != 1:
        raise ValueError(_ERROR)
    return found[0]


def _write(dest, goal, text, cancel):
    if (not text.strip() or len(text) > 3000 or re.search(r"[\x00-\x09\x0b-\x1f<>\x60]|://", text)
            or any(s.lstrip().startswith(("=", "+", "-", "@", "!", "[")) for s in text.splitlines())):
        raise ValueError("The rows didn't pass the plain-text check.")
    data = (text.rstrip() + "\n").encode()
    effects.guard("filesystem", "save verified rows into the requested empty text file")
    fd = os.open(dest.path, os.O_RDWR | os.O_NOFOLLOW | os.O_APPEND | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if locate(goal) != dest or _identity(os.fstat(fd)) != dest.identity or cancel.is_set():
            raise ValueError(_ERROR)
        size = os.write(fd, data)
        os.fsync(fd)
        if (size != len(data) or os.pread(fd, len(data) + 1, 0) != data
                or not os.path.samestat(os.fstat(fd), dest.path.lstat())):
            raise ValueError("I couldn't verify the saved text.")
        return f"Saved {dest.path.name}.\n{text}"
    finally:
        os.close(fd)


async def save(dest, goal, text):
    return await wait.in_thread(_write, dest, goal, text)
