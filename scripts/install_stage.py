"""Swap a verified local build into place, undoing earlier renames on failure."""

import sys
from pathlib import Path


def install(stage: Path, app_stage: Path, runtime: Path, destination: Path) -> None:
    # Each source and destination pair must share a filesystem. User settings,
    # logs and models are outside these three directories.
    pairs = (
        (stage / ".venv", runtime / ".venv", "bin/python"),
        (stage / "ui", runtime / "ui", "index.html"),
        (app_stage / "NEO.app", destination, "Contents/MacOS/neo-ui"),
    )
    for source, _, marker in pairs:
        if not (source / marker).is_file():
            raise FileNotFoundError(source / marker)

    undo = []
    try:
        for source, target, _ in pairs:
            if target.exists() or target.is_symlink():
                backup = source.with_name(source.name + ".previous")
                target.rename(backup)
                undo.append((backup, target))
            source.rename(target)
            undo.append((target, source))
    except BaseException:
        for src, dst in reversed(undo):
            src.rename(dst)
        raise


if __name__ == "__main__":
    install(*map(Path, sys.argv[1:]))
