"""Mutants as patches against an area's ``clean.py``.

A mutant is stored as ``mutants/<name>.patch``: a unified diff from
``clean.py`` to the mutant file, whose first added line is
``# MUTANT: <one-line description>``. The full file is built when needed.

Usage::

    python bench/hunt/mutants.py unpack AREA [OUT_DIR]   # write the full .py files (default: AREA/mutants)
    python bench/hunt/mutants.py pack AREA               # turn mutants/*.py into .patch files, removing the .py

``pack`` checks that each patch gives its file back byte for byte.
"""

from __future__ import annotations

import argparse
import difflib
import re
from pathlib import Path

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
NO_NEWLINE = "\\ No newline at end of file"


def make_patch(clean: str, mutant: str) -> str:
    """The unified diff that turns `clean` into `mutant`."""
    out: list[str] = []
    for line in difflib.unified_diff(
        clean.splitlines(keepends=True), mutant.splitlines(keepends=True), "a/clean.py", "b/clean.py"
    ):
        if line.endswith("\n"):
            out.append(line)
        else:
            out.append(line + "\n" + NO_NEWLINE + "\n")
    return "".join(out)


def apply_patch(clean: str, patch: str) -> str:
    """`clean` with `patch` applied. The patch must fit exactly: no fuzz."""
    src = clean.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    lines = patch.split("\n")
    i = 0
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    while i < len(lines):
        head = HUNK.match(lines[i])
        if head is None:
            if lines[i] == "" and i == len(lines) - 1:
                break
            raise ValueError(f"not a hunk header: {lines[i]!r}")
        start = int(head[1]) - (0 if head[2] == "0" else 1)
        out.extend(src[pos:start])
        pos = start
        i += 1
        while i < len(lines) and not lines[i].startswith("@@") and not (lines[i] == "" and i == len(lines) - 1):
            tag, text = lines[i][:1], lines[i][1:] + "\n"
            if i + 1 < len(lines) and lines[i + 1] == NO_NEWLINE:
                text = text[:-1]
                i += 1
            if tag in " -":
                if pos >= len(src) or src[pos] != text:
                    raise ValueError(f"patch does not fit clean.py at line {pos + 1}")
                pos += 1
            if tag in " +":
                out.append(text)
            i += 1
    out.extend(src[pos:])
    return "".join(out)


def description(patch: str) -> str:
    """The text after ``# MUTANT:`` on the patch's first added line."""
    for line in patch.splitlines():
        if line.startswith("+# MUTANT:"):
            return line.removeprefix("+# MUTANT:").strip()
    return ""


def unpack(area: Path, out: Path) -> list[Path]:
    """Write every mutant of `area` in full under `out`; files already right are left alone."""
    clean = (area / "clean.py").read_text()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for patch in sorted((area / "mutants").glob("*.patch")):
        target = out / (patch.stem + ".py")
        text = apply_patch(clean, patch.read_text())
        if not target.exists() or target.read_text() != text:
            target.write_text(text)
        written.append(target)
    return written


def pack(area: Path) -> int:
    clean = (area / "clean.py").read_text()
    count = 0
    for full in sorted((area / "mutants").glob("*.py")):
        text = full.read_text()
        patch = make_patch(clean, text)
        if apply_patch(clean, patch) != text:
            raise RuntimeError(f"{full}: the patch does not give the file back")
        full.with_suffix(".patch").write_text(patch)
        full.unlink()
        count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("pack", "unpack"))
    ap.add_argument("area", type=Path)
    ap.add_argument("out", nargs="?", type=Path)
    a = ap.parse_args()
    if a.command == "pack":
        print(f"{a.area}: packed {pack(a.area)} mutants")
    else:
        print(f"{a.area}: wrote {len(unpack(a.area, a.out or a.area / 'mutants'))} files")


if __name__ == "__main__":
    main()
