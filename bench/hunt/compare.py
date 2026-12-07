"""Diff two ``score.py`` outputs per mutant.

Usage::

    python bench/hunt/compare.py BASE.txt HEAD.txt

Each file is what ``score.py`` printed, for any number of areas, in any
order. An area is named by its path after ``bench/hunt/``, so runs from
two checkouts line up. For each area where something changed it prints
the summary line of both runs (``-`` base, ``+`` head, or ``=`` when the
summary is the same), then each mutant whose flag changed: ``[D]`` caught
in default mode, ``[N]`` caught only with ``numty-names``, ``[-]`` not
caught. The runtime class (``crash``, ``silent``, ...) is compared too
when both runs have it. Areas and mutants found in one run only are
listed. It ends with totals for both runs. Only the standard library is
used, so it runs without numty installed.
"""

from __future__ import annotations

import argparse
import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER = re.compile(
    r"^(?P<area>\S.*?): (?P<summary>clean errors (?P<clean>\{.*?\}); real bugs (?P<real>\d+)/(?P<mutants>\d+) mutants; "
    r"caught default (?P<default>\d+), \+names (?P<names>\d+); silent \d+ \(caught \d+\))$"
)
MUTANT = re.compile(r"^  \[(?P<flag>[DN-])\] (?P<runtime>\S+)\s+(?P<file>\S+\.(?:patch|py)): (?P<desc>.*)$")


@dataclass
class Area:
    summary: str
    clean: dict[str, int]
    real: int
    mutants: int
    default: int
    names: int
    flags: dict[str, tuple[str, str, str]] = field(default_factory=dict)  # file -> (flag, runtime, desc)


def area_key(printed: str) -> str:
    return printed.rstrip("/").rsplit("bench/hunt/", 1)[-1]


def parse(path: Path) -> dict[str, Area]:
    areas: dict[str, Area] = {}
    current: Area | None = None
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if h := HEADER.match(line):
            current = Area(h["summary"], ast.literal_eval(h["clean"]), int(h["real"]), int(h["mutants"]),
                           int(h["default"]), int(h["names"]))
            areas[area_key(h["area"])] = current
        elif m := MUTANT.match(line):
            if current is None:
                raise SystemExit(f"{path}:{n}: mutant line before any area line")
            current.flags[m["file"]] = (m["flag"], m["runtime"], m["desc"])
        elif line.strip():
            raise SystemExit(f"{path}:{n}: not a score.py line: {line!r}")
    return areas


def cell(rec: tuple[str, str, str] | None, with_runtime: bool) -> str:
    if rec is None:
        return "(absent)"
    return f"[{rec[0]}] {rec[1]:7}" if with_runtime else f"[{rec[0]}]"


def compare(base: dict[str, Area], head: dict[str, Area]) -> list[str]:
    out: list[str] = []
    changed = 0
    for key in [*base, *(k for k in head if k not in base)]:
        a, b = base.get(key), head.get(key)
        if a is None or b is None:
            out.append(f"{key}: only in {'head' if a is None else 'base'}")
            continue
        lines = []
        for file in [*a.flags, *(f for f in b.flags if f not in a.flags)]:
            x, y = a.flags.get(file), b.flags.get(file)
            with_runtime = x is not None and y is not None and "?" not in (x[1], y[1])
            if x is not None and y is not None and x[0] == y[0] and (not with_runtime or x[1] == y[1]):
                continue
            desc = (y or x or ("", "", ""))[2]
            lines.append(f"  {cell(x, with_runtime)} -> {cell(y, with_runtime)} {file}: {desc}")
        if a.summary == b.summary and not lines:
            continue
        changed += len(lines)
        out.append(key)
        if a.summary == b.summary:
            out.append(f"  = {a.summary}")
        else:
            out += [f"  - {a.summary}", f"  + {b.summary}"]
        out += lines
    if out:
        out.append("")
    for name, runs in (("base", base), ("head", head)):
        vals = runs.values()
        clean = {mode: sum(v.clean.get(mode, 0) for v in vals) for mode in ("default", "names")}
        out.append(f"{name}: {len(runs)} areas; clean errors {clean}; real bugs {sum(v.real for v in vals)}/"
                   f"{sum(v.mutants for v in vals)} mutants; caught default {sum(v.default for v in vals)}, "
                   f"+names {sum(v.names for v in vals)}")
    out.append(f"{changed} mutants changed")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", type=Path, help="score.py output of the reference run")
    ap.add_argument("head", type=Path, help="score.py output of the run to compare")
    a = ap.parse_args()
    print("\n".join(compare(parse(a.base), parse(a.head))))


if __name__ == "__main__":
    main()
