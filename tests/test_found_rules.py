"""numty's hand-written shape rules against rules found by calling NumPy.

shaperules 0.8's `find_rule` calls a function on arrays of zeros at many
small sizes and fits each axis of the result with a formula over the
operands' sizes (`a0`, `a1` for the first operand, `b0` for the second),
then holds the formula to sizes the fit never saw. It also lists two
sizes the function needs equal (`same`). A found rule is evidence on
the sizes tried, not a proof, so it checks numty here and does not
replace numty's rules.

For each case one fixture is written: a call with the sizes `same`
pairs sharing one name, whose revealed shape must be the found formula,
and a call with every size its own name, which numty must report
exactly when `same` is not empty.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shaperules as sr
from shaperules import functions as found

from tests.test_static import run_mypy

# (function, operand ranks, settings, operand dtypes)
CASES: list[tuple[str, tuple[int, ...], dict[str, Any], tuple[str, ...]]] = [
    ("kron", (2, 2), {}, ()),
    ("kron", (1, 2), {}, ()),
    ("kron", (3, 1), {}, ()),
    ("outer", (1, 1), {}, ()),
    ("matmul", (2, 2), {}, ()),
    ("convolve", (1, 1), {}, ()),
    ("correlate", (1, 1), {"mode": "full"}, ()),
    ("append", (2, 2), {"axis": 0}, ()),
    ("append", (2, 2), {"axis": 1}, ()),
    ("meshgrid", (1, 1), {}, ()),
    ("meshgrid", (1, 1), {"indexing": "ij"}, ()),
    ("take", (2, 1), {"axis": 0}, ("float64", "int64")),
    ("tile", (2,), {"reps": (2, 3)}, ()),
    ("repeat", (2,), {"repeats": 3, "axis": 0}, ()),
    ("pad", (2,), {"pad_width": ((1, 2), (3, 4))}, ()),
]

_ARRAY = {"float64": "F64", "int64": "I64"}


def _found(name: str, ranks: tuple[int, ...], settings: dict[str, Any], dtypes: tuple[str, ...]) -> sr.FoundRule:
    return found.find_rule(getattr(np, name), ranks, settings=settings, dtypes=dtypes or None)


def _sizes(ranks: tuple[int, ...]) -> list[list[str]]:
    return [[f"{'ab'[k]}{i}" for i in range(rank)] for k, rank in enumerate(ranks)]


def _fixture(cases: list[tuple[str, tuple[int, ...], dict[str, Any], tuple[str, ...], sr.FoundRule]]) -> str:
    names = sorted({size.upper() for _, ranks, *_ in cases for shape in _sizes(ranks) for size in shape})
    lines = [
        "from typing import TypeVar",
        "",
        "import numpy as np",
        "",
        "from numty import F64, I64",
        "",
        *(f'{n} = TypeVar("{n}", bound=int)' for n in names),
        "",
    ]
    for index, (name, ranks, settings, dtypes, rule) in enumerate(cases):
        alias = {b: a for b, a, _ in rule.same}
        for agree in (True, False):
            params = []
            for k, shape in enumerate(_sizes(ranks)):
                dims = [(alias.get(s, s) if agree else s).upper() for s in shape]
                array = _ARRAY[dtypes[k]] if dtypes else "F64"
                params.append(f"{'ab'[k]}: {array}[{', '.join(dims)}]")
            keywords = [f"{key}={value!r}" for key, value in settings.items()]
            args = ", ".join(["ab"[k] for k in range(len(ranks))] + keywords)
            call = f"np.{name}({args})"
            lines += [
                "",
                f"def case_{index}_{'agree' if agree else 'apart'}({', '.join(params)}) -> None:",
                f"    reveal_type({call})" if agree else f"    {call}",
            ]
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def checked(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[Any], str, list[str]]:
    cases = [(*case, _found(*case)) for case in CASES]
    path: Path = tmp_path_factory.mktemp("found") / "found_rules.py"
    text = _fixture(cases)
    path.write_text(text)
    result = run_mypy(path)
    return cases, result.stdout, text.splitlines()


def _line(source: list[str], function: str) -> int:
    return source.index(next(line for line in source if line.startswith(f"def {function}("))) + 2


def _revealed_shapes(stdout: str, line: int) -> list[tuple[object, ...]]:
    note = next(text for text in stdout.splitlines() if f":{line}: note: Revealed type is" in text)
    shapes = re.findall(r"ndarray\[tuple\[([^\]]*)\]", note)
    return [tuple(sr.parse(dim.strip()) for dim in dims.split(",")) for dims in shapes]


@pytest.mark.parametrize("index", range(len(CASES)), ids=[f"{c[0]}-{c[1]}-{c[2]}" for c in CASES])
def test_numty_gives_the_found_shape(checked: tuple[list[Any], str, list[str]], index: int) -> None:
    cases, stdout, source = checked
    name, ranks, settings, dtypes, rule = cases[index]
    alias = {b: a for b, a, _ in rule.same}

    def expected(formula: str) -> object:
        return sr.parse(re.sub(r"[ab]\d+", lambda m: alias.get(m[0], m[0]).upper(), formula))

    want = [tuple(expected(f) for f in shape) for shape in rule.results]
    got = _revealed_shapes(stdout, _line(source, f"case_{index}_agree"))
    assert got == want, (rule, stdout)


@pytest.mark.parametrize("index", range(len(CASES)), ids=[f"{c[0]}-{c[1]}-{c[2]}" for c in CASES])
def test_numty_reports_sizes_the_function_needs_equal(checked: tuple[list[Any], str, list[str]], index: int) -> None:
    cases, stdout, source = checked
    rule = cases[index][-1]
    line = _line(source, f"case_{index}_apart")
    reported = any(f":{line}: error:" in text for text in stdout.splitlines())
    assert reported == bool(rule.same), (rule, stdout)
