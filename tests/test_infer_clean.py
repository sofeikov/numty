"""What numty_infer writes for code that runs is accepted by numty, and a wrong call of it is still reported.

Each case is a function, its right calls, the annotations it gets, and one
wrong call. The right calls and the wrong one also run in the real library.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import pytest

from numty_infer import infer_repo
from tests.test_static import run_mypy


class Case(NamedTuple):
    code: str  # the function `f`, or the module class `F`
    calls: tuple[str, ...]
    signature: str
    wrong: str | None = None


def _ones(*shapes: tuple[int, ...]) -> str:
    return f"f({', '.join(f'np.ones({shape})' for shape in shapes)})"


_NUMPY = {
    # An operand of a join is a result whose shape is not known, since one of its sizes is `int`.
    "join_of_a_result": Case(
        "def f(x, mu):\n    return np.concatenate([x, x - mu], axis=1)",
        (_ones((4, 3), (1, 3)),),
        'x: F64["n m"], mu: F64["int m"]) -> F64["int int"]',
        _ones((4, 3), (4, 1, 3)),
    ),
    "stack_of_a_result": Case(
        "def f(x, s):\n    return np.vstack((x, x * s))",
        (_ones((5, 2), (5, 1)), _ones((7, 3), (7, 1))),
        'x: F64["n m"], s: F64["n int"]) -> F64["int int"]',
        _ones((5, 2), (5, 1, 1)),
    ),
    # An array of size 1 against a computed size.
    "gate": Case(
        "def f(a, b, w):\n    return w * np.concatenate([a, b], axis=1)",
        (_ones((5, 2), (5, 4), (5, 1)), _ones((7, 3), (7, 1), (7, 1))),
        'a: F64["n m"], b: F64["n k"], w: F64["n int"])',
        _ones((5, 2), (4, 4), (5, 1)),
    ),
    "weights": Case(
        "def f(a, b, w):\n    return w * np.concatenate([a, b], axis=1)",
        (_ones((5, 2), (5, 4), (5, 6)),),
        'a: F64["n m"], b: F64["n k"], w: F64["n m+k"]) -> F64["n m+k"]',
        _ones((5, 2), (5, 4), (5, 5)),
    ),
    "column": Case(
        "def f(b, x):\n    return b + x.reshape(-1, 1)",
        (_ones((1, 4), (2, 3)),),
        'b: F64["int n"], x: F64["m k"])',
    ),
    "joined_with_its_factor": Case(
        "def f(x, bias):\n    full = np.concatenate([x, bias], axis=1)\n    return full * bias",
        (_ones((5, 4), (5, 1)),),
        'x: F64["n m"], bias: F64["n 1"]) -> F64["n m+1"]',
        _ones((5, 4), (5, 2)),
    ),
    # Two calls that repeat the other array, and two calls that repeat none.
    "both_ways": Case(
        "def f(a, b):\n    return a * b",
        (_ones((6, 2), (6, 1)), _ones((6, 1), (6, 2))),
        'a: F64["n int"], b: F64["n int"])',
        _ones((6, 2), (5,)),
    ),
    "equal_sizes": Case(
        "def f(a, b):\n    return a * b",
        (_ones((6, 2), (6, 2)), _ones((6, 1), (6, 1))),
        'a: F64["n m"], b: F64["n m"]) -> F64["n m"]',
        _ones((6, 2), (6, 3)),
    ),
    # `a-1 == 1 or b-1 == 1 or a-1 == b-1`
    "trapezoids": Case(
        "def f(y, x):\n    return 0.5 * (y[1:] + y[:-1]) * np.diff(x)",
        (_ones((5,), (5,)),),
        'y: F64[n], x: F64[n]) -> F64["n-1"]',
        _ones((5,), (4,)),
    ),
    "area": Case(
        "def f(x, y):\n    dx = x[1:] - x[:-1]\n    mid = (y[1:] + y[:-1]) / 2\n    return (mid * dx).sum()",
        (_ones((6,), (6,)), _ones((9,), (9,))),
        "x: F64[n], y: F64[n])",
        _ones((6,), (7,)),
    ),
    "two_offsets": Case(
        "def f(x, y):\n    return x[1:] * y[2:]",
        (_ones((5,), (6,)),),
        'x: F64[n], y: F64["n+1"]) -> F64["n-1"]',
        _ones((5,), (5,)),
    ),
    "two_offsets_with_one_item": Case(
        "def f(x, y):\n    return x[1:] * y[2:]",
        (_ones((2,), (6,)), _ones((5,), (6,))),
        "x: F64[int], y: F64[n])",
        "f(np.ones((2, 2)), np.ones(6))",
    ),
}

_TORCH = {
    "stack_of_a_result": Case(
        "def f(x, mu):\n    return torch.stack([x, x - mu])",
        ("f(torch.ones(4, 2), torch.ones(1, 2))",),
        'x: F32["n m"], mu: F32["int m"]) -> F32["int int int"]',
        "f(torch.ones(4, 2), torch.ones(4, 1, 2))",
    ),
    **{
        f"conv_{given}".replace(", ", "_"): Case(
            f"class F(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
            f"        self.conv = nn.Conv{dims}d(4, 6, 3, padding=1)\n\n"
            "    def forward(self, x):\n        return self.conv(x)\n\nf = F()",
            (f"f(torch.ones({given}))",),
            f'self, x: F32["{taken}"]) -> F32["{taken.replace("4", "6")}"]',
            f"f(torch.ones({given.replace('4', '5')}))",
        )
        for dims, given, taken in [
            (1, "4, 9", "4 n"), (1, "2, 4, 9", "n 4 m"), (2, "4, 9, 11", "4 n m"), (2, "2, 4, 9, 11", "n 4 m k"),
        ]
    },
}


def _check(cases: dict[str, Case], header: str, tmp_path: Path) -> None:
    """Infer all functions in one run, one file each: a failure in one of them must not stop the others."""
    for name, case in cases.items():
        calls = "\n".join(case.calls)
        (tmp_path / f"{name}.py").write_text(f"{header}\n\n{case.code}\n\n{calls}\n")
        exec(f"{header}\n{case.code}\n{calls}", {"__name__": name})
        if case.wrong is not None:
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                exec(f"{header}\n{case.code}\n{case.wrong}", {"__name__": name})
    result = infer_repo([tmp_path], verify=True)
    found = {path.stem: res.source_out for path, res in result.files.items()}
    signatures = {name: "\n".join(re.findall(r"def (?:f|forward)\((.*):$", text, re.M)) for name, text in found.items()}
    assert signatures == {name: case.signature for name, case in cases.items()}
    assert result.verified is True, "\n".join(diag.raw for diag in result.verify_diagnostics)

    for name, case in cases.items():
        if case.wrong is not None:
            (tmp_path / f"{name}.py").write_text(f"{found[name]}\n{case.wrong}  # wrong\n")
    out = run_mypy(*(tmp_path / f"{name}.py" for name in cases), flags=("--allow-redefinition",)).stdout
    for name, case in cases.items():
        wrong = found[name].count("\n") + 2
        lines = {int(line) for line in re.findall(rf"{name}\.py:(\d+): error", out)}
        assert lines == (set() if case.wrong is None else {wrong}), out


def test_numpy(tmp_path: Path) -> None:
    _check(_NUMPY, "import numpy as np", tmp_path)


def test_torch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _check(_TORCH, "import torch\nfrom torch import nn", tmp_path)
