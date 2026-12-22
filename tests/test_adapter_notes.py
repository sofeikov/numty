"""The view pipeline under mypy's own shape errors (issue 597).

- `choose_adapter`: which pipeline is taken, and which are refused;
- the notes, pinned by line, and the code of every note put in place of
  the expression it is about: mypy is then clean and the code runs;
- the same for JAX, torch and MLX, when they are installed;
- a run from the cache prints what a cold run prints.
"""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import shaperules as sr

from numty_infer._adapters import choose_adapter, render
from tests.test_static import FIXTURES, ROOT, _errors_by_line, _run_fixture, run_mypy

SPANS = ("--show-column-numbers", "--show-error-end")
NOTE = re.compile(r":(\d+):(\d+):(\d+):(\d+): note: (.*) gives \(.*\), (?:the declared shape|the shape argument)")


def _code(source: str, target: str, library: str = "numpy") -> str | None:
    rules = sr if library == "numpy" else sr.library(library)
    adapter = choose_adapter(rules, sr.as_shape(tuple(source.split())), sr.as_shape(tuple(target.split())))
    if adapter is None:
        return None
    before = [sr.dim(size) for size in source.split()]
    return render("x", before, adapter.steps, library, lambda size: None, lambda size: sr.fmt_shape((size,))[1:-2]).code


@pytest.mark.parametrize(
    ("source", "target", "code"),
    [
        ("B T H*D", "B H T D", "x.reshape((B, T, H, D)).swapaxes(1, 2)"),
        ("B T H*D", "B*H T D", "x.reshape((B, T, H, D)).swapaxes(1, 2).reshape((B*H, T, D))"),
        ("B C H W", "B H W C", "x.transpose(0, 2, 3, 1)"),
        ("N", "N 1", "x[..., None]"),
        ("N", "1 N", "x[None]"),
        ("N M", "N 1 M", "x[:, None]"),
        ("1 N 1", "N", "x.squeeze((0, 2))"),
        ("N M", "N*M", "x.reshape((-1,))"),
        ("12", "3 4", "x.reshape((3, 4))"),
        ("768 1024", "1024 768", "x.swapaxes(0, 1)"),
        # The counts agree, and only a reshape that mixes the axes fits.
        ("2 6", "3 4", None),
        ("3 4", "2 6", None),
        ("N 2*M", "2*N M", None),
        # Two answers: which of the equal axes goes where.
        ("N N", "N N", None),
        ("N N M", "N M N", None),
        ("N N*M", "N*M N", None),
        # No answer.
        ("N M", "M K", None),
        ("N+1", "N", None),
        ("0 3", "3 0", None),
        ("*B N M", "*B M N", None),
    ],
)
def test_the_pipeline_that_is_no_guess(source: str, target: str, code: str | None) -> None:
    assert _code(source, target) == code


def test_torch_spelling() -> None:
    assert _code("B T H*D", "B H T D", "torch") == "x.reshape((B, T, H, D)).transpose(1, 2)"
    assert _code("B C H W", "B H W C", "torch") == "x.permute(0, 2, 3, 1)"
    assert _code("N", "N 1", "torch") == "x.unsqueeze(1)"


def test_values_go_where_the_names_say() -> None:
    # Heads: value (b, t, h*D + d) becomes (b, h, t, d).
    x = np.arange(2 * 5 * 12).reshape(2, 5, 12)
    split = x.reshape((2, 5, 3, 4)).swapaxes(1, 2)
    assert all(
        split[b, h, t, d] == x[b, t, h * 4 + d] for b in range(2) for h in range(3) for t in range(5) for d in range(4)
    )
    assert np.array_equal(split.swapaxes(1, 2).reshape((2, 5, -1)), x)


def _notes(stdout: str) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for line in stdout.splitlines():
        if " gives (" in line and ": note:" in line:
            out.setdefault(int(line.split(":")[1]), []).append(line.split(": note: ")[1])
    return out


def test_notes_under_mypy_errors() -> None:
    result = run_mypy(FIXTURES / "bad_adapter_notes.py")
    assert _notes(result.stdout) == {
        18: [
            "x.reshape((x.shape[0], x.shape[1], q.shape[0], q.shape[1])).swapaxes(1, 2) gives (B, H, T, D), "
            "the declared shape"
        ],
        23: [
            "y.swapaxes(1, 2).reshape((y.shape[0], y.shape[2], -1)) gives (B, T, D*H), the declared shape; "
            "it copies the data unless an axis has size 0 or 1"
        ],
        29: ["np.sqrt(x).swapaxes(0, 1) gives (M, N), the declared shape"],
        33: ["x.reshape((x.shape[0], x.shape[1], h, -1)) gives (B, T, H, D), the declared shape"],
        38: ["x[..., None] gives (N, 1), the declared shape"],
        46: [
            "x.reshape((x.shape[0], x.shape[1], w.shape[0], d.shape[0])).swapaxes(1, 2) gives (B, K, T, D), "
            "the shape argument 'q' takes"
        ],
        54: ["v.swapaxes(0, 1) gives (N, M), the declared shape"],
        58: ["(x + 1).transpose(0, 2, 3, 1) gives (B, H, D, 3), the declared shape"],
        62: ["x.swapaxes(0, 1) gives (3, 4), the declared shape"],
    }, result.stdout
    errors = _errors_by_line(result)
    assert set(_notes(result.stdout)) == set(errors), result.stdout


def _with_the_notes_applied(path: Path, stdout: str) -> str:
    lines = path.read_text().splitlines()
    edits = {tuple(map(int, m.groups()[:4])): m.group(5) for m in map(NOTE.search, stdout.splitlines()) if m}
    assert edits, stdout
    for (line, column, end_line, end_column), code in sorted(edits.items(), reverse=True):
        assert line == end_line
        text = lines[line - 1]
        lines[line - 1] = text[: column - 1] + code + text[end_column:]
    return "\n".join(lines) + "\n"


def test_the_code_of_the_notes_fixes_the_module(tmp_path: Path) -> None:
    path = FIXTURES / "bad_adapter_notes.py"
    fixed = tmp_path / "adapter_notes_applied.py"
    fixed.write_text(_with_the_notes_applied(path, run_mypy(path, flags=SPANS).stdout))
    result = run_mypy(fixed, flags=SPANS)
    assert result.returncode == 0, result.stdout
    run = subprocess.run([sys.executable, str(fixed)], capture_output=True, text=True, env=_env())
    assert run.stdout.splitlines() == [
        "(2, 3, 5, 4)", "(2, 5, 12)", "(5, 2)", "(2, 5, 3, 4)", "(5, 1)", "(2, 3, 5, 4)", "(2, 5)", "(2, 5, 4, 3)",
        "(3, 4)",
    ], run.stderr
    # As written, numpy returns the wrong shapes without a word.
    assert _run_fixture("bad_adapter_notes.py")[0] == "(2, 5, 12)"


def test_no_note_without_a_proof() -> None:
    result = run_mypy(FIXTURES / "bad_adapter_quiet.py")
    assert _notes(result.stdout) == {}, result.stdout
    assert len(_errors_by_line(result)) == 15, result.stdout


def _env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(ROOT)}


_LIBRARY_CASE = """\
from typing import TypeVar

import {module} as xp
from numty.{library} import F32

B = TypeVar("B", bound=int)
T = TypeVar("T", bound=int)
H = TypeVar("H", bound=int)
D = TypeVar("D", bound=int)
N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def split(x: F32["B T H*D"], h: H) -> F32[B, H, T, D]:
    return x


def merge(x: F32[B, H, T, D]) -> F32["B T H*D"]:
    return x


def last(x: F32[B, 3, H, D]) -> F32[B, H, D, 3]:
    return x


def column(x: F32[N]) -> F32[N, 1]:
    return x


def between(x: F32[N, M]) -> F32[N, 1, M]:
    return x


def flat(x: F32[N, 1]) -> F32[N]:
    return x


print(tuple(split(xp.ones((2, 5, 12)), 3).shape))
print(tuple(merge(xp.ones((2, 3, 5, 4))).shape))
print(tuple(last(xp.ones((2, 3, 5, 4))).shape))
print(tuple(column(xp.ones((5,))).shape))
print(tuple(between(xp.ones((5, 2))).shape))
print(tuple(flat(xp.ones((5, 1))).shape))
"""

_METHOD_WORDS = {
    "jax": [
        "x.reshape((x.shape[0], x.shape[1], h, -1)).swapaxes(1, 2)",
        "x.swapaxes(1, 2).reshape((x.shape[0], x.shape[2], -1))",
        "x.transpose(0, 2, 3, 1)", "x[..., None]", "x[:, None]", "x.squeeze(1)",
    ],
    "torch": [
        "x.reshape((x.shape[0], x.shape[1], h, -1)).transpose(1, 2)",
        "x.transpose(1, 2).reshape((x.shape[0], x.shape[2], -1))",
        "x.permute(0, 2, 3, 1)", "x.unsqueeze(1)", "x.unsqueeze(1)", "x.squeeze(1)",
    ],
}
_METHOD_WORDS["mlx"] = _METHOD_WORDS["jax"]


@pytest.mark.parametrize(("library", "module"), [("jax", "jax.numpy"), ("torch", "torch"), ("mlx", "mlx.core")])
def test_each_library_in_its_own_words(library: str, module: str, tmp_path: Path) -> None:
    if importlib.util.find_spec(library) is None:
        pytest.skip(f"{library} is not installed")
    path = tmp_path / f"adapter_{library}.py"
    path.write_text(_LIBRARY_CASE.format(library=library, module=module))
    result = run_mypy(path, flags=SPANS)
    codes = [m.group(5) for m in map(NOTE.search, result.stdout.splitlines()) if m]
    assert codes == _METHOD_WORDS[library], result.stdout
    assert "copies the data" not in result.stdout
    fixed = tmp_path / f"adapter_{library}_applied.py"
    fixed.write_text(_with_the_notes_applied(path, result.stdout))
    again = run_mypy(fixed, flags=SPANS)
    assert again.returncode == 0, again.stdout
    run = subprocess.run([sys.executable, str(fixed)], capture_output=True, text=True, env=_env())
    assert run.stdout.splitlines() == [
        "(2, 3, 5, 4)", "(2, 5, 12)", "(2, 5, 4, 3)", "(5, 1)", "(5, 1, 2)", "(5,)",
    ], run.stderr


_SHAPES = """\
from typing import TypeVar

from numty import F32

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
Tall = F32[N, M]
Wide = F32[M, N]
"""

_USES = """\
import shapes
from shapes import M, N


def turn(x: shapes.Tall[N, M]) -> shapes.Wide[M, N]:
    return x


def quiet(x: shapes.Tall[N, M]) -> shapes.Wide[M, N]:
    return x  # type: ignore[return-value]
"""


def test_a_cached_run_prints_the_same_notes(tmp_path: Path) -> None:
    (tmp_path / "shapes.py").write_text(_SHAPES)
    uses = tmp_path / "uses.py"
    uses.write_text(_USES)
    (tmp_path / "mypy.ini").write_text("[mypy]\nplugins = numty_plugin\n")

    def check() -> str:
        run = subprocess.run(
            [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), "uses.py"],
            cwd=tmp_path, env=_env(), capture_output=True, text=True,
        )
        return run.stdout

    cold = check()
    assert "uses.py:6: note: x.swapaxes(0, 1) gives (M, N), the declared shape" in cold, cold
    assert "uses.py:10" not in cold, cold
    assert check() == cold  # nothing to check: the messages are in the cache
    # Only `uses` is checked again, and no annotation in it names an array
    # type but through the aliases of the cached module.
    uses.write_text(_USES + "\n")
    assert check() == cold




def test_walk_ends_at_a_checked_nested_function() -> None:
    # mypy lists a checked function among its own `expanded` variants.
    from mypy.nodes import Block, FuncDef

    from numty_plugin._bindings import _walk_nodes

    inner = FuncDef("inner", [], Block([]))
    inner.expanded = [inner]
    assert len(list(_walk_nodes(Block([inner])))) == 3
