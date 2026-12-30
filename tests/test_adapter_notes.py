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
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shaperules as sr

from numty_infer._adapters import choose_adapter, copies, render, written_axes
from tests._mypy_cache import default_numpy_seed, ensure_seeded_dir
from tests.test_static import FIXTURES, ROOT, _errors_by_line, _run_fixture, run_mypy

SPANS = ("--show-column-numbers", "--show-error-end")
NOTE = re.compile(r":(\d+):(\d+):(\d+):(\d+): note: (.*) gives \(.*\), (?:the declared shape|the shape argument)")


def _name(size: Any) -> str:
    return sr.fmt_shape((size,)).strip("(),")


def _code(source: str, target: str, library: str = "numpy") -> str | None:
    adapter = choose_adapter(library, sr.as_shape(tuple(source.split())), sr.as_shape(tuple(target.split())))
    if adapter is None:
        return None
    before = [sr.dim(size) for size in source.split()]
    return render("x", before, adapter, library, lambda size: None, _name).code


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
        ("B 12 T 64", "B T 768", "x.swapaxes(1, 2).reshape((B, T, 768))"),
        ("B T 768", "B 12 T 64", "x.reshape((B, T, 12, 64)).swapaxes(1, 2)"),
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


@pytest.mark.parametrize(
    ("source", "target", "code"),
    [
        ("C*H*W C*H*W N", "N C*H*W C*H*W", None),
        ("B N C*H*W C*H*W", "N B C*H*W C*H*W", None),
        ("B N C*H*W", "N B C*H*W", "x.swapaxes(0, 1)"),
        ("C*H*P*Q C*H*P*Q", "1 C*H*P*Q C*H*P*Q", "x[None]"),
        ("A*B*C*D E*G*H*K N*M*P*Q", "E*G*H*K A*B*C*D N*M*P*Q", "x.swapaxes(0, 1)"),
        (
            "B C H*P W*Q", "B H*W C*P*Q",
            "x.reshape((B, C, H, P, W, Q)).transpose(0, 2, 4, 1, 3, 5).reshape((B, H*W, C*P*Q))",
        ),
        # shaperules marks the search truncated (536 candidates hit an internal limit).
        ("N*N*M*M*D*D N*N*M*M*D*D", "N*M*D N*M*D N*M*D N*M*D", None),
        ("B 1024 1024", "B 1048576", "x.reshape((-1, 1048576))"),
        ("B 1048576", "B 1024 1024", "x.reshape((-1, 1024, 1024))"),
        ("A B C D E F G H I*J", "A B C D E F G H I J", "x.reshape((A, B, C, D, E, F, G, H, I, J))"),
        ("36 A*A 12 24 A", "108 A*A*A 96", None),
        # Of more than 64 ways the first ones agree, and the others do not.
        ("N N N N N N N M*K", "M N N N N N N N K", None),
        ("A*4 4*B 4", "4 16 B A", None),
        # Many prime factors are now solved quickly; sizes above shaperules' 10**15 cap return None.
        ("B 4096 4096 4096", "B 16777216 4096", "x.reshape((-1, 16777216, 4096))"),
        (f"{10**15 + 37} 2", f"{2 * (10**15 + 37)}", None),
    ],
)
def test_products_do_not_make_the_search_long(source: str, target: str, code: str | None) -> None:
    start = time.process_time()
    assert _code(source, target) == code
    assert time.process_time() - start < 3  # tens of seconds before


@pytest.mark.parametrize(
    ("source", "parts", "target", "code"),
    [
        # `x.reshape(b, h * t, d)`: H rows of T.
        ("B H*T D", "B H*T D", "B H T D", "x.reshape((B, H, T, D))"),
        ("B H*T D", "B H*T D", "B T H D", None),
        ("B H*T D", "B H*T D", "B T H*D", None),
        ("B C*H*W", "B C*H*W", "B H W C", None),
        ("B T H*D", "B T D*H", "B H T D", "x.reshape((B, T, D, H)).transpose(0, 3, 1, 2)"),
        # The order is not known, or written in two ways.
        ("B T H*D", "", "B H T D", None),
        ("B T H*D", "H*D D*H", "B H T D", None),
        ("B T H*D", "", "T B H*D", "x.swapaxes(0, 1)"),
        ("N N*M", "", "N*M N", None),
    ],
)
def test_an_axis_is_cut_where_it_was_joined(source: str, parts: str, target: str, code: str | None) -> None:
    shape = [sr.dim(size) for size in source.split()]
    axes = written_axes(parts, shape, _name)
    steps = choose_adapter("numpy", shape, [sr.dim(size) for size in target.split()], axes)
    assert (steps and render("x", shape, steps, "numpy", lambda size: None, _name).code) == code


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("A B C D", "A C B*D"), ("A B C D", "A C D*B"), ("A B C D", "C D A*B"), ("A B*C D", "D*A B C"),
        ("A B*C D", "A B C*D"), ("A B C*D", "A*C B D"), ("A B C*D", "C B*D A"), ("A*B C D", "A C B*D"),
        ("A B", "A*B"), ("A B C", "B*C A"), ("A B C", "C*A B"), ("A B*C", "A*B C"), ("A B", "B 1 A"),
    ],
)
def test_the_remark_about_copies_is_what_numpy_does(source: str, target: str) -> None:
    lengths = {"A": 2, "B": 3, "C": 5, "D": 7}
    shape, wanted = ([sr.dim(size) for size in text.split()] for text in (source, target))
    steps = choose_adapter("numpy", shape, wanted)
    assert steps is not None

    def length(size: Any) -> str:
        return str(np.prod([lengths[name] for name in _name(size).split("*")]))

    x = np.zeros([int(length(size)) for size in shape])
    y = eval(render("x", shape, steps, "numpy", length, _name).code)
    assert copies(shape, steps) is not np.shares_memory(x, y)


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
    assert len(_errors_by_line(result)) == 21, result.stdout


def test_a_line_that_is_not_ascii(tmp_path: Path) -> None:
    # The columns of mypy's native parser are wrong there.
    path = tmp_path / "letters.py"
    path.write_text('''\
from numty import F64


def f(größe: F64["N M"]) -> F64["M N"]:
    return größe * 2


def g(αβ: F64["N M"]) -> F64["M N"]:
    return αβ


def h(x: F64["N M"]) -> F64["M N"]:
    return x * 2
''', encoding="utf-8")
    for flags, first in (((), "(...)"), (("--no-native-parser",), "(größe * 2)")):
        assert _notes(run_mypy(path, flags=flags).stdout) == {
            5: [f"{first}.swapaxes(0, 1) gives (M, N), the declared shape"],
            9: ["αβ.swapaxes(0, 1) gives (M, N), the declared shape"],
            13: ["(x * 2).swapaxes(0, 1) gives (M, N), the declared shape"],
        }


def test_the_walk_to_an_error_reads_its_lines_only() -> None:
    from mypy.nodes import AssignmentStmt, Block, IntExpr, NameExpr

    from numty_plugin._bindings import _walk_nodes

    block = Block([AssignmentStmt([NameExpr("x")], IntExpr(i)) for i in range(100)])
    for line, stmt in enumerate(block.body, 1):
        stmt.set_line(line, 0, line, 9)
    assert len(list(_walk_nodes(block))) == 301
    assert len(list(_walk_nodes(block, 7))) == 4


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


_OPERAND_CASE = """\
from typing import TypeVar

import {module} as {alias}
from numty.{library} import F32

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def middle(x: F32[N, M, K], y: F32[N, K]) -> F32[N, M, K]:
    return x + y


def turned(x: F32[N, M, K], y: F32[M, K, N]) -> F32[N, M, K]:
    return x + y


print(tuple(middle({alias}.ones((2, 3, 4)), {alias}.ones((2, 4))).shape))
print(tuple(turned({alias}.ones((2, 3, 4)), {alias}.ones((3, 4, 2))).shape))
"""


@pytest.mark.parametrize(
    ("library", "module", "alias", "edits"),
    [
        ("jax", "jax.numpy", "jnp", ["jnp.expand_dims(y, -2)", "jnp.moveaxis(y, -1, -3)"]),
        ("torch", "torch", "torch", ["y.unsqueeze(-2)", "y.movedim(-1, -3)"]),
        ("mlx", "mlx.core", "mx", ["mx.expand_dims(y, -2)", "mx.moveaxis(y, -1, -3)"]),
    ],
)
def test_an_operand_edit_in_the_librarys_own_words(
    library: str, module: str, alias: str, edits: list[str], tmp_path: Path
) -> None:
    # A tensor of torch or MLX is no NumPy array: `np.expand_dims(y, -2)`
    # raises there. The code of each note, put in place of `y`, runs.
    if importlib.util.find_spec(library) is None:
        pytest.skip(f"{library} is not installed")
    path = tmp_path / f"operand_{library}.py"
    path.write_text(_OPERAND_CASE.format(library=library, module=module, alias=alias))
    result = run_mypy(path)
    found = re.findall(r":(\d+): note: (.*) in place of y gives \(N, M, K\), the declared shape", result.stdout)
    assert found == [("12", edits[0]), ("16", edits[1])], result.stdout
    lines = path.read_text().splitlines()
    for line, code in found:
        lines[int(line) - 1] = f"    return x + {code}"
    fixed = tmp_path / f"operand_{library}_applied.py"
    fixed.write_text("\n".join(lines) + "\n")
    again = run_mypy(fixed)
    assert again.returncode == 0, again.stdout
    run = subprocess.run([sys.executable, str(fixed)], capture_output=True, text=True, env=_env())
    assert run.stdout.splitlines() == ["(2, 3, 4)", "(2, 3, 4)"], run.stderr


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
        ensure_seeded_dir(tmp_path / "cache", default_numpy_seed())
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
