"""MLX support: `mlx.core` code checked by the solvers written for NumPy.

Two kinds of test:

- the oracle: each expression of `EXPRESSIONS` is type-checked by numty
  and evaluated by MLX on its CPU device. Where MLX returns an array,
  numty's type must have its shape and dtype or claim none; where MLX
  raises, numty must report the line;
- fixtures under tests/mlx_fixtures, with each error pinned by line, and
  the runtime side of `numty.mlx`.

MLX is optional: without it every test here is skipped. CI installs it
for this file (`uv run --extra mlx pytest tests/test_mlx.py`).
"""

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

mx = pytest.importorskip("mlx.core")
# The rules answer for MLX's CPU device, the one shaperules measured, and
# the one with float64.
mx.set_default_device(mx.cpu)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "mlx_fixtures"

# The arrays every expression may name.
PRELUDE = """\
import numpy as np
import mlx.core as mx

a = mx.zeros((4, 3))
b = mx.ones((3, 5))
c = mx.ones((2, 4, 3))
v = mx.ones((3,))
h = mx.zeros((4, 3), dtype=mx.float16)
d = mx.zeros((4, 3), dtype=mx.float64)
k = mx.zeros((4, 3), dtype=mx.int32)
q = mx.zeros((4, 3), dtype=mx.int64)
u = mx.zeros((4, 3), dtype=mx.uint8)
cx = mx.zeros((4, 3), dtype=mx.complex64)
m = a > 0
i = mx.arange(6)
z = mx.zeros(())
np_f64 = np.zeros((2,), dtype=np.float64)
np_i64 = np.zeros((2,), dtype=np.int64)
"""

EXPRESSIONS = [
    # Constructors: MLX's defaults are float32 and int32.
    "mx.zeros((2, 3))", "mx.ones((2,))", "mx.full((2, 3), 1.5)", "mx.full((2, 3), 2)", "mx.eye(3)",
    "mx.identity(4)", "mx.arange(5)", "mx.arange(1, 7)", "mx.arange(0, 10, 2)", "mx.arange(0.0, 1.0, 0.25)",
    "mx.linspace(0, 1, 5)", "mx.array([1, 2, 3])", "mx.array([1.0, 2.0])", "mx.array([[1, 2], [3, 4]])",
    "mx.zeros((2, 3), dtype=mx.int32)", "mx.zeros((2, 3), dtype=mx.float16)", "mx.zeros_like(k)",
    "mx.ones_like(h)", "mx.tri(3)",
    "mx.random.normal((3, 4))", "mx.random.uniform(shape=(2, 2))",
    "mx.array(np_f64)", "mx.array(np_i64)", "mx.array(d)",
    # Operators and ufuncs.
    "a + b.T[:4]", "a + v", "a * 2", "a + 1", "k + 1", "k + 1.5", "k * a", "q + a", "u + k", "d + a", "h + a",
    "k / k", "k // 2", "a ** 2", "-a", "abs(cx)", "a > v", "m & m", "mx.exp(a)", "mx.exp(k)", "mx.abs(k)",
    "mx.sqrt(a)", "mx.maximum(a, v)", "mx.add(a, k)", "mx.sigmoid(a)", "a.exp()", "a.abs()", "k.square()",
    "a + c", "a @ b", "c @ b", "v @ b", "a @ v", "mx.matmul(a, b)",
    # Shapes.
    "a.reshape(3, 4)", "a.reshape((2, 6))", "mx.reshape(a, (12,))", "a.T", "a.transpose()", "c.transpose(1, 0, 2)",
    "mx.transpose(c, (2, 0, 1))", "mx.swapaxes(c, 0, 2)", "mx.moveaxis(c, 0, -1)", "mx.expand_dims(a, 0)",
    "mx.squeeze(mx.zeros((1, 3, 1)))", "a.flatten()", "mx.broadcast_to(v, (4, 3))", "mx.tile(a, (2, 1))",
    "mx.repeat(a, 2, axis=0)", "mx.concatenate([a, a], axis=1)", "mx.stack([a, a])", "mx.stack([a, a], axis=2)",
    "mx.pad(a, 1)", "mx.flip(a, 0)", "mx.roll(a, 1, 0)", "mx.atleast_2d(v)",
    # Reductions.
    "a.sum()", "a.sum(axis=0)", "mx.sum(a, axis=1, keepdims=True)", "k.sum()", "u.sum()", "a.mean(axis=0)",
    "k.mean()", "mx.max(a, axis=1)", "mx.min(a)", "a.max(axis=0)", "mx.prod(k, axis=0)", "a.var()", "a.std(0)",
    "mx.argmax(a, axis=1)", "a.argmin(axis=0)", "mx.argsort(a, axis=1)", "mx.sort(a)", "mx.all(m)", "mx.any(m, 1)",
    "mx.cumsum(a, axis=0)", "mx.cumsum(k, axis=1)", "mx.median(a, axis=0)", "mx.sort(z, axis=None)",
    "mx.argsort(z, axis=None)", "mx.cumsum(z)",
    # Indexing.
    "a[0]", "a[1:3]", "a[:, 0]", "a[None]", "a[..., 1]", "a[-1]", "a[0, 1]", "c[:, 1:, ::2]", "a[[99]]",
    # Elementwise others.
    "mx.where(m, a, 0.0)", "mx.clip(a, 0, 1)", "mx.round(a)", "mx.isclose(a, a)", "a.astype(mx.int32)",
    "k.astype(mx.float16)", "mx.tril(a)", "mx.diagonal(mx.zeros((3, 3)))", "mx.take(a, mx.array([0, 2]), axis=0)",
    "mx.outer(v, v)", "mx.inner(a, v)", "mx.tensordot(a, b, 1)", "mx.einsum('ij->ji', k)",
    "mx.einsum('ij,ij->ij', k, k)", "mx.einsum('ij,jk->ik', a, k.T)",
    # What MLX refuses.
    "k @ k", "mx.matmul(k, q)", "a[m]", "a @ a", "mx.concatenate([a, b])", "a.reshape(5, 3)", "z.sum(axis=0)",
    "a + mx.ones((5,))", "c @ a", "mx.einsum('ij,jk->ik', k, k.T)", "mx.argsort(z)", "mx.sort(z)",
    "mx.cumsum(z, axis=0)",
]

_NBIT = r"numpy\._typing\._nbit_base\._(\d+)Bit"
_KINDS = {"floating": "float", "signedinteger": "int", "unsignedinteger": "uint", "complexfloating": "complex"}
_ALIAS_DTYPE = re.compile(r"numpy\.dtype\[numpy\.(float(?:16|32|64)|int(?:8|16|32|64)|uint(?:8|16|32|64)|complex64)\]$")


def _numty_type(revealed: str) -> tuple[tuple[int, ...] | None, str | None]:
    """The shape and dtype a revealed `numty.mlx.Array` claims, None for what it does not."""
    found = re.match(r'"numty\.mlx\.Array\[tuple\[(.*)\], (numpy\.dtype\[.*|Any)\]"$', revealed)
    if found is None:
        return None, None
    dims, dtype = found.groups()
    sizes = [] if dims == "()" else dims.split(", ")
    shape = tuple(int(size[8:-1]) for size in sizes) if all(re.fullmatch(r"Literal\[\d+\]", s) for s in sizes) else None
    if dtype == "numpy.dtype[numpy.bool[builtins.bool]]" or dtype == "numpy.dtype[numpy.bool[bool]]":
        return shape, "bool"
    alias = _ALIAS_DTYPE.match(dtype)
    if alias is not None:
        return shape, alias.group(1)
    kind = re.match(rf"numpy\.dtype\[numpy\.(\w+)\[{_NBIT}(?:, {_NBIT})?\]\]$", dtype)
    if kind is None or kind.group(1) not in _KINDS:
        return shape, None
    bits = int(kind.group(2)) * (2 if kind.group(1) == "complexfloating" else 1)
    return shape, f"{_KINDS[kind.group(1)]}{bits}"


def _mypy(cache: Path, *paths: Path) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(cache), "--hide-error-context", *map(str, paths)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )


def _by_line(stdout: str, marker: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for text in stdout.splitlines():
        if marker in text:
            out.setdefault(int(text.split(":")[1]), text.split(marker, 1)[1].strip())
    return out


def test_mlx_agrees_with_numty(tmp_path: Path) -> None:
    """Each expression's shape and dtype are MLX's, and each call MLX refuses is reported."""
    start = PRELUDE.count("\n") + 1
    source = PRELUDE + "".join(f"reveal_type({expr})\n" for expr in EXPRESSIONS)
    path = tmp_path / "oracle.py"
    path.write_text(source)
    result = _mypy(tmp_path / "cache", path)
    reveals = _by_line(result.stdout, "Revealed type is")
    errors = _by_line(result.stdout, ": error: ")
    scope: dict[str, object] = {}
    exec(PRELUDE, scope)  # noqa: S102 - the arrays the expressions name
    disagree = []
    for n, expr in enumerate(EXPRESSIONS):
        line = start + n
        try:
            value = eval(expr, scope)  # noqa: S307
            mx.eval(value)
        except Exception as exc:  # noqa: BLE001 - MLX raises ValueError, IndexError or TypeError
            if line not in errors:
                disagree.append(f"{expr}: MLX raises {type(exc).__name__}, numty reports nothing")
            continue
        if line in errors:
            disagree.append(f"{expr}: MLX gives {value.shape}, numty reports {errors[line]}")
            continue
        shape, dtype = _numty_type(reveals.get(line, ""))
        want = str(value.dtype).rpartition(".")[2]
        if shape is not None and shape != tuple(value.shape):
            disagree.append(f"{expr}: MLX gives shape {tuple(value.shape)}, numty {shape}")
        if dtype is not None and dtype != want:
            disagree.append(f"{expr}: MLX gives {want}, numty {dtype}")
    assert not disagree, "\n".join(disagree)


def test_known_types(tmp_path: Path) -> None:
    """The oracle leaves a type unclaimed where numty knows nothing: these it must know."""
    must = [
        "mx.zeros((2, 3))", "mx.full((2, 3), 1.5)", "mx.full((2, 3), 2)", "mx.repeat(a, 2, axis=0)",
        "mx.where(m, a, a)", "mx.array(np_f64)", "mx.array(np_i64)", "d + a", "abs(cx)",
        "a @ b", "mx.arange(5)", "a.sum(axis=0)", "mx.argmax(a, axis=1)", "k + 1.5", "a[0]",
    ]
    source = PRELUDE + "".join(f"reveal_type({expr})\n" for expr in must)
    path = tmp_path / "known.py"
    path.write_text(source)
    reveals = _by_line(_mypy(tmp_path / "cache", path).stdout, "Revealed type is")
    start = PRELUDE.count("\n") + 1
    for n, expr in enumerate(must):
        shape, dtype = _numty_type(reveals.get(start + n, ""))
        assert shape is not None and dtype is not None, (expr, reveals.get(start + n))


def test_builtins_and_reveal_guard(tmp_path: Path) -> None:
    """`len`, `abs` and `reveal_guard` work on `numty.mlx.Array`."""
    path = tmp_path / "builtins_guard.py"
    path.write_text(
        "import mlx.core as mx\n"
        "from numty.mlx import F32, reveal_guard\n\n"
        "a = mx.zeros((4, 3))\n"
        "reveal_type(len(a))\n"
        "reveal_type(abs(mx.zeros((4, 3), dtype=mx.complex64)))\n\n"
        "def proj(x: F32['b m'], w: F32['m n']) -> F32['b n']:\n"
        "    return x @ w\n\n"
        "reveal_guard(proj)\n"
    )
    result = _mypy(tmp_path / "cache", path)
    reveals = _by_line(result.stdout, "Revealed type is")
    assert reveals[5] == '"Literal[4]?"', result.stdout
    assert _numty_type(reveals[6]) == ((4, 3), "float32"), result.stdout
    assert "no extra guards" in result.stdout.lower() or "guard" in result.stdout.lower(), result.stdout


def test_mlx_differential_matrix(tmp_path: Path) -> None:
    """Matrixed dtype x op differential check against MLX on CPU."""
    names = ["h", "a", "d", "k", "q", "u", "cx"]
    exprs: list[str] = []
    for i_idx, left in enumerate(names):
        for right in names[i_idx:]:
            exprs.append(f"{left} + {right}")
            exprs.append(f"{left} * {right}")
        exprs.append(f"{left} @ {left}.T")
        exprs.append(f"mx.sum({left}, axis=0)")
        exprs.append(f"mx.mean({left}, axis=1)")
    start = PRELUDE.count("\n") + 1
    path = tmp_path / "matrix.py"
    path.write_text(PRELUDE + "".join(f"reveal_type({expr})\n" for expr in exprs))
    result = _mypy(tmp_path / "cache", path)
    reveals = _by_line(result.stdout, "Revealed type is")
    errors = _by_line(result.stdout, ": error: ")
    scope: dict[str, object] = {}
    exec(PRELUDE, scope)  # noqa: S102
    disagree = []
    for n, expr in enumerate(exprs):
        line = start + n
        try:
            value = eval(expr, scope)  # noqa: S307
            mx.eval(value)
        except Exception as exc:  # noqa: BLE001
            if line not in errors:
                disagree.append(f"{expr}: MLX raises {type(exc).__name__}, numty reports nothing")
            continue
        if line in errors:
            disagree.append(f"{expr}: MLX gives {value.shape}/{value.dtype}, numty reports {errors[line]}")
            continue
        shape, dtype = _numty_type(reveals.get(line, ""))
        want = str(value.dtype).rpartition(".")[2]
        if shape is not None and shape != tuple(value.shape):
            disagree.append(f"{expr}: MLX shape {tuple(value.shape)}, numty {shape}")
        if dtype is not None and dtype != want:
            disagree.append(f"{expr}: MLX dtype {want}, numty {dtype}")
    assert not disagree, "\n".join(disagree)


def test_fixtures(tmp_path: Path) -> None:
    """The examples of docs/guide/mlx.md, each error pinned."""
    result = _mypy(tmp_path / "cache", FIXTURES / "doc_model.py")
    errors = _by_line(result.stdout, ": error: ")
    assert errors == {
        12: "matmul inner dimensions disagree: 128 vs 64  [numty-shape]",
        17: "MLX's matmul takes floats only: int32 and int32  [numty-shape]",
        18: "MLX takes no boolean index (shape (64, 10)): select with mx.where(mask, x, other)  [numty-axis]",
    }, result.stdout


def test_runtime_heads() -> None:
    """At runtime a head matches the MLX arrays of its dtype, and neither it nor `Array` builds one."""
    from numty.mlx import F32, I32, Array, Floating, Integer

    x = mx.zeros((2, 3))
    assert isinstance(x, F32) and isinstance(x, Floating) and isinstance(x, Array)
    assert not isinstance(x, I32) and not isinstance(x, Integer)
    assert isinstance(mx.arange(3), I32) and isinstance(mx.arange(3), Integer)
    with pytest.raises(TypeError):
        cast(Any, Array)()
    with pytest.raises(TypeError):
        F32()
