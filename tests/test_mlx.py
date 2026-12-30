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

from tests._mypy_cache import ensure_seeded_dir, get_seed_cache, run_sharded_batch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "mlx_fixtures"
_MLX_BATCH: dict[str, tuple[int, str]] = {}
_MLX_BATCH_READY = False


def _mlx_seed() -> Path:
    return get_seed_cache(
        "mlx",
        imports=(
            "import numpy as np",
            "import mlx.core as mx",
            "import mlx.nn as nn",
            "from numty.mlx import F32",
        ),
    )


def _ensure_mlx_batch() -> None:
    global _MLX_BATCH_READY
    if _MLX_BATCH_READY:
        return
    _MLX_BATCH_READY = True
    files = sorted(p for p in FIXTURES.glob("*.py") if not p.name.startswith("_tmp_"))
    if files:
        _MLX_BATCH.update(
            run_sharded_batch(
                "mlx-fixtures",
                files,
                seed=_mlx_seed(),
                cwd=ROOT,
                hide_error_context=True,
            )
        )

# The arrays every expression may name.
PRELUDE = """\
import numpy as np
import mlx.core as mx
import mlx.nn as nn

a = mx.zeros((4, 3))
b = mx.ones((3, 5))
c = mx.ones((2, 4, 3))
v = mx.ones((3,))
h = mx.zeros((4, 3), dtype=mx.float16)
d = mx.zeros((4, 3), dtype=mx.float64)
k = mx.zeros((4, 3), dtype=mx.int32)
q = mx.zeros((4, 3), dtype=mx.int64)
u = mx.zeros((4, 3), dtype=mx.uint8)
i8 = mx.zeros((4, 3), dtype=mx.int8)
cx = mx.zeros((4, 3), dtype=mx.complex64)
m = a > 0
i = mx.arange(6)
z = mx.zeros(())
np_f64 = np.zeros((2,), dtype=np.float64)
np_i64 = np.zeros((2,), dtype=np.int64)
lin = nn.Linear(3, 5)
emb = nn.Embedding(10, 8)
ln = nn.LayerNorm(3)
rms = nn.RMSNorm(3)
gn = nn.GroupNorm(3, 3)
bn = nn.BatchNorm(3)
drop = nn.Dropout(0.5)
conv = nn.Conv2d(3, 16, 3, padding=1)
conv1 = nn.Conv1d(3, 8, 5, stride=2)
img = mx.zeros((2, 28, 28, 3))
seq3 = mx.zeros((2, 50, 3))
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
    "mx.round(k)", "mx.round(m)", "m.round()",
    "k.astype(mx.float16)", "mx.tril(a)", "mx.diagonal(mx.zeros((3, 3)))", "mx.take(a, mx.array([0, 2]), axis=0)",
    "mx.outer(v, v)", "mx.inner(a, v)", "mx.tensordot(a, b, 1)", "mx.einsum('ij->ji', k)",
    "mx.einsum('ij,ij->ij', k, k)", "mx.einsum('ij,jk->ik', a, k.T)",
    # mlx.nn: activations keep the shape, a Linear layer replaces the last axis.
    "nn.relu(a)", "nn.gelu(c)", "nn.softmax(a)", "nn.silu(h)", "nn.ReLU()(a)", "nn.GELU()(c)", "nn.Softmax()(a)",
    "lin(a)", "lin(c)", "lin(v)", "lin.weight", "lin.bias",
    "emb(i)", "emb(k)", "emb(mx.zeros((2, 4), dtype=mx.int32))", "ln(a)", "ln(c)", "rms(a)", "rms(c)",
    "conv(img)", "conv1(seq3)", "nn.Conv2d(3, 4, (3, 5), stride=(1, 2))(img)", "nn.Conv2d(3, 4, 3, dilation=2)(img)",
    "nn.MaxPool2d(2)(img)", "nn.AvgPool2d(3, stride=2, padding=1)(img)", "nn.MaxPool1d(4)(seq3)",
    "nn.AvgPool1d(3, 1)(seq3)", "nn.MaxPool2d((2, 4))(img)",
    "nn.Conv3d(3, 4, 3)(mx.zeros((2, 8, 8, 8, 3)))", "nn.MaxPool3d(2)(mx.zeros((2, 8, 8, 8, 3)))",
    "nn.AvgPool3d(2, 1)(mx.zeros((1, 4, 6, 8, 2)))", "nn.Dropout2d(0.5)(img)",
    "nn.Dropout3d(0.5)(mx.zeros((2, 4, 4, 4, 3)))",
    "nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))(img)",
    "nn.Sequential(nn.Linear(3, 6), nn.GELU(), nn.Linear(6, 2))(a)", "nn.Sequential()(a)",
    "nn.RNN(3, 6)(c)", "nn.GRU(3, 6)(a)", "nn.LSTM(3, 6)(c)[0]", "nn.LSTM(3, 6)(c)[1]",
    "nn.MultiHeadAttention(3, 1)(c, c, c)",
    "nn.MultiHeadAttention(4, 2)(mx.zeros((2, 5, 4)), mx.zeros((2, 7, 4)), mx.zeros((2, 7, 4)))",
    "conv.weight", "conv.bias", "conv1.weight", "nn.Conv2d(4, 8, 3, groups=2).weight", "nn.Conv3d(3, 4, 2).weight",
    "emb.weight", "ln.weight", "ln.bias", "rms.weight", "gn.weight", "bn.bias", "bn.running_var",
    "nn.RNN(3, 6).Wxh", "nn.RNN(3, 6).Whh", "nn.RNN(3, 6).bias", "nn.GRU(3, 6).Wx", "nn.GRU(3, 6).b",
    "nn.GRU(3, 6).bhn", "nn.LSTM(3, 6).Wh", "nn.LSTM(3, 6).bias",
    "mx.searchsorted(i, k)", "mx.searchsorted(v, a)", "c.flatten(0, 1)", "c.flatten(1)", "mx.flatten(c, 1)",
    "mx.flatten(c, -2, -1)", "mx.arange(10, step=3)", "mx.arange(9, step=3)", "mx.split(c, [2], axis=1)[0]",
    "mx.split(a, [1, 2, 3])[1]", "mx.topk(a, 2)", "mx.topk(c, 1, axis=1)", "mx.topk(a, 3, axis=None)",
    "mx.linalg.norm(a)", "mx.linalg.norm(c)", "mx.linalg.inv(mx.eye(3))", "mx.linalg.pinv(a)", "mx.linalg.pinv(c)",
    "mx.linalg.cholesky(mx.eye(4))", "mx.fft.fft(a)", "mx.fft.ifft(c, axis=1)", "mx.fft.rfft(a)",
    "mx.fft.rfft(c, n=8)", "mx.fft.irfft(mx.fft.rfft(a))", "mx.fft.irfft(mx.fft.rfft(a), n=7)",
    "mx.fft.fft(a, n=6, axis=0)", "mx.arange(10, step=None)", "mx.split(a, 2)[0]",
    # Keywords in MLX's spelling.
    "mx.eye(3, 4)", "mx.eye(3, m=2)", "mx.eye(n=3, m=2)", "mx.tri(3, m=4)", "mx.tri(n=3, m=4)",
    "mx.eye(n=3)", "mx.tri(n=3)", "mx.identity(n=3)", "mx.arange(start=1, stop=5)",
    "mx.zeros((3,), dtype=h.dtype)", "a.astype(h.dtype)", "mx.random.normal((4, 3), dtype=h.dtype)",
    "mx.arange(stop=5, start=1, step=2)", "mx.arange(start=1.0, stop=5)",
    # A Python number has no axes, and MLX broadcasts it as an array.
    "mx.broadcast_to(1.0, (2, 3))", "mx.broadcast_to(1, (2, 3))", "mx.broadcast_to(True, (2, 3))",
    "mx.broadcast_to(1j, (2, 3))", "mx.broadcast_to(mx.array(2.5), (2, 3))",
    # A sampler gives float32, whatever its bounds are.
    "mx.random.normal((4, 3), loc=v)", "mx.random.uniform(0.0, v, (4, 3))",
    "mx.random.normal((4, 3), loc=d, scale=2.0)",
    "mx.random.normal((4, 3), dtype=mx.float16, loc=v)", "mx.random.laplace((4, 3), loc=1.0)",
    # Subtraction of two bools, and the dtype of a sum of small integers.
    "m - m", "m - True", "mx.subtract(m, m)", "mx.vecdot(u, u)", "mx.vecdot(m, m)", "mx.vecdot(k, k)",
    "mx.vecdot(a, a)",
    "mx.vecdot(i8, i8)", "mx.vecdot(i8, u)", "mx.vecdot(i8, i8, axis=0)", "mx.vecdot(h, h)",
    "mx.einsum('ij->i', i8)", "mx.einsum('ij->ji', i8)", "mx.einsum('ij->', u)", "mx.einsum('ij,ij->ij', i8, i8)",
    "mx.einsum('ij->j', m)", "mx.einsum('ij->i', h)",
    # Operands of two integer dtypes, added up before or after their product.
    "mx.einsum('ij,kl->i', i8, u)", "mx.einsum('ij,kj->kj', u, i8)", "mx.einsum('ij,kj->kj', i8, u)",
    "mx.einsum('ij,kl->', u64, m)", "mx.einsum('ij,kl->i', i8, k)", "mx.einsum('ij,kl->', i8, i8)",
    "mx.einsum('ij,kl->i', h, i8)", "mx.einsum('ij,kl,mn->i', u, u, i8)", "mx.einsum('ij,i->i', i8, u[:, 0])",
    "nn.Identity()(a)", "nn.Identity()(k)", "lin(h)", "lin(k)",
    "gn(c)", "bn(a)", "bn(c)", "drop(a)", "drop(c)",
    # What MLX refuses.
    "mx.vecdot(i8, mx.zeros((4, 5), dtype=mx.int8))", "mx.broadcast_to(v, (3, 4))",
    "k @ k", "mx.matmul(k, q)", "a[m]", "a @ a", "mx.concatenate([a, b])", "a.reshape(5, 3)", "z.sum(axis=0)",
    "a + mx.ones((5,))", "c @ a", "mx.einsum('ij,jk->ik', k, k.T)", "mx.argsort(z)", "mx.sort(z)",
    "mx.cumsum(z, axis=0)", "lin(b)", "ln(b)",
    "conv(mx.zeros((2, 28, 28, 4)))", "conv(c)", "nn.Sequential(nn.Linear(3, 6), nn.Linear(5, 2))(a)",
    "bn(b)", "mx.linalg.inv(a)", "mx.linalg.cholesky(c)", "nn.RNN(4, 6)(c)",
    "nn.MultiHeadAttention(4, 2)(c, c, c)", "nn.MultiHeadAttention(6, 4)", "gn(mx.zeros((2, 4, 5)))",
    "mx.linalg.inv(mx.eye(3, dtype=mx.float16))", "mx.linalg.cholesky(mx.eye(3, dtype=mx.float16))",
    "mx.linalg.pinv(h)", "nn.RNN(3, 6)(v)", "nn.GroupNorm(3, 3)(v)", "nn.BatchNorm(3)(v)",
    "nn.BatchNorm(3)(mx.zeros((1, 2, 2, 2, 3)))", "nn.GroupNorm(3, 5)", "nn.Conv2d(4, 8, 3, groups=3)",
    "nn.MaxPool2d(2)(mx.zeros((28, 28, 3)))",
    "nn.MultiHeadAttention(4, 2)(mx.zeros((5, 4)), mx.zeros((7, 4)), mx.zeros((7, 4)))",
    "nn.MultiHeadAttention(4, 2)(mx.zeros((2, 5, 4)), mx.zeros((2, 7, 4)), mx.zeros((2, 9, 4)))",
    "mx.topk(a, 100, axis=None)", "mx.topk(a, 100, axis=1)", "mx.searchsorted(a, v)",
    "mx.fft.irfft(mx.fft.rfft(a), n=0)", "nn.Linear(3, 5, bias=False).bias",
    "nn.Conv2d(3, 4, 3, bias=False).bias", "nn.LayerNorm(3, affine=False).weight",
    "nn.BatchNorm(3, track_running_stats=False).running_var",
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


def _mypy(cache: Path, *paths: Path, use_batch: bool = True) -> "subprocess.CompletedProcess[str]":
    if use_batch and len(paths) == 1:
        single = paths[0]
        if single.parent == FIXTURES and single.suffix == ".py":
            _ensure_mlx_batch()
            hit = _MLX_BATCH.get(single.name)
            if hit is not None:
                return subprocess.CompletedProcess(args=[], returncode=hit[0], stdout=hit[1], stderr="")
    ensure_seeded_dir(cache, _mlx_seed())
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
        "a @ b", "mx.arange(5)", "mx.arange(10, step=None)", "a.sum(axis=0)", "mx.argmax(a, axis=1)",
        "k + 1.5", "a[0]", "lin(a)", "lin.weight", "lin.bias", "emb(i)", "conv(img)", "conv.weight",
        "nn.MaxPool2d(2)(img)", "nn.RNN(3, 6)(c)", "nn.LSTM(3, 6)(c)[0]", "nn.Identity()(k)",
        "nn.MultiHeadAttention(3, 1)(c, c, c)", "mx.searchsorted(i, k)", "c.flatten(0, 1)",
        "mx.split(a, 2)[0]", "mx.split(c, [2], axis=1)[0]", "mx.topk(a, 2)", "mx.linalg.inv(mx.eye(3))",
        "mx.fft.irfft(mx.fft.rfft(a), n=7)",
        "mx.eye(3, m=2)", "mx.tri(3, m=4)", "mx.arange(start=1, stop=5)", "mx.broadcast_to(1.0, (2, 3))",
        "mx.random.normal((4, 3), loc=v)", "mx.random.uniform(0.0, v, (4, 3))", "m - m", "mx.subtract(m, m)",
        "mx.vecdot(i8, i8)", "mx.vecdot(u, u)", "mx.vecdot(m, m)", "mx.einsum('ij->i', i8)",
        "mx.eye(n=3, m=2)", "mx.eye(n=3)", "mx.tri(n=3, m=4)", "mx.identity(n=3)", "a.astype(h.dtype)",
        "mx.einsum('ij,kl->i', i8, k)", "mx.einsum('ij,kl->', i8, i8)", "mx.einsum('ij,kl->i', h, i8)",
    ]
    source = PRELUDE + "".join(f"reveal_type({expr})\n" for expr in must)
    path = tmp_path / "known.py"
    path.write_text(source)
    reveals = _by_line(_mypy(tmp_path / "cache", path).stdout, "Revealed type is")
    start = PRELUDE.count("\n") + 1
    for n, expr in enumerate(must):
        shape, dtype = _numty_type(reveals.get(start + n, ""))
        assert shape is not None and dtype is not None, (expr, reveals.get(start + n))


def test_roll_shifts_and_axes(tmp_path: Path) -> None:
    """One int rolls every axis named, more shifts than axes run, and fewer are refused, as in MLX."""
    path = tmp_path / "rolls.py"
    path.write_text(
        "import mlx.core as mx\n"
        "a = mx.zeros((4, 3))\n"
        "reveal_type(mx.roll(a, 1, (0, 1)))  # type: ignore[arg-type]\n"
        "reveal_type(mx.roll(a, (1, 2), (0, 1)))  # type: ignore[arg-type]\n"
        "reveal_type(mx.roll(a, (1, 2), 0))  # type: ignore[arg-type]\n"
        "mx.roll(a, (1,), (0, 1))  # type: ignore[arg-type]\n"
        "reveal_type(mx.roll(a, (), 0))  # type: ignore[arg-type]\n"
        "reveal_type(mx.roll(a, 1, ()))  # type: ignore[arg-type]\n"
        "mx.roll(a, (), (0, 1))  # type: ignore[arg-type]\n"
    )
    result = _mypy(tmp_path / "cache", path)
    reveals = _by_line(result.stdout, "Revealed type is")
    assert {line: _numty_type(reveals[line]) for line in reveals} == {
        3: ((4, 3), "float32"), 4: ((4, 3), "float32"), 5: ((4, 3), "float32"),
        7: ((4, 3), "float32"), 8: ((4, 3), "float32"),
    }, result.stdout
    errors = _by_line(result.stdout, ": error: ")
    assert errors == {
        6: "roll shift has 1 entries for 2 axes (shift (1,), axis (0, 1), shape (4, 3))  [numty-axis]",
        9: "roll shift has 0 entries for 2 axes (shift (), axis (0, 1), shape (4, 3))  [numty-axis]",
    }, result.stdout
    a = mx.zeros((4, 3))
    for shift, axes in ((1, (0, 1)), ((1, 2), (0, 1)), ((1, 2), 0), ((), 0), (1, ())):
        assert mx.roll(a, shift, axes).shape == (4, 3)
    for few in ((1,), ()):
        with pytest.raises(ValueError):
            mx.roll(a, few, (0, 1))


def test_integer_past_the_end(tmp_path: Path) -> None:
    """MLX takes an integer past the end alone, and refuses one in a tuple."""
    path = tmp_path / "past.py"
    taken, refused = ("v[7]", "a[-9]", "a[1]"), ("a[4, 0]", "a[(4,)]", "a[4, :]")
    prelude = "import mlx.core as mx\nv = mx.zeros((5,))\na = mx.zeros((4, 3))\n"
    path.write_text(prelude + "".join(f"reveal_type({expr})\n" for expr in (*taken, *refused)))
    result = _mypy(tmp_path / "cache", path)
    reveals, errors = _by_line(result.stdout, "Revealed type is"), _by_line(result.stdout, ": error: ")
    scope: dict[str, object] = {}
    exec(prelude, scope)  # noqa: S102 - the arrays the expressions name
    # The shapes only: the value of `v[7]` is read past the array.
    for line, expr in enumerate(taken, 4):
        assert _numty_type(reveals[line])[0] == eval(expr, scope).shape, result.stdout  # noqa: S307
    for expr in refused:
        with pytest.raises(ValueError):
            eval(expr, scope)  # noqa: S307
    assert sorted(errors) == [7, 8, 9], result.stdout
    assert all("index 4 is out of range for axis 0 with size 4" in text for text in errors.values()), result.stdout


def test_recurrent_no_bias_is_none(tmp_path: Path) -> None:
    """`nn.RNN/GRU/LSTM(..., bias=False)` sets bias attributes to `None`, matching MLX."""
    path = tmp_path / "rnn_nobias.py"
    path.write_text(
        "import mlx.nn as nn\n"
        "reveal_type(nn.RNN(3, 6, bias=False).bias)\n"
        "reveal_type(nn.GRU(3, 6, bias=False).b)\n"
        "reveal_type(nn.LSTM(3, 6, bias=False).bias)\n"
    )
    reveals = _by_line(_mypy(tmp_path / "cache", path).stdout, "Revealed type is")
    assert reveals == {2: '"None"', 3: '"None"', 4: '"None"'}, reveals


def test_layers_that_are_replaced_or_changed(tmp_path: Path) -> None:
    """A layer that is bound twice, a `Sequential` that is changed, and a layer that is one of two."""
    path = FIXTURES / "replaced_layers.py"
    result = _mypy(tmp_path / "cache", path)
    assert [line for line in result.stdout.splitlines() if ": error: " in line] == [
        f"{path.relative_to(ROOT)}:{line}: error: Linear expects last dimension {size}, got 5 (shape (b, 5))"
        "  [numty-shape]" for line, size in ((40, 4), (42, 4), (42, 16), (52, 4), (53, 4))
    ], result.stdout
    run = subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
        timeout=300,
    )
    assert run.stdout == "(3, 2) (2, 3) (2, 4)\n", run.stdout + run.stderr


def test_arrays_and_layers_in_containers(tmp_path: Path) -> None:
    """A list variable of arrays goes to MLX, and an item of a dict of two dtypes or two layers is used."""
    path = tmp_path / "containers.py"
    text = (
        "import mlx.core as mx\n"
        "import mlx.nn as nn\n"
        "rows = [mx.zeros((2, 3)) for _ in range(3)]\n"
        "assert mx.concatenate(rows).shape == (6, 3) and mx.stack(rows).shape == (3, 2, 3)\n"
        "batch = {'x': mx.zeros((8, 28)), 'mask': mx.ones((8,), dtype=mx.uint8)}\n"
        "assert batch['x'].sum().shape == ()\n"
        "layers = [nn.Linear(4, 4), nn.Linear(4, 5)]\n"
        "assert layers[1](mx.zeros((2, 4))).shape == (2, 5)\n"
    )
    exec(text, {})  # noqa: S102 - the clean part runs
    path.write_text(text + "mx.stack([1, 2])\nlayers[1](mx.zeros((2, 3)))\n")
    result = _mypy(tmp_path / "cache", path)
    errors = _by_line(result.stdout, ": error: ")
    assert set(errors) == {9, 10}, result.stdout
    assert errors[10] == "Linear expects last dimension 4, got 3 (shape (2, 3))  [numty-shape]", result.stdout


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


# Each MLX example of the README and the docs: the pages that show it, and its errors by line.
_DOCUMENTED = {
    "doc_model.py": (("README.md", "docs/index.md", "docs/guide/mlx.md"), {
        12: "matmul inner dimensions disagree: 128 vs 64  [numty-shape]",
        17: "MLX's matmul takes floats only: int32 and int32  [numty-shape]",
        18: "MLX takes no boolean index (shape (64, 10)): select with mx.where(mask, x, other)  [numty-axis]",
    }),
    "doc_first.py": (("docs/get-started.md",), {
        5: "matmul inner dimensions disagree: 784 vs 10  [numty-shape]",
    }),
    "doc_cnn.py": (("docs/guide/layers.md",), {
        21: "Conv2d expects last dimension 1, got 28 (shape (8, 1, 28, 28))  [numty-shape]",
        22: "MultiHeadAttention dims 64 is not a multiple of num_heads 6  [numty-shape]",
    }),
}


@pytest.mark.parametrize("name", sorted(_DOCUMENTED))
def test_documented_examples(tmp_path: Path, name: str) -> None:
    """The MLX examples of the README and the docs: the code and the errors, as the pages print them."""
    pages, expected = _DOCUMENTED[name]
    result = _mypy(tmp_path / "cache", FIXTURES / name)
    assert _by_line(result.stdout, ": error: ") == expected, result.stdout
    source = (FIXTURES / name).read_text()
    for page in pages:
        text = (ROOT / page).read_text()
        assert source in text, f"{page} no longer shows {name}"
        for line, message in expected.items():
            assert f":{line}: error: {message}" in text, (page, message)


def test_a_function_under_vmap(tmp_path: Path) -> None:
    """`mx.vmap(f)` takes a stack of what `f` takes, so neither has a shape."""
    result = _mypy(tmp_path / "cache", FIXTURES / "transforms.py")
    unknown = 'Revealed type is "numty.mlx.Array[Any, Any]"'
    assert _by_line(result.stdout, ": note: ") == {18: unknown, 19: unknown}, result.stdout
    assert _by_line(result.stdout, ": error: ") == {20: "Too many arguments  [call-arg]"}, result.stdout


def test_mlx_functions_as_values(tmp_path: Path) -> None:
    """A function of MLX that is a value keeps the return type of the stubs, the plain class."""
    result = _mypy(tmp_path / "cache", FIXTURES / "as_values.py")
    assert _by_line(result.stdout, ": note: ") == {
        19: 'Revealed type is "numty.mlx.Array[Any, Any]"'
    }, result.stdout
    errors = _by_line(result.stdout, ": error: ")
    assert sorted(errors) == [33], result.stdout
    assert errors[33].startswith('Argument 1 to "same" has incompatible type'), result.stdout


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


def test_linear_layer(tmp_path: Path) -> None:
    """`nn.Linear(784, 128)` carries its sizes: a call checks the last axis and gives the output size."""
    result = _mypy(tmp_path / "cache", FIXTURES / "doc_layers.py")
    errors = _by_line(result.stdout, ": error: ")
    assert errors == {
        17: "Linear expects last dimension 784, got 100 (shape (32, 100))  [numty-shape]",
        19: "Linear expects last dimension 64, got 128 (shape (8, 128))  [numty-shape]",
    }, result.stdout


@pytest.mark.parametrize("workers", ["0", "2"])
def test_a_caller_that_imports_no_mlx(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call reads the arrays of a callee from the cache, or from another process (`mypy -n`)."""
    (tmp_path / "lib.py").write_text('''\
import mlx.core as mx

from numty.mlx import F32


def lin(x: F32["b i"], w: F32["i o"]) -> F32["b o"]:
    return x @ w


def data() -> tuple[F32[3, 4], F32[5, 7]]:
    return mx.zeros((3, 4)), mx.zeros((5, 7))
''')
    use = tmp_path / "use.py"
    use.write_text('''\
from lib import *

x, w = data()
reveal_type(len(x))
try:
    lin(x, w)
except ValueError:
    print("raises")
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    cold = _mypy(tmp_path / "cache", use)
    use.write_text(use.read_text() + "# edit\n")
    warm = _mypy(tmp_path / "cache", use)
    assert "call-site shape conflict for 'i': 4 (argument 'x', axis 1) vs 5 (argument 'w', axis 0)" in cold.stdout
    assert 'Revealed type is "Literal[3]?"' in cold.stdout, cold.stdout
    assert warm.stdout == cold.stdout
    run = subprocess.run(
        [sys.executable, "-c", "reveal_type = print; exec(open('use.py').read())"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
    )
    assert run.stdout.split()[-1:] == ["raises"], run.stdout + run.stderr


@pytest.mark.parametrize("workers", ["0", "2"])
def test_mlx_array_annotation_in_a_worker(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mx.array` is read as numty's class in a process that did not parse the file."""
    path = tmp_path / "plain.py"
    path.write_text('''\
import mlx.core as mx

from numty.mlx import F32


def norm(x: F32["b k"]) -> F32["b k"]:
    return x


def f(x: mx.array) -> None:
    norm(x)
    reveal_type(x)
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    result = _mypy(tmp_path / "cache", path)
    assert "error" not in result.stdout and "numty.mlx.Array[Any, Any]" in result.stdout, result.stdout


def test_members_of_one_union_variable_pair(tmp_path: Path) -> None:
    result = _mypy(tmp_path, FIXTURES / "union_one_source.py")
    assert list(_by_line(result.stdout, "error: ")) == [19], result.stdout
    revealed = _by_line(result.stdout, "Revealed type is ")[17]
    assert "[D-1, D-1]" in revealed and "[D, D]" in revealed and "D-1, D]" not in revealed, result.stdout
