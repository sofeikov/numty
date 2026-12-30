"""The Array API standard: code written against `xp: Namespace`, checked by the solvers written for NumPy.

Three kinds of test:

- the oracle: expressions over arrays of the standard's thirteen element
  types and seven shapes are type-checked by numty and evaluated by
  array-api-strict, the standard's own reference. Where it returns an
  array, numty's type must have its shape and dtype or leave them open;
  where it raises, numty must report the line;
- the diagnostics, each with the same code written for NumPy, which must
  stay clean;
- the calls: a function written over `numty.array_api` arrays, called
  with those of each library.

array-api-strict is optional: without it the tests that evaluate are
skipped, and the others run. CI installs it for this file
(`uv run --extra array-api-strict --with jax pytest tests/test_array_api.py`).
"""

import importlib.util
import inspect
import os
import re
import subprocess
import sys
import warnings
from itertools import product
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from numty_plugin import _array_api as strict
from tests._mypy_cache import ensure_seeded_dir, get_seed_cache

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "array_api_fixtures"


def _array_api_seed() -> Path:
    imports = ["import numpy as np", "from numty.array_api import F64, Namespace"]
    if importlib.util.find_spec("array_api_strict") is not None:
        imports.append("import array_api_strict")
    if importlib.util.find_spec("jax") is not None:
        imports.append("import jax\nimport jax.numpy as jnp\nfrom numty.jax import F32 as _JF32")
    if importlib.util.find_spec("torch") is not None:
        imports.append("import torch\nfrom torch import nn\nfrom numty.torch import F32 as _TF32")
    if importlib.util.find_spec("mlx") is not None:
        imports.append("import mlx.core as mx\nimport mlx.nn as nn\nfrom numty.mlx import F32 as _MF32")
    return get_seed_cache("array-api", imports=imports)

# numty's heads by element type, and the shapes the expressions name by a letter.
HEADS = {
    "bool": "Bool", "int8": "I8", "int16": "I16", "int32": "I32", "int64": "I64", "uint8": "U8", "uint16": "U16",
    "uint32": "U32", "uint64": "U64", "float32": "F32", "float64": "F64", "complex64": "C64", "complex128": "C128",
}
SHAPES: dict[str, tuple[int, ...]] = {
    "m": (3, 3), "v": (3,), "z": (), "t": (2, 3, 4), "r": (3, 4), "o": (1, 3, 1), "e": (0, 3),
}
NAMES = {f"{letter}_{dtype}": (shape, dtype) for dtype in HEADS for letter, shape in SHAPES.items()}


def _mypy(folder: Path, *paths: Path, cache: str = "cache") -> str:
    ensure_seeded_dir(folder / cache, _array_api_seed())
    env = {**os.environ, "PYTHONPATH": str(ROOT), "NUMTY_DEBUG": "1"}
    done = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(folder / cache), "--hide-error-context",
         "--config-file", str(ROOT / "mypy.ini"), *map(str, paths)],
        cwd=folder, env=env, capture_output=True, text=True, timeout=900,
    )
    assert done.returncode in (0, 1), done.stdout + done.stderr
    assert not done.stderr, done.stderr
    return done.stdout


def _check(folder: Path, source: str, name: str = "case") -> tuple[dict[int, str], dict[int, list[str]], str]:
    """The reveals and the errors of a file, by line, and mypy's whole answer."""
    path = folder / f"{name}.py"
    path.write_text(source)
    stdout = _mypy(folder, path)
    reveals: dict[int, str] = {}
    errors: dict[int, list[str]] = {}
    for text in stdout.splitlines():
        if ": error: " in text:
            errors.setdefault(int(text.split(":")[1]), []).append(text.split(": error: ", 1)[1])
        elif "Revealed type is" in text:
            reveals[int(text.split(":")[1])] = text.split("Revealed type is", 1)[1].strip().strip('"')
    return reveals, errors, stdout


# --- The oracle ---------------------------------------------------------------


def _split(text: str) -> list[str]:
    """The arguments of a bracketed type, split at its own commas."""
    out, depth, start = [], 0, 0
    for i, char in enumerate(text):
        depth += (char in "[(") - (char in "])")
        if char == "," and not depth:
            out.append(text[start:i].strip())
            start = i + 1
    return [*out, text[start:].strip()] if text[start:].strip() else out


_WIDTH = r"_(\d+)Bit"


def _dtype_is(claimed: str, name: str) -> bool:
    """Whether a revealed dtype is the element type `name`, or leaves it open."""
    if claimed == "Any":
        return True
    inner = claimed.removeprefix("dtype[").removesuffix("]")
    if inner in ("Any", name) or inner.startswith("bool[") and name == "bool":
        return True
    family = re.match(r"(floating|complexfloating|signedinteger|unsignedinteger)\[(.*)\]$", inner)
    if family is None:
        return False
    word = {"floating": "float", "complexfloating": "complex", "signedinteger": "int", "unsignedinteger": "uint"}
    kind = word[family.group(1)]
    if family.group(2) == "Any":
        return re.match(rf"{kind}\d", name) is not None
    bits = int(cast("re.Match[str]", re.match(_WIDTH, family.group(2))).group(1)) * (2 if kind == "complex" else 1)
    return name == f"{kind}{bits}"


def _wrong(value: Any, claimed: str) -> str | None:
    """What a revealed type says that is not so of a value, None when all of it is."""
    claimed = claimed.replace("numty.array_api.", "").replace("numpy._typing._nbit_base.", "").replace("numpy.", "")
    if claimed == "Any":
        return None
    if isinstance(value, tuple):
        items = _split(claimed.removeprefix("tuple[").removesuffix("]"))
        if items and items[-1].startswith("fallback="):
            items.pop()
        if items == ["()"]:
            items = []
        if len(items) == 2 and items[1] == "...":
            items = [items[0]] * len(value)
        if len(items) != len(value):
            return f"{len(items)} items, not {len(value)}"
        return next((found for a, b in zip(value, items) if (found := _wrong(a, b))), None)
    if isinstance(value, list):
        item = claimed.removeprefix("list[").removesuffix("]")
        return next((found for a in value if (found := _wrong(a, item))), None)
    if not hasattr(value, "dtype"):
        literal = re.match(r"Literal\[(.*)\]\??$", claimed)
        return None if literal is None or literal.group(1) == str(value) else f"{claimed}, not {value}"
    if not claimed.startswith("Array["):
        return f"{claimed}, not an array"
    shape, dtype = _split(claimed.removeprefix("Array[").removesuffix("]"))
    if shape != "Any":
        sizes = [] if shape == "tuple[()]" else _split(shape.removeprefix("tuple[").removesuffix("]"))
        known = [int(found.group(1)) if (found := re.match(r"Literal\[(\d+)\]", s)) else None for s in sizes]
        if len(sizes) != len(value.shape) or any(a not in (None, b) for a, b in zip(known, value.shape)):
            return f"shape {shape}, not {value.shape}"
    name = str(value.dtype).rpartition(".")[2]
    return None if _dtype_is(dtype, name) else f"{dtype}, not {name}"


def _disagreements(folder: Path, exprs: list[str]) -> list[str]:
    """Where numty and array-api-strict answer an expression otherwise."""
    xp = pytest.importorskip("array_api_strict")
    lines = ["from numty.array_api import *", "def f(xp: Namespace,"]
    scope: dict[str, Any] = {"xp": xp}
    for name, (shape, dtype) in NAMES.items():
        lines.append(f"    {name}: {HEADS[dtype]}[{', '.join(map(str, shape)) or '()'}],")
        # An invertible matrix, so that a refusal is about the types and not the values.
        value = np.eye(3, dtype=dtype) if name.startswith("m_") else np.ones(shape, dtype=dtype)
        scope[name] = xp.asarray(value)
    lines.append(") -> None:")
    start = len(lines) + 1
    reveals, errors, stdout = _check(
        folder, "\n".join([*lines, *(f"    reveal_type({expr})" for expr in exprs)]) + "\n", "oracle"
    )
    found = []
    for line, expr in enumerate(exprs, start):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                value = eval(expr, dict(scope))  # noqa: S307
            except Exception as exc:  # noqa: BLE001 - TypeError, ValueError, IndexError, LinAlgError
                if line not in errors:
                    found.append(f"{expr}: array-api-strict raises {exc!r}, numty says {reveals.get(line)}")
                continue
        if line in errors:
            answer = getattr(value, "shape", value)
            found.append(f"{expr}: array-api-strict gives {answer}, numty reports {errors[line]}")
        elif (wrong := _wrong(value, reveals[line])) is not None:
            found.append(f"{expr}: numty says {wrong}")
    assert len(reveals) == len(exprs), stdout[-2000:]
    return found


_UNARY = """abs acos acosh asin asinh atan atanh bitwise_invert ceil conj cos cosh exp expm1 floor imag isfinite isinf
isnan log log10 log1p log2 logical_not negative positive real reciprocal round sign signbit sin sinh sqrt square tan
tanh trunc sort argsort sum prod mean std var max min all any argmax argmin count_nonzero nonzero diff tril triu flip
unique_values unique_all unique_counts unique_inverse zeros_like ones_like empty_like matrix_transpose unstack asarray
broadcast_arrays linalg.cholesky linalg.det linalg.diagonal linalg.eig linalg.eigh linalg.eigvals linalg.eigvalsh
linalg.inv linalg.matrix_norm linalg.matrix_rank linalg.matrix_transpose linalg.pinv linalg.qr linalg.slogdet linalg.svd
linalg.svdvals linalg.trace linalg.vector_norm fft.fft fft.ifft fft.rfft fft.irfft fft.hfft fft.ihfft fft.fftn fft.ifftn
fft.rfftn fft.irfftn fft.fftshift fft.ifftshift""".split()
# One array of each element type.
_BY_TYPE = [
    "xp.cumulative_sum(m_?, axis=0)", "xp.cumulative_prod(v_?)", "-m_?", "+m_?", "~m_?", "abs(m_?)", "m_? + 1",
    "m_? + 1.5", "m_? + 1j", "m_? + True", "1 - m_?", "2.0 / m_?", "m_? == 1", "m_? == 1.0", "m_? < 2", "m_? & 1",
    "m_? & True", "m_? ** 2", "m_? // 2", "m_? % 2", "m_? << 1", "2 ** m_?", "xp.clip(m_?, 0, 1)",
    "xp.clip(m_?, 0.0, 1.0)", "xp.clip(m_?, min=0)", "xp.clip(m_?, max=0.5)", "xp.where(m_bool, m_?, 0)",
    "xp.where(m_bool, m_?, 1.5)", "xp.where(m_bool, m_?, True)", "xp.where(m_?, m_int8, m_int8)", "xp.add(m_?, 1)",
    "xp.add(1.0, m_?)", "xp.maximum(m_?, 0)", "xp.linalg.matrix_power(m_?, 2)", "xp.full_like(m_?, 1)",
    "xp.sum(m_?, axis=1, keepdims=True)", "xp.sum(m_?, dtype=xp.float64)", "xp.linalg.svd(m_?).S",
]
# Every pair of element types.
_BY_PAIR = [
    "m_? + m_!", "m_? & m_!", "m_? ** m_!", "m_? // m_!", "m_? == m_!", "m_? < m_!", "m_? @ m_!", "m_? << m_!",
    "xp.logical_and(m_?, m_!)", "xp.atan2(m_?, m_!)", "xp.maximum(m_?, m_!)", "xp.nextafter(m_?, m_!)",
    "xp.divide(m_?, m_!)", "xp.matmul(m_?, m_!)", "xp.tensordot(m_?, m_!)", "xp.vecdot(m_?, m_!)",
    "xp.linalg.outer(v_?, v_!)", "xp.linalg.cross(m_?, m_!)", "xp.linalg.solve(m_?, m_!)", "xp.concat([m_?, m_!])",
    "xp.stack((m_?, m_!))", "xp.where(m_bool, m_?, m_!)", "xp.searchsorted(v_?, v_!)", "xp.isin(m_?, m_!)",
    "xp.clip(m_?, m_!)", "xp.astype(m_?, xp.!)", "xp.astype(m_?, m_!.dtype)", "xp.diff(m_?, prepend=m_!)",
    "xp.take(m_?, v_!, axis=0)", "v_?[v_!]", "xp.meshgrid(v_?, v_!)", "xp.take_along_axis(m_?, m_!)",
    "xp.repeat(v_?, v_!)", "m_?.__iadd__(m_!)", "xp.zeros_like(m_?, dtype=xp.!)", "xp.sum(m_?, dtype=xp.!)",
    "m_?.__setitem__(..., m_!)",
]


def test_element_types_are_array_api_strict_s(tmp_path: Path) -> None:
    """The element types each function and operator takes and gives, `_TAKES` included."""
    exprs = [f"xp.{name}(m_{dtype})" for name in _UNARY for dtype in HEADS]
    exprs += [expr.replace("?", dtype) for expr in _BY_TYPE for dtype in HEADS]
    exprs += [expr.replace("?", a).replace("!", b) for expr in _BY_PAIR for a, b in product(HEADS, HEADS)]
    assert not (found := _disagreements(tmp_path, exprs)), "\n".join(found)


_REDUCED = "sum prod mean std var max min all any count_nonzero".split()
_ONE_AXIS = "argmax argmin sort argsort flip cumulative_sum cumulative_prod diff squeeze unstack".split()
_SHAPED = [
    "?.T", "?.mT", "?.shape", "?.ndim", "?.size", "abs(?)", "list(?)", "[q for q in ?]", "xp.roll(?, 1)",
    "xp.roll(?, 1, axis=0)", "xp.expand_dims(?, axis=0)", "xp.expand_dims(?, axis=-1)", "xp.expand_dims(?, axis=3)",
    "xp.expand_dims(?, axis=(0, 1))", "xp.matrix_transpose(?)", "xp.reshape(?, (-1,))", "xp.reshape(?, (3, -1))",
    "xp.reshape(?, (4, 3))", "xp.permute_dims(?, (1, 0))", "xp.permute_dims(?, (2, 0, 1))", "xp.moveaxis(?, 0, -1)",
    "xp.moveaxis(?, (0, 1), (1, 0))", "xp.broadcast_to(?, (2, 3, 3))", "xp.broadcast_to(?, (3, 4))",
    "xp.repeat(?, 2)", "xp.repeat(?, 2, axis=0)", "xp.tile(?, (2, 1))", "xp.tile(?, (2,))", "xp.tril(?)",
    "xp.triu(?, k=1)", "xp.nonzero(?)", "xp.linalg.det(?)", "xp.linalg.inv(?)", "xp.linalg.qr(?)",
    "xp.linalg.qr(?, mode='complete')", "xp.linalg.svd(?)", "xp.linalg.svd(?, full_matrices=False)",
    "xp.linalg.svdvals(?)", "xp.linalg.pinv(?)", "xp.linalg.trace(?)", "xp.linalg.trace(?, offset=1)",
    "xp.linalg.diagonal(?)", "xp.linalg.diagonal(?, offset=1)", "xp.linalg.matrix_norm(?)",
    "xp.linalg.matrix_norm(?, keepdims=True)", "xp.linalg.matrix_norm(?, ord='nuc')", "xp.linalg.matrix_power(?, 3)",
    "xp.linalg.cholesky(?)", "xp.linalg.eigh(?)", "xp.linalg.eigvalsh(?)", "xp.linalg.slogdet(?)",
    "xp.linalg.vector_norm(?)", "xp.linalg.vector_norm(?, axis=-1, keepdims=True)", "xp.linalg.vector_norm(?, ord=1)",
    "xp.fft.rfft(?)", "xp.fft.rfft(?, n=6)", "xp.fft.rfft(?, axis=0)", "xp.fft.rfftn(?)", "xp.fft.fftshift(?)",
    "xp.fft.ihfft(?)", "xp.fft.fft(xp.astype(?, xp.complex128))", "xp.fft.irfft(xp.astype(?, xp.complex128))",
    "xp.unique_all(?)", "xp.unique_values(?)", "xp.meshgrid(?, ?)", "xp.meshgrid(?, ?, indexing='ij')",
    "xp.ones_like(?)", "xp.full_like(?, 2.0, dtype=xp.float32)", "xp.asarray(?, copy=True)",
    "xp.astype(?, xp.float32, copy=False)", "xp.take(?, xp.asarray([0, 0]))", "xp.where(? > 0, ?, 0.0)",
    "xp.sum(? * ?, axis=-1)", "xp.sum(?, axis=0, dtype=xp.float32)", "xp.squeeze(?, axis=(0, 2))", "xp.diff(?, n=2)",
    "xp.sort(?, descending=True, stable=False)", "xp.clip(?, 0.0, None)",
]
_PAIRED = [
    "? + !", "? @ !", "? == !", "xp.matmul(?, !)", "xp.tensordot(?, !, axes=1)", "xp.tensordot(?, !, axes=0)",
    "xp.tensordot(?, !, axes=((0,), (0,)))", "xp.vecdot(?, !)", "xp.vecdot(?, !, axis=-2)", "xp.vecdot(?, !, axis=0)",
    "xp.linalg.outer(?, !)", "xp.linalg.cross(?, !)", "xp.linalg.cross(?, !, axis=0)", "xp.linalg.solve(?, !)",
    "xp.concat([?, !])", "xp.concat([?, !], axis=1)", "xp.concat([?, !], axis=None)", "xp.stack([?, !])",
    "xp.stack([?, !], axis=-1)", "xp.where(m_bool, ?, !)", "xp.searchsorted(?, !)", "xp.maximum(?, !)",
    "xp.broadcast_arrays(?, !)", "xp.meshgrid(?, !)",
]


def test_shapes_are_array_api_strict_s(tmp_path: Path) -> None:
    """The shapes each function gives, and those it refuses."""
    arrays = [f"{letter}_float64" for letter in SHAPES]
    exprs = [f"xp.{name}({a})" for name in _REDUCED + _ONE_AXIS for a in arrays]
    exprs += [f"xp.{name}({a}, axis={k})" for name in _REDUCED + _ONE_AXIS for a in arrays for k in (0, 1, -1, 2, -3)]
    exprs += [f"xp.{name}({a}, axis={k})" for name in _REDUCED for a in arrays for k in ("(0, 1)", "(0, 2)", "()")]
    exprs += [f"xp.{name}({a}, axis=1, keepdims=True)" for name in _REDUCED for a in arrays]
    exprs += [f"xp.{name}({a}, keepdims=True)" for name in _REDUCED for a in arrays]
    exprs += [expr.replace("?", a) for expr in _SHAPED for a in arrays]
    exprs += [expr.replace("?", a).replace("!", b) for expr in _PAIRED for a, b in product(arrays, arrays)]
    assert not (found := _disagreements(tmp_path, exprs)), "\n".join(found)


_KEYS = """0|-1|1|2|5|-4|:|1:|:2|:3|:9|1:9|-1:|-9:|::2|::-1|2::-1|:-1|0:0|...|None|True|False|[0, 1]|[0]|(0,)|()|(0, 1)
0, 0|0, :|:, 0|0, 0, 0|0, 0, 0, 0|:, :|:, :, :|..., 0|0, ...|..., None|None, ...|None, :|None, :, :|:, None, :
:, None, :, :|:, :, None|..., None, None|..., ...|0, None, ...|:, 0:2|1, ::2|:, :5|:, -1|:, [0, 1]|0.5|'a'
v_int64[0], ...|range(2)|slice(None), 0|I|I, ...|I, :|:, I|I, I|I, 0|I, None|m_bool|m_bool, 0|m_bool, ...|..., m_bool
v_bool|v_bool, ...|:, v_bool|t_bool|J|J, J|I, J|z_int64|z_int64, z_int64|z_int64, :|:, z_int64, z_int64|z_float64
z_bool""".replace("\n", "|").split("|")


def test_keys_are_array_api_strict_s(tmp_path: Path) -> None:
    """The keys an array is read and written by."""
    exprs = []
    for key in _KEYS:
        text = re.sub(r"\bI\b", "xp.asarray([0, 1], dtype=xp.int64)", key)
        text = re.sub(r"\bJ\b", "xp.ones((2, 2), dtype=xp.int64)", text)
        exprs += [f"{letter}_float64[{text}]" for letter in SHAPES]
        if ":" not in key and key != "()":
            exprs += [f"{letter}_float64.__setitem__(({text}), 1.0)" for letter in SHAPES]
    assert not (found := _disagreements(tmp_path, exprs)), "\n".join(found)


def test_namespace_is_the_standard_s() -> None:
    """`Namespace` has the names array-api-strict has, and no other."""
    xp = pytest.importorskip("array_api_strict")
    stub = (ROOT / "numty" / "_array_api.pyi").read_text()

    def members(name: str) -> set[str]:
        body = stub.split(f"class {name}", 1)[1].split("\nclass ", 1)[0]
        return set(re.findall(r"^    (?:def )?(\w+)[(:]", body, re.MULTILINE))

    products = members("_Products")
    own = {"Device", "ArrayAPIStrictFlags", "__version__"}  # and its flags: array-api-strict's, not the standard's
    main = {name for name in xp.__all__ if name not in own and "strict_flags" not in name}
    assert members("ArrayAPI") | products == main
    assert members("LinalgAPI") | products == {*xp.linalg.__all__, "eig", "eigvals"}
    assert members("FftAPI") == set(xp.fft.__all__)


def test_twins_are_numpy_s_functions() -> None:
    """Each function of the standard is solved as a NumPy function that exists, by NumPy's names of its arguments."""
    for op, twin in strict._FUNCTIONS.items():
        found: Any = np
        for part in twin.numpy.split("."):
            found = getattr(found, part)
        names = list(inspect.signature(found).parameters)
        assert tuple(names[:len(twin.formals)]) == twin.formals, (op, names)
        assert set(twin.renames.values()) <= set(names), (op, names)


# --- The diagnostics, each beside the NumPy code that stays clean -----------------


# `xp` code the standard refuses, and the error; the same with `np` runs.
REFUSED = {
    # Indexing.
    "x[0]": "the Array API asks for '...' where a key names fewer axes than the array has (shape (3, 4))  [numty-axis]",
    "x[[0, 1], ...]": "the Array API indexes by arrays, not by a list, a tuple or a range  [numty-axis]",
    "x[True]": "the Array API takes no bool as an index; a bool array with no axes is a mask  [numty-axis]",
    "x[i, :]": "the Array API takes index arrays beside integers and None only (shape (3, 4))  [numty-axis]",
    "x[:, u > 0]": "[numty-axis]",
    "x[:9, :]": "[numty-axis]",
    "x.__setitem__((i, i), 0.0)": "the Array API writes to an array by no index array",
    "[row for row in x]": "the Array API iterates over no array of more than one axis (shape (3, 4))",
    "s.T": "the Array API's x.T takes a matrix (shape (2, 3, 4))",
    # Arguments NumPy has a default for, or more of.
    "xp.squeeze(o)": "[numty-axis]",
    "xp.linalg.outer(x, x)": "[numty-shape]",
    "xp.vecdot(x, x, axis=0)": "[numty-axis]",
    "xp.take(x, i)": "the Array API's take needs axis= for an array of other than one axis (shape (3, 4))",
    "xp.take(x, k[:, 0:2], axis=0)": "the Array API's take takes indices of one axis, got shape (3, 2)  [numty-axis]",
    "xp.take(x, i[0], axis=0)": "the Array API's take takes indices of one axis, got shape ()  [numty-axis]",
    "xp.zeros_like(x, shape=(2,))": "[call-arg]",
    "xp.asarray([x[0, 0], xp.max(x)])": "the Array API's asarray takes no list of arrays: use xp.stack  [numty-shape]",
    "xp.asarray((x, x), dtype=x.dtype)": "the Array API's asarray takes no list of arrays: use xp.stack",
    "sum(x)": "the Array API iterates over no array of more than one axis (shape (3, 4)): use xp.unstack(x)",
    "tuple(x)": "the Array API iterates over no array of more than one axis (shape (3, 4))",
    # Element types.
    "k + f": "the Array API promotes no int64 with float32 in add: convert one with xp.astype  [numty-shape]",
    "k / k": "the Array API's divide takes floating-point arrays, got int64: convert it with xp.astype  [numty-shape]",
    "xp.mean(k)": "the Array API's mean takes floating-point arrays, got int64: convert it with xp.astype",
    "b + b": "the Array API's add takes numeric arrays, got bool: convert it with xp.astype  [numty-shape]",
    "xp.sum(b)": "the Array API's sum takes numeric arrays, got bool: convert it with xp.astype  [numty-shape]",
    "xp.sqrt(k)": "the Array API's sqrt takes floating-point arrays, got int64: convert it with xp.astype",
    "k + 1.5": "the Array API promotes no int64 with a Python float in add",
    "xp.concat([k, f])": "the Array API promotes no int64 with float32 in concat",
    "xp.where(b, 1, 0)": "the Array API's where takes an array: neither x1 nor x2 is one",
    "xp.result_type(x, k)": "the Array API promotes no float64 with int64 in result_type",
    "x / xp.count_nonzero(b)": "the Array API's divide takes floating-point arrays, got a signed integer type",
    "xp.arange(len('ab'), dtype=xp.int64) / 2": "the Array API's divide takes floating-point arrays, got int64",
    "xp.sort(b)": "the Array API's sort takes real numeric arrays, got bool",
    # Functions the standard does not have.
    "xp.dot(x, u)": '"Namespace" has no attribute "dot"  [attr-defined]',
    "xp.pad(x, 1)": '"Namespace" has no attribute "pad"  [attr-defined]',
    "xp.nanmax(x)": '"Namespace" has no attribute "nanmax"',
    "xp.hstack([x, x])": '"Namespace" has no attribute "hstack"',
    "xp.vstack([x, x])": '"Namespace" has no attribute "vstack"',
    "x.sum()": 'has no attribute "sum"  [attr-defined]',
}
_ARGUMENTS = (
    "x: F64[3, 4], s: F64[2, 3, 4], o: F64[1, 3, 1], u: F64[4], i: I64[3], k: I64[3, 4], f: F32[3, 4], b: Bool[3, 4]"
)


def test_each_refusal_and_its_numpy_twin(tmp_path: Path) -> None:
    """The standard's refusal is reported for `xp`, and the same code for NumPy is clean."""
    portable = ["from numty.array_api import *", f"def f(xp: Namespace, {_ARGUMENTS}) -> None:"]
    _, errors, stdout = _check(tmp_path, "\n".join([*portable, *(f"    {expr}" for expr in REFUSED)]) + "\n")
    for line, (expr, message) in enumerate(REFUSED.items(), len(portable) + 1):
        assert len(errors.get(line, [])) == 1 and message in errors[line][0], (expr, message, errors.get(line))
    assert len(errors) == len(REFUSED), stdout
    numpy = ["import numpy as np", "from numty import *", f"def f({_ARGUMENTS}) -> None:"]
    twins = [_numpy(expr) for expr in REFUSED]
    _, errors, stdout = _check(tmp_path, "\n".join([*numpy, *(f"    {expr}" for expr in twins)]) + "\n", "twin")
    assert not errors, stdout


def _numpy(expr: str) -> str:
    # NumPy's `outer` is the one that flattens. NumPy's stubs give `vecdot` no axis=, so its call goes through `Any`.
    named = expr.replace("xp.linalg.outer", "np.outer").replace("xp.vecdot(", "getattr(np, 'vecdot')(")
    return named.replace("xp.", "np.")


def _arguments(module: Any) -> dict[str, Any]:
    float64, int64, float32 = module.float64, module.int64, module.float32
    return {
        "x": module.ones((3, 4), dtype=float64), "s": module.ones((2, 3, 4), dtype=float64),
        "o": module.ones((1, 3, 1), dtype=float64), "u": module.ones((4,), dtype=float64),
        "i": module.ones((3,), dtype=int64), "k": module.ones((3, 4), dtype=int64),
        "f": module.ones((3, 4), dtype=float32), "b": module.ones((3, 4), dtype=module.bool),
    }


@pytest.mark.parametrize("expr", REFUSED)
def test_refusals_at_runtime(expr: str) -> None:
    """array-api-strict raises where numty reports, and NumPy runs the same code."""
    eval(_numpy(expr), {"np": np, **_arguments(np)})  # noqa: S307
    xp = pytest.importorskip("array_api_strict")
    with pytest.raises((TypeError, ValueError, IndexError, AttributeError)):
        eval(expr, {"xp": xp, **_arguments(xp)})  # noqa: S307


# The same, where NumPy raises too or has no such argument.
REFUSED_BY_NUMPY = {
    "xp.isdtype(x.dtype, 'floating')": "the Array API has no kind 'floating': its kinds are bool, signed integer, ",
    "xp.isdtype(x.dtype, ('bool', 'float'))": "the Array API has no kind 'float'",
    "xp.finfo(k.dtype)": "the Array API's finfo takes a floating-point type, got int64  [numty-shape]",
    "xp.iinfo(x.dtype)": "the Array API's iinfo takes an integer type, got float64  [numty-shape]",
    "xp.broadcast_shapes((2, 3), (2, 2))": "broadcast shapes disagree at trailing axis 0: 3 vs 2",
    "xp.fft.fftfreq(5, dtype=xp.complex64)": "fftfreq makes a real floating-point array, not complex64  [numty-shape]",
    "max(x)": "the Array API iterates over no array of more than one axis (shape (3, 4))",
    "sorted(x)": "the Array API iterates over no array of more than one axis (shape (3, 4))",
}


def test_refusals_numpy_shares(tmp_path: Path) -> None:
    source = ["from numty.array_api import *", f"def f(xp: Namespace, {_ARGUMENTS}) -> None:"]
    _, errors, stdout = _check(tmp_path, "\n".join([*source, *(f"    {expr}" for expr in REFUSED_BY_NUMPY)]) + "\n")
    for line, (expr, message) in enumerate(REFUSED_BY_NUMPY.items(), len(source) + 1):
        assert len(errors.get(line, [])) == 1 and message in errors[line][0], (expr, message, errors.get(line))
    assert len(errors) == len(REFUSED_BY_NUMPY), stdout
    xp = pytest.importorskip("array_api_strict")
    for expr in REFUSED_BY_NUMPY:
        with pytest.raises((TypeError, ValueError)):
            eval(expr, {"xp": xp, **_arguments(xp)})  # noqa: S307


def test_float16_is_no_element_type(tmp_path: Path) -> None:
    source = (
        "import numpy as np\n"
        "from numty.array_api import Arr, Namespace\n"
        "def f(xp: Namespace, x: Arr[np.float16, 3], y: Arr[np.float32, 3]) -> None:\n"
        "    xp.zeros(3, dtype=xp.float16)\n"
    )
    _, errors, stdout = _check(tmp_path, source)
    assert sorted(errors) == [3, 4], stdout
    assert errors[3][0].startswith("the Array API has no float16: its types are bool, int8, "), stdout
    assert errors[3][0].endswith("[numty-annotation]") and "[attr-defined]" in errors[4][0], stdout


# --- What numty must know -----------------------------------------------------


KNOWN = {
    "x + x": "tuple[n, k], numpy.float64",
    "x @ x.mT": "tuple[n, n], numpy.float64",
    "x.T": "tuple[k, n], numpy.float64",
    "x[0, ...]": "tuple[k], numpy.float64",
    "x[:, None, :]": "tuple[n, Literal[1], k], numpy.float64",
    "x[:, 1:]": "tuple[n, k-1], numpy.float64",
    "x > 0": "tuple[n, k], numpy.bool[bool]",
    "xp.max(x, axis=1, keepdims=True)": "tuple[n, Literal[1]], numpy.float64",
    "xp.sum(x)": "tuple[()], numpy.float64",
    "xp.concat([x, x])": "tuple[2*n, k], numpy.float64",
    "xp.permute_dims(x, (1, 0))": "tuple[k, n], numpy.float64",
    "xp.pow(x, 2)": "tuple[n, k], numpy.float64",
    "xp.vecdot(x, x)": "tuple[n], numpy.float64",
    "xp.linalg.inv(x.T @ x)": "tuple[k, k], numpy.float64",
    "xp.linalg.svd(x, full_matrices=False).S": "tuple[min(k, n)], numpy.float64",
    "xp.reshape(x, (x.shape[0] * x.shape[1],))": "tuple[k*n], numpy.float64",
    "xp.zeros((x.shape[1], 2), dtype=x.dtype)": "tuple[k, Literal[2]], numpy.float64",
    "xp.astype(x > 0, xp.int64)": "tuple[n, k], numpy.signedinteger[numpy._typing._nbit_base._64Bit]",
    # What the standard leaves to the library is open: float64 on NumPy, float32 on torch.
    "xp.zeros((2, 3))": "tuple[Literal[2], Literal[3]], Any",
    "xp.arange(x.shape[0])": "tuple[n], Any",
    "xp.argmax(x, axis=1)": "tuple[n], numpy.signedinteger[Any]",
    "xp.arange(m)": "tuple[int], Any",
    "xp.arange(m, dtype=xp.float64)": "tuple[int], numpy.float64",
    "xp.linspace(0.0, 1.0, m, dtype=x.dtype)": "tuple[int], numpy.float64",
    "xp.fft.rfftfreq(m, dtype=xp.float64)": "tuple[int], numpy.float64",
    "xp.fft.fftfreq(5, dtype=xp.float64)": "tuple[Literal[5]], numpy.float64",
    "xp.count_nonzero(x)": "tuple[()], numpy.signedinteger[Any]",
    "xp.count_nonzero(x, axis=(0, 1), keepdims=True)": "tuple[Literal[1], Literal[1]], numpy.signedinteger[Any]",
    "xp.sum(c)": "tuple[()], numpy.signedinteger[Any]",
    "xp.sum(x, dtype={'a': xp.float32, 'b': xp.int64}[s])": "tuple[()], Any",
    "xp.sum(c, axis=0)": "tuple[k], numpy.signedinteger[Any]",
}


def test_known_types(tmp_path: Path) -> None:
    """The oracle lets a type be open where numty knows nothing: these it must know."""
    head = [
        "from numty.array_api import F64, I32, Namespace",
        "def f(xp: Namespace, x: F64['n k'], c: I32['n k'], m: int, s: str) -> None:",
    ]
    reveals, errors, stdout = _check(tmp_path, "\n".join([*head, *(f"    reveal_type({e})" for e in KNOWN)]) + "\n")
    assert not errors, stdout
    for line, (expr, want) in enumerate(KNOWN.items(), 3):
        got = re.sub(r"numpy\.dtype\[(.*)\]\]$", r"\1]", reveals[line])
        assert got == f"numty.array_api.Array[{want}]", (expr, reveals[line])


# Code as portable libraries write it: nothing to report.
CLEAN = """\
from __future__ import annotations

import functools
import itertools
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from numty.array_api import Arr, Array, Bool, F64, Floating, I64, Integer, Namespace

n = TypeVar("n", bound=int)
k = TypeVar("k", bound=int)
m = TypeVar("m", bound=int)
DT = TypeVar("DT", np.float32, np.float64)


def softmax(xp: Namespace, x: Floating["n k"], axis: int = -1) -> Floating["n k"]:
    e = xp.exp(x - xp.max(x, axis=axis, keepdims=True))
    return e / xp.sum(e, axis=axis, keepdims=True)


def standardize(xp: Namespace, x: F64["n k"]) -> F64["n k"]:
    sd = xp.std(x, axis=0, correction=1.0)
    return (x - xp.mean(x, axis=0)) / xp.where(sd == 0.0, 1.0, sd)


def distances(a: F64["n k"], b: F64["m k"]) -> F64["n m"]:
    xp = a.__array_namespace__()
    d = xp.vecdot(a, a)[:, None] + xp.vecdot(b, b)[None, :] - 2 * (a @ b.T)
    return xp.sqrt(xp.maximum(d, xp.asarray(0.0, dtype=d.dtype)))


def total(xp: Namespace, x: F64["n k"]) -> F64[k]:
    out = xp.zeros((x.shape[1],), dtype=x.dtype, device=x.device)
    for i in range(x.shape[0]):
        out += x[i, :]
        out = out + x[i, ...]
    return out


def weighted(xp: Namespace, x: F64["n k"], w: F64[n] | None = None) -> F64[k]:
    if w is None:
        return xp.mean(x, axis=0)
    return xp.sum(x * w[:, None], axis=0) / xp.sum(w)


def generic(xp: Namespace, x: Array[Any, Any], y: Array[Any, Any]) -> Array[Any, Any]:
    z = x + y * x[0] - xp.mean(x)
    if x.ndim == 2 and xp.isdtype(x.dtype, "real floating"):
        z = xp.reshape(z, (-1,))
    return xp.concat([z, x, y], axis=0)


def doubled(x: Arr[DT, n, k]) -> Arr[DT, n, k]:
    return x * 2.0 + x


def numbers(xp: Namespace, x: F64["n k"], y: I64[n], c: Integer["n k"]) -> float:
    eps = xp.finfo(x.dtype).eps
    low, high = xp.min(x), xp.max(x)
    x[0, 0] = low
    x[:, 1] = 0.0
    x[x < 0.0] = 0.0
    x *= 2.0
    first, second = xp.unstack(xp.asarray([1.0, 2.0]))
    if xp.any(xp.isnan(x)) or not xp.all(xp.isfinite(x)):
        return 0.0
    for value in y:
        eps += float(value)
    odd = c % 2 == 1
    picked = x[odd]
    ranked = xp.take_along_axis(x, xp.argsort(x, axis=1), axis=1)
    onehot = xp.take(xp.eye(10), y, axis=0)
    shifted = xp.astype(y, xp.float64) / 2 + 2 ** xp.astype(y, xp.float64)
    grid = xp.meshgrid(x[0, :], x[:, 0], indexing="ij")
    return float(high - low) + eps + int(y[0]) + float(xp.pi) + float(xp.sum(ranked))


def builtins(xp: Namespace, x: F64["n k"], parts: list[Array[Any, Any]]) -> float:
    low, high = xp.min(x), xp.max(x)
    ranked = sorted([high, low])
    largest = max(low, high)
    area = math.prod([low, high])
    both = functools.reduce(operator.add, [x, x]) + sum(parts) + pow(x, 2)
    cumulative = list(itertools.accumulate([low, high]))
    return math.sqrt(largest) + sum(float(row) for row in x[:, 0]) + min(0.0, float(ranked[0]))


def tables(xp: Namespace, x: F64["n k"], y: Array[Any, Any], name: str) -> None:
    wide = {xp.float32: xp.complex64, xp.float64: xp.complex128}
    xp.zeros(3, dtype=wide[x.dtype])
    xp.empty_like(x, dtype={"float32": xp.float32, "float64": xp.float64}.get(name, xp.float64))
    for dtype in [xp.float32, xp.int64]:
        xp.astype(x, dtype)
    if xp.isdtype(x.dtype, name) or xp.isdtype(y.dtype, ("integral", xp.bool)):
        xp.finfo(y.dtype), xp.iinfo(y.dtype), xp.finfo(xp.complex64), xp.result_type(x, 1.0, xp.float32)


def by_row(xp: Namespace, x: F64["n k"], f: Callable[[F64[k]], F64[()]]) -> F64[n]:
    return xp.stack([f(row) for row in xp.unstack(x)])


def by_column(xp: Namespace, x: F64["n k"]) -> F64[k]:
    columns = xp.unstack(x, axis=-1)
    return xp.stack([xp.sum(column) for column in columns])


def grid(xp: Namespace, x: F64["n k"], count: int) -> F64[m]:
    parts = xp.asarray([1.0, float(x[0, 0])]), xp.asarray(x), xp.asarray([x.shape[0], count])
    if max(x.shape) > 3 or sum(x[0, :]) > max(xp.min(x), xp.max(x)):
        return xp.linspace(0.0, 1.0, count, dtype=xp.float64)
    return xp.arange(count, dtype=xp.float64)


@dataclass
class Layer:
    xp: Namespace
    w: F64[Any, Any]

    def __call__(self, x: F64["n k"]) -> F64[n, Any]:
        return self.xp.matmul(x, self.w)
"""


def test_portable_code_is_clean(tmp_path: Path) -> None:
    _, errors, stdout = _check(tmp_path, CLEAN)
    assert not errors, stdout


def test_wrong_shapes_are_reported(tmp_path: Path) -> None:
    """The shape errors are NumPy's: a product, a broadcast, a declared result."""
    source = (
        "from numty.array_api import *\n"
        "def f(xp: Namespace, x: F64['n k'], w: F64[784, 10], v: F64[100]) -> F64['n k']:\n"
        "    w @ w\n"
        "    w + v\n"
        "    xp.sum(w, axis=2)\n"
        "    xp.reshape(w, (7, 7))\n"
        "    return x.T\n"
    )
    _, errors, stdout = _check(tmp_path, source)
    assert {line: found[0].rpartition("  ")[2] for line, found in errors.items()} == {
        3: "[numty-shape]", 4: "[numty-broadcast]", 5: "[numty-axis]", 6: "[numty-shape]", 7: "[return-value]",
    }, stdout


# --- Calls with the arrays of a library ---------------------------------------


PORTABLE = """\
from numty.array_api import F64, Arr, Floating, Namespace, batch, features
from typing import TypeVar
import numpy as np
DT = TypeVar("DT", bound=np.generic)

def norms(xp: Namespace, x: Floating[batch, features]) -> Floating[batch]:
    return xp.sqrt(xp.sum(x * x, axis=1))

def gram(x: Arr[DT, batch, features]) -> Arr[DT, features, features]:
    return x.mT @ x

def total(xp: Namespace, x: Floating[batch, features]) -> Floating[()]:
    return xp.sum(x)

def ones(xp: Namespace, n: int) -> F64["m 2"]:
    return xp.ones((n, 2), dtype=xp.float64)

class Model:
    def __init__(self, xp: Namespace) -> None:
        self.xp = xp
    def __call__(self, x: Floating[batch, features]) -> Floating[batch]:
        return norms(self.xp, x)
"""


@pytest.mark.parametrize(("module", "make", "array"), [
    ("numpy", "np.zeros((3, 4))", "numpy.ndarray"),
    ("jax.numpy", "np.zeros((3, 4))", "numty.jax.Array"),
    ("torch", "np.zeros((3, 4))", "numty.torch.Tensor"),
    ("mlx.core", "np.zeros((3, 4))", "numty.mlx.Array"),
])
def test_calls_give_the_caller_s_arrays(tmp_path: Path, module: str, make: str, array: str) -> None:
    """The result is an array of the library whose array was given, with the sizes worked out."""
    pytest.importorskip(module)
    (tmp_path / "portable.py").write_text(PORTABLE)
    source = (
        f"import {module} as np\nfrom portable import Model, gram, norms, ones, total\n"
        f"x = {make}\n"
        "reveal_type(norms(np, x))\n"
        "reveal_type(gram(x))\n"
        "reveal_type(ones(np, 3))\n"
        "reveal_type(Model(np)(x))\n"
        "reveal_type(total(np, x))\n"
        "norms(np, x[0])\n"
        "norms(3, x)\n"
        "np.sqrt(norms(np, x))\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert reveals[4].startswith(f"{array}[tuple[Literal[3]], numpy.dtype["), stdout
    assert reveals[5].startswith(f"{array}[tuple[Literal[4], Literal[4]], numpy.dtype["), stdout
    assert reveals[6].startswith(f"{array}[tuple[?m@"), stdout
    assert reveals[6].endswith(", Literal[2]], numpy.dtype[numpy.float64]]"), stdout
    assert reveals[7].startswith(f"{array}[tuple[Literal[3]], numpy.dtype["), stdout
    # NumPy's `sum` of a whole array is a scalar, which the declaration does not say.
    assert reveals[8] == "Any" if module == "numpy" else reveals[8].startswith(f"{array}[tuple[()], "), stdout
    assert sorted(errors) == [9, 10] and all("[arg-type]" in errors[line][0] for line in errors), stdout


@pytest.mark.parametrize(("module", "head", "dtype"), [
    ("numpy", "numty", "F64"), ("jax.numpy", "numty.jax", "F32"), ("torch", "numty.torch", "F32"),
])
def test_partial_and_callbacks(tmp_path: Path, module: str, head: str, dtype: str) -> None:
    """`partial(f, np)` and a function given as an argument are typed with the caller's arrays."""
    pytest.importorskip(module)
    source = (
        f"from functools import partial\nfrom typing import Callable\nimport {module} as np\n"
        f"from {head} import {dtype} as Own, features\n"
        f"from numty.array_api import {dtype} as Real, Namespace, batch\n"
        "def total(xp: Namespace, x: Real[batch, features]) -> Real[batch]:\n    return xp.sum(x, axis=1)\n"
        "def solve(\n    xp: Namespace, fun: Callable[[Real[features]], Real[features]], x: Real[features]\n"
        ") -> Real[features]:\n"
        "    return x - fun(x)\n"
        "def grad(v: Own[features]) -> Own[features]:\n    return 2 * v\n"
        "def wrong(v: Own[features, 2]) -> Own[features, 2]:\n    return v\n"
        "a = np.zeros(4)\n"
        "summed = partial(total, np)\n"
        "reveal_type(summed(a[None, :]))\n"
        "summed(a)\n"
        "reveal_type(solve(np, grad, a))\n"
        "solve(np, lambda v: np.sin(v), a).mean()\n"
        "solve(np, wrong, a)\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    array = {"numpy": "numpy.ndarray", "jax.numpy": "numty.jax.Array", "torch": "numty.torch.Tensor"}[module]
    assert reveals[18].startswith(f"{array}[tuple[Literal[1]], "), stdout
    assert reveals[20].startswith(f"{array}[tuple[Literal[4]], "), stdout
    assert sorted(errors) == [19, 22], stdout


def test_torch_and_mlx_arrays_fit_the_protocol(tmp_path: Path) -> None:
    """An annotated name takes an array of each library, and its sizes are compared."""
    pytest.importorskip("torch")
    pytest.importorskip("mlx.core")
    source = (
        "import numpy as np\nimport torch\nimport mlx.core as mx\n"
        "from numty.array_api import F32, F64\n"
        "a: F64[3, 4] = torch.ones(3, 4).double()\n"
        "b: F32[3, 4] = mx.zeros((3, 4))\n"
        "c: F64[3, 4] = np.zeros((3, 4))\n"
        "d: F64[3, 5] = torch.ones(3, 4).double()\n"
        "e: F32[3, 5] = mx.zeros((3, 4))\n"
        "f: F64[5] = np.zeros(3)\n"
        "g: F32[3] = np.zeros(3)\n"
        "def dtype(x: F64[3]) -> None:\n    reveal_type(x.dtype)\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert reveals[13] == "numpy.dtype[numpy.float64]", stdout
    assert sorted(errors) == [8, 9, 10, 11], stdout


def test_named_tuple_fields(tmp_path: Path) -> None:
    """The field of a result has the array its tuple holds."""
    source = (
        "from typing import Any, NamedTuple\nimport numpy as np\n"
        "from numty.array_api import Array, F64, Namespace, batch\n"
        "class Result(NamedTuple):\n    stat: Array[Any, Any]\n    size: int\n"
        "def test(xp: Namespace, x: F64[batch, 4]) -> Result:\n    return Result(xp.mean(x), 3)\n"
        "r = test(np, np.ones((3, 4)))\n"
        "np.sum(r.stat) + r.size\n"
        "reveal_type(r.stat)\n"
        "reveal_type(r.size)\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert not errors and reveals[11].startswith("numpy.ndarray[") and reveals[12] == "int", stdout


def test_notes_are_the_standard_s_functions(tmp_path: Path) -> None:
    """A repair is written with the function's own name of its namespace, or not at all."""
    source = (
        "from numty.array_api import F64, Namespace, batch, features\n"
        "def turned(ns: Namespace, x: F64['n k p']) -> F64['k p n']:\n    return x\n"
        "def merged(x: F64['n k p']) -> F64['n k*p']:\n"
        "    space = x.__array_namespace__()\n    y = space.exp(x)\n    return y\n"
        "def swapped(ns: Namespace, x: F64['n k'], w: F64['n m']) -> F64['k m']:\n    return ns.matmul(x, w)\n"
        "def nameless(x: F64['n k'], w: F64['n m']) -> F64['k m']:\n    return x @ w\n"
        "def column(ns: Namespace, x: F64[batch]) -> F64[1, batch]:\n    return x\n"
    )
    _, errors, stdout = _check(tmp_path, source)
    notes = {int(line.split(":")[1]): line.partition("note: ")[2] for line in stdout.splitlines() if " gives (" in line}
    assert notes == {
        3: "ns.permute_dims(x, (1, 2, 0)) gives (k, p, n), the declared shape",
        7: "space.reshape(y, (y.shape[0], -1)) gives (n, k*p), the declared shape",
        9: "ns.moveaxis(x, (-2, -1), (-1, -2)) in place of x gives (k, m), the declared shape",
        13: "ns.expand_dims(x, axis=0) gives (1, batch), the declared shape",
    }, stdout
    assert set(errors) == {3, 7, 9, 11, 13}, stdout


def test_calls_of_unread_arrays_are_open(tmp_path: Path) -> None:
    """An array class with no shape in its type (array-api-strict's, CuPy's) is taken, and the result is `Any`."""
    (tmp_path / "portable.py").write_text(PORTABLE)
    source = (
        "from typing import Any\nfrom portable import gram, norms\nimport portable\n"
        "class Theirs:\n"
        "    @property\n    def shape(self) -> tuple[int, ...]: return (3,)\n"
        "    @property\n    def dtype(self) -> Any: return None\n"
        "def f(x: Theirs) -> None:\n"
        "    reveal_type(norms(portable, x))\n"
        "    reveal_type(gram(x))\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert not errors and set(reveals.values()) == {"Any"}, stdout


def test_calls_with_a_numpy_scalar(tmp_path: Path) -> None:
    """`F64[()]` takes what `np.sum(x)` returns, and a matrix does not."""
    source = (
        "import numpy as np\n"
        "from numty.array_api import F64, Namespace\n"
        "def add(xp: Namespace, x: F64['n k'], s: F64[()]) -> F64['n k']:\n    return x + s\n"
        "a = np.zeros((3, 4))\n"
        "reveal_type(add(np, a, np.sum(a)))\n"
        "add(np, np.sum(a), np.sum(a))\n"
        "def inner(xp: Namespace, x: F64['n k']) -> None:\n    reveal_type(add(xp, x, xp.sum(x)))\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert reveals[6] == "numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.float64]]", stdout
    assert reveals[9] == "numty.array_api.Array[tuple[n, k], numpy.dtype[numpy.float64]]", stdout
    assert sorted(errors) == [7], stdout


def test_calls_after_a_cached_run(tmp_path: Path) -> None:
    """The caller's library is found when mypy reads the portable module from its cache."""
    (tmp_path / "portable.py").write_text(PORTABLE)
    path = tmp_path / "caller.py"
    path.write_text("import numpy as np\nfrom portable import norms\n")
    _mypy(tmp_path, path)
    path.write_text(path.read_text() + "reveal_type(norms(np, np.zeros((3, 4))))\n")
    assert "numpy.ndarray[tuple[Literal[3]], numpy.dtype[numpy.floating[Any]]]" in _mypy(tmp_path, path)


def test_module_functions_of_array_api_strict(tmp_path: Path) -> None:
    """`import array_api_strict as xp`: its functions take the arrays annotated with numty's heads."""
    pytest.importorskip("array_api_strict")
    source = (
        "import array_api_strict as xp\n"
        "from numty.array_api import F64, I64\n"
        "from typing import TypeVar\n"
        "k = TypeVar('k', bound=int)\n"
        "def f(x: F64['n k'], y: I64[3], w: F64[3, 4]) -> F64[k]:\n"
        "    reveal_type(xp.concat([x, x]))\n"
        "    xp.sqrt(y)\n"
        "    xp.sum(w, axis=3)\n"
        "    return xp.sqrt(xp.sum(x * x, axis=0))\n"
        "a = xp.zeros((3, 4))\n"
        "reveal_type(xp.sum(a, axis=0))\n"
        "def center(x: F64['n k']) -> F64['n k']:\n"
        "    out = xp.zeros(x.shape, dtype=x.dtype)\n"
        "    if not xp.isdtype(x.dtype, 'real floating') or xp.finfo(x.dtype).eps > 1:\n"
        "        raise TypeError\n"
        "    reveal_type(xp.concat([xp.zeros((1, x.shape[1]), dtype=xp.float64), x], axis=0))\n"
        "    out[...] = x - xp.mean(x, axis=0)\n"
        "    return out\n"
        "center(xp.zeros((3, 4), dtype=xp.float64))\n"
    )
    reveals, errors, stdout = _check(tmp_path, source)
    assert reveals[6] == "numty.array_api.Array[tuple[2*n, k], numpy.dtype[numpy.float64]]", stdout
    # Its own arrays hold no shape, and stay its own.
    assert reveals[11] == "array_api_strict._array_object.Array", stdout
    assert reveals[16] == "numty.array_api.Array[tuple[n+1, k], numpy.dtype[numpy.float64]]", stdout
    assert sorted(errors) == [7, 8], stdout


def test_reveal_guard(tmp_path: Path) -> None:
    source = (
        "from numty.array_api import F64, Namespace, reveal_guard\n"
        "def f(xp: Namespace, x: F64['n k'], w: F64['m j']) -> None:\n"
        "    xp.permute_dims(xp.matmul(x, w), (1, 0))\n"
        "reveal_guard(f)\n"
    )
    assert "case.py:4: note: guard for f: k == m" in _check(tmp_path, source)[2]


# --- numty_infer --------------------------------------------------------------


UNANNOTATED = """\
import numpy as np
from numty.array_api import Array, Namespace


def standardize(xp: Namespace, x):
    return (x - xp.mean(x, axis=0)) / xp.std(x, axis=0)


def softmax(x, w):
    xp = x.__array_namespace__()
    e = xp.exp(xp.matmul(x, w))
    return e / xp.sum(e, axis=1, keepdims=True)


def joined(xp: Namespace, x, y):
    return xp.permute_dims(xp.concat([x, y], axis=0), (1, 0))


def labels(xp: Namespace, x):
    return xp.argmax(x, axis=1)


def largest(xp: Namespace, x):
    return xp.max(x)


def counts(xp: Namespace, x):
    return xp.sum(x, axis=0)


def product(xp: Namespace, x: Array, w: Array) -> Array:
    return x.mT @ w


def row(xp: Namespace, x):
    return x[0]


def numpys(x):
    return np.sum(x, axis=0)
"""
_CALLER = """\
import numpy as np
from lib import counts, joined, labels, largest, numpys, product, row, softmax, standardize

x = np.zeros((5, 3), dtype=np.float32)
softmax(standardize(np, x), np.zeros((3, 2), dtype=np.float32))
joined(np, x, x)
labels(np, x)
largest(np, x)
counts(np, np.zeros((5, 3), dtype=np.int32))
product(np, x, x)
row(np, x)
numpys(x)
"""


def _infer(*args: str) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(
        [sys.executable, "-m", "numty_infer", *args], cwd=ROOT, capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done


def test_infer(tmp_path: Path) -> None:
    """numty_infer finds the portable functions of a file, and annotates them by the standard's rules."""
    (tmp_path / "lib.py").write_text(UNANNOTATED)
    (tmp_path / "main.py").write_text(_CALLER)
    _infer(str(tmp_path), "--in-place", "--refine")
    source = (tmp_path / "lib.py").read_text()
    head = "_numty_array_api."
    signatures = [line.replace(head, "") for line in source.splitlines() if line.startswith("def ")]
    assert signatures == [
        'def standardize(xp: Namespace, x: F32["n m"]) -> F32["n m"]:',
        'def softmax(x: F32["n m"], w: F32["m k"]) -> F32["n k"]:',
        'def joined(xp: Namespace, x: F32["n m"], y: F32["k m"]) -> F32["m n+k"]:',
        'def labels(xp: Namespace, x: F32["n m"]) -> Integer[n]:',
        'def largest(xp: Namespace, x: F32["n m"]) -> F32[()]:',
        'def counts(xp: Namespace, x: I32["n m"]) -> Integer[m]:',
        'def product(xp: Namespace, x: F32["n m"], w: F32["n k"]) -> F32["m k"]:',
        "def row(xp: Namespace, x):",  # the standard has no partial key
        'def numpys(x: F32["n m"]) -> F32[m]:',
    ], source
    stdout = _mypy(tmp_path, tmp_path / "main.py", tmp_path / "lib.py")
    assert "Success" in stdout, stdout


def test_infer_stubs(tmp_path: Path) -> None:
    """The stub imports the `Namespace` its signatures name."""
    source = UNANNOTATED.partition("def product")[0]
    (tmp_path / "lib.py").write_text(source)
    _infer(str(tmp_path / "lib.py"), "--default-dtype", "F64", "--no-harvest", "--stubs", str(tmp_path / "stubs"))
    names = tmp_path / "ranks.py"
    names.write_text(source.replace("    return xp.argmax", "    n, k = x.shape\n    return xp.argmax"))
    _infer(str(names), "--default-dtype", "F64", "--no-harvest", "--stubs", str(tmp_path / "stubs"))
    stub = tmp_path / "stubs" / "ranks.pyi"
    assert 'def labels(xp: Namespace, x: F64["n k"]) -> Integer[n]: ...' in stub.read_text()
    assert "from numty.array_api import Array, Namespace\n" in stub.read_text()
    assert "Success" in _mypy(tmp_path, stub)


def test_infer_reads_the_module(tmp_path: Path) -> None:
    """`import array_api_strict as xp` is a namespace too, and an unannotated `xp` parameter is not."""
    source = (
        "import array_api_strict as xp\n\n\n"
        "def norms(x):\n    n, k = x.shape\n    return xp.sqrt(xp.sum(x * x, axis=1))\n\n\n"
        "def cupy_style(xp, x):\n    n, k = x.shape\n    return xp.sum(x, axis=1)\n"
    )
    path = tmp_path / "strict.py"
    path.write_text(source)
    _infer(str(path), "--default-dtype", "F64", "--in-place")
    text = path.read_text()
    assert 'F64["n k"]) -> ' in text.split("def norms", 1)[1].splitlines()[0], text
    assert "->" not in text.split("def cupy_style", 1)[1].splitlines()[0], text
    pytest.importorskip("array_api_strict")
    assert "Success" in _mypy(tmp_path, path), text


def test_infer_keeps_an_xp_parameter_apart(tmp_path: Path) -> None:
    """A NumPy function with a parameter `xp` stays a NumPy function beside `import array_api_strict as xp`."""
    path = tmp_path / "mixed.py"
    path.write_text(
        "import numpy as np\nimport array_api_strict as xp\n\n\n"
        "def mean(x, xp=None):\n    n, k = x.shape\n    return np.mean(x, axis=0)\n\n\n"
        "def best(x, xp=np):\n    n, k = x.shape\n    return np.argmax(x, axis=0)\n"
    )
    _infer(str(path), "--default-dtype", "F64", "--no-harvest", "--in-place")
    text = path.read_text()
    assert "from numty import F64, Intp\n" in text and "array_api import" not in text, text
    assert 'def mean(x: F64["n k"], xp=None) -> F64[k]:' in text, text


def test_infer_reads_include_initial(tmp_path: Path) -> None:
    """`include_initial=True` makes the axis one longer: no return is written for it."""
    path = tmp_path / "sums.py"
    call = "def {0}(xp: Namespace, x):\n    n, k = x.shape\n    return xp.cumulative_sum(x, axis=1{1})\n"
    path.write_text("from numty.array_api import Namespace\n" + "".join(
        call.format(name, more) for name, more in [
            ("one_more", ", include_initial=True"), ("as_asked", ", include_initial=k > 3"),
            ("same", ", include_initial=False"), ("plain", ""),
        ]
    ))
    _infer(str(path), "--default-dtype", "F64", "--no-harvest", "--in-place")
    found = dict(re.findall(r"^def (\w+)\(.*?\)(.*):$", path.read_text(), re.MULTILINE))
    assert found == {"one_more": "", "as_asked": "", "same": ' -> F64["n k"]', "plain": ' -> F64["n k"]'}


def test_infer_a_helper_of_numpy_and_portable_code(tmp_path: Path) -> None:
    """A helper that names no library, called from both, takes the arrays of any."""
    (tmp_path / "lib.py").write_text(
        "import numpy as np\n"
        "def helper(x):\n    n, k = x.shape\n    return x * 2\n"
        "def center(x):\n    xp = x.__array_namespace__()\n    n, k = x.shape\n"
        "    return helper(x) - xp.mean(x, axis=0)\n"
        "def rows(x):\n    n, k = x.shape\n    return np.mean(x, axis=1)\n"
    )
    (tmp_path / "main.py").write_text(
        "import numpy as np\nfrom lib import center, helper, rows\n"
        "x = np.zeros((3, 4))\nrows(helper(x))\ncenter(x)\n"
    )
    _infer(str(tmp_path), "--verify", "--in-place")
    text = (tmp_path / "lib.py").read_text()
    assert 'def helper(x: _numty_array_api.F64["n k"]) -> _numty_array_api.F64["n k"]:' in text, text
    assert 'def rows(x: F64["n k"]) -> F64[n]:' in text, text


def test_infer_stubs_of_two_libraries(tmp_path: Path) -> None:
    """The stub qualifies the second library's heads, and finds a `Namespace` for type checkers only."""
    path = tmp_path / "both.py"
    path.write_text(
        "from __future__ import annotations\nfrom typing import TYPE_CHECKING\nimport numpy as np\n"
        "if TYPE_CHECKING:\n    from numty.array_api import Namespace\n"
        "def center(xp: 'Namespace | None', x):\n    n, k = x.shape\n    return x - xp.mean(x, axis=0)\n"
        "def ours(x):\n    n, k = x.shape\n    return x - np.mean(x, axis=0)\n"
    )
    _infer(str(path), "--default-dtype", "F64", "--no-harvest", "--stubs", str(tmp_path / "stubs"))
    stub = tmp_path / "stubs" / "both.pyi"
    text = stub.read_text()
    assert 'x: _numty_array_api.F64["n k"]) -> _numty_array_api.F64["n k"]: ...' in text, text
    assert 'def ours(x: F64["n k"]) -> F64["n k"]: ...' in text, text
    assert "Success" in _mypy(tmp_path, stub), text


# --- At runtime ---------------------------------------------------------------


def test_runtime_annotations() -> None:
    """The annotations are evaluated by nothing they name: any library's arrays match them."""
    from numty.array_api import F32, F64, Arr, Array, Bool, Floating, Integer, Namespace

    assert cast(Any, F64)["n k"] is F64
    x = np.zeros((2, 3))
    assert isinstance(x, F64) and isinstance(x, Floating) and isinstance(x, Array) and isinstance(x, Arr)
    assert not isinstance(x, F32) and not isinstance(x, Integer) and not isinstance(3.0, Array)
    assert isinstance(np.zeros(2, dtype=bool), Bool) and isinstance(np.arange(3), Integer)
    assert isinstance(np, Namespace) and not isinstance(3, Namespace)
    for name in (Array, Namespace, F64):
        with pytest.raises(TypeError, match="not a constructor"):
            cast(Any, name)()


def test_runtime_of_the_portable_module(tmp_path: Path) -> None:
    """The module the call tests check runs, on NumPy and on array-api-strict."""
    scope: dict[str, Any] = {}
    exec(PORTABLE, scope)  # noqa: S102
    assert scope["norms"](np, np.ones((3, 4))).tolist() == [2.0, 2.0, 2.0]
    assert scope["Model"](np)(np.ones((3, 4))).shape == (3,)
    xp = pytest.importorskip("array_api_strict")
    x = xp.ones((3, 4))
    assert scope["norms"](xp, x).shape == (3,) and scope["gram"](x).shape == (4, 4)
    assert scope["total"](xp, x).shape == () and scope["ones"](xp, 3).shape == (3, 2)


# Each example of the README and the docs: the pages that show it, and its errors by line.
_DOCUMENTED = {
    "doc_model.py": (("README.md", "docs/index.md", "docs/guide/array-api.md"), {
        10: "the Array API asks for '...' where a key names fewer axes than the array has (shape (n, k))  [numty-axis]",
        11: "the Array API's divide takes floating-point arrays, got int64: convert it with xp.astype  [numty-shape]",
        12: '"Namespace" has no attribute "dot"  [attr-defined]',
    }),
}


@pytest.mark.parametrize("name", sorted(_DOCUMENTED))
def test_documented_examples(tmp_path: Path, name: str) -> None:
    """The examples of the README and the docs: the code and the errors, as the pages print them."""
    pages, expected = _DOCUMENTED[name]
    source = (FIXTURES / name).read_text()
    _, errors, stdout = _check(tmp_path, source, "model")
    for line, message in expected.items():
        assert errors[line] == [message], stdout
    for page in pages:
        text = (ROOT / page).read_text()
        assert source in text, f"{page} no longer shows {name}"
        for shown in stdout.splitlines()[:-1]:
            assert shown.replace(str(tmp_path) + "/", "") in text, (page, shown)
