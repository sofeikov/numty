"""Tests and NumPy runtime fixtures for function size guards (issue #551).

Every fixture pins:
1. the exact guard computed by ``guard_for_source`` (and ``reveal_guard`` under mypy);
2. live NumPy execution of the original function at sizes where the guard holds
   (succeeds — and shares memory under ``no_copy``) and where it fails (raises
   or copies);
3. the ``numty_codmod --guards`` (and ``--no-copy``) output: plain Python with
   zero ``numty`` imports, idempotent, raising ``ValueError`` at every failing
   size even under ``python -O``, and matching the original at every passing size.
"""
from __future__ import annotations

import ast
import importlib.util
import itertools
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shaperules as sr

from numty import reveal_guard
from numty_codmod import codemod_source
from numty_infer._guards import guard_for_source
from tests._mypy_cache import get_seed_cache, worker_cache

ROOT = Path(__file__).resolve().parent.parent

HAS_JAX = importlib.util.find_spec("jax") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _guards_cache(disable_names: bool) -> Path:
    cfg = "[mypy]\nplugins = numty_plugin\nallow_redefinition = True\n"
    key = "guards-nonames" if disable_names else "guards"
    if disable_names:
        cfg += "disable_error_code = numty-names\n"
    imports = ["import numpy as np", "from numty import F64"]
    if HAS_TORCH:
        imports.append("import torch\nfrom numty.torch import F32 as _TF32")
    if HAS_JAX:
        imports.append("import jax\nimport jax.numpy as jnp\nfrom numty.jax import F32 as _JF32")
    seed = get_seed_cache(key, imports=imports, config_text=cfg)
    return worker_cache(key, seed)


def _run_mypy(tmp_path: Path, code: str, *, disable_names: bool = False) -> subprocess.CompletedProcess[str]:
    target = tmp_path / "case.py"
    target.write_text(code, encoding="utf-8")
    cfg = tmp_path / "mypy.ini"
    lines = ["[mypy]", "plugins = numty_plugin", "allow_redefinition = True"]
    if disable_names:
        lines.append("disable_error_code = numty-names")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cache = _guards_cache(disable_names)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(cfg),
            "--cache-dir",
            str(cache),
            "--no-error-summary",
            str(target),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )


def _strip_numty_imports(src: str) -> str:
    """Prove the codemod's guarded function runs with zero ``numty`` imports."""
    kept = [
        line
        for line in src.splitlines()
        if not line.lstrip().startswith(("from numty", "import numty"))
    ]
    return "from __future__ import annotations\n" + "\n".join(kept) + "\n"


def _exec_func(src: str, func_name: str) -> Any:
    ns: dict[str, Any] = {}
    exec(compile(src, "<fixture>", "exec"), ns)
    return ns[func_name]


@dataclass(frozen=True)
class GuardFixture:
    name: str
    src: str
    func_name: str
    expected_guard: str
    pass_shapes: tuple[tuple[tuple[int, ...], ...], ...]
    fail_shapes: tuple[tuple[tuple[int, ...], ...], ...]
    no_copy: bool = False


NUMPY_FIXTURES: tuple[GuardFixture, ...] = (
    GuardFixture(
        name="reshape_and_matmul",
        src="""\
import numpy as np
from numty import F64


def split_project(x: F64["a b"], y: F64["c d"]):
    r = x.reshape(x.shape[0], 4, -1)
    return r @ y
""",
        func_name="split_project",
        expected_guard="a >= 1 and c == b//4 and b % 4 == 0",
        pass_shapes=(
            ((2, 8), (2, 3)),
            ((1, 4), (1, 5)),
            ((3, 0), (0, 2)),
        ),
        fail_shapes=(
            ((0, 8), (2, 3)),   # a == 0: -1 cannot be inferred
            ((2, 6), (1, 3)),   # b % 4 != 0
            ((2, 8), (3, 3)),   # b//4 != c
        ),
    ),
    GuardFixture(
        name="div_eq_and_min",
        src="""\
import numpy as np
from numty import F64


def reduce_pairs(x: F64["a b"], y: F64["c d"]):
    m = np.min(x, axis=0)
    r = x.reshape(-1, 4, x.shape[1])
    s = x.reshape(x.shape[0], 2, -1)
    return s @ y + m[0] + np.sum(r, axis=(0, 1))[0]
""",
        func_name="reduce_pairs",
        expected_guard="a >= 1 and b >= 1 and c == b//2 and a % 4 == 0 and b % 2 == 0",
        pass_shapes=(
            ((4, 6), (3, 2)),
            ((8, 2), (1, 5)),
        ),
        fail_shapes=(
            ((0, 6), (3, 2)),   # min on empty axis
            ((4, 0), (0, 2)),   # m[0] on empty b
            ((5, 6), (3, 2)),   # a % 4 != 0
            ((4, 3), (1, 2)),   # b % 2 != 0
            ((4, 6), (4, 2)),   # b//2 != c
        ),
    ),
    GuardFixture(
        name="min_nonempty",
        src="""\
import numpy as np
from numty import F64


def col_min(x: F64["a b"]):
    return np.min(x, axis=0)
""",
        func_name="col_min",
        expected_guard="a >= 1",
        pass_shapes=(
            ((1, 3),),
            ((5, 0),),
        ),
        fail_shapes=(
            ((0, 3),),
        ),
    ),
    GuardFixture(
        name="diff_then_index",
        src="""\
import numpy as np
from numty import F64


def first_delta(x: F64["n"]):
    d = np.diff(x)
    return d[0]
""",
        func_name="first_delta",
        expected_guard="n >= 2",
        pass_shapes=(
            ((2,),),
            ((10,),),
        ),
        fail_shapes=(
            ((0,),),
            ((1,),),
        ),
    ),
    GuardFixture(
        name="concatenate_axis1",
        src="""\
import numpy as np
from numty import F64


def join_cols(x: F64["a b"], y: F64["c d"]):
    return np.concatenate([x, y], axis=1)
""",
        func_name="join_cols",
        expected_guard="a == c",
        pass_shapes=(
            ((3, 2), (3, 5)),
            ((0, 1), (0, 4)),
        ),
        fail_shapes=(
            ((3, 2), (4, 5)),
        ),
    ),
    GuardFixture(
        name="clip_broadcast",
        src="""\
import numpy as np
from numty import F64


def clip_rows(x: F64["a b"], lo: F64["c"]):
    return np.clip(x, lo, None)
""",
        func_name="clip_rows",
        expected_guard="b == c or b == 1 or c == 1",
        pass_shapes=(
            ((2, 4), (4,)),
            ((2, 4), (1,)),
            ((2, 1), (5,)),
        ),
        fail_shapes=(
            ((2, 4), (3,)),
        ),
    ),
    GuardFixture(
        name="partition_kth",
        src="""\
import numpy as np
from numty import F64


def top3(x: F64["a b"]):
    return np.partition(x, 2, axis=1)
""",
        func_name="top3",
        expected_guard="a == 0 or b == 0 or b >= 3",
        pass_shapes=(
            ((2, 3),),
            ((0, 1),),
            ((2, 0),),
        ),
        fail_shapes=(
            ((2, 1),),
            ((2, 2),),
        ),
    ),
    GuardFixture(
        name="if_branch_conditional_guard",
        src="""\
import numpy as np
from numty import F64


def maybe_split(x: F64["a b"]):
    if x.shape[0] >= 2:
        return x.reshape(x.shape[0], 4, -1)
    return x
""",
        func_name="maybe_split",
        expected_guard="a <= 1 or b % 4 == 0",
        pass_shapes=(
            ((0, 3),),
            ((1, 5),),
            ((2, 8),),
            ((3, 0),),
        ),
        fail_shapes=(
            ((2, 5),),
            ((4, 6),),
        ),
    ),
    GuardFixture(
        name="no_copy_transpose_reshape",
        src="""\
import numpy as np
from numty import F64


def flat_view(x: F64["a b"]):
    return x.T.reshape(-1)
""",
        func_name="flat_view",
        expected_guard="a <= 1 or b <= 1",
        pass_shapes=(
            ((0, 3),),
            ((3, 0),),
            ((4, 1),),
            ((1, 4),),
            ((1, 1),),
        ),
        fail_shapes=(
            ((2, 3),),
            ((4, 2),),
        ),
        no_copy=True,
    ),
    GuardFixture(
        name="no_copy_transpose_ravel",
        src="""\
import numpy as np
from numty import F64


def ravel_view(x: F64["a b"]):
    return x.T.ravel()
""",
        func_name="ravel_view",
        expected_guard="a == 0 or a == 1 or b == 0 or b == 1",
        pass_shapes=(
            ((0, 4),),
            ((1, 5),),
            ((5, 1),),
        ),
        fail_shapes=(
            ((2, 2),),
            ((3, 4),),
        ),
        no_copy=True,
    ),
)


@pytest.mark.parametrize("fx", NUMPY_FIXTURES, ids=lambda f: f.name)
def test_fixture_guard_and_numpy_oracle(fx: GuardFixture) -> None:
    fg = guard_for_source(fx.src, fx.func_name, no_copy=fx.no_copy)
    assert fg is not None
    assert fg.complete is True, fg.incomplete_reasons
    assert fg.guard_str == fx.expected_guard

    orig_fn = _exec_func(_strip_numty_imports(fx.src), fx.func_name)

    # 1. Original function in live NumPy: passing shapes succeed (and stay a view under no_copy).
    for shapes in fx.pass_shapes:
        arrs = [np.zeros(s, dtype=np.float64) for s in shapes]
        out = orig_fn(*arrs)
        if fx.no_copy and arrs[0].size > 0:
            assert np.shares_memory(out, arrs[0]), f"expected view at shapes={shapes}"

    # 2. Original function in live NumPy: failing shapes raise or copy (under no_copy).
    for shapes in fx.fail_shapes:
        arrs = [np.zeros(s, dtype=np.float64) for s in shapes]
        if fx.no_copy:
            out = orig_fn(*arrs)
            assert not np.shares_memory(out, arrs[0]), f"expected copy at shapes={shapes}"
        else:
            with pytest.raises((ValueError, IndexError)):
                orig_fn(*arrs)

    # 3. Codemod output: inserts plain-Python guard, idempotent, zero numty runtime import.
    guarded_src, warnings = codemod_source(fx.src, guards=True, no_copy=fx.no_copy)
    assert any("inserted" in w for w in warnings), warnings
    assert "if not (" in guarded_src
    assert "raise ValueError(" in guarded_src

    # Idempotency: a second pass makes zero changes.
    second_src, second_warnings = codemod_source(guarded_src, guards=True, no_copy=fx.no_copy)
    assert second_src == guarded_src, second_src
    assert not any("inserted" in w for w in second_warnings), second_warnings

    # Execute guarded function with zero numty imports.
    guarded_fn = _exec_func(_strip_numty_imports(guarded_src), fx.func_name)
    for shapes in fx.pass_shapes:
        arrs = [np.zeros(s, dtype=np.float64) for s in shapes]
        np.testing.assert_array_equal(guarded_fn(*arrs), orig_fn(*arrs))
    for shapes in fx.fail_shapes:
        arrs = [np.zeros(s, dtype=np.float64) for s in shapes]
        with pytest.raises(ValueError, match="shape guard"):
            guarded_fn(*arrs)


# ---------------------------------------------------------------------------
# Every expression is read
# ---------------------------------------------------------------------------

def _agrees_with_run(src: str, no_copy: bool = False) -> tuple[str, str]:
    """The guard of ``f`` and why it is incomplete, after a run of ``f`` with each size from 0 to 3.

    A complete guard holds for the sizes that run, and with ``no_copy``
    give a view, and for no other.
    """
    found = guard_for_source(src, "f", no_copy=no_copy)
    assert found is not None
    names: dict[str, Any] = {}
    exec(_strip_numty_imports(src), names)
    make = names["torch"].ones if "torch" in names else np.ones
    shapes = [[sr.fmt_shape((size,)).strip("(),") for size in shape] for shape in found.param_shapes.values()]
    sizes = sorted({size for shape in shapes for size in shape})
    for values in itertools.product(range(4), repeat=len(sizes)):
        given = dict(zip(sizes, values))
        arrays = [make([given[size] for size in shape]) for shape in shapes]
        try:
            out = names["f"](*arrays)
            runs = not no_copy or out.size == 0 or np.shares_memory(out, arrays[0])
        except (ValueError, IndexError, RuntimeError, TypeError, ZeroDivisionError):
            runs = False
        if found.complete:
            assert runs == found.guard.holds(given), given
    return found.guard_str, "; ".join(found.incomplete_reasons)


@pytest.mark.parametrize(
    ("body", "guard", "why"),
    [
        ("return x @ y, x", "k == m", ""),
        ("return {'a': [x @ y]}", "k == m", ""),
        ("return f'{(x @ y).shape}'", "k == m", ""),
        ("print(x @ y, file=io.StringIO())", "k == m", ""),
        ("if (x @ y).sum() > 0:\n        return 1", "k == m", ""),
        ("assert (x @ y >= 0).all()", "k == m", ""),
        ("return [z, y] if (z := x @ y) is not None else y", "k == m", ""),
        ("if np.any(x < 0) or not np.isfinite(x).all():\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("if x is None or x.ndim != 2 or not isinstance(x, np.ndarray):\n        raise ValueError", "True", ""),
        ("return x.shape, len(x), [size for size in x.shape], [i for i in range(len(x))], x", "True", ""),
        ("return x @ y if x.shape[1] == y.shape[0] else x", "True", ""),
        ("z = x.max() if x.shape[0] > 0 and x.shape[1] > 0 else 0\n    return z", "True", ""),
        ("return x @ y if x.sum() < 0 else x", "k == m", "line 5: the test of `if` is not about sizes"),
        ("return x.sum() < 0 and x @ y", "True", "line 5: `x @ y` does not run at every call"),
        ("z = x @ y if x.sum() < 0 else x\n    return z", "True", "line 5: `x @ y` does not run at every call"),
        ("return [row.max() for row in x]", "True", "line 5: comprehension"),
        ("return [x[i] for i in range(2)]", "True", "line 5: comprehension"),
        # Tests about sizes, in more forms than a comparison of two of them.
        ("top = x.max() if x.size else 0.0\n    return x @ y", "k == m", ""),
        ("top = 0.0 if x.size == 0 else x.max()\n    return x @ y", "k == m", ""),
        ("top = x[0] if len(x) else None\n    return x @ y", "k == m", ""),
        ("if x.size > 0 and x[0, 0] > 100:\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("assert x.size == 0 or x.min() > -100\n    return x @ y", "k == m", ""),
        ("return x.max() if x.size else 0.0", "True", ""),
        ("return x[2] if x.size > 2 and 2 < len(x) < 9 else 0.0", "True", ""),
        ("filled = x.size > 0\n    return x.max() if filled and x.sum() > 0 else 0.0", "True", ""),
        ("return x[:, 0] if 0 not in x.shape else 0.0", "True", ""),
        ("return x.shape == y.shape and (x == y).all()", "True", ""),
        ("if x.shape != y.shape:\n        return 0\n    return x + y", "True", ""),
        ("return x[0] if x.ndim == 1 else x", "True", ""),
        ("return x[3] if x.size > 2 else 0.0", "m*n <= 2 or m == 0 or n == 0 or n >= 4", ""),
        ("return x.max() if len(x) and x.sum() > 0 else 0.0", "m >= 1", "line 5: the test of `if` is not about sizes"),
        ("top = x.max() if len(x) else 0.0\n    return top", "True", "line 5: `x.max()` does not run at every call"),
        # `bool`, `any` and `all` in a test.
        ("if bool(np.isnan(x).any()):\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("return bool((x @ y).sum())", "k == m", ""),
        ("return bool(x @ y)", "k == m", "line 5: bool"),
        ("if any(a.ndim != 2 for a in (x, y)):\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("if not all(isinstance(a, np.ndarray) for a in (x, y)):\n        raise ValueError", "True", ""),
        ("if any(np.isnan(a).any() for a in (x, y)):\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("if max(x.shape) > 9 or np.isnan(x).any():\n        raise ValueError\n    return x @ y", "k == m", ""),
        ("return any(a[0, 0] for a in (x,))", "True", "line 5: `x[0, 0]` does not run at every call"),
        ("return any(a for a in (x, y))", "True", "line 5: any"),
        ("return sum([x, y]) is None", "True", "line 5: sum"),
        # One of two arrays, and a tuple of arrays.
        ("x = -x if x.sum() < 0 else x\n    return x @ y", "k == m", ""),
        ("z = x if x.sum() < 0 else x * 2\n    return z @ y", "k == m", ""),
        ("return (x if x.sum() < 0 else y)[0]", "True", "line 5: the shape of `x if x.sum() < 0 else y` is not known"),
        ("z = x if x.sum() < 0 else y\n    return z, z.shape", "True", ""),
        ("z = x if x.sum() < 0 else y\n    return z.reshape(2, -1)", "True", "line 6: the shape of `z` is not known"),
        ("z = (x, y)\n    return z[0]", "True", ""),
        ("z = (x, y)\n    return z[0][0]", "True", "line 6: the shape of `z[0]` is not known"),
        ("z, w = x, y\n    return z[0]", "n >= 1", ""),
        ("return np.r_[x[0], y[0]]", "k >= 1 and n >= 1", "line 5: `np.r_[x[0], y[0]]`"),
        # A function defined in this one.
        ("def h():\n        return x @ y\n    return h()", "k == m", ""),
        ("h = lambda: x @ y\n    return h() + h().sum()", "k == m", ""),
        ("h = lambda: x @ y\n    x = x.T\n    return h()", "k == n", ""),
        ("if x.shape[1] == y.shape[0]:\n        h = lambda: x @ y\n        return h()", "True", ""),
        ("h = lambda: x @ y\n    if x.shape[0] == 2:\n        return h()", "k == m or n != 2", ""),
        ("def h(z=x @ y):\n        return z\n    return h()", "k == m", ""),
        ("h = lambda z=x @ y: z\n    return h()", "k == m", ""),
        ("def h():\n        return np.tanh(x)\n    return h() @ y", "k == m", ""),
        ("def h():\n        z = x @ y\n        return z\n    return h()", "True", "line 8: h"),
        ("def h(i):\n        return x[i]\n    return h(0)", "True", "line 7: h"),
        ("def h(x):\n        return x + 1\n    return h(0)", "True", ""),
        ("def h():\n        return x @ y\n    return y", "True", ""),
        ("def h():\n        return x @ y\n    h = dict\n    return h()", "True", ""),
        ("def h():\n        yield x @ y\n    return h()", "True", ""),
        # Writes.
        ("x[:] = y", "(k == n or k == 1) and (m == p or p == 1)", ""),
        ("x[0] = y[0]", "k >= 1 and n >= 1 and (m == p or p == 1)", ""),
        ("x[0] += y[0]", "k >= 1 and n >= 1 and (m == p or p == 1)", ""),
        ("x[0], x[1] = 1, 2", "n >= 2", ""),
        ("x[x < 0] = 0\n    x[:2] = np.nan\n    x[:, 0] *= 2", "m >= 1", ""),
        ("out = np.zeros((x.shape[0], 3))\n    out[:, 0] = x[:, 0]\n    return out", "m >= 1", ""),
        ("x[0] = y", "n >= 1", "line 5: `x[0]`"),
        ("x[len(y):] = 0", "True", ""),
        ("x[len(y):] = y", "True", "line 5: dynamic indexing"),
        ("x[np.isnan(x)] = x.sum()\n    return x @ y", "k == m", ""),
        ("x[1:] = x.sum()\n    x[:2] -= y.sum()\n    return x @ y", "k == m", ""),
        ("x[1:] = y[0]", "k >= 1 and (m == p or p == 1)", ""),
        ("x[np.isnan(x)] = x.sum(axis=0)", "True", "line 5: dynamic indexing"),
        ("x[1:] = y", "True", "line 5: `x[1:]`"),
        # Weights and masks.
        ("return np.average(x, axis=1, weights=y[0])", "k >= 1 and m == p and m >= 1", ""),
        ("return np.average(x, 1, y[0])", "k >= 1 and m == p and m >= 1", ""),
        ("return np.average(x, weights=y)", "k == n and m == p and m >= 1 and n >= 1", ""),
        ("return np.average(x, axis=(0, 1), weights=y)", "True", "line 5: np.average"),
        ("return np.sum(x, axis=1, where=y > 0)", "(k == n or k == 1) and (m == p or p == 1)", ""),
        ("return x.sum(axis=1, where=y[:, :, None] > 0)", "False", ""),
        (
            "return np.exp(x, where=y > 0)",
            "(k == n or k == 1 or n == 1) and (m == p or m == 1 or p == 1)",
            "",
        ),
    ],
)
def test_every_expression_is_read(body: str, guard: str, why: str) -> None:
    src = f"import io\nimport numpy as np\nfrom numty import F64\ndef f(x: F64['n m'], y: F64['k p']):\n    {body}\n"
    assert _agrees_with_run(src) == (guard, why)


@pytest.mark.parametrize(
    ("value", "guard", "why"),
    [
        ("x.ravel(order='F')", "m == 0 or m == 1 or n == 0 or n == 1", ""),
        ("np.ravel(x, 'F')", "m == 0 or m == 1 or n == 0 or n == 1", ""),
        ("x.reshape(-1, order='F')", "m <= 1 or n <= 1", ""),
        ("np.reshape(x, -1, order='F')", "m <= 1 or n <= 1", ""),
        ("x.T.ravel(order='F')", "True", ""),
        ("x.ravel('C')", "True", ""),
        ("x.ravel(order='A')", "True", "line 3: x.ravel"),
        ("(-x if x.sum() < 0 else x).reshape(-1)", "True", ""),
        ("(-x.T if x.sum() < 0 else x.T).reshape(-1)", "True", "line 3: reshape"),
    ],
)
def test_no_copy_in_the_order_of_fortran(value: str, guard: str, why: str) -> None:
    src = f"import numpy as np\ndef f(x: F64['n m']):\n    return {value}\n"
    assert _agrees_with_run(src, no_copy=True) == (guard, why)
    without = guard_for_source(src, "f")
    assert without is not None and without.complete


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.parametrize(
    ("value", "guard", "view"),
    [
        ("x.view(x.shape[0], -1)", "b >= 1", ""),
        ("x.transpose(1, 2).view(x.shape[0], -1)", "b >= 1", "view"),
        ("(x.transpose(1, 2) + 1).view(-1)", "True", "view"),
        ("x.transpose(1, 2).clone().view(-1)", "True", "view"),
        ("(x.transpose(1, 2) - y).view(-1)", "((n == 1 or n == m) and (m == 1 or m == n)) or m == 1 or n == 1", "view"),
        ("x.transpose(1, 2).contiguous().view(x.shape[0], -1)", "b >= 1", ""),
        ("x.transpose(1, 2).reshape(-1).view(-1, 1)", "True", ""),
        ("(x.transpose(1, 2) @ x).view(-1)", "True", ""),
        ("x.transpose(1, 2).view(x.shape[0], x.shape[2], 1, x.shape[1])", "True", ""),
        ("x.permute(2, 0, 1).view(x.shape[2], -1)", "m >= 1", ""),
        ("x[:, 0:2].view(x.shape[0], -1)", "b >= 1", ""),
        ("x[:, :, 0:2].view(-1)", "True", "view"),
        ("(x[:, :, 0:2] + 1).view(-1)", "True", ""),
        ("torch.softmax(x.transpose(1, 2), dim=-1).view(-1)", "True", ""),
        ("x.transpose(1, 2).masked_fill(y.transpose(1, 2) > 9, 0.0).view(-1)", "True", ""),
        ("torch.relu(x.transpose(1, 2)).view(-1)", "True", "view"),
        ("(torch.relu(x) if x.sum() < 0 else x).view(-1)", "True", ""),
        ("(torch.relu(x) if x.sum() < 0 else x).mean(dim=0)", "True", ""),
        ("(torch.relu(x.transpose(1, 2)) if x.sum() < 0 else x.transpose(1, 2)).reshape(-1)", "True", ""),
        ("(torch.relu(x.transpose(1, 2)) if x.sum() < 0 else x.transpose(1, 2)).view(-1)", "True", "view"),
    ],
)
def test_a_view_of_a_tensor_that_is_not_contiguous(value: str, guard: str, view: str) -> None:
    src = f"import torch\ndef f(x: F64['b n m'], y: F64['b n m']):\n    return {value}\n"
    why = f"line 3: {view} of a tensor that is not contiguous" if view else ""
    assert _agrees_with_run(src) == (guard, why)


@pytest.mark.parametrize(
    ("body", "guard", "why"),
    [
        ("z = x @ y\n    return z + b if b is not None else z", "k == m", ""),
        ("return x @ y if b is None else (x @ y) @ b", "k == m", ""),
        ("z = x @ y\n    return b is not None and (z @ b).sum() > 0", "k == m", ""),
        ("if b is None:\n        return x\n    return y + b", "True", ""),
        ("return x if b is None else x @ b", "m == p", "line 5: the test of `if` is not about sizes"),
        ("return x if b is None and x.sum() < 0 else y + b", "True", "line 5: the shape of `b` is not known"),
    ],
)
@pytest.mark.parametrize("annotation", ["Optional[F64['p']]", "F64['p'] | None"])
def test_an_array_that_can_be_none(annotation: str, body: str, guard: str, why: str) -> None:
    src = (
        "from __future__ import annotations\nfrom typing import Optional\nfrom numty import F64\n"
        f"def f(x: F64['n m'], y: F64['k p'], b: {annotation}):\n    {body}\n"
    )
    found = guard_for_source(src, "f")
    assert found is not None and (found.guard_str, "; ".join(found.incomplete_reasons)) == (guard, why)
    names: dict[str, Any] = {}
    exec(_strip_numty_imports(src), names)
    for n, m, k, p in itertools.product(range(4), repeat=4) if found.complete else ():
        for b in (None, np.ones(p)):
            try:
                names["f"](np.ones((n, m)), np.ones((k, p)), b)
                runs = True
            except ValueError:
                runs = False
            assert runs == found.guard.holds({"n": n, "m": m, "k": k, "p": p}), (n, m, k, p)


def test_a_view_with_six_names() -> None:
    """The view keeps the moved axes apart, which has other words for each of many ranges of the sizes."""
    src = (
        "import torch\nfrom numty.torch import F64\n"
        "def f(x: F64['b s t h w c']):\n    return x.transpose(4, 5).view(x.shape[0], -1, x.shape[5], x.shape[4])\n"
    )
    found = guard_for_source(src, "f")
    assert found is not None and (found.guard_str, found.complete) == ("b*c*w >= 1", True)


@pytest.mark.parametrize("value", ["np.hstack([x, y]).reshape(-1, 2)", "np.vstack([x, y[:, :2]]).reshape(-1, 4)"])
def test_a_second_run_with_names_that_are_equal(value: str) -> None:
    src = f"import numpy as np\nfrom numty import F64\ndef f(x: F64['m n'], y: F64['k p']):\n    return {value}\n"
    once, _ = codemod_source(src, guards=True)
    assert once != src
    assert codemod_source(once, guards=True) == (once, [])


def test_a_second_run_with_a_choice_of_sizes() -> None:
    src = (Path(__file__).parent / "fixtures" / "chained_block.py").read_text()
    once, _ = codemod_source(src, guards=True, no_copy=True)
    assert "seq >= 1 and (batch == 0 or seq == 0)" in once
    assert codemod_source(once, guards=True, no_copy=True)[0] == once


def test_codemod_guard_runs_under_python_O(tmp_path: Path) -> None:
    """Inserted `if not (...): raise ValueError(...)` still enforces under `python -O`."""
    src = """\
import numpy as np
from numty import F64


def split_project(x: F64["a b"], y: F64["c d"]):
    r = x.reshape(x.shape[0], 4, -1)
    return r @ y
"""
    guarded, _ = codemod_source(src, guards=True)
    mod = tmp_path / "guarded_mod.py"
    mod.write_text(_strip_numty_imports(guarded), encoding="utf-8")

    driver = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from guarded_mod import split_project\n"
        "assert not __debug__\n"
        "out = split_project(np.zeros((2, 8)), np.zeros((2, 3)))\n"
        "assert out.shape == (2, 4, 3)\n"
        "try:\n"
        "    split_project(np.zeros((0, 8)), np.zeros((2, 3)))\n"
        "except ValueError as exc:\n"
        "    assert 'shape guard failed' in str(exc)\n"
        "else:\n"
        "    raise SystemExit('expected ValueError under -O')\n"
    )
    res = subprocess.run([sys.executable, "-O", "-c", driver], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


# ---------------------------------------------------------------------------
# Design Q2: branch-scoped `if` facts, `assert` facts, and incomplete guards
# ---------------------------------------------------------------------------

def test_if_branch_facts_eliminate_guard() -> None:
    src = """\
import numpy as np
from numty import F64


def safe_squeeze(x: F64["a b"]):
    if x.shape[1] == 1:
        return np.squeeze(x, axis=1)
    return x
"""
    fg = guard_for_source(src, "safe_squeeze")
    assert fg is not None
    assert fg.complete is True
    assert fg.is_trivial is True
    assert fg.format_note() is None

    out, warns = codemod_source(src, guards=True)
    assert out == src
    assert warns == []


def test_assert_facts_eliminate_guard() -> None:
    src = """\
import numpy as np
from numty import F64


def checked_min(x: F64["a b"]):
    a, _ = x.shape
    assert a >= 1
    return np.min(x, axis=0)
"""
    fg = guard_for_source(src, "checked_min")
    assert fg is not None
    assert fg.complete is True
    assert fg.is_trivial is True


def test_opaque_if_conjoins_both_branches() -> None:
    src = """\
import numpy as np
from numty import F64


def branchy(x: F64["a b"], flag: bool):
    if flag:
        return np.min(x, axis=0)
    return np.min(x, axis=1)
"""
    fg = guard_for_source(src, "branchy")
    assert fg is not None
    # Each part is needed for one value of `flag` only, so `--guards` must not insert it.
    assert fg.complete is False
    assert fg.incomplete_reasons == ("line 6: the test of `if` is not about sizes",)
    assert fg.guard_str == "a >= 1 and b >= 1"


def test_incomplete_loop_and_unsolved_call() -> None:
    src = """\
import numpy as np
from numty import F64


def with_solve(x: F64["a b"]):
    m = np.min(x, axis=0)
    return np.linalg.solve(x, m)


def with_loop(x: F64["a b"]):
    y = x
    for _ in range(3):
        y = y + x
    return y
"""
    fg1 = guard_for_source(src, "with_solve")
    assert fg1 is not None
    assert fg1.complete is False
    assert fg1.guard_str == "a >= 1"
    note1 = fg1.format_note()
    assert note1 is not None
    assert "np.linalg.solve" in note1
    assert "incomplete" in note1

    fg2 = guard_for_source(src, "with_loop")
    assert fg2 is not None
    assert fg2.complete is False
    note2 = fg2.format_note()
    assert note2 is not None
    assert "for statement" in note2

    # Codemod skips incomplete functions and warns.
    out, warns = codemod_source(src, guards=True)
    assert out == src
    assert any("with_solve" in w and "incomplete" in w for w in warns)
    assert any("with_loop" in w and "incomplete" in w for w in warns)


def test_a_size_that_depends_on_the_values(tmp_path: Path) -> None:
    # `np.flatnonzero` and `np.argwhere` were lowered to steps that take a
    # mask, given an array: shaperules raised UnsupportedArgument, and the
    # codemod stopped. They leave the guard open, as `x[mask]` does; what
    # their argument needs is still in it.
    src = """\
import numpy as np
from numty import F64, reveal_guard


@reveal_guard
def positions(x: F64["a b"], y: F64["c d"]):
    return np.flatnonzero(x @ y)


@reveal_guard
def pairs(x: F64["a b"]):
    return np.argwhere(np.min(x, axis=0) > 0)
"""
    wanted = {
        "positions": ("b == c", "line 7: np.flatnonzero"),
        "pairs": ("a >= 1", "line 12: np.argwhere"),
    }
    out, warns = codemod_source(src, guards=True)
    assert out == src
    checked = _run_mypy(tmp_path, src)
    for name, (guard, reason) in wanted.items():
        fg = guard_for_source(src, name)
        assert fg is not None
        assert (fg.guard_str, fg.complete, fg.incomplete_reasons) == (guard, False, (reason,))
        assert any(name in warning and reason in warning for warning in warns), warns
        assert f"note: guard for {name}: {guard} (incomplete: {reason})" in checked.stdout, checked.stdout


# ---------------------------------------------------------------------------
# Design Q3: always-true & always-false produce no note
# ---------------------------------------------------------------------------

def test_always_true_and_always_false_no_note() -> None:
    src = """\
import numpy as np
from numty import F64


def always_ok(x: F64["a b"], y: F64["b c"]):
    return x @ y


def always_bad(x: F64[3, 4], y: F64[5, 6]):
    return x @ y
"""
    fg_ok = guard_for_source(src, "always_ok")
    assert fg_ok is not None
    assert fg_ok.complete is True
    assert fg_ok.is_trivial is True
    assert fg_ok.format_note() is None

    fg_bad = guard_for_source(src, "always_bad")
    assert fg_bad is not None
    assert fg_bad.complete is True
    assert fg_bad.is_unsatisfiable is True
    assert fg_bad.format_note() is None

    out, warns = codemod_source(src, guards=True)
    assert out == src
    assert len(warns) == 1
    assert "always_bad" in warns[0] and "unsatisfiable" in warns[0]


# ---------------------------------------------------------------------------
# Design Q4: JAX and PyTorch library dialects
# ---------------------------------------------------------------------------

def test_matmul_in_place() -> None:
    """NumPy writes `a @ b` into `a` for `a @= b`, where torch gives the name a new tensor."""
    source = """\
from numty import F64


def matrix(a: F64["n m"], b: F64["k p"]):
    a @= b
    return a


def stack(a: F64["b n m"], b: F64["c k m"]):
    a @= b
    return a


def vector(a: F64["n m"], b: F64["m"]):
    a @= b
    return a
"""
    guards = {name: guard_for_source(source, name) for name in ("matrix", "stack", "vector")}
    found = {name: fg.guard_str for name, fg in guards.items() if fg is not None and fg.complete}
    assert found == {
        "matrix": "k == m and m == p",
        "stack": "(b == 1 and c == 1 and k == m) or (b != 1 and k == m and (b == c or c == 1))",
    }
    fg_torch = guard_for_source("import torch\n" + source.replace("numty import", "numty.torch import"), "matrix")
    assert fg_torch is not None and fg_torch.guard_str == "k == m"


def test_jax_and_torch_dialect_differences() -> None:
    jax_src = """\
import jax.numpy as jnp
from numty.jax import F32


def sq_jax(x: F32["a b"]):
    return jnp.squeeze(x, axis=1)
"""
    torch_src = """\
import torch
from numty.torch import F32


def sq_torch(x: F32["a b"]):
    return torch.squeeze(x, 1)


def view_torch(x: F32["a b"]):
    return x.view(x.shape[0], 4, -1)
"""
    fg_jax = guard_for_source(jax_src, "sq_jax")
    assert fg_jax is not None
    assert fg_jax.library == "jax"
    assert fg_jax.complete is True
    assert fg_jax.guard_str == "b == 1"

    fg_t_sq = guard_for_source(torch_src, "sq_torch")
    assert fg_t_sq is not None
    assert fg_t_sq.library == "torch"
    assert fg_t_sq.complete is True
    assert fg_t_sq.is_trivial is True  # PyTorch squeeze is a no-op when dim != 1

    fg_t_view = guard_for_source(torch_src, "view_torch")
    assert fg_t_view is not None
    assert fg_t_view.library == "torch"
    assert fg_t_view.complete is True
    assert fg_t_view.guard_str == "a >= 1 and b % 4 == 0"

    # `bmm` broadcasts no batch size, and it and `mm` take one rank only.
    products = """\
import torch
from numty.torch import F32


def bmm(x: F32["b t d"], w: F32["c e k"]):
    return torch.bmm(x, w)


def mm(x: F32["b t d"], w: F32["d k"]):
    return x.mm(w)
"""
    fg_bmm = guard_for_source(products, "bmm")
    assert fg_bmm is not None and fg_bmm.complete is True
    assert fg_bmm.guard_str == "b == c and d == e"
    fg_mm = guard_for_source(products, "mm")
    assert fg_mm is not None and fg_mm.complete is False

    # no_copy is NumPy-only: handled cleanly without crashing.
    fg_t_nc = guard_for_source(torch_src, "view_torch", no_copy=True)
    assert fg_t_nc is not None
    assert fg_t_nc.unsupported_no_copy is True
    assert "only supported for NumPy" in (fg_t_nc.format_note() or "")

    out_nc, warns_nc = codemod_source(torch_src, guards=True, no_copy=True)
    assert out_nc == torch_src
    assert any("only supported for NumPy" in w for w in warns_nc)


def test_keywords_of_one_library() -> None:
    def guard(imports: str, body: str) -> tuple[str, bool]:
        found = guard_for_source(f"{imports}\n\ndef f(x: F32['n m 3'], y: F32['k p']):\n    {body}\n", "f")
        assert found is not None
        return found.guard_str, found.complete

    # `flatten` leaves two axes, which `@` needs.
    mlx = "import mlx.core as mx\nfrom numty.mlx import F32"
    assert guard(mlx, "return x.flatten(start_axis=0, end_axis=1) @ y") == ("k == 3", True)
    assert guard(mlx, "return x.flatten(0, 1) @ y") == ("k == 3", True)
    # `total_repeat_length` gives the size, and what the size is here is not read.
    jax = "import jax.numpy as jnp\nfrom numty.jax import F32"
    assert guard(jax, "return jnp.repeat(y, 2, axis=1) @ x[0]") == ("m == 2*p and n >= 1", True)
    assert not guard(jax, "return jnp.repeat(y, 2, axis=1, total_repeat_length=4) @ x[0]")[1]
    assert not guard(jax, "return y.repeat(2, axis=1, total_repeat_length=4) @ x[0]")[1]


# ---------------------------------------------------------------------------
# mypy plugin integration: `reveal_guard` helper + decorator + no_copy
# ---------------------------------------------------------------------------

def test_reveal_guard_runtime_noop() -> None:
    def f(x: int) -> int:
        return x + 1

    assert reveal_guard(f) is f
    assert reveal_guard(f, no_copy=True) is f


def test_mypy_reveal_guard_notes(tmp_path: Path) -> None:
    code = """\
import numpy as np
from numty import F64, reveal_guard


@reveal_guard
def split_project(x: F64["a b"], y: F64["c d"]):
    r = x.reshape(x.shape[0], 4, -1)
    return r @ y


def flat_view(x: F64["a b"]):
    return x.T.reshape(-1)


reveal_guard(flat_view)
reveal_guard(flat_view, no_copy=True)


def always_ok(x: F64["a b"], y: F64["b c"]):
    return x @ y


reveal_guard(always_ok)


def incomplete_fn(x: F64["a b"]):
    m = np.min(x, axis=0)
    return np.linalg.solve(x, m)


reveal_guard(incomplete_fn)
"""
    res = _run_mypy(tmp_path, code, disable_names=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "note: guard for split_project: a >= 1 and c == b//4 and b % 4 == 0" in res.stdout
    assert "note: guard (no_copy) for flat_view: a <= 1 or b <= 1" in res.stdout
    assert "guard for flat_view:" not in res.stdout  # without no_copy, always true -> no note
    assert "always_ok" not in res.stdout             # always true -> no note
    assert "note: guard for incomplete_fn: a >= 1 (incomplete: line 28: np.linalg.solve)" in res.stdout


def test_mypy_reveal_guard_type_alias_and_method(tmp_path: Path) -> None:
    code = """\
import numpy as np
from typing import TypeVar
from numty import F64, reveal_guard

A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
Mat = F64[A, B]


def col_min(x: Mat[A, B]):
    return np.min(x, axis=0)


reveal_guard(col_min)


class Layer:
    def run(self, x: F64["a b"]):
        return x.reshape(x.shape[0], 4, -1)


reveal_guard(Layer.run)
"""
    res = _run_mypy(tmp_path, code)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "note: guard for col_min: A >= 1" in res.stdout
    assert "note: guard for run: a >= 1 and b % 4 == 0" in res.stdout


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_mypy_reveal_guard_torch(tmp_path: Path) -> None:
    code = """\
import torch
from numty.torch import F32, reveal_guard


def sq_torch(x: F32["a b"]):
    return torch.squeeze(x, 1)


def view_torch(x: F32["a b"]):
    return x.view(x.shape[0], 4, -1)


reveal_guard(sq_torch)
reveal_guard(view_torch)
"""
    res = _run_mypy(tmp_path, code)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "sq_torch" not in res.stdout
    assert "note: guard for view_torch: a >= 1 and b % 4 == 0" in res.stdout


@pytest.mark.skipif(not HAS_JAX, reason="jax not installed")
def test_mypy_reveal_guard_jax(tmp_path: Path) -> None:
    code = """\
import jax.numpy as jnp
from numty.jax import F32, reveal_guard


def sq_jax(x: F32["a b"]):
    return jnp.squeeze(x, axis=1)


reveal_guard(sq_jax)
"""
    res = _run_mypy(tmp_path, code)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "note: guard for sq_jax: b == 1" in res.stdout


def test_mypy_reveal_guard_leaves_out_a_decorated_helper(tmp_path: Path) -> None:
    """The arrays that `jax.vmap` gives to `dot` have one axis fewer."""
    code = """\
import jax
from numty.jax import F32, reveal_guard


@jax.vmap
def dot(a: jax.Array, b: jax.Array) -> jax.Array:
    return a @ b


def f(x: F32["n k"], y: F32["m k"]) -> jax.Array:
    return dot(x, y)


reveal_guard(f)
"""
    res = _run_mypy(tmp_path, code)
    assert "note: guard for f: incomplete (line 11: dot)" in res.stdout, res.stdout + res.stderr
    assert "k == m" not in res.stdout


# ---------------------------------------------------------------------------
# numty_codmod CLI & formatting edge cases
# ---------------------------------------------------------------------------

def test_codmod_cli_guards_and_docstrings(tmp_path: Path) -> None:
    src = """\
import numpy as np
from numty import F64


def block(x: F64["a b"]):
    \"\"\"Docstring stays above the guard.\"\"\"
    # Comment stays below the guard.
    return x.reshape(x.shape[0], 4, -1)
"""
    inp = tmp_path / "in.py"
    outp = tmp_path / "out.py"
    inp.write_text(src, encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-m", "numty_codmod", "--guards", str(inp), str(outp)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert res.returncode == 0, res.stderr
    written = outp.read_text(encoding="utf-8")
    assert written == (
        "import numpy as np\n"
        "from numty import F64\n"
        "\n"
        "\n"
        'def block(x: F64["a b"]):\n'
        '    """Docstring stays above the guard."""\n'
        "    if not (x.shape[0] >= 1 and x.shape[1] % 4 == 0):\n"
        "        raise ValueError('shape guard failed: a >= 1 and b % 4 == 0')\n"
        "    # Comment stays below the guard.\n"
        "    return x.reshape(x.shape[0], 4, -1)\n"
    )


def test_codmod_guards_where_a_line_can_be_put(tmp_path: Path) -> None:
    head = "import functools\nfrom numty import F64\n\n"
    guard = (
        "    if not (y.shape[0] == x.shape[1]):\n"
        "        raise ValueError('shape guard failed: k == m')\n"
    )
    decorated = "    @functools.cache\n    def g():\n        return 1\n    return x @ y\n"
    signature = 'def f(x: F64["n m"], y: F64["k p"]):\n'
    out, _ = codemod_source(head + signature + decorated, guards=True)
    assert out == head + signature + guard + decorated
    ast.parse(out)

    for above in ("\n    # the data is in C:\\\n", "  # C:\\\n", "\n    # a \\\n    # b \\\n"):
        out, _ = codemod_source(head + signature.rstrip() + above + "    return x @ y\n", guards=True)
        assert out == head + signature.rstrip() + above + guard + "    return x @ y\n"
        ast.parse(out)

    one_line = "single-line function body"
    after_docstring = "a statement on the line of the docstring"
    for source, why in (
        ('def f(\n    x: F64["n m"], y: F64["k p"]\n): return x @ y\n', one_line),
        (signature.rstrip() + " \\\n    return x @ y\n", one_line),
        (signature + '    """Doc."""; z = x @ y\n    return z\n', after_docstring),
        (signature + '    """Doc.\n\n    More."""; return x @ y\n', after_docstring),
    ):
        out, warnings = codemod_source(head + source, guards=True)
        assert out == head + source
        assert warnings == [f"line 4: guards skipped for f: {why}"]


def test_codmod_guards_skips_formula_only_dim() -> None:
    src = """\
import numpy as np
from numty import F64


def scaled(x: F64["2*c"]):
    return np.min(x, axis=0)
"""
    out, warns = codemod_source(src, guards=True)
    assert out == src
    assert any("not directly bound" in w for w in warns)


def test_array_api_cumulative_sum_with_an_initial_value() -> None:
    """`include_initial=True` makes the axis one longer, so no guard may say that it has the size of `x`."""
    source = """\
from numty.array_api import F64, Namespace

def f(xp: Namespace, x: F64["n k"], y: F64["n m"]) -> F64["n m"]:
    return xp.cumulative_sum(x, axis=1, include_initial={}) + y
"""
    longer, same = guard_for_source(source.format(True), "f"), guard_for_source(source.format(False), "f")
    assert longer is not None and same is not None
    assert not longer.complete and longer.is_trivial
    assert same.complete and same.guard_str == "k == m or k == 1 or m == 1"
