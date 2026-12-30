"""Tests for numty_plugin ceilings and bounded process-lifetime caches."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from mypy.nodes import Block, ClassDef, IntExpr, OpExpr, PassStmt, SymbolTable, TypeInfo, UnaryExpr
from mypy.types import AnyType, Instance, NoneType, Type, TypeOfAny, UnionType
from shaperules import forms as sf

from numty_plugin import _dtypes, _einsum, _forms, _guards, _limits, _types
from numty_plugin._library import NDARRAY_FULLNAME, library_cache

ROOT = Path(__file__).resolve().parent.parent


def _run_mypy(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "mypy.ini").write_text(
        "[mypy]\nplugins = numty_plugin\npython_version = 3.13\n",
        encoding="utf-8",
    )
    target = tmp_path / "plugin_limits_case.py"
    target.write_text(source, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "NUMTY_DEBUG": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), str(target)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _fake_array_type() -> Instance:
    defn = ClassDef("ndarray", Block([]))
    defn.fullname = NDARRAY_FULLNAME
    info = TypeInfo(SymbolTable(), defn, "numpy")
    return Instance(info, [AnyType(TypeOfAny.explicit), AnyType(TypeOfAny.explicit)])


def test_union_caps() -> None:
    arr = _fake_array_type()
    u16 = UnionType([arr] * _limits.MAX_UNION_MEMBERS)
    u17 = UnionType([arr] * (_limits.MAX_UNION_MEMBERS + 1))
    assert _types._union_members(u16) is not None
    assert _types._union_members(u17) is None

    su16 = UnionType([*([arr] * (_limits.MAX_UNION_MEMBERS - 1)), AnyType(TypeOfAny.explicit)])
    su17 = UnionType([*([arr] * _limits.MAX_UNION_MEMBERS), AnyType(TypeOfAny.explicit)])
    assert _types._scalar_union_members(su16) is not None
    assert _types._scalar_union_members(su17) is None

    ou16 = UnionType([*([arr] * (_limits.MAX_UNION_MEMBERS - 1)), NoneType()])
    ou17 = UnionType([*([arr] * _limits.MAX_UNION_MEMBERS), NoneType()])
    assert _types._optional_members(ou16) is not None
    assert _types._optional_members(ou17) is None


def test_extreme_and_never_size_caps() -> None:
    atoms = [sf.atom(f"N{i}") for i in range(_limits.MAX_EXTREME_ARGS + 1)]
    assert _forms._extreme("max", atoms[: _limits.MAX_EXTREME_ARGS]) is not None
    assert _forms._extreme("max", atoms) is None

    # Alternate max/min to prevent same-kind flattening.
    form = sf.atom("A")
    for depth in range(1, _limits.MAX_EXTREME_DEPTH + 1):
        kind = "max" if depth % 2 else "min"
        built = _forms._extreme(kind, [form, sf.atom(f"B{depth}")])
        assert built is not None, f"depth {depth} should succeed"
        form = built
    next_kind = "max" if (_limits.MAX_EXTREME_DEPTH + 1) % 2 else "min"
    assert _forms._extreme(next_kind, [form, sf.atom("TOO_DEEP")]) is None

    # Branching max/min tree exceeding MAX_NEVER_SIZE_BRANCHES returns False.
    # Use _build_extreme directly so we can build a depth-4 tree with 8 args/node
    # (8^4 = 4096 leaves > 64 branch budget).
    leaf = _forms._build_extreme("min", [sf.atom(f"L{i}") for i in range(8)])
    lvl2 = _forms._build_extreme("max", [sf.add(leaf, sf.atom(f"M{i}")) for i in range(8)])
    lvl3 = _forms._build_extreme("min", [sf.add(lvl2, sf.atom(f"K{i}")) for i in range(8)])
    assert _forms._never_size(sf.sub(lvl3, sf.const(1))) is False


def test_fold_int_depth_and_magnitude_caps() -> None:
    # Existing overflow and 2**40 checks stay intact.
    pow40 = OpExpr("**", IntExpr(2), IntExpr(40))
    pow64 = OpExpr("**", IntExpr(2), IntExpr(64))
    assert _types._fold_int(pow40) == 2**40
    assert _types._fold_int(pow64) == 2**64
    assert _types._fold_int(OpExpr("**", IntExpr(10), IntExpr(30))) == 10**30

    # Giant intermediate/final results return None.
    assert _types._fold_int(OpExpr("*", pow64, IntExpr(2))) is None
    assert _types._fold_int(OpExpr("+", pow64, IntExpr(1))) is None
    assert _types._fold_int(OpExpr("-", UnaryExpr("-", pow64), IntExpr(1))) is None
    assert _types._fold_int(OpExpr("**", IntExpr(2), IntExpr(65))) is None

    # Deeply nested expressions past MAX_FOLD_DEPTH return None.
    ok_expr: IntExpr | OpExpr = IntExpr(1)
    for _ in range(_limits.MAX_FOLD_DEPTH):
        ok_expr = OpExpr("+", ok_expr, IntExpr(1))
    assert _types._fold_int(ok_expr) == _limits.MAX_FOLD_DEPTH + 1
    too_deep = OpExpr("+", ok_expr, IntExpr(1))
    assert _types._fold_int(too_deep) is None


def test_einsum_limits() -> None:
    long_eq = "i," * 130 + "i->i"
    assert len(long_eq) > _limits.MAX_EINSUM_SUBSCRIPTS
    assert _einsum._einsum_solve([[2]] * 131, long_eq, None) == (None, None)

    many_ops: list[list[int | Type]] = [[2]] * (_limits.MAX_OPERANDS + 1)
    many_eq = ",".join(["i"] * len(many_ops)) + "->i"
    assert _einsum._einsum_solve(many_ops, many_eq, None) == (None, None)

    d33: list[int | Type] = [2] * (_limits.MAX_RANK + 1)
    assert _einsum._einsum_solve([d33], "...->...", None) == (None, None)

    # Output rank > MAX_RANK (outer product of two 17-D vectors -> 34-D).
    lhs_a = "".join(chr(ord("a") + i) for i in range(17))
    lhs_b = "".join(chr(ord("A") + i) for i in range(17))
    assert _einsum._einsum_solve([[2] * 17, [2] * 17], f"{lhs_a},{lhs_b}->{lhs_a}{lhs_b}", None) == (None, None)


def test_caches_are_bounded() -> None:
    assert _forms._never_negative.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert _forms._extreme_of.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert _forms._equal_forms.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert _forms._unequal_forms.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert _guards._with_pair.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert not hasattr(_forms, "_extremes")

    @library_cache
    def sample(x: int) -> int:
        return x + 1

    sample_any = cast(Any, sample)
    assert sample_any.cache_info().maxsize == _limits.CACHE_MAXSIZE
    assert sample(1) == 2
    assert sample_any.cache_info().currsize == 1
    sample_any.cache_clear()
    assert sample_any.cache_info().currsize == 0

    # Check a real library_cache-decorated function in _dtypes.
    assert cast(Any, _dtypes._ufunc_arity).cache_info().maxsize == _limits.CACHE_MAXSIZE


def test_exceeds_func_stmts() -> None:
    ok_body = Block([PassStmt()] * _limits.MAX_FUNC_STMTS)
    big_body = Block([PassStmt()] * (_limits.MAX_FUNC_STMTS + 1))
    assert _guards._exceeds_func_stmts(ok_body) is False
    assert _guards._exceeds_func_stmts(big_body) is True


def test_plugin_limits_under_mypy_debug(tmp_path: Path) -> None:
    d33 = ", ".join(["2"] * 33)
    union17 = " | ".join(f"F64[{i}]" for i in range(1, 18))
    ops33 = ", ".join(["np.zeros((2,))"] * 33)
    long_eq = "i," * 130 + "i->i"
    stmts_505 = "\n".join(f"    v{i} = {i}" for i in range(505))
    nine_max = ", ".join(["N"] * 9)
    deep_max = "max(min(max(min(max(A, B), C), D), E), F)"

    source = f"""
from typing import TypeVar
import numpy as np
from numty import F64

N = TypeVar("N", bound=int)
A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
C = TypeVar("C", bound=int)
D = TypeVar("D", bound=int)
E = TypeVar("E", bound=int)
F = TypeVar("F", bound=int)

def too_many_dims(x: F64[{d33}]) -> None:
    _ = x

def union_17(u: {union17}) -> None:
    _ = u + u

def extreme_caps(
    a: F64["max({nine_max})"],
    b: F64["{deep_max}"],
) -> None:
    _ = (a, b)

def einsum_caps() -> None:
    _ = np.einsum("{long_eq}", *([np.zeros((2,))] * 131))
    _ = np.einsum("{','.join(['i'] * 33)}->i", {ops33})

def huge_func(x: F64[N]) -> None:
{stmts_505}
    if x.shape[0] > 0:
        _ = x.reshape(1, -1)
    _ = v0
"""
    result = _run_mypy(tmp_path, source)
    out = result.stdout + result.stderr
    assert "[numty-annotation]" in out, out
    assert "[numty-internal]" not in out, out
    assert "Traceback (most recent call last):" not in out, out
    assert "INTERNAL ERROR" not in out, out


def test_torch_layer_limits_under_mypy_debug(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    layers_65 = ", ".join(["nn.ReLU()"] * 65)
    source = f"""
import torch
import torch.nn as nn

net = nn.Sequential({layers_65})
x = torch.zeros(1, 3, 8, 8)
_ = net(x)
conv = nn.Conv2d(3, 4, kernel_size=2048)
_ = conv(x)
"""
    result = _run_mypy(tmp_path, source)
    out = result.stdout + result.stderr
    assert "[numty-internal]" not in out, out
    assert "Traceback (most recent call last):" not in out, out
    assert "INTERNAL ERROR" not in out, out
