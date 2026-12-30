"""Tests for the shared shaperules 0.26.0 envelope boundary."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from shaperules import Known, Refused, Unknown, UnsupportedArgument, forms as sf

from numty_plugin import _limits
from numty_plugin._library import DTYPES, RULES, jax_mode, mlx_mode, strict_mode, torch_mode
from numty_plugin._rules import _normalized_axis

ROOT = Path(__file__).resolve().parent.parent


def _run_mypy(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "mypy.ini").write_text(
        "[mypy]\nplugins = numty_plugin\npython_version = 3.13\n",
        encoding="utf-8",
    )
    target = tmp_path / "envelope_case.py"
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


def test_limits_constants_match_envelope() -> None:
    assert _limits.MAX_RANK == 32
    assert _limits.MAX_KEY == 32
    assert _limits.MAX_OPERANDS == 32
    assert _limits.AXIS_LIMIT == 1024
    assert _limits.SIZE_LIMIT == 10**15
    assert _limits.CONTROL_LIMIT == 10**9
    assert _limits.MAX_UNION_MEMBERS == 16
    assert _limits.MAX_EXTREME_ARGS == 8
    assert _limits.MAX_EXTREME_DEPTH == 4
    assert _limits.MAX_NEVER_SIZE_BRANCHES == 64
    assert _limits.MAX_FOLD_DEPTH == 32
    assert _limits.MAX_SITE_TESTS == 128
    assert _limits.MAX_FUNC_STMTS == 500
    assert _limits.MAX_EINSUM_SUBSCRIPTS == 256
    assert _limits.MAX_SEQUENTIAL_LAYERS == 64
    assert _limits.MAX_LAYER_PARAM == 1024
    assert _limits.CACHE_MAXSIZE == 4096


def test_form_within_envelope() -> None:
    n, m = sf.atom("n"), sf.atom("m")
    assert _limits.form_within_envelope(sf.const(0))
    assert _limits.form_within_envelope(sf.const(2**40))
    assert _limits.form_within_envelope(sf.add(n, sf.const(10**15)))
    assert not _limits.form_within_envelope(sf.const(10**16))
    assert not _limits.form_within_envelope(sf.add(n, sf.const(10**16)))
    assert not _limits.form_within_envelope(sf.floor_div(n, 10**16))
    assert not _limits.form_within_envelope(sf.floor_div(sf.add(n, sf.const(10**16)), 2))

    deep = n
    for _ in range(17):
        deep = sf.add(sf.floor_div(deep, 2), m)
    assert not _limits.form_within_envelope(deep)

    high_deg = sf.const(1)
    for i in range(17):
        high_deg = sf.mul(high_deg, sf.atom(f"n{i}"))
    assert not _limits.form_within_envelope(high_deg)

    too_many = sf.const(1)
    for i in range(7):
        too_many = sf.mul(too_many, sf.add(sf.atom(f"a{i}"), sf.atom(f"b{i}")))
    assert len(too_many.terms) > sf.MAX_TERMS
    assert not _limits.form_within_envelope(too_many)


def test_rules_and_dtypes_degrade_unsupported_argument() -> None:
    assert isinstance(RULES.broadcast((2,) * 33, (2,) * 33), Unknown)
    assert isinstance(RULES.concatenate([(2,)] * 33), Unknown)
    assert isinstance(RULES.stack([(2,)] * 33), Unknown)
    assert isinstance(RULES.tile((2, 3), 10**10), Unknown)
    assert isinstance(RULES.repeat((2, 3), 10**10), Unknown)
    assert isinstance(RULES.pad((2, 3), 10**10), Unknown)
    assert isinstance(RULES.broadcast((10**16,), (1,)), Unknown)
    assert isinstance(RULES.slice_length(10**16, slice(None, 2)), Unknown)
    assert isinstance(RULES.slice_length(sf.atom("n"), slice(None, None, 10**10)), Unknown)
    assert isinstance(RULES.index((2,) * 33, (0,) * 33), Unknown)

    # Normal refusals stay Refused, not Unknown.
    assert isinstance(RULES.broadcast((2,), (3,)), Refused)
    assert isinstance(RULES.squeeze((2, 3), 0), Refused)
    assert isinstance(RULES.broadcast((2, 3), (2, 3)), Known)

    # Non-Outcome helpers are not wrapped to return Unknown.
    assert isinstance(RULES.normalize_axis(5, 3), Refused)
    assert RULES.normalize_axis(-1, 3) == 2
    with pytest.raises(UnsupportedArgument):
        RULES.normalize_axis(2000, 3)
    assert _normalized_axis(2000, 3) is None
    assert _normalized_axis(5, 3) is None
    assert _normalized_axis(-1, 3) == 2
    assert DTYPES.promote("float32", "float64") == "float64"

    # Other library facades share the same boundary.
    for mode in (jax_mode, torch_mode, mlx_mode, strict_mode):
        with mode():
            assert isinstance(RULES.broadcast((2,) * 33, (2,) * 33), Unknown)
            assert isinstance(RULES.tile((2, 3), 10**10), Unknown)
            assert isinstance(RULES.broadcast((2,), (3,)), Refused)


def test_envelope_cases_under_mypy_debug(tmp_path: Path) -> None:
    d33 = ", ".join(["2"] * 33)
    ops33 = ", ".join(["np.zeros((2,))"] * 33)
    idx33 = ", ".join(["0"] * 33)
    deep_expr = "N"
    for _ in range(18):
        deep_expr = f"({deep_expr}//2+M)"
    deg_expr = "*".join(["N"] * 17)

    fact_lines = [f"    d{i} = int(a.shape[0])" for i in range(135)]
    fact_lines += [f"    assert d{i} > 0" for i in range(135)]
    facts_body = "\n".join(fact_lines)

    source = f"""
from typing import TypeVar
import numpy as np
from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)

def shapes_33d() -> None:
    x = np.zeros(({d33}))
    y = x + x
    z = np.transpose(x)
    _ = y[{idx33}]
    _ = z

def operands_33() -> None:
    c = np.concatenate([{ops33}])
    s = np.stack([{ops33}])
    _ = (c, s)

def large_controls() -> None:
    a = np.zeros((2, 3))
    _ = np.tile(a, 10**10)
    _ = np.repeat(a, 10**10)
    _ = np.pad(a, 10**10)

def large_literal_dim() -> None:
    _ = np.zeros((10**16,))
    _ = np.zeros((2**40, 0))

def bad_string_dims(
    a: F64["10000000000000000"],
    b: F64["N + 10000000000000000"],
    c: F64["{deep_expr}"],
    d: F64["{deg_expr}"],
) -> None:
    _ = (a, b, c, d)

def deep_runtime_formula(a: F64[N], b: F64[M]) -> None:
    x = a
    for _ in range(18):
        x = np.concatenate([x, b])
    _ = x + a

def many_site_facts(a: F64[N]) -> None:
{facts_body}
    _ = a.reshape(1, -1)
    _ = np.squeeze(a.reshape(1, 1, -1))
"""
    result = _run_mypy(tmp_path, source)
    out = result.stdout + result.stderr
    assert "[numty-internal]" not in out, out
    assert "Traceback (most recent call last):" not in out, out
    assert "INTERNAL ERROR" not in out, out


def test_squeeze_large_cases_expanded_does_not_crash(tmp_path: Path) -> None:
    # 13 symbolic axes squeezed simultaneously exceed Cases.MAX_EXPANDED (4096)
    # when expanded (2**13 = 8192 combinations).
    tvs = [f"D{i}" for i in range(13)]
    tv_defs = "\n".join(f'{n} = TypeVar("{n}", bound=int)' for n in tvs)
    shape_spec = ", ".join(tvs)
    axes = ", ".join(str(i) for i in range(13))
    source = f"""
from typing import TypeVar
import numpy as np
from numty import F64

{tv_defs}

def squeeze_many(a: F64[{shape_spec}]) -> None:
    _ = np.squeeze(a, axis=({axes}))
"""
    result = _run_mypy(tmp_path, source)
    out = result.stdout + result.stderr
    assert "[numty-internal]" not in out, out
    assert "Traceback (most recent call last):" not in out, out
    assert "INTERNAL ERROR" not in out, out


def test_intp_max_still_reports_numty_shape(tmp_path: Path) -> None:
    source = """
import numpy as np
_ = np.zeros((10**30,))
"""
    result = _run_mypy(tmp_path, source)
    out = result.stdout + result.stderr
    assert "[numty-shape]" in out, out
    assert "[numty-internal]" not in out, out
