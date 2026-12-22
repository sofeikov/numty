"""Proofs shaperules draws with its Z3 layer, as numty reports them (issue 594).

shaperules 0.20 keeps a pure-Python tier and asks Z3 only what that tier
cannot decide. These tests hold the answers that changed for numty: a
reshape whose count divides at every size, sizes that fit on each axis
alone and on no assignment together, and the guards that become shorter.
"""
import subprocess
import sys

import pytest

from numty_infer._guards import guard_for_source
from tests.test_static import FIXTURES, ROOT, _errors_by_line, _run_fixture, reveals_by_line, run_mypy

_F64 = "numpy.dtype[numpy.float64]"


def test_reshape_divides_at_every_size() -> None:
    result = run_mypy(FIXTURES / "smt_reshape_ok.py")
    assert result.returncode == 0, result.stdout
    reveals = reveals_by_line(result)
    assert reveals[15] == f'"numpy.ndarray[tuple[Literal[2], (N*N+N)//2], {_F64}]"', result.stdout
    assert reveals[16] == f'"numpy.ndarray[tuple[(N*N+N)//2, Literal[2]], {_F64}]"', result.stdout
    assert "?U@22" in reveals[22], result.stdout
    assert _run_fixture("smt_reshape_ok.py") == ["(2, 6) (6, 2)", "(2, 10) (10, 2)"]


def test_joint_axes_never_fit() -> None:
    result = run_mypy(FIXTURES / "bad_smt_joint_axes.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 19, 23, 27, 31, 35], result.stdout
    given = "given the other axes"
    assert f"trailing axis 0: N+2 vs 2 {given} (shapes (N, N+2) vs (2, 2))" in errors[15][0], result.stdout
    assert f"where shapes disagree: broadcast shapes disagree at trailing axis 0: N+2 vs 2 {given}" in errors[19][0]
    assert f"target shape (2, 2): N+2 vs 2 at trailing axis 0 {given}" in errors[23][0], result.stdout
    assert "tensordot contracted dimensions disagree: A-B vs 3 given the other summed sizes" in errors[27][0]
    assert f"concatenate dimension 1 differs: A-B vs 3 {given}" in errors[31][0], result.stdout
    assert "matmul batch dimensions disagree: (N, N+2) vs (2, 2)" in errors[35][0], result.stdout
    # numpy raises at every size the calls were made with.
    assert _run_fixture("bad_smt_joint_axes.py") == ["open pairs run"]


_CHECKED = """\
import numpy as np
from numty import F64


def f(x: F64["a b"], y: F64["c d"]):
    {body}
"""


@pytest.mark.parametrize(
    ("body", "guard"),
    [
        # A test that two sizes differ leaves the broadcast its two stretches.
        (
            "assert x.shape[0] != x.shape[1]\n    return x + x.T",
            "(a != 1 and b == 1) or (b != 1 and a == 1)",
        ),
        # With both sizes above 1 too, the call never runs.
        (
            "assert x.shape[0] != x.shape[1] and x.shape[0] > 1 and x.shape[1] > 1\n    return x + x.T",
            "False",
        ),
        # 1 <= a <= b <= c <= d: d is no empty axis.
        (
            "assert 1 <= x.shape[0] and x.shape[0] <= x.shape[1]\n"
            "    assert x.shape[1] <= y.shape[0] and y.shape[0] <= y.shape[1]\n"
            "    return np.min(y, axis=1)",
            "True",
        ),
        # The two halves of a are a, so the test says a == c.
        (
            "assert x.shape[0]//2 + (x.shape[0] + 1)//2 == y.shape[0]\n    return x.T @ y",
            "True",
        ),
    ],
)
def test_guards_under_tests(body: str, guard: str) -> None:
    found = guard_for_source(_CHECKED.format(body=body), "f")
    assert found is not None
    assert found.complete, found.incomplete_reasons
    assert found.guard_str == guard


def test_z3_is_loaded_on_the_first_query_it_is_needed_for() -> None:
    # The wheel's native library is about 90 MB on disk: `import numty`,
    # the plugin and a call the first tier decides must not load it.
    probe = (
        "import sys, numty, numty_plugin, shaperules as sr\n"
        "sr.broadcast(('N', 'M'), ('N', 'M'))\n"
        "sr.matmul((2, 3), (4, 5))\n"
        "assert 'z3' not in sys.modules\n"
        "sr.broadcast(('N', 'N+2'), (2, 2))\n"
        "assert 'z3' in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
