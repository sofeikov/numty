"""Proofs shaperules draws with its Z3 layer, as numty reports them (issues 594 and 595).

shaperules keeps a pure-Python tier and asks Z3 only what that tier
cannot decide. These tests hold the answers that changed for numty: a
reshape whose count divides at every size, sizes that fit on each axis
alone and on no assignment together, and the guards that become shorter.
"""
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import shaperules as sr
from hypothesis import given, strategies as st
from shaperules import forms as sf

from numty_infer._guards import guard_for_source
from numty_plugin._forms import _extreme, _forms_never_equal, _joined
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
    both = "N vs 2 at trailing axis 1 and N+2 vs 2 at trailing axis 0 never fit at once"
    assert f"broadcast shapes disagree: {both} (shapes (N, N+2) vs (2, 2))" in errors[15][0], result.stdout
    assert f"where shapes disagree: broadcast shapes disagree: {both}" in errors[19][0], result.stdout
    assert f"target shape (2, 2): {both}" in errors[23][0], result.stdout
    assert "tensordot contracted dimensions disagree: A+B vs 10 and A-B vs 3 never fit at once" in errors[27][0]
    assert "concatenate dimensions differ: A+B vs 10 at axis 0 and A-B vs 3 at axis 1 never" in errors[31][0]
    assert f"batch dimensions disagree: (N, N+2) vs (2, 2) (broadcast shapes disagree: {both})" in errors[35][0]
    # numpy raises at every size the calls were made with.
    assert _run_fixture("bad_smt_joint_axes.py") == ["open pairs run"]


def test_the_axes_a_joint_conflict_names() -> None:
    result = run_mypy(FIXTURES / "bad_joint_sizes.py")
    errors = {line: found[0] for line, found in _errors_by_line(result).items()}
    both = "N vs 2 at trailing axis {} and N+2 vs 2 at trailing axis {} never fit at once"
    expected = {
        "stack": "stack dimensions differ: M+N vs 10 at axis 0 and -M+N vs 3 at axis 1 never fit at once",
        "vecdot": f"(broadcast shapes disagree: {both.format(1, 0)})",
        "open_axis": f"broadcast shapes disagree: {both.format(2, 1)} (shapes (N, N+2, K) vs (2, 2, M))",
        "under_a_test": "M+N vs 7 and 2*M+N vs 12 never fit at once given the size test above",
        "too_short": "broadcast shapes disagree: no sizes fit every axis at once (shapes",
        "inner_in_doubt": f"(broadcast shapes disagree: {both.format(1, 0)})",
        "inner_decides": "(N, M) vs (2, 2) (given the inner dimensions M+N and 5 are equal)",
    }
    # Each error is on the last line of its function.
    lines = (FIXTURES / "bad_joint_sizes.py").read_text().splitlines()
    names: dict[int, str] = {}
    for i, text in enumerate(lines, 1):
        if text.startswith("def "):
            names[i] = text[4:].split("(")[0]
    where = {names[max(start for start in names if start < line)]: text for line, text in errors.items()}
    assert where.keys() == expected.keys(), result.stdout
    for name, text in expected.items():
        assert text in where[name], result.stdout
    assert ("size test" in result.stdout) == ("size test" in where["under_a_test"])
    assert result.stdout.count("size test") == 1
    # numpy raises at every size the calls were made with.
    assert _run_fixture("bad_joint_sizes.py") == ["no_test runs"]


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


def _shapes(result: "subprocess.CompletedProcess[str]") -> dict[int, str]:
    """The revealed shape of each float64 array, by line; another type as it is."""
    return {
        line: text.removeprefix('"numpy.ndarray[tuple[').removesuffix(f'], {_F64}]"')
        for line, text in reveals_by_line(result).items()
    }


def test_products_over_a_run_and_sizes_spelled_twice() -> None:
    result = run_mypy(FIXTURES / "matmul_runs_ok.py")
    assert result.returncode == 0, result.stdout
    got = _shapes(result)
    assert list(got.values()) == [
        "*Ts",
        "*Ts, M",
        "*Ts, M",
        "*Ts, Literal[5]",
        '"numpy.ndarray[Any, Any]"',
        '"numpy.ndarray[Any, Any]"',
        "N",
        "N*N+1",
        "N",
        "max(M, N)",
        "N, M",
    ], result.stdout
    assert _run_fixture("matmul_runs_ok.py") == [
        "dot (2, 3) ()",
        "project (2, 3, 5) (5,)",
        "(3, 5, 2, 6)",
        "4.0 (3,) (0,)",
    ]


def test_products_no_sizes_make_run() -> None:
    result = run_mypy(FIXTURES / "bad_matmul_runs.py")
    errors = _errors_by_line(result)
    wanted = {
        17: "matmul inner dimensions disagree: 3 vs 4",
        21: "matmul inner dimensions disagree: 3 vs 4",
        25: "matmul inner dimensions (shapes (*Ts, K) vs (J, M)): K and J are different names",
        29: "matmul batch dimensions disagree: (N,) vs (3,) (broadcast shapes disagree at trailing axis 0: "
        "N vs 3 given the inner dimensions N and 4 are equal)",
        33: "N vs 5 given the inner dimensions N+1 and 4 are equal",
        37: "vecdot batch dimensions disagree: (N,) vs (3,)",
        41: "vecdot batch dimensions disagree: (*Ts, N) vs (3,)",
        45: "matvec batch dimensions disagree: (N,) vs (3,)",
        49: "matmul inner dimensions disagree: N*N vs 2*N+1",
        53: "concatenate dimension 0 differs: N*N vs 2*N+1",
        57: "reshape changes total size: N*N -> 2*N+1",
    }
    assert sorted(errors) == sorted(wanted), result.stdout
    for line, text in wanted.items():
        assert text in errors[line][0], result.stdout
        assert errors[line][0].endswith("[numty-names]" if line == 25 else "[numty-shape]"), result.stdout
    # numpy raises at every size tried.
    assert _run_fixture("bad_matmul_runs.py") == ["done"]


def test_a_broadcast_of_sizes_that_never_match_is_a_names_report(tmp_path: Path) -> None:
    # `N*N` is never `N+1`, but either one may be 1: at N = 1 the sizes are 1 and 2.
    path = tmp_path / "never_match.py"
    path.write_text(
        "import numpy as np\n"
        "from numty import F64\n"
        'def f(a: F64["N*N"], b: F64["N+1"], c: F64["2*N+1"]) -> None:\n'
        "    a + b\n"
        "    np.where(c > 0, a, a)\n"
        "    np.where(a > 0, b, a)\n"
    )
    result = run_mypy(path)
    errors = _errors_by_line(result)
    assert sorted(errors) == [4, 5, 6], result.stdout
    for own in errors.values():
        assert len(own) == 1 and own[0].endswith("different sizes  [numty-names]"), result.stdout
    a, b, c = np.zeros(1), np.zeros(2), np.zeros(3)
    assert (a + b).shape == (2,) and np.where(c > 0, a, a).shape == (3,) and np.where(a > 0, b, a).shape == (2,)


_FLOORS = st.lists(
    st.tuples(st.sampled_from([1, 2, -1]), st.integers(0, 4), st.sampled_from([2, 3]), st.booleans()), max_size=6
)


@given(_FLOORS)
def test_joined_parts_keep_their_value(parts: list[tuple[int, int, int, bool]]) -> None:
    # Each part is c*((N+k)//d), times M where the flag is set.
    form = sf.const(0)
    for coeff, offset, div, scaled in parts:
        part = sf.scale(sf.floor_div(sf.add(sf.atom("N"), sf.const(offset)), div), coeff)
        form = sf.add(form, sf.mul(part, sf.atom("M")) if scaled else part)
    joined = _joined(form)
    assert _joined(joined) == joined
    for n in range(7):
        for m in range(3):
            assert sf.substitute(joined, {"N": n, "M": m}) == sf.substitute(form, {"N": n, "M": m})


def _form(text: str) -> sf.PolyForm:
    size = sr.dim(text)
    assert not isinstance(size, sr.AnyDim)
    return sf.const(size) if isinstance(size, int) else size


def test_joined_takes_whole_sets_of_parts() -> None:
    def joined(text: str) -> str:
        return sr.fmt(_joined(_form(text)))

    assert joined("N//2 + (N+1)//2") == "N"
    assert joined("N//3 + (N+1)//3 + (N+2)//3 + 1") == "N+1"
    assert joined("M*(N//2) + M*((N+1)//2)") == "M*N"
    assert joined("N//2 + (N+1)//2 + N//2") == "N+N//2"
    assert joined("N//2 + (M+1)//2") == sr.fmt(sr.dim("N//2 + (M+1)//2"))


@pytest.mark.parametrize("nonzero", [False, True])
def test_never_equal_forms_differ_at_every_size(nonzero: bool) -> None:
    texts = ["N", "2*N", "N*N", "N*N+1", "2*N+1", "N*N+N", "N//2", "N//2+1", "N*M", "M+2", "3*M", "3", "0"]
    forms = [_form(text) for text in texts]
    found = 0
    for a, b in itertools.product(forms, repeat=2):
        if _forms_never_equal(a, b, nonzero):
            found += 1
            for n, m in itertools.product(range(int(nonzero), 12), repeat=2):
                sizes = {"N": n, "M": m}
                assert sf.substitute(a, sizes) != sf.substitute(b, sizes), (sr.fmt(a), sr.fmt(b), sizes)
    assert found > 20
    # An unknown can be several sizes, and a `max` is no plain name.
    unknown = sf.atom("__numty_unknown__.m_1_0_bcast_0")
    assert not _forms_never_equal(sf.add(unknown, sf.const(1)), unknown)
    largest = _extreme("max", [sf.atom("N"), sf.atom("M")])
    assert largest is not None and not _forms_never_equal(sf.add(largest, sf.const(1)), largest)
