"""numty's inferred shapes and dtypes against what numpy returns (issue #165).

Generated numpy expressions are type-checked with the plugin and
evaluated with numpy; see tests/differential.py for the rules. A
failure prints each disagreement with numty's type and numpy's result.

The default run is small and fixed-seed so the suite stays fast and
repeatable. For a longer hunt:

    NUMTY_FUZZ_SEEDS=1-30 NUMTY_FUZZ_COUNT=700 uv run pytest tests/test_differential.py
    PYTHONPATH=. python -m tests.differential --seeds 1-30 --count 700
"""

import os
import random
from pathlib import Path

import numpy as np
import pytest

from tests import differential as d


def _seeds() -> list[int]:
    spec = os.environ.get("NUMTY_FUZZ_SEEDS", "1-3")
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


COUNT = int(os.environ.get("NUMTY_FUZZ_COUNT", "400"))


@pytest.mark.parametrize("seed", _seeds())
@pytest.mark.parametrize("mode", ["concrete", "symbolic"])
def test_numty_agrees_with_numpy(mode: str, seed: int, tmp_path: Path) -> None:
    cases = d.generate(seed, COUNT, symbolic=mode == "symbolic")
    findings, stats = d.check(cases, tmp_path)
    assert not findings, (
        f"{len(findings)} disagreement(s) with numpy ({mode}, seed {seed}):\n"
        + "\n".join(str(f) for f in findings)
    )
    # The oracle must be looking at real answers: if reveals stopped
    # parsing, or the plugin stopped solving, everything would "agree".
    exact = stats.get("agree: exact shape", 0)
    assert exact >= COUNT // 4, stats
    flagged = stats.get("numpy raises, flagged", 0)
    assert flagged >= COUNT // 20, stats


def test_generation_is_deterministic() -> None:
    first = [c.expr for c in d.generate(7, 50, symbolic=False)]
    again = [c.expr for c in d.generate(7, 50, symbolic=False)]
    assert first == again
    assert first != [c.expr for c in d.generate(8, 50, symbolic=False)]


def test_warm_cache_matches_cold(tmp_path: Path) -> None:
    # Oracle warm-cache parity (#195): the second mypy run on the same
    # source, served from workdir/cache, reveals exactly what the cold
    # run did. Seed 7 / 50 symbolic is representative (symbolic exprs,
    # *Ts, formula dims, generic helpers) and fast.
    cases = d.generate(7, 50, symbolic=True)
    assert any(c.has_ts for c in cases)
    assert any(c.helpers for c in cases)
    findings, stats = d.check(cases, tmp_path, warm_parity=True)
    # Non-vacuity: reveals parsed and the plugin actually solved shapes.
    assert stats.get("agree: exact shape", 0) >= len(cases), stats
    # Agreement-with-numpy stays the job of test_numty_agrees_with_numpy;
    # this test must not fail just because the oracle finds a real bug.
    assert findings is not None


@pytest.mark.parametrize(
    "family",
    [
        "bool_operator",
        "tensordot_axes",
        "linalg",
        "linalg_solve",
        "broadcast_to",
        "average",
        "lookup",
    ],
)
def test_new_symbolic_families_agree_with_numpy(family: str, tmp_path: Path) -> None:
    # Symbolic gap (#195): these families had no symbolic coverage.
    # Generated in isolation so the main FAMILIES stream (and its fixed
    # seeds) is untouched - mixing them into SymGen.FAMILIES would
    # reshuffle every later pick and expose latent plugin bugs outside
    # this PR's scope. Each family gets a small fixed sample and must
    # agree with numpy like the main oracle.
    count = 30
    gen = d.SymGen(random.Random(11))
    cases: list[d.Case] = []
    for _ in range(count):
        gen.params = []
        gen.helpers = []
        expr = getattr(gen, family)()
        cases.append(
            d.Case(expr, list(gen.params), list(gen.helpers), family=family)
        )
    findings, stats = d.check(cases, tmp_path)
    assert not findings, (
        f"{len(findings)} disagreement(s) with numpy (symbolic {family}):\n"
        + "\n".join(str(f) for f in findings)
    )
    assert stats.get("agree: exact shape", 0) >= 1, (family, stats)


def test_broken_plugin_trips_internal_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # #195 acceptance: a deliberately broken plugin (ImportError in a
    # submodule, or a raising solver helper) must make the oracle fail,
    # not degrade to Any and pass. Simulates BROKEN_PLUGIN from
    # test_internal.py by injecting [numty-internal] into one reveal
    # line; check() must abort before scoring.
    cases = d.generate(7, 5, symbolic=True)
    original_run = d.run_mypy

    def breaking_run(source: str, workdir: Path, *, reuse_cache: bool = False):  # type: ignore[no-untyped-def]
        reveals, errors, raw = original_run(
            source, workdir, reuse_cache=reuse_cache
        )
        # Inject the crash marker production would emit (_swallowed).
        line = next(iter(reveals))
        errors.setdefault(line, []).append(
            f"numty internal error in matmul {cases[0].expr} [numty-internal]"
        )
        raw = raw + f"\ncases.py:{line}: error: numty internal error [numty-internal]"
        return reveals, errors, raw

    monkeypatch.setattr(d, "run_mypy", breaking_run)
    with pytest.raises(AssertionError, match=r"\[numty-internal\]"):
        d.check(cases, tmp_path)


ARRAY = "numpy.ndarray[tuple[{}], numpy.dtype[{}]]"
F32 = "numpy.floating[numpy._typing._nbit_base._32Bit]"
C64 = (
    "numpy.complexfloating[numpy._typing._nbit_base._32Bit, "
    "numpy._typing._nbit_base._32Bit]"
)


@pytest.mark.parametrize(
    "revealed, value, expected",
    [
        (ARRAY.format("Literal[2], Literal[3]", "numpy.float64"), np.zeros((2, 3)), None),
        (ARRAY.format("Literal[2], Literal[3]", "numpy.float64"), np.zeros((3, 2)), "WRONG_SHAPE"),
        (ARRAY.format("Literal[2]", "numpy.float64"), np.zeros((2, 1)), "WRONG_SHAPE"),
        (ARRAY.format("Literal[2]", "numpy.float64"), np.zeros(2, np.float32), "WRONG_DTYPE"),
        (ARRAY.format("Literal[2]", F32), np.zeros(2, np.float32), None),
        (ARRAY.format("Literal[2]", C64), np.zeros(2, np.complex64), None),
        (ARRAY.format("Literal[2]", C64), np.zeros(2, np.complex128), "WRONG_DTYPE"),
        # Unknown dims, unknown rank and unknown dtypes claim nothing.
        (ARRAY.format("Any, Literal[3]", "numpy.float64"), np.zeros((9, 3)), None),
        (ARRAY.format("Any, ...", "Any"), np.zeros((9, 3), np.int8), None),
        (ARRAY.format("?U@7, Literal[3]", "numpy.float64"), np.zeros((9, 3)), None),
        (ARRAY.format("()", "numpy.float64"), np.float64(1.0), None),
        # Symbolic dims are evaluated under SYMBOL_SIZES (N=3, M=5).
        (ARRAY.format("N, M", "numpy.float64"), np.zeros((3, 5)), None),
        (ARRAY.format("N+1, N*M", "numpy.float64"), np.zeros((4, 15)), None),
        (ARRAY.format("N//2+1", "numpy.float64"), np.zeros(2), None),
        (ARRAY.format("N-1", "numpy.float64"), np.zeros(3), "WRONG_SHAPE"),
        # Tuples and lists of arrays compare item by item.
        (
            "tuple[{}, {}]".format(
                ARRAY.format("Literal[2]", "numpy.float64"),
                ARRAY.format("Literal[3]", "numpy.float64"),
            ),
            (np.zeros(2), np.zeros(4)),
            "WRONG_SHAPE",
        ),
        (
            "builtins.list[{}]".format(ARRAY.format("Literal[2]", "numpy.float64")),
            [np.zeros(2), np.zeros(2)],
            None,
        ),
    ],
)
def test_comparison_rules(revealed: str, value: object, expected: str | None) -> None:
    assert d._compare(d.parse_type(revealed), value) == expected


def test_symbolic_claims_are_checked_at_every_size(tmp_path: Path) -> None:
    # `N+1` is right for every N; `N-1` for `a[1:]` is right until the
    # axis is empty, where numpy returns 0 and the formula says -1.
    sizes = d.SIZE_ASSIGNMENTS
    assert any(0 in s.values() for s in sizes)
    assert {s["N"] % 2 for s in sizes if s["N"]} == {0, 1}
    revealed = d.parse_type(ARRAY.format("N//2+1", "numpy.float64"))
    assert d._compare(revealed, np.zeros(2), {"N": 3}) is None
    assert d._compare(revealed, np.zeros(2), {"N": 4}) == "WRONG_SHAPE"
    assert d._compare(revealed, np.zeros(3), {"N": 4}) is None

    grow = d.Case("np.pad(a0, 1)", [("a0", "F64", ("N",))])
    shrink = d.Case("a0[1:]", [("a0", "F64", ("N",))])
    # Off by one for every N >= 2, but (0,) + (0,) at N=0: the error
    # is about sizes in general and stands, since numpy raises at the
    # other three assignments.
    off = d.Case("a0[1:] + a0", [("a0", "F64", ("N",))])
    findings, stats = d.check([grow, shrink, off], tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    assert stats["agree: exact shape"] == 2 * len(sizes) - 1, stats
    assert stats[d.BELOW_DOMAIN] == 1, stats
    assert stats[d.SPECIAL_SIZES] == 1, stats
    assert stats["numpy raises, flagged"] == len(sizes) - 1, stats
    # An error on code numpy accepts at every size is still a finding.
    fine = d.Case("a0 + a0", [("a0", "F64", ("N",))])
    source, lines = d.render([fine])
    assert "reveal_type(a0 + a0)" in source
    assert d._negative_dim("shapes (N-1,) vs (N,)", {"N": 0})
    assert not d._negative_dim("shapes (N-1,) vs (N,)", {"N": 3})
    assert not d._negative_dim("different sizes: 2*M vs M", {"M": 0})
    assert not d._negative_dim("axis -1 is out of range (shape (N,))", {"N": 0})

    # A claim that is wrong without going negative is a finding, and
    # says which sizes exposed it.
    wrong = d.Finding("WRONG_SHAPE", shrink, "N", "shape (0,)", {"N": 0})
    assert "numpy with N=0" in str(wrong)


def test_sizes_with_parentheses_are_read_whole() -> None:
    assert d._split_top("max(L+1, N), K", ", ") == ["max(L+1, N)", "K"]
    assert d._split_top("tuple[max(L+1, N), K], int", ", ") == ["tuple[max(L+1, N), K]", "int"]
    shape = d.parse_type("ndarray[tuple[max(L+1, min(N, 3)), K], dtype[float64]]").args[0]
    assert [size.name for size in shape.args] == ["max(L+1, min(N, 3))", "K"]

    assert list(d._formulas("shapes (max(N-2, 0)+1, M) vs (N-1,)")) == ["max(N-2, 0)+1", "M", "N-1"]
    assert list(d._formulas("shape N-1 M -> 2*(N - 1)")) == ["N-1", "M", "2*(N - 1)"]
    for text, sizes, negative in [
        ("max(N-2, 0)", {"N": 1}, False),
        ("max(N-2, 0)-1", {"N": 1}, True),
        ("F64[max(N-2, 0), M-1]", {"N": 1, "M": 0}, True),
        ("F64[max(N-2, 0), M-1]", {"N": 1, "M": 1}, False),
        ("2-max(M, N)", {"M": 1, "N": 3}, True),
        ("min(N-2, 0)", {"N": 1}, True),
        ("(N-1)//2", {"N": 0}, True),
        ("(N-2)*(N-2)", {"N": 0}, False),
        ("N-1 -> N", {"N": 0}, True),
        ("shapes (N, M-1) differ", {"N": 1, "M": 0}, True),
    ]:
        assert d._negative_dim(text, sizes) == negative, (text, sizes)


def test_generic_call_reference() -> None:
    # The oracle's own reading of a signature with formula dims: bind
    # the names from the argument shapes, then build what the return
    # spells. It has to be right for the comparison to mean anything.
    g = d.Helper("g", [("F64", ("N", "N+1")), ("I64", ("2*M", 3))], ("F32", ("N+M", "2*N+1")))
    assert g.signature() == 'def g(x0: F64[N, "N+1"], x1: I64["2*M", 3]) -> F32["N+M", "2*N+1"]:'
    out = g(np.ones((4, 5)), np.ones((6, 3), dtype=np.int64))
    assert out.shape == (7, 9) and out.dtype == np.float32
    with pytest.raises(ValueError):  # N+1 is 5, not 6
        g(np.ones((4, 6)), np.ones((6, 3), dtype=np.int64))
    with pytest.raises(ValueError):  # no M makes 2*M equal 5
        g(np.ones((4, 5)), np.ones((5, 3), dtype=np.int64))
    with pytest.raises(ValueError):  # the literal 3
        g(np.ones((4, 5)), np.ones((6, 2), dtype=np.int64))
    with pytest.raises(ValueError):  # rank
        g(np.ones(4), np.ones((6, 3), dtype=np.int64))
    with pytest.raises(TypeError):  # dtype
        g(np.ones((4, 5)), np.ones((6, 3)))
    words = d.Helper("h", [("F64", ("rows", "cols+1"))], ("F64", ("rows",)), words=True)
    assert words.signature() == 'def h(x0: F64["rows cols+1"]) -> F64["rows"]:'
    solved = d.Helper("s", [("F64", ("N+2",))], ("F64", ("N",)))
    assert solved(np.ones(2)).shape == (0,)
    with pytest.raises(ValueError):
        solved(np.ones(1))


def test_generic_call_kinds() -> None:
    # The same contract declared on a class. Each kind has to render to
    # source whose call text also runs against the reference.
    for kind, text in {
        "function": "g7(a)",
        "method": "C7().g7(a)",
        "static": "C7.g7(a)",
        "class": "C7.g7(a)",
        "callable": "C7()(a)",
    }.items():
        g = d.Helper("g7", [("F64", ("N",))], ("F64", ("N", "N+1")), kind=kind)
        assert g.call("a") == text
        ns: dict[str, object] = {"a": np.ones(4)}
        g.bind(ns)
        assert eval(text, ns).shape == (4, 5), kind
    static = d.Helper("g7", [("F64", ("N",))], ("F64", ("N",)), kind="static")
    assert static.definition() == [
        "class C7:",
        "    @staticmethod",
        "    def g7(x0: F64[N]) -> F64[N]:",
        "        raise NotImplementedError",
    ]
    method = d.Helper("g7", [("F64", ("N",))], ("F64", ("N",)), kind="callable")
    assert method.definition()[1] == "    def __call__(self, x0: F64[N]) -> F64[N]:"


def test_generic_calls_agree_with_the_signature(tmp_path: Path) -> None:
    # Pinned from the generic-call family's first run, where each of
    # these came back with a wrong dim or `Never`.
    def case(helper: d.Helper, *shapes: tuple[object, ...], tail: str = "") -> d.Case:
        params = [(f"a{i}", helper.formals[i][0], shape) for i, shape in enumerate(shapes)]
        args = ", ".join(name for name, _, _ in params)
        return d.Case(f"{helper.name}({args}){tail}", params, [helper])

    leak = d.Helper("g0", [("Bool", ("N+1", "M"))], ("U8", ("2*M+1", "M+2", "N+M+1")))
    unsolved = d.Helper("g1", [("F32", ("2*M", "K", "K"))], ("I64", (3, "K+M")))
    never = d.Helper("g2", [("I64", ("N+1", "M"))], ("F64", ("N", "M+1")))
    capture = d.Helper("g3", [("F64", ("N",)), ("F64", ("N+1",))], ("F64", ("N", 2)))
    own = d.Helper("g4", [("Bool", ("M", 2))], ("F32", ("M", "2*M+1")))
    spelled = d.Helper("g5", [("F32", ("rows", "depth+1"))], ("U8", ("rows", "depth")), words=True)
    cases = [
        case(leak, ("(2*M+1)+1", "N+M")),
        case(unsolved, ("P", "M+K", "M+K")),
        case(never, ("N+3", "N+3"), tail=".T"),
        case(capture, ("N+1",), ("N+2",)),
        case(own, ("2*M+1", 2), tail=".T"),
        case(spelled, ("N+M", "M+3")),
    ]
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    sizes = len(d.SIZE_ASSIGNMENTS)
    # Five are solved exactly, `capture` too, where the caller's N+1 meets the
    # callee's own N. `unsolved` (P need not be even) is unknown.
    assert stats["agree: exact shape"] == 5 * sizes, stats
    assert stats["agree: partial or no claim"] + stats.get(
        "numpy raises, not flagged (unprovable)", 0
    ) == sizes, stats


def test_ts_helper_binds_variadic_segment() -> None:
    # The oracle's reading of a signature carrying *Ts: the shared prefix
    # binds from the actual arrays and the suffix solves like before.
    ts = d.TS_DIM
    g = d.Helper("g", [("F64", (ts, "N", "M"))], ("F64", (ts, "N", "M+1")))
    assert g.signature() == 'def g(x0: F64[Unpack[Ts], N, M]) -> F64[Unpack[Ts], N, "M+1"]:'
    assert g(np.ones((2, 3, 5))).shape == (2, 3, 6)
    # Shared prefix must agree.
    h = d.Helper(
        "h", [("F64", (ts, "N")), ("F64", (ts, "N"))], ("F64", (ts, "N"))
    )
    h(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):  # Ts is (2,) vs (3,)
        h(np.ones((2, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError):  # rank: suffix needs one dim
        g(np.ones((2,)))
    with pytest.raises(TypeError):  # dtype
        bad = d.Helper("b", [("F64", (ts, "N"))], ("F64", (ts, "N")))
        bad(np.ones((2, 3), dtype=np.float32))
    # Formulas over the suffix solve; leading dims before *Ts align too.
    f = d.Helper("f", [("F64", (ts, "M"))], ("F32", (ts, "M+M", "2*M")))
    assert f(np.ones((2, 3))).shape == (2, 6, 6)
    lead = d.Helper("l", [("F64", (2, ts, "N"))], ("F64", (2, ts, "N")))
    assert lead(np.ones((2, 2, 3))).shape == (2, 2, 3)
    with pytest.raises(ValueError):  # leading 2 vs 3
        lead(np.ones((3, 2, 3)))


def test_ts_comparison_substitutes_prefix() -> None:
    # A revealed *Ts has to be substituted with the case's prefix rank
    # before the shape is compared (issue #185).
    f64 = "numpy.dtype[numpy.float64]"
    revealed = f'numpy.ndarray[tuple[*Ts, Literal[4], Literal[6]], {f64}]'
    node = d.parse_type(revealed)
    for prefix, want in (((), [4, 6]), ((2,), [2, 4, 6]), ((2, 6), [2, 6, 4, 6])):
        claim = d.array_claim(node, {"N": 3}, prefix)
        assert claim is not None
        assert claim.dims == want
    assert d._compare(node, np.zeros((4, 6)), {"N": 3}, ()) is None
    assert d._compare(node, np.zeros((2, 4, 6)), {"N": 3}, (2,)) is None
    assert (
        d._compare(node, np.zeros((2, 4, 6)), {"N": 3}, (2, 6)) == "WRONG_SHAPE"
    )
    # Unpack[Ts] spells the same segment.
    unpacked = revealed.replace("*Ts", "Unpack[Ts]")
    assert d._compare(d.parse_type(unpacked), np.zeros((2, 4, 6)), {"N": 3}, (2,)) is None


def test_ts_families_agree_with_the_signature(tmp_path: Path) -> None:
    # Pinned from the *Ts family's first run (issue #185): reductions
    # over the prefix claimed the input shape, and formula returns over
    # *Ts came back as Never. Each of these now solves or bails safely.
    ts = d.TS_DIM

    def case(
        expr: str,
        params: list[tuple[str, str, tuple[object, ...]]],
        helpers: list[d.Helper] | None = None,
    ) -> d.Case:
        return d.Case(expr, params, helpers or [])

    # Same-shape threading, matmul over (*Ts, N, M), and a suffix-axis
    # reduction: exact at every prefix rank.
    add = case("a0 + a1", [("a0", "F64", (ts, "N")), ("a1", "F64", (ts, "N"))])
    matmul = case(
        "np.matmul(a0, a1)",
        [("a0", "F64", (ts, "N", "M")), ("a1", "F64", (ts, "M", "K"))],
    )
    reduce = case(
        "a0.sum(axis=-1, keepdims=True)", [("a0", "F64", (ts, "N", "M"))]
    )
    # Provable total-size clash over *Ts: flagged at every prefix rank.
    bad_reshape = case("a0.reshape((2, 4))", [("a0", "I64", (ts, 2, 3))])
    # Generic helpers carrying *Ts, with formulas over the suffix.
    g = d.Helper("g0", [("F64", (ts, "M"))], ("F32", (ts, "M+1",)))
    call = d.Case("g0(a0)", [("a0", "F64", (ts, "N"))], [g])
    h = d.Helper(
        "h1", [("F64", (ts, "N")), ("F64", (ts, "N"))], ("F64", (ts, "N"))
    )
    conflict = d.Case(
        "h1(a0, a1)",
        [("a0", "F64", (ts, "N")), ("a1", "F64", (ts, "M"))],
        [h],
    )
    cases = [add, matmul, reduce, bad_reshape, call, conflict]
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    n_sizes = len(d.SIZE_ASSIGNMENTS)
    n_prefix = len(d.TS_PREFIXES)
    # Three exact families plus the generic call are exact at every
    # (size, prefix) combination; the reshape clash is flagged, and so is
    # the N/M conflict at the call (a [numty-names] report, on by default
    # since issue 327; the assignments give N and M different sizes).
    assert stats["agree: exact shape"] == 4 * n_sizes * n_prefix, stats
    assert stats["numpy raises, flagged"] == 2 * n_sizes * n_prefix, stats


def test_reshape_into_one_more_row_is_known_in_every_spelling() -> None:
    # P elements into (P+1, -1): the known gap was matched for the function
    # alone, so the method and the starred target (read since #384) were
    # reported as misses on seeds 101 to 125.
    import re

    (pattern,) = [pattern for kind, pattern, _ in d.KNOWN_GAPS if kind == "MISSED_ERROR"]
    for expr in (
        "np.reshape(a0, (a0.shape[0] + 1, -1))",
        "a0.reshape((a0.shape[0] + 1, -1))",
        "a0.reshape(*(a0.shape[0] + 1, -1))",
        "a0.reshape((a0.shape[0] + 1, -1)).reshape(-1)",
        "a0.reshape(*(a0.shape[0] + 1, -1)).reshape(a0.shape)",
    ):
        assert re.search(pattern, expr), expr
    # Other targets are not excused: a miss on them still fails.
    for expr in (
        "a0.reshape((a0.shape[0] + 2, -1))",
        "a0.reshape((a0.shape[0], -1))",
        "a0.reshape(*(a0.shape[1] + 1, -1))",
        "np.reshape(a0, (*a1.shape, -1))",
        "a0.reshape((2 * a0.shape[0], -1))",
    ):
        assert not re.search(pattern, expr), expr


def test_known_gaps_are_narrow() -> None:
    # A known gap excuses one finding kind on one call shape, nothing else.
    import re

    for kind, pattern, why in d.KNOWN_GAPS:
        assert kind in {"WRONG_SHAPE", "WRONG_DTYPE", "CLAIM_ON_ERROR", "MISSED_ERROR", "FALSE_POSITIVE"}
        assert why
        assert not re.search(pattern, "np.zeros((2, 3)) + np.zeros((2, 3))")


def test_squeeze_of_a_named_one_is_known_in_both_spellings(tmp_path: Path) -> None:
    # Issue 351: squeeze keeps an axis written `N+1`, which numpy drops at
    # N=0. The function and the method are the same decision; the method
    # was reported as a wrong shape on seeds 101 to 125.
    shape = ("N+1", "2*M+1")
    cases = [
        d.Case("np.squeeze(a0)", [("a0", "F64", shape)]),
        d.Case("a0.squeeze()", [("a0", "F64", shape)]),
    ]
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    # Each spelling, under the assignment with N=0 and the one with M=0.
    assert stats[d.NAMED_ONE] == 4, stats
    # An axis argument is another call, and is not excused.
    sizes = {"N": 0, "M": 5}
    assert not d._squeeze_of_a_named_one(d.Case("a0.squeeze(axis=0)", [("a0", "F64", shape)]), sizes)
    assert not d._squeeze_of_a_named_one(d.Case("a0.squeeze()", [("a0", "F64", ("N+2", "M"))]), sizes)


def test_cov_of_one_named_variable_is_the_squeeze_decision(tmp_path: Path) -> None:
    # Seeds 140 and 199: np.cov squeezes its result, so `N+1` variables at
    # N=0 give `()` where numty says `(N+1, N+1)`. Only the first axis counts.
    cases = [
        d.Case("np.cov(a0)", [("a0", "F32", ("N+1", "M"))]),
        d.Case("np.cov(a0)", [("a0", "I64", ("N+1", "N+2"))]),
    ]
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    assert stats[d.NAMED_ONE] == 2, stats
    sizes = {"N": 0, "M": 5}
    assert not d._squeeze_of_a_named_one(d.Case("np.cov(a0)", [("a0", "F64", ("M", "N+1"))]), sizes)
    assert not d._squeeze_of_a_named_one(d.Case("np.cov(a0, a0)", [("a0", "F64", ("N+1", "M"))]), sizes)


def test_a_reshape_that_fits_at_nine_is_not_a_miss(tmp_path: Path) -> None:
    # Seed 141: N*N elements into (N, 3, 3, -1) work when 9 divides N,
    # which no probe size up to 6 does.
    case = d.Case("a0.reshape((*a1.shape, -1))", [("a0", "U8", ("N", "N")), ("a1", "F64", ("N", 3, 3))])
    assert not d._always_raises(case)
    findings, _ = d.check([case], tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)


def test_a_fit_at_size_zero_only_is_counted(tmp_path: Path) -> None:
    # M*P*P elements into (3*M*K*K,) need P*P to be 3*K*K, or a size to be 0.
    case = d.Case("a0.reshape((a1.size,))", [("a0", "U8", ("M", "P", "P")), ("a1", "U8", ("M", "K", "K", 3))])
    assert d._always_raises(case) and d._fits_at_zero(case)
    findings, stats = d.check([case], tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    assert stats[d.ZERO_FIT] >= 1, stats
    # Seed 207: P*P is never 3, so with (3*M,) numty reports the line.
    known = d.Case("a0.reshape((a1.size,))", [("a0", "U8", ("M", "P", "P")), ("a1", "U8", ("M", 3))])
    findings, stats = d.check([known], tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    assert stats["numpy raises, flagged"] >= 1, stats
    # A rejection that no size lifts is still a miss.
    never = d.Case("a0.reshape((7,))", [("a0", "F64", (2, "N", 2))])
    assert d._always_raises(never) and not d._fits_at_zero(never)


# Expressions the oracle once caught numty getting wrong, pinned so they
# stay fixed whatever the generator happens to produce. `raises` marks
# the ones numpy rejects: numty must flag those rather than type them.
REGRESSIONS: list[tuple[str, bool]] = [
    # #166: an inline complex operand was typed against the float overload.
    ("np.zeros((3, 2, 2, 3)) * np.ones((5, 5, 5), dtype=np.complex64)", True),
    ("np.zeros((3, 2)) + np.ones((3, 2), dtype=np.complex64)", False),
    ("np.ones((2, 3), dtype=np.int8) @ np.ones((3,), dtype=np.complex128)", False),
    ("np.ones((3,), dtype=np.float32) ** np.ones((3,), dtype=np.complex128)", False),
    ("np.ones((6,), dtype=np.int8) // np.ones((6,), dtype=np.complex64)", True),
    ("np.ones((4,)) % np.ones((4,), dtype=np.complex128)", True),
    # #167: searchsorted only searches a 1-D array.
    ("np.searchsorted(np.ones((3, 3)), np.ones((6,)))", True),
    ("np.searchsorted(np.ones((3,)), np.ones((6, 2)))", False),
    # #168: ascontiguousarray/asfortranarray lift 0-d to (1,).
    ("np.ascontiguousarray(np.ones(()))", False),
    ("np.asfortranarray(np.ones((), dtype=np.float32))", False),
    # asfortranarray had no hook: the stubs keep `()` for a complex input.
    ("np.asfortranarray(np.zeros((), dtype=np.complex64))", False),
    ("np.asfortranarray(np.ones((2, 3)), dtype=np.float32)", False),
    # #170: argsort treats a 0-d array as one element.
    ("np.argsort(np.zeros((), dtype=np.uint8), axis=0)", False),
    ("np.zeros(()).argsort()", False),
    # Found by the oracle itself.
    ("np.percentile(np.zeros((5, 3), dtype=np.float16), np.zeros((2,)))", False),
    ("np.quantile(np.ones((4, 4), dtype=np.float32), 0.5, axis=0)", False),
    ("np.gradient(np.ones((1, 6, 3), dtype=np.int64), axis=1)", False),
    ("np.gradient(np.zeros((4, 1, 5)), axis=-2)", True),
    ("np.fft.fft2(np.zeros((4,)))", True),
    ("np.fft.rfft(np.zeros((5, 6), dtype=np.complex64))", True),
    ("np.fft.fft(np.zeros((5, 6), dtype=np.complex64))", False),
    ("np.fft.irfft(np.ones((2,), dtype=np.complex64), n=5)", False),
    ("np.fft.irfft(np.ones((4, 6)))", False),
    ("np.linspace((2, 2), 7)", False),
    ("np.average(np.zeros((4, 2, 6), dtype=np.uint8), axis=2, weights=np.ones((6,)))", False),
    ("np.average(np.ones((5, 4), dtype=np.complex64), axis=1, weights=np.ones((4,)))", False),
    ("np.clip(np.zeros((5, 6), dtype=bool), 0, np.ones((5, 6), dtype=np.uint8))", False),
    ("np.ones((4,), dtype=bool) ** 2", False),
    ("2 ** np.ones((4,), dtype=bool)", False),
    ("np.zeros((1, 6), dtype=bool).round()", False),
    ("np.angle(np.zeros((3, 2), dtype=np.complex64))", False),
    ("np.cbrt(np.ones((4, 3), dtype=np.complex64))", True),
    ("np.arctan2(np.ones((6,), dtype=np.int8), np.zeros((6,), dtype=np.uint8))", False),
    ("np.correlate(np.zeros(()), np.ones((2,)))", True),
    ("np.zeros(()).mean(axis=0, keepdims=True)", True),
    ("np.zeros(()).sum(axis=0, keepdims=True)", False),
    # permute_dims took `axes=` by keyword as no axes, and reversed.
    ("np.permute_dims(np.ones((5, 4, 2, 2), dtype=np.float16), axes=(1, 2, 0, 3))", False),
    ("np.permute_dims(np.ones((3, 3, 4), dtype=np.int32), axes=(0, 2, 1))", False),
    # #183: symbolic mode never failed on a missed error. Sampling the
    # "numpy raises, not flagged" bucket found these assignment-proof
    # rejections (literal axis out of range for a known rank, rank
    # outside the supported range, literal clashes): numty now flags them.
    ("np.array_split(np.ones((5, 7, 7)), 3, axis=3)", True),
    ("np.amax(np.ones((5,)), axis=-2)", True),
    ("np.median(np.ones((7,)), axis=-2)", True),
    ("np.array_split(np.ones((3,)), 2, axis=1)", True),
    ("np.ones((5,)).trace()", True),
    ("np.take(np.ones((5, 5)), [[0], [0]], axis=-3)", True),
    ("np.diag(np.ones((3, 2, 3)))", True),
    ("np.count_nonzero(np.ones((4, 3)), axis=-3)", True),
    ("np.diagonal(np.ones((3,)))", True),
    ("np.corrcoef(np.ones((5, 5, 5)))", True),
    ("np.cov(np.zeros((5, 6, 5, 2)))", True),
    ("np.dstack([np.ones((4, 3)), np.ones((2,))])", True),
    ("np.where(np.zeros((7, 4)), np.ones((7, 3, 2)), np.ones((2, 3)))", True),
    ("np.cross(np.ones((5, 7, 2)), np.ones((3, 4)))", True),
    ("np.amin(np.ones((5,)), axis=1)", True),
    ("np.ptp(np.ones((5,)), axis=1)", True),
]


def test_empty_axis_is_not_a_size_mismatch(tmp_path: Path) -> None:
    # Found by the zero-size assignments: `2*M` and `M` are the same
    # size when M is 0, so numpy accepts these and numty must not call
    # them a mismatch. `M+1` vs `M` differ for every M and still error.
    params: list[tuple[str, str, tuple[object, ...]]] = [
        ("a0", "F64", (2, "M")),
        ("a1", "F64", ("M",)),
    ]
    mono: list[tuple[str, str, tuple[object, ...]]] = [
        ("a0", "F64", ("N", "M", 2)),
        ("a1", "I64", ("M", "N")),
    ]
    cases = [
        d.Case("np.vdot(a0, a1)", params),
        d.Case("np.vdot(a0, a1)", mono),
        d.Case("a0.ravel() + a1", params),
        d.Case("np.vdot(np.pad(a1, (0, 1)), a1)", params),
    ]
    empty = {"N": 3, "M": 0, "K": 7, "P": 4}
    for case in cases[:3]:
        assert not isinstance(d.evaluate(case, empty), Exception), case.expr
    assert isinstance(d.evaluate(cases[3], empty), Exception)
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    # The pad case is flagged under all four assignments. `2*M` against
    # `M` is a [numty-names] report (on by default since issue 327), not
    # a claim: it counts as flagged where numpy raises (M > 0) and is
    # judged by the shape where numpy accepts it (M == 0).
    assert stats["numpy raises, flagged"] == 2 * len(d.SIZE_ASSIGNMENTS) - 1, stats


def test_regressions_stay_fixed(tmp_path: Path) -> None:
    cases = [d.Case(expr) for expr, _ in REGRESSIONS]
    for case, (expr, raises) in zip(cases, REGRESSIONS):
        # Guard the table itself: `raises` must describe numpy today.
        assert isinstance(d.evaluate(case), Exception) == raises, expr
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    expected = sum(1 for _, raises in REGRESSIONS if raises)
    assert stats.get("numpy raises, flagged", 0) == expected, stats


def test_regressions_from_unseen_seeds(tmp_path: Path) -> None:
    # Second batch, from seeds the first round of fixes never saw.
    table = [
        ("np.nanmean(np.ones((), dtype=np.float32), axis=0)", False),
        ("np.mean(np.ones(()), axis=0)", True),
        ("np.broadcast_to(np.ones((1,)), ())", True),
        ("np.broadcast_to(np.ones(()), (3,))", False),
        ("np.quantile(np.ones((4, 4), dtype=np.complex128), 0.5)", True),
        ("np.fft.rfft2(np.zeros(()))", True),
        ("np.fft.rfft2(np.zeros((2, 4, 6)))", False),
    ]
    cases = [d.Case(expr) for expr, _ in table]
    for case, (expr, raises) in zip(cases, table):
        assert isinstance(d.evaluate(case), Exception) == raises, expr
    findings, stats = d.check(cases, tmp_path)
    assert not findings, "\n".join(str(f) for f in findings)
    assert stats.get("numpy raises, flagged", 0) == sum(1 for _, r in table if r), stats
