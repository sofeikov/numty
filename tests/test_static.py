"""Static checks: each bad fixture must fail mypy with exactly one error."""
import os
import re
import runpy
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
# A dedicated cache dir, cleared once per suite run: mypy does not reliably
# invalidate plugin results across plugin edits, so never reuse the default
# cache (or a previous run's) here. Within one run the plugin is fixed, so
# incremental caching across fixtures stays fast.
# Under pytest-xdist each worker gets its own cache dir (via
# PYTEST_XDIST_WORKER) so parallel mypy runs do not thrash each other.
_WORKER = os.environ.get("PYTEST_XDIST_WORKER", "")
CACHE = ROOT / (".mypy-test-cache" if not _WORKER else f".mypy-test-cache-{_WORKER}")

# Session batch: one mypy run over every fixture serves all default-flag
# single-file checks from memory. Per-file subprocesses cost ~0.1s of
# startup each (≈20s for the suite); one batched run is ~2-3s cold and
# ~0.08s warm. Flagged / multi-file runs still use subprocesses (with a
# per-flag cache dir so option changes do not invalidate the default cache).
_BATCH_RESULTS: dict[str, tuple[int, str]] = {}
_BATCH_READY = False


def _ensure_batch() -> None:
    global _BATCH_READY
    if _BATCH_READY:
        return
    _BATCH_READY = True
    # Not the files a test writes and removes while it runs
    # (`_tmp_expr_bad.py`): another worker's batch could list one and
    # find it gone, and mypy then stops with "Cannot read file".
    files = sorted(path for path in FIXTURES.glob("*.py") if not path.name.startswith("_tmp_"))
    if not files:
        return
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(CACHE), *map(str, files)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    # mypy exits 0 or 1. Anything else is a crash or a killed process
    # (out of memory on a small runner), and its output stops partway:
    # the fixtures after that point would read as clean. Fail here, with
    # the reason; the tests after this one run mypy per file.
    assert result.returncode in (0, 1), (
        f"batched mypy run exited with {result.returncode}\n"
        f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
    per_file: dict[str, list[str]] = {f.name: [] for f in files}
    for line in result.stdout.splitlines():
        # mypy prints paths relative to cwd (tests/fixtures/<name>:...).
        # Match by prefix to avoid false positives from message text.
        for f in files:
            if line.startswith(f"tests/fixtures/{f.name}:") or line.startswith(f"{f}:"):
                per_file[f.name].append(line)
                break
            # Absolute-path fallback (cwd variations).
            if line.startswith(f"{str(f)}:"):
                per_file[f.name].append(line)
                break
    for f in files:
        lines = per_file[f.name]
        n_errors = sum(1 for line in lines if ": error:" in line)
        if n_errors == 0:
            stdout = ("".join(line + "\n" for line in lines)
                      + "Success: no issues found in 1 source file\n")
            _BATCH_RESULTS[f.name] = (0, stdout)
        else:
            stdout = ("".join(line + "\n" for line in lines)
                      + f"Found {n_errors} error{'s' if n_errors != 1 else ''}"
                        f" in 1 file (checked 1 source file)\n")
            _BATCH_RESULTS[f.name] = (1, stdout)


@pytest.fixture(scope="session", autouse=True)
def _fresh_mypy_cache() -> Iterator[None]:
    global _BATCH_READY
    _BATCH_RESULTS.clear()
    _BATCH_READY = False
    shutil.rmtree(CACHE, ignore_errors=True)
    # Flag-specific caches (see run_mypy) live beside CACHE.
    for extra in CACHE.parent.glob(CACHE.name + "-flags-*"):
        shutil.rmtree(extra, ignore_errors=True)
    yield
    shutil.rmtree(CACHE, ignore_errors=True)
    for extra in CACHE.parent.glob(CACHE.name + "-flags-*"):
        shutil.rmtree(extra, ignore_errors=True)
    _BATCH_RESULTS.clear()
    _BATCH_READY = False


def _cache_for_flags(flags: tuple[str, ...]) -> Path:
    if not flags:
        return CACHE
    import hashlib

    digest = hashlib.md5(" ".join(flags).encode()).hexdigest()[:12]
    return CACHE.parent / f"{CACHE.name}-flags-{digest}"


# `numty-names` is on by default (issue 327). A test of the names-off
# mode (two different names meet silently, a broadcast of them is `?U`)
# passes this; such runs bypass the batch and share one flagged cache.
NAMES_OFF = ("--disable-error-code", "numty-names")


def run_mypy(*paths: Path, flags: tuple[str, ...] = ()) -> "subprocess.CompletedProcess[str]":
    # Fast path: default-flag single-fixture checks are served from the
    # session batch (no new subprocess, no cache thrashing).
    if not flags and len(paths) == 1:
        try:
            single = Path(paths[0])
        except Exception:
            single = None  # type: ignore[assignment]
        if single is not None and single.parent == FIXTURES and single.suffix == ".py":
            _ensure_batch()
            hit = _BATCH_RESULTS.get(single.name)
            if hit is not None:
                returncode, stdout = hit
                return subprocess.CompletedProcess(
                    args=[], returncode=returncode, stdout=stdout, stderr=""
                )
    # PYTHONPATH (not MYPYPATH) is what lets mypy import the local plugin.
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    cache_dir = _cache_for_flags(flags)
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(cache_dir), *flags, *map(str, paths)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def assert_single_error(
    result: "subprocess.CompletedProcess[str]",
    *fragments: str,
    line: "int | None" = None,
) -> None:
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    for fragment in fragments:
        assert fragment in errors[0], result.stdout
    if line is not None:
        assert int(errors[0].split(":")[1]) == line, result.stdout


def reveals_by_line(result: "subprocess.CompletedProcess[str]") -> dict[int, str]:
    """Index mypy `Revealed type` notes by source line (single-file run).

    Annotation pins accept Any, so exact-shape claims need golden reveals
    compared per line (issue #71): unordered substring checks let swapped
    shapes pass.
    """
    out: dict[int, str] = {}
    for text in result.stdout.splitlines():
        if "Revealed type" not in text:
            continue
        lineno = int(text.split(":")[1])
        assert lineno not in out, result.stdout
        out[lineno] = text.split("Revealed type is", 1)[1].strip()
    return out


def test_good_code_is_clean() -> None:
    result = run_mypy(FIXTURES / "static_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_rank.py"),
        "tuple[int]",
        "tuple[Literal[2], Literal[3]]",
    )


def test_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_size.py"),
        "tuple[Literal[3], Literal[2]]",
        "tuple[Literal[2], Literal[3]]",
    )


def test_matmul_inner_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_inner.py"),
        "matmul inner dimensions disagree: 3 vs 2",
    )


def test_matmul_batch_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_batch.py"),
        "matmul batch dimensions disagree",
        "(5,)",
        "(4,)",
    )


def test_matmul_operator_mismatch() -> None:
    # Issue #140: @ checks exactly like np.matmul: inner, batch,
    # chained, vector, 0-d, scalar and @= fail with the same
    # [numty-shape] message and no mechanical [operator] duplicate.
    result = run_mypy(FIXTURES / "bad_matmul_operator.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 7, result.stdout
    assert "matmul inner dimensions disagree: 3 vs 2" in errors[0], result.stdout
    assert "matmul batch dimensions disagree" in errors[1], result.stdout
    assert "(5,)" in errors[1] and "(4,)" in errors[1], result.stdout
    assert "matmul inner dimensions disagree: 4 vs 2" in errors[2], result.stdout
    assert "matmul inner dimensions disagree: 3 vs 4" in errors[3], result.stdout
    assert "matmul operand 0 has no dimensions (a 0-d array)" in errors[4], result.stdout
    assert "matmul operand 1 has no dimensions (a scalar float)" in errors[5], result.stdout
    assert "matmul inner dimensions disagree: 3 vs 2" in errors[6], result.stdout
    assert all("[numty-shape]" in line for line in errors), result.stdout
    assert not [line for line in errors if "[operator]" in line], result.stdout


def test_matmul_operator_ok_clean_and_runs() -> None:
    # Issue #140: correct @ solves precise shapes (no more Any) and the
    # runtime oracle agrees, including batched, chained, vector, @=
    # and *Ts forms.
    result = run_mypy(FIXTURES / "matmul_operator_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        14: f'"numpy.ndarray[tuple[Literal[2], Literal[4]], {f64}]"',
        15: f'"numpy.ndarray[tuple[Literal[2], Literal[4]], {f64}]"',
        20: f'"numpy.ndarray[tuple[Literal[5], Literal[2], Literal[4]], {f64}]"',
        25: f'"numpy.ndarray[tuple[Literal[2], Literal[5]], {f64}]"',
        29: '"numpy.float64"',
        30: f'"numpy.ndarray[tuple[Literal[2]], {f64}]"',
        31: f'"numpy.ndarray[tuple[Literal[4]], {f64}]"',
        37: f'"numpy.ndarray[tuple[Literal[2], Literal[2]], {f64}]"',
        48: f'"numpy.ndarray[tuple[*Ts, Literal[4], Literal[6]], {f64}]"',
    }, result.stdout
    assert _run_fixture("matmul_operator_ok.py") == [
        "(2, 4)",
        "(2, 4)",
        "(5, 2, 4)",
        "(2, 5)",
        "0.0",
        "(2,)",
        "(4,)",
        "(2, 2)",
    ]


def assert_operator_mismatch(result: "subprocess.CompletedProcess[str]", *fragments: str) -> None:
    """Our solver message, plus mypy's generic operator error on top."""
    assert result.returncode == 1, result.stdout
    ours = [line for line in result.stdout.splitlines() if fragments[0] in line]
    assert len(ours) == 1, result.stdout
    for fragment in fragments[1:]:
        assert fragment in ours[0], result.stdout
    rest = [line for line in result.stdout.splitlines() if ": error:" in line and line not in ours]
    assert rest and all("Unsupported operand" in line for line in rest), result.stdout


def test_broadcast_mismatch() -> None:
    # Issue #148: single targeted error, no mechanical [operator] duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0",
        "3 vs 4",
        "(2, 3)",
        "(2, 4)",
    )


def test_broadcast_abstract_dtype_mismatch() -> None:
    # Issue #217: the broadcast check does not depend on the dtype.
    # Non-concrete dtypes (floating, Any, intp) used to skip the check
    # and keep the left shape or dissolve to Any.
    result = run_mypy(FIXTURES / "bad_broadcast_abstract_dtype.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    for line in errors:
        assert "broadcast shapes disagree at trailing axis 0" in line, result.stdout
        assert "[numty-broadcast]" in line, result.stdout
    assert "3 vs 4" in errors[0] and "3 vs 4" in errors[1], result.stdout
    assert "N-1 vs N" in errors[2] and "N-1 vs N" in errors[3], result.stdout


def test_unknown_broadcast_keeps_rank_and_dtype() -> None:
    # Issue #56: one unprovable axis used to dissolve the whole result
    # into Any; now the axis is a fresh unknown and rank, known dims
    # and dtype survive. Issue #138: a literal against a symbolic dim
    # is likewise unprovable, so it mints a fresh unknown instead of
    # claiming the literal.
    result = run_mypy(FIXTURES / "unknown_broadcast_ok.py", flags=NAMES_OFF)
    assert result.returncode == 0, result.stdout
    notes = [
        re.sub(r"\?U@\d+[a-z]?", "?U", line.split('Revealed type is "', 1)[1])
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    f64 = "numpy.dtype[numpy.float64]"
    assert notes == [
        f'numpy.ndarray[tuple[?U, Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[?U, Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[?U, Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[P, D], {f64}]"',
        f'numpy.ndarray[tuple[?U, Literal[3]], {f64}]"',
    ], result.stdout
    # By default (numty-names on, issue 327) the two different names are
    # reported where they meet: N vs M twice, and D vs P in the matmul.
    on = _errors_by_line(run_mypy(FIXTURES / "unknown_broadcast_ok.py"))
    assert sorted(on) == [34, 36, 37], on
    assert all(len(on[line]) == 1 and on[line][0].endswith("[numty-names]") for line in on), on
    assert "N and M are different names" in on[34][0] and "D and P are different names" in on[36][0], on
    assert _run_fixture("unknown_broadcast_ok.py") == [
        "(3, 3) float64",
        "(4, 3)",
        "(40, 7)",
    ]


def test_unknown_broadcast_downstream_error() -> None:
    # Issue #56: the known inner dims still check through the unknown,
    # so the 3-vs-4 matmul bug is caught instead of passing silently.
    assert_single_error(
        run_mypy(FIXTURES / "bad_unknown_broadcast_downstream.py"),
        "matmul inner dimensions disagree: 3 vs 4",
        line=15,
    )


def test_broadcast_int_symbolic_mints_unknown() -> None:
    # Issue #138: literal-vs-symbolic claimed the literal; now it mints
    # a fresh ?U (1s and same-name symbolics stay precise).
    result = run_mypy(FIXTURES / "broadcast_int_symbolic_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [
        re.sub(r"\?U@\d+[a-z]?", "?U", line.split('Revealed type is "', 1)[1])
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    f64 = "numpy.dtype[numpy.float64]"
    assert notes == [
        f'numpy.ndarray[tuple[?U], {f64}]"',
        f'numpy.ndarray[tuple[?U], {f64}]"',
        f'numpy.ndarray[tuple[N], {f64}]"',
        f'numpy.ndarray[tuple[N], {f64}]"',
        f'numpy.ndarray[tuple[N], {f64}]"',
    ], result.stdout
    assert _run_fixture("broadcast_int_symbolic_ok.py") == [
        "(5,)",
        "(3,)",
    ]


def test_unknown_slice_keeps_sibling_dims() -> None:
    # Issue #57: a variable slice bound used to bail the whole getitem
    # to Any; now the sliced axis is a fresh unknown and the rest keeps
    # checking (a full-range reversal keeps the symbolic dim exactly).
    result = run_mypy(FIXTURES / "unknown_slice_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [
        re.sub(r"\?U@\d+[a-z]?", "?U", line.split('Revealed type is "', 1)[1])
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    f64 = "numpy.dtype[numpy.float64]"
    assert notes == [
        # A bound over `int` variables is a formula over them: still an
        # unknown, compared only under the opt-in code (symbolic_slice.py).
        f'numpy.ndarray[tuple[?bs, Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[-?i+5, Literal[7]], {f64}]"',
        f'numpy.ndarray[tuple[Literal[5], ?k], {f64}]"',
        f'numpy.ndarray[tuple[Literal[5], Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[N, Literal[3]], {f64}]"',
        f'numpy.ndarray[tuple[N-1, Literal[3]], {f64}]"',
    ], result.stdout
    assert _run_fixture("unknown_slice_ok.py") == [
        "(32, 3)",
        "(4, 7)",
        "(5, 3)",
        "(5, 3)",
        "(6, 3)",
        "(5, 3)",
    ]


def test_unknown_slice_downstream_error() -> None:
    # Issue #57: the minibatch slice keeps the feature width, so the
    # 3-vs-7 matmul bug is caught instead of passing silently.
    assert_single_error(
        run_mypy(FIXTURES / "bad_unknown_slice_downstream.py"),
        "matmul inner dimensions disagree: 3 vs 7",
        line=10,
    )


def test_good_path_precision_visible() -> None:
    result = run_mypy(FIXTURES / "static_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 35, result.stdout
    assert any(
        "tuple[Literal[2], Literal[2]]" in line and "|" in line for line in notes
    ), result.stdout
    assert any("tuple[Literal[5]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[5], Literal[2]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[2], Literal[2]]" in line for line in notes), result.stdout
    assert any(
        "tuple[Literal[2], Literal[3], Literal[2]]" in line for line in notes
    ), result.stdout
    assert any("tuple[Literal[2], Literal[3]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[3]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[2], Literal[4]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[2], Literal[3]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[3], Literal[2]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[4], Literal[4]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[2], Literal[1]]" in line for line in notes), result.stdout
    assert any('"numpy.float64"' in line for line in notes), result.stdout
    assert any("tuple[Literal[6]]" in line for line in notes), result.stdout
    assert any("tuple[Literal[2], Literal[4], Literal[6]]" in line for line in notes), result.stdout
    assert any(
        "tuple[Literal[5], *Ts, Literal[1], Literal[7]]" in line for line in notes
    ), result.stdout
    assert any("tuple[*Ts, Literal[7]]" in line for line in notes), result.stdout
    assert any(
        "tuple[Literal[5], Literal[6], Literal[6], Literal[7], *Ts, Literal[8]]" in line
        for line in notes
    ), result.stdout


def test_matmul_ts_inner_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_ts_inner.py"),
        "matmul inner dimensions disagree: 5 vs 3",
    )


def test_matmul_ts_batch_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_ts_batch.py"),
        "matmul batch dimensions disagree",
        "(5, *Ts)",
        "(4, *Ts)",
    )


def test_reshape_ts_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_reshape_ts_size.py"),
        "reshape changes total size: 8 is not a multiple of known size 6",
        "(*Ts, 2, 3)",
        "(2, 4)",
    )


def test_reshape_ts_tail_mismatch() -> None:
    # Issue #48: reshape over *Ts claims the whole target shape, so a
    # (*Ts, 6) annotation on a `reshape(6)` body is a return-value error.
    assert_single_error(
        run_mypy(FIXTURES / "bad_ts_reshape_tail.py"),
        "tuple[Literal[6]]",
        "tuple[*Ts, Literal[6]]",
    )


def test_transpose_ts_mismatch() -> None:
    # Issue #48: no annotation can spell a reversed *Ts, so flipping
    # (*Ts, 2) into (2, *Ts) is a return-value error, not a silent pass.
    assert_single_error(
        run_mypy(FIXTURES / "bad_ts_transpose.py"),
        "tuple[*Ts, Literal[2]]",
        "tuple[Literal[2], *Ts]",
    )


def test_index_ts_prefix_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_index_ts_prefix.py"),
        "index 99 is out of range for axis 0 with size 5",
        "(shape (5, *Ts, 7))",
    )


def test_concat_dim_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_concat_dim.py"),
        "concatenate dimension 1 differs: 3 vs 4",
    )


def test_stack_shape_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_stack_shape.py"),
        "stack dimension 0 differs: 2 vs 3",
        "(2, 3)",
        "(3, 2))  [numty-shape]",
    )


def test_join_pins_a_name_to_two_literals() -> None:
    # (M, M, 3) with (2, K, M) along axis 1 needs M to be 2 and 3. Each
    # axis alone is open; the rule refuses them together (shaperules#98).
    # Found by the differential oracle (seeds 126 to 225).
    result = run_mypy(FIXTURES / "bad_join_pins_twice.py")
    assert _messages_by_line(result) == {
        12: [
            "concatenate dimension 2 differs: 3 vs M given the other axes "
            "(shapes (M, M, 3) vs (2, K, M))  [numty-shape]"
        ],
        13: ["stack dimension 1 differs: 2 vs M given the other axes (shapes (M, 2) vs (3, M))  [numty-shape]"],
    }, result.stdout
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[M+3, ?U@14], {_F64}]"',
        15: f'"{_ND}[tuple[?U@15, M+2], {_F64}]"',
    }, result.stdout


def test_stack_empty_sequence() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_stack_empty.py"),
        "stack needs at least one array (got an empty sequence)",
        "[numty-shape]",
    )


def test_concatenate_empty_sequence() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_concat_empty.py"),
        "concatenate needs at least one array (got an empty sequence)",
        "[numty-shape]",
    )


def test_index_list_out_of_range() -> None:
    # `x[..., [0, 4]]` on an axis of 4 raises IndexError; a single int
    # and `np.take` were checked, a list of literal positions was not.
    # Found by the differential oracle (seeds 126 to 225).
    result = run_mypy(FIXTURES / "bad_index_list_range.py")

    def out(index: int, axis: int, size: int, shape: str = "(2, 5, 4)") -> list[str]:
        return [f"index {index} is out of range for axis {axis} with size {size} (shape {shape})  [numty-axis]"]

    assert _messages_by_line(result) == {
        11: out(4, 2, 4),
        12: out(4, 2, 4),
        13: out(-5, 2, 4),
        14: out(2, 0, 2),
        15: out(5, 1, 5),
        16: out(7, 1, 4, "(N, 4)"),
        17: out(4, 2, 4),
    }, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        18: f'"numpy.ndarray[tuple[Literal[2], Literal[5], Literal[2]], {f64}]"',
        19: f'"numpy.ndarray[tuple[Literal[2], Literal[5], Literal[4]], {f64}]"',
        20: f'"numpy.ndarray[tuple[Literal[1], Literal[5], Literal[4]], {f64}]"',
        21: f'"numpy.ndarray[tuple[Literal[2], Literal[4]], {f64}]"',
        22: f'"numpy.ndarray[tuple[N, Literal[2]], {f64}]"',
    }, result.stdout
    assert _run_fixture("bad_index_list_range.py") == [*["IndexError"] * 5, "(2, 5, 2) (2, 5, 4)"]


def test_arange_step_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_arange_step.py"),
        "arange step is zero",
    )


def test_eye_neg_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_eye_neg.py"),
        "eye dimensions must be non-negative, got (-1, -1)",
    )


def test_concat_axis_mismatch() -> None:
    # Issue #148: OOB names shape (take/split/squeeze form).
    assert_single_error(
        run_mypy(FIXTURES / "bad_concat_axis.py"),
        "concatenate axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_index_range_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_index_range.py"),
        "index 5 is out of range for axis 0 with size 2",
    )


def test_index_enum_range_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_index_enum_range.py"),
        "index 2 is out of range for axis 0 with size 2",
    )


def test_tail2_trailing_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_tail2_mismatch.py"),
        "tuple[Literal[2], Literal[3], Literal[3]]",
        "tuple[Literal[2], Literal[3], Literal[2]]",
    )


def test_tail2_range_mismatch() -> None:
    # The stubs echo their own [index] complaint on unpack shapes, so
    # this asserts the message rather than a single error.
    result = run_mypy(FIXTURES / "bad_tail2_range.py")
    assert result.returncode == 1, result.stdout
    assert "index 99 is out of range for axis -1 with size 2" in result.stdout, result.stdout
    assert "(shape (*Ts, 2))" in result.stdout, result.stdout


def test_where_union_member_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_where_union_member.py"),
        "trailing axis 0: 3 vs 2",
        "(2, 3)",
        "(2, 2)",
    )


def test_union_genexp_member_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_union_genexp_member.py"),
        "trailing axis 0: 2 vs 3",
        "(2, 2)",
        "(2, 3)",
    )


def test_index_too_many_mismatch() -> None:
    # One error: mypy's `[index]` on top was the overload trial our error
    # failed, which no longer happens (issue 333, `_past_overload_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_index_too_many.py"),
        "too many indices for 2 dimensions",
    )


def test_slice_step_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_slice_step.py"),
        "slice step is zero",
    )


def test_slice_step_after_an_index_out_of_range() -> None:
    # numpy checks the integers and the steps in the order written (shaperules#109).
    assert_single_error(
        run_mypy(FIXTURES / "bad_slice_step_after_index.py"),
        "index 5 is out of range for axis 0 with size 2 (shape (2, 3))",
    )


def test_compare_broadcast_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_compare_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0: 3 vs 2",
    )


def test_argmax_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_argmax_axis.py"),
        "axis 9 is out of range for 2 dimensions",
    )


def test_index_pos_ok() -> None:
    # Issues #285/#286/#287: recorded index positions check clean by
    # default; producers (argmin/argmax, arange, flatnonzero, nonzero,
    # searchsorted) record it themselves. Index[P, N] spells which axis
    # the values index into.
    # Under the names code (issue #288, shared with #280; on by default
    # since #327) the order_ok pair broadcasts two different counts
    # (J,) vs (K,), so line 19 reports the broadcast names error there
    # while everything else stays clean. The names-off run keeps the
    # full reveal pins.
    off = run_mypy(FIXTURES / "index_pos_ok.py", flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    on = run_mypy(FIXTURES / "index_pos_ok.py", flags=("--enable-error-code", "numty-names"))
    on_errors = _errors_by_line(on)
    assert sorted(on_errors) == [19], on.stdout
    assert len(on_errors[19]) == 1, on.stdout
    assert (
        "broadcast at trailing axis 0 (shapes (J,) vs (K,)): J and K are different names"
        in on_errors[19][0]
    ), on.stdout
    assert on_errors[19][0].endswith("[numty-names]"), on.stdout
    f64 = "numpy.dtype[numpy.float64]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    pi64 = (
        "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit"
        " | numpy._typing._nbit_base._64Bit]]"
    )
    assert reveals_by_line(run_mypy(FIXTURES / "index_pos_ok.py", flags=NAMES_OFF)) == {
        17: f'"numpy.ndarray[tuple[J], {i64}]"',
        18: f'"numpy.ndarray[tuple[K], {i64}]"',
        20: f'"numpy.ndarray[tuple[?U@19], {f64}]"',
        22: f'"numpy.ndarray[tuple[P, K], {f64}]"',
        24: f'"numpy.ndarray[tuple[J, Q], {f64}]"',
        28: f'"numpy.ndarray[tuple[N_count], {i64}]"',
        30: f'"numpy.ndarray[tuple[N, N_count], {f64}]"',
        32: f'"numpy.ndarray[tuple[N_count], {f64}]"',
        36: f'"numpy.ndarray[tuple[K], {i64}]"',
        38: f'"numpy.ndarray[tuple[P, K], {f64}]"',
        43: f'"numpy.ndarray[tuple[N], {pi64}]"',
        45: f'"numpy.ndarray[tuple[K, N], {f64}]"',
        50: f'"numpy.ndarray[tuple[N], {pi64}]"',
        52: f'"numpy.ndarray[tuple[N, M], {f64}]"',
        58: f'"numpy.ndarray[tuple[?U@56], {f64}]"',
        64: f'"numpy.ndarray[tuple[?U@63], {f64}]"',
        69: f'"numpy.ndarray[tuple[K], {i64}]"',
        71: f'"numpy.ndarray[tuple[K], {f64}]"',
        76: f'"numpy.ndarray[tuple[K], {f64}]"',
        82: f'"numpy.ndarray[tuple[J, Q], {f64}]"',
        90: f'"numpy.ndarray[tuple[K], {f64}]"',
        97: f'"numpy.ndarray[tuple[K], {f64}]"',
    }, run_mypy(FIXTURES / "index_pos_ok.py", flags=NAMES_OFF).stdout


def test_bad_index_callsite() -> None:
    # Issue #286: an index recorded for one size passed where an Index
    # formal declares another is an opt-in [numty-names] error at the
    # call. Same-module plain positional calls only; producers, stored
    # results and matching positions stay clean, and the names-off run
    # stays silent everywhere (unknown is not an error).
    fixture = FIXTURES / "bad_index_callsite.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [31], on.stdout
    assert len(errors[31]) == 1, on.stdout
    assert (
        "index positions on argument 'rows': N and P are different names"
        in errors[31][0]
    ), on.stdout
    assert errors[31][0].endswith("[numty-names]"), on.stdout


def test_index_positions_fit_a_longer_axis() -> None:
    # A position below N is inside an axis of 2*N, N+M or max(N, M), and
    # `Index[P, N]` at a call means the size the other arguments give P:
    # each was reported as a different size.
    result = run_mypy(FIXTURES / "index_longer_axis.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [53, 54, 55, 56, 57, 58, 65, 73, 78, 82, 83, 84], result.stdout
    for line, found in errors.items():
        assert len(found) == 1 and ("numty-axis" if line in (82, 83) else "numty-names") in found[0], result.stdout
    assert "index positions on argument 'rows': B and A are different names" in errors[73][0], result.stdout
    assert "index positions on argument 'rows': P and N are different names" in errors[78][0], result.stdout
    assert "positions on N run past the axis of size N-1" in errors[82][0], result.stdout
    assert "positions on N+1 run past the axis of size N" in errors[83][0], result.stdout
    assert _run_fixture("index_longer_axis.py") == ["ok", "IndexError"]


def test_bad_index_pos() -> None:
    # Issues #285/#286/#287: recorded positions on one size used on
    # another. A certain overrun (`arange(5)` on a size-3 axis) errors by
    # default. A possible one (`searchsorted` positions run to N on an
    # axis of size N) and different names need the opt-in code. Mixed
    # slice+fancy lines no longer carry a mechanical [index] error: the
    # report does not fail mypy's overload trial (issue 333).
    # Merged with issue #288: two fancy indices broadcast their counts,
    # so (J,) vs (K,) is a broadcast names error too — line 17 gains one
    # alongside its two position errors and the correct-positions line 18
    # reports only the broadcast.
    fixture = FIXTURES / "bad_index_pos.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert sorted(_errors_by_line(off)) == [44], off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    expected = {
        17: [
            "index positions on axis 0 (shape (P, Q)): Q and P are different names",
            "index positions on axis 1 (shape (P, Q)): P and Q are different names",
            "broadcast at trailing axis 0 (shapes (K,) vs (J,)): K and J are different names",
        ],
        18: [
            "broadcast at trailing axis 0 (shapes (J,) vs (K,)): J and K are different names",
        ],
        22: ["index positions on axis 1 (shape (P, Q)): M and Q are different names"],
        23: ["index positions on axis 0 (shape (P, Q)): M and P are different names"],
        28: ["index positions on axis 1 (shape (M, K)): M and K are different names"],
        33: [
            "index positions on axis 0 (shape (N, M)): M and N are different names",
            "index positions on axis 1 (shape (N, M)): N and M are different names",
        ],
        38: ["index positions on N+1 used on axis 0 of size N (shape (N,)): they may run past the axis"],
        44: ["index positions on 5 used on axis 0 of size 3 (shape (3,))"],
        48: ["index positions on axis 1 (shape (P, Q)): M and Q are different names"],
    }
    assert sorted(errors) == [17, 18, 22, 23, 28, 33, 38, 44, 48], on.stdout
    for line, messages in expected.items():
        assert len(errors[line]) == len(messages), on.stdout
        for message in messages:
            assert any(
                message in text
                and text.endswith(
                    "[numty-names]" if "different names" in message or "may run past" in message else "[numty-axis]"
                )
                for text in errors[line]
            ), on.stdout
    assert not any("Invalid index type" in text for texts in errors.values() for text in texts), on.stdout


def test_einsum_label_conflict() -> None:
    # Issue #148: single targeted error with both shapes, no bool follow-ons.
    assert_single_error(
        run_mypy(FIXTURES / "bad_einsum_labels.py"),
        "einsum label 'j' has conflicting sizes: 3 vs 5",
        "(2, 3)",
        "(5, 4)",
    )


def test_einsum_later_conflict() -> None:
    # The solver stopped at the first label it could not decide (2
    # against `M`), so ellipsis dims and later labels that never fit were
    # not reported. Found by the differential oracle (seeds 126 to 225).
    result = run_mypy(FIXTURES / "bad_einsum_later_conflict.py")
    assert _messages_by_line(result) == {
        11: [
            "einsum ellipsis dimensions cannot broadcast: broadcast shapes disagree at trailing axis 0: "
            "3 vs 2 (shapes (3,) vs (2,))  [numty-broadcast]"
        ],
        12: ["einsum label 'k' has conflicting sizes: 5 vs 4 (shapes (M, 5) vs (M, 4))  [numty-shape]"],
    }, result.stdout
    assert reveals_by_line(result) == {
        13: '"Any"',
        14: '"numpy.ndarray[tuple[Literal[3], Literal[2], Literal[2]], numpy.dtype[numpy.float64]]"',
    }, result.stdout


def test_einsum_rank_mismatch() -> None:
    # Issue 335: one error, with no [arg-type] follow-on per operand.
    assert_single_error(
        run_mypy(FIXTURES / "bad_einsum_rank.py"),
        "einsum subscript 'ijk' has 3 labels but operand has rank 2 (shape (2, 3))  [numty-shape]",
    )


def test_everyday_ok() -> None:
    # Issue #62: ordinary numpy code checks clean — int bookkeeping on
    # .shape/.len, 0-d results as numpy scalars, size-1 einsum labels,
    # shadowed string-spec words, axis 0/-1 on 0-d arrays, plain NDArray
    # into a head, and literal slices on linear dims.
    result = run_mypy(FIXTURES / "everyday_ok.py")
    assert result.returncode == 0, result.stdout
    notes = {
        line: re.sub(r"\?U@\d+[a-z]?", "?U", shape)
        for line, shape in reveals_by_line(result).items()
    }
    assert notes == {
        43: '"float"',
        45: '"float"',
        47: '"float"',
        49: '"float"',
        51: '"numpy.bool[bool]"',
        55: '"numpy.ndarray[tuple[time, freq], numpy.dtype[numpy.float64]]"',
        56: '"numpy.ndarray[tuple[n, d], numpy.dtype[numpy.float64]]"',
        57: '"numpy.ndarray[tuple[batch, input], numpy.dtype[numpy.float64]]"',
        62: '"numpy.float64"',
        63: '"numpy.ndarray[tuple[Literal[1]], numpy.dtype[numpy.float64]]"',
        64: '"numpy.ndarray[tuple[Literal[2]], numpy.dtype[numpy.float64]]"',
        65: '"numpy.ndarray[tuple[()], numpy.dtype[numpy.float64]]"',
        85: '"numpy.ndarray[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.float64]]"',
        86: '"numpy.ndarray[tuple[Any], numpy.dtype[numpy.float64]]"',
        87: '"numpy.ndarray[tuple[Literal[4]], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    assert _run_fixture("everyday_ok.py") == ["ok"]


def test_everyday_bad_still_fails() -> None:
    # The same idioms with real bugs: size clashes, diagonal collapse,
    # and out-of-range 0-d axes keep failing loudly.
    result = run_mypy(FIXTURES / "bad_everyday.py")
    assert result.returncode == 1, result.stdout
    lines = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert any(
        "einsum label 'j' has conflicting sizes: 2 vs 3" in line for line in lines
    ), result.stdout
    assert any(
        "einsum label 'i' has conflicting sizes: 1 vs 3" in line for line in lines
    ), result.stdout
    assert sum("out of range for 0 dimensions" in line for line in lines) == 3, (
        result.stdout
    )


def test_alias_int_dims_ok() -> None:
    # Issue #62: bare ints never survive an alias definition (mypy core
    # checks the right-hand side itself), so spell the sizes with
    # Literal; every alias form then checks and infers exactly.
    result = run_mypy(FIXTURES / "alias_int_dims_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        27: '"numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.float64]]"',
        28: '"numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    assert _run_fixture("alias_int_dims_ok.py") == ["ok"]


def test_solve_square_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_solve_square.py"),
        "linalg.solve requires a square (..., N, N) array, got shape (2, 3)",
    )


def test_solve_inner_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_solve_inner.py"),
        "linalg.solve inner dimensions disagree: 4 vs 5",
    )


def test_linalg_reports_come_alone_under_their_own_name() -> None:
    # inv, cholesky, eigvals and eigh said "linalg.svd requires a square";
    # each report failed the stubs' overloads, and mypy added an [arg-type]
    # or [type-var] error on top.
    result = run_mypy(FIXTURES / "linalg_reports_alone.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == list(range(12, 20)), result.stdout
    assert all(len(v) == 1 and v[0].endswith("[numty-shape]") for v in errors.values()), result.stdout
    for line, op in ((12, "inv"), (13, "cholesky"), (16, "det")):
        assert f"linalg.{op} requires a square (..., N, N) array, got shape (N,)" in errors[line][0], errors
    for line, op in ((14, "eigvals"), (15, "eigh")):
        assert f"linalg.{op} requires a square (..., M, M) array, got shape (N,)" in errors[line][0], errors
    assert "linalg.svd requires at least 2 dimensions" in errors[17][0], errors
    assert "linalg.pinv requires at least 2 dimensions" in errors[18][0], errors
    assert "diagonal requires at least 2 dimensions, got 1 (shape (N,))" in errors[19][0], errors
    assert _run_fixture("linalg_reports_alone.py") == ["LinAlgError"] * 7 + ["ValueError"]


def test_svd_rank_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial, which
    # added an [arg-type] or [type-var] error on top.
    assert_single_error(
        run_mypy(FIXTURES / "bad_svd_rank.py"),
        "linalg.svd requires at least 2 dimensions, got shape (5,)",
    )


def test_norm_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_norm_axis.py"),
        "linalg.norm axis 9 is out of range for 2 dimensions",
    )


def test_legacy_rand_takes_named_sizes() -> None:
    # hmmlearn hunt: `random_state.rand(n_components, n_features)` with
    # size TypeVars was `(Any, ...)`, so drawing it transposed was silent.
    result = run_mypy(FIXTURES / "legacy_rand_names.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[N, M], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[N, M], {f64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[N, Literal[3]], {f64}" in got[16], result.stdout
    assert f"numpy.ndarray[tuple[M, N], {f64}" in got[17], result.stdout
    # A plain `int` size is an `int` axis, as a sampler's size= gives (issue 412).
    assert f"numpy.ndarray[tuple[N, int], {f64}" in got[18], result.stdout
    errors = _errors_by_line(result)
    assert "[return-value]" in errors[19][0], result.stdout
    assert _run_fixture("legacy_rand_names.py") == ["(2, 3) (4, 3)"]


def test_issue58_kron_pinv_randn_percentile_ok() -> None:
    # Issue #58 slice: the four repro calls now solve precise shapes.
    result = run_mypy(FIXTURES / "issue58_kron_pinv_randn_percentile_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[9] == (
        '"numpy.ndarray[tuple[Literal[8], Literal[15]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[10] == (
        '"numpy.ndarray[tuple[Literal[4], Literal[3]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[11] == (
        '"numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[13] == (
        '"numpy.ndarray[tuple[Literal[3], Literal[6]], numpy.dtype[numpy.float64]]"'
    ), result.stdout


def test_kron_broadcast_mismatch() -> None:
    # Issue #148: single targeted error, no operator duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_kron_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0",
        "15 vs 4",
        "(8, 15)",
        "(4,)",
    )


def test_pinv_rank_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial, which
    # added an [arg-type] or [type-var] error on top.
    assert_single_error(
        run_mypy(FIXTURES / "bad_pinv_rank.py"),
        "linalg.pinv requires at least 2 dimensions, got shape (5,)",
    )


def test_det_square_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial, which
    # added an [arg-type] or [type-var] error on top.
    assert_single_error(
        run_mypy(FIXTURES / "bad_det_square.py"),
        "linalg.det requires a square (..., N, N) array, got shape (2, 3)",
    )


def test_slogdet_square_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial, which
    # added an [arg-type] or [type-var] error on top.
    assert_single_error(
        run_mypy(FIXTURES / "bad_slogdet_square.py"),
        "linalg.slogdet requires a square (..., N, N) array, got shape (2, 3)",
    )


def test_qr_rank_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial, which
    # added an [arg-type] or [type-var] error on top.
    assert_single_error(
        run_mypy(FIXTURES / "bad_qr_rank.py"),
        "linalg.qr requires at least 2 dimensions, got shape (3,)",
    )


def test_matrix_power_square_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matrix_power_square.py"),
        "linalg.matrix_power requires a square (..., N, N) array, got shape (2, 3)",
    )


def test_cond_rank_mismatch() -> None:
    # One error: the linalg hooks report past mypy's overload trial.
    assert_single_error(
        run_mypy(FIXTURES / "bad_cond_rank.py"),
        "linalg.cond requires at least 2 dimensions, got shape (3,)",
    )


def test_tensorsolve_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_tensorsolve_mismatch.py"),
        "linalg.tensorsolve requires prod(a.shape[b.ndim:]) == "
        "prod(a.shape[:b.ndim]) (shapes (2, 3) vs (4,))",
    )


def test_cross_vector_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_cross_vector.py"),
        "cross requires 3-dimensional vectors, got 3 and 4",
        "(3,)",
        "(4,)",
    )


def test_issue141_linalg_guards_ok() -> None:
    # Issue #141: the seven repro calls now error above and solve here.
    result = run_mypy(FIXTURES / "issue141_linalg_guards_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[6] == '"numpy.float64"', result.stdout
    assert notes[7] == (
        '"tuple[numpy.float64, numpy.float64, fallback=numpy.linalg._linalg.SlogdetResult[Any, Any]]"'
    ), result.stdout
    assert notes[8] == (
        '"tuple[numpy.ndarray[tuple[Literal[3], Literal[3]], '
        'numpy.dtype[numpy.float64]], numpy.ndarray[tuple[Literal[3], '
        'Literal[4]], numpy.dtype[numpy.float64]], '
        'fallback=numpy.linalg._linalg.QRResult[Any]]"'
    ), result.stdout
    assert notes[9] == (
        '"numpy.ndarray[tuple[Literal[2], Literal[2]], '
        'numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[10] == '"numpy.float64"', result.stdout
    assert notes[11] == (
        '"numpy.ndarray[tuple[Literal[2], Literal[2]], '
        'numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[12] == (
        '"numpy.ndarray[tuple[Literal[3]], numpy.dtype[numpy.float64]]"'
    ), result.stdout


def test_tile_reads_a_named_repeat_count() -> None:
    # Issue 418: a count that is a size was a fresh unknown, so tiling up
    # to an annotated shape was refused at the return.
    result = run_mypy(FIXTURES / "tile_named_reps_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[Literal[4], M], {_F64}]"',
        14: f'"{_ND}[tuple[K, M], {_F64}]"',
        15: f'"{_ND}[tuple[K, M, M], {_F64}]"',
        16: f'"{_ND}[tuple[K, M], {_F64}]"',
        17: f'"{_ND}[tuple[K, M], {_F64}]"',
        18: f'"{_ND}[tuple[K, M], {_F64}]"',
        19: f'"{_ND}[tuple[K, 2*M], {_F64}]"',
        20: f'"{_ND}[tuple[K, M*M], {_F64}]"',
        21: f'"{_ND}[tuple[K*M], {_F64}]"',
        22: f'"{_ND}[tuple[?U@22, M], {_F64}]"',
    }, result.stdout


def test_tile_reps_of_unknown_length_give_no_size() -> None:
    # A list, an array or a `tuple[int, ...]` was read as one count, so
    # every axis but the last kept its size.
    result = run_mypy(FIXTURES / "tile_reps_unknown_length.py")
    assert reveals_by_line(result) == {
        **dict.fromkeys((16, 17, 18, 21), f'"{_ND}[Any, Any]"'),
        25: f'"{_ND}[tuple[N, ?U@25], {_F64}]"',
        26: f'"{_ND}[tuple[N, ?U@26], {_F64}]"',
        27: f'"{_ND}[tuple[N, max(N, 2)*M], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [28], result.stdout
    assert "index 3 is out of range for axis 0 with size 2" in errors[28][0], result.stdout
    assert _run_fixture("tile_reps_unknown_length.py") == ["(14, 20) (14, 5) (7, 35)", "IndexError"]


def test_einsum_literal_one_label_broadcasts_against_a_size() -> None:
    # Issue 413: a label that is 1 on one operand (`row[np.newaxis, ...]`)
    # and a name on another broadcasts, as two literals already did. The
    # call was `Any`, and a conflict on another label was not looked at.
    result = run_mypy(FIXTURES / "einsum_one_label.py")
    got = reveals_by_line(result)
    for line in (16, 17, 18):
        assert "numpy.ndarray[tuple[B, N, M], " in got[line], result.stdout
    errors = _errors_by_line(result)
    # Line 20 is the same conflict next to an `int` batch axis.
    assert sorted(errors) == [19, 20, 21, 22], errors
    assert "einsum label 'j' (shapes (B, M, N) vs (1, M, M)): N and M are different names" in errors[19][0], errors
    assert errors[21][0].endswith("N and M are different names  [numty-names]"), errors
    # A repeated label within one operand does not broadcast.
    assert "einsum label 'n' has conflicting sizes: 1 vs 3" in errors[22][0], errors


def test_repeat_multiplies_by_a_named_count() -> None:
    # As tile does (issue 418): a scalar count that is a size multiplies
    # the repeated sizes, where it was a fresh unknown. An `int` count
    # stays one.
    result = run_mypy(FIXTURES / "repeat_named_count.py")
    got = reveals_by_line(result)
    assert got[14] == f'"{_ND}[tuple[K], {_F64}]"', result.stdout
    assert got[15] == got[16] == f'"{_ND}[tuple[K*N], {_F64}]"', result.stdout
    assert got[17] == f'"{_ND}[tuple[K*N, K], {_F64}]"', result.stdout
    assert got[18] == f'"{_ND}[tuple[N, K*N], {_F64}]"', result.stdout
    assert got[19].startswith(f'"{_ND}[tuple[?U@19]'), result.stdout
    # `np.repeat(a, n)` of `(1,)` returned as `F64[K]` was refused (`?U`).
    assert result.returncode == 0, result.stdout
    assert _run_fixture("repeat_named_count.py") == ["(6, 3) (2, 6) (6,)"]


def test_permutation_and_histogram_take_a_named_count() -> None:
    # A scalar count that is a size gives that size, as np.zeros reads one;
    # it was `(Any, ...)` (permutation) or `Any` (histogram). An `int`
    # count and a one-item list (permuted, shape (1,)) are unchanged.
    result = run_mypy(FIXTURES / "permutation_histogram_named.py")
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert got[15] == f'"{_ND}[tuple[N], {i64}]"', result.stdout
    assert got[16] == got[21] == f'"{_ND}[tuple[K], {i64}]"', result.stdout
    assert got[17] == f'"{_ND}[tuple[N+1], {i64}]"', result.stdout
    assert got[18] == f'"{_ND}[tuple[Any, ...], {i64}]"', result.stdout
    assert got[19].startswith(f'"{_ND}[tuple[Any, ...]'), result.stdout
    assert got[22] == got[23] == f'"{_ND}[tuple[K+1], {_F64}]"', result.stdout
    assert got[24].startswith(f'"{_ND}[tuple[?U@24'), result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("permutation_histogram_named.py") == ["(4,) (4,) (1,)"]


def test_pad_adds_a_named_width() -> None:
    # A width that is a size (`k: K`, `x.shape[1]`) made the call
    # `ndarray[Any, Any]`, worse than an `int` width (`?U`). It adds now.
    result = run_mypy(FIXTURES / "pad_named_width.py")
    got = reveals_by_line(result)
    assert got[14] == f'"{_ND}[tuple[K+N], {_F64}]"', result.stdout
    assert got[15] == f'"{_ND}[tuple[2*K+N], {_F64}]"', result.stdout
    assert got[16] == f'"{_ND}[tuple[N, 2*K+1], {_F64}]"', result.stdout
    assert got[17] == f'"{_ND}[tuple[K+N+2], {_F64}]"', result.stdout
    assert got[18].startswith(f'"{_ND}[tuple[?U@18]'), result.stdout
    errors = _errors_by_line(result)
    assert "[return-value]" in errors[19][0], result.stdout
    assert _run_fixture("pad_named_width.py") == ["(5,) (2, 7)"]


def test_the_shape_of_an_array_of_unknown_rank_has_unknown_length() -> None:
    # `np.pad(img, r)` with `r: int` and `np.transpose(img, perm)` were
    # arrays of an Any that mypy's overload check does not see, so
    # `np.zeros(b.shape)` was 1-D and `rng.normal(size=b.shape)` a float.
    result = run_mypy(FIXTURES / "shape_of_unknown_array.py")
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[Any, Any], {_F64}]"',
        43: '"tuple[Any, ...]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [54, 55], result.stdout
    assert "too many indices for 1 dimensions (got 2, " in errors[54][0], result.stdout
    assert "too many indices for 2 dimensions (got 3, " in errors[55][0], result.stdout
    assert _run_fixture("shape_of_unknown_array.py") == ["(9, 10) (5, 6) (5, 6) (6, 5)", "IndexError"]


def test_einsum_reads_an_operand_with_an_int_axis() -> None:
    # Issue 413: an operand with an `int` axis made the call `Any`, and a
    # conflict on another label was silent.
    result = run_mypy(FIXTURES / "einsum_int_axis.py")
    got = reveals_by_line(result)
    assert "numpy.ndarray[tuple[int, M, N], " in got[15], result.stdout
    assert "numpy.ndarray[tuple[int, M, N], " in got[16], result.stdout
    # `n` is an `int` on one operand and B on the other: either may be the 1.
    assert "numpy.ndarray[tuple[int], " in got[17], result.stdout
    assert "numpy.ndarray[tuple[int], " in got[18], result.stdout
    assert "numpy.ndarray[tuple[int, Literal[3]], " in got[19], result.stdout
    # Against a literal the label is the literal.
    assert "numpy.ndarray[tuple[Literal[3]], " in got[20], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21], errors
    assert "einsum label 'j' (shapes (?, M, N) vs (1, M, M)): N and M are different names" in errors[21][0], errors


def test_real_if_close_keeps_the_shape() -> None:
    # Issue 421: `np.real_if_close(a)` was `ndarray[Any, Any]`.
    result = run_mypy(FIXTURES / "real_if_close_shape.py")
    got = reveals_by_line(result)
    # A complex input is real or complex by its values: the dtype is open.
    assert got[13].endswith('"numpy.ndarray[tuple[K], Any]"'), result.stdout
    assert "numpy.ndarray[tuple[K, K], numpy.dtype[numpy.float64]]" in got[14], result.stdout
    assert got[15].endswith('"numpy.ndarray[tuple[K, K], Any]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [16] and errors[16][0].endswith("[return-value]"), errors


def test_broadcast_arrays_gives_each_array_the_broadcast_shape() -> None:
    # Issue 412: the result was `tuple[ndarray[tuple[Any, ...], dtype[Any]], ...]`.
    result = run_mypy(FIXTURES / "broadcast_arrays_shapes.py")
    got = reveals_by_line(result)
    both = "numpy.ndarray[tuple[B, N], numpy.dtype[numpy.float64]]"
    assert got[13].endswith(f'"tuple[{both}, {both}]"'), result.stdout
    assert got[15].endswith(f'"{both}"'), result.stdout
    # Each array keeps its own dtype.
    assert "numpy.ndarray[tuple[B, N], numpy.dtype[numpy.signedinteger[" in got[16], result.stdout
    assert got[17].endswith(f'"tuple[{both}]"'), result.stdout
    assert got[18].count("tuple[Literal[2], Literal[3]]") == 3, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 25], errors
    assert "(shapes (3,), (N,), (4,))" in errors[25][0], errors
    disagree = "broadcast_arrays shapes disagree: broadcast shapes disagree at trailing axis 0: 3 vs 4"
    assert disagree in errors[19][0], errors
    assert errors[19][0].endswith("[numty-broadcast]"), errors
    assert _run_fixture("broadcast_arrays_shapes.py") == ["[(2, 3), (2, 3), (2, 3)]"]


def test_percentile_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_percentile_axis.py"),
        "percentile axis 5 is out of range for 2 dimensions",
    )


def test_where_broadcast_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_where_broadcast.py"),
        "where shapes disagree:",
    )


def test_raw_matmul_inner_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_raw.py"),
        "matmul inner dimensions disagree: 3 vs 5",
    )


def test_truediv_broadcast_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_truediv_broadcast.py"),
        "true_divide shapes disagree:",
    )


def test_take_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_rank.py"),
        "must have the same number of dimensions",
    )


def test_take_nonaxis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_mismatch.py"),
        "take_along_axis shapes mismatch at axis 0: 5 vs 4",
    )


def test_take_axis_out_of_range() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_axis.py"),
        "take_along_axis axis 5 is out of range for 2 dimensions",
    )


def test_put_along_axis_reports_what_take_along_axis_reports() -> None:
    # np.put_along_axis was not hooked: an axis out of range, indices of
    # another rank, 2-d indices with axis=None and another axis that
    # neither matches nor is 1 passed, while numpy raises for each, as it
    # does for take_along_axis, which reported them.
    result = run_mypy(FIXTURES / "bad_put_along_axis.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "put_along_axis axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "put_along_axis `indices` and `arr` must have the same number of dimensions" in errors[10][0], (
        result.stdout
    )
    assert "put_along_axis with axis=None needs 1-d `indices`, got shape (2, 3)" in errors[11][0], result.stdout
    assert "put_along_axis shapes mismatch at axis 0: 2 vs 3" in errors[12][0], result.stdout
    assert _run_fixture("bad_put_along_axis.py") == ["AxisError", "ValueError", "ValueError", "IndexError"]


def test_logical_broadcast_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_logical_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0",
        "3 vs 4",
        "(2, 3)",
        "(2, 4)",
    )


def test_arith_ok_stays_clean() -> None:
    # Issue #54: floordiv/mod/divmod/xor/shift/int-&/|/bool-flag keep shapes.
    result = run_mypy(FIXTURES / "arith_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 10, result.stdout
    assert sum("tuple[Literal[2], Literal[3]]" in n and "float64" in n for n in notes) == 3
    assert sum("signedinteger" in n for n in notes) == 5
    assert sum("numpy.bool" in n for n in notes) == 2
    assert _run_fixture("arith_ok.py") == ["ok"]


def test_arith_broadcast_mismatch() -> None:
    # Issue #54: the newly hooked operators fail with the binary wording.
    # Issue #148: single targeted error per line, no operator duplicates.
    result = run_mypy(FIXTURES / "bad_arith_broadcast.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    for line in errors:
        assert "broadcast shapes disagree at trailing axis 0" in line, result.stdout
        assert "3 vs 5" in line and "(2, 3)" in line and "(5,)" in line, result.stdout


def test_dtype_ok_stays_clean() -> None:
    # Issue #61: RNG, float ufuncs, truediv and int ops keep NumPy dtypes.
    result = run_mypy(FIXTURES / "dtype_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 11, result.stdout
    assert sum("_32Bit" in n for n in notes) == 4, result.stdout
    assert sum("_16Bit" in n for n in notes) == 3, result.stdout
    # Scalar-only calls are numpy scalars (issue #62), not 0-d arrays:
    # np.divide(7, 2) reveals exactly numpy.float64.
    assert sum('"numpy.float64"' in n and "tuple" not in n for n in notes) == 1, result.stdout
    assert _run_fixture("dtype_ok.py") == ["ok"]


def test_dtype_wrong_fails() -> None:
    # Issue #61: confident wrong dtypes are rejected; float16 linalg fails.
    result = run_mypy(FIXTURES / "bad_dtype.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    # The float16 solve report comes alone (past mypy's overload trial).
    assert len(errors) == 8, result.stdout
    assert "floating[_32Bit]" in errors[0] and "float64" in errors[0], result.stdout
    assert "floating[_16Bit]" in errors[1] and "float64" in errors[1], result.stdout
    assert "floating[_32Bit]" in errors[2] and "float64" in errors[2], result.stdout
    assert "float64" in errors[3] and "signedinteger[_64Bit]" in errors[3], result.stdout
    assert "float64" in errors[4] and "signedinteger[_64Bit]" in errors[4], result.stdout
    assert "unsupported in linalg.solve" in errors[5], result.stdout
    assert "float64" in errors[6] and "complex128" in errors[6], result.stdout
    assert "signedinteger[_64Bit]" in errors[7] and "signedinteger[_32Bit]" in errors[7], result.stdout


def test_dtype_144_ok() -> None:
    # Issue #144: datetime family, reciprocal/power scalar paths, det/qr.
    result = run_mypy(FIXTURES / "dtype_144_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert len(notes) == 11, result.stdout
    assert "datetime64" in notes[16] and "Literal[2]" in notes[16], result.stdout
    assert "datetime64" in notes[17] and "Literal[2]" in notes[17], result.stdout
    assert "timedelta64" in notes[18] and "Literal[2]" in notes[18], result.stdout
    assert "timedelta64" in notes[19] and "Literal[1]" in notes[19], result.stdout
    assert "datetime64" in notes[20] and "Literal[2]" in notes[20], result.stdout
    assert "_32Bit" in notes[24] and "floating" in notes[24], result.stdout
    assert "complexfloating" in notes[25] and "_32Bit" in notes[25], result.stdout
    assert "floating" in notes[26] and "_32Bit" in notes[26], result.stdout
    assert "signedinteger" in notes[27] and "_32Bit" in notes[27], result.stdout
    assert '"numpy.floating' in notes[31] and "_32Bit" in notes[31], result.stdout
    assert "Literal[2], Literal[2]" in notes[32] and "_32Bit" in notes[32], result.stdout
    assert _run_fixture("dtype_144_ok.py") == ["ok"]


def test_mean_datetime_bails() -> None:
    # Issue #144: mean(datetime) always raises: error, no float64 claim.
    result = run_mypy(FIXTURES / "bad_mean_datetime.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert "arg-type" in errors[0], result.stdout
    notes = reveals_by_line(result)
    assert notes[11] == '"Any"', result.stdout
    assert "float64" not in notes[11], result.stdout


def test_any_axis_out_of_range() -> None:
    # Issue #148: OOB names op and shape.
    assert_single_error(
        run_mypy(FIXTURES / "bad_any_axis.py"),
        "any axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_reshape_symbolic_size() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_reshape_sym_size.py"),
        "reshape changes total size: 20*N -> 21*N",
        "(N, 10, 2)",
        "(N, 21)",
    )


def test_reshape_symbolic_minus1() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_reshape_sym_minus1.py"),
        "reshape cannot infer -1",
        "20",
        "3",
    )


def test_min_axis_out_of_range() -> None:
    # Issue #148: OOB names op and shape.
    assert_single_error(
        run_mypy(FIXTURES / "bad_min_axis.py"),
        "min axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_callsite_formula_no_size() -> None:
    # A fixed size no value of the name can produce: `n+2` is never 1,
    # `2*n` is never 5. Sizes that do fit are solved, not flagged.
    result = run_mypy(FIXTURES / "bad_callsite_no_size.py")
    assert result.returncode == 1, result.stdout
    errors = [line.split(": error: ")[1] for line in result.stdout.splitlines() if ": error:" in line]
    assert errors == [
        "call-site shape conflict: no size 'n' makes n+2 equal 1"
        " (argument 'x', axis 1)  [numty-callsite]",
        "call-site shape conflict: no size 'n' makes 2*n equal 5"
        " (argument 'x', axis 1)  [numty-callsite]",
    ], result.stdout


def test_callsite_formula_returns() -> None:
    # Found by the oracle's generic-call family. A formal `N+1` given
    # `2*M+2` solves N = 2*M+1; before, N stayed unbound and the
    # callee's `N` leaked into the result as the caller's own `N`
    # (`N+M+1` came back as `M+2*N+1`), or as `Never`. What cannot be
    # solved is unknown.
    result = run_mypy(FIXTURES / "callsite_formula_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        36: f'"{f64.format("2*M+1, 3*M+N+2")}"',
        37: f'"{f64.format("N+2, N+3")}"',
        38: f'"{f64.format("N+1, N+2")}"',
        39: f'"{f64.format("N+1, Literal[2]")}"',
        40: f'"{f64.format("?U@40, ?U@40b")}"',
        41: f'"{f64.format("Literal[3], Literal[7]")}"',
    }, result.stdout
    assert _run_fixture("callsite_formula_ok.py") == [
        "(7, 13)", "(4, 5)", "(3, 4)", "(3, 2)", "(1, 2)", "(3, 7)",
    ]


def test_hooks_the_oracle_reached_first() -> None:
    # permute_dims, np.round, linalg.cross, np.all/np.any and builtin
    # divmod had no test until the oracle generated them. It found:
    # `permute_dims(a, axes=...)` by keyword reversed the axes instead of
    # applying them; `np.round` of a non-bool array lost the shape and
    # `np.around` was not hooked at all; `linalg.cross` with a symbolic
    # vector axis fell back to the stubs, which answer int8 for rank 3
    # and reject the call.
    result = run_mypy(FIXTURES / "oracle_hooks_ok.py")
    nd = "numpy.ndarray[tuple[{}], numpy.dtype[{}]]"
    f64, boolean = "numpy.float64", "numpy.bool[bool]"
    bits = "numpy._typing._nbit_base._{}Bit"
    f16 = f"numpy.floating[{bits.format(16)}]"
    i64 = f"numpy.signedinteger[{bits.format(64)}]"
    lit = lambda *dims: ", ".join(f"Literal[{d}]" for d in dims)  # noqa: E731
    assert reveals_by_line(result) == {
        26: f'"{nd.format(lit(4, 2, 3), f64)}"',
        27: f'"{nd.format(lit(3, 2, 4), f64)}"',
        28: f'"{nd.format("M, N", f64)}"',
        29: f'"{nd.format("N, M", f64)}"',
        30: f'"{nd.format(lit(2, 3, 4), f64)}"',
        31: f'"{nd.format(lit(2, 3), f16)}"',
        32: f'"{nd.format(lit(2, 3), f16)}"',
        33: f'"{nd.format("K, Literal[3], Literal[3]", i64)}"',
        34: f'"{nd.format("M", boolean)}"',
        35: f'"{nd.format(lit(1, 3, 1), boolean)}"',
        36: f'"{nd.format("N, M", f64)}"',
    }, result.stdout
    # Line 33 is rank 3: the stubs type linalg.cross for 1-D and 2-D
    # only, and used to add two [arg-type] errors to a call numpy accepts.
    assert result.returncode == 0, result.stdout
    assert _run_fixture("oracle_hooks_ok.py") == [
        "(4, 2, 3) float64", "(3, 2, 4) float64", "(6, 5) float64", "(5, 6) float64",
        "(2, 3, 4) float64", "(2, 3) float16", "(2, 3) float16", "(3, 3, 3) int64",
        "(6,) bool", "(1, 3, 1) bool", "(5, 6) float64",
    ]


def test_round_bool_with_decimals_claims_nothing() -> None:
    # numpy cannot cast the scaled values back to bool and raises; numty
    # used to reveal the input's shape for a call that never returns.
    result = run_mypy(FIXTURES / "round_bool_decimals.py")
    assert reveals_by_line(result) == {8: '"Any"', 9: '"Any"', 10: '"Any"'}, result.stdout


def test_callsite_formula_returns_through_methods() -> None:
    # Found by the oracle once it declared its generic helpers on
    # classes: methods had the call-site conflict check but not the
    # formula-return handling functions have, so `-> F64[N, "N+1"]` on
    # an instance, static or class method or on `__call__` came back
    # with `Never` for the formula dim.
    result = run_mypy(FIXTURES / "callsite_formula_methods_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        36: f'"{f64.format("2*M+1, 2*M+2")}"',
        37: f'"{f64.format("2*M+2*N, M+N")}"',
        38: f'"{f64.format("N+2")}"',
        39: f'"{f64.format("M, 2*M")}"',
        40: f'"{f64.format("Literal[4], Literal[5]")}"',
        41: f'"{f64.format("Literal[3]")}"',
    }, result.stdout
    assert _run_fixture("callsite_formula_methods_ok.py") == [
        "(7, 8)", "(10, 5)", "(4,)", "(3, 6)", "(4, 5)", "(3,)",
    ]


def test_callsite_unknown_return_compatible() -> None:
    # Issue 218: unknown-shape actuals give Any dims, not rigid ?U, so a
    # caller returning the result against declared TypeVars stays clean.
    result = run_mypy(FIXTURES / "callsite_unknown_return_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_callsite_unknown_tuple_and_box() -> None:
    # Issue 218: tuple/Box returns with unknown args do not need
    # annotations; they match the direct (Any-dim) result.
    result = run_mypy(FIXTURES / "callsite_unknown_tuple_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "tuple[Any]" in notes[29], result.stdout
    assert "tuple[Any]" in notes[31], result.stdout
    assert "float64" not in notes[33] or "Any" in notes[33] or "Never" in notes[33], result.stdout


def test_callsite_tuple_formula_solved() -> None:
    # Issue 222: formula dims inside tuple returns solve like top-level.
    result = run_mypy(FIXTURES / "callsite_tuple_formula_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "Literal[5]" in notes[21], result.stdout
    assert "Literal[5]" in notes[22] and "Literal[4]" in notes[22], result.stdout
    assert "Never" not in result.stdout, result.stdout
    assert "var-annotated" not in result.stdout, result.stdout


def test_generic_namedtuple_context_kept() -> None:
    # Issue 224: Frames(rows) in Frames[int] context takes int from the
    # context, not N from the argument.
    result = run_mypy(FIXTURES / "generic_namedtuple_context_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_recursive_alias_return_ok() -> None:
    # Issue 243: a call returning a recursive alias stays clean (no
    # RecursionError -> [numty-internal]).
    result = run_mypy(FIXTURES / "recursive_alias_return_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    assert "internal" not in result.stdout, result.stdout


def test_generic_namedtuple_method_keeps_receiver() -> None:
    # Issue 244 (+220 for NamedTuple): methods of a generic NamedTuple
    # keep receiver TypeVars; field dims are not minted as ?U.
    result = run_mypy(FIXTURES / "generic_namedtuple_method_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "Block[int, F]" in notes[27], result.stdout
    assert "?U" not in notes[27], result.stdout
    assert "Block[Q, K]" in notes[31], result.stdout
    assert "Never" not in result.stdout, result.stdout


def test_generic_namedtuple_box_unknown_arg() -> None:
    # Issue 245: Box built from an unknown-shape argument is Box[Any];
    # item access and attribute access agree (no Never fallback).
    result = run_mypy(FIXTURES / "generic_namedtuple_box_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "Box[Any]" in notes[25], result.stdout
    assert "tuple[Any]" in notes[26], result.stdout
    assert "tuple[Any]" in notes[27], result.stdout
    assert "Never" not in result.stdout, result.stdout
    assert "var-annotated" not in result.stdout, result.stdout


def test_ret_int_ok() -> None:
    # Issues #269/#271: a plain-`int` size in a returned
    # value fits a declared named size, inline and through a name, bound
    # or unbound. Each call of an unbound-name function still returns a
    # fresh unknown; literals and unknowns keep checking
    # (see bad_ret_literal, bad_mask_ts).
    result = run_mypy(FIXTURES / "ret_int_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    notes = {
        line: re.sub(r"\?U@\d+[a-z]?", "?U", shape)
        for line, shape in reveals_by_line(result).items()
    }
    f64 = "numpy.dtype[numpy.float64]"
    assert notes == {
        93: '"numpy.ndarray[tuple[?N@93], numpy.dtype[numpy.bool[bool]]]"',
        94: '"numpy.ndarray[tuple[?N@94], numpy.dtype[numpy.bool[bool]]]"',
        95: f'"numpy.ndarray[tuple[Literal[4]], {f64}]"',
    }, result.stdout
    assert _run_fixture("ret_int_ok.py") == [
        "(5,)",
        "(6,)",
        "(4,)",
    ]


def test_bad_ret_literal() -> None:
    # Issues #269/#271: a literal size in a returned value still checks
    # against a declared named size that a parameter binds. (A name of
    # the return alone takes it, see own_size_return.py.)
    assert_single_error(
        run_mypy(FIXTURES / "bad_ret_literal.py"),
        "Incompatible return value",
        "tuple[Literal[0]]",
        "tuple[N]",
    )


def test_builder_int_tuple_return_checked() -> None:
    # Issue 233: a tuple with one plain-int size reports the R-vs-A swap
    # both inline and through a name (same [return-value] twice). A
    # dynamic dim is `Any` at a return (issues #269/#271), but not here:
    # `R` is declared on the axis that holds the `int` and sits on the
    # other axis of the value, so the `int` is kept (issue 297).
    result = run_mypy(FIXTURES / "bad_builder_int_tuple.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    for line in errors:
        assert "[return-value]" in line, result.stdout
        assert "tuple[int, R]" in line, result.stdout
        assert "tuple[R, A]" in line, result.stdout


def test_abstract_dtype_promotion() -> None:
    # Issue 248: with an abstract dtype (np.integer, np.intp, np.floating)
    # the result dtype follows numpy promotion on the kinds. It is not the
    # dtype of the first operand.
    result = run_mypy(FIXTURES / "abstract_dtype_promotion_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]"
    floating = "numpy.dtype[numpy.floating[Any]]"
    for line in (20, 21, 22, 23, 24, 25, 26, 27):
        assert notes[line] == f'"numpy.ndarray[tuple[N], {f64}]"', result.stdout
    for line in (28, 29, 30, 31, 32, 39):
        assert notes[line] == f'"numpy.ndarray[tuple[N], {floating}]"', result.stdout
    assert notes[33] == f'"numpy.ndarray[_S, {floating}]"', result.stdout
    assert notes[34] == f'"numpy.ndarray[_S, {f64}]"', result.stdout
    assert notes[35] == f'"numpy.ndarray[_S, {f64}]"', result.stdout
    assert "signedinteger[numpy._typing._nbit_base._64Bit]" in notes[36], result.stdout
    assert "_32Bit | numpy._typing._nbit_base._64Bit" in notes[37], result.stdout
    # Issue 267: two np.integer operands can be int64 with uint64 (float64).
    assert notes[38] == '"numpy.ndarray[tuple[N], numpy.dtype[Any]]"', result.stdout
    # A TypeVar dtype: kept with Python scalars and with itself.
    assert notes[66] == '"numpy.ndarray[tuple[N], numpy.dtype[ST]]"', result.stdout
    assert notes[67] == '"numpy.ndarray[tuple[N], numpy.dtype[ST]]"', result.stdout
    # timedelta64 and object_ decide the result with a numeric operand, in
    # each operand order.
    td = '"numpy.ndarray[tuple[N], numpy.dtype[numpy.timedelta64[Any]]]"'
    for line in (72, 73, 74, 75):
        assert notes[line] == td, result.stdout
    # Issue 267: timedelta64 / timedelta64 is float64.
    assert notes[76] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]"', result.stdout
    for line in (77, 78, 79):
        assert notes[line] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.object_]]"', result.stdout
    assert notes[80] == '"numpy.ndarray[tuple[N], numpy.dtype[Any]]"', result.stdout
    assert notes[81] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.complex128]]"', result.stdout


def test_abstract_dtype_promotion_errors() -> None:
    # Issue 248: `intp / 2` is float64 and `floating / float` keeps the
    # floating dtype, so both wrong return dtypes are reported.
    result = run_mypy(FIXTURES / "bad_abstract_dtype_promotion.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert ":13:" in errors[0] and "dtype[float64]" in errors[0], result.stdout
    assert ":17:" in errors[1] and "dtype[floating[Any]]" in errors[1], result.stdout


def test_column_stack_bare_names_items() -> None:
    # Issue 234: the bail names the item type, not the sequence length.
    result = run_mypy(FIXTURES / "bad_column_stack_bare.py")
    assert result.returncode == 1, result.stdout
    assert "the items have no known shape" in result.stdout, result.stdout
    assert "annotate the items or ignore" in result.stdout, result.stdout
    assert "known length" not in result.stdout, result.stdout
    assert "preallocate" not in result.stdout, result.stdout


def test_permutation_of_a_0d_array() -> None:
    # numpy raises; numty used to reveal shape () for it.
    result = run_mypy(FIXTURES / "bad_permutation_0d.py")
    assert result.returncode == 1, result.stdout
    errors = [line.split(": error: ")[1] for line in result.stdout.splitlines() if ": error:" in line]
    assert errors == [
        "permutation requires an int or at least 1 dimension, got shape ()  [numty-shape]"
    ] * 2, result.stdout
    assert len(reveals_by_line(result)) == 2, result.stdout


def test_reshape_targets_written_as_arithmetic() -> None:
    # Found by the oracle's symbolic reshape family.
    # - `x.reshape(x.shape[0] * x.shape[1])` was read as a plain `int`
    #   and the size lost; arithmetic over sizes is now folded.
    # - `.T`, swapaxes and moveaxis on a shape with an axis of unknown
    #   size took the stubs' Self: the shape came back unmoved.
    # - `sum` along an axis of such an array took the stubs' dtype,
    #   signed for a uint8 input where numpy gives uint64.
    # - (N+1, 2) to (2*N+2,) was "reshape changes total size: 2 -> 1":
    #   only the literal factors were compared, and 2*N+2 hides one.
    #   Since shaperules 0.6 the total of (N+1, 2) is the polynomial
    #   2*N+2, so the result keeps that size (line 29) where it was `int`.
    result = run_mypy(FIXTURES / "reshape_arithmetic_ok.py")
    assert result.returncode == 0, result.stdout
    nd = "numpy.ndarray[tuple[{}], numpy.dtype[{}]]"
    bits = "numpy._typing._nbit_base._{}Bit"
    f64 = "numpy.float64"
    u8, u64 = (f"numpy.unsignedinteger[{bits.format(n)}]" for n in (8, 64))
    assert reveals_by_line(result) == {
        19: f'"{nd.format("M*N", u8)}"',
        20: f'"{nd.format("Literal[1], 3*M", f64)}"',
        21: f'"{nd.format("2*M, ?U@21", u8)}"',
        22: f'"{nd.format("Literal[1], M*N", u8)}"',
        24: f'"{nd.format("Literal[3], Any, Literal[1]", f64)}"',
        25: f'"{nd.format("Literal[3], Any, Literal[1]", f64)}"',
        26: f'"{nd.format("Any, Literal[3], Literal[1]", f64)}"',
        27: f'"{nd.format("Any", u64)}"',
        29: f'"{nd.format("2*N+2", f64)}"',
        30: f'"{nd.format("Literal[2]", f64)}"',
    }, result.stdout
    assert _run_fixture("reshape_arithmetic_ok.py") == [
        "(24,) uint8", "(1, 12) float64", "(8, 3) uint8", "(1, 24) uint8",
        "(3, 4, 1) float64", "(3, 4, 1) float64", "(4, 3, 1) float64", "(24,) uint64",
        "(14,) float64", "(2,) float64",
    ]


def test_builders_keep_arithmetic_sizes() -> None:
    # Issue #186: a size written as arithmetic was typed `int` by mypy,
    # so builders lost it where reshape (#184) already folded it.
    result = run_mypy(FIXTURES / "builders_arithmetic_ok.py")
    assert result.returncode == 0, result.stdout
    nd = "numpy.ndarray[tuple[{}], numpy.dtype[{}]]"
    bits = "numpy._typing._nbit_base._{}Bit"
    f64 = "numpy.float64"
    i64 = f"numpy.signedinteger[{bits.format(64)}]"
    assert reveals_by_line(result) == {
        20: f'"{nd.format("M*N, M+1", f64)}"',
        21: f'"{nd.format("2*M", f64)}"',
        22: f'"{nd.format("M+1, 2*N", f64)}"',
        23: f'"{nd.format("M*N", f64)}"',
        24: f'"{nd.format("M*N", f64)}"',
        25: f'"{nd.format("M-1, N//2", f64)}"',
        27: f'"{nd.format("M*N+M+N+1", f64)}"',
        28: f'"{nd.format("M*N+M+N+1", f64)}"',
        29: f'"{nd.format("(M*N+M+N+1)//2", f64)}"',
        31: f'"{nd.format("M*N, M+1", f64)}"',
        32: f'"{nd.format("2*M", f64)}"',
        33: f'"{nd.format("M+1, 2*N", i64)}"',
        37: f'"{nd.format("M*N, M+1", f64)}"',
        38: f'"{nd.format("2*M", f64)}"',
    }, result.stdout
    assert _run_fixture("builders_arithmetic_ok.py") == [
        "(24, 5) float64", "(8,) float64", "(5, 12) float64", "(24,) float64",
        "(24,) float64", "(3, 3) float64", "(35,) float64", "(35,) float64", "(17,) float64",
        "(24, 5) float64", "(8,) float64", "(5, 12) int64",
        "(24, 5) float64", "(8,) float64",
    ]


def test_callsite_conflict() -> None:
    result = run_mypy(FIXTURES / "bad_callsite_conflict.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 3, result.stdout
    assert "shape conflict for 'N'" in errors[0], result.stdout
    assert "'a'" in errors[0] and "'b'" in errors[0], result.stdout
    assert "5" in errors[0] and "7" in errors[0], result.stdout
    assert "shape conflict for 'K'" in errors[1], result.stdout
    assert "7" in errors[1] and "9" in errors[1], result.stdout
    assert "shape conflict for 'N'" in errors[2], result.stdout
    assert "'a'" in errors[2] and "'b'" in errors[2], result.stdout


def test_callsite_conflict_in_comprehension() -> None:
    # Issue #44: the process-lifetime `_seen_conflicts` dedup consumed the
    # single allowed emission during mypy's throw-away inference pass
    # inside comprehensions / generator expressions / lambdas, so the pass
    # that counts stayed quiet. All seven calls must error, exactly once.
    result = run_mypy(FIXTURES / "bad_callsite_conflict_comp.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 7, result.stdout
    assert [int(line.split(":")[1]) for line in errors] == [12, 13, 14, 15, 16, 17, 18]
    for line in errors:
        assert "call-site shape conflict for 'features'" in line, result.stdout
        assert "[numty-callsite]" in line, result.stdout


def test_callsite_conflict_survives_dmypy_recheck(tmp_path: Path) -> None:
    # Issue #44: dmypy keeps one plugin instance across checks, so the
    # process-lifetime dedup hid the conflict after any recheck. Both the
    # cold check and the check after a comment-only edit must report it.
    dmypy = Path(sys.executable).parent / "dmypy"
    if not dmypy.exists():
        pytest.skip("dmypy is not installed")
    proj = tmp_path / "proj"
    proj.mkdir()
    src = proj / "repro.py"
    src.write_text(
        "import numpy as np\n"
        "from numty import F64, batch, features, hid\n"
        "\n"
        "\n"
        "def proj(x: F64[batch, features], w: F64[features, hid]) -> F64[batch, hid]:\n"
        "    return np.matmul(x, w)\n"
        "\n"
        "\n"
        "bad = proj(np.zeros((4, 3)), np.ones((2, 5)))\n"
        "# edit-marker v1\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": str(ROOT)}
    status = tmp_path / "dmypy.json"
    cache = tmp_path / "cache"
    base = [str(dmypy), "--status-file", str(status)]
    try:
        start = subprocess.run(
            [*base, "start", "--", "--config-file", str(ROOT / "mypy.ini"),
             "--cache-dir", str(cache)],
            cwd=proj, env=env, capture_output=True, text=True, timeout=300,
        )
        assert start.returncode == 0, start.stdout + start.stderr
        first = subprocess.run(
            [*base, "check", "repro.py"],
            cwd=proj, env=env, capture_output=True, text=True, timeout=300,
        )
        assert "call-site shape conflict for 'features'" in first.stdout, first.stdout
        src.write_text(src.read_text().replace("edit-marker v1", "edit-marker v2"))
        second = subprocess.run(
            [*base, "check", "repro.py"],
            cwd=proj, env=env, capture_output=True, text=True, timeout=300,
        )
        assert "call-site shape conflict for 'features'" in second.stdout, second.stdout
    finally:
        subprocess.run([*base, "stop"], cwd=proj, env=env,
                       capture_output=True, text=True, timeout=120)


def test_fancy_dtype_mismatch() -> None:
    # One error: mypy's `[index]` on top was the overload trial our error
    # failed, which no longer happens (issue 333, `_past_overload_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_fancy_dtype.py"),
        "arrays used as indices must be of integer (or boolean) type",
    )


def test_symbolic_take_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_sym_take_rank.py"),
        "must have the same number of dimensions",
    )


def test_len_unsized_object() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_len_scalar.py"),
        "len() of unsized object",
    )


def test_symbolic_too_many_indices() -> None:
    # One error: mypy's `[index]` on top was the overload trial our error
    # failed, which no longer happens (issue 333, `_past_overload_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_sym_too_many.py"),
        "too many indices for 2 dimensions",
    )


def assert_rank_mismatch(
    result: "subprocess.CompletedProcess[str]", ours: str, native: str, *extra: str
) -> None:
    """Our solver message, plus mypy's own overload error on top."""
    assert result.returncode == 1, result.stdout
    ours_lines = [line for line in result.stdout.splitlines() if ours in line]
    assert len(ours_lines) == 1, result.stdout
    for fragment in extra:
        assert fragment in ours_lines[0], result.stdout
    rest = [line for line in result.stdout.splitlines() if ": error:" in line and line not in ours_lines]
    assert rest and all(native in line for line in rest), result.stdout


def test_transpose_axes_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_transpose_axes.py"),
        "transpose axes (0, 0) are not a permutation",
    )


def test_squeeze_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_squeeze_size.py"),
        "squeeze axis 0 has size 2, not 1",
    )


def test_sum_axis_mismatch() -> None:
    # Issue #148: OOB names op and shape (take/split/squeeze form).
    assert_single_error(
        run_mypy(FIXTURES / "bad_sum_axis.py"),
        "sum axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_expand_axis_mismatch() -> None:
    # Issue #148: OOB names shape alongside the new-axes count.
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_expand_axis.py"),
        "expand_dims axis 5 is out of range",
        '"expand_dims"',
        "(3,)",
    )


def test_folded_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_fold_size.py"),
        "tuple[Literal[4], Literal[3]]",
        "tuple[Literal[2], Literal[4]]",
    )


def test_stack_names_report_has_no_list_object_follow_on() -> None:
    # Issue 409: with three items in a list display, a names report came
    # with `Argument 1 to "hstack" has incompatible type "list[object]"`.
    result = run_mypy(FIXTURES / "join_names_no_followon.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16, 17, 18, 19], errors
    for line in errors:
        assert len(errors[line]) == 1 and errors[line][0].endswith("[numty-names]"), errors
    # A call without the report keeps its solved shape.
    got = reveals_by_line(result)
    assert "numpy.ndarray[tuple[M, 3*N], " in got[20], result.stdout


def test_folded_reshape_mismatch() -> None:
    # Issue #148: single targeted error, no Sequence[Never] follow-on.
    assert_single_error(
        run_mypy(FIXTURES / "bad_fold_reshape.py"),
        "reshape changes total size: 6 -> 12",
    )


def assert_reshape_mismatch(result: "subprocess.CompletedProcess[str]", *fragments: str) -> None:
    """Our solver message, plus mypy's own overload error on top."""
    assert result.returncode == 1, result.stdout
    ours = [line for line in result.stdout.splitlines() if fragments[0] in line]
    assert len(ours) == 1, result.stdout
    for fragment in fragments[1:]:
        assert fragment in ours[0], result.stdout
    rest = [line for line in result.stdout.splitlines() if ": error:" in line and line not in ours]
    assert rest and all('"reshape"' in line for line in rest), result.stdout


def test_reshape_size_mismatch() -> None:
    # Issue #148: single targeted error, no Sequence[Never] follow-on.
    assert_single_error(
        run_mypy(FIXTURES / "bad_reshape_size.py"),
        "reshape changes total size: 6 -> 8",
        "(2, 3)",
        "(2, 4)",
    )


def test_reshape_minus1_mismatch() -> None:
    assert_reshape_mismatch(
        run_mypy(FIXTURES / "bad_reshape_minus1.py"),
        "reshape cannot infer -1",
        "6",
        "4",
    )


def test_reshape_varargs_mismatch() -> None:
    # Varargs match the (size1, size2) overload cleanly, so only our
    # solver speaks up; the tuple form also draws mypy's overload blame.
    assert_single_error(
        run_mypy(FIXTURES / "bad_reshape_varargs.py"),
        "reshape changes total size: 8 -> 10",
    )


def test_reshape_two_minus1_mismatch() -> None:
    assert_reshape_mismatch(
        run_mypy(FIXTURES / "bad_reshape_two_minus1.py"),
        "reshape accepts only one -1 dimension",
    )


def test_f64_ok_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "f64_ok.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "f64_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == [
        "(5, 8)",
        "(3,)",
        "(4, 3)",
        "(5,)",
        "(5, 4)",
        "(2, 3)",
    ]


def test_storage_heads_ok_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "storage_heads_ok.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "storage_heads_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == [
        "(5, 2)",
        "(4, 7)",
        "(6,)",
        "(32, 48, 3)",
        "(4, 5)",
        "(3, 23)",
    ]


def test_storage_head_dtype_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_storage_dtype.py"),
        'Argument 1 to "show"',
        "dtype[signedinteger[_8Bit]]",
        "dtype[unsignedinteger[_8Bit]]",
    )


def test_pad_time_kernel_clean_and_runs() -> None:
    # #33: a leading dim plus Unpack[Ts] in a head needs no type: ignore,
    # (n, target, *frames.shape[1:]) builds (int, int, *Ts) past numpy's
    # shape bound, `int` names the runtime counts, and the kernel runs on
    # 2-D and 3-D frames.
    result = run_mypy(FIXTURES / "pad_time_ok.py", flags=("--warn-unused-ignores",))
    assert result.returncode == 0, result.stdout
    assert "# type: ignore" not in (FIXTURES / "pad_time_ok.py").read_text()
    assert _run_fixture("pad_time_ok.py") == [
        "(2, 4, 2) (2, 4, 3, 2)",
        "[0.0, 0.0, 2.0, 4.0] [8.0, 10.0, 12.0, 14.0]",
        "(2, 3, 2)",
    ]


def test_pad_time_kernel_keeps_time_axis() -> None:
    # The padded block keeps the time axis (`*frames.shape`, not `[1:]`).
    # The two dynamic dims are `Any` at the return (issues #269/#271), so
    # the error names the kept `total` axis against the declared shape.
    assert_single_error(
        run_mypy(FIXTURES / "bad_pad_time_axis.py"),
        "Incompatible return value",
        "tuple[Any, Any, total, *Ts]",
        "tuple[int, int, *Ts]",
    )


def test_pad_time_kernel_swapped_frame_axes() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_pad_time_swap.py"),
        "tuple[Literal[8], Literal[3], Literal[2]]",
        "tuple[Literal[8], Literal[2], Literal[3]]",
    )


def test_gather_over_ts_prefix_solves() -> None:
    # A lone integer array on the known prefix of (total, *Ts) gathers in
    # place, so the wrong leading dim is caught instead of going Any.
    assert_single_error(
        run_mypy(FIXTURES / "bad_gather_ts.py"),
        "Incompatible return value",
        "tuple[K, *Ts]",
        "tuple[total, *Ts]",
    )


def test_mask_over_ts_prefix_counts_once() -> None:
    # A k-d mask consumes k prefix axes for one data-dependent count.
    # Unknowns keep checking at a return (only plain `int` is rewritten
    # to Any there, issues #269/#271), so the count still mismatches N.
    assert_single_error(
        run_mypy(FIXTURES / "bad_mask_ts.py"),
        "Incompatible return value",
        "tuple[?U@12, *Ts]",
        "tuple[N, *Ts]",
    )


def test_mask_nd_collapses_to_rank_one() -> None:
    # Issue #49: an n-D mask consumes n axes for one count, so x[x > 0]
    # on (N, M) is rank 1 and (4, 5, 3) masked on the first two axes is
    # (?U, 3); numpy agrees on rank and trailing dims.
    result = run_mypy(FIXTURES / "mask_nd_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 2, result.stdout
    assert "tuple[?U@14]" in notes[0], result.stdout
    assert "tuple[?U@18, Literal[3]]" in notes[1], result.stdout
    assert _run_fixture("mask_nd_ok.py") == ["ok"]


def test_split_advanced_moves_to_front() -> None:
    # Issue #49: int/mask advanced indices split by a slice move their
    # block to the front: (5, 3) not (3, 5), (?U, 3) not (3, ?U).
    result = run_mypy(FIXTURES / "adv_sep_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 2, result.stdout
    assert "tuple[Literal[5], Literal[3]]" in notes[0], result.stdout
    assert "tuple[?U@13, Literal[3]]" in notes[1], result.stdout
    assert _run_fixture("adv_sep_ok.py") == ["ok"]


def test_mask_length_mismatch() -> None:
    # Issue #49: a Bool[6] mask on a size-4 axis fails with numpy's wording.
    assert_single_error(
        run_mypy(FIXTURES / "bad_mask_len.py"),
        "boolean index did not match indexed array along axis 0",
        "size of axis is 4 but size of corresponding boolean axis is 6",
    )


def test_mask_int_dims_keep_dtype() -> None:
    # Issue #226: Bool[int] mask on F64[int] keeps dtype, not Any.
    result = run_mypy(FIXTURES / "index_mask_int_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "float64" in notes[11] and "?U@" in notes[11], result.stdout
    assert "float64" in notes[12] and "?U@" in notes[12], result.stdout
    assert notes[13] == '"numpy.float64"', result.stdout


def test_mask_symbolic_length_mismatch() -> None:
    # Issue #228: N-1 vs N mask reports like literal 4 vs 5, for getitem
    # and setitem.
    result = run_mypy(FIXTURES / "bad_mask_symbolic_len.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 3, result.stdout
    for line in errors:
        assert "boolean index did not match" in line, result.stdout
        assert "[numty-axis]" in line, result.stdout


def test_int_scalar_and_list_indices() -> None:
    # Issue #231: np.intp/np.int64 scalars index like int; x[[-1]] is (1, N).
    result = run_mypy(FIXTURES / "index_int_scalar_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "tuple[N]" in notes[15], result.stdout
    assert "tuple[N]" in notes[16], result.stdout
    assert "tuple[N]" in notes[17], result.stdout
    assert "tuple[Literal[1], N]" in notes[20], result.stdout


def test_mask_nd_axis_out_of_range() -> None:
    # Issue #49: the 2-D mask is rank 1, so mean(axis=1) is an axis error.
    assert_single_error(
        run_mypy(FIXTURES / "bad_mask_nd_axis.py"),
        "axis 1 is out of range for 1 dimensions",
        "(?U@8,)",
    )


def test_inplace_ok_stays_clean() -> None:
    # Issue #50: legal in-place updates keep their shape and stay clean.
    result = run_mypy(FIXTURES / "inplace_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 2, result.stdout
    assert "tuple[Literal[2], Literal[3]]" in notes[0], result.stdout
    assert "tuple[Literal[3], Literal[4]]" in notes[1], result.stdout
    assert _run_fixture("inplace_ok.py") == ["ok"]


def test_inplace_broadcast_mismatch() -> None:
    # Issue #50: in-place uses the binary broadcast wording.
    result = run_mypy(FIXTURES / "bad_inplace_broadcast.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert "broadcast shapes disagree at trailing axis 0" in errors[0], result.stdout
    assert "(2, 3)" in errors[0] and "(4,)" in errors[0], result.stdout
    assert "broadcast shapes disagree at trailing axis 0" in errors[1], result.stdout
    assert "(3,)" in errors[1] and "(4,)" in errors[1], result.stdout


def test_inplace_grow_does_not_fit() -> None:
    # Issue #50: a broadcast that grows the target fails in place.
    result = run_mypy(FIXTURES / "bad_inplace_grow.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 3, result.stdout
    assert "in-place result (2, 3) does not fit target (3,)" in errors[0], result.stdout
    assert "in-place result (4, 3) does not fit target (1, 3)" in errors[1], result.stdout
    assert (
        "in-place result (batch, features) does not fit target (features,)"
        in errors[2]
    ), result.stdout


def test_inplace_matmul_does_not_fit() -> None:
    # `a @= b` raises unless the product has the shape of `a`.
    result = run_mypy(FIXTURES / "bad_inplace_matmul.py")
    errors = [line.partition(".py:")[2] for line in result.stdout.splitlines() if ": error:" in line]
    assert errors == [
        "10: error: in-place result (3, 2) does not fit target (3, 4)  [numty-shape]",
        "14: error: in-place result (k, n, m) does not fit target (n, m)  [numty-shape]",
        "18: error: in-place result (5, 3, 4) does not fit target (1, 3, 4)  [numty-shape]",
        "22: error: matmul inner dimensions disagree: 4 vs 5  [numty-shape]",
    ], result.stdout
    assert _run_fixture("bad_inplace_matmul.py") == ["raises"] * 4 + ["ok"]


def test_setitem_ok_stays_clean() -> None:
    # Issue #51: legal indexed assignments keep their shape and stay clean.
    result = run_mypy(FIXTURES / "setitem_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 1, result.stdout
    assert "tuple[Literal[5], Literal[3]]" in notes[0], result.stdout
    assert _run_fixture("setitem_ok.py") == ["ok"]


def test_setitem_shape_mismatch() -> None:
    # Issue #51: values must broadcast one-directionally into the target.
    result = run_mypy(FIXTURES / "bad_setitem_shape.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 6, result.stdout
    assert "cannot assign value of shape (4,) into target of shape (5,)" in errors[0]
    assert "cannot assign value of shape (3, 3) into target of shape (2, 3)" in errors[1]
    assert "cannot assign value of shape (3,) into target of shape (4,)" in errors[2]
    assert "cannot assign value of shape (2, 1, 3) into target of shape (2, 3)" in errors[3]
    assert "cannot assign value of shape (2, 2) into target of shape" in errors[4]
    assert "cannot assign value of shape (4,) into target of shape (3,)" in errors[5]


def test_ufunc_at_is_checked_as_a_write() -> None:
    # Issue 421: `np.add.at(a, idx, b)` is `a[idx] += b` for shapes.
    result = run_mypy(FIXTURES / "bad_ufunc_at.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [18, 19, 24, 25], result.stdout
    assert "into target of shape (N, M): K and M are different names  [numty-names]" in errors[18][0]
    assert "cannot assign value of shape (N, 3) into target of shape (M,)" in errors[19][0]
    assert "cannot assign value of shape (2, 5) into target of shape (2, 3)" in errors[24][0]
    assert "index 7 is out of range for axis 0 with size 4" in errors[25][0]


def test_setitem_oob() -> None:
    # Issue #51: out-of-range and mask-length errors fire on writes too.
    result = run_mypy(FIXTURES / "bad_setitem_oob.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    assert "index 5 is out of range for axis 0 with size 5" in errors[0]
    assert "index -6 is out of range for axis 0 with size 5" in errors[1]
    assert "index 3 is out of range for axis 1 with size 3" in errors[2]
    assert "boolean index did not match indexed array along axis 0" in errors[3]


def test_mixed_builders_keep_literals() -> None:
    # #34: one dynamic dim no longer erases the literal ones, so a stored
    # builder result fits a field pinned to 2 / 23. Ops that move axes or
    # change one axis's size carry the literal with its axis (#187).
    result = run_mypy(FIXTURES / "mixed_builders_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [
        line.split("Revealed type is ")[1].replace("numpy._typing._nbit_base.", "")
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    mixed3 = '"numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.float64]]"'
    assert notes == [
        '"numpy.ndarray[tuple[Literal[0], int, Literal[23], Literal[2]],'
        ' numpy.dtype[numpy.float64]]"',
        mixed3,  # ones
        mixed3,  # empty
        mixed3,  # full
        '"numpy.ndarray[tuple[int, Literal[4]], numpy.dtype[numpy.float64]]"',
        # A sampler's mixed size= keeps its literals too (issue 412).
        mixed3,
        '"numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.signedinteger[_64Bit]]]"',
        # A dim read from .shape stays symbolic (this crashed before).
        '"numpy.ndarray[tuple[N, Literal[3]], numpy.dtype[numpy.float64]]"',
        # nothing provable: the stubs' answer
        '"numpy.ndarray[tuple[int, int], numpy.dtype[numpy.float64]]"',
        mixed3,  # a * 2
        '"numpy.ndarray[tuple[int, Literal[3]],'
        ' numpy.dtype[numpy.floating[_32Bit]]]"',
        '"numpy.ndarray[tuple[Literal[3], int], numpy.dtype[numpy.float64]]"',  # .T
        '"numpy.ndarray[tuple[Literal[3], int], numpy.dtype[numpy.float64]]"',  # swapaxes
        '"numpy.ndarray[tuple[int, Literal[5]], numpy.dtype[numpy.float64]]"',  # pad 1
        '"numpy.ndarray[tuple[int, Literal[2]], numpy.dtype[numpy.float64]]"',  # diff axis 1
        # keepdims sum over the literal axis keeps (int, 1) (issue #227).
        '"numpy.ndarray[tuple[int, Literal[1]], numpy.dtype[numpy.float64]]"',  # keepdims sum
    ], result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "mixed_builders_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(4, 7, 2) (4, 7, 23)"]


def test_mixed_widened_results_fit_literal_types() -> None:
    # diff/pad/clip of a mixed array along its dynamic axis return or
    # rebind as the input's tuple[int, Literal[3]] type. np.pad(b, 1)
    # pads the literal too (#187): (n + 2, 5) is a rebinding to another
    # shape, an [assignment] error without allow_redefinition.
    result = run_mypy(FIXTURES / "mixed_widen_ok.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert ":40: error:" in errors[0] and errors[0].endswith("[assignment]"), result.stdout
    assert "tuple[int, Literal[5]]" in errors[0], result.stdout
    result = run_mypy(FIXTURES / "mixed_widen_ok.py", flags=("--allow-redefinition",))
    assert result.returncode == 0, result.stdout
    assert _run_fixture("mixed_widen_ok.py") == [
        "(4, 3) (3, 3) (6, 3)",
        "(4, 3, 3, 3, 6, 5)",
    ]


def test_mixed_rebinding_to_own_op_stays_accepted() -> None:
    # A name first bound to np.zeros((n, 3)) is tuple[int, Literal[3]];
    # rebinding it to a fitting op on itself was accepted when builders
    # answered tuple[int, int] and must stay so. reshape and dot/matmul
    # now solve to the literal; the stubs' int dims where the literal
    # was turn unknown.
    result = run_mypy(FIXTURES / "mixed_rebind_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [
        line.split("Revealed type is ")[1]
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    mixed3 = '"numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.float64]]"'
    widened = '"numpy.ndarray[tuple[int, Any], numpy.dtype[numpy.float64]]"'
    # (n, 3) by (3, k): k sits where o has its 3, n where w has its 3.
    unknown = '"numpy.ndarray[tuple[Any, Any], numpy.dtype[numpy.float64]]"'
    assert notes == [mixed3] * 5 + [widened] * 2 + [unknown], result.stdout
    assert _run_fixture("mixed_rebind_ok.py") == [
        "[(5, 3), (5, 3), (5, 3), (5, 3), (5, 3), (5, 3), (5, 3), (5, 3)]",
        "[(5, 3), (3, 5), (5, 3, 4), (5, 3), (5, 3), (5, 3), (5, 3), (5, 3)]",
        "[(5, 3), (5, 3, 4), (5, 3, 4), (5, 3)]",
        "n3 65",
        "three_n 59",
        "n34 56",
    ]


def test_mixed_axis_moves_carry_the_literal() -> None:
    # #187: swapaxes, moveaxis, rollaxis, matrix_transpose, rot90, pad,
    # diff and keepdims reductions on (int, 3) give the exact shape, the
    # literal moved or changed with its axis, instead of (int, Any).
    # moveaxis/rollaxis nested or assigned to an annotated target of the
    # moved shape are accepted (their ArrayT is the argument's type).
    result = run_mypy(FIXTURES / "mixed_axis_moves_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        27: f'"numpy.ndarray[tuple[Literal[3], int], {f64}]"',
        28: f'"numpy.ndarray[tuple[Literal[3], int], {f64}]"',
        29: f'"numpy.ndarray[tuple[Literal[3], Literal[4], int], {f64}]"',
        30: f'"numpy.ndarray[tuple[Literal[4], int, Literal[3]], {f64}]"',
        31: f'"numpy.ndarray[tuple[Literal[3], int], {f64}]"',
        32: f'"numpy.ndarray[tuple[Literal[3], int], {f64}]"',
        33: f'"numpy.ndarray[tuple[int, Literal[6]], {f64}]"',
        34: f'"numpy.ndarray[tuple[int, Literal[2]], {f64}]"',
        35: f'"numpy.ndarray[tuple[int, Literal[1]], {f64}]"',
        36: '"numpy.ndarray[tuple[int, Literal[1]], numpy.dtype[numpy.bool[bool]]]"',
        48: f'"numpy.ndarray[tuple[Literal[3], Literal[5]], {f64}]"',
        49: f'"numpy.ndarray[tuple[int, Literal[3]], {f64}]"',
    }, result.stdout
    assert _run_fixture("mixed_axis_moves_ok.py") == [
        "(3, 5)",
        "(3, 5)",
        "(3, 4, 5)",
        "(4, 5, 3)",
        "(3, 5)",
        "(3, 5)",
        "(5, 6)",
        "(5, 2)",
        "(5, 1)",
        "(5, 1)",
        "[(3, 5), (5, 3), (5, 3), (5, 3), (3, 5), (5, 3)]",
    ]


def test_mixed_axis_moves_report_later_errors() -> None:
    # #187: with the literal kept, a mismatch after the op is reported
    # (it was unknown before), and so is a target of the unmoved shape.
    result = run_mypy(FIXTURES / "bad_mixed_axis_moves.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [16, 17, 18, 19, 20, 24], result.stdout
    assert "disagree at trailing axis 1: 3 vs 4 (shapes (3, ?) vs (4, 1))" in errors[16][0]
    assert "disagree at trailing axis 2: 3 vs 4 (shapes (3, 4, ?) vs (4, 1, 1))" in errors[17][0]
    assert "disagree at trailing axis 0: 5 vs 3 (shapes (?, 5) vs (3,))" in errors[18][0]
    assert "matmul inner dimensions disagree: 2 vs 3" in errors[19][0]
    assert "matmul inner dimensions disagree: 1 vs 2" in errors[20][0]
    assert errors[24][0].endswith("[assignment]"), result.stdout
    assert 'expression has type "ndarray[tuple[Literal[3], int]' in errors[24][0], result.stdout
    assert _run_fixture("bad_mixed_axis_moves.py") == ["ValueError"] * 5


def test_recursive_alias_operands_do_not_crash() -> None:
    # The mixed-shape guard walked recursive aliases forever
    # (RecursionError, an INTERNAL ERROR) on any numpy call.
    result = run_mypy(FIXTURES / "recursive_alias_ok.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _run_fixture("recursive_alias_ok.py") == ["False True"]


def test_mixed_builder_literal_conflict() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_mixed_builder.py"),
        'Argument 1 to "Positions"',
        "tuple[int, Literal[3]]",
        "tuple[int, Literal[2]]",
    )


def test_f64_callsite_conflict() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_conflict.py"),
        "call-site shape conflict for 'hid'",
        "8 (argument 'x', axis 0) vs 2 (argument 'y', axis 0)",
    )


def test_f64_callsite_same_argument_names_axes() -> None:
    # One argument, two axes: the axes are what tell the sides apart.
    assert_single_error(
        run_mypy(FIXTURES / "bad_callsite_same_arg.py"),
        "call-site shape conflict for 'seq'",
        "4 (argument 'x', axis 0) vs 5 (argument 'x', axis 1)",
    )
    # numpy runs it anyway: the square annotation is what is violated.
    assert _run_fixture("bad_callsite_same_arg.py") == ["(4,)"]


def test_callsite_conflict_methods() -> None:
    # Issue #53: instance methods, staticmethods, classmethods and
    # __call__ report the same conflict a free function reports.
    result = run_mypy(FIXTURES / "bad_callsite_method.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    assert "call-site shape conflict for 'I'" in errors[0], result.stdout
    assert "3 (argument 'x', axis 1) vs 4 (argument 'w', axis 0)" in errors[0]
    for err in errors[1:]:
        assert "call-site shape conflict for 'N'" in err, result.stdout
        assert "3 (argument 'x', axis 0) vs 5 (argument 'y', axis 0)" in err


def test_callsite_conflict_flexible_formals() -> None:
    # Issue #53: Optional/PEP-604 bias, keyword-only args, *args,
    # Sequence/list elements and *Ts segments report conflicts too.
    result = run_mypy(FIXTURES / "bad_callsite_flexible.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 7, result.stdout
    assert "call-site shape conflict for 'M'" in errors[0], result.stdout
    assert "call-site shape conflict for 'M'" in errors[1], result.stdout
    for err in errors[2:6]:
        assert "call-site shape conflict for 'N'" in err, result.stdout
    assert "call-site shape conflict for 'Ts'" in errors[6], result.stdout
    assert "4 (argument 'x', axis 1) vs 5 (argument 'y', axis 1)" in errors[6]


def test_callsite_strspec_valid_calls_clean() -> None:
    # Issue #53: valid string-spec calls are clean in every position
    # that used to reject them, with exact revealed shapes.
    result = run_mypy(FIXTURES / "callsite_strspec_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        47: '"numpy.ndarray[tuple[Literal[2], Literal[5]], numpy.dtype[numpy.float64]]"',
        48: '"numpy.ndarray[tuple[Literal[3], Literal[2]], numpy.dtype[numpy.float64]]"',
        49: '"numpy.ndarray[tuple[Literal[3], Literal[2]], numpy.dtype[numpy.float64]]"',
        50: '"None"',
        51: '"None"',
        52: '"None"',
        53: '"None"',
    }, result.stdout
    assert _run_fixture("callsite_strspec_ok.py") == ["ok"]


def test_rank_mismatch_note_names_declared_dims() -> None:
    # #35: a wrong-rank argument leaves the parameter's dim TypeVars
    # unsolved, so mypy's own error prints them as Never. That error is
    # kept as is; a note under it names the declared dims.
    result = run_mypy(FIXTURES / "bad_rank_dim_names.py")
    assert result.returncode == 1, result.stdout
    lines = [line.split(":", 1)[1] for line in result.stdout.splitlines()[:-1]]
    errors = [line for line in lines if ": error:" in line]
    assert len(errors) == 8, result.stdout
    assert all(line.endswith("  [arg-type]") for line in errors), result.stdout
    assert 'expected "ndarray[tuple[Never], dtype[floating[_32Bit]]]"' in errors[0]
    assert [line for line in lines if ": note:" in line] == [
        '25: note: "act" declares parameter "action" with shape (A,);'
        " the argument has shape (N, A) (rank 2, not 1)",
        '26: note: "act" declares parameter "action" with shape (A,);'
        " the argument has shape (N, A) (rank 2, not 1)",
        '27: note: "act" of "Policy" declares parameter "action" with shape (A,);'
        " the argument has shape (N, A) (rank 2, not 1)",
        '28: note: "head" declares parameter "x" with shape (3, K);'
        " the argument has shape (4,) (rank 1, not 2)",
        '29: note: "spec" declares parameter "x" with shape (rows, cols);'
        " the argument has shape (4,) (rank 1, not 2)",
        '30: note: "maybe" declares parameter "x" with shape (A,);'
        " the argument has shape (N, A) (rank 2, not 1)",
    ], result.stdout
    # Each note prints right under the error it explains.
    for i, line in enumerate(lines):
        if ": note:" in line:
            assert lines[i - 1].split(":")[0] == line.split(":")[0], result.stdout
            assert ": error:" in lines[i - 1], result.stdout
    # Same-rank literal mismatch: mypy already names Literal[3], no note.
    assert errors[-2].startswith("31: error:"), result.stdout
    assert 'expected "ndarray[tuple[Literal[3]]' in errors[-2], result.stdout
    # A Callable-typed callee has no name, and mypy prints tuple[A]: no note.
    assert errors[-1].startswith("33: error:"), result.stdout
    assert 'expected "ndarray[tuple[A]' in errors[-1], result.stdout


def test_rank_mismatch_note_follows_arg_type_ignores() -> None:
    # The note carries arg-type, so silencing the error silences it too.
    result = run_mypy(
        FIXTURES / "bad_rank_dim_names.py", flags=("--disable-error-code", "arg-type")
    )
    assert result.returncode == 0, result.stdout
    assert "note:" not in result.stdout, result.stdout


def test_rank_mismatch_note_skips_star_args_and_operators() -> None:
    # Only explicit calls with plain arguments get the note: a *pair
    # actual is not the array passed, and operators, indexing and `in`
    # report under [operator]/[index]/[assignment], whose ignores and
    # disables the note's arg-type would escape.
    fixture = FIXTURES / "rank_dim_names_ok.py"
    for flags in (
        ("--warn-unused-ignores",),
        tuple(
            arg
            for code in ("operator", "index", "assignment")
            for arg in ("--disable-error-code", code)
        ),
    ):
        result = run_mypy(fixture, flags=flags)
        assert result.returncode == 0, result.stdout
        assert result.stdout == "Success: no issues found in 1 source file\n", result.stdout


def test_f64_return_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_return.py"),
        "Incompatible return value",
        "Literal[3], Literal[5]",
        "Literal[3], Literal[4]",
    )


def test_f64_dtype_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_dtype.py"),
        "Incompatible return value",
        "dtype[float64]",
        "dtype[signedinteger[_32Bit]]",
    )


def test_f64_tuple_spelling_rejected() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_shape.py"),
        "F64 takes flat dims",
        "F64[N, M], not F64[tuple[N, M]]",
    )


def test_f64_empty_rejected() -> None:
    # Issue 335: `F64[()]` is a 0-d array now; the bare head still names
    # no dims, and the message says how to spell either.
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_empty.py"),
        "F64 needs its dims, e.g. F64[N, M], or F64[()] for a 0-d array  [numty-annotation]",
    )


def test_f64_undeclared_name() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_undeclared.py"),
        'Name "batsh" is not defined',
    )


def test_f64_star_needs_typevartuple() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_star.py"),
        "F64 star dims take a TypeVarTuple, e.g. *Ts",
        "[numty-annotation]",
    )


def test_f64_star_form() -> None:
    # Issue 282: `F32[*Ts]` was refused with "write Unpack[Ts] instead",
    # and ruff's UP044 asks for the star. Both spellings are one type.
    result = run_mypy(FIXTURES / "f64_star_ok.py")
    assert result.returncode == 0, result.stdout
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        24: f'"numpy.ndarray[tuple[Literal[3], Literal[4]], {f32}]"',
        25: '"numpy.ndarray[tuple[Literal[5], Literal[7]], numpy.dtype[numpy.float64]]"',
        26: f'"numpy.ndarray[tuple[Literal[3], Literal[4]], {f32}]"',
    }, result.stdout
    assert _run_fixture("f64_star_ok.py") == ["(3, 4)", "(5, 7)"]


def test_f64_unbounded_typevar() -> None:
    # numpy's own [type-var] error would blame its tuple[int, ...] bound.
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_unbounded.py"),
        'F64 dim "M" is a TypeVar without an int bound',
        'declare it as TypeVar("M", bound=int)',
    )


def test_f64_unbound_typevar_reported_once() -> None:
    # mypy already explains the unbound TypeVar; no second, wrong reason.
    result = run_mypy(FIXTURES / "bad_f64_unbound.py")
    assert_single_error(result, 'Type variable "numty.batch" is unbound')
    assert "must be a TypeVar" not in result.stdout, result.stdout


def test_f64_str_ok_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "f64_str_ok.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "f64_str_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == [
        "(5, 3)",
        "(5, 6)",
        "(3,)",
        "(5,)",
        "(7,)",
    ]


def test_f64_str_callsite_conflict() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_str_conflict.py"),
        "call-site shape conflict for 'hid'",
        "8 (argument 'x', axis 0) vs 2 (argument 'y', axis 0)",
    )


def test_recursive_alias_formal_keeps_callsite_check() -> None:
    # Issue #164: walking a recursive alias hit RecursionError, which the
    # call-site hook swallowed, silently skipping the whole call.
    assert_single_error(
        run_mypy(FIXTURES / "bad_recursive_alias_callsite.py"),
        "call-site shape conflict for 'batch'",
        "4 (argument 'x', axis 0) vs 5 (argument 'y', axis 0)",
    )


def test_f64_str_matmul_dim_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_str_matmul.py"),
        "call-site shape conflict for 'dim2'",
        "4 (argument 'x', axis 1) vs 5 (argument 'y', axis 0)",
    )


def test_f64_str_undeclared_single_word() -> None:
    # Single-word specs are forward references: mypy resolves them before
    # any hook runs, so an undeclared one is mypy's own error, not a
    # minted dim. Multi-word specs never parse as types and mint freely.
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_str_undeclared.py"),
        'Name "batsh" is not defined',
    )


def test_f64_str_empty_rejected() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_str_empty.py"),
        "F64 string dims must name at least one dim",
    )


def test_sklearn_nmf_clean_and_runs() -> None:
    pytest.importorskip("sklearn")
    result = run_mypy(FIXTURES / "sklearn_nmf.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "sklearn_nmf.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(30, 5)"]


def test_sklearn_normalize_clean_and_runs() -> None:
    pytest.importorskip("sklearn")
    result = run_mypy(FIXTURES / "sklearn_normalize.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "sklearn_normalize.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(25, 7)"]


def test_chained_block_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "chained_block.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "chained_block.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(5, 7, 16)"]


def test_unknown_ok_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "unknown_ok.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "unknown_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["ok"]


def test_unknown_rank_still_errors() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_unknown_rank.py"),
        "matmul inner dimensions disagree: 4 vs 5",
    )


def test_dynamic_concat_axis_oob() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_dynamic_concat_axis.py"),
        "concatenate axis 5 is out of range for 2 dimensions",
    )


def test_stack_comprehension_solves() -> None:
    # #30: a dynamically built sequence whose items share one shape
    # solves instead of bailing; numpy is the runtime oracle.
    result = run_mypy(FIXTURES / "stack_comprehension_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [
        re.sub(r"\?U@\d+[a-z]?", "?U", line.split('Revealed type is "', 1)[1])
        for line in result.stdout.splitlines()
        if "Revealed type" in line
    ]
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    f64 = "numpy.dtype[numpy.float64]"
    expected = [
        ("?U, T, n_agents, Literal[2]", f32),
        ("T, n_agents, Literal[2], ?U", f32),
        ("T, ?U, n_agents, Literal[2]", f32),
        ("?U, Literal[3], Literal[2]", f32),
        ("?U, n_agents, Literal[2]", f32),
        ("?U, ?U, Literal[3]", f32),
        ("?U, Literal[3]", f32),
        ("?U, Literal[3]", f32),
        ("?U, Literal[3], Literal[2]", f64),
        ("T, ?U, Literal[2]", f32),
        ("?U, Literal[3]", f32),
        ("Literal[3], ?U", f32),
        ("Literal[3], ?U", f32),
        ("Literal[3], Literal[2], ?U", f32),
    ]
    assert len(notes) == len(expected), result.stdout
    for note, (dims, dtype) in zip(notes, expected):
        assert note == f"numpy.ndarray[tuple[{dims}], {dtype}]\"", result.stdout
    assert _run_fixture("stack_comprehension_ok.py") == [
        "(3, 5, 4, 2) float32",
        "(5, 4, 2, 3) float32",
        "(5, 3, 4, 2) float32",
        "(7, 3, 2) float32",
        "(6, 4, 2) float32",
        "(8, 2, 3) float32",
        "(16, 3) float32",
        "(2, 3) float32",
        "(7, 3, 2) float64",
        "(5, 12, 2) float32",
        "(16, 3) float32",
        "(3, 14) float32",
        "(3, 16) float32",
        "(3, 2, 7) float32",
    ]


def test_stack_comprehension_keeps_checking() -> None:
    # The solved stack keeps rank and item dims, so a provable axis and a
    # downstream inner-dim clash still fail; numpy raises on both.
    assert_single_error(
        run_mypy(FIXTURES / "bad_stack_comprehension_matmul.py"),
        "matmul inner dimensions disagree: 3 vs 4",
        "[numty-shape]",
    )
    assert _run_fixture("bad_stack_comprehension_matmul.py") == ["ValueError"]
    assert_single_error(
        run_mypy(FIXTURES / "bad_stack_comprehension_axis.py"),
        "stack axis 3 is out of range for 2 dimensions",
        "(2, 3)",
        "[numty-axis]",
    )
    assert _run_fixture("bad_stack_comprehension_axis.py") == ["AxisError"]


def test_unknown_concrete_boundary() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_unknown_concrete.py"),
        "Incompatible types in assignment",
        "tuple[?U@13, M]",
        "tuple[Literal[3], M]",
    )


_FIXTURE_RUN_CACHE: dict[str, list[str]] = {}


def _run_fixture(name: str) -> list[str]:
    hit = _FIXTURE_RUN_CACHE.get(name)
    if hit is not None:
        return list(hit)
    run = subprocess.run(
        [sys.executable, str(FIXTURES / name)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    out = run.stdout.strip().splitlines()
    _FIXTURE_RUN_CACHE[name] = out
    return list(out)


def test_unknown_names_distinct_and_readable() -> None:
    # Unrelated unknowns are named after the line that minted them, and
    # formulas over them never print the internal site key.
    result = run_mypy(FIXTURES / "unknown_names_ok.py")
    assert result.returncode == 0, result.stdout
    notes = [line for line in result.stdout.splitlines() if "Revealed type" in line]
    assert len(notes) == 2, result.stdout
    assert "tuple[?U@17, ?U@18]" in notes[0], result.stdout
    assert "tuple[?U@24+2]" in notes[1], result.stdout
    assert "_mask_" not in result.stdout and "__numty" not in result.stdout
    # numpy agrees the outer product is not square.
    assert _run_fixture("unknown_names_ok.py") == ["(4, 3)", "(5,)"]


def test_unknown_formula_in_error_is_readable() -> None:
    result = run_mypy(FIXTURES / "bad_unknown_pad_return.py")
    assert_single_error(
        result,
        "Incompatible return value",
        "tuple[?U@12+2, Literal[3]]",
        "tuple[N, Literal[3]]",
    )
    assert "_mask_" not in result.stdout, result.stdout
    # The annotation really is violated: 4 rows in, 6 out.
    assert _run_fixture("bad_unknown_pad_return.py") == ["(6, 3)"]


def test_sklearn_gnb_stack_dynamic_length() -> None:
    # A loop-built list of (n_samples,) arrays stacks to an unknown length.
    # The new axis mints ?U (issue #227): the length is unknowable, but the
    # element rank is kept instead of bailing the whole result to Any.
    # Downstream the ?U then mismatches the annotated shapes.
    pytest.importorskip("sklearn")
    result = run_mypy(FIXTURES / "sklearn_gnb.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert "tuple[n_samples, ?U" in errors[0] and "[assignment]" in errors[0], result.stdout
    # Without allow-redefinition the rebind fails, so the return still
    # sees the list type rather than the stacked ?U array.
    assert "list[ndarray" in errors[1] and "[return-value]" in errors[1], result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "sklearn_gnb.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(40, 3)"]


def test_sklearn_ridge_clean_and_runs() -> None:
    # Optional corpus dependency: the annotated sklearn excerpt only runs
    # where sklearn is installed; elsewhere the dogfood is skipped, never red.
    pytest.importorskip("sklearn")
    result = run_mypy(FIXTURES / "sklearn_ridge.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "sklearn_ridge.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(3, 8) (3,)"]


def test_f64_str_bad_token_rejected() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_f64_str_token.py"),
        'F64 string dim "foo!" is not a name or formula',
        'space-separated names like "batch features"',
    )


def test_reduce15_ok_clean() -> None:
    # Issue #32 soundness half: the symbolic diff answer is pinned by
    # golden reveal plus a runtime oracle.
    result = run_mypy(FIXTURES / "reduce15_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    i32 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]]"
    i64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        40: f'"{f64.format("N-1, M")}"',
        41: f'"{i32.format("Literal[3]")}"',
        42: f'"{i64.format("N")}"',
    }, result.stdout
    assert _run_fixture("reduce15_ok.py") == ["(4, 7)", "(3,)", "(5,)"]


def test_average_weights_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_average_weights.py"),
        "average weights length 5 does not match axis 1 size 6",
        "(128, 6)",
    )


def test_reduce_keepdims_ok_clean_and_runs() -> None:
    # Issue #47: keepdims keeps size-1 axes, argpartition keeps the input
    # shape, average(returned=True) is a shape-matched tuple, reductions
    # without axis reduce every axis, and lstsq stays 2-D. Golden reveals
    # plus a runtime oracle.
    result = run_mypy(FIXTURES / "reduce_keepdims_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    iu = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]]"  # noqa: E501
    notes = {
        line: re.sub(r"\?U@\d+[a-z]?", "?U", note)
        for line, note in reveals_by_line(result).items()
    }
    assert notes == {
        30: f'"{iu.format("Literal[5], Literal[1]")}"',
        31: f'"{iu.format("Literal[1], Literal[7]")}"',
        32: f'"{iu.format("Literal[5], Literal[1]")}"',
        34: f'"{iu.format("Literal[5], Literal[7]")}"',
        36: f'"{iu.format("Literal[5], Literal[7]")}"',
        39: f'"{f64.format("Literal[4]")}"',
        40: f'"{f64.format("Literal[4]")}"',
        42: f'"{f64.format("Literal[1], Literal[1]")}"',
        43: f'"{f64.format("Literal[1], Literal[1]")}"',
        44: f'"{f64.format("Literal[1], Literal[1]")}"',
        45: '"numpy.ndarray[tuple[Literal[1], Literal[1]], numpy.dtype[numpy.bool[bool]]]"',
        46: f'"{iu.format("Literal[1], Literal[1]")}"',
        47: f'"{f64.format("Literal[1], Literal[1]")}"',
        48: f'"{f64.format("Literal[3]")}"',
    }, result.stdout
    assert _run_fixture("reduce_keepdims_ok.py") == [
        "(5, 1)",
        "(1, 7)",
        "(5, 1)",
        "(5, 7)",
        "(5, 3)",
        "(5, 7)",
        "(4,)",
        "(4,)",
        "(1, 1)",
        "(1, 1)",
        "(1, 1)",
        "(1, 1)",
        "(1, 1)",
        "(1, 1)",
        "(3,)",
    ]


def test_reduce_shapes_mismatch() -> None:
    # Issue #47: every wrong reduction/sort shape must fail loudly.
    result = run_mypy(FIXTURES / "bad_reduce_shapes.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    # The lstsq report comes alone (past mypy's overload trial).
    assert len(errors) == 7, result.stdout
    assert errors[0].startswith("tests/fixtures/bad_reduce_shapes.py:14: error:"), result.stdout
    assert "tuple[Literal[1], Literal[1]]" in errors[0], result.stdout
    assert "tuple[Literal[3], Literal[4]]" in errors[0], result.stdout
    assert errors[1].startswith("tests/fixtures/bad_reduce_shapes.py:18: error:"), result.stdout
    assert "tuple[N, Literal[4]]" in errors[1], result.stdout
    assert errors[2].startswith("tests/fixtures/bad_reduce_shapes.py:23: error:"), result.stdout
    assert "tuple[Literal[5], Literal[3]]" in errors[2], result.stdout
    assert errors[3].startswith("tests/fixtures/bad_reduce_shapes.py:27: error:"), result.stdout
    assert '"sort" of "ndarray" does not return a value' in errors[3], result.stdout
    assert errors[4].startswith("tests/fixtures/bad_reduce_shapes.py:28: error:"), result.stdout
    assert errors[5].startswith("tests/fixtures/bad_reduce_shapes.py:32: error:"), result.stdout
    assert "average weights with shape (20,) need axis=" in errors[5], result.stdout
    assert errors[6].startswith("tests/fixtures/bad_reduce_shapes.py:36: error:"), result.stdout
    assert "linalg.lstsq requires a 2-dimensional array, got shape (2, 5, 3)" in errors[6], result.stdout


def test_diff_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_axis.py"),
        "axis 2 is out of range for 2 dimensions",
        "(4, 3)",
    )


def test_diff_none_axis_rejected() -> None:
    # The stubs reject axis=None before our hook runs; lock that in.
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_none_axis.py"),
        'No overload variant of "diff" matches argument types',
    )


def test_diff_negative_order() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_neg_n.py"),
        "np.diff order n=-1 must be non-negative",
    )


def test_cumsum_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_cumsum_axis.py"),
        "axis 5 is out of range for 2 dimensions",
        "(2, 2)",
    )


def test_ufunc_methods_ok_clean_and_runs() -> None:
    # Issue #142: ufunc reduce drops the axis, accumulate keeps the
    # shape, outer concatenates operand shapes, reduceat sizes the axis
    # by the indices length; add.at still returns None. Golden reveals
    # plus a runtime oracle.
    result = run_mypy(FIXTURES / "ufunc_methods_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    # Issue 304: add and multiply keep a float operand's dtype in reduce,
    # accumulate and reduceat; outer reads the ufunc's table too.
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        20: f'"{f64.format("M")}"',
        21: f'"{f64.format("N")}"',
        22: f'"{f64.format("N, M")}"',
        23: f'"{f64.format("N, M, Literal[2]")}"',
        28: f'"{f64.format("Literal[3]")}"',
        29: f'"{f64.format("Literal[2]")}"',
        30: f'"{f64.format("Literal[2], Literal[1]")}"',
        31: '"numpy.float64"',
        32: f'"{f64.format("Literal[2], Literal[3]")}"',
        33: f'"{f64.format("Literal[3], Literal[4]")}"',
        34: f'"{f64.format("Literal[3]")}"',
        # Issue 283: minimum picks elements, so the dtype is the operand's.
        35: '"numpy.ndarray[tuple[Literal[2]], numpy.dtype[numpy.float64]]"',
        36: f'"{f64.format("Literal[2]")}"',
        37: f'"{f64.format("Literal[4], Literal[2]")}"',
        38: '"numpy.ndarray[tuple[Literal[2]], '
        'numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"',
        39: '"None"',
    }, result.stdout
    assert _run_fixture("ufunc_methods_ok.py") == [
        "(7,)",
        "(5,)",
        "(5, 1)",
        "()",
        "(5, 7)",
        "(3, 4)",
        "(3,)",
        "(5,)",
        "(2,)",
        "(4, 2)",
        "(5,)",
        "None",
        "(3,)",
        "(2,)",
        "(2, 3)",
        "(2, 3, 2)",
    ]


def test_ufunc_method_axis_mismatch() -> None:
    # Issue #142: out-of-range ufunc-method axes fail with [numty-axis].
    result = run_mypy(FIXTURES / "bad_ufunc_method_axis.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    assert errors[0].startswith(
        "tests/fixtures/bad_ufunc_method_axis.py:6: error:"
    ), result.stdout
    assert "reduce axis 5 is out of range for 2 dimensions" in errors[0], result.stdout
    assert errors[1].startswith(
        "tests/fixtures/bad_ufunc_method_axis.py:7: error:"
    ), result.stdout
    assert "accumulate axis -3 is out of range for 2 dimensions" in errors[1], (
        result.stdout
    )
    assert errors[2].startswith(
        "tests/fixtures/bad_ufunc_method_axis.py:8: error:"
    ), result.stdout
    assert "reduce axis 2 is out of range for 2 dimensions" in errors[2], result.stdout
    assert errors[3].startswith(
        "tests/fixtures/bad_ufunc_method_axis.py:9: error:"
    ), result.stdout
    assert "reduceat axis 1 is out of range for 1 dimensions" in errors[3], (
        result.stdout
    )


def test_diff_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_size.py"),
        "tuple[Literal[127], Literal[6]]",
        "tuple[Literal[126], Literal[6]]",
    )


def test_diff_symbolic_mismatch() -> None:
    # Issue #32: np.diff on a symbolic axis is N-1, not N.
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_symbolic.py"),
        "tuple[N-1, M]",
        "tuple[N, M]",
    )


def test_concat_symbolic_ok_clean() -> None:
    # Issue #32 (precision half): symbolic concat lengths stay exact
    # (N+M, N+1, 2*N) and 1-D cumsum without axis keeps (N,).
    result = run_mypy(FIXTURES / "concat_symbolic_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    i64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    assert reveals_by_line(result) == {
        20: f'"{f64.format("M+N")}"',
        21: f'"{f64.format("N+1")}"',
        22: f'"{f64.format("2*N")}"',
        26: f'"{i64.format("N")}"',
        29: f'"{i64.format("N+1")}"',
    }, result.stdout
    assert _run_fixture("concat_symbolic_ok.py") == ["(12,)", "(6,)", "(10,)", "(5,)", "(6,)"]


def test_concat_symbolic_mismatch() -> None:
    # Issue #32: concat of (1,) and (N,) is N+1, not N.
    assert_single_error(
        run_mypy(FIXTURES / "bad_concat_symbolic.py"),
        "tuple[N+1]",
        "tuple[N]",
    )


def test_offsets_lengths_ok_clean_and_runs() -> None:
    # Issue #32 precision half: linear expression dims (`I64["N+1"]`)
    # spell the offsets/lengths duality, so `np.diff` of `N+1` is `N`
    # and `concatenate([[0], cumsum])` of `N` is `N+1` with no ignore.
    # Distinct TypeVars per function dodge the #43 `_seen_vars` leak
    # (same-name bare simplifications otherwise bind to the first scope).
    result = run_mypy(FIXTURES / "offsets_lengths_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    i64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    assert reveals_by_line(result) == {
        35: f'"{i64.format("K+1")}"',
        36: f'"{i64.format("K")}"',
    }, result.stdout
    assert _run_fixture("offsets_lengths_ok.py") == ["(6,)", "(5,)", "(5,)", "(6,)"]


def test_offsets_lengths_mismatch() -> None:
    # Issue #32: N+1 offsets do not fit an N annotation.
    assert_single_error(
        run_mypy(FIXTURES / "bad_offsets_lengths.py"),
        "tuple[N+1]",
        "tuple[N]",
    )


def test_broadcast_to_named_sizes_keep_the_target() -> None:
    # Issue 419: a named size against another name was `ndarray[Any, Any]`
    # and silent. The result has the target shape whenever the call runs,
    # and two different names are the names report.
    result = run_mypy(FIXTURES / "broadcast_to_named_sizes.py")
    got = {line: note.split("numpy.ndarray[")[1] for line, note in reveals_by_line(result).items()}
    f64 = "numpy.dtype[numpy.float64]]"
    assert got == {
        14: f'tuple[K, M], {f64}"',
        20: f'tuple[M, K], {f64}"',
        26: f'tuple[K, M], {f64}"',
        30: f'tuple[Literal[4], Literal[3]], {f64}"',
        34: f'tuple[Any, ...], {f64}"',
        35: f'tuple[Literal[3], Literal[4]], {f64}"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20, 21, 26, 34], errors
    assert len(errors[20]) == 1 and len(errors[26]) == 1, errors
    tail = "K and M are different names  [numty-names]"
    assert errors[20][0].endswith(f"broadcast_to of shape (K, 1) to (M, K): {tail}"), errors
    assert errors[26][0].endswith(f"broadcast_to of shape (K,) to (K, M): {tail}"), errors
    assert any(e.endswith("[return-value]") for e in errors[21]), errors
    assert errors[34][0].endswith("[numty-shape]"), errors


def test_trace_sums_the_first_two_axes() -> None:
    # Issue 412: `np.trace(a)` and `a.trace()` were `Any`.
    result = run_mypy(FIXTURES / "trace_result.py")
    got = reveals_by_line(result)
    for line in (13, 14, 15):
        assert got[line].endswith('"numpy.float64"'), result.stdout
    for line in (16, 17):
        assert "numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]" in got[line], result.stdout
    # Integers sum to int64, as np.sum does.
    assert "numpy.signedinteger[" in got[18] and "ndarray" not in got[18], result.stdout
    # Written axes are read (see trace_axes.py).
    assert "numpy.ndarray[tuple[B], numpy.dtype[numpy.float64]]" in got[19], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and errors[20][0].endswith("[assignment]"), errors
    assert _run_fixture("trace_result.py") == ["(3,) int64"]


def test_linalg_det_with_an_int_batch_axis() -> None:
    # `det` of (int, N, N) was any rank, and the unpacked `logabsdet` of
    # `slogdet` was a float32 array of any rank (the stubs' answer).
    result = run_mypy(FIXTURES / "linalg_det_int_axis.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    for line in (13, 15, 16):
        assert "numpy.ndarray[tuple[int], numpy.dtype[numpy.float64]]" in got[line], result.stdout


def test_linalg_norm_with_an_int_axis() -> None:
    # Issue 413: an `int` on one axis of the operand made
    # `linalg.norm(a, axis=...)` any rank, where `np.sum` kept `(B,)`.
    result = run_mypy(FIXTURES / "linalg_int_axis.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[B], {f64}" in got[13], result.stdout
    assert f"numpy.ndarray[tuple[int], {f64}" in got[14], result.stdout
    assert got[15].endswith('"numpy.float64"'), result.stdout


def test_linalg_solve_with_an_int_axis() -> None:
    # Issue 406: `linalg.solve(ct, pmat)` with `ct: (N, int)` was `Any`,
    # so python-control's `acker` returning the last column `(N, 1)` for
    # `(1, N)` was silent. `a` has to be square, so the `int` is the size
    # of the named axis.
    result = run_mypy(FIXTURES / "linalg_solve_int_axis.py")
    got = {
        line: note.split("numpy.ndarray[")[1].split(", numpy.dtype")[0]
        for line, note in reveals_by_line(result).items()
    }
    assert got == {
        13: "tuple[N, N]",
        14: "tuple[N]",
        15: "tuple[N, M]",
        16: "tuple[N, N]",
        17: "tuple[int, int]",
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 22, 32], errors
    for line in (21, 22):
        assert errors[line][0].endswith("N and M are different names  [numty-names]"), errors
    assert errors[32][0].endswith("[return-value]"), errors
    # With numty-names off, b with another name on its rows is not reported.
    off = _errors_by_line(run_mypy(FIXTURES / "linalg_solve_int_axis.py", flags=NAMES_OFF))
    assert sorted(off) == [32], off
    assert _run_fixture("linalg_solve_int_axis.py") == ["(3, 3) (1, 3) (3, 1)"]


def test_reductions_of_an_intp_array() -> None:
    # Issue 421: `np.cumsum(lengths)` of an `Intp[K]` array was
    # `ndarray[Any, Any]`, so `np.split(X, np.cumsum(lengths))` was
    # `list[Any]`. `np.intp` has no one width; it reads as int64 (issue 223).
    result = run_mypy(FIXTURES / "intp_reductions.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    for line in (14, 15, 16):
        assert f"numpy.ndarray[tuple[K], {i64}" in got[line], result.stdout
    assert got[17].endswith('"numpy.signedinteger[numpy._typing._nbit_base._64Bit]"'), result.stdout
    assert f"numpy.ndarray[tuple[M], {i64}" in got[18], result.stdout
    assert "numpy.ndarray[tuple[K], numpy.dtype[numpy.signedinteger[" in got[19], result.stdout
    assert "numpy.ndarray[tuple[K], numpy.dtype[numpy.float64]]" in got[20], result.stdout
    for line in (21, 22):
        assert "list[numpy.ndarray[tuple[int, M], numpy.dtype[numpy.float64]]]" in got[line], result.stdout


def test_split_at_indices_has_int_on_the_axis() -> None:
    # Issue 421: the pieces of a split at indices (a list or tuple of
    # literals, or a 1-D index array) have `int` on the split axis, where
    # they shared one `?U`. Each piece has its own size, so a `list[F64[int,
    # M]]` return or annotation takes them, and `a + b` of two pieces gives
    # a new unknown on that axis (the broadcast of two `int` sizes) instead
    # of the pieces' shared size. Nothing is reported for `a + b`, with or
    # without numty-names: an `int` size is not checked. A split into equal
    # sections keeps its size (`N//3`), and `c + d` of two of them too.
    fixture = FIXTURES / "split_at_indices.py"
    result = run_mypy(fixture)
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    for line in (14, 15, 16, 17):
        assert got[line].endswith(f'"list[numpy.ndarray[tuple[int, M], {f64}]"'), result.stdout
    assert got[18].endswith(f'"list[numpy.ndarray[tuple[N, int], {f64}]"'), result.stdout
    assert got[19].endswith(f'"list[numpy.ndarray[tuple[N//3, M], {f64}]"'), result.stdout
    assert got[28].endswith(f'"numpy.ndarray[tuple[?U@28, M], {f64}"'), result.stdout
    assert got[30].endswith(f'"numpy.ndarray[tuple[N//2, M], {f64}"'), result.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    assert on.returncode == 0, on.stdout


def test_array_split_parts_have_their_own_sizes() -> None:
    # Every part of an array_split had one `?U`, though the first ones can
    # be longer: `np.concatenate([a, b])` of the two halves of `(N, M)`
    # was `2*?U` rows and refused as `(N, M)`. Unpacked, each part has its
    # own size; in a list, which has one item type, the axis is `int`
    # unless every part has one size.
    result = run_mypy(FIXTURES / "array_split_parts.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        15: f'"numpy.ndarray[tuple[(N+1)//2, M], {f64}"',
        16: f'"numpy.ndarray[tuple[N//2, M], {f64}"',
        22: f'"numpy.ndarray[tuple[M, (N+1)//3+(N+2)//3], {f64}"',
        24: f'"numpy.ndarray[tuple[Literal[3], Literal[7]], {f64}"',
        25: f'"numpy.ndarray[tuple[Literal[2], Literal[7]], {f64}"',
        30: f'"list[numpy.ndarray[tuple[int, M], {f64}]"',
        31: f'"list[numpy.ndarray[tuple[Literal[3], Literal[7]], {f64}]"',
        33: f'"numpy.ndarray[tuple[int, M], {f64}"',
        35: f'"numpy.ndarray[tuple[int, M], {f64}"',
        37: f'"list[numpy.ndarray[tuple[int, M], {f64}]"',
    }, result.stdout
    assert _run_fixture("array_split_parts.py") == [
        *(f"({n}, 2) (2, {n})" for n in range(6)),
        "[(3, 7), (2, 7)] [(3, 7), (3, 7)]",
    ]


def test_array_split_parts_that_do_not_fit() -> None:
    result = run_mypy(FIXTURES / "bad_array_split_parts.py")
    assert _messages_by_line(result) == {
        13: [
            'Incompatible return value type (got "ndarray[tuple[(N+1)//3+(N+2)//3], dtype[float64]]", '
            'expected "ndarray[tuple[N], dtype[float64]]")  [return-value]'
        ],
        18: ["broadcast shapes disagree at trailing axis 0: 3 vs 2 (shapes (3,) vs (2,))  [numty-broadcast]"],
    }, result.stdout


def test_joins_of_numpy_scalars() -> None:
    # `np.sum(row)` is typed as a NumPy scalar, not as an array of shape
    # (), so a list of them built at runtime had "no known shape".
    result = run_mypy(FIXTURES / "stack_scalars.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]]"
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"
    assert reveals_by_line(result) == {
        18: f'"numpy.ndarray[tuple[N], {f32}"',
        19: '"numpy.ndarray[tuple[N], numpy.dtype[numpy.bool[bool]]]"',
        20: f'"numpy.ndarray[tuple[?U@20], {f64}"',
        21: f'"numpy.ndarray[tuple[?U@21], {f64}"',
        22: f'"numpy.ndarray[tuple[N], {f64}"',
        23: f'"numpy.ndarray[tuple[N, Literal[1]], {f64}"',
        24: f'"numpy.ndarray[tuple[Literal[1], N], {f64}"',
        25: f'"numpy.ndarray[tuple[?U@25], {f64}"',
    }, result.stdout
    assert _run_fixture("stack_scalars.py") == ["(3,) (3,)", "(3,) (3, 1) (1, 3)", "(3,)"]


def test_joins_of_numpy_scalars_numpy_refuses() -> None:
    result = run_mypy(FIXTURES / "bad_stack_scalars.py")
    assert _messages_by_line(result) == {
        13: ["concatenate axis 0 is out of range for 0 dimensions (shape ())  [numty-axis]"],
        14: ["stack axis 1 is out of range for 0 dimensions (shape ())  [numty-axis]"],
        15: [
            'Incompatible return value type (got "ndarray[tuple[N], dtype[float64]]", '
            'expected "ndarray[tuple[M], dtype[float64]]")  [return-value]'
        ],
    }, result.stdout
    assert _run_fixture("bad_stack_scalars.py") == ["raises", "raises"]


def test_provable_linear_mismatch() -> None:
    # Issue #32: same-var different-const dims (N vs N-1 from np.diff,
    # N vs N+2 from np.pad) are provably unequal, so broadcast/matmul/
    # stack fail instead of bailing to a silent ?U/Any. Each is a single
    # targeted error (issue #148: no mechanical operator/stack follow-on).
    result = run_mypy(FIXTURES / "bad_provable_linear.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 3, result.stdout
    assert "broadcast shapes disagree at trailing axis 0" in errors[0], result.stdout
    assert "N vs N-1" in errors[0], result.stdout
    assert "matmul inner dimensions disagree: N vs N+2" in errors[1], result.stdout
    assert "stack dimension 0 differs: N+2 vs N" in errors[2], result.stdout
    assert "(N+2,)" in errors[2] and "(N,)" in errors[2], result.stdout
    # Issue 266: the stack axis is not in the message.
    assert "axis 0" not in errors[2], result.stdout


def test_comprehension_unknown_bails_not_false_proof() -> None:
    # Issue #63: every element of [x[m] for m in masks] shares one ?U,
    # so matmul must bail (Any) and never claim a false (3, 3).
    result = run_mypy(FIXTURES / "unknown_comprehension_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    assert reveals_by_line(result) == {
        13: '"Any"',
        18: '"Any"',
    }, result.stdout


def test_einsum_symbolic_conflict() -> None:
    # Issue #63: einsum label N vs N+2 from off-by-pad is provable.
    assert_single_error(
        run_mypy(FIXTURES / "bad_einsum_symbolic.py"),
        "einsum label 'n' has conflicting sizes: N vs N+2 (shapes (H, N) vs (N+2,))  [numty-shape]",
    )


def test_reshape_symbolic_total_mismatch() -> None:
    # Issue #63: reshape of N+1 to N and N+2 to (N, 1) always raises.
    result = run_mypy(FIXTURES / "bad_reshape_symbolic_total.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert "reshape changes total size: N+1 -> N" in errors[0], result.stdout
    assert "reshape changes total size: N+2 -> N" in errors[1], result.stdout


def test_reshape_to_a_floor_division_that_can_be_exact() -> None:
    # `d // 8` is `d / 8` where 8 divides d, so (B, D) to (B, 8, D//8)
    # is the usual split of heads and runs. The literal factors of the
    # two totals (1 and 8) do not decide it.
    result = run_mypy(FIXTURES / "reshape_floor_division_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        22: f'"{_ND}[tuple[B, Literal[8], D//8], {_F64}]"',
        23: f'"{_ND}[tuple[B, D//2, Literal[2]], {_F64}]"',
        34: f'"{_ND}[tuple[Literal[2], (D+1)//2], {_F64}]"',
    }, result.stdout
    assert _run_fixture("reshape_floor_division_ok.py") == [
        "(4, 8, 2)", "(4, 8, 2)", "(4, 8, 2) (2, 2, 3, 2)", "(2, 3)", "(3, 1) (9, 1) (3,)",
    ]


def test_reshape_to_a_floor_division_that_never_fits() -> None:
    # 2*(D//4) is short of D, 4*(D//2) is past it or, for a D of 1, 0,
    # and D//2 rows of 3 are never D//2 rows of 2, with or without the
    # other axes of a half spectrum. No size of the input but an empty
    # one makes these work, so they are reported.
    result = run_mypy(FIXTURES / "bad_reshape_floor_division.py")
    errors = _errors_by_line(result)
    totals = {
        15: "3*(D//2) -> 2*(D//2)",
        20: "B*D -> 2*B*(D//4)",
        25: "B*D -> 4*B*(D//2)",
        30: "3*B*(H//2)*(H//2)+3*B*(H//2) -> B*(H//2)*(H//2)+B*(H//2)",
        35: "3*B*(H//2)*(H//2)+3*B*(H//2) -> 4*B*(H//2)*(H//2)+4*B*(H//2)",
        40: "3*D*(B//2)+3*(B//2) -> 4*D*(B//2)+4*(B//2)",
        45: "3*(D//2) -> D//2+1",
        50: "3*B*(D//2) -> 4*max(B, H)*B*(D//2)",
    }
    assert sorted(errors) == sorted(totals), result.stdout
    for line, total in totals.items():
        assert f"reshape changes total size: {total} (shapes" in errors[line][0], result.stdout
    assert _run_fixture("bad_reshape_floor_division.py") == ["266 of 266 raise"]


def test_reshape_total_sums_monos_divs() -> None:
    # Issue #137: (N+1)*M vs N*M and 2*N*M vs N*M always raise. Since
    # shaperules 0.6 the total of (N+1, M) is the polynomial M*N+M, and
    # the message gives totals. N//2+1 vs N (rfft, N=1,2 legal) is not
    # provably different, so the result is the requested (N,) (issue
    # 413; #137 gave Any here).
    result = run_mypy(FIXTURES / "bad_reshape_total_137.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert "reshape changes total size: M*N -> M*N+M" in errors[0], result.stdout
    assert "(N, M) vs (N+1, M)" in errors[0], result.stdout
    assert "reshape changes total size: M*N -> 2*M*N" in errors[1], result.stdout
    assert "(N, M) vs (2*N, M)" in errors[1], result.stdout
    assert reveals_by_line(result) == {
        29: '"numpy.ndarray[tuple[N], numpy.dtype[numpy.complex128]]"',
    }, result.stdout


def test_reshape_to_a_written_target_takes_it() -> None:
    # Issue 413: a target spelled in literals, the function's size names,
    # `other.shape` or a sliced or reversed `.shape` is the result when
    # the totals are not proven equal (B*N*M into N*M holds for B == 1):
    # numpy returns that shape or raises. This reverses #137, which gave
    # the stubs' answer or Any. The draw reshaped to the reversed shape
    # of the mean is (M, N), refused where (N, M) is declared.
    result = run_mypy(FIXTURES / "bad_reshape_written_target.py")
    nd, f64 = "numpy.ndarray", "numpy.dtype[numpy.float64]"
    nm = f'"{nd}[tuple[N, M], {f64}]"'
    assert reveals_by_line(result) == {
        21: f'"{nd}[tuple[Literal[1], Literal[1]], {f64}]"',
        22: f'"{nd}[tuple[Literal[1]], {f64}]"',
        23: nm, 24: nm, 25: nm, 26: nm, 27: nm,
        28: f'"{nd}[tuple[B, N], {f64}]"',
    }, result.stdout
    errors = _messages_by_line(result)
    assert errors == {
        32: [
            'Incompatible return value type (got "ndarray[tuple[M, N], dtype[float64]]", '
            'expected "ndarray[tuple[N, M], dtype[float64]]")  [return-value]'
        ],
    }, errors
    assert _run_fixture("bad_reshape_written_target.py") == ["(1, 1)", "(1,)"] + ["(1, 1)"] * 6 + ["(3, 2)"]


def test_no_crash_ok_clean() -> None:
    # Issue #41: sort(axis=None) and 0-d dot/inner must never crash.
    result = run_mypy(FIXTURES / "no_crash_ok.py")
    assert result.returncode == 0, result.stdout
    assert "INTERNAL ERROR" not in result.stdout, result.stdout
    assert "internal error" not in result.stdout.lower(), result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        12: f'"numpy.ndarray[tuple[3*N], {f64}]"',
        13: f'"numpy.ndarray[tuple[3*N], {i32}]"',
        17: f'"numpy.ndarray[tuple[Literal[4], Literal[3]], {f64}]"',
        18: f'"numpy.ndarray[tuple[Literal[2], Literal[4], Literal[3]], {f64}]"',
        19: f'"numpy.ndarray[tuple[Literal[4], Literal[3]], {f64}]"',
    }, result.stdout


def test_solve_with_a_union_right_side_answers_per_member() -> None:
    # Issue 414: `np.linalg.solve(a, b)` with `b: F64[N, 1] | F64[N, P]` was
    # `ndarray[Any, Any]`, and a member that cannot fit was silent.
    result = run_mypy(FIXTURES / "union_solve.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert got[14].endswith(
        f'"numpy.ndarray[tuple[N, Literal[1]], {f64} | numpy.ndarray[tuple[N, P], {f64}"'
    ), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 19], errors
    assert errors[15] == [errors[15][0]] and errors[15][0].endswith(
        "linalg.solve inner dimensions disagree: 3 vs 4 (shapes (3, 3) vs (4,))  [numty-shape]"
    ), errors
    assert "[return-value]" in errors[19][0], errors


def test_solve_of_an_unknown_square_keeps_b() -> None:
    # Issue 405: `F` of `(?U+?U', ?U'')` cannot be proven square, so
    # `np.linalg.solve(F, rhs)` was `ndarray[Any, Any]`; it returns b's
    # shape whenever it runs. Two different names keep the old answer.
    result = run_mypy(FIXTURES / "solve_unknown_square.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[?U@15, n], {f64}" in got[16], result.stdout
    assert f"numpy.ndarray[tuple[?U@15], {f64}" in got[17], result.stdout
    assert got[18].endswith('"numpy.ndarray[Any, Any]"'), result.stdout
    # R of a reduced qr is `(?U, M)`: M is the size whenever solve runs.
    assert f"numpy.ndarray[tuple[M], {f64}" in got[23], result.stdout
    # The issue's own form: np.block for both sides.
    assert f"numpy.ndarray[tuple[?U@28, n], {f64}" in got[30], result.stdout


def test_solve_0d_mismatch() -> None:
    # Issue #41: 0-d b in linalg.solve is a normal error, not a crash.
    result = run_mypy(FIXTURES / "bad_solve_0d.py")
    assert result.returncode == 1, result.stdout
    assert "INTERNAL ERROR" not in result.stdout, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert "linalg.solve: b has 0 dimensions" in errors[0], result.stdout


def test_diff_0d_mismatch() -> None:
    # Issue #130: np.diff on 0-d is a normal error, not a silent Any bail.
    assert_single_error(
        run_mypy(FIXTURES / "bad_diff_0d.py"),
        "np.diff requires at least 1 dimension, got shape ()",
    )


def test_take_convolve_0d_ok_clean() -> None:
    # Issue #131: take/convolve accept 0-d via the flattening path.
    result = run_mypy(FIXTURES / "take_convolve_0d_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        6: f'"numpy.ndarray[tuple[Literal[1]], {f64}]"',
        7: f'"numpy.ndarray[tuple[Literal[1]], {f64}]"',
        8: '"numpy.float64"',
    }, result.stdout


def test_matrix_transpose_rank_mismatch() -> None:
    # Issue #129: matrix_transpose/.mT require rank >= 2.
    result = run_mypy(FIXTURES / "bad_matrix_transpose_rank.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 3, result.stdout
    assert "matrix_transpose requires rank >= 2, got shape (3,)" in errors[0], result.stdout
    assert "matrix_transpose requires rank >= 2, got shape (3,)" in errors[1], result.stdout
    assert "matrix_transpose requires rank >= 2, got shape ()" in errors[2], result.stdout


def test_class_attr_substitution() -> None:
    # Issue #128: Padded[Literal[4]].p substitutes N := 4 into N+2.
    result = run_mypy(FIXTURES / "bad_class_attr.py")
    assert result.returncode == 1, result.stdout
    assert reveals_by_line(result) == {
        17: '"numpy.ndarray[tuple[Literal[6]], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    # Issue #148: single targeted error, no operator duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_class_attr.py"),
        "broadcast shapes disagree at trailing axis 0",
        "6 vs 9",
        "(6,)",
        "(9,)",
    )


def test_inline_generic_call_ok_clean_and_runs() -> None:
    # Issue #55: nested generic calls keep shapes inline (1 level from
    # the issue plus 2-4 level ML nesting), concrete and symbolic.
    result = run_mypy(FIXTURES / "inline_generic_call_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        36: f'"numpy.ndarray[tuple[Literal[4], Literal[3]], {f64}]"',
        37: f'"numpy.ndarray[tuple[Literal[4], Literal[5]], {f64}]"',
        38: f'"numpy.ndarray[tuple[Literal[4], Literal[5]], {f64}]"',
        39: f'"numpy.ndarray[tuple[Literal[3]], {f64}]"',
        40: f'"numpy.ndarray[tuple[Literal[4], Literal[5]], {f64}]"',
        41: '"numpy.float64"',
        42: f'"numpy.ndarray[tuple[Literal[4], Literal[5]], {f64}]"',
        43: f'"numpy.ndarray[tuple[Literal[4], Literal[7]], {f64}]"',
        47: f'"numpy.ndarray[tuple[n, h], {f64}]"',
        48: f'"numpy.ndarray[tuple[n, h], {f64}]"',
        49: f'"numpy.ndarray[tuple[h], {f64}]"',
    }, result.stdout
    assert _run_fixture("inline_generic_call_ok.py") == [
        "(4, 3)",
        "(4, 5)",
        "(4, 5)",
        "(4, 5)",
        "(4, 5)",
        "(4, 7)",
    ]


def test_inline_generic_call_mismatch() -> None:
    # Issue #55: the nested shape survives, so the (4, 5) vs (4, 6)
    # mismatch is flagged instead of passing silently through Any.
    # Issue #148: single targeted error, no operator duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_inline_generic_call.py"),
        "broadcast shapes disagree at trailing axis 0",
        "5 vs 6",
        "(4, 5)",
        "(4, 6)",
    )


def test_offsets_calls_ok_clean_and_runs() -> None:
    # Issue #32 finish: expression returns infer through calls instead of
    # going Any. `make_offsets(a: I64[K]) -> I64["M+1"]` reveals K+1 in the
    # caller, and `take_lengths(K+1)` solves back to K. Distinct TypeVars
    # per function dodge the #43 `_seen_vars` leak.
    result = run_mypy(FIXTURES / "offsets_calls_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    i64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    assert reveals_by_line(result) == {
        37: f'"{i64.format("K+1")}"',
        39: f'"{i64.format("K")}"',
    }, result.stdout
    assert _run_fixture("offsets_calls_ok.py") == ["(6,)", "(5,)", "(6,)", "(5,)"]


def test_offsets_calls_mismatch() -> None:
    # Issue #32 finish: K+1 from a call does not fit a K annotation.
    assert_single_error(
        run_mypy(FIXTURES / "bad_offsets_calls.py"),
        "tuple[K+1]",
        "tuple[K]",
    )


def test_union_attr_substitutes_expr_dims() -> None:
    # A union-typed attribute with expression dims (`F64["N+1"] | None`)
    # reported [numty-internal] at every access: the substitution
    # called UnionType.copy_modified, which does not exist. Found by ty.
    result = run_mypy(FIXTURES / "union_attr_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[Literal[{}]], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        30: f'"{f64.format(4)} | None"',
        31: f'"{f64.format(4)} | {f64.format(6)}"',
    }, result.stdout
    assert _run_fixture("union_attr_ok.py") == ["None", "(6,)"]


def test_class_tvar_in_method_call_ok() -> None:
    # `self.same(y)` inside a generic class has the class TypeVar in its
    # signature. `_is_class_tvar` read `.fullname` from a list of str and
    # raised in the method signature hook: an INTERNAL ERROR in debug
    # mode, a swallowed exception otherwise. Found by ty (#213).
    result = run_mypy(FIXTURES / "class_tvar_method_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        33: f'"{f64.format("N")}"',
        38: f'"{f64.format("Literal[3]")}"',
    }, result.stdout
    assert _run_fixture("class_tvar_method_ok.py") == ["(3,)", "(3,)"]


def test_symbolic_axes_bail_without_internal_error() -> None:
    # An axis tuple typed with TypeVars reached integer comparisons and
    # reported [numty-internal] (TypeError) for squeeze. The axis
    # callers now use `_int_shape_from_arg` and bail (#213).
    result = run_mypy(FIXTURES / "symbolic_axes_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    assert reveals_by_line(result) == {
        line: '"numpy.ndarray[Any, Any]"' for line in (19, 20, 21)
    }, result.stdout


def test_same_tvar_roundtrip_ok() -> None:
    # Issue #43: two byte-identical bodies sharing one TypeVar check
    # identically. The reshape -1 roundtrip (repeat -> N*2 -> N) used to
    # return the first-seen N@first for the second function, failing with
    # `got tuple[2, N@first], expected tuple[2, N@second]`.
    result = run_mypy(FIXTURES / "same_tvar_roundtrip_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        24: f'"{f64.format("Literal[2], N")}"',
        30: f'"{f64.format("Literal[2], N")}"',
    }, result.stdout
    assert _run_fixture("same_tvar_roundtrip_ok.py") == [
        "(2, 5)",
        "(2, 6)",
        "ok",
    ]


def test_dataclass_implicit_method_ok() -> None:
    # Issue #29: methods (including dataclass methods) with undeclared
    # string dims infer like functions instead of rigid-failing.
    # `c.m(concrete)` and `a.with_grid(dynamic)` used to report
    # `expected tuple[P, Q, ...]`; now they infer.
    result = run_mypy(FIXTURES / "dataclass_implicit_method_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f32 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"
    assert reveals_by_line(result) == {
        33: f'"{f32.format("U, V, Literal[2]")}"',
        40: f'"{f32.format("Literal[9], Literal[23], Literal[2]")}"',
        44: f'"{f32.format("T, X, Literal[2]")}"',
    }, result.stdout
    assert _run_fixture("dataclass_implicit_method_ok.py") == [
        "(9, 23, 2)",
        "(9, 23, 2)",
        "(4, 5, 2)",
    ]


def test_bare_shape_generic_is_loud() -> None:
    # Issue #38: list[Box] with Box holding F64[...] was green while every
    # shape downstream was Any. The bare use now fails loudly so it can be
    # parameterized as Box[T_ctx].
    assert_single_error(
        run_mypy(FIXTURES / "bad_bare_generic.py"),
        "Box used bare",
        "parameterize as Box[...]",
        line=20,
    )


def test_parameterized_shape_generic_stays_clean() -> None:
    result = run_mypy(FIXTURES / "bare_generic_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        30: '"numpy.ndarray[tuple[T_ctx, Literal[3]], numpy.dtype[numpy.float64]]"',
        35: '"numpy.ndarray[tuple[Literal[4], Literal[3]], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    assert _run_fixture("bare_generic_ok.py") == ["ok"]


def test_generic_namedtuple_replace_and_unpack() -> None:
    # Issues #219/#221: a generic NamedTuple keeps mypy's TupleType handling,
    # so _replace checks and tuple unpacking stay per-field.
    for name in ("generic_replace_ok.py", "generic_unpack_ok.py"):
        result = run_mypy(FIXTURES / name)
        assert result.returncode == 0, result.stdout
    assert reveals_by_line(run_mypy(FIXTURES / "generic_unpack_ok.py")) == {
        22: '"numpy.ndarray[tuple[int], numpy.dtype[numpy.float64]]"',
    }


def test_generic_method_keeps_receiver_tvars() -> None:
    # Issue #220: G[Q, H].take(typed: K) is G[Q, K], not G[Never, K].
    result = run_mypy(FIXTURES / "generic_method_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "G[Q, K]" in notes[23], result.stdout
    assert "G[P, K]" in notes[24], result.stdout
    assert "Never" not in result.stdout, result.stdout


def test_star_kwargs_ok() -> None:
    # Issue #52: *tuple stars expand, shape=/axes=/min=/max= fall back
    # from keywords, and out=/dtype= select the result. All match runtime.
    result = run_mypy(FIXTURES / "star_kwargs_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    f32 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"
    assert reveals_by_line(result) == {
        28: f'"{f64.format("Literal[4], Literal[5], Literal[6]")}"',
        29: f'"{f64.format("Literal[2], Literal[4]")}"',
        30: f'"{f64.format("Literal[2], Literal[4], Literal[3]")}"',
        31: f'"{f64.format("Literal[4], Literal[3], Literal[2]")}"',
        32: f'"{f64.format("Literal[3], Literal[2], Literal[4]")}"',
        33: f'"{f64.format("Literal[2], Literal[3]")}"',
        34: f'"{f64.format("Literal[2], Literal[3]")}"',
        35: f'"{f32.format("Literal[2], Literal[3]")}"',
        36: f'"{f64.format("Literal[4], Literal[2], Literal[3]")}"',
    }, result.stdout
    assert _run_fixture("star_kwargs_ok.py") == ["ok"]


def test_star_kwargs_bad() -> None:
    # Issue #52: dropped bounds/shapes/out used to pass silently with the
    # wrong shape; now each fails loudly.
    result = run_mypy(FIXTURES / "bad_star_kwargs.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 4, result.stdout
    assert "clip shapes disagree" in errors[0], result.stdout
    assert "reshape changes total size: 6 -> 8" in errors[1], result.stdout
    assert "output shape mismatch" in errors[2], result.stdout
    assert "output shape mismatch" in errors[3], result.stdout


def test_expr_dims_rejected() -> None:
    # A formula takes names, integers, +, -, *, // by an integer,
    # parentheses and max/min (issue 582); anything else fails loudly
    # instead of going quietly Any.
    for bad, fragment in (
        ('F64["N/2"]', "is not a formula of sizes"),
        ('F64["N**2"]', "is not a formula of sizes"),
        ('F64["N%2"]', "is not a formula of sizes"),
        ('F64["abs(N)"]', "is not a formula of sizes"),
        ('F64["max(N)"]', "is not a formula of sizes"),
        ('F64["N//M"]', '"//" takes a positive integer'),
        ('F64["N//0"]', '"//" takes a positive integer'),
    ):
        fixture = FIXTURES / "_tmp_expr_bad.py"
        fixture.write_text(
            "from numty import F64\ndef f(x: " + bad + ") -> None: ...\n"
        )
        try:
            assert_single_error(run_mypy(fixture), fragment)
        finally:
            fixture.unlink(missing_ok=True)


def test_formula_annotations_ok() -> None:
    # Issue 582: a product, a floor division and max/min are written in
    # an annotation and are the sizes the solver infers for the same
    # code, so they check both ways.
    result = run_mypy(FIXTURES / "formula_annotations_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        26: f'"{f64.format("C*D")}"',
        39: f'"{f64.format("max(M, N)")}"',
        40: f'"{f64.format("M")}"',
        53: f'"{f64.format("C*D")}"',
        # The size argument binds C, and then C*D given 12 binds D.
        54: f'"{f64.format("Literal[3], Literal[4]")}"',
        55: f'"{f64.format("N//2+1")}"',
        56: f'"{f64.format("max(N, 3)-1")}"',
        57: f'"{f64.format("Literal[6]")}"',
        58: f'"{f64.format("Literal[3]")}"',
        # The review of #585: a bare max or min through a call, a shared
        # constant moved out, a size argument and a protocol.
        107: f'"{f64.format("min(M, N)")}"',
        108: f'"{f64.format("max(N, 3)")}"',
        109: f'"{f64.format("max(M, N)")}"',
        110: f'"{f64.format("max(M, N)-1")}"',
        111: f'"{f64.format("Literal[4]")}"',
        112: f'"{f64.format("C, D")}"',
        113: f'"{f64.format("max(M, N), N, M")}"',
    }, result.stdout
    assert _run_fixture("formula_annotations_ok.py") == [
        "(12,)",
        "(12,)",
        "(3, 4)",
        "(8, 8)",
        "(5,)",
        "(5,)",
        "(3,)",
        "(3,)",
        "(4,)",
        "(3,)",
        "(12,)",
        "(12,)",
        "(3, 4)",
        "(6,)",
        "(9,)",
        "(6,)",
        "(3,)",
        "(1,)",
        "(3, 4)",
        "(4,)",
        "(2,)",
        "(5,)",
        "(5,)",
        "(4,)",
        "(4,)",
        "(12,)",
        "(3, 4)",
        "(5, 5, 2)",
    ]


def test_formula_annotations_bad() -> None:
    # Issue 582: the same sizes off by a term are reported, and so is a
    # product parameter against the names other arguments give it, a
    # size that is never at least 0, and a max that may be below 0.
    result = run_mypy(FIXTURES / "bad_formula_annotations.py")
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 9, result.stdout
    assert ":15: error:" in errors[0] and "tuple[C*D+D, C*D+D]" in errors[0], result.stdout
    assert "tuple[C*D, C*D]" in errors[0], result.stdout
    assert ":19: error:" in errors[1] and "tuple[N//2+1]" in errors[1] and "tuple[N//2]" in errors[1], result.stdout
    assert ":23: error:" in errors[2] and "tuple[max(M, N)-2]" in errors[2], result.stdout
    assert "tuple[max(M, N)-1]" in errors[2], result.stdout
    assert ":30: error: call-site shape conflict for 'C*D': C = 3 (argument 'w', axis 0)" in errors[3], result.stdout
    assert "D = 4 (argument 'w', axis 1) makes C*D equal 12, not 13 (argument 'p', axis 0)" in errors[3], result.stdout
    assert ":42: error: call-site shape conflict: no size 'D' makes C*D = 3*D equal 13" in errors[4], result.stdout
    assert ":43: error: call-site shape conflict for 'C*D'" in errors[5], result.stdout
    assert "C = 3 (argument 'c') and D = 4 (argument 'd')" in errors[5], result.stdout
    assert ":46: error: F64 dim min(M, 5)-10 is negative for every size" in errors[6], result.stdout
    assert ':49: error: F64 string dim "(M N)" is not a name or formula' in errors[7], result.stdout
    assert ':52: error: F64 string dim "max(M-N, N-M)": numty cannot bound its max(...) from below' in errors[8], (
        result.stdout
    )


def test_named_dims_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "named_dims.py")
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "named_dims.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["(128,) (127, 6)"]


def test_named_dims_weights_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_named_dims_weights.py"),
        'Argument 2 to "profile" has incompatible type',
        "tuple[Literal[5]]",
        "tuple[Literal[6]]",
    )


def test_dot18_ok_clean() -> None:
    result = run_mypy(FIXTURES / "dot18_ok.py", flags=NAMES_OFF)
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    # `np.dot(u, b)` contracts N against M: by default (numty-names on,
    # issue 327) that one line is reported.
    on = _errors_by_line(run_mypy(FIXTURES / "dot18_ok.py"))
    assert sorted(on) == [24], on
    assert len(on[24]) == 1 and on[24][0].endswith("N and M are different names  [numty-names]"), on


def test_dot_nd_mismatch() -> None:
    # Issue 364: no `Never` [arg-type] follow-on from the overload trial.
    assert_single_error(
        run_mypy(FIXTURES / "bad_dot_nd.py"),
        "dot contracted dimensions disagree: 3 vs 4",
    )


def test_issue58_builders_dot_ok() -> None:
    # Issue #58 slice 2: linspace/identity/tri were rank-only, dot twin Any.
    result = run_mypy(FIXTURES / "issue58_builders_dot_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[6] == (
        '"numpy.ndarray[tuple[Literal[7]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[7] == (
        '"numpy.ndarray[tuple[Literal[4], Literal[4]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[10] == (
        '"numpy.ndarray[tuple[Literal[2], Literal[4]], numpy.dtype[numpy.float64]]"'
    ), result.stdout


def test_dot_method_inner_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_dot_method_inner.py"),
        "matmul inner dimensions disagree: 3 vs 4",
    )


def test_linspace_neg_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_linspace_neg.py"),
        "linspace num must be non-negative, got -1",
    )


def test_linspace_retstep_complex() -> None:
    # `retstep=True` returns (samples, step): the hook answered with the
    # samples alone, so `samples, step = np.linspace(..., retstep=True)`
    # was reported as unpacking a (4,) array into 2 names. A complex
    # endpoint gives complex128, where the hook said float64.
    result = run_mypy(FIXTURES / "linspace_retstep_complex.py")
    assert result.returncode == 0, result.stdout
    f64, c128 = "numpy.dtype[numpy.float64]", "numpy.dtype[numpy.complex128]"
    f32 = "numpy.floating[numpy._typing._nbit_base._32Bit]"
    notes = reveals_by_line(result)
    # A `complex` variable may hold a float: the answer is the stubs'.
    assert "Literal" not in notes.pop(32), result.stdout
    assert notes == {
        18: f'"numpy.ndarray[tuple[Literal[4]], {f64}]"',
        19: '"numpy.float64"',
        20: f'"tuple[numpy.ndarray[tuple[N], {f64}], numpy.float64]"',
        21: f'"tuple[numpy.ndarray[tuple[Literal[4]], numpy.dtype[{f32}]], {f32}]"',
        22: f'"numpy.ndarray[tuple[Literal[4]], {f64}]"',
        26: f'"numpy.ndarray[tuple[Literal[4]], {c128}]"',
        27: f'"numpy.ndarray[tuple[Literal[4]], {c128}]"',
        28: f'"numpy.ndarray[tuple[Literal[4]], {c128}]"',
        29: f'"tuple[numpy.ndarray[tuple[Literal[4]], {c128}], numpy.complex128 | Any]"',
        30: f'"numpy.ndarray[tuple[Literal[4]], {f64}]"',
    }, result.stdout
    assert _run_fixture("linspace_retstep_complex.py") == [
        "(4,) float64",
        "complex128 complex128 complex128",
        "complex128 complex128",
    ]


def test_logspace_and_geomspace_solve_the_count() -> None:
    # They took the stubs' `(int,)`; they now solve num as linspace does,
    # with complex128 for a complex endpoint or logspace base. An array
    # base stays with the stubs, as does a plain `int` num.
    result = run_mypy(FIXTURES / "logspace_geomspace.py")
    f64, c128 = "numpy.dtype[numpy.float64]", "numpy.dtype[numpy.complex128]"
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {f64}]"',
        15: f'"{_ND}[tuple[K], {f64}]"',
        16: f'"{_ND}[tuple[Literal[4]], {c128}]"',
        17: f'"{_ND}[tuple[Literal[50]], {f64}]"',
        18: f'"{_ND}[Any, Any]"',
        19: f'"{_ND}[tuple[int], {f64}]"',
        20: f'"{_ND}[tuple[N], {f64}]"',
        21: f'"{_ND}[tuple[Literal[3]], {c128}]"',
        22: f'"{_ND}[tuple[Literal[3]], {f32}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [23], result.stdout
    assert "geomspace num must be non-negative, got -1" in errors[23][0], result.stdout
    assert _run_fixture("logspace_geomspace.py") == ["(3,) complex128 (50,)"]


def test_vander_is_len_x_by_n() -> None:
    # np.vander was not hooked: the stubs gave (int, int) and x's dtype,
    # where numpy fills promote_types(x.dtype, int) (float32 -> float64,
    # bool -> int64), so returning vander of float32 as F64 was refused.
    result = run_mypy(FIXTURES / "vander_sizes.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N, K], {_F64}]"',
        16: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        17: f'"{_ND}[tuple[N, int], {_F64}]"',
        18: f'"{_ND}[tuple[N, N], {_F64}]"',
        19: f'"{_ND}[tuple[N, N], {i64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [20], result.stdout
    assert "vander N must be non-negative, got -1" in errors[20][0], result.stdout
    assert _run_fixture("vander_sizes.py") == ["(4, 4) float64 (4, 2) int64"]


def test_vander_reports_an_x_that_is_not_1d() -> None:
    # np.vander of a 2-D or 0-d x kept the stubs' (int, int) answer, while
    # numpy raises ValueError ("x must be a one-dimensional array").
    result = run_mypy(FIXTURES / "bad_vander_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "vander needs a 1-D x, got shape (2, 3)" in errors[8][0], result.stdout
    assert "vander needs a 1-D x, got shape ()" in errors[9][0], result.stdout
    assert _run_fixture("bad_vander_rank.py") == ["ValueError", "ValueError"]


def test_resize_and_indices_read_their_shape() -> None:
    # np.resize was `ndarray[Any, Any]` and np.indices `(int, int, int)`:
    # resize is now new_shape in a's dtype, indices (len(dims), *dims) in
    # the stubs' (or dtype=) dtype. sparse=True stays with the stubs; a
    # negative size is an error.
    result = run_mypy(FIXTURES / "resize_indices.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[2], Literal[3]], {f32}]"',
        15: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[N], {f32}]"',
        17: f'"{_ND}[tuple[int, Literal[3]], {f32}]"',
        18: f'"{_ND}[tuple[Literal[2], N, K], {intp}]"',
        19: f'"{_ND}[tuple[Literal[2], N, Literal[3]], {f32}]"',
        20: f'"{_ND}[tuple[Literal[0]], {intp}]"',
        21: f'"{_ND}[tuple[Literal[2], Literal[1]], {intp}]"',
    }, result.stdout
    # Returning np.resize(v, x.shape) as F32[N, K] was Any; it now checks.
    errors = _errors_by_line(result)
    assert sorted(errors) == [22] and len(errors[22]) == 1, result.stdout
    assert "negative dimensions are not allowed (shape (-1, 2))" in errors[22][0], result.stdout
    assert _run_fixture("resize_indices.py") == ["(4, 3) float32 (2, 4, 3) (0,)"]


def test_module_random_samplers_solve_as_randomstate() -> None:
    # np.random.normal & co are the global RandomState's bound methods,
    # but only rand/randn were hooked: the rest kept the stubs'
    # `(Any, ...)`, and parameters that cannot broadcast were silent.
    result = run_mypy(FIXTURES / "module_random_samplers.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[N], {_F64}]"',
        17: f'"{_ND}[tuple[N], {_F64}]"',
        18: f'"{_ND}[tuple[N], {i64}]"',
        19: f'"{_ND}[tuple[K], {i64}]"',
        20: f'"{_ND}[tuple[N, K], {_F64}]"',
        21: f'"{_ND}[tuple[N], {intp}]"',
        22: f'"{_ND}[tuple[int, Literal[3]], {_F64}]"',
        23: '"float"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [24], result.stdout
    assert "normal parameters cannot broadcast" in errors[24][0], result.stdout
    assert _run_fixture("module_random_samplers.py") == ["(4, 3) (3,)"]


def test_random_sample_solves_its_size() -> None:
    # Issue 412 (hmmlearn hunt): RandomState.random_sample was not among
    # the samplers, so `rs.random_sample((k, m))` was `(Any, ...)` and a
    # transposed draw was silent. np.random.sample and ranf are the same
    # method.
    result = run_mypy(FIXTURES / "random_sample_sizes.py")
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[K, M], {_F64}]"',
        15: f'"{_ND}[tuple[K, Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[K, M], {_F64}]"',
        17: f'"{_ND}[tuple[K], {_F64}]"',
        18: f'"{_ND}[tuple[M, K], {_F64}]"',
        19: '"float"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [20], result.stdout
    assert "[return-value]" in errors[20][0], result.stdout
    assert _run_fixture("random_sample_sizes.py") == ["(2, 3) (4,) (3, 2)"]


def test_randint_solves_its_size() -> None:
    # randint was not among the samplers (`(Any, ...) | Any`): it is now
    # one of the integer samplers, which keep the stubs' dtype.
    result = run_mypy(FIXTURES / "randint_sizes.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    i8 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._8Bit]]"
    got = reveals_by_line(result)
    assert got[15] == f'"{_ND}[tuple[N, Literal[3]], {intp}]"', result.stdout
    assert got[16] == f'"{_ND}[tuple[N, K], {intp}]"', result.stdout
    assert got[17] == f'"{_ND}[tuple[N], {i8}]"', result.stdout
    assert got[18] == f'"{_ND}[tuple[N], {intp}]"', result.stdout
    assert got[19] == '"int"', result.stdout
    # A size= with a plain `int` has an `int` axis, as for the others (issue 412).
    assert got[20] == f'"{_ND}[tuple[int, Literal[3]], {intp}]"', result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [21], result.stdout
    assert "randint parameters cannot broadcast" in errors[21][0], result.stdout
    assert _run_fixture("randint_sizes.py") == ["(4, 3) (3,)"]


def test_sampler_int_size_member_is_an_int_axis() -> None:
    # Issue 412: a size with a plain `int` member kept the stubs'
    # `(Any, ...)`. It is an `int` axis there now, as np.zeros((m, t))
    # gives, for size= and the positional forms, on RandomState and
    # Generator. As the value of a name or attribute bound again it keeps
    # the stubs' answer, so the rebindings at 35 and 44 stay accepted.
    result = run_mypy(FIXTURES / "sampler_int_size.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    m_int = f'"{_ND}[tuple[M, int], {_F64}]"'
    int_m = f'"{_ND}[tuple[int, M], {_F64}]"'
    assert reveals_by_line(result) == {
        18: m_int,
        19: m_int,
        20: int_m,
        21: m_int,
        22: m_int,
        23: f'"{_ND}[tuple[M, int], {intp}]"',
        24: f'"{_ND}[tuple[M, int, Literal[4]], {_F64}]"',
        25: m_int,
        26: int_m,
        27: f'"{_ND}[tuple[M, int], {i64}]"',
        28: f'"{_ND}[tuple[M, int, Literal[3]], {_F64}]"',
        29: m_int,
        # No size among the members: the stubs' answer.
        30: f'"{_ND}[tuple[Any, ...], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [52], result.stdout
    assert "[return-value]" in errors[52][0], result.stdout
    assert _run_fixture("sampler_int_size.py") == ["(2, 5, 4) (2, 5) (2, 3) (2, 3)"]


def test_window_functions_are_m_long() -> None:
    # np.hamming & co took the stubs' `(int,)`: M is now read like eye's
    # N, and a literal below 1 is (0,) as numpy gives, never an error. A
    # plain `int` or a float M (numpy truncates it) keeps `(int,)`.
    result = run_mypy(FIXTURES / "window_sizes.py")
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[K], {_F64}]"',
        16: f'"{_ND}[tuple[N+1], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[0]], {_F64}]"',
        19: f'"{_ND}[tuple[int], {_F64}]"',
        20: f'"{_ND}[tuple[int], {_F64}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("window_sizes.py") == ["(4, 3) (0,) (4,)"]


def test_fftfreq_and_rfftfreq_read_n() -> None:
    # They took the stubs' `(int,)`: fftfreq(n) is now (n,) and
    # rfftfreq(n) (n//2+1,), the size rfft gives an n-long axis. A plain
    # `int` n and an array d keep the stubs' answer.
    result = run_mypy(FIXTURES / "fftfreq_sizes.py")
    c128 = "numpy.dtype[numpy.complex128]"
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N], {_F64}]"',
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[N//2+1], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
        17: f'"{_ND}[tuple[int], {_F64}]"',
        18: f'"{_ND}[Any, Any]"',
        19: f'"{_ND}[tuple[N//2+1], {c128}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("fftfreq_sizes.py") == ["(5,) (9,)"]


def test_digitize_has_the_shape_of_x() -> None:
    # np.digitize of a numty array was `Any`: it is x's shape in int64,
    # as np.searchsorted's answer. A scalar x keeps the stubs' answer.
    # Bins of a known rank other than 1 are an error: numpy raises for
    # them whatever x is.
    result = run_mypy(FIXTURES / "digitize_shape.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    got = reveals_by_line(result)
    assert got[14] == f'"{_ND}[tuple[N], {i64}]"', result.stdout
    assert got[15] == f'"{_ND}[tuple[N, K], {i64}]"', result.stdout
    assert "ndarray" not in got[16], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17, 18], errors
    assert "digitize bins must be 1-dimensional, got shape (N, K)" in errors[17][0], errors
    assert "digitize bins must be 1-dimensional, got shape ()" in errors[18][0], errors
    assert _run_fixture("digitize_shape.py") == ["(2, 3) int64"]


def test_meshgrid_gives_a_grid_per_input() -> None:
    # np.meshgrid of numty arrays was `Any` per grid: each grid now has
    # every input's (flattened) size, the first two swapped for the
    # default indexing="xy", and its own input's dtype.
    result = run_mypy(FIXTURES / "meshgrid_shapes.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    got = reveals_by_line(result)
    assert got[15] == f'"{_ND}[tuple[K, N], {_F64}]"', result.stdout
    assert got[16] == f'"{_ND}[tuple[K, N], {f32}]"', result.stdout
    assert got[17] == f'"{_ND}[tuple[N, K], {_F64}]"', result.stdout
    assert got[18] == (
        f'"tuple[{_ND}[tuple[Literal[1], N], {_F64}], {_ND}[tuple[K, Literal[1]], {f32}]]"'
    ), result.stdout
    assert got[19] == f'"{_ND}[tuple[K, K*N], {_F64}]"', result.stdout
    assert got[20] == '"tuple[Any, ...]"', result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("meshgrid_shapes.py") == ["(3, 2) float32 (2, 3) (1, 2) (3, 1)"]


def test_polyfit_and_polyval_shapes() -> None:
    # Both were `ndarray[Any, Any]`: polyfit gives deg+1 coefficients
    # (a column per column of a 2-D y), polyval the shape of x in the
    # promoted dtype. cov=True adds the (3, 3) covariance.
    result = run_mypy(FIXTURES / "polyfit_polyval.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[3], K], {_F64}]"',
        16: f'"{_ND}[tuple[K+1], {_F64}]"',
        17: f'"{_ND}[tuple[int], {_F64}]"',
        18: f'"tuple[{_ND}[tuple[Literal[3]], {_F64}], {_ND}[tuple[Literal[3], Literal[3]], {_F64}]]"',
        19: f'"{_ND}[tuple[N], {f32}]"',
        20: f'"{_ND}[tuple[N, K], {_F64}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("polyfit_polyval.py") == ["(3, 2) (6,) float64"]


def test_ediff1d_is_size_minus_one() -> None:
    # np.ediff1d was `ndarray[Any, Any]`: it is the flattened size minus
    # one (clamped at 0) in the input's dtype; to_begin=0.0 adds one
    # entry. A bool input (numpy refuses to subtract bools) keeps the
    # stubs' answer.
    result = run_mypy(FIXTURES / "ediff1d_size.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N-1], {_F64}]"',
        14: f'"{_ND}[tuple[N-1], {f32}]"',
        15: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[0]], {_F64}]"',
        17: f'"{_ND}[tuple[N], {_F64}]"',
        18: f'"{_ND}[Any, Any]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("ediff1d_size.py") == ["(4,) (5,) (0,)"]


def test_trapezoid_drops_its_axis() -> None:
    # np.trapezoid was `Any` for numty arrays: y's shape without `axis`
    # (a scalar for 1-D y), float64 for integer or bool y, and an array
    # x joins the dtype. A numpy-scalar dx, an x of another shape and an
    # axis out of range keep the stubs' answer; the last is an error.
    result = run_mypy(FIXTURES / "trapezoid_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: '"numpy.float64"',
        15: f'"{_ND}[tuple[N], {_F64}]"',
        16: f'"{_ND}[tuple[K], {_F64}]"',
        17: f'"{_ND}[tuple[N], {f32}]"',
        18: f'"{_ND}[tuple[N], {f32}]"',
        19: '"numpy.float64"',
        20: '"numpy.float64"',
        21: '"numpy.float64"',
        22: f'"{_ND}[tuple[N], {_F64}]"',
        23: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        24: '"numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]"',
        25: '"Any"',
        26: '"Any"',
        27: '"Any"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [27] and len(errors[27]) == 1, result.stdout
    assert "trapezoid axis 2 is out of range for 2 dimensions (shape (N, K))" in errors[27][0], result.stdout
    assert _run_fixture("trapezoid_shape.py") == ["(3,) (4,) (2, 4)", "float32 float64 float64"]


def test_unravel_index_and_ravel_multi_index_shapes() -> None:
    # Both were the stubs' unsized answers: unravel_index is one intp
    # array per entry of `shape`, each of the indices' shape (scalars for
    # a scalar index), so a wrong unpacking count is an error;
    # ravel_multi_index has the index arrays' shape, and an index count
    # that does not match `dims` is an error.
    result = run_mypy(FIXTURES / "unravel_index_shapes.py")
    intp = "numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]"
    n = f'{_ND}[tuple[N], numpy.dtype[{intp}]]'
    nk = f'{_ND}[tuple[N, K], numpy.dtype[{intp}]]'
    loose = f'{_ND}[tuple[Any, ...], numpy.dtype[{intp}]]'
    assert reveals_by_line(result) == {
        14: f'"tuple[{n}, {n}]"',
        15: f'"tuple[{nk}, {nk}, {nk}]"',
        16: f'"tuple[{intp}, {intp}]"',
        17: f'"tuple[{n}]"',
        18: f'"tuple[{loose}, ...]"',
        19: f'"{n}"',
        20: f'"{nk}"',
        21: f'"{loose}"',
        22: f'"{loose}"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [21, 25] and len(errors[21]) == 1, result.stdout
    assert "ravel_multi_index needs one index per dimension of dims (3, 4), got 3" in errors[21][0], result.stdout
    assert "Need more than 2 values to unpack (3 expected)" in errors[25][0], result.stdout
    assert _run_fixture("unravel_index_shapes.py") == ["[(4,), (4,)] 3", "(4,) (2, 3)"]


def test_ravel_multi_index_reports_a_coordinate_out_of_range() -> None:
    # np.ravel_multi_index of a literal coordinate outside [0, size) of its
    # axis kept the stubs' answer with mode="raise", the default, while
    # numpy raises ValueError ("invalid entry in coordinates array").
    result = run_mypy(FIXTURES / "bad_ravel_multi_bounds.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    axis0 = "is out of range for axis 0 with size 2 of dims (2, 3)"
    assert f"ravel_multi_index index 2 {axis0}" in errors[8][0], result.stdout
    assert f"ravel_multi_index index -1 {axis0}" in errors[9][0], result.stdout
    assert f"ravel_multi_index index 2 {axis0}" in errors[10][0], result.stdout
    assert "ravel_multi_index index 3 is out of range for axis 1 with size 3 of dims (2, 3)" in errors[11][0], (
        result.stdout
    )
    assert _run_fixture("bad_ravel_multi_bounds.py") == ["ValueError"] * 4


def test_unravel_index_reports_an_index_out_of_range() -> None:
    # np.unravel_index of a literal index outside [0, size) kept the stubs'
    # answer, while numpy raises ValueError; a negative index is not
    # counted from the end there.
    result = run_mypy(FIXTURES / "bad_unravel_bounds.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "unravel_index index 6 is out of range for shape (2, 3) of size 6" in errors[8][0], result.stdout
    assert "unravel_index index -1 is out of range for shape (2, 3) of size 6" in errors[9][0], result.stdout
    assert "unravel_index index 7 is out of range for shape (2, 3) of size 6" in errors[10][0], result.stdout
    assert "unravel_index index 1 is out of range for shape () of size 1" in errors[11][0], result.stdout
    assert _run_fixture("bad_unravel_bounds.py") == ["ValueError"] * 4


def test_linalg_reports_inputs_of_rank_below_2() -> None:
    # Each kept the stubs' answer without a report, which would have failed
    # the stubs' overloads; the reports now go past mypy's trial.
    result = run_mypy(FIXTURES / "bad_linalg_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 14, 15, 16], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    for line, op in ((12, "svdvals"), (13, "matrix_norm")):
        assert errors[line][0].endswith(f"linalg.{op} requires at least 2 dimensions, got shape (N,)  [numty-shape]")
    for line, op in ((14, "diagonal"), (15, "trace")):
        assert f"linalg.{op} requires at least 2 dimensions, got 1 (shape (N,))  [numty-shape]" in errors[line][0]
    assert "linalg.vector_norm axis 1 is out of range for 1 dimensions (shape (N,))  [numty-axis]" in errors[16][0]
    assert _run_fixture("bad_linalg_rank.py") == ["LinAlgError", "AxisError", "ValueError", "ValueError", "AxisError"]


def test_svdvals_is_svd_without_uv() -> None:
    # np.linalg.svdvals was the stubs' `(Any, ...)`: it is svd's `s`,
    # (..., ?K) for K = min(M, N) in the real dtype, exact for a square
    # input. A 1-D input is an error (numpy: LinAlgError).
    result = run_mypy(FIXTURES / "svdvals_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    got = {line: re.sub(r"\?U@\d+[a-z]?", "?U", note) for line, note in reveals_by_line(result).items()}
    assert got == {
        15: f'"{_ND}[tuple[min(K, N)], {_F64}]"',
        16: f'"{_ND}[tuple[B, min(K, N)], {f32}]"',
        17: f'"{_ND}[tuple[N], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[2]], {f32}]"',
        20: f'"{_ND}[Any, Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and len(errors[20]) == 1, result.stdout
    assert "linalg.svdvals requires at least 2 dimensions" in errors[20][0], result.stdout
    assert _run_fixture("svdvals_shape.py") == ["(3,) float32"]


def test_matrix_norm_and_vector_norm_reduce_their_axes() -> None:
    # Both were the stubs' Any for numty arrays. matrix_norm reduces the
    # last two axes and vector_norm reduces `axis` (all by default), in
    # the real dtype. A 1-D matrix_norm and an axis out of range are errors
    # (numpy: AxisError).
    result = run_mypy(FIXTURES / "matrix_vector_norm.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        15: '"numpy.float64"',
        16: f'"{_ND}[tuple[B], {f32}]"',
        17: f'"{_ND}[tuple[B, Literal[1], Literal[1]], {f32}]"',
        18: '"numpy.float64"',
        19: '"numpy.floating[numpy._typing._nbit_base._32Bit]"',
        20: '"numpy.float64"',
        21: f'"{_ND}[tuple[B, K], {f32}]"',
        22: f'"{_ND}[tuple[K], {f32}]"',
        23: f'"{_ND}[tuple[Literal[1], Literal[1]], {_F64}]"',
        24: f'"{_ND}[tuple[K], {_F64}]"',
        25: '"Any"',
        26: '"Any"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [25, 26] and all(len(v) == 1 for v in errors.values()), result.stdout
    assert "linalg.matrix_norm requires at least 2 dimensions" in errors[25][0], result.stdout
    assert "linalg.vector_norm axis 2 is out of range for" in errors[26][0], result.stdout
    assert _run_fixture("matrix_vector_norm.py") == ["(2,) (2, 1, 1) float32", "(2, 4) (4,) ()"]


def test_matrix_rank_is_one_rank_per_matrix() -> None:
    # np.linalg.matrix_rank was the stubs' Any for numty arrays: it is the
    # batch axes in int64, a scalar for one matrix. Below rank 2 (numpy's
    # Python 0 or 1) and float16 (which linalg refuses) keep the stubs'
    # answer, with no report.
    result = run_mypy(FIXTURES / "matrix_rank_shape.py")
    i64 = "numpy.signedinteger[numpy._typing._nbit_base._64Bit]"
    assert reveals_by_line(result) == {
        15: f'"{i64}"',
        16: f'"{_ND}[tuple[B], numpy.dtype[{i64}]]"',
        17: f'"{i64}"',
        18: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[{i64}]]"',
        19: '"Any"',
        20: '"Any"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("matrix_rank_shape.py") == ["int64 (2, 3)"]


def test_linalg_diagonal_and_trace_use_the_last_two_axes() -> None:
    # Both were the stubs' unsized answers for numty arrays: the batch
    # axes stay, the diagonal's length follows them, and the trace has
    # sum's dtype. A 1-D input is an error (numpy: ValueError); a trace
    # dtype= keeps the stubs' answer.
    result = run_mypy(FIXTURES / "linalg_diagonal_trace.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    got = {line: re.sub(r"\?U@\d+[a-z]?", "?U", note) for line, note in reveals_by_line(result).items()}
    assert got == {
        15: f'"{_ND}[tuple[N], {_F64}]"',
        16: f'"{_ND}[tuple[B, N], {f32}]"',
        17: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
        18: f'"{_ND}[tuple[?U], {_F64}]"',
        19: '"numpy.float64"',
        20: f'"{_ND}[tuple[B], {f32}]"',
        21: f'"{_ND}[tuple[B], {i64}]"',
        22: '"numpy.ndarray[tuple[Any, ...], numpy.dtype[Any]]"',
        23: '"Any"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22] and len(errors[22]) == 1, result.stdout
    assert "linalg.diagonal requires at least 2 dimensions, got 1" in errors[22][0], result.stdout
    assert _run_fixture("linalg_diagonal_trace.py") == ["(2, 3) int64"]


def test_histogram_bin_edges_is_histograms_edges() -> None:
    # np.histogram_bin_edges was `ndarray[Any, Any]`: it is np.histogram's
    # edges, read the same way. A string `bins` keeps the stubs' answer.
    result = run_mypy(FIXTURES / "histogram_bin_edges_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[11]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[17]], {f32}]"',
        16: f'"{_ND}[tuple[Literal[6]], {_F64}]"',
        17: f'"{_ND}[tuple[B], {_F64}]"',
        18: f'"{_ND}[tuple[B+1], {_F64}]"',
        19: f'"{_ND}[Any, Any]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("histogram_bin_edges_shape.py") == ["(11,) float64"]


def test_lexsort_has_the_shape_of_one_key() -> None:
    # np.lexsort was the stubs' unsized intp array: it has the shape of
    # one key. Keys of different shapes, a 1-D array of keys (a scalar
    # answer) and a written axis keep the stubs' answer.
    result = run_mypy(FIXTURES / "lexsort_shape.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {intp}]"',
        15: f'"{_ND}[tuple[N, K], {intp}]"',
        16: f'"{_ND}[tuple[N], {intp}]"',
        17: f'"{_ND}[tuple[Literal[2], Literal[5]], {intp}]"',
        18: f'"{_ND}[tuple[Any, ...], {intp}]"',
        19: f'"{_ND}[tuple[Any, ...], {intp}]"',
        20: f'"{_ND}[tuple[Any, ...], {intp}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("lexsort_shape.py") == ["(5,) (2, 5) int64"]


def test_lexsort_reports_keys_of_different_shapes() -> None:
    # np.lexsort kept the stubs' answer for keys whose shapes differ, on
    # the belief that numpy broadcasts them; it does not, and raises
    # ValueError ("all keys need to be the same shape").
    result = run_mypy(FIXTURES / "bad_lexsort_keys.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "lexsort keys need the same shape, got (3,) and (4,)" in errors[8][0], result.stdout
    assert "lexsort keys need the same shape, got (3,) and (1, 3)" in errors[9][0], result.stdout
    assert "lexsort keys need the same shape, got (2, 3) and (2, 1)" in errors[10][0], result.stdout
    assert _run_fixture("bad_lexsort_keys.py") == ["ValueError"] * 3


def test_fill_diagonal_reports_an_array_without_a_diagonal() -> None:
    # np.fill_diagonal was not hooked: an array of fewer than 2 dimensions,
    # and one of 3 or more whose sides provably differ, passed while numpy
    # raises ValueError for both.
    result = run_mypy(FIXTURES / "bad_fill_diagonal.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "fill_diagonal needs at least 2 dimensions, got shape (3,)  [numty-shape]" in errors[8][0], result.stdout
    assert "fill_diagonal needs at least 2 dimensions, got shape ()" in errors[9][0], result.stdout
    unequal = "fill_diagonal needs all dimensions of equal length from 3 dimensions, got shape (2, 3, 3)"
    assert unequal in errors[10][0], result.stdout
    assert "fill_diagonal needs at least 2 dimensions, got shape (?,)" in errors[12][0], result.stdout
    assert _run_fixture("bad_fill_diagonal.py") == ["ValueError"] * 4 + ["2.0"]


def test_diag_indices_are_ndim_arrays_of_n() -> None:
    # np.diag_indices kept the stubs' `(int,)` arrays and diag_indices_from
    # was `tuple[Any, ...]`: both are ndim intp arrays of (n,). A matrix
    # that is not square keeps the stubs' answer.
    result = run_mypy(FIXTURES / "diag_indices_shape.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    four = f"{_ND}[tuple[Literal[4]], {intp}]"
    n = f"{_ND}[tuple[N], {intp}]"
    assert reveals_by_line(result) == {
        14: f'"tuple[{four}, {four}]"',
        15: f'"tuple[{n}, {n}, {n}]"',
        16: f'"tuple[{n}, {n}]"',
        17: f'"tuple[{n}, {n}]"',
        18: f'"tuple[{n}, {n}, {n}]"',
        19: '"tuple[Any, ...]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("diag_indices_shape.py") == ["[(4,), (4,), (4,)] [(3,), (3,)]"]


def test_tril_and_triu_indices_count_the_triangle() -> None:
    # The stubs give two `(int,)` arrays: the length is now counted for
    # literal sizes, and is one fresh unknown shared by both arrays (and
    # by `x[rows, cols]`) otherwise. A 1-D array keeps the stubs' answer
    # and is an error, as numpy raises for it.
    result = run_mypy(FIXTURES / "tril_indices_shape.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"

    def pair(size: str) -> str:
        return f'"tuple[{_ND}[tuple[{size}], {intp}], {_ND}[tuple[{size}], {intp}]]"'

    got = reveals_by_line(result)
    assert {line: got[line] for line in range(14, 19)} == {
        14: pair("Literal[10]"),
        15: pair("Literal[6]"),
        16: pair("Literal[6]"),
        17: pair("Literal[12]"),
        18: pair("Literal[6]"),
    }, result.stdout
    assert got[19] == pair("?U@19") and got[20] == pair("?U@20"), result.stdout
    assert got[21] == pair("int"), result.stdout
    assert got[23] == f'"{_ND}[tuple[?U@22], {_F64}]"', result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and len(errors[21]) == 1, result.stdout
    assert "tril_indices_from needs a 2-d array, got shape (N,)" in errors[21][0], result.stdout
    assert _run_fixture("tril_indices_shape.py") == ["[(10,), (10,)] [(6,), (6,)] (6,)", "(12,) (6,)"]


def test_cumulative_sum_and_prod_keep_the_shape() -> None:
    # Both were `ndarray[Any, Any]` for numty arrays: cumsum's answer,
    # one more along the axis with include_initial=True. A 2-D input
    # with no axis keeps the stubs' answer and is an error, as numpy
    # raises for it; an axis out of range is reported as for cumsum.
    result = run_mypy(FIXTURES / "cumulative_sum_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[N+1], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {_F64}]"',
        17: f'"{_ND}[tuple[N+1, K], {_F64}]"',
        18: f'"{_ND}[tuple[N], {i64}]"',
        19: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        20: f'"{_ND}[Any, Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [20, 21] and len(errors[20]) == 1, result.stdout
    assert "cumulative_sum needs an axis for shape (N, K)" in errors[20][0], result.stdout
    assert "cumulative_sum axis 2 is out of range for 2 dimensions" in errors[21][0], result.stdout
    assert _run_fixture("cumulative_sum_shape.py") == ["(2, 4) int64"]


def test_cumulative_sum_reports_a_missing_axis() -> None:
    # An input of more than one dimension with no axis (or axis=None)
    # kept the stubs' answer without a report, since a report failed each
    # of the stubs' overloads; numpy raises for it. 1-D and 0-d input may
    # leave the axis out.
    result = run_mypy(FIXTURES / "bad_cumulative_axis.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "cumulative_sum needs an axis for shape (2, 3)" in errors[8][0], result.stdout
    assert "cumulative_prod needs an axis for shape (2, 3, 4)" in errors[9][0], result.stdout
    assert "cumulative_sum needs an axis for shape (2, 3)" in errors[10][0], result.stdout
    assert _run_fixture("bad_cumulative_axis.py") == ["ValueError"] * 3 + ["(3,) (1,)"]


def test_unwrap_keeps_the_shape() -> None:
    # np.unwrap was `Any` for numty arrays: p's shape, float dtypes kept,
    # float64 for integer or bool samples. A period that is not a Python
    # float and an axis out of range keep the stubs' answer; the last is
    # an error, as numpy raises for it.
    result = run_mypy(FIXTURES / "unwrap_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    f16 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._16Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {_F64}]"',
        17: f'"{_ND}[tuple[N, K], {_F64}]"',
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[2], Literal[3]], {f16}]"',
        20: f'"{_ND}[Any, Any]"',
        21: f'"{_ND}[Any, Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and len(errors[21]) == 1, result.stdout
    assert "unwrap axis 2 is out of range for 2 dimensions (shape (N, K))" in errors[21][0], result.stdout
    assert _run_fixture("unwrap_shape.py") == ["(2, 3) float64 float32"]


def test_sort_complex_keeps_the_shape_as_complex() -> None:
    # np.sort_complex was `Any` for numty arrays of real dtypes: a's shape,
    # complex64 for int8, int16, uint8 and uint16, complex128 for the other
    # real dtypes. A complex `a` keeps its dtype, as the stubs had it.
    result = run_mypy(FIXTURES / "sort_complex_shape.py")
    c128 = "numpy.dtype[numpy.complex128]"
    c64 = "numpy.dtype[numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        22: f'"{_ND}[tuple[N, K], {c128}]"',
        23: f'"{_ND}[tuple[N], {c128}]"',
        24: f'"{_ND}[tuple[N], {c64}]"',
        25: f'"{_ND}[tuple[N, K], {c64}]"',
        26: f'"{_ND}[tuple[N], {c128}]"',
        27: f'"{_ND}[tuple[N], {c128}]"',
        28: f'"{_ND}[tuple[N], {c64}]"',
        29: f'"{_ND}[tuple[Literal[2], Literal[3]], {c128}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("sort_complex_shape.py") == ["(2, 3) complex64 complex128"]


def test_linalg_matmul_and_outer_answer_as_matmul_and_outer() -> None:
    # np.linalg.matmul and np.linalg.outer were `Any` for numty arrays.
    # matmul solves as np.matmul and reports the same errors, without
    # an overload error next to them; outer is np.outer for two vectors.
    result = run_mypy(FIXTURES / "linalg_matmul_outer.py")
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N, M], {_F64}]"',
        17: f'"{_ND}[tuple[B, N], {_F64}]"',
        18: f'"{_ND}[tuple[M], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        20: f'"{_ND}[tuple[K, N], {_F64}]"',
        21: f'"{_ND}[tuple[M, M], {i32}]"',
        22: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23, 24], result.stdout
    assert len(errors[23]) == 1, result.stdout
    assert errors[23][0].endswith("matmul inner dimensions disagree: 3 vs 4  [numty-shape]"), result.stdout
    assert len(errors[24]) == 1, result.stdout
    assert errors[24][0].endswith(
        "matmul inner dimensions (shapes (N, K) vs (N, K)): K and N are different names  [numty-names]"
    ), result.stdout
    assert _run_fixture("linalg_matmul_outer.py") == ["(2, 4) (2, 3)"]


def test_vecdot_matvec_vecmat_are_matmul_with_a_row_or_a_column() -> None:
    # np.vecdot, np.matvec and np.vecmat were `Any` for numty arrays. Each
    # is matmul with the vector made a row or a column; the axes the
    # vectors gained are dropped, and clashes are matmul's errors under
    # the gufunc's name.
    result = run_mypy(FIXTURES / "vecdot_shapes.py")
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N], {_F64}]"',
        17: f'"{_ND}[tuple[B, N], {_F64}]"',
        18: '"numpy.float64"',
        19: f'"{_ND}[tuple[M], {_F64}]"',
        20: f'"{_ND}[tuple[N, M], {_F64}]"',
        21: f'"{_ND}[tuple[K], {_F64}]"',
        22: f'"{_ND}[tuple[M], {_F64}]"',
        23: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [24, 25, 26], result.stdout
    assert [len(errors[line]) for line in (24, 25, 26)] == [1, 1, 1], result.stdout
    assert errors[24][0].endswith("vecdot inner dimensions disagree: 3 vs 4  [numty-shape]"), result.stdout
    assert errors[25][0].endswith("matvec inner dimensions disagree: 3 vs 2  [numty-shape]"), result.stdout
    assert "vecdot batch dimensions disagree: (2,) vs (4,)" in errors[26][0], result.stdout
    assert _run_fixture("vecdot_shapes.py") == ["(2,) (4, 2) (3,)"]


def test_i0_keeps_the_shape_typed_as_sinc() -> None:
    # np.i0 was `Any` for numty arrays: x's shape, float dtypes kept,
    # float64 for integer and bool input, as np.sinc gives.
    result = run_mypy(FIXTURES / "i0_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    f16 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._16Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {_F64}]"',
        17: f'"{_ND}[tuple[N], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[3]], {f16}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("i0_shape.py") == ["float64 float32 (2, 3)"]


def test_unique_values_is_unique() -> None:
    # np.unique_values was `Any` for numty arrays: (?U,) in x's dtype, as
    # np.unique(x) gives.
    result = run_mypy(FIXTURES / "unique_values_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    i16 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._16Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[?U@14], {_F64}]"',
        15: f'"{_ND}[tuple[?U@15], {f32}]"',
        16: f'"{_ND}[tuple[?U@16], {i32}]"',
        17: f'"{_ND}[tuple[?U@17], {i16}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("unique_values_shape.py") == ["(3,) int16"]


def test_concat_is_concatenate() -> None:
    # np.concat (`concat = concatenate` in the stubs) is reported under its
    # own name, numpy.concat, so no hook answered it: numty arrays came
    # back as `ndarray[tuple[Any, ...], dtype[Any]]`. It is
    # np.concatenate, errors included.
    result = run_mypy(FIXTURES / "concat_shape.py")
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[2*N, K], {_F64}]"',
        16: f'"{_ND}[tuple[N, K+M], {_F64}]"',
        17: f'"{_ND}[tuple[2*N, K], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[6], Literal[3]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and len(errors[19]) == 1, result.stdout
    assert errors[19][0].endswith("concatenate dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (2, 4))  [numty-shape]")
    assert _run_fixture("concat_shape.py") == ["(6, 3) (2, 4)"]


def test_compress_cuts_its_axis_to_the_count_of_its_mask() -> None:
    # np.compress was `Any` for numty arrays: `axis` becomes the count the
    # condition keeps (a mask variable's, as for x[keep], issue #288), and
    # without an axis the answer is 1-D. An axis out of range keeps the
    # stubs' answer and is an error, as numpy raises for it.
    result = run_mypy(FIXTURES / "compress_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i16 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._16Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[?U@15, K], {_F64}]"',
        16: f'"{_ND}[tuple[?U@15, K], {_F64}]"',
        17: f'"{_ND}[tuple[N, ?U@17], {_F64}]"',
        18: f'"{_ND}[tuple[N, ?U@17], {_F64}]"',
        19: f'"{_ND}[tuple[?U@15], {f32}]"',
        20: f'"{_ND}[tuple[Literal[2], ?U@20], {i16}]"',
        21: f'"{_ND}[Any, Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and len(errors[21]) == 1, result.stdout
    assert "compress axis 2 is out of range for 2 dimensions (shape (N, K))" in errors[21][0], result.stdout
    assert _run_fixture("compress_shape.py") == ["(2, 2) (2,)"]


def test_trim_zeros_gives_each_trimmed_axis_an_unknown() -> None:
    # np.trim_zeros was `tuple[Any, ...]` for numty arrays (the stubs
    # return the input's type, which would claim the old sizes). Each
    # trimmed axis is a fresh unknown, all of them for axis=None; the
    # dtype stays. An axis out of range keeps the old answer.
    result = run_mypy(FIXTURES / "trim_zeros_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[?U@14], {_F64}]"',
        15: f'"{_ND}[tuple[?U@15], {f32}]"',
        16: f'"{_ND}[tuple[?U@16, ?U@16b], {i32}]"',
        17: f'"{_ND}[tuple[?U@17, K], {i32}]"',
        18: f'"{_ND}[tuple[N, ?U@18], {i32}]"',
        19: f'"{_ND}[tuple[?U@19, ?U@19b], {_F64}]"',
        20: f'"{_ND}[tuple[Any, ...], {i32}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("trim_zeros_shape.py") == ["(1, 2) (3, 2) int16"]


def test_an_axis_move_numty_cannot_read_gives_no_size() -> None:
    # moveaxis, rollaxis, `.transpose(perm)` and `.swapaxes(ax, 0)` kept
    # the stubs' answer, the input's own shape, as an exact claim. The
    # rank stays; equal sizes are the same in any order.
    result = run_mypy(FIXTURES / "axes_unread.py")
    unknown = f'"{_ND}[tuple[Any, Any], {_F64}]"'
    assert reveals_by_line(result) == {
        **dict.fromkeys((22, 23, 24, 25, 26, 27), unknown),
        28: f'"{_ND}[tuple[N, N], {_F64}]"',
        29: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        39: f'"{_ND}[tuple[M, K], {_F64}] | {_ND}[tuple[M, N], {_F64}]"',
        40: f'"{_ND}[tuple[M, K], {_F64}] | {_ND}[tuple[M, N], {_F64}]"',
        42: f'"{_ND}[tuple[K, N, M], {_F64}]"',
        43: f'"{_ND}[tuple[K, N, M], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [47, 48, 49], result.stdout
    assert "too many indices for 2 dimensions (got 3, " in errors[47][0], result.stdout
    assert "matmul inner dimensions disagree: 2 vs 5" in errors[48][0], result.stdout
    assert "moveaxis source axis 3 is out of range for " in errors[49][0], result.stdout
    assert _run_fixture("axes_unread.py") == ["(3, 4, 6)", "(5, 7, 2)", "IndexError"]


def test_append_reads_index_arrays_and_an_unread_axis() -> None:
    # np.arange and np.argsort give the platform's `int`, whose dtype has
    # no width to promote by: np.append kept the shape of its first array.
    result = run_mypy(FIXTURES / "append_index_arrays.py")
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[2*N], {intp}]"',
        17: f'"{_ND}[tuple[2*N], {intp}]"',
        18: f'"{_ND}[tuple[M+N], {_F64}]"',
        19: f'"{_ND}[tuple[2*N], numpy.dtype[numpy.str_]]"',
        20: f'"{_ND}[tuple[2*N], {_F64}]"',
        21: f'"{_ND}[tuple[Any, Any], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [25, 26], result.stdout
    assert "broadcast shapes disagree at trailing axis 0: 6 vs 3" in errors[25][0], result.stdout
    assert "index 6 is out of range for axis 0 with size 6" in errors[26][0], result.stdout
    assert _run_fixture("append_index_arrays.py") == ["(6,)", "(8,) (9,) (8,) (8, 3)", "ValueError"]


def test_unstack_gives_one_array_per_entry_of_its_axis() -> None:
    # np.unstack was `tuple[Any, ...]` for numty arrays. Each item drops
    # the axis; a literal size gives a tuple of that many, so unpacking
    # it into the wrong count is mypy's own error. An axis out of range
    # keeps the stubs' answer and is an error, as numpy raises for it.
    # An entry of a vector is a scalar, as `w[0]` is: it was a 0-d array.
    result = run_mypy(FIXTURES / "unstack_shape.py")
    row3 = f"{_ND}[tuple[Literal[3]], {_F64}]"
    assert reveals_by_line(result) == {
        14: f'"tuple[{_ND}[tuple[K], {_F64}], ...]"',
        15: f'"tuple[{_ND}[tuple[N], {_F64}], ...]"',
        16: '"tuple[numpy.floating[numpy._typing._nbit_base._32Bit], ...]"',
        17: f'"tuple[{row3}, {row3}]"',
        19: f'"{row3}"',
        21: f'"{_ND}[tuple[K], {_F64}]"',
        23: '"tuple[Any, ...]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22, 23] and len(errors[22]) == len(errors[23]) == 1, result.stdout
    assert errors[22][0].endswith("Too many values to unpack (2 expected, 3 provided)  [misc]"), result.stdout
    assert "unstack axis 2 is out of range for 2 dimensions (shape (N, K))" in errors[23][0], result.stdout
    assert _run_fixture("unstack_shape.py") == ["3 (2,)", "float32 2.0", "[2, 'aa']"]


def test_builders_read_a_max_as_one_size() -> None:
    # mypy types `max(len(x), 3)` as `N | Literal[3]`: np.zeros gave one
    # array for each, and refused `max(k, -1)` for the -1 of the union.
    result = run_mypy(FIXTURES / "builders_extreme_sizes.py")
    clipped, rows = f'"{_ND}[tuple[K], {_F64}]"', f'"{_ND}[tuple[K, Literal[2]], {_F64}]"'
    assert reveals_by_line(result) == {
        26: clipped,
        27: rows,
        28: clipped,
        29: rows,
        34: f'"{_ND}[tuple[N, Literal[3]], {_F64}] | {_ND}[tuple[Literal[0], Literal[3]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [38, 39, 40], result.stdout
    assert "negative dimensions are not allowed (shape (-1,))" in errors[38][0], result.stdout
    assert "negative dimensions are not allowed (shape (-1, 2))" in errors[39][0], result.stdout
    assert "tuple[max(N, 3)]" in errors[40][0], result.stdout
    assert _run_fixture("builders_extreme_sizes.py") == [
        "(3,) (0,) (1, 2) (0,)", "(3,) (1,) (1, 2) (1,)", "(5,) (3,) (5, 2) (5,)", "ValueError",
    ]


def test_a_shape_keeps_its_sizes_after_an_equality_test() -> None:
    # mypy narrows both sides of `x.shape == y.shape` to what they have in
    # common, `Never` for two names, and `x.shape[-1]` to y's size. The
    # result has x's names or y's, as the return declares.
    result = run_mypy(FIXTURES / "shape_after_equal_test.py")
    assert reveals_by_line(result) == {
        83: '"tuple[N, K]"',
        84: f'"{_ND}[tuple[M, N], {_F64}]"',
        88: '"tuple[N] | tuple[K]"',
        94: '"tuple[N, Literal[3]?]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [78, 99, 100], result.stdout
    assert "[return-value]" in errors[78][0] and "tuple[K]" in errors[78][0], result.stdout
    assert "broadcast at trailing axis 0 (shapes (N,) vs (M+2,))" in errors[99][0], result.stdout
    assert "[dict-item]" in errors[100][0], result.stdout
    assert _run_fixture("shape_after_equal_test.py") == [
        "0.0 (2, 3) (2,)", "(2, 3) (2,) 2 (2, 3)", "0.0 (5, 3) (5,)", "(5, 3) (5,) 5 (5, 3)",
    ]


def test_unstack_reports_input_numpy_refuses() -> None:
    # A 0-d array and an axis out of range kept the stubs' answer without
    # a report, since a report failed each of the stubs' overloads.
    result = run_mypy(FIXTURES / "bad_unstack.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "unstack needs at least 1 dimension, got shape ()" in errors[8][0], result.stdout
    assert "unstack axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "unstack axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[10][0], result.stdout
    assert _run_fixture("bad_unstack.py") == ["ValueError"] * 3


def test_select_broadcasts_its_conditions_and_choices() -> None:
    # np.select was `Any` for numty arrays: the broadcast of every
    # condition and choice, in result_type of the choices and the default
    # with Python scalars weak, as numpy keeps them.
    result = run_mypy(FIXTURES / "select_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N, K], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {i64}]"',
        17: f'"{_ND}[tuple[N, K], {_F64}]"',
        18: f'"{_ND}[tuple[N, K], {_F64}]"',
        19: f'"{_ND}[tuple[N, K], {_F64}]"',
        20: f'"{_ND}[tuple[Literal[2], Literal[3]], {f32}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("select_shape.py") == ["float32 (2, 3)"]


def test_multi_dot_is_matmul_folded_over_its_arrays() -> None:
    # np.linalg.multi_dot was `tuple[Any, ...]`-shaped for numty arrays and
    # an array for two vectors, which numpy multiplies to a scalar. The
    # chain is matmul folded left to right, a 1-D first array a row and a
    # 1-D last one a column; a mismatch names the two arrays, without an
    # overload error next to it.
    result = run_mypy(FIXTURES / "multi_dot_shape.py")
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N, P], {_F64}]"',
        17: f'"{_ND}[tuple[P], {_F64}]"',
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: '"numpy.float64"',
        20: f'"{_ND}[tuple[N, M], {_F64}]"',
        21: f'"{_ND}[tuple[N, M], {_F64}]"',
        22: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23, 24], result.stdout
    assert len(errors[23]) == 1 and len(errors[24]) == 1, result.stdout
    assert errors[23][0].endswith(
        "multi_dot inner dimensions disagree: 3 vs 4 (arrays[0] and arrays[1])  [numty-shape]"
    ), result.stdout
    assert errors[24][0].endswith(
        "multi_dot inner dimensions (arrays[1] and arrays[2]): M and K are different names  [numty-names]"
    ), result.stdout
    assert _run_fixture("multi_dot_shape.py") == ["(2,)"]


def test_multi_dot_reports_a_count_or_rank_numpy_refuses() -> None:
    # np.linalg.multi_dot of one array, or from three of a first or last
    # array that is not 1-D or 2-D or one between them that is not 2-D,
    # kept the stubs' answer, while numpy raises ValueError ("Expecting at
    # least two arrays") and LinAlgError ("Array must be two-dimensional").
    result = run_mypy(FIXTURES / "bad_multi_dot.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "multi_dot needs at least two arrays, got 1" in errors[10][0], result.stdout
    between = "multi_dot needs the arrays between the ends 2-D, got shape"
    assert f"{between} (2, 2, 2) for array 1" in errors[11][0], result.stdout
    assert "multi_dot needs the first and last arrays 1-D or 2-D, got shape (2, 2, 2) for array 0" in errors[12][0], (
        result.stdout
    )
    assert f"{between} (2,) for array 1" in errors[13][0], result.stdout
    assert _run_fixture("bad_multi_dot.py") == ["ValueError", "LinAlgError", "LinAlgError", "LinAlgError"]


def test_select_and_choose_report_operands_that_do_not_broadcast() -> None:
    # Both kept the stubs' answer without a report, which would have failed
    # the stubs' overloads; numpy raises ValueError ("shape mismatch").
    result = run_mypy(FIXTURES / "bad_select_choose_broadcast.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [10, 11, 12, 13, 14], result.stdout
    tail = "4 vs 5 (shapes (3, 4) vs (3, 5))  [numty-broadcast]"
    assert all(len(v) == 1 and v[0].endswith(tail) for v in errors.values()), errors
    assert "select operands could not be broadcast together" in errors[10][0], errors
    assert "choose operands could not be broadcast together" in errors[12][0], errors
    assert reveals_by_line(result)[15] == f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"', result.stdout
    assert _run_fixture("bad_select_choose_broadcast.py") == ["ValueError"] * 5


def test_select_reports_two_lengths_or_no_conditions() -> None:
    # np.select of a condlist and a choicelist display of two lengths, or
    # of no conditions, kept the stubs' answer, while numpy raises
    # ValueError ("list of cases must be same length as list of
    # conditions", "select with an empty condition list is not possible").
    result = run_mypy(FIXTURES / "bad_select_lengths.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    per = "select needs one choice per condition"
    assert f"{per}, got 1 condition(s) and 2 choice(s)" in errors[9][0], result.stdout
    assert f"{per}, got 2 condition(s) and 1 choice(s)" in errors[10][0], result.stdout
    assert "select with an empty condition list is not possible" in errors[11][0], result.stdout
    assert _run_fixture("bad_select_lengths.py") == ["ValueError"] * 3


def test_choose_broadcasts_its_index_array_and_its_choices() -> None:
    # np.choose was `Any` for numty arrays: the broadcast of `a` and every
    # choice, in result_type of the choices with Python scalars weak, as
    # numpy keeps them; an array of choices lists them on its first axis.
    result = run_mypy(FIXTURES / "choose_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N, K], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {_F64}]"',
        17: f'"{_ND}[tuple[N, K], {f32}]"',
        18: f'"{_ND}[tuple[N, K], {i64}]"',
        19: f'"{_ND}[tuple[N, K], {_F64}]"',
        20: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("choose_shape.py") == ["(2, 3) float32"]


def test_polyder_and_polyint_change_the_coefficient_count_by_m() -> None:
    # np.polyder and np.polyint were `Any` for numty arrays. polyder drops
    # m coefficients (none are left once m reaches their count) in
    # p.dtype promoted with int64; polyint adds m in float64, complex128
    # for complex p; m=0 gives p back. A given k keeps the stubs' answer.
    result = run_mypy(FIXTURES / "polyder_polyint_shape.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    c64 = "numpy.dtype[numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N-1], {_F64}]"',
        14: f'"{_ND}[tuple[N-2], {_F64}]"',
        15: f'"{_ND}[tuple[N-1], {i64}]"',
        16: f'"{_ND}[tuple[N], {c64}]"',
        17: f'"{_ND}[tuple[Literal[0]], {_F64}]"',
        18: f'"{_ND}[tuple[N+1], {_F64}]"',
        19: f'"{_ND}[tuple[N+2], {_F64}]"',
        20: f'"{_ND}[tuple[N+1], numpy.dtype[numpy.complex128]]"',
        21: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
        22: f'"{_ND}[Any, Any]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("polyder_polyint_shape.py") == ["(0,) (5,) int64"]


def test_polyadd_and_polysub_have_the_longer_coefficient_count() -> None:
    # np.polyadd and np.polysub were `Any` for numty arrays. numpy pads
    # the shorter with leading zeros: the larger of two literal counts,
    # or the one size on both sides, in the promoted dtype. N against K
    # keeps the stubs' answer.
    result = run_mypy(FIXTURES / "polyadd_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[N], {f32}]"',
        16: f'"{_ND}[tuple[N], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
        19: f'"{_ND}[tuple[N], numpy.dtype[numpy.bool[bool]]]"',
        20: f'"{_ND}[Any, Any]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("polyadd_shape.py") == ["(4,) (5,)"]


def test_asarray_chkfinite_and_require_are_asarray() -> None:
    # np.asarray_chkfinite and np.require were `Any` for numty arrays, an
    # array of literal shape included (the stubs alone keep it). They are
    # np.asarray with a check or flags: the shape, and an explicit dtype.
    result = run_mypy(FIXTURES / "chkfinite_require_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[1], Literal[2]], {_F64}]"',
        17: f'"{_ND}[tuple[N, K], {_F64}]"',
        18: f'"{_ND}[tuple[N, K], {_F64}]"',
        19: f'"{_ND}[tuple[N, K], {f32}]"',
        20: f'"{_ND}[tuple[Literal[3]], {i64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("chkfinite_require_shape.py") == ["(1, 2) float32 (3,)"]


def test_corrcoef_has_the_shape_of_cov() -> None:
    # np.corrcoef was `Any` for numty arrays: its hook only checked the
    # rank. It is np.cov's (d, d) in np.cov's dtype; one variable is a
    # numpy scalar, which numpy gets by dividing the 0-d covariance by
    # itself. y= adds its variables, as for np.cov.
    result = run_mypy(FIXTURES / "corrcoef_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, N], {_F64}]"',
        15: f'"{_ND}[tuple[K, K], {_F64}]"',
        16: f'"{_ND}[tuple[N, N], {_F64}]"',
        17: '"numpy.float64"',
        18: f'"{_ND}[tuple[Literal[2], Literal[2]], {_F64}]"',
        19: f'"{_ND}[tuple[N, N], {f32}]"',
        20: f'"{_ND}[tuple[2*N, 2*N], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("corrcoef_shape.py") == ["(2, 2) float64"]


def test_diagflat_is_diag_of_the_flattened_input() -> None:
    # np.diagflat was `Any` for numty arrays: the flattened size on the
    # k-th diagonal of a square, (size+|k|, size+|k|), in the input dtype.
    result = run_mypy(FIXTURES / "diagflat_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[K, K], {_F64}]"',
        15: f'"{_ND}[tuple[K+2, K+2], {_F64}]"',
        16: f'"{_ND}[tuple[K+1, K+1], {f32}]"',
        17: f'"{_ND}[tuple[K*N, K*N], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[7], Literal[7]], {_F64}]"',
        19: f'"{_ND}[tuple[int, int], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("diagflat_shape.py") == ["(7, 7) (1, 1)"]


def test_vsplit_hsplit_dsplit_are_split_along_a_fixed_axis() -> None:
    # np.vsplit, np.hsplit and np.dsplit were `list[Any]` for numty arrays
    # (the stubs give the input's own type, which keeps the axis). They
    # are np.split along axis 0, 1 (0 for a vector) and 2, with its
    # errors under their own name.
    result = run_mypy(FIXTURES / "vsplit_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"list[{_ND}[tuple[N//2, K], {_F64}]]"',
        15: f'"list[{_ND}[tuple[N, K//2], {_F64}]]"',
        16: f'"list[{_ND}[tuple[K//2], {_F64}]]"',
        # Split at indices: each piece has its own size (issue 421).
        17: f'"list[{_ND}[tuple[N, K, int], {f32}]]"',
        18: f'"list[{_ND}[tuple[Literal[2], Literal[6]], {_F64}]]"',
        19: f'"list[{_ND}[tuple[Literal[4], Literal[2]], {_F64}]]"',
        20: f'"list[{_ND}[tuple[Literal[4], Literal[6], Literal[2]], {_F64}]]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and len(errors[21]) == 1, result.stdout
    assert errors[21][0].endswith(
        "hsplit cannot divide axis 1 of size 6 into 4 equal sections (shape (4, 6))  [numty-shape]"
    ), result.stdout
    assert _run_fixture("vsplit_shape.py") == ["(4, 2) (4, 6, 2)"]


def test_vsplit_hsplit_dsplit_report_an_array_below_their_rank() -> None:
    # np.vsplit of a 1-D array, np.dsplit of a 2-D one and np.hsplit of a
    # 0-d one kept the stubs' answer, while numpy raises ValueError ("vsplit
    # only works on arrays of 2 or more dimensions").
    result = run_mypy(FIXTURES / "bad_split_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "vsplit needs at least 2 dimensions, got shape (4,)" in errors[8][0], result.stdout
    assert "dsplit needs at least 3 dimensions, got shape (2, 4)" in errors[9][0], result.stdout
    assert "hsplit needs at least 1 dimension, got shape ()" in errors[10][0], result.stdout
    assert _run_fixture("bad_split_rank.py") == ["ValueError"] * 3


def test_gradient_along_several_axes_is_a_tuple_of_the_shape() -> None:
    # np.gradient of an N-d array, or along a tuple of axes, was `Any`:
    # numpy returns one array of the input's shape per axis, in the
    # dtype of one axis's gradient. An axis too short is an error, among
    # several as alone.
    result = run_mypy(FIXTURES / "gradient_axes.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    nk = f"{_ND}[tuple[N, K], {_F64}]"
    nkm = f"{_ND}[tuple[N, K, M], {f32}]"
    lit = f"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"
    assert reveals_by_line(result) == {
        15: f'"tuple[{nk}, {nk}]"',
        16: f'"tuple[{nkm}, {nkm}]"',
        17: f'"tuple[{nk}, {nk}]"',
        18: f'"{_ND}[tuple[K], {_F64}]"',
        19: f'"{nk}"',
        20: f'"tuple[{lit}, {lit}]"',
        22: f'"{nk}"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23] and len(errors[23]) == 1, result.stdout
    assert "gradient needs at least 2 elements along axis 0, got 1 (shape (1, 4))" in errors[23][0], result.stdout
    assert _run_fixture("gradient_axes.py") == ["2 (3, 4)"]


def test_gradient_reports_an_axis_too_short_for_edge_order_2() -> None:
    # numpy needs edge_order + 1 elements along each axis; only the 2 of
    # edge_order=1 was read, so an axis of 2 with edge_order=2 passed
    # while numpy raises ValueError.
    result = run_mypy(FIXTURES / "bad_gradient_edge_order.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    short = "gradient needs at least 3 elements along axis"
    assert f"{short} 0 for edge_order=2, got 2 (shape (2,))  [numty-shape]" in errors[8][0], result.stdout
    assert f"{short} 1 for edge_order=2, got 2 (shape (3, 2))" in errors[9][0], result.stdout
    assert f"{short} 0 for edge_order=2, got 2 (shape (2, 3))" in errors[10][0], result.stdout
    assert _run_fixture("bad_gradient_edge_order.py") == ["ValueError"] * 3 + ["(2,) (3,)"]


def test_gradient_reports_a_short_axis_among_several() -> None:
    # An axis of one element among several failed each of the stubs'
    # overloads, so numty kept their answer and said nothing; numpy
    # raises ValueError there as it does for one axis.
    result = run_mypy(FIXTURES / "bad_gradient_axes.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(msgs) == 1 for msgs in errors.values()), result.stdout
    assert "along axis 0, got 1 (shape (1, 4))" in errors[8][0], result.stdout
    assert "along axis 1, got 1 (shape (3, 1))" in errors[9][0], result.stdout
    assert "along axis 1, got 1 (shape (3, 1))" in errors[10][0], result.stdout
    assert _run_fixture("bad_gradient_axes.py") == ["ValueError"] * 3


def test_tensorinv_moves_the_first_ind_axes_to_the_end() -> None:
    # np.linalg.tensorinv was `Any` for numty arrays: a.shape[ind:] +
    # a.shape[:ind] in inv's dtype, when prod(a.shape[:ind]) is shown to
    # equal prod(a.shape[ind:]); (N, K) with ind=1 keeps the stubs' answer.
    result = run_mypy(FIXTURES / "tensorinv_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, N], {_F64}]"',
        15: f'"{_ND}[tuple[N, K, N, K], {f32}]"',
        16: f'"{_ND}[tuple[N, N], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[8], Literal[3], Literal[4], Literal[6]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[3], Literal[6]], {_F64}]"',
        19: f'"{_ND}[Any, Any]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("tensorinv_shape.py") == ["(8, 3, 4, 6) (2, 3, 6)"]


def test_hfft_is_irfft_and_ihfft_is_rfft() -> None:
    # np.fft.hfft and np.fft.ihfft were `Any` for numty arrays, and the
    # stubs gave hfft(c, n=8) c's own length. hfft is irfft of the
    # conjugate (n points, 2*(m-1) by default, in the real dtype) and
    # ihfft the conjugate of rfft (n//2+1 complex points), with their
    # errors under their own names.
    result = run_mypy(FIXTURES / "hfft_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    c64 = "numpy.dtype[numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]]"
    c128 = "numpy.dtype[numpy.complex128]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[8]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[8]], {f32}]"',
        16: f'"{_ND}[tuple[Literal[6], K], {_F64}]"',
        17: f'"{_ND}[tuple[K//2+1], {c64}]"',
        18: f'"{_ND}[tuple[N//2+1, K], {c128}]"',
        19: f'"{_ND}[tuple[Literal[2], Literal[6]], {c128}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and len(errors[20]) == 1, result.stdout
    assert errors[20][0].endswith(
        "hfft of 1 point along axis 0 has no output points (2*(m-1) = 0); pass n= (shape (1,))  [numty-shape]"
    ), result.stdout
    assert _run_fixture("hfft_shape.py") == ["(8,) (2, 6) float32"]


def test_fft_reports_an_axis_with_no_data_points() -> None:
    # numpy raises "Invalid number of FFT data points (0)" for a transformed
    # axis of size 0 that no n or s pads; numty answered with the shape.
    # The fft hooks report past mypy's overload trial: n=0 had a [type-var]
    # error on top.
    result = run_mypy(FIXTURES / "bad_fft_empty.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == list(range(8, 15)), result.stdout
    assert all(len(v) == 1 and v[0].endswith("[numty-shape]") for v in errors.values()), result.stdout
    assert "fft has no data points along axis 1; pass n= to pad it (shape (3, 0))" in errors[8][0]
    assert "rfft has no data points along axis 0; pass n= to pad it (shape (0,))" in errors[9][0]
    assert "fftn has no data points along axis 0; pass s= to pad it (shape (0, 3))" in errors[11][0]
    assert "fft2 has no data points along axis 1" in errors[12][0]
    assert "rfftn has no data points along axis 0" in errors[13][0]
    c128 = "numpy.dtype[numpy.complex128]]"
    got = reveals_by_line(result)
    assert got[15] == f'"{_ND}[tuple[Literal[0], Literal[3]], {c128}"', got
    assert got[16] == f'"{_ND}[tuple[Literal[4]], {c128}"', got
    assert got[17] == f'"{_ND}[tuple[Literal[0], Literal[3]], {c128}"', got
    assert got[18] == f'"{_ND}[tuple[Literal[2], Literal[3]], {c128}"', got
    assert _run_fixture("bad_fft_empty.py") == ["ValueError"] * 7 + ["[(0, 3), (4,), (0, 3)] (2, 3)"]


def test_compress_method_is_np_compress() -> None:
    # ndarray.compress was `Any`-shaped for numty arrays: it is np.compress
    # with the array as `a`, and a mask variable's count is the one
    # `v[keep]` has.
    result = run_mypy(FIXTURES / "compress_method_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[N, ?U@15], {_F64}]"',
        16: f'"{_ND}[tuple[?U@15], {_F64}]"',
        17: f'"{_ND}[tuple[?U@17], {f32}]"',
        18: f'"{_ND}[tuple[N, ?U@15], {_F64}]"',
        19: f'"{_ND}[tuple[?U@15], {_F64}]"',
        20: f'"{_ND}[tuple[?U@20, Literal[4]], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("compress_method_shape.py") == ["(2, 4)"]


def test_np_shape_is_the_shape_attribute() -> None:
    # np.shape(x) was `tuple[Any, ...]` for numty arrays, where x.shape is
    # exact: it is now the tuple `.shape` gives, unions of arrays too, so
    # unpacking it and building from it keep the sizes.
    result = run_mypy(FIXTURES / "np_shape.py")
    assert reveals_by_line(result) == {
        14: '"tuple[N, K]"',
        15: '"tuple[K]"',
        16: '"tuple[Literal[2]?, Literal[3]?]"',
        17: '"tuple[N] | tuple[N, N]"',
        18: '"tuple[int]"',
        20: '"N"',
        21: f'"{_ND}[tuple[N, K], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("np_shape.py") == ["(2, 3) (2, 3)"]


def test_choose_method_is_np_choose() -> None:
    # a.choose(choices) was `ndarray[tuple[Any, ...], dtype[Any]]` for numty
    # arrays: it now runs np.choose's hook with the array as `a`. A float
    # array keeps the stubs' answer, as np.choose does.
    result = run_mypy(FIXTURES / "choose_method_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N, K], {_F64}]"',
        16: f'"{_ND}[tuple[N, K], {f32}]"',
        17: f'"{_ND}[tuple[N, K], {i64}]"',
        18: f'"{_ND}[tuple[N, K], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[2], Literal[3]], {f32}]"',
        20: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("choose_method_shape.py") == ["(2, 3) float64"]


def test_three_operands_over_ts_that_disagree_before_it() -> None:
    # Three shapes over one `*Ts` whose leading literals never fit were
    # a numty internal error (an assert on the refused axis): they are
    # numpy's ValueError, as for two shapes.
    result = run_mypy(FIXTURES / "where_ts_three_operands.py")
    errors = _errors_by_line(result)
    assert list(errors) == [17], result.stdout
    assert "broadcast shapes disagree before the batch axes: 2 vs 5" in errors[17][0], result.stdout
    assert errors[17][0].endswith("[numty-broadcast]"), result.stdout


def test_broadcast_shapes_is_the_broadcast_of_its_shapes() -> None:
    # np.broadcast_shapes was `tuple[Any, ...]`: it is now the shape its
    # arguments broadcast to, in the form `.shape` has, and numpy's
    # ValueError for shapes that cannot broadcast. A shape with a plain
    # `int` size keeps the stubs' answer, as np.broadcast_arrays does.
    result = run_mypy(FIXTURES / "broadcast_shapes.py")
    assert reveals_by_line(result) == {
        14: '"tuple[N, K]"',
        15: '"tuple[N, K]"',
        16: '"tuple[Literal[4]?, Literal[2]?, Literal[3]?]"',
        17: '"tuple[N, K]"',
        18: '"tuple[Any, ...]"',
        19: '"tuple[Any, ...]"',
        21: '"K"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert list(errors) == [19, 28], result.stdout
    assert "(shapes (3,), (N,), (4,))" in errors[28][0], result.stdout
    assert len(errors[19]) == 1 and errors[19][0].endswith(
        "broadcast_shapes shapes disagree: broadcast shapes disagree at trailing axis 0: 3 vs 4"
        " (shapes (2, 3) vs (4,))  [numty-broadcast]"
    ), result.stdout
    assert _run_fixture("broadcast_shapes.py") == ["(4, 2, 3)"]


def test_packbits_and_unpackbits_count_bytes_and_bits() -> None:
    # np.packbits and np.unpackbits were `tuple[Any, ...]` along an axis.
    # packbits gives ceil(K/8) bytes, the size `b[:, ::8]` has, and
    # unpackbits 8*K bits, or `count` of them; no axis flattens first.
    result = run_mypy(FIXTURES / "packbits_shape.py")
    u8 = "numpy.dtype[numpy.unsignedinteger[numpy._typing._nbit_base._8Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, (K+7)//8], {u8}]"',
        15: f'"{_ND}[tuple[N, (K+7)//8], {u8}]"',
        16: f'"{_ND}[tuple[(N+7)//8, K], {u8}]"',
        17: f'"{_ND}[tuple[Literal[3], Literal[2]], {u8}]"',
        18: f'"{_ND}[tuple[Literal[4]], {u8}]"',
        19: f'"{_ND}[tuple[Any, ...], {u8}]"',
        20: f'"{_ND}[tuple[8*N, K], {u8}]"',
        21: f'"{_ND}[tuple[N, Literal[5]], {u8}]"',
        22: f'"{_ND}[tuple[N, 8*K-3], {u8}]"',
        23: f'"{_ND}[tuple[8*K*N], {u8}]"',
        24: f'"{_ND}[tuple[Literal[46]], {u8}]"',
        25: f'"{_ND}[tuple[Any, ...], {u8}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and len(errors[19]) == 1, result.stdout
    assert "packbits axis 2 is out of range for 2 dimensions (shape (N, K))" in errors[19][0], result.stdout
    assert _run_fixture("packbits_shape.py") == ["(3, 2) (4,) (46,)"]


def test_packbits_and_unpackbits_report_inputs_numpy_refuses() -> None:
    # An axis out of range and a negative count past every bit kept the
    # stubs' answer without a report, since a report failed each of the
    # stubs' overloads; numpy raises for both.
    result = run_mypy(FIXTURES / "bad_packbits_inputs.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12], result.stdout
    assert all(len(msgs) == 1 for msgs in errors.values()), result.stdout
    assert "packbits axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "packbits axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[10][0], result.stdout
    assert "unpackbits axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[11][0], result.stdout
    assert "unpackbits count -25 drops more than the 24 bits it unpacks" in errors[12][0], result.stdout
    assert _run_fixture("bad_packbits_inputs.py") == ["AxisError", "AxisError", "AxisError", "ValueError", "(2, 0)"]


def test_inverse_real_ffts_have_2_m_minus_1_points() -> None:
    # numpy's stubs keep the input's shape for irfft, hfft, irfftn and
    # irfft2, so a size `K` came back as `K` where numpy gives 2*(K-1)
    # points. irfft and hfft now give `2*K-2`; irfftn and irfft2 are
    # hooked (irfft on the last axis they transform, or its `s` entry);
    # a call that cannot be read keeps the dtype with an unknown shape.
    # irfft of rfft (line 20) is 2*(K//2): K//2+1 points in, numpy's
    # length for a round trip of K (was an unknown before the size
    # algebra could scale a division).
    result = run_mypy(FIXTURES / "irfft_size.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N, 2*K-2], {_F64}]"',
        17: f'"{_ND}[tuple[2*N-2, K], {f32}]"',
        18: f'"{_ND}[tuple[N, 2*K-2], {_F64}]"',
        # A runtime `n` is an `int` axis (issue 581).
        19: f'"{_ND}[tuple[N, int], {_F64}]"',
        20: f'"{_ND}[tuple[N, 2*(K//2)], {_F64}]"',
        21: f'"{_ND}[tuple[N, 2*K-2], {_F64}]"',
        22: f'"{_ND}[tuple[2*N-2, K], {f32}]"',
        23: f'"{_ND}[tuple[Literal[5], Literal[6]], {_F64}]"',
        24: f'"{_ND}[tuple[N, 2*K-2], {_F64}]"',
        25: f'"{_ND}[tuple[Literal[3], Literal[8]], {_F64}]"',
        26: '"numpy.ndarray[Any, Any]"',
    }, result.stdout
    # One point on the last axis leaves 2*(1-1) = 0: numpy raises.
    errors = _errors_by_line(result)
    assert sorted(errors) == [26] and len(errors[26]) == 1, result.stdout
    assert errors[26][0].endswith(
        "irfftn of 1 point along axis 1 has no output points (2*(m-1) = 0); pass s= (shape (2, 1))  [numty-shape]"
    ), result.stdout
    assert _run_fixture("irfft_size.py") == ["(3, 8) (4, 5) (3, 8) float32"]


def test_2d_ffts_report_s_of_another_length() -> None:
    # Both were left unreported, since a report failed each of the stubs'
    # overloads and mypy added a [type-var]; the hooks now report past the
    # trial. numpy raises ValueError for each.
    result = run_mypy(FIXTURES / "bad_fft2_s.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert errors[8][0].endswith("fft2 Shape and axes have different lengths (1 vs 2)  [numty-axis]")
    assert errors[9][0].endswith("rfft2 Shape and axes have different lengths (3 vs 2)  [numty-axis]")
    assert errors[10][0].endswith("irfft2 Shape and axes have different lengths (1 vs 2)  [numty-axis]")
    assert "irfft2 of 1 point along axis 1 has no output points (2*(m-1) = 0); pass s=" in errors[11][0]
    assert "irfftn of 1 point along axis 1 has no output points" in errors[12][0]
    got = reveals_by_line(result)
    assert got[13] == f'"{_ND}[tuple[Literal[5], Literal[2]], numpy.dtype[numpy.complex128]]"', got
    assert got[14] == f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"', got
    assert _run_fixture("bad_fft2_s.py") == ["ValueError"] * 5 + ["(5, 2) (3, 4)"]


def test_histogram_reports_bins_numpy_refuses() -> None:
    # A count below 1, 2-D edges or a nested display kept the stubs'
    # answer; numpy raises ValueError for each. Empty edges gave counts of
    # length -1. The stubs' twenty overloads must not add an [arg-type].
    result = run_mypy(FIXTURES / "bad_histogram_bins.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 14, 15], errors
    assert all(len(v) == 1 for v in errors.values()), errors
    assert errors[12][0].endswith("histogram bins must be 1-dimensional, got shape (N, 3)  [numty-shape]")
    assert errors[13][0].endswith("histogram bins must be 1-dimensional, got a nested display  [numty-shape]")
    assert errors[14][0].endswith("histogram bins must be positive, got 0  [numty-shape]")
    assert errors[15][0].endswith("histogram_bin_edges bins must be 1-dimensional, got shape (N, 3)  [numty-shape]")
    got = reveals_by_line(result)
    assert f"tuple[{_ND}[tuple[Literal[0]], numpy.dtype[numpy.signedinteger" in got[16], result.stdout
    assert f"{_ND}[tuple[Literal[0]], {_F64}]]" in got[16], result.stdout
    assert f"{_ND}[tuple[Literal[1]], {_F64}]]" in got[17], result.stdout
    assert _run_fixture("bad_histogram_bins.py") == ["ValueError"] * 4 + ["(0,) (0,) (0,) (1,)"]


def test_histogram2d_has_one_axis_per_count_of_bins() -> None:
    # np.histogram2d was `tuple[Any, ...]` for numty arrays, or every size
    # `int`: H is float64 with one axis per count of bins, and each edges
    # array has one entry more, in the promoted float dtype of x and y.
    result = run_mypy(FIXTURES / "histogram2d_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"

    def hist(h: str, xe: str, ye: str, edges: str = _F64) -> str:
        return f'"tuple[{_ND}[tuple[{h}], {_F64}], {_ND}[tuple[{xe}], {edges}], {_ND}[tuple[{ye}], {edges}]]"'

    assert reveals_by_line(result) == {
        14: hist("Literal[4], Literal[4]", "Literal[5]", "Literal[5]", f32),
        15: hist("Literal[10], Literal[10]", "Literal[11]", "Literal[11]"),
        16: hist("Literal[3], Literal[4]", "Literal[4]", "Literal[5]"),
        17: hist("B, Literal[2]", "B+1", "Literal[3]"),
        18: '"tuple[Any, ...]"',
        19: hist("int, int", "int", "int"),
        21: f'"{_ND}[tuple[B+1], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and len(errors[19]) == 1, result.stdout
    assert "histogram2d x and y must have the same length, got 5 and 4" in errors[19][0], result.stdout
    assert _run_fixture("histogram2d_shape.py") == ["(3, 4) float64 (4,) (5,) float64 float32"]


def test_histogram2d_reports_x_and_y_of_different_lengths() -> None:
    # x and y of different lengths kept the stubs' answer without a
    # report, since a report failed each of the stubs' overloads; numpy
    # raises "x and y must have the same length".
    result = run_mypy(FIXTURES / "bad_histogram2d_lengths.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "histogram2d x and y must have the same length, got 3 and 4" in errors[12][0], result.stdout
    assert "histogram2d x and y must have the same length, got 3 and 5" in errors[13][0], result.stdout
    assert _run_fixture("bad_histogram2d_lengths.py") == ["ValueError", "ValueError"]


def test_2d_ffts_resize_the_axes_s_lines_up_with() -> None:
    # fft2, ifft2 and rfft2 left a call with `s` to the stubs, which keep
    # the input's shape (complex input) or answer `Any`: `s` now resizes
    # the axes it lines up with, (-2, -1) by default, as fftn does.
    result = run_mypy(FIXTURES / "fft2_s_shape.py")
    c128 = "numpy.dtype[numpy.complex128]"
    c64 = "numpy.dtype[numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[Literal[4], Literal[6]], {c128}]"',
        16: f'"{_ND}[tuple[Literal[4], Literal[6]], {c128}]"',
        17: f'"{_ND}[tuple[N, Literal[4], Literal[6]], {c128}]"',
        18: f'"{_ND}[tuple[Literal[6], Literal[4]], {c128}]"',
        19: f'"{_ND}[tuple[Literal[4], Literal[4]], {c64}]"',
        20: f'"{_ND}[tuple[Literal[4], Literal[6]], {_F64}]"',
        21: f'"{_ND}[tuple[N, K], {c128}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("fft2_s_shape.py") == ["(4, 6) (2, 4, 6) (6, 4)", "(4, 4) (4, 6)"]


def test_histogramdd_has_one_axis_per_sample_dimension() -> None:
    # np.histogramdd was `tuple[Any, ...]` for numty arrays: H is float64
    # with one axis per dimension of the samples, and the edges list has
    # one length when every count is the same, in the samples' float dtype.
    result = run_mypy(FIXTURES / "histogramdd_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"

    def hist(h: str, edge: str, edges: str = _F64) -> str:
        return f'"tuple[{_ND}[tuple[{h}], {_F64}], list[{_ND}[tuple[{edge}], {edges}]]]"'

    assert reveals_by_line(result) == {
        15: hist("Literal[10], Literal[10], Literal[10]", "Literal[11]"),
        16: hist("Literal[2], Literal[3], Literal[4]", "int"),
        17: hist("Literal[10]", "Literal[11]", f32),
        18: hist("Literal[10], Literal[10]", "Literal[11]"),
        19: '"tuple[Any, ...]"',
        21: f'"{_ND}[tuple[Literal[6]], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("histogramdd_shape.py") == ["(2, 3, 4) float64 [(3,), (4,), (5,)] float32 (10,)"]


def test_ffts_that_resize_unreadably_lose_the_stubs_shape() -> None:
    # numpy's stubs keep the input's shape for every fft, and the hooks
    # handed an unreadable `n`, `s` or `axis`/`axes` back to them: a call
    # that resizes there now has an unknown shape; one that doesn't keeps it.
    result = run_mypy(FIXTURES / "fft_unread_size.py")
    lost = f'"{_ND}[tuple[Any, ...], numpy.dtype[numpy.complex128]]"'
    kept = f'"{_ND}[tuple[N, K], numpy.dtype[numpy.complex128]]"'
    # A runtime `n` of a 1-D transform is an `int` axis (issue 581).
    int_axis = f'"{_ND}[tuple[N, int], numpy.dtype[numpy.complex128]]"'
    assert reveals_by_line(result) == {
        14: int_axis,
        15: int_axis,
        **{line: lost for line in range(16, 25)},
        **{line: kept for line in (28, 29, 30)},
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("fft_unread_size.py") == ["(3, 7) (7, 3) (3, 5)", "(2, 5) (4, 5)"]


def test_view_reads_the_last_axis_as_items_of_the_new_size() -> None:
    # ndarray.view was not hooked, and the stubs keep the shape: a dtype
    # of another size now scales the last axis by the ratio of the sizes.
    result = run_mypy(FIXTURES / "view_itemsize.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, 2*K], numpy.dtype[numpy.floating[{nbit}._32Bit]]]"',
        15: f'"{_ND}[tuple[N, 8*K], numpy.dtype[numpy.unsignedinteger[{nbit}._8Bit]]]"',
        16: f'"{_ND}[tuple[N, Literal[2]], numpy.dtype[numpy.complex128]]"',
        17: f'"{_ND}[tuple[N, Literal[16]], numpy.dtype[numpy.floating[{nbit}._16Bit]]]"',
        18: f'"{_ND}[tuple[N, K//2], {_F64}]"',
        19: f'"{_ND}[tuple[N, Literal[3]], numpy.dtype[numpy.signedinteger[{nbit}._16Bit]]]"',
        20: f'"{_ND}[tuple[N, K], {_F64}]"',
        21: f'"{_ND}[tuple[N, K], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("view_itemsize.py") == ["(3, 8) (3, 32) (3, 2) (3, 16)", "(3, 2) (3, 3)"]


def test_quantile_of_every_axis_is_a_numpy_scalar() -> None:
    # percentile and quantile at a scalar q over every axis were a 0-d
    # array, so `total: float = np.quantile(x, 0.5)` was an [assignment]
    # error; numpy returns a scalar there, as numty's np.median does.
    result = run_mypy(FIXTURES / "quantile_scalar.py")
    assert reveals_by_line(result) == {
        14: '"numpy.float64"',
        15: '"numpy.floating[numpy._typing._nbit_base._32Bit]"',
        16: '"numpy.float64"',
        17: '"numpy.float64"',
        18: f'"{_ND}[tuple[Literal[1], Literal[1]], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[1]], {_F64}]"',
        20: f'"{_ND}[tuple[K], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("quantile_scalar.py") == ["float64 float32", "float64 (1, 1)"]


def test_eig_eigh_and_slogdet_keep_numpys_named_results() -> None:
    # eig, eigh and slogdet gave plain tuples, so `.eigenvalues`,
    # `.eigenvectors` and `.logabsdet` were [attr-defined] errors; they now
    # keep the stubs' NamedTuple as svd and qr do, and unpacking keeps the shapes.
    result = run_mypy(FIXTURES / "linalg_named_results.py")
    loose = f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"'
    assert reveals_by_line(result) == {
        13: '"Any"',
        14: loose,
        15: loose,
        17: '"numpy.float64"',
        19: f'"{_ND}[tuple[N], {_F64}]"',
        20: f'"{_ND}[tuple[N, N], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("linalg_named_results.py") == ["0.0 (3,) (3, 3)"]


def test_searchsorted_of_one_value_is_a_numpy_scalar() -> None:
    # np.searchsorted and a.searchsorted of a scalar or 0-d value were a
    # 0-d array, so `k: np.intp = np.searchsorted(v, 1.0)` was an
    # [assignment] error; numpy and its stubs return a scalar there.
    result = run_mypy(FIXTURES / "searchsorted_scalar.py")
    i64 = "numpy.signedinteger[numpy._typing._nbit_base._64Bit]"
    assert reveals_by_line(result) == {
        13: f'"{i64}"',
        14: f'"{i64}"',
        15: f'"{i64}"',
        16: f'"{_ND}[tuple[Literal[1]], numpy.dtype[{i64}]]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("searchsorted_scalar.py") == ["int64 int64", "int64 (1,)"]


def test_an_index_with_an_ellipsis_is_a_0d_array() -> None:
    # `z[...]` and `m[0, 1, ...]` were typed as numpy scalars, so taking a
    # 0-d view with `z[...]` was an [assignment] error; numpy returns a
    # 0-d array whenever the index holds an ellipsis.
    result = run_mypy(FIXTURES / "ellipsis_zero_d.py")
    zero_d = f'"{_ND}[tuple[()], {_F64}]"'
    assert reveals_by_line(result) == {
        9: zero_d,
        10: zero_d,
        11: zero_d,
        12: zero_d,
        13: '"numpy.float64"',
        14: '"numpy.float64"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("ellipsis_zero_d.py") == ["ndarray ndarray ndarray ndarray", "float64 float64"]


def test_insert_at_one_index_adds_the_values_first_axis() -> None:
    # np.insert gave the axis a fresh unknown for every index; at one
    # integer index numpy pads the values to the array's rank and inserts
    # as many entries as their first axis, so a scalar adds one.
    result = run_mypy(FIXTURES / "insert_one_index.py")
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[N, K+1], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[3], Literal[5]], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[3], Literal[7]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[5], Literal[4]], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[13]], {_F64}]"',
        20: f'"{_ND}[tuple[L+3], {_F64}]"',
        21: f'"{_ND}[tuple[Literal[3], ?U@21], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("insert_one_index.py") == ["(5, 3) (3, 5)", "(3, 7) (5, 4)", "(13,) (9,)"]


def test_a_display_of_arrays_as_values_adds_their_axes() -> None:
    # A display such as `[r, r]` was read as if every item were a scalar,
    # so np.insert inserted one row for two and np.searchsorted gave (2,)
    # for (2, 3). Each item is now read from its type: an array adds its
    # axes, as numpy builds one array from the display.
    result = run_mypy(FIXTURES / "values_display_arrays.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        9: f'"{_ND}[tuple[Literal[4], Literal[3]], {_F64}]"',
        10: f'"{_ND}[tuple[Literal[2], Literal[3]], {i64}]"',
        11: f'"{_ND}[tuple[Literal[2], Literal[3]], {i64}]"',
        12: f'"{_ND}[tuple[Literal[2]], {i64}]"',
        13: f'"{_ND}[tuple[Literal[2], Literal[1]], {i64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("values_display_arrays.py") == ["(4, 3) (2, 3) (2, 3)", "(2,) (2, 1)"]


def test_append_without_an_axis_sums_the_two_sizes() -> None:
    # np.append without an axis gave a fresh unknown for symbolic sizes
    # and left a scalar value to the stubs; numpy ravels both, and a
    # Python scalar is an array of its default dtype (float32 + 0.0 is float64).
    result = run_mypy(FIXTURES / "append_flat.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N+1], {_F64}]"',
        15: f'"{_ND}[tuple[M+N], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[13]], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[4]], numpy.dtype[numpy.floating[{nbit}._32Bit]]]"',
        19: f'"{_ND}[tuple[Literal[4]], numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("append_flat.py") == ["(6,) (7,) (13,)", "float64 float32 int64"]


def test_append_with_an_axis_reports_two_ranks() -> None:
    # np.append with an axis gave the stubs' answer for two arrays of
    # different rank, while numpy concatenates them and raises ValueError,
    # as np.concatenate reports.
    result = run_mypy(FIXTURES / "bad_append_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "append ranks differ: (2, 3), (3,)" in errors[8][0], result.stdout
    assert "append ranks differ: (2, 3), (1, 2, 3)" in errors[9][0], result.stdout
    assert _run_fixture("bad_append_rank.py") == ["ValueError", "ValueError"]


def test_einsum_of_every_label_is_a_numpy_scalar() -> None:
    # An einsum that contracts every label was left to the stubs, which
    # answer `Any`; numpy returns a scalar in the promoted dtype there.
    result = run_mypy(FIXTURES / "einsum_scalar.py")
    assert reveals_by_line(result) == {
        14: '"numpy.float64"',
        15: '"numpy.float64"',
        16: '"numpy.float64"',
        17: '"numpy.float64"',
        18: '"numpy.floating[numpy._typing._nbit_base._32Bit]"',
        19: f'"{_ND}[tuple[K], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("einsum_scalar.py") == ["float64 float64 float32"]


def test_trace_reads_written_axis1_and_axis2() -> None:
    # `np.trace` and `a.trace` with axis1/axis2 were `Any`: the result
    # drops the two axes, a scalar when nothing is left.
    result = run_mypy(FIXTURES / "trace_axes.py")
    got = reveals_by_line(result)
    for line in (13, 14):
        assert got[line].endswith(f'"{_ND}[tuple[B], {_F64}]"'), result.stdout
    assert got[15].endswith(f'"{_ND}[tuple[Literal[2]], {_F64}]"'), result.stdout
    for line in (16, 17, 18):
        assert got[line].endswith(f'"{_ND}[tuple[Literal[3]], {_F64}]"'), result.stdout
    assert "numpy.signedinteger[" in got[19] and "ndarray" not in got[19], result.stdout
    assert got[20].endswith('numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"'), result.stdout
    # A dtype is still left to the stubs.
    assert got[23].endswith('"Any"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 22], errors
    assert "cannot be the same (both 1)" in errors[21][0] and errors[21][0].endswith("[numty-axis]"), errors
    assert "out of range" in errors[22][0] and errors[22][0].endswith("[numty-axis]"), errors
    assert _run_fixture("trace_axes.py") == ["(2,) (3,) float32"]


def test_reduction_with_dtype_keeps_the_reduced_shape() -> None:
    # A `dtype=` made the reduced shape `tuple[Any, ...]`, and with
    # `keepdims=True` the stubs' input shape `(3, 4)` stood.
    result = run_mypy(FIXTURES / "reduction_dtype_shape.py")
    got = reveals_by_line(result)
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert got[13].endswith(f'"{_ND}[tuple[Literal[4]], {f32}]"'), result.stdout
    assert got[14].endswith(f'"{_ND}[tuple[Literal[3]], {f32}]"'), result.stdout
    assert got[15].endswith(f'"{_ND}[tuple[Literal[1], Literal[4]], {f32}]"'), result.stdout
    assert got[16].endswith(f'"{_ND}[tuple[Literal[1], Literal[1]], {f32}]"'), result.stdout
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert got[17].endswith(f'"{_ND}[tuple[Literal[4]], {i32}]"'), result.stdout
    assert got[18].endswith(f'"{_ND}[tuple[K], {f32}]"'), result.stdout
    assert got[19].endswith(f'"{_ND}[tuple[N], {f32}]"'), result.stdout
    assert got[20].endswith(f'"{_ND}[tuple[N], {_F64}]"'), result.stdout
    assert "unsignedinteger[numpy._typing._nbit_base._8Bit]" in got[21] and "Literal[3]" in got[21], result.stdout
    # Every axis: the stubs' numpy scalar.
    assert got[22] == '"numpy.floating[numpy._typing._nbit_base._32Bit]"', result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23] and errors[23][0].endswith("[assignment]"), errors
    assert _run_fixture("reduction_dtype_shape.py") == ["(4,) (1, 4) (1, 1) int32 uint8"]


def test_diff_joins_prepend_and_append_first() -> None:
    # `np.diff` with prepend=/append= was `ndarray[Any, Any]`.
    result = run_mypy(FIXTURES / "diff_prepend.py")
    got = reveals_by_line(result)
    for line in (13, 14):
        assert got[line].endswith(f'"{_ND}[tuple[N], {_F64}]"'), result.stdout
    assert got[15].endswith(f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"'), result.stdout
    assert got[16].endswith(f'"{_ND}[tuple[Literal[5], Literal[4]], {_F64}]"'), result.stdout
    # A Python float joins as a float64 array, so int64 and float32 become float64.
    for line in (17, 18):
        assert got[line].endswith(f'"{_ND}[tuple[Literal[5]], {_F64}]"'), result.stdout
    assert got[19].endswith('numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"'), result.stdout
    assert got[20].endswith(f'"{_ND}[tuple[M+N-1], {_F64}]"'), result.stdout
    # A prepend of another rank is numpy's error; the stubs' answer stands.
    assert got[21].endswith('"numpy.ndarray[Any, Any]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22] and errors[22][0].endswith("[assignment]"), errors
    assert _run_fixture("diff_prepend.py") == ["(3, 4) (5, 4) float64 float64 float32 (5,)"]


def test_dtype_object_of_a_sized_scalar_keeps_the_shape() -> None:
    # `dtype=k.dtype` of an int32 array, or `np.dtype(np.float32)`, is
    # `dtype[signedinteger[_32Bit]]`: the builders fell back to the
    # stubs' `tuple[int]`.
    result = run_mypy(FIXTURES / "dtype_object_arg.py")
    got = reveals_by_line(result)
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert got[8].endswith(f'"{_ND}[tuple[Literal[5]], {i32}]"'), result.stdout
    assert got[9].endswith(f'"{_ND}[tuple[Literal[3], Literal[4]], {f32}]"'), result.stdout
    for line in (10, 11):
        assert got[line].endswith(f'"{_ND}[tuple[Literal[4]], {f32}]"'), result.stdout
    assert got[12].endswith(f'"{_ND}[tuple[Literal[3]], {f32}]"'), result.stdout
    assert got[13].endswith(f'"{_ND}[tuple[Literal[3]], {i32}]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [14] and "tuple[Literal[5]]" in errors[14][0], errors
    assert _run_fixture("dtype_object_arg.py") == ["int32 float32 (4,) int32"]


def test_linspace_of_array_endpoints_puts_num_first() -> None:
    # Array or numpy-scalar endpoints were left to the stubs:
    # `ndarray[Any, Any]`, or `float64 | Any` where numpy keeps float32.
    result = run_mypy(FIXTURES / "linspace_arrays.py")
    got = reveals_by_line(result)
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    for line in (13, 15):
        assert got[line].endswith(f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}]"'), result.stdout
    assert got[14].endswith(f'"{_ND}[tuple[Literal[3], Literal[5]], {_F64}]"'), result.stdout
    assert got[16].endswith(f'"{_ND}[tuple[Literal[4], N], {f32}]"'), result.stdout
    # An integer array is float64; `axis=2` puts num last.
    assert got[17].endswith(f'"{_ND}[tuple[Literal[2], K, Literal[3]], {_F64}]"'), result.stdout
    assert got[18].endswith(f'"{_ND}[tuple[Literal[5]], {f32}]"'), result.stdout
    assert "tuple[Literal[4], N]" in got[19] and "complexfloating[numpy._typing._nbit_base._32Bit" in got[19]
    assert got[20].endswith(f'"{_ND}[tuple[Literal[5], Literal[3]], {f32}]"'), result.stdout
    assert got[21].endswith(f'"{_ND}[tuple[Literal[50], Literal[3]], {_F64}]"'), result.stdout
    assert got[22].endswith('"numpy.ndarray[Any, Any]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23] and errors[23][0].endswith("[assignment]"), errors
    assert _run_fixture("linspace_arrays.py") == ["(5, 3) (3, 5) float32 (2, 5, 3) float64 float32 complex64"]


def test_nonzero_method_is_np_nonzero() -> None:
    # `a.nonzero()` was the stubs' `tuple[int]` intp arrays, and a 0-d
    # array passed where numpy raises.
    result = run_mypy(FIXTURES / "nonzero_method.py")
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert got[13] == f'"tuple[{_ND}[tuple[?U@13], {i64}], {_ND}[tuple[?U@13b], {i64}]]"', result.stdout
    assert got[14] == f'"tuple[{_ND}[tuple[?U@14], {i64}]]"', result.stdout
    # Indexing with the result keeps its length.
    assert got[16].endswith(f'"{_ND}[tuple[?U@15], {_F64}]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17] and errors[17][0].endswith("[numty-shape]"), errors
    assert _run_fixture("nonzero_method.py") == ["(2,) int64"]


def test_polyval_reads_a_list_and_a_scalar_point() -> None:
    # A list of coefficients was `ndarray[Any, Any]`, and a scalar `x`
    # an array where numpy returns a numpy scalar.
    result = run_mypy(FIXTURES / "polyval_list.py")
    got = reveals_by_line(result)
    for line in (12, 13):
        assert got[line].endswith(f'"{_ND}[tuple[N], {_F64}]"'), result.stdout
    assert "tuple[N]" in got[14] and "signedinteger[numpy._typing._nbit_base._64Bit]" in got[14], result.stdout
    assert got[15] == '"numpy.float64"', result.stdout
    assert got[16] == '"numpy.signedinteger[numpy._typing._nbit_base._64Bit]"', result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17] and errors[17][0].endswith("[assignment]"), errors
    assert _run_fixture("polyval_list.py") == ["float64 int64 float64 int64"]


def test_mgrid_and_ogrid_count_each_slice() -> None:
    # `np.mgrid[...]` and `np.ogrid[...]` were the stubs' `tuple[Any, ...]`.
    result = run_mypy(FIXTURES / "mgrid_ogrid.py")
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert got[14].endswith(f'"{_ND}[tuple[Literal[2], Literal[3], Literal[4]], {i64}]"'), result.stdout
    # A complex step is a count of points, in float64.
    assert got[15].endswith(f'"{_ND}[tuple[Literal[5]], {_F64}]"'), result.stdout
    assert got[16].endswith(f'"{_ND}[tuple[Literal[2], Literal[3], Literal[4]], {_F64}]"'), result.stdout
    assert got[17] == (
        f'"tuple[{_ND}[tuple[Literal[3], Literal[1]], {i64}], {_ND}[tuple[Literal[1], Literal[4]], {i64}]]"'
    ), result.stdout
    assert got[18].endswith(f'"{_ND}[tuple[Literal[5]], {i64}]"'), result.stdout
    # A stop held in a size is that size.
    assert got[20].endswith(f'"{_ND}[tuple[N, K], {i64}]"'), result.stdout
    assert got[21] == f'"tuple[{_ND}[tuple[N, Literal[1]], {i64}], {_ND}[tuple[Literal[1], K], {i64}]]"'
    assert got[22].endswith(f'"{_ND}[tuple[?U@22], {i64}]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [24] and errors[24][0].endswith("[assignment]"), errors
    assert _run_fixture("mgrid_ogrid.py") == ["(2, 3, 4) float64 (2, 3, 4) [(3, 1), (1, 4)] (5,)"]


def test_logspace_and_geomspace_of_array_endpoints() -> None:
    # Array or numpy-scalar endpoints were left to the stubs, as for
    # linspace before.
    result = run_mypy(FIXTURES / "logspace_geomspace_arrays.py")
    got = reveals_by_line(result)
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert got[12].endswith(f'"{_ND}[tuple[Literal[4], N], {f32}]"'), result.stdout
    assert got[13].endswith(f'"{_ND}[tuple[Literal[4], Literal[3]], {_F64}]"'), result.stdout
    # A complex base is weak: complex64 for float32 samples.
    assert "tuple[Literal[4], N]" in got[14] and "complexfloating[numpy._typing._nbit_base._32Bit" in got[14]
    assert got[15].endswith(f'"{_ND}[tuple[Literal[4], N], {_F64}]"'), result.stdout
    assert got[16].endswith(f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"'), result.stdout
    assert got[17].endswith('"numpy.ndarray[Any, Any]"'), result.stdout
    assert got[18].endswith(f'"{_ND}[tuple[Literal[4], N], {_F64}]"'), result.stdout
    assert got[19].endswith(f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"'), result.stdout
    assert got[20].endswith(f'"{_ND}[tuple[Literal[3]], {_F64}]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and errors[21][0].endswith("[assignment]"), errors
    assert _run_fixture("logspace_geomspace_arrays.py") == ["float32 complex64 (3, 4) float64 float64"]


def test_datetime_scalar_meets_an_array_as_a_0d_array() -> None:
    # A datetime64/timedelta64 scalar with an array, and np.subtract of
    # datetime arrays, gave dtype[Any].
    result = run_mypy(FIXTURES / "datetime_scalar_ops.py")
    m8 = f'"{_ND}[tuple[N], numpy.dtype[numpy.timedelta64[Any]]]"'
    big_m8 = f'"{_ND}[tuple[N], numpy.dtype[numpy.datetime64[Any]]]"'
    i64 = f'"{_ND}[tuple[N], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"'
    assert reveals_by_line(result) == {
        13: m8,
        14: m8,
        15: m8,
        16: big_m8,
        17: big_m8,
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: i64,
        20: m8,
        21: m8,
        22: m8,
        23: big_m8,
        24: i64,
        25: big_m8,
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [26] and errors[26][0].endswith("[assignment]"), errors
    assert _run_fixture("datetime_scalar_ops.py") == ["ok"]


def test_cumsum_with_dtype_keeps_the_accumulated_shape() -> None:
    # A dtype= sent cumsum and its kin back to the stubs: tuple[int] or
    # tuple[Any, ...].
    result = run_mypy(FIXTURES / "cumsum_dtype.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[N], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {f32}]"',
        17: f'"{_ND}[tuple[K*N], {f32}]"',
        18: f'"{_ND}[tuple[K*N], {f32}]"',
        19: f'"{_ND}[tuple[N, K], {f32}]"',
        20: f'"{_ND}[tuple[N, K], {f32}]"',
        21: f'"{_ND}[tuple[N, K], {f32}]"',
        22: f'"{_ND}[tuple[N], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23] and errors[23][0].endswith("[assignment]"), errors
    assert _run_fixture("cumsum_dtype.py") == ["(4,) float32 (2, 3) float32 (6,) float64"]


def test_ufunc_outer_reads_the_dtype_from_the_ufunc_table() -> None:
    # ufunc.outer solved the shape with a bare Any dtype.
    result = run_mypy(FIXTURES / "ufunc_outer_dtype.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    i16 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._16Bit]]"
    assert reveals_by_line(result) == {
        17: f'"{_ND}[tuple[N, K], {_F64}]"',
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: f'"{_ND}[tuple[N], {i64}]"',
        20: f'"{_ND}[tuple[N, K], numpy.dtype[numpy.bool[bool]]]"',
        21: f'"{_ND}[tuple[N, N], {i16}]"',
        22: '"numpy.float64"',
        23: f'"{_ND}[tuple[N, N], {f32}]"',
        24: f'"{_ND}[tuple[N, N], {f32}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [25] and errors[25][0].endswith("[assignment]"), errors
    assert _run_fixture("ufunc_outer_dtype.py") == ["float64 float64 int64 bool int16 float64 float32 float32"]


def test_rng_integers_with_dtype_keeps_the_size() -> None:
    # A dtype= sent Generator.integers back to the stubs: tuple[Any, ...].
    result = run_mypy(FIXTURES / "rng_integers_dtype.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[3]], numpy.dtype[numpy.signedinteger[{nbit}._32Bit]]]"',
        15: f'"{_ND}[tuple[Literal[3]], numpy.dtype[numpy.unsignedinteger[{nbit}._8Bit]]]"',
        16: f'"{_ND}[tuple[N, K], numpy.dtype[numpy.signedinteger[{nbit}._16Bit]]]"',
        17: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.bool[bool]]]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]]"',
        19: f'"{_ND}[tuple[Literal[4]], numpy.dtype[numpy.signedinteger[{nbit}._8Bit]]]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and errors[20][0].endswith("[assignment]"), errors
    assert _run_fixture("rng_integers_dtype.py") == ["(3,) int32 bool int64 (4,) int8"]


def test_indices_sparse_gives_one_grid_per_axis() -> None:
    # sparse=True kept the stubs' answer: tuple[int, int] shapes, or Any
    # for a shape read from an array.
    result = run_mypy(FIXTURES / "indices_sparse.py")
    nbit = "numpy._typing._nbit_base"
    intp = f"numpy.dtype[numpy.signedinteger[{nbit}._32Bit | {nbit}._64Bit]]"
    f32 = f"numpy.dtype[numpy.floating[{nbit}._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, Literal[1]], {intp}]"',
        15: f'"{_ND}[tuple[Literal[1], K], {intp}]"',
        16: f'"{_ND}[tuple[N, K], {intp}]"',
        17: f'"{_ND}[tuple[Literal[1], Literal[1], Literal[4]], {intp}]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[1]], {f32}]"',
        19: f'"tuple[{_ND}[tuple[Literal[5]], {intp}]]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and errors[20][0].endswith("[assignment]"), errors
    assert _run_fixture("indices_sparse.py") == ["(2, 1) (1, 3) (2, 3) (1, 1, 4) (2, 1) float32 (5,)"]


def test_fromiter_and_frombuffer_read_count() -> None:
    # count= was not read: the stubs' tuple[int] whatever it said.
    result = run_mypy(FIXTURES / "fromiter_count.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        13: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[{nbit}._32Bit]]]"',
        14: f'"{_ND}[tuple[int], numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]]"',
        15: f'"{_ND}[tuple[Literal[4]], numpy.dtype[numpy.unsignedinteger[{nbit}._8Bit]]]"',
        16: f'"{_ND}[tuple[Literal[2]], numpy.dtype[numpy.unsignedinteger[{nbit}._16Bit]]]"',
        17: f'"{_ND}[tuple[int], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [18] and errors[18][0].endswith("[assignment]"), errors
    assert _run_fixture("fromiter_count.py") == ["(3,) (4,) float32 (4,) (2,) uint16"]


def test_dtype_strings_read_type_codes() -> None:
    # Only dtype names were read: "f4", "<i8", "float" gave dtype[Any].
    result = run_mypy(FIXTURES / "dtype_string_codes.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[{nbit}._32Bit]]]"',
        13: f'"{_ND}[tuple[N], numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]]"',
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.unsignedinteger[{nbit}._8Bit]]]"',
        16: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.complex128]]"',
        17: f'"{_ND}[tuple[Literal[2]], numpy.dtype[numpy.bool[bool]]]"',
        18: f'"{_ND}[tuple[Literal[3]], numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]]"',
        19: f'"{_ND}[tuple[Literal[4]], numpy.dtype[numpy.signedinteger[{nbit}._32Bit]]]"',
        20: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[{nbit}._16Bit]]]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and errors[21][0].endswith("[assignment]"), errors
    assert _run_fixture("dtype_string_codes.py") == [
        "float32 int64 float64 uint8 complex128 bool int64 int32 float16"
    ]


def test_reduction_over_every_axis_reads_a_dtype_string() -> None:
    # A string dtype= on a reduction to a scalar gave Any.
    result = run_mypy(FIXTURES / "reduction_dtype_string.py")
    nbit = "numpy._typing._nbit_base"
    assert reveals_by_line(result) == {
        14: f'"numpy.floating[{nbit}._32Bit]"',
        15: f'"numpy.floating[{nbit}._32Bit]"',
        16: '"numpy.float64"',
        17: f'"numpy.signedinteger[{nbit}._32Bit]"',
        18: f'"numpy.floating[{nbit}._16Bit]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and errors[19][0].endswith("[assignment]"), errors
    assert _run_fixture("reduction_dtype_string.py") == ["float32 float32 float64 int32 float16"]


def test_view_reads_a_dtype_string() -> None:
    # view took the stubs' dtype, which is dtype[Any] for a string.
    result = run_mypy(FIXTURES / "view_dtype_string.py")
    nbit = "numpy._typing._nbit_base"
    i64 = f"numpy.dtype[numpy.signedinteger[{nbit}._64Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[N], {i64}]"',
        16: f'"{_ND}[tuple[N, K//2], {_F64}]"',
        17: f'"{_ND}[tuple[N, 4*K], numpy.dtype[numpy.unsignedinteger[{nbit}._8Bit]]]"',
        18: f'"{_ND}[tuple[()], {i64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and errors[19][0].endswith("[assignment]"), errors
    assert _run_fixture("view_dtype_string.py") == ["int64 (2, 2) (2, 16) () int64"]


def test_legacy_rand_reads_a_starred_shape() -> None:
    # rand(*x.shape) kept the stubs' answer, and rand(2, *x.shape) dropped
    # the starred sizes: (2,).
    result = run_mypy(FIXTURES / "rand_star_shape.py")
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N, K], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[2], N, K], {_F64}]"',
        15: f'"{_ND}[tuple[K], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
        17: f'"{_ND}[tuple[N, K], {_F64}]"',
        18: f'"{_ND}[tuple[Any, ...], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20] and errors[20][0].endswith("[assignment]"), errors
    assert "tuple[Literal[2], N, K]" in errors[20][0], errors
    assert _run_fixture("rand_star_shape.py") == ["(2, 3) (2, 2, 3) (3,)"]


def test_ufunc_reduce_of_a_list_of_arrays_stacks_them() -> None:
    # A list display operand kept the stubs' Any.
    result = run_mypy(FIXTURES / "ufunc_reduce_list.py")
    bool_ = "numpy.dtype[numpy.bool[bool]]"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N], {bool_}]"',
        13: f'"{_ND}[tuple[N], {bool_}]"',
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2], N], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17] and errors[17][0].endswith("[assignment]"), errors
    assert _run_fixture("ufunc_reduce_list.py") == ["(4,) bool (4,) (2, 4) (2,)"]


def test_reduction_of_a_list_of_arrays_stacks_them() -> None:
    # np.mean([a, b], axis=0) and the other reductions kept the stubs'
    # tuple[Any, ...]: a list display operand was not read.
    result = run_mypy(FIXTURES / "reduction_list_operand.py")
    bool_ = "numpy.dtype[numpy.bool[bool]]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N], {_F64}]"',
        13: f'"{_ND}[tuple[N], {_F64}]"',
        14: f'"{_ND}[tuple[N], {bool_}]"',
        15: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        16: f'"{_ND}[tuple[N], {i64}]"',
        17: f'"{_ND}[tuple[N], {intp}]"',
        18: f'"{_ND}[tuple[Literal[2], N], {_F64}]"',
        19: f'"{_ND}[tuple[N], {_F64}]"',
        20: f'"{_ND}[tuple[N], {_F64}]"',
        21: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22] and errors[22][0].endswith("[assignment]"), errors
    assert _run_fixture("reduction_list_operand.py") == ["(4,) float64 bool (2,) int64 (4,) (2, 4) (4,) float64 (2,)"]


def test_reshape_of_an_untracked_operand_has_no_negative_size() -> None:
    # np.reshape(values, (-1, 3)) of a list kept the stubs' Literal[-1]
    # size, which a later reshape read as a total of -6 and refused.
    result = run_mypy(FIXTURES / "reshape_list_minus_one.py")
    any_ = "numpy.dtype[Any]"
    assert reveals_by_line(result) == {
        7: f'"{_ND}[tuple[int, Literal[3]], {any_}]"',
        8: f'"{_ND}[tuple[Literal[2], int], {any_}]"',
        9: f'"{_ND}[tuple[int, Any], {any_}]"',
        10: f'"{_ND}[tuple[Literal[2], Literal[3]], {any_}]"',
        12: f'"{_ND}[tuple[Literal[2], int], {any_}]"',
        14: f'"{_ND}[tuple[int, Literal[6]], {any_}]"',
        15: f'"{_ND}[tuple[int, Literal[4]], {any_}]"',
        16: f'"{_ND}[tuple[int], {any_}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("reshape_list_minus_one.py") == ["(4, 3) (2, 2) (4, 3) (2, 3) (2, 6) (12, 6) (18, 4) (72,)"]


def test_cov_with_y_adds_its_variables() -> None:
    # np.cov(v, w) kept the stubs' (int, int): y= was not read.
    result = run_mypy(FIXTURES / "cov_y.py")
    two = "tuple[Literal[2], Literal[2]]"
    assert reveals_by_line(result) == {
        18: f'"{_ND}[{two}, {_F64}]"',
        19: f'"{_ND}[{two}, {_F64}]"',
        20: f'"{_ND}[tuple[K+1, K+1], {_F64}]"',
        21: f'"{_ND}[tuple[2*K, 2*K], {_F64}]"',
        22: f'"{_ND}[{two}, numpy.dtype[numpy.complex128]]"',
        23: f'"{_ND}[{two}, {_F64}]"',
        24: f'"{_ND}[tuple[Literal[4], Literal[4]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [25] and "2 vs 3" in errors[25][0], errors
    assert _run_fixture("cov_y.py") == ["(2, 2) (2, 2) (4, 4) (6, 6) complex128 (2, 2) (4, 4)"]


def test_as_strided_has_the_shape_it_is_given() -> None:
    # as_strided kept the stubs' tuple[Any, ...] although its shape= is
    # the view's shape.
    result = run_mypy(FIXTURES / "as_strided_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N-2, Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[3], Literal[2]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[4], Literal[2]], {_F64}]"',
        17: f'"{_ND}[tuple[N, K], {f32}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [18] and "3 vs 2" in errors[18][0], errors
    assert _run_fixture("as_strided_shape.py") == ["(4, 3) (3, 2) (4, 2) (2, 3) float32"]


def test_transpose_of_a_list_display_stacks_it_first() -> None:
    # np.transpose([xs, ys]) kept the stubs' tuple[Any, ...]; a list
    # held in a variable was already read (issue 421).
    result = run_mypy(FIXTURES / "transpose_list_display.py")
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N, Literal[2]], {_F64}]"',
        14: f'"{_ND}[tuple[N, Literal[2]], {_F64}]"',
        15: f'"{_ND}[tuple[N, Literal[2], K], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[2], Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17] and errors[17][0].endswith("[assignment]"), errors
    assert _run_fixture("transpose_list_display.py") == ["(4, 2) float64 (4, 2, 3) (2, 2)"]


def test_polyfit_with_cov_gives_the_coefficients_and_their_covariance() -> None:
    # np.polyfit(..., cov=True) kept the stubs' pair of tuple[Any, ...].
    result = run_mypy(FIXTURES / "polyfit_cov.py")

    def pair(p: str, v: str) -> str:
        return f'"tuple[{_ND}[tuple[{p}], {_F64}], {_ND}[tuple[{v}], {_F64}]]"'

    assert reveals_by_line(result) == {
        13: pair("Literal[3]", "Literal[3], Literal[3]"),
        14: pair("Literal[3], K", "Literal[3], Literal[3], K"),
        15: pair("Literal[2]", "Literal[2], Literal[2]"),
        17: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [18] and "2 vs 3" in errors[18][0], errors
    assert _run_fixture("polyfit_cov.py") == ["(3,) (3, 3) (3, 4) (3, 3, 4) (2,) (2, 2)"]


def test_arange_with_a_float_literal_is_float64_of_numpys_length() -> None:
    # The stubs give float64 | Any for a float arange, which np.sin and
    # np.sum then turn into Any; the length was `int`.
    result = run_mypy(FIXTURES / "arange_float.py")
    assert reveals_by_line(result) == {
        8: f'"{_ND}[tuple[Literal[100]], {_F64}]"',
        9: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        10: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        11: f'"{_ND}[tuple[Literal[6]], {_F64}]"',
        12: f'"{_ND}[tuple[int], {_F64}]"',
        13: f'"{_ND}[tuple[int], numpy.dtype[numpy.float64 | Any]]"',
        14: f'"{_ND}[tuple[Literal[100]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16], errors
    assert "arange step is zero" in errors[15][0] and "100 vs 99" in errors[16][0], errors
    assert _run_fixture("arange_float.py") == ["(100,) float64 (4,) (4,) (6,) float64 float64"]


def test_ediff1d_pads_add_their_flattened_lengths() -> None:
    # to_begin= and to_end= kept the stubs' `(int,)`. numpy flattens each
    # (a scalar is one entry) and raises when its dtype does not cast to
    # ary's under same_kind, so those calls keep the stubs' answer.
    result = run_mypy(FIXTURES / "ediff1d_pad.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    u8 = "numpy.dtype[numpy.unsignedinteger[numpy._typing._nbit_base._8Bit]]"
    assert reveals_by_line(result) == {
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: f'"{_ND}[tuple[N+2], {_F64}]"',
        20: f'"{_ND}[tuple[K+N-1], {_F64}]"',
        21: f'"{_ND}[tuple[Literal[10]], {_F64}]"',
        22: f'"{_ND}[tuple[N], {i64}]"',
        23: f'"{_ND}[tuple[N], {u8}]"',
        24: f'"{_ND}[tuple[int], {u8}]"',
        25: f'"{_ND}[tuple[int], {i64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [26] and "5 vs 4" in errors[26][0], errors
    assert _run_fixture("ediff1d_pad.py") == ["(5,) (7,) (7,) (10,) int64 uint8", "TypeError", "TypeError"]


def test_r_and_c_read_a_slice_as_its_range() -> None:
    # A slice item made np.r_ and np.c_ `Any`. numpy makes an arange of
    # it, or a linspace for a complex step; a complex start bails.
    result = run_mypy(FIXTURES / "r_slice.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N+3], {_F64}]"',
        13: f'"{_ND}[tuple[Literal[3]], {i64}]"',
        14: f'"{_ND}[tuple[Literal[5]], {i64}]"',
        15: f'"{_ND}[tuple[Literal[5]], {i64}]"',
        16: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        17: f'"{_ND}[tuple[N+5], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[1]], {_F64}]"',
        19: f'"{_ND}[tuple[N], {i64}]"',
        20: f'"{_ND}[tuple[?U@20], {i64}]"',
        21: f'"{_ND}[tuple[Literal[3], Literal[2]], {_F64}]"',
        22: '"Any"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23] and "N+3 vs N" in errors[23][0], errors
    assert _run_fixture("r_slice.py") == ["(7,) int64 (5,) (5,) float64 (9,) (1,) (4,) (3, 2) complex128"]


def test_r_and_c_read_a_python_number_as_weak() -> None:
    # A Python number was promoted as an int64 or float64 array, so
    # `np.r_[0.0, x]` of a float32 `x` was refused at a float32 return.
    result = run_mypy(FIXTURES / "r_weak_numbers.py")
    base = "numpy._typing._nbit_base"
    f32 = f"numpy.dtype[numpy.floating[{base}._32Bit]]"
    i64 = f"numpy.dtype[numpy.signedinteger[{base}._64Bit]]"
    assert reveals_by_line(result) == {
        21: f'"{_ND}[tuple[N+1], {f32}]"',
        22: f'"{_ND}[tuple[N+4], {f32}]"',
        23: f'"{_ND}[tuple[N+2], numpy.dtype[numpy.signedinteger[{base}._32Bit]]]"',
        24: f'"{_ND}[tuple[N+1], numpy.dtype[numpy.signedinteger[{base}._8Bit]]]"',
        25: f'"{_ND}[tuple[N+2], numpy.dtype[numpy.unsignedinteger[{base}._8Bit]]]"',
        26: f'"{_ND}[tuple[Literal[1], Literal[2]], {f32}]"',
        31: f'"{_ND}[tuple[N+1], {_F64}]"',
        32: f'"{_ND}[tuple[N+1], {_F64}]"',
        33: f'"{_ND}[tuple[N+3], {i64}]"',
        34: '"Any"',
        35: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        36: f'"{_ND}[tuple[N+1], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [40] and "[return-value]" in errors[40][0], errors
    assert _run_fixture("r_weak_numbers.py") == [
        "float32 int32 float32 float32", "int32 int8 uint8 float32", "float64 float64 int64 float64",
        "float64 float64 float64",
    ]


def test_polynomial_series_evaluators_give_coefficient_columns_then_x() -> None:
    # numpy.polynomial's *val functions kept the stubs' `tuple[Any, ...]`.
    # numpy evaluates every column of c at every point of x.
    result = run_mypy(FIXTURES / "series_val.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        20: f'"{_ND}[tuple[N], {_F64}]"',
        21: f'"{_ND}[tuple[K, N], {_F64}]"',
        22: f'"{_ND}[tuple[K, N], {_F64}]"',
        23: f'"{_ND}[tuple[N], {_F64}]"',
        24: f'"{_ND}[tuple[N], {f32}]"',
        25: f'"{_ND}[tuple[N], numpy.dtype[numpy.complex128]]"',
        26: '"numpy.float64"',
        27: f'"{_ND}[tuple[Any, ...], numpy.dtype[numpy.floating[Any]]]"',
        28: '"numpy.floating[Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [29] and "5 vs 2" in errors[29][0], errors
    assert _run_fixture("series_val.py") == [
        "(4,) float64 (2, 4) float64 (2, 4) float64 (4,) float64 (4,) float32 (4,) complex128 float64"
    ]


def test_copyto_source_has_to_broadcast_to_the_destination() -> None:
    # np.copyto was not checked: a source that numpy cannot broadcast to
    # the destination raises, and mypy was silent.
    result = run_mypy(FIXTURES / "copyto_shape.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 22, 23, 24], errors
    assert "(3,) into target of shape (3, 4)" in errors[21][0], errors
    assert "(K, N) into target of shape (N,)" in errors[22][0], errors
    assert "(N-1,) into target of shape (K, N)" in errors[23][0], errors
    assert "(N, 1) into target of shape (N,)" in errors[24][0], errors
    assert _run_fixture("copyto_shape.py") == ["ValueError ValueError ValueError ValueError"]


def test_compress_reads_a_python_list_of_bools() -> None:
    # A list condition kept the stubs' `tuple[Any, ...]`. A display of
    # literals keeps its count of True; a True past a literal axis raises
    # in numpy, so that call keeps the stubs' answer and is an error.
    result = run_mypy(FIXTURES / "compress_list.py")
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[3], Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[1], N], {_F64}]"',
        17: f'"{_ND}[tuple[K, ?U@17], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        19: f'"{_ND}[tuple[Any, ...], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20] and "4 vs 3" in errors[20][0], errors
    assert len(errors[19]) == 1 and "keeps index 3, out of range for axis 0 with size 3" in errors[19][0], errors
    assert _run_fixture("compress_list.py") == ["(2, 4) (3, 3) (2,) (1, 5) (2, 4)"]


def test_a_list_of_bools_indexes_as_a_mask() -> None:
    # A list of bools as an index was `tuple[Any, ...]`. numpy reads it as
    # a 1-D mask: a literal display keeps its count of True, and one of
    # the wrong length raises.
    result = run_mypy(FIXTURES / "bool_list_index.py")
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[3], Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[0], Literal[4]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[1], N], {_F64}]"',
        18: f'"{_ND}[tuple[?U@18, N], {_F64}]"',
        19: f'"{_ND}[tuple[?U@18, N], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20, 21], errors
    assert "size of axis is 3 but size of corresponding boolean axis is 2" in errors[20][0], errors
    assert "(3, 4) into target of shape (2, 4)" in errors[21][0], errors
    assert _run_fixture("bool_list_index.py") == ["(2, 4) (3, 3) (0, 4) (2,) (1, 5)", "IndexError ValueError"]


def test_a_display_operand_is_the_array_numpy_makes() -> None:
    # A list or tuple display operand gave `tuple[Any, ...]` (or `Any`).
    # A display that does not broadcast is reported for a ufunc call; an
    # operator keeps the stubs' answer, as mypy's reflected fallback to
    # the list's own method would drop the report.
    result = run_mypy(FIXTURES / "list_operands.py")
    pair = f"tuple[K, Literal[2]], {_F64}"
    assert reveals_by_line(result) == {
        18: f'"{_ND}[{pair}]"',
        19: f'"{_ND}[{pair}]"',
        20: f'"{_ND}[tuple[K, Literal[2]], numpy.dtype[numpy.bool[bool]]]"',
        21: f'"{_ND}[{pair}]"',
        22: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
        23: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        24: f'"{_ND}[{pair}]"',
        25: f'"{_ND}[tuple[Any, ...], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [26] and "2 vs 3" in errors[26][0], errors
    assert _run_fixture("list_operands.py") == ["(4, 2) (4, 2) bool (4, 2) (2, 3) (2,) float64"]


def test_function_operands_written_as_displays() -> None:
    # np.cross, np.dot, np.where & co with a display operand kept the
    # stubs' answer. A mismatch is reported where mypy adds nothing of its
    # own; np.dot keeps the stubs' answer for one.
    result = run_mypy(FIXTURES / "display_function_operands.py")
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[K, Literal[3]], {_F64}]"',
        13: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        14: f'"{_ND}[tuple[K, Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[6], Literal[6]], {_F64}]"',
        17: f'"{_ND}[tuple[K], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        19: f'"{_ND}[tuple[K, Literal[3]], numpy.dtype[numpy.bool[bool]]]"',
        20: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21] and "3 vs 2" in errors[21][0], errors
    assert _run_fixture("display_function_operands.py") == ["(4, 3) (3,) (4, 3) (2, 3) (6, 6) (4,) (3,) bool"]


def test_more_function_operands_written_as_displays() -> None:
    # np.convolve, np.append, np.einsum and np.tensordot with a display
    # operand kept the stubs' answer. np.append and np.tensordot report a
    # mismatch; np.einsum keeps the stubs' answer for one.
    result = run_mypy(FIXTURES / "display_operands_more.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N+2], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[2]], {i64}]"',
        15: f'"{_ND}[tuple[N+2], {_F64}]"',
        16: f'"{_ND}[tuple[K+1, Literal[3]], {_F64}]"',
        17: f'"{_ND}[tuple[K], {_F64}]"',
        18: f'"{_ND}[tuple[K], {_F64}]"',
        19: '"Any"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [20, 21], errors
    assert all("3 vs 2" in errors[line][0] for line in (20, 21)), errors
    assert _run_fixture("display_operands_more.py") == ["(7,) (2,) (7,) (5, 3) (4,) (4,)"]


def test_interp_and_digitize_read_list_displays() -> None:
    # np.interp and np.digitize with a list or tuple display kept the
    # stubs' unsized answers, and an `xp` and `fp` of different lengths
    # written as displays went unreported.
    result = run_mypy(FIXTURES / "interp_display.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        13: f'"{_ND}[tuple[N], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[3]], {i64}]"',
        15: f'"{_ND}[tuple[Literal[2], Literal[1]], {i64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [16, 17], errors
    assert all("(shapes (3,) vs (2,))" in errors[line][0] for line in (16, 17)), errors
    assert _run_fixture("interp_display.py") == ["(2,) (4,) (3,) (2, 1)"]


def test_piecewise_has_the_shape_and_dtype_of_x() -> None:
    # np.piecewise was `Any` for numty arrays. numpy fills zeros_like(x),
    # so the answer is x's shape and dtype whatever the functions return.
    result = run_mypy(FIXTURES / "piecewise_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, K], {_F64}]"',
        15: f'"{_ND}[tuple[N], {f32}]"',
        16: f'"{_ND}[tuple[N, K], {i32}]"',
        17: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("piecewise_shape.py") == ["(2, 3) int32"]


def test_piecewise_reports_a_count_of_functions_numpy_refuses() -> None:
    # np.piecewise with k conditions needs k functions, or k + 1 with the
    # last for "otherwise"; another count of a funclist display passed,
    # while numpy raises ValueError. A display of arrays counts its items,
    # one array of rank 1 is one condition and one of rank 2 counts its
    # first axis, as numpy reads them.
    result = run_mypy(FIXTURES / "bad_piecewise_funclist.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    one = "piecewise with 1 condition(s) needs 1 or 2 functions"
    two = "piecewise with 2 condition(s) needs 2 or 3 functions"
    assert f"{one}, got 3" in errors[9][0], result.stdout
    assert f"{two}, got 1" in errors[10][0], result.stdout
    assert f"{one}, got 3" in errors[11][0], result.stdout
    assert f"{two}, got 4" in errors[12][0], result.stdout
    assert _run_fixture("bad_piecewise_funclist.py") == ["ValueError"] * 4


def test_putmask_and_place_report_a_mask_of_another_size() -> None:
    # np.putmask and np.place were not hooked: a mask whose size is not the
    # array's, a scalar mask included, passed, while numpy raises
    # ValueError ("mask and data must be the same size"). Any shape of the
    # same size is accepted.
    result = run_mypy(FIXTURES / "bad_mask_size.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "putmask mask of shape (3,) has size 3, not the array's 6 (shape (2, 3))" in errors[8][0], result.stdout
    assert "putmask mask of shape () has size 1, not the array's 6 (shape (2, 3))" in errors[9][0], result.stdout
    assert "place mask of shape (1, 3) has size 3, not the array's 6 (shape (2, 3))" in errors[10][0], result.stdout
    assert _run_fixture("bad_mask_size.py") == ["ValueError"] * 3


def test_extract_is_one_d_with_the_count_of_its_mask() -> None:
    # np.extract was `Any` for numty arrays: 1-D in arr's dtype. A boolean
    # mask variable gives the count `x[keep]` has (issue #288), so the two
    # subtract cleanly; any other condition gives a fresh unknown.
    result = run_mypy(FIXTURES / "extract_shape.py")
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    i32 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[?U@15], {_F64}]"',
        16: f'"{_ND}[tuple[?U@15], {_F64}]"',
        17: f'"{_ND}[tuple[?U@17], {_F64}]"',
        18: f'"{_ND}[tuple[?U@18], {f32}]"',
        19: f'"{_ND}[tuple[?U@19], {i32}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("extract_shape.py") == ["(3,) float64"]


def test_issue58_copy_repeat_isclose_ok() -> None:
    result = run_mypy(FIXTURES / "issue58_copy_repeat_isclose_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[7] == (
        '"numpy.ndarray[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[9] == (
        '"numpy.ndarray[tuple[Literal[4], Literal[3]], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[10] == (
        '"numpy.ndarray[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.bool[bool]]]"'
    ), result.stdout


def test_repeat_method_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_repeat_method_axis.py"),
        "repeat axis 5 is out of range for 2 dimensions",
    )


def test_isclose_broadcast_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_isclose_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0",
        "3 vs 5",
        "(2, 3)",
        "(5,)",
    )


def test_issue58_fft_keepshape_ok() -> None:
    result = run_mypy(FIXTURES / "issue58_fft_keepshape_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[7] == (
        '"numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.complex128]]"'
    ), result.stdout
    assert notes[10] == (
        '"numpy.ndarray[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.float64]]"'
    ), result.stdout


def test_fft2_broadcast_mismatch() -> None:
    # Issue #148: single targeted error, no operator duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_fft2_broadcast.py"),
        "broadcast shapes disagree at trailing axis 0",
        "4 vs 5",
        "(3, 4)",
        "(3, 5)",
    )


def test_tensordot_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_tensordot_size.py"),
        "tensordot contracted dimensions disagree: 3 vs 4",
    )


def test_tensordot_later_pair_mismatch() -> None:
    # The hook stopped at the first pair it could not decide (`N` against
    # 3), so 2 against 3 in the next pair was not reported. Found by the
    # differential oracle (seeds 126 to 225).
    result = run_mypy(FIXTURES / "bad_tensordot_later_pair.py")
    message = "tensordot contracted dimensions disagree: 2 vs 3  [numty-shape]"
    assert _messages_by_line(result) == {11: [message], 12: [message]}, result.stdout
    assert reveals_by_line(result) == {
        13: '"numpy.ndarray[tuple[Literal[2], Literal[5]], numpy.dtype[numpy.float64]]"',
        14: '"numpy.ndarray[Any, Any]"',
    }, result.stdout


def test_angle_of_integer_and_bool_arrays() -> None:
    # np.angle of an integer or bool array kept the stubs' float64 (or
    # Any): numpy computes arctan2(0, z), where int8 gives float16, int16
    # float32 and bool, meeting the weak 0 as int64, float64.
    result = run_mypy(FIXTURES / "angle_dtypes.py")
    f16 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._16Bit]]"
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        19: f'"{_ND}[tuple[N], {f16}]"',
        20: f'"{_ND}[tuple[N], {f16}]"',
        21: f'"{_ND}[tuple[N], {_F64}]"',
        22: f'"{_ND}[tuple[N, Literal[3]], {f32}]"',
        23: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        24: f'"{_ND}[tuple[N], {f32}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("angle_dtypes.py") == ["float16 float16 float64 float32 float64 float32"]


def test_complex64_dtype_is_read_by_its_width() -> None:
    # np.complex64 is complexfloating[_32Bit, _32Bit], one width tag per
    # part, and the dtype reader took one tag only: a builder given
    # dtype=np.complex64 kept the stubs' `tuple[int]`, np.asarray was
    # ndarray[Any, Any] and a complex64 scalar operand was dtype[Any].
    result = run_mypy(FIXTURES / "complex64_dtype.py")
    c64 = "numpy.dtype[numpy.complexfloating[numpy._typing._nbit_base._32Bit, numpy._typing._nbit_base._32Bit]]"
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        9: f'"{_ND}[tuple[Literal[3]], {c64}]"',
        10: f'"{_ND}[tuple[Literal[3], Literal[2]], {c64}]"',
        11: f'"{_ND}[tuple[Literal[4]], {c64}]"',
        12: f'"{_ND}[tuple[Literal[3]], {c64}]"',
        13: f'"{_ND}[tuple[Literal[3]], {c64}]"',
        14: f'"{_ND}[tuple[Literal[3]], {f32}]"',
    }, result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("complex64_dtype.py") == ["(3,) (3, 2) (4,) complex64 complex64 float32"]


def test_choice_reports_a_population_numpy_refuses() -> None:
    # More samples than the population with replace=False, an int `a`
    # below 1 and an empty `a` with samples taken kept the answer without
    # a report; numpy raises ValueError for each, Generator and
    # RandomState alike.
    result = run_mypy(FIXTURES / "bad_choice_population.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == list(range(10, 18)), result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    for line, (samples, population) in zip(range(10, 15), [(5, 3), (4, 3), (4, 3), (4, 3), (5, 3)]):
        expected = f"choice cannot take {samples} samples from a population of {population} without replacement"
        assert expected in errors[line][0], result.stdout
    assert "choice needs a positive a unless no samples are taken, got 0  [numty-shape]" in errors[15][0], result.stdout
    empty = "choice needs a nonempty a unless no samples are taken"
    assert f"{empty}, got shape (2, 0) along axis 1" in errors[16][0], result.stdout
    assert f"{empty}, got an empty display" in errors[17][0], result.stdout
    assert _run_fixture("bad_choice_population.py") == ["ValueError"] * 8 + ["(3,) (0,) (2, 0)"]


def test_shuffle_reports_a_0d_array_and_an_axis_out_of_range() -> None:
    # shuffle was not hooked: numpy calls len(x), so a 0-d array raises
    # TypeError, and Generator.shuffle raises AxisError for an axis out
    # of range. Both passed.
    result = run_mypy(FIXTURES / "bad_shuffle.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    for line in (10, 11, 12):
        assert "shuffle requires at least 1 dimension, got shape ()  [numty-shape]" in errors[line][0], result.stdout
    assert "shuffle axis 2 is out of range for 2 dimensions (shape (2, 3))  [numty-axis]" in errors[13][0], (
        result.stdout
    )
    assert _run_fixture("bad_shuffle.py") == ["TypeError"] * 3 + ["AxisError"]


def test_rng_permuted_keeps_the_shape_and_dtype() -> None:
    # rng.permuted was ndarray[Any, Any] for numty arrays: it shuffles
    # along an axis (or all of them) and keeps x's shape and dtype. A 0-d
    # x and an axis out of range raise in numpy.
    result = run_mypy(FIXTURES / "rng_permuted.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[N, K], {_F64}]"',
        16: f'"{_ND}[tuple[N, K], {_F64}]"',
        17: f'"{_ND}[tuple[N], {i64}]"',
        18: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20], errors
    assert "permuted axis 2 is out of range" in errors[19][0], errors
    assert "permuted requires at least 1 dimension, got shape ()" in errors[20][0], errors
    assert _run_fixture("rng_permuted.py") == ["(4, 5) int64 (2, 3)"]


def test_set_operations_read_list_displays() -> None:
    # np.setdiff1d, np.union1d, np.intersect1d, np.setxor1d and np.unique
    # with a list or tuple display kept the stubs' `(int,)` in dtype[Any];
    # the display is the array numpy makes of it.
    result = run_mypy(FIXTURES / "setops_display.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    got = reveals_by_line(result)
    expected = {13: _F64, 14: i64, 15: i64, 16: _F64, 17: i64}
    for line, dtype in expected.items():
        assert got[line] == f'"{_ND}[tuple[?U@{line}], {dtype}]"', result.stdout
    assert got[18] == f'"{_ND}[tuple[?U@18, Literal[2]], {_F64}]"', result.stdout
    assert result.returncode == 0, result.stdout
    assert _run_fixture("setops_display.py") == ["float64 int64 int64 float64 int64 (2, 2)"]


def test_clip_average_meshgrid_polyfit_read_list_displays() -> None:
    # np.clip, np.average, np.meshgrid and np.polyfit with a list display
    # kept the stubs' answer (Any for np.clip, ndarray[Any, Any] for a
    # weighted np.average). The display is the array numpy makes of it,
    # and a bound or weights that does not fit is reported.
    result = run_mypy(FIXTURES / "display_function_operands_3.py")
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[3]], {i64}]"',
        15: f'"{_ND}[tuple[N], {_F64}]"',
        16: '"numpy.float64"',
        17: f'"{_ND}[tuple[Literal[3], Literal[2]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20], errors
    assert "3 vs 2" in errors[19][0] and "weights length 2" in errors[20][0], errors
    assert _run_fixture("display_function_operands_3.py") == ["(4, 3) int64 (4,) float64 (3, 2) (2,)"]


def test_dot_and_clip_methods_read_list_displays() -> None:
    # m.dot and a.clip with a list display argument kept the stubs'
    # answer (Any for dot); the display is the array numpy makes of it.
    result = run_mypy(FIXTURES / "display_method_operands.py")
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        14: f'"{_ND}[tuple[N], {_F64}]"',
        15: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        16: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17, 18], errors
    assert all("3 vs 2" in errors[line][0] for line in (17, 18)), errors
    assert _run_fixture("display_method_operands.py") == ["(3,) (4,) (4, 3) (4, 3)"]


def test_clip_method_reads_each_bound_once() -> None:
    # a.clip(lo, hi) read each bound twice, positionally and again by its
    # formal name, so the message listed it twice; a None bound, no
    # clipping on that side, made the hook give up.
    result = run_mypy(FIXTURES / "clip_method_bounds.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 14, 15], errors
    assert "(shapes (N, 3) vs (2,))" in errors[13][0], errors
    assert "(shapes (N, 3), (2,), ())" in errors[14][0], errors
    assert "(shapes (N, 3) vs (2,))" in errors[15][0], errors
    assert reveals_by_line(result) == {16: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"'}, result.stdout
    assert _run_fixture("clip_method_bounds.py") == ["3 (4, 3)"]


def test_polyfit_reports_the_inputs_numpy_refuses() -> None:
    # np.polyfit kept the stubs' answer, with no report, for an x that
    # is not 1-D or is empty, a y above 2-D, and an x and y of different
    # lengths: numpy raises TypeError for each. Two different names are
    # the names report, as for np.interp.
    result = run_mypy(FIXTURES / "bad_polyfit_inputs.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16, 17, 18, 19], errors
    assert "polyfit x and y must have the same length (shapes (3,) vs (2,))" in errors[15][0], errors
    assert "polyfit expects a 1-D x, got shape (N, 3)" in errors[16][0], errors
    assert "polyfit expects a 1-D or 2-D y, got shape (N, 2, 2)" in errors[17][0], errors
    assert "polyfit expects a non-empty x, got shape (0,)" in errors[18][0], errors
    assert "[numty-names]" in errors[19][0], errors
    assert reveals_by_line(result) == {14: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"'}, result.stdout
    assert _run_fixture("bad_polyfit_inputs.py") == ["4 (2, 3)"]


def test_polyfit_reports_a_negative_deg_and_reports_alone_with_cov_or_full() -> None:
    # A literal deg below 0 kept the stubs' answer without a report; numpy
    # raises "expected deg >= 0". With cov= or full=, a report failed each
    # of the stubs' overloads, so mypy's "No overload variant" came in its
    # place; the reports now go past mypy's trial.
    result = run_mypy(FIXTURES / "bad_polyfit_deg.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 15, 16, 17, 18, 19], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "polyfit deg must be at least 0, got -1" in errors[14][0], result.stdout
    assert "polyfit deg must be at least 0, got -2" in errors[15][0], result.stdout
    assert "polyfit deg must be at least 0, got -1" in errors[16][0], result.stdout
    assert "polyfit expects a 1-D x, got shape (2, 2)" in errors[17][0], result.stdout
    assert "polyfit x and y must have the same length (shapes (5,) vs (4,))" in errors[18][0], result.stdout
    assert "[numty-names]" in errors[19][0], result.stdout
    assert _run_fixture("bad_polyfit_deg.py") == ["ValueError"] * 3


def test_polyder_and_polyint_report_a_negative_order() -> None:
    # A literal m below 0 kept the stubs' answer without a report; numpy
    # raises ValueError for any p (a list and a poly1d too).
    result = run_mypy(FIXTURES / "bad_poly_order.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "polyder order m must be at least 0, got -1" in errors[8][0], result.stdout
    assert "polyint order m must be at least 0, got -2" in errors[9][0], result.stdout
    assert "polyder order m must be at least 0, got -1" in errors[10][0], result.stdout
    assert "polyint order m must be at least 0, got -1" in errors[11][0], result.stdout
    assert "polyint order m must be at least 0, got -1" in errors[12][0], result.stdout
    assert _run_fixture("bad_poly_order.py") == ["ValueError"] * 5


def test_polyder_and_polyint_report_a_p_of_another_rank() -> None:
    # A p of a rank other than 1 kept the stubs' answer without a report.
    # np.polyint raises for it at any m of at least 1 (TypeError for 0-d,
    # ValueError otherwise); np.polyder raises for a 0-d p at any m, and
    # for another rank when the powers do not broadcast on the way to m.
    result = run_mypy(FIXTURES / "bad_poly_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "polyint needs a 1-D p, got shape (2, 3)  [numty-shape]" in errors[8][0], result.stdout
    assert "polyint needs a 1-D p, got shape ()" in errors[9][0], result.stdout
    assert "polyint needs a 1-D p, got shape (?, 3)" in errors[10][0], result.stdout
    assert "polyder needs a 1-D p, got shape (2, 3)" in errors[11][0], result.stdout
    assert "polyder needs a 1-D p, got shape ()" in errors[12][0], result.stdout
    assert "polyder needs a 1-D p, got shape (3, 3)" in errors[13][0], result.stdout
    assert _run_fixture("bad_poly_rank.py") == [
        "ValueError", "TypeError", "ValueError", "ValueError", "TypeError", "ValueError",
        "[(2, 3), (2, 3), (0, 0)]",
    ]


def test_trapezoid_reports_an_axis_out_of_range() -> None:
    # An axis out of range, the default -1 of a 0-d y included, kept the
    # stubs' answer without a report; numpy raises IndexError.
    result = run_mypy(FIXTURES / "bad_trapezoid_axis.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "trapezoid axis -1 is out of range for 0 dimensions (shape ())" in errors[8][0], result.stdout
    assert "trapezoid axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "trapezoid axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[10][0], result.stdout
    assert "trapezoid axis 5 is out of range for 2 dimensions (shape (2, 3))" in errors[11][0], result.stdout
    assert _run_fixture("bad_trapezoid_axis.py") == ["IndexError"] * 4


def test_trapezoid_reports_an_x_that_does_not_fit_y() -> None:
    # np.trapezoid multiplies the spacings of x along the axis (one fewer
    # than x's points) by y's pairs (one fewer than y's); sizes that are
    # neither equal nor 1 kept the stubs' answer, while numpy raises
    # ValueError ("operands could not be broadcast together").
    result = run_mypy(FIXTURES / "bad_trapezoid_x.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert (
        "trapezoid x of shape (4,) does not fit y of shape (3,) along axis 0: 3 spacing(s) against 2 pair(s)"
        in errors[8][0]
    ), result.stdout
    assert (
        "trapezoid x of shape (2, 4) does not fit y of shape (2, 3) along axis 1: 3 spacing(s) against 2 pair(s)"
        in errors[9][0]
    ), result.stdout
    assert "trapezoid x of shape (3, 3) does not fit y of shape (2, 3) at axis 0: 3 vs 2" in errors[10][0], (
        result.stdout
    )
    assert _run_fixture("bad_trapezoid_x.py") == ["ValueError"] * 3


def test_unwrap_reports_a_0d_p_and_an_axis_out_of_range() -> None:
    # Both kept the stubs' answer without a report, since a report failed
    # each of the stubs' overloads; numpy raises for both.
    result = run_mypy(FIXTURES / "bad_unwrap.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "unwrap needs at least 1 dimension, got shape ()" in errors[8][0], result.stdout
    assert "unwrap axis 3 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "unwrap axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[10][0], result.stdout
    assert "unwrap axis 1 is out of range for 1 dimensions (shape (3,))" in errors[11][0], result.stdout
    assert _run_fixture("bad_unwrap.py") == ["ValueError"] * 4


def test_sort_complex_reports_a_0d_input() -> None:
    # A 0-d array kept the stubs' answer without a report, since a report
    # failed each of the stubs' overloads; numpy raises AxisError.
    result = run_mypy(FIXTURES / "bad_sort_complex_0d.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 and "sort_complex needs at least 1 dimension, got shape ()" in v[0] for v in errors.values())
    assert _run_fixture("bad_sort_complex_0d.py") == ["AxisError"] * 3


def test_ravel_multi_index_reports_an_index_count_that_misses_dims() -> None:
    # One index per entry of dims: another count kept the stubs' answer
    # without a report, since a report failed each of the stubs'
    # overloads; numpy raises ValueError.
    result = run_mypy(FIXTURES / "bad_ravel_multi_index.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "ravel_multi_index needs one index per dimension of dims (3, 4), got 1" in errors[8][0], result.stdout
    assert "ravel_multi_index needs one index per dimension of dims (3, 4), got 3" in errors[9][0], result.stdout
    assert "ravel_multi_index needs one index per dimension of dims (3, 4), got 3" in errors[10][0], result.stdout
    assert _run_fixture("bad_ravel_multi_index.py") == ["ValueError"] * 3 + ["1"]


def test_vec_gufuncs_report_an_operand_below_its_core_rank() -> None:
    # matvec of a 1-D matrix, vecmat of a 1-D matrix and vecdot of a 0-d
    # vector kept the stubs' answer without a report; numpy raises
    # "does not have enough dimensions".
    result = run_mypy(FIXTURES / "bad_vec_gufunc_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "matvec operand 0 needs at least 2 dimensions, got shape (3,)" in errors[8][0], result.stdout
    assert "vecmat operand 1 needs at least 2 dimensions, got shape (3,)" in errors[9][0], result.stdout
    assert "vecdot operand 0 needs at least 1 dimension, got shape ()" in errors[10][0], result.stdout
    assert "matvec operand 1 needs at least 1 dimension, got shape ()" in errors[11][0], result.stdout
    assert _run_fixture("bad_vec_gufunc_rank.py") == ["ValueError"] * 4


def test_series_evaluators_report_a_c_with_no_coefficients() -> None:
    # An empty c kept the stubs' answer without a report, since a report
    # failed each of the stubs' overloads; numpy raises IndexError. An
    # evaluator bound to another name is named generically.
    result = run_mypy(FIXTURES / "bad_series_empty_c.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [11, 12, 13, 15], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "polyval needs at least one coefficient, got c of shape (0,)" in errors[11][0], result.stdout
    assert "chebval needs at least one coefficient, got c of shape (0, 2)" in errors[12][0], result.stdout
    assert "hermval needs at least one coefficient, got c of shape (0,)" in errors[13][0], result.stdout
    assert "the series evaluator needs at least one coefficient" in errors[15][0], result.stdout
    assert _run_fixture("bad_series_empty_c.py") == ["IndexError"] * 4


def test_polysub_reports_two_bool_arrays() -> None:
    # The stubs give NoReturn for polysub of two bool arrays, with no
    # error; numpy raises TypeError, as for `-` of two bools.
    result = run_mypy(FIXTURES / "bad_polysub_bool.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 17, 21], result.stdout
    assert all(len(v) == 1 and "polysub of two bool arrays: numpy boolean subtract" in v[0] for v in errors.values())
    assert _run_fixture("bad_polysub_bool.py") == ["TypeError", "TypeError", "[ True  True]"]


def test_fftshift_reports_an_axis_out_of_range() -> None:
    # np.fft.fftshift and ifftshift kept the shape for any axes: a literal
    # axis out of range passed, and so did a 0-d array with every axis
    # (axes=None), while numpy raises IndexError and ValueError.
    result = run_mypy(FIXTURES / "bad_fftshift_axes.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "fftshift axis 2 is out of range for 2 dimensions (shape (2, 3))" in errors[8][0], result.stdout
    assert "ifftshift axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[9][0], result.stdout
    assert "fftshift axis 0 is out of range for 0 dimensions (shape ())" in errors[10][0], result.stdout
    assert "ifftshift of every axis needs at least 1 dimension, got shape ()" in errors[11][0], result.stdout
    assert _run_fixture("bad_fftshift_axes.py") == ["IndexError", "IndexError", "IndexError", "ValueError"]


def test_fftfreq_reports_an_n_numpy_refuses() -> None:
    # n=0 (numpy divides by n*d) and a negative n for fftfreq kept the
    # stubs' answer without a report; rfftfreq of a negative n is empty.
    result = run_mypy(FIXTURES / "bad_fftfreq_n.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "fftfreq n must be at least 1, got 0" in errors[8][0], result.stdout
    assert "fftfreq n must be at least 1, got -2" in errors[9][0], result.stdout
    assert "rfftfreq n must be at least 1, got 0" in errors[10][0], result.stdout
    assert "fftfreq n must be at least 1, got 0" in errors[11][0], result.stdout
    runtime = ["ZeroDivisionError", "ValueError", "ZeroDivisionError", "ValueError", "(0,)"]
    assert _run_fixture("bad_fftfreq_n.py") == runtime


def test_tri_gives_an_empty_axis_for_a_negative_size() -> None:
    # np.tri(-1) was reported as an error, but numpy gives an empty
    # (0, 0) array: its rows are arange(N) and its columns arange(-k, M-k).
    result = run_mypy(FIXTURES / "tri_negative.py")
    two = "Literal[2]"
    zero = "Literal[0]"
    assert reveals_by_line(result) == {
        8: f'"{_ND}[tuple[{zero}, {zero}], {_F64}]"',
        9: f'"{_ND}[tuple[{two}, {zero}], {_F64}]"',
        10: f'"{_ND}[tuple[{zero}, Literal[3]], {_F64}]"',
        11: f'"{_ND}[tuple[Literal[3], {zero}], {_F64}]"',
    }, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("tri_negative.py") == ["(0, 0) (2, 0) (0, 3) (3, 0)"]


def test_builders_read_their_first_size_by_name() -> None:
    result = run_mypy(FIXTURES / "builder_sizes_by_name.py")
    wide = f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"'
    square = f'"{_ND}[tuple[Literal[3], Literal[3]], {_F64}]"'
    assert reveals_by_line(result) == {12: wide, 13: square, 14: wide, 15: square}, result.stdout
    assert _errors_by_line(result) == {}, result.stdout
    assert _run_fixture("builder_sizes_by_name.py") == ["(3, 4)", "(3, 3)", "(3, 4)", "(3, 3)"]


def test_histogram2d_and_histogramdd_report_bins_below_1() -> None:
    # A literal count of bins below 1, one for every axis or one of a
    # display, kept the stubs' answer without a report; numpy raises.
    result = run_mypy(FIXTURES / "bad_histogram2d_bins.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "histogram2d bins must be positive, got 0" in errors[9][0], result.stdout
    assert "histogram2d bins[1] must be positive, got -1" in errors[10][0], result.stdout
    assert "histogramdd bins must be positive, got 0" in errors[11][0], result.stdout
    assert "histogramdd bins[1] must be positive, got 0" in errors[12][0], result.stdout
    assert _run_fixture("bad_histogram2d_bins.py") == ["ValueError"] * 4


def test_histogram_reports_weights_of_another_shape_than_a() -> None:
    # numpy compares the shapes of `weights` and `a` as they are, without
    # broadcasting, and raises ValueError when they differ; another rank
    # or a side that provably differs kept the answer without a report.
    result = run_mypy(FIXTURES / "bad_histogram_weights.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "histogram weights must have the same shape as a, got (4,) and (3,)  [numty-shape]" in errors[9][0], (
        result.stdout
    )
    assert "histogram weights must have the same shape as a, got (3, 1) and (3,)" in errors[10][0], result.stdout
    assert "histogram_bin_edges weights must have the same shape as a, got (3, 2) and (2, 3)" in errors[11][0], (
        result.stdout
    )
    assert "histogram weights must have the same shape as a, got (?, 1) and (?,)" in errors[12][0], result.stdout
    assert _run_fixture("bad_histogram_weights.py") == ["ValueError"] * 4 + ["3.0"]


def test_histogram2d_and_histogramdd_report_samples_of_a_rank_numpy_refuses() -> None:
    # An x or y that is not 1-D, a sample array of 3 or more dimensions,
    # and a display holding an array of 2 or more kept the stubs' answer
    # without a report; numpy raises TypeError (0-d) or ValueError.
    result = run_mypy(FIXTURES / "bad_histogram_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12, 13, 14], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "histogram2d needs a 1-D x, got shape (2, 3)  [numty-shape]" in errors[9][0], result.stdout
    assert "histogram2d needs a 1-D x, got shape ()" in errors[10][0], result.stdout
    assert "histogram2d needs a 1-D y, got shape (3, 1)" in errors[11][0], result.stdout
    assert "histogram2d needs a 1-D x, got shape (?, 3)" in errors[12][0], result.stdout
    assert "histogramdd needs a sample of at most 2 dimensions, got shape (2, 3, 4)" in errors[13][0], result.stdout
    assert "histogramdd needs sample arrays of at most 1 dimension, got shape (1, 3) for array 1" in errors[14][0], (
        result.stdout
    )
    assert _run_fixture("bad_histogram_rank.py") == [
        "ValueError", "TypeError", "ValueError", "ValueError", "ValueError", "ValueError",
        "[(10, 10), (10,), (10,), (10, 10)]",
    ]


def test_insert_reports_values_that_do_not_fit_the_slot() -> None:
    # np.insert at one integer index along an axis pads the values to the
    # array's rank, moves their first axis to the insert axis and assigns
    # them; values whose other axes are neither 1 nor the array's size
    # kept the answer without a report, while numpy raises ValueError.
    result = run_mypy(FIXTURES / "bad_insert_values.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    along0 = "do not fit axis 1 of size 3 (shape (2, 3), inserting along axis 0)"
    assert f"insert values of shape (2,) {along0}" in errors[8][0], result.stdout
    assert (
        "insert values of shape (3,) do not fit axis 0 of size 2 (shape (2, 3), inserting along axis 1)"
        in errors[9][0]
    ), result.stdout
    assert f"insert values of shape (2,) {along0}" in errors[10][0], result.stdout
    assert _run_fixture("bad_insert_values.py") == ["ValueError"] * 3


def test_delete_and_insert_report_an_index_out_of_range() -> None:
    # A literal index out of range of a literal size kept the stubs'
    # answer, or one entry fewer for delete, without a report; numpy
    # raises IndexError. insert may add at the end itself.
    result = run_mypy(FIXTURES / "bad_delete_insert_index.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    flat = "out of range for the flattened array with size"
    assert f"delete index 3 is {flat} 3 (shape (3,))" in errors[8][0], result.stdout
    assert f"delete index -4 is {flat} 3 (shape (3,))" in errors[9][0], result.stdout
    assert f"insert index 4 is {flat} 3 (shape (3,))" in errors[10][0], result.stdout
    assert f"insert index -4 is {flat} 3 (shape (3,))" in errors[11][0], result.stdout
    assert f"delete index 6 is {flat} 6 (shape (2, 3))" in errors[12][0], result.stdout
    assert "delete index 2 is out of range for axis 0 with size 2 (shape (2, 3))" in errors[13][0], result.stdout
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[Literal[4]], {_F64}]"',
        15: f'"{_ND}[tuple[Literal[2], Literal[4]], {_F64}]"',
    }, result.stdout
    assert _run_fixture("bad_delete_insert_index.py") == ["IndexError"] * 6


def test_inplace_sort_and_partition_report_an_axis_or_kth() -> None:
    # a.sort() and a.partition(kth) were not hooked: an axis out of range
    # (the default -1 of a 0-d array included) and a literal kth past the
    # axis passed, while np.sort and np.partition reported them.
    result = run_mypy(FIXTURES / "bad_inplace_sort.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "sort axis 3 is out of range for 2 dimensions (shape (2, 3))" in errors[8][0], result.stdout
    assert "sort axis -1 is out of range for 0 dimensions (shape ())" in errors[9][0], result.stdout
    assert "partition kth 5 is out of bounds for axis -1 of size 3 (shape (3,))" in errors[10][0], result.stdout
    assert "partition axis 3 is out of range for 2 dimensions (shape (2, 3))" in errors[11][0], result.stdout
    assert "partition kth -4 is out of bounds for axis 0 of size 2 (shape (2, 3))" in errors[12][0], result.stdout
    runtime = ["AxisError", "AxisError", "ValueError", "AxisError", "ValueError"]
    assert _run_fixture("bad_inplace_sort.py") == runtime


def test_item_reports_a_missing_or_out_of_range_index() -> None:
    # a.item() was not hooked: no index on an array whose size is not 1,
    # a literal index out of range and a count of indices other than the
    # rank passed, while numpy raises for each.
    result = run_mypy(FIXTURES / "bad_item_index.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12, 13, 14], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "item with no index needs an array of size 1, got shape (2, 3)" in errors[8][0], result.stdout
    flat = "out of range for the flattened array with size 6 (shape (2, 3))"
    assert f"item index 7 is {flat}" in errors[9][0], result.stdout
    assert f"item index -7 is {flat}" in errors[10][0], result.stdout
    assert "item index 2 is out of range for axis 0 with size 2 (shape (2, 3))" in errors[11][0], result.stdout
    assert "item needs one index per dimension of shape (2, 3), got 3" in errors[12][0], result.stdout
    assert "item index 3 is out of range for axis 1 with size 3 (shape (2, 3))" in errors[13][0], result.stdout
    assert "item index 1 is out of range for the flattened array with size 1 (shape ())" in errors[14][0], result.stdout
    runtime = ["ValueError", "IndexError", "IndexError", "IndexError", "ValueError", "IndexError", "IndexError"]
    assert _run_fixture("bad_item_index.py") == runtime


def test_put_reports_an_index_out_of_range() -> None:
    # a.put and np.put were not hooked: a literal index out of range of the
    # flattened array passed with mode="raise", the default, while numpy
    # raises IndexError. "wrap" and "clip" take any index, and no values
    # put nothing.
    result = run_mypy(FIXTURES / "bad_put_index.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    flat = "out of range for the flattened array with size"
    assert f"put index 6 is {flat} 6 (shape (2, 3))" in errors[8][0], result.stdout
    assert f"put index -7 is {flat} 6 (shape (2, 3))" in errors[9][0], result.stdout
    assert f"put index 7 is {flat} 6 (shape (2, 3))" in errors[10][0], result.stdout
    assert f"put index 7 is {flat} 6 (shape (2, 3))" in errors[11][0], result.stdout
    assert f"put index 3 is {flat} 3 (shape (3,))" in errors[12][0], result.stdout
    assert f"put index 1 is {flat} 1 (shape ())" in errors[13][0], result.stdout
    assert _run_fixture("bad_put_index.py") == ["IndexError"] * 6


def test_tensordot_name_against_two_literals() -> None:
    # `N` against 2 on one contracted pair and against 3 on another was
    # left open, though no size of N fits both: tensordot contracts by
    # equality, with no broadcasting. Found by the differential oracle
    # (seeds 1 to 30). Since shaperules 0.12.1 (shaperules#79) the rule
    # refuses it, naming the pair that fails once the others fix N.
    result = run_mypy(FIXTURES / "bad_tensordot_name_twice.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 15, 16], errors
    given = "given the other summed sizes"
    for line in (14, 16):
        assert f"disagree: 3 vs N {given} (shapes (N, 2, 3) vs (N, N))" in errors[line][0], errors
    assert f"disagree: N vs 3 {given} (shapes (N, N) vs (2, 3))" in errors[15][0], errors
    assert reveals_by_line(result) == {
        17: '"numpy.ndarray[Any, Any]"',
        18: '"numpy.ndarray[tuple[()], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    assert _run_fixture("bad_tensordot_name_twice.py") == ["raises"]


def test_tensordot_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_tensordot_axis.py"),
        "tensordot: axis 5 is out of range for the first operand, of 2 dimensions",
        "(shapes (2, 3) vs (3, 4))",
    )


def test_inner_size_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_inner_size.py"),
        "inner contracted dimensions disagree: 3 vs 4",
        "incompatible type",
    )


def test_vdot_size_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_vdot_size.py"),
        "vdot operands have different sizes: 6 vs 4",
        "incompatible type",
    )


def test_contract_pair_symbolic_mismatch() -> None:
    # Issue #139: dot/inner/tensordot/vdot missed N+1 vs N that
    # matmul/broadcast already flag; distinct ?U bails (Any) not scalar.
    result = run_mypy(FIXTURES / "bad_contract_pair_symbolic.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    solver = [
        line
        for line in errors
        if "contracted dimensions disagree" in line or "different sizes" in line
    ]
    assert len(solver) == 6, result.stdout
    assert "dot contracted dimensions disagree: N+1 vs N" in solver[0], result.stdout
    assert "dot contracted dimensions disagree: N+1 vs N" in solver[1], result.stdout
    assert "inner contracted dimensions disagree: N+1 vs N" in solver[2], result.stdout
    assert "tensordot contracted dimensions disagree: N+1 vs N" in solver[3], result.stdout
    assert "dot contracted dimensions disagree: N+1 vs N" in solver[4], result.stdout
    assert "vdot operands have different sizes: N+1 vs N" in solver[5], result.stdout


def test_take_oob_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_oob.py"),
        "axis 5 is out of range for 2 dimensions",
        "(2, 2)",
    )


def test_nan_ok_clean() -> None:
    result = run_mypy(FIXTURES / "nan_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_nan_axis_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_nan_axis.py"),
        "axis 2 is out of range for 2 dimensions",
        "incompatible type",
    )


def test_atleast_ok_clean() -> None:
    # Issue #71: annotation pins accept Any, so each shape is also pinned
    # by a golden reveal compared per line, plus a runtime oracle.
    result = run_mypy(FIXTURES / "atleast_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        20: f'"{f64.format("Literal[1], N")}"',
        21: f'"{f64.format("N, M")}"',
        22: f'"{f64.format("Literal[1], N, Literal[1]")}"',
        # numpy appends the new axis for 2-D input, not prepends it.
        24: f'"{f64.format("N, M, Literal[1]")}"',
        25: f'"{f64.format("Literal[2], Literal[3], Literal[4]")}"',
        26: f'"{f64.format("N")}"',
    }, result.stdout
    assert _run_fixture("atleast_ok.py") == [
        "(1, 5)",
        "(5, 7)",
        "(1, 5, 1)",
        "(5, 7, 1)",
        "(2, 3, 4)",
        "(5,)",
    ]


def test_stack_ok_clean() -> None:
    result = run_mypy(FIXTURES / "stack_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_quantiles_numpy_refuses() -> None:
    # The quantile reductions ask shaperules' `reduce_shape` by their own
    # names. quantile and percentile of an axis with no elements raise
    # IndexError and were typed as if valid; an axis named twice raises
    # and was passed over; an error named the function "percentile"
    # whichever of the four it was. The nan twins return NaN for an
    # empty axis. The fixture makes each call on numpy.
    result = run_mypy(FIXTURES / "bad_quantile_rules.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    wording = {
        12: "quantile has no value for an axis with no elements (shape (0, 3))  [numty-shape]",
        13: "percentile has no value for an axis with no elements (shape (0, 3))  [numty-shape]",
        14: "quantile axis 0 is out of range for 0 dimensions (shape ())  [numty-axis]",
        15: "quantile has duplicate axis 0 in (0, 0) (shape (2, 3))  [numty-axis]",
    }
    assert sorted(errors) == sorted(wording), result.stdout
    for line, text in wording.items():
        assert any(text in found for found in errors[line]), result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("bad_quantile_rules.py")
    assert ran[:4] == ["IndexError", "IndexError", "AxisError", "ValueError"], ran
    for line, shape in zip((16, 17, 18), ran[4:]):
        assert _revealed_shape(notes[line]) == shape, (line, notes[line], shape)


def test_negative_literal_in_a_shape_is_no_size() -> None:
    # After a reshape the plugin reports, the stubs' type for the call
    # reads as a shape with -1 in it. A reduction or a broadcast of that
    # passed the -1 to shaperules as a size, which raised, and the plugin
    # reported [numty-internal]. Found by the differential oracle (seed
    # 11, symbolic). A negative literal is no size: nothing is told of it.
    result = run_mypy(FIXTURES / "bad_reshape_then_reduce.py")
    assert "numty-internal" not in result.stdout, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [7, 8], result.stdout
    for line in (7, 8):
        assert any("reshape cannot infer -1" in text for text in errors[line]), result.stdout


def test_slice_lengths_come_from_shaperules() -> None:
    # A slice with literal bounds over an axis that is a name: the length
    # is shaperules' `slice_length`. It proves one where one holds for
    # every size of the axis, which the plugin did only for a unit step:
    # `N` by `::2` is `(N+1)//2`, and `N+2` by `-2:` is 2. The plugin had
    # an unknown for both. Where the length depends on the size (`N` by
    # `:3`) it is still an unknown. The fixture checks the formulas on
    # numpy for several N.
    result = run_mypy(FIXTURES / "slice_lengths_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    lengths = {
        7: "(N+1)//2", 8: "(N+2)//3", 9: "N", 10: "(N+1)//2", 11: "N+1", 12: "N", 13: "Literal[2]",
        14: "(N+1)//2+1", 15: "N-2", 16: "?U@16", 17: "?U@17",
    }
    assert sorted(notes) == sorted(lengths), result.stdout
    for line, length in lengths.items():
        assert notes[line].startswith(f'"numpy.ndarray[tuple[{length}], '), (line, notes[line])
    assert _run_fixture("slice_lengths_ok.py") == ["lengths hold"]


def test_one_element_slice_of_a_named_axis_is_one() -> None:
    # Issue 406: `K[-1:, :]` of `(n, n)` was `(?U, n)`, as `[:1]` and
    # `[0:1]` were, while `[1:]` is `N-1`, which takes `N >= 1` already.
    # On that reading the three are 1; other literal bounds keep the
    # unknown, and so does an axis of unknown size (a mask's count).
    result = run_mypy(FIXTURES / "one_element_slices.py")
    got = {
        line: note.split("numpy.ndarray[")[1].split(", numpy.dtype")[0]
        for line, note in reveals_by_line(result).items()
    }
    assert got == {
        13: "tuple[Literal[1], K]",
        14: "tuple[Literal[1], K]",
        15: "tuple[Literal[1], K]",
        16: "tuple[Literal[1], K]",
        17: "tuple[N, Literal[1]]",
        18: "tuple[N, Literal[1]]",
        19: "tuple[N, Literal[1]]",
        20: "tuple[Literal[1]]",
        21: "tuple[?U@21, K]",
        22: "tuple[N, ?U@22]",
        23: "tuple[?U@23]",
        24: "tuple[?U@24b]",
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [28], errors
    assert errors[28][0].endswith("[return-value]"), errors
    assert _run_fixture("one_element_slices.py") == ["one element"]


def test_three_arrays_promote_together() -> None:
    # numpy promotes the items of a join all at once. A fold over pairs is
    # wider for some mixes and depends on the order: int8 with uint8 is
    # int16, and int16 with float16 is float32, but the three are float16.
    # The promotion is shaperules' `promote_all`, checked against numpy for
    # every combination of four element types.
    result = run_mypy(FIXTURES / "promote_many_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f16 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._16Bit]]"
    assert notes[7] == f'"numpy.ndarray[tuple[Literal[3], Literal[3]], {f16}]"', result.stdout
    assert notes[8] == notes[7], result.stdout
    assert notes[9] == f'"numpy.ndarray[tuple[Literal[9]], {f16}]"', result.stdout
    assert "signedinteger[numpy._typing._nbit_base._16Bit]" in notes[10], result.stdout
    assert "numpy.float64" in notes[11] or "_64Bit" in notes[11], result.stdout
    assert notes[12] == f'"numpy.ndarray[tuple[Literal[3]], {f16}]"', result.stdout
    assert _run_fixture("promote_many_ok.py") == ["float16", "float16", "float16", "int16", "float64", "float16"]


def _revealed_dtype(note: str) -> str:
    """numpy's name for the element type of a revealed array or scalar."""
    families = (("unsignedinteger", "uint"), ("signedinteger", "int"), ("floating", "float"))
    for family, prefix in families:
        sized = re.search(family + r"\[numpy\._typing\._nbit_base\._(\d+)Bit\]", note)
        if sized is not None:
            return prefix + sized.group(1)
    named = re.search(r"numpy\.(bool|float64|complex128)\b", note)
    assert named is not None, note
    return named.group(1)


def test_ufunc_method_with_no_loop_is_an_error() -> None:
    # `np.less.reduce` of an int array raises TypeError: the bool result
    # cannot be compared with an int again. shaperules' table for the
    # methods says which reductions numpy does not have, and the plugin
    # typed them `dtype[Any]` without a word. The fixture makes each call.
    result = run_mypy(FIXTURES / "bad_ufunc_method_no_loop.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    wording = {
        7: "ufunc 'less' cannot be reduced over int8 elements",
        8: "ufunc 'equal' cannot be reduced over float64 elements",
        9: "ufunc 'bitwise_and' cannot be reduced over float64 elements",
        10: "ufunc 'subtract' cannot be reduced over bool elements",
    }
    assert sorted(errors) == sorted(wording), result.stdout
    for line, text in wording.items():
        assert any(f"{text}  [numty-broadcast]" in found for found in errors[line]), result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("bad_ufunc_method_no_loop.py")
    assert ran[:4] == ["TypeError"] * 4, ran
    assert [_revealed_dtype(notes[11]), _revealed_dtype(notes[12])] == ran[4:], result.stdout


def test_ufunc_method_dtypes_are_numpys() -> None:
    # `np.add.reduce`, `.accumulate` and `.reduceat` read shaperules' table
    # for the methods, which numpy generated. The plugin had three sets of
    # names (the ufuncs that pick an element, the logical ones, add and
    # multiply) and no dtype for any other ufunc: bitwise_and, true_divide,
    # hypot, power and subtract below were `dtype[Any]`. Every reveal is
    # compared with the dtype numpy returns.
    result = run_mypy(FIXTURES / "ufunc_method_dtypes_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("ufunc_method_dtypes_ok.py")
    lines = range(7, 16)
    assert sorted(notes) == list(lines), result.stdout
    assert len(ran) == len(lines), ran
    for line, dtype in zip(lines, ran):
        assert _revealed_dtype(notes[line]) == dtype, (line, notes[line], dtype)


def test_ufunc_dtypes_are_numpys() -> None:
    # What a ufunc returns for its operand types is read from shaperules'
    # tables, which are generated from numpy. Every reveal is compared with
    # the dtype numpy gives for the same call when the fixture runs. The
    # calls are ones the plugin had no answer for (arcsinh, deg2rad, the
    # bitwise ufuncs, gcd, copysign, float_power, heaviside), two it had
    # wrong (sqrt of True, absolute of a complex scalar) and ones it had
    # right.
    result = run_mypy(FIXTURES / "ufunc_table_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("ufunc_table_ok.py")
    lines = range(11, 31)
    assert sorted(notes) == list(lines), result.stdout
    assert len(ran) == len(lines), ran
    for line, dtype in zip(lines, ran):
        assert _revealed_dtype(notes[line]) == dtype, (line, notes[line], dtype)
    # Arrays keep their shape, scalars stay scalars.
    assert notes[11].startswith('"numpy.ndarray[tuple[Literal[3]], '), result.stdout
    assert notes[23] == '"numpy.floating[numpy._typing._nbit_base._16Bit]"', result.stdout
    assert notes[24] == '"numpy.float64"', result.stdout


def test_ufunc_with_no_loop_is_an_error() -> None:
    # numpy raises TypeError when a ufunc has no loop for the operand
    # types. Which calls those are is read from the same tables, and the
    # fixture makes each call to see the TypeError.
    result = run_mypy(FIXTURES / "bad_ufunc_no_loop.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    wording = {
        11: "ufunc 'negative' not supported for bool inputs",
        12: "ufunc 'floor' not supported for complex inputs",
        13: "ufunc 'invert' not supported for float inputs",
        14: "ufunc 'bitwise_count' not supported for float inputs",
        15: "numpy boolean subtract is not supported, use bitwise_xor instead",
        16: "ufunc 'hypot' not supported for complex inputs",
        17: "ufunc 'bitwise_and' not supported for int64 with uint64: they have no common integer type",
        18: "ufunc 'gcd' not supported for float inputs",
        19: "ufunc 'copysign' not supported for complex inputs",
        20: "ufunc 'ldexp' not supported for a float second operand",
        21: "ufunc 'sign' not supported for bool inputs",
    }
    assert sorted(errors) == sorted(wording), result.stdout
    for line, text in wording.items():
        assert len(errors[line]) == 1, result.stdout
        assert f"{text}  [numty-broadcast]" in errors[line][0], result.stdout
    assert _run_fixture("bad_ufunc_no_loop.py") == ["TypeError"] * len(wording)


def _revealed_shape(note: str) -> str:
    """The shape of a revealed array as numpy prints it; `()` for a scalar."""
    if "numpy.ndarray[" not in note:
        return "()"
    inner = note.split("numpy.ndarray[tuple[", 1)[1].split("], numpy.dtype", 1)[0]
    sizes = re.findall(r"Literal\[(\d+)\]", inner)
    return "(" + ", ".join(sizes) + ("," if len(sizes) == 1 else "") + ")"


def test_reshape_into_a_multiple_of_the_elements() -> None:
    # `N` elements into `(2*N, -1)`: half an element a row, and for N of
    # 0 the -1 has no one value. numpy raises for every N. shaperules
    # 0.5.1 proves it, and the plugin had an unknown for the -1. Found by
    # the differential oracle.
    result = run_mypy(FIXTURES / "bad_reshape_multiple.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [7, 8], result.stdout
    for line, target in ((7, "(2*N, -1)"), (8, "(3*N, -1)")):
        wanted = f"the other sizes never divide the number of elements (shapes (N,) vs {target})  [numty-shape]"
        assert any(wanted in text for text in errors[line]), result.stdout
    assert reveals_by_line(result)[9].startswith('"numpy.ndarray[tuple[N, Literal[1]], '), result.stdout
    assert _run_fixture("bad_reshape_multiple.py") == ["ValueError"] * 8


def test_reshape_of_an_unknown_total_is_not_an_error() -> None:
    # `x.reshape(2, -1).reshape(x.shape)`: the first reshape is (2, ?U),
    # and the second was reported as changing the total size, "2*?U ->
    # M*N", from the literal factor alone. An unknown size can hold any
    # number of elements. Found by the differential oracle (seed 20).
    result = run_mypy(FIXTURES / "reshape_unknown_total_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[8].startswith('"numpy.ndarray[tuple[Literal[2], ?U@7], '), result.stdout
    assert notes[9].startswith('"numpy.ndarray[tuple[M, N], '), result.stdout
    assert _run_fixture("reshape_unknown_total_ok.py") == ["(4, 3)"]


def test_starred_display_is_a_requested_shape() -> None:
    # `x.reshape(*(2, n * m))`: the items of a starred display came in as
    # types alone, so a size written as arithmetic was a plain `int` and
    # the reshape was not checked. Found by the differential oracle. They
    # keep their expressions now, as without the star.
    result = run_mypy(FIXTURES / "bad_reshape_starred.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [7, 8], result.stdout
    for line in (7, 8):
        assert "reshape changes total size: M*M*N -> 2*M*M*N" in errors[line][0], result.stdout
    assert reveals_by_line(result)[9].startswith('"numpy.ndarray[tuple[N, M], '), result.stdout
    assert _run_fixture("bad_reshape_starred.py") == ["ValueError", "ValueError", "(2, 3)"]


def test_negative_count_on_an_empty_axis() -> None:
    # numpy accepts a negative tile count where the axis it multiplies
    # is empty; numty reported every negative count. From NumPy 2.6,
    # repeat refuses a negative single count even on an empty axis, so
    # shaperules answers Unknown with a likely negative-size refusal and
    # numty reports it. A named size is likely not 0, so its negative
    # tile count is still reported.
    result = run_mypy(FIXTURES / "negative_count_empty_axis.py")
    nd = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    empty, wide = nd.format("Literal[0]"), nd.format("Literal[2], Literal[0]")
    assert reveals_by_line(result) == {
        14: f'"{empty}"', 17: f'"{wide}"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16, 18, 19, 20, 21, 22, 23], result.stdout
    for line in (15, 16, 18, 19, 20, 22):
        assert "repeat repeats must be non-negative, got -1" in errors[line][0], result.stdout
    assert "tile reps must be non-negative, got [-1]" in errors[23][0], result.stdout
    assert _run_fixture("negative_count_empty_axis.py") == [
        "(0,) (2, 0)", "ValueError", "ValueError", "ValueError",
    ]


def test_tensordot_axes_numpy_refuses() -> None:
    # Which tensordot axes are refused is shaperules' `tensordot`. numty
    # checked them itself before the rule ran, and over a `*Ts` dropped
    # the rule's refusal: a repeated axis or two lists of different
    # lengths there went unreported.
    result = run_mypy(FIXTURES / "bad_tensordot_axes.py")
    errors = _errors_by_line(result)
    shapes = "(shapes (3, 4) vs (3, 4))  [numty-axis]"
    over_ts = "(shapes (*Ts, 3, 4) vs (3, 4))  [numty-axis]"
    wording = {
        17: f"tensordot axes 3 contracts more axes than the operands have {shapes}",
        18: f"tensordot: axis 2 is out of range for the first operand, of 2 dimensions {shapes}",
        19: f"tensordot: 1 axes of the first operand and 2 of the second {shapes}",
        20: f"tensordot: an axis is named twice in ([0, -2], [1, 1]) {shapes}",
        21: f"tensordot: an axis is named twice in ([-2, -2], [1, 1]) {over_ts}",
        22: f"tensordot: 1 axes of the first operand and 2 of the second {over_ts}",
    }
    assert sorted(errors) == sorted(wording), result.stdout
    for line, text in wording.items():
        assert len(errors[line]) == 1 and errors[line][0].endswith(text), result.stdout
    four = "Literal[3], Literal[4], Literal[3], Literal[4]"
    assert reveals_by_line(result) == {23: f'"numpy.ndarray[tuple[{four}], numpy.dtype[numpy.float64]]"'}, result.stdout
    raised = ["IndexError", "IndexError", "ValueError", "ValueError"]
    assert _run_fixture("bad_tensordot_axes.py") == [*raised, "(3, 4, 3, 4)"]


def test_tensordot_of_a_vector_over_two_axes() -> None:
    # `np.tensordot(m, v)` sums two axes, and a 1-D operand has one. The
    # rule leaves open which error NumPy raises when the sizes before the
    # missing axis may differ (`M` with `N`), and numty then said nothing.
    # Nor did it for an operand with an `int` size, whose rank is known.
    result = run_mypy(FIXTURES / "bad_tensordot_vector.py")
    counted = "tensordot axes 2 contracts more axes than the operands have"
    assert _messages_by_line(result) == {
        22: [f"{counted} (shapes (N,) vs (M, 4))  [numty-axis]"],
        23: [f"{counted} (shapes (M, 4) vs (N,))  [numty-axis]"],
        24: [f"{counted} (shapes (M, 4) vs (N,))  [numty-axis]"],
        25: [
            "tensordot: axis 1 is out of range for the second operand, of 1 dimensions "
            "(shapes (M, 4) vs (N,))  [numty-axis]"
        ],
        26: [f"{counted} (shapes (?, ?) vs (?,))  [numty-axis]"],
        27: [f"{counted} (shapes (*Ts, N) vs (N,))  [numty-axis]"],
        30: ["tensordot contracted dimensions (shapes (M, 4) vs (N,)): M and N are different names  [numty-names]"],
    }, result.stdout
    assert _run_fixture("bad_tensordot_vector.py") == ["IndexError", "IndexError", "ValueError", "IndexError"]


def test_reductions_numpy_refuses() -> None:
    # What each reduction refuses is shaperules' `reduce_shape`, which is
    # held against the numpy function of each name. median and average
    # refuse axis 0 of a 0-d array as mean does; a tuple (0,) is not the
    # single axis 0; max, min, ptp and argmax have no value for an empty
    # axis; average has none for an empty result. The fixture makes each
    # call on numpy to see the exception.
    result = run_mypy(FIXTURES / "bad_reduction_rules.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    empty = "has no value for an axis with no elements (shape (0, 3))  [numty-shape]"
    wording = {
        12: "median axis 0 is out of range for 0 dimensions (shape ())  [numty-axis]",
        13: "average axis 0 is out of range for 0 dimensions (shape ())  [numty-axis]",
        14: "sum axis 0 is out of range for 0 dimensions (shape ())  [numty-axis]",
        15: f"max {empty}",
        16: f"min {empty}",
        17: f"ptp {empty}",
        18: f"nanmax {empty}",
        19: f"argmax {empty}",
        20: f"max {empty}",
        21: "average divides by the number of results, and the result has no elements (shape (0, 3))  [numty-shape]",
        22: "sum has duplicate axis -2 in (0, -2) (shape (2, 3))  [numty-axis]",
        23: "prod axis -3 is out of range for 2 dimensions (shape (2, 3))  [numty-axis]",
    }
    assert sorted(errors) == sorted(wording), result.stdout
    for line, text in wording.items():
        assert len(errors[line]) == 1, result.stdout
        assert text in errors[line][0], result.stdout
    ran = _run_fixture("bad_reduction_rules.py")
    assert ran == ["AxisError"] * 3 + ["ValueError"] * 6 + ["ZeroDivisionError", "ValueError", "AxisError"], ran


def test_reductions_numpy_accepts() -> None:
    # The neighbours of the refused calls: sum and max take axis 0 of a
    # 0-d array, the sum of an empty axis is 0, `initial=` gives an
    # empty maximum its value, mean of an empty axis is nan. Every shape
    # is compared with the one numpy returns when the fixture runs.
    result = run_mypy(FIXTURES / "reduction_rules_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("reduction_rules_ok.py")
    lines = range(12, 23)
    assert sorted(notes) == list(lines), result.stdout
    assert len(ran) == len(lines), ran
    for line, shape in zip(lines, ran):
        assert _revealed_shape(notes[line]) == shape, (line, notes[line], shape)


def test_three_operands_keep_a_literal_in_doubt() -> None:
    # `np.where(c, x, y)` of (M, 2), (N+1,) and (N+1,): the shapes were
    # merged pair by pair, 2 with N+1 became an unknown, and the unknown
    # with the second N+1 became the name, so the result read (M, N+1).
    # numpy gives (M, 2) whenever the call is valid. shaperules reads the
    # whole column, and the axis is an unknown, as a literal against a
    # name is for two operands (issue #138). Found by the differential
    # oracle (seed 5).
    result = run_mypy(FIXTURES / "broadcast_three_operands_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[7].startswith('"numpy.ndarray[tuple[M, ?U@7], '), result.stdout
    assert notes[8].startswith('"numpy.ndarray[tuple[M, ?U@8], '), result.stdout
    assert notes[9].startswith('"numpy.ndarray[tuple[N+1], '), result.stdout
    assert _run_fixture("broadcast_three_operands_ok.py") == ["(5, 2)", "(5, 2)"]


def test_joined_items_that_never_agree_past_the_first() -> None:
    # (N, 2), (3, 2) and (4, 2) joined along axis 1: 3 and 4 never agree
    # on axis 0, whatever N is. The items were compared with the first
    # one only, and N against a literal is not an error, so nothing was
    # reported. shaperules' `concatenate` and `stack` read each axis
    # across all the items. numpy raises for every N.
    result = run_mypy(FIXTURES / "bad_join_later_items.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [7, 8, 9], result.stdout
    for line, op in ((7, "concatenate"), (8, "stack"), (9, "hstack")):
        wanted = f"{op} dimension 0 differs: 3 vs 4 (shapes (3, 2) vs (4, 2))  [numty-shape]"
        assert any(wanted in text for text in errors[line]), result.stdout
    # Two items, a name against a literal: still not an error.
    assert "tuple[?U@10, Literal[4]]" in reveals_by_line(result)[10], result.stdout
    assert _run_fixture("bad_join_later_items.py") == ["ValueError"] * 9
def test_sinc_and_average_dtypes_are_numpys() -> None:
    # np.sinc multiplies its operand by pi before the sine, so an integer
    # or bool array gives float64, where the plugin typed it as np.sin
    # does (float16 for int8). np.average with no weights is the mean:
    # float64 for an integer array, where the plugin gave the dtype of a
    # sum (int64). Every reveal is compared with the dtype numpy returns.
    result = run_mypy(FIXTURES / "function_dtypes_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("function_dtypes_ok.py")
    lines = range(11, 21)
    assert sorted(notes) == list(lines), result.stdout
    assert len(ran) == len(lines), ran
    for line, dtype in zip(lines, ran):
        if dtype == "complex64":
            assert "complexfloating[numpy._typing._nbit_base._32Bit" in notes[line], result.stdout
            continue
def test_operators_read_the_ufunc_tables() -> None:
    # An operator is its ufunc: what numpy returns where that is not the
    # promotion of the operands is read from the same tables as for a
    # call of the ufunc. Two bool arrays under `<<` and `>>` are int8
    # (the plugin said bool), as they are under `//` and `**`. Every
    # reveal is compared with the dtype numpy returns.
    result = run_mypy(FIXTURES / "operator_tables_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    ran = _run_fixture("operator_tables_ok.py")
    lines = range(7, 15)
    assert sorted(notes) == list(lines), result.stdout
    assert ran == ["int8", "int8", "int8", "int8", "bool", "bool", "int16", "int64"], ran
    for line, dtype in zip(lines, ran):
        assert _revealed_dtype(notes[line]) == dtype, (line, notes[line], dtype)


def test_builders_intp_keeps_typevar() -> None:
    # Issue #223: np.full(len(x), v, dtype=np.intp) is (T,) like the tuple
    # shape and like np.int64, not (int,).
    result = run_mypy(FIXTURES / "builders_intp_ok.py")
    assert result.returncode == 0, result.stdout


def test_builders_r_nan_concat_float() -> None:
    # Issue #230: float list items, np.r_ and nan_to_num are solved.
    result = run_mypy(FIXTURES / "builders_r_nan_concat_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "tuple[N+1]" in notes[11], result.stdout
    assert "tuple[N+1]" in notes[12] and "float64" in notes[12], result.stdout
    assert "tuple[N+1]" in notes[13] and "float64" in notes[13], result.stdout
    assert "tuple[N+1]" in notes[14] and "float64" in notes[14], result.stdout
    assert "tuple[N]" in notes[15] and "bool" in notes[15], result.stdout
    assert "tuple[N]" in notes[16] and "float64" in notes[16], result.stdout
    assert "tuple[N]" in notes[17], result.stdout


def test_stack_any_static_keeps_shape() -> None:
    # Issue #232: static-length stack with dtype[Any] items is solved.
    result = run_mypy(FIXTURES / "stack_any_static_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert "tuple[R, A, Literal[2]]" in notes[28], result.stdout
    assert "tuple[R, A, Literal[3]]" in notes[29], result.stdout


def test_head_int_matches_spelled() -> None:
    # Issue #225: F64[int] has the same result types as the spelled ndarray.
    result = run_mypy(FIXTURES / "head_int_ok.py")
    assert result.returncode == 0, result.stdout
    notes = {line: re.sub(r"\?U@\d+[a-z]?", "?U", n) for line, n in reveals_by_line(result).items()}
    assert notes[10] == notes[17], result.stdout
    assert notes[11] == notes[18], result.stdout
    assert notes[12] == notes[19], result.stdout
    assert notes[13] == notes[20], result.stdout
    assert "float64" in notes[10], result.stdout


def test_int_dim_keeps_rank_and_checks() -> None:
    # Issue #227: an int dim is one unknown axis, not a whole-shape bail.
    # The rank and the literal axis survive, and 3 vs 4 is reported.
    result = run_mypy(FIXTURES / "bad_int_dim_broadcast.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    for line in errors:
        assert "broadcast shapes disagree at trailing axis 0: 3 vs 4" in line, result.stdout
        assert "[numty-broadcast]" in line, result.stdout
    assert "tuple[N]" in result.stdout and "?U" in result.stdout, result.stdout


def test_whole_shape_typevar_kept() -> None:
    # Issue #229: elementwise ops on ndarray[_S, ...] keep _S.
    result = run_mypy(FIXTURES / "whole_shape_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    for line in (10, 11, 12):
        assert notes[line] == '"numpy.ndarray[_S, numpy.dtype[numpy.float64]]"', result.stdout


def test_bundle_b_broadcast_int_whole_r() -> None:
    # Bundle B (#217 #227 #229 #230): abstract dtypes keep shape,
    # plain-int dims keep rank (?U for unprovable axes), whole-shape _S
    # survives truediv/round, and r_/concat float lists solve.
    result = run_mypy(FIXTURES / "bundle_b_217_227_229_230_ok.py")
    assert result.returncode == 0, result.stdout
    raw = reveals_by_line(result)
    notes = {line: re.sub(r"\?U@\d+[a-z]?", "?U", n) for line, n in raw.items()}
    # #217: (N, 3) op (3,) keeps both dims with the floating dtype.
    assert notes[25] == '"numpy.ndarray[tuple[N, Literal[3]], numpy.dtype[numpy.floating[Any]]]"', result.stdout
    # Issue 248: with a dtype[Any] operand the result dtype is not known
    # (the operand can be complex), so it is dtype[Any]. The dims stay.
    assert notes[26] == '"numpy.ndarray[tuple[N, Literal[3]], numpy.dtype[Any]]"', result.stdout
    assert notes[27] == '"numpy.ndarray[tuple[N], numpy.dtype[Any]]"', result.stdout
    # #227: int dims keep rank; unprovable axes mint ?U.
    assert "tuple[int]" in notes[33] and "float64" in notes[33], result.stdout
    assert "tuple[?U]" in notes[34] and "bool" in notes[34], result.stdout
    assert "tuple[int, Literal[3]]" in notes[40], result.stdout
    assert "tuple[?U]" in notes[41], result.stdout
    assert "tuple[?U, Literal[2]]" in notes[44], result.stdout
    assert "tuple[int, int, Literal[3]]" in notes[46], result.stdout
    # #229: every elementwise op keeps _S, including truediv and round.
    for line in (50, 51, 52, 54, 55, 56):
        assert notes[line] == '"numpy.ndarray[_S, numpy.dtype[numpy.float64]]"', result.stdout
    assert "bool" in notes[53], result.stdout
    # #230: int-TypeVar scalars and nan float lists solve.
    assert "tuple[T+1]" in notes[61], result.stdout
    assert "tuple[T+2]" in notes[63], result.stdout
    assert "tuple[T+1]" in notes[64] and "float64" in notes[64], result.stdout
    assert "tuple[T+1]" in notes[65] and "float64" in notes[65], result.stdout


def test_construct_shapes_ok_clean_and_runs() -> None:
    # Issue #46: hooked ops used to claim precise-but-wrong literal
    # shapes (a wrong concrete shape is worse than Any). Each reveal is
    # pinned against the runtime oracle below.
    result = run_mypy(FIXTURES / "construct_shapes_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    i64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    notes = {
        line: re.sub(r"\?U@\d+[a-z]?", "?U", note)
        for line, note in reveals_by_line(result).items()
    }
    assert notes == {
        41: f'"{f64.format("max(N, 3)")}"',
        42: f'"{f64.format("max(N, 3)-min(N, 3)+1")}"',
        43: f'"{f64.format("max(N, 3)-min(N, 3)+1")}"',
        44: f'"{f64.format("N+2")}"',
        49: f'"{f64.format("Literal[2], Literal[3], Literal[1]")}"',
        50: f'"{f64.format("Literal[2], Literal[3], Literal[2]")}"',
        51: f'"{f64.format("Literal[12]")}"',
        52: f'"{f64.format("Literal[5]")}"',
        55: f'"{f64.format("Literal[8], Literal[4]")}"',
        56: f'"{f64.format("Literal[2], Literal[3], Literal[4]")}"',
        57: f'"{f64.format("Literal[10], Literal[5]")}"',
        58: f'"{f64.format("Literal[2], Literal[3]")}"',
        59: f'"{f64.format("Literal[2], Literal[1]")}"',
        60: f'"{i64.format("Literal[5]")}"',
        61: f'"{i64.format("Literal[4]")}"',
        62: f'"{f64.format("Literal[1], Literal[1], Literal[5]")}"',
    }, result.stdout
    assert _run_fixture("construct_shapes_ok.py") == [
        "(2, 3, 1)",
        "(2, 3, 2)",
        "(12,)",
        "(5,)",
        "(8, 4)",
        "(2, 3, 4)",
        "(10, 5)",
        "(2, 3)",
        "(2, 1)",
        "(5,)",
        "(4,)",
        "(1, 1, 5)",
        "(6,)",
        "(4,)",
        "(4,)",
        "(8,)",
    ]


def test_construct_shapes_mismatch() -> None:
    # Issue #46: every wrong concrete shape must fail, loudly.
    result = run_mypy(FIXTURES / "bad_construct_shapes.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 9, result.stdout
    assert errors[0].startswith("tests/fixtures/bad_construct_shapes.py:11: error:"), result.stdout
    assert "tuple[Literal[2], Literal[3], Literal[1]]" in errors[0], result.stdout
    assert "dstack dimension 1 differs: 3 vs 4" in errors[1], result.stdout
    assert "tuple[Literal[12]]" in errors[2] and "tuple[Literal[36]]" in errors[2], result.stdout
    assert "broadcast_to of shape (3, 4) is incompatible with target shape (3, 5)" in errors[3], result.stdout
    assert "cannot broadcast to scalar shape ()" in errors[4], result.stdout
    assert "tuple[Literal[2], Literal[1]]" in errors[5], result.stdout
    assert "tuple[Literal[8], Literal[4]]" in errors[6], result.stdout
    assert "tuple[Literal[5]]" in errors[7] and "tuple[Literal[10]]" in errors[7], result.stdout
    assert "tuple[Literal[1], Literal[1], Literal[5]]" in errors[8], result.stdout


def test_hstack_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_hstack_rank.py"),
        "hstack ranks differ: (3,), (2, 2)",
    )


def test_shapemath_ok_clean() -> None:
    # Issue #71: bare-CN annotation meant CN[Any]; the exact rfft answer
    # is pinned by golden reveal plus a runtime oracle instead.
    result = run_mypy(FIXTURES / "shapemath_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    assert reveals_by_line(result) == {
        58: '"numpy.ndarray[tuple[N//2+1], numpy.dtype[numpy.complex128]]"',
    }, result.stdout
    assert _run_fixture("shapemath_ok.py") == ["(6,)"]


def test_flip_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_flip_axis.py"),
        "flip axis 5 is out of range for 2 dimensions",
        "(3, 4)",
    )


def test_triu_and_tril_report_a_0d_input() -> None:
    # numpy builds the mask with tri(*m.shape[-2:]), so a 0-d input raises
    # TypeError; it kept the stubs' answer without a report.
    result = run_mypy(FIXTURES / "bad_triu_0d.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "triu needs at least 1 dimension, got shape ()  [numty-shape]" in errors[8][0], result.stdout
    assert "tril needs at least 1 dimension, got shape ()  [numty-shape]" in errors[9][0], result.stdout
    assert _run_fixture("bad_triu_0d.py") == ["TypeError", "TypeError", "(3, 3) (2, 3)"]


def test_tril_triu_keep_the_shape() -> None:
    # Issue 412: both were `ndarray[Any, Any]`, shape and dtype lost.
    result = run_mypy(FIXTURES / "tril_triu_ok.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    for line in (13, 14, 18):
        assert f"numpy.ndarray[tuple[N, N], {f64}" in got[line], result.stdout
    assert f"numpy.ndarray[tuple[B, N, N], {f64}" in got[15], result.stdout
    # A 1-D input is repeated along a new first axis.
    assert "numpy.ndarray[tuple[N, N], numpy.dtype[numpy.signedinteger[" in got[16], result.stdout
    assert f"numpy.ndarray[tuple[Literal[3], Literal[4]], {f64}" in got[17], result.stdout
    assert _run_fixture("tril_triu_ok.py") == ["(3, 3) (2, 3, 3)"]


def test_broadcast_to_reads_a_shape_written_as_one_size() -> None:
    # Issue 412: `np.broadcast_to(x, n)` was `ndarray[Any, Any]` where
    # `np.broadcast_to(x, (n,))` was `(N,)`.
    result = run_mypy(FIXTURES / "broadcast_to_scalar_shape.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    for line in (12, 13, 14):
        assert f"numpy.ndarray[tuple[N], {f64}" in got[line], result.stdout
    assert f"numpy.ndarray[tuple[Literal[3]], {f64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[int], {f64}" in got[16], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [17] and errors[17][0].endswith("[numty-shape]"), errors


def test_vector_samplers_append_the_vector_length() -> None:
    # Issue 412: multivariate_normal, dirichlet and multinomial had no
    # shape, and mean against cov was not compared.
    result = run_mypy(FIXTURES / "rng_vector_samplers.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[M, N], {f64}" in got[13], result.stdout
    assert f"numpy.ndarray[tuple[M, Literal[2], N], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[N], {f64}" in got[15], result.stdout
    assert "numpy.ndarray[tuple[M, N], numpy.dtype[numpy.signedinteger[" in got[16], result.stdout
    assert f"numpy.ndarray[tuple[M, N], {f64}" in got[17], result.stdout
    assert f"numpy.ndarray[tuple[N], {f64}" in got[18], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20, 24], errors
    assert errors[19][0].endswith("(shapes (3,) vs (4, 4)): cov must be (3, 3)  [numty-shape]"), errors
    assert errors[20][0].endswith("multivariate_normal mean must be 1-D, got shape (N, N)  [numty-shape]"), errors
    assert errors[24][0].endswith("(shapes (N,) vs (M, M)): N and M are different names  [numty-names]"), errors
    assert _run_fixture("rng_vector_samplers.py") == ["(4, 2, 3)"]


def test_vector_samplers_report_a_vector_of_a_rank_numpy_refuses() -> None:
    # Only multivariate_normal's mean was read for its rank. dirichlet's
    # alpha and RandomState's multinomial pvals must be 1-D too, and
    # Generator's multinomial needs pvals of 1 or more dimensions with a
    # last axis above 0; numpy raises TypeError or ValueError otherwise.
    result = run_mypy(FIXTURES / "bad_vector_sampler_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [10, 11, 12, 13, 14, 15], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "dirichlet alpha must be 1-D, got shape ()  [numty-shape]" in errors[10][0], result.stdout
    assert "dirichlet alpha must be 1-D, got shape (2, 3)" in errors[11][0], result.stdout
    assert "multinomial pvals must have at least 1 dimension, got shape ()" in errors[12][0], result.stdout
    assert "multinomial pvals must have a last axis above 0, got shape (2, 0)" in errors[13][0], result.stdout
    assert "multinomial pvals must be 1-D, got shape (2, 3)" in errors[14][0], result.stdout
    assert "multinomial pvals must be 1-D, got shape ()" in errors[15][0], result.stdout
    assert _run_fixture("bad_vector_sampler_rank.py") == [
        "TypeError", "ValueError", "ValueError", "ValueError", "ValueError", "TypeError", "(2, 3) (0,)",
    ]


def test_fliplr_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_fliplr_rank.py"),
        "fliplr requires at least 2 dimensions, got 1",
        "(8,)",
    )


def test_rot90_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_rot90_axis.py"),
        "rot90 axis 5 is out of range for 2 dimensions",
        "(3, 4)",
    )


def test_gradient_axis_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_gradient_axis.py"),
        "gradient axis 5 is out of range for 2 dimensions",
        '"gradient"',
    )


def test_gradient_axis_mismatch_dynamic_dims() -> None:
    # Gradient's axis checks need only the rank, so a plain int dim
    # (here from np.zeros((n, 3))) no longer skips them.
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_gradient_axis_dynamic.py"),
        "gradient axis 5 is out of range for 2 dimensions (shape (?, 3))",
        '"gradient"',
    )


def test_convolve_dim_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_convolve_dim.py"),
        "convolve only supports 1-dimensional arrays",
        "(3, 4)",
        "(8,)",
    )


def test_fft_n_mismatch() -> None:
    # One error: the fft hooks report past mypy's overload trial, which
    # added a [type-var] error on top (`_past_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_fft_n.py"),
        "fft n must be a positive number of data points, got 0",
    )


def test_rfft_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_rfft_axis.py"),
        "rfft axis 3 is out of range for 1 dimensions",
        "(8,)",
    )


def test_fftn_len_mismatch() -> None:
    # One error: the fft hooks report past mypy's overload trial, which
    # added a [type-var] error on top (`_past_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_fftn_len.py"),
        "fftn Shape and axes have different lengths (1 vs 2)",
    )


def test_fftn_size_mismatch() -> None:
    # One error: the fft hooks report past mypy's overload trial, which
    # added a [type-var] error on top (`_past_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_fftn_size.py"),
        "fftn s entries must be positive, got 0",
    )


def test_fftn_long_mismatch() -> None:
    # One error: the fft hooks report past mypy's overload trial, which
    # added a [type-var] error on top (`_past_trial`).
    assert_single_error(
        run_mypy(FIXTURES / "bad_fftn_long.py"),
        "fftn s has 3 entries for 2 dimensions",
    )


def test_dataprep_ok_clean() -> None:
    result = run_mypy(FIXTURES / "dataprep_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_tile_reps_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_tile_reps.py"),
        "tile reps must be non-negative, got [-1]",
    )


def test_repeat_neg_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_repeat_neg.py"),
        "repeat repeats must be non-negative, got -2",
    )


def test_repeat_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_repeat_axis.py"),
        "repeat axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_pad_neg_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_pad_neg.py"),
        "pad pad_width entries must be non-negative, got (-1, -1)",
    )


def test_pad_len_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_pad_len.py"),
        "pad pad_width entries do not match 2 dimensions",
        "(2, 3)",
    )


def test_split_equal_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_split_equal.py"),
        "split cannot divide axis 0 of size 4 into 3 equal sections (shape (4,))",
    )


def test_split_sections_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_split_sections.py"),
        "split sections must be positive, got 0",
    )


def test_split_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_split_axis.py"),
        "split axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_select_ok_clean() -> None:
    result = run_mypy(FIXTURES / "select_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_unique_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_unique_axis.py"),
        "unique axis 5 is out of range for 2 dimensions",
        "(2, 3)",
    )


def test_nonzero_rank_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_nonzero_rank.py"),
        "nonzero on 0d arrays is not allowed",
        '"nonzero"',
    )


def test_where_rank_mismatch() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_where_rank.py"),
        "where on 0d arrays is not allowed",
        '"where"',
    )


def test_symexpr_ok_clean() -> None:
    # Issue #71: the "stay exact, not ?U" comment asserted nothing; each
    # formula is now pinned by golden reveal plus a runtime oracle.
    result = run_mypy(FIXTURES / "symexpr_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        28: f'"{f64.format("N+2")}"',
        29: f'"{f64.format("2*N-1")}"',
        30: f'"list[{f64.format("N//2")}]"',
        31: '"numpy.ndarray[tuple[N//2+1], numpy.dtype[numpy.complex128]]"',
    }, result.stdout
    assert _run_fixture("symexpr_ok.py") == [
        "(14,)",
        "(23,)",
        "[(6,), (6,)]",
        "(7,)",
    ]


def test_symexpr_product_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_symexpr_product.py"),
        "reshape changes total size: 2*N -> 3*N",
        "(2*N,)",
        "(3, N)",
    )


def test_nonlinear_ok_clean() -> None:
    # Issue #40 stepping stone: monomial products stay exact, not ?U.
    result = run_mypy(FIXTURES / "nonlinear_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    f64 = "numpy.ndarray[tuple[{}], numpy.dtype[numpy.float64]]"
    assert reveals_by_line(result) == {
        29: f'"{f64.format("B, C*H*W")}"',
        31: f'"{f64.format("N, K")}"',
        33: f'"{f64.format("K, N")}"',
        39: f'"{f64.format("B, S, D*H")}"',
    }, result.stdout
    assert _run_fixture("nonlinear_ok.py") == [
        "(2, 70)",
        "(5, 7)",
        "(7, 5)",
        "(2, 3, 35)",
    ]


def test_nonlinear_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_nonlinear_size.py"),
        "reshape changes total size: M*N -> 12*N",
        "(N, M)",
        "(N, 3, 4)",
    )


def test_sliding_ok_clean() -> None:
    result = run_mypy(FIXTURES / "sliding_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout


def test_swv_shape_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_swv_shape.py"),
        "must provide window_shape for all 2 dimensions",
        "(10, 8)",
    )


def test_swv_size_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_swv_size.py"),
        "window shape cannot be larger than input array shape",
        "window 20 over dim 10",
    )


def test_swv_neg_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_swv_neg.py"),
        "`window_shape` cannot contain negative values (got -1)",
    )


def test_swv_len_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_swv_len.py"),
        "must provide matching length window_shape and axis",
        "2 window entries for 1 axes",
    )


def test_swv_axis_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_swv_axis.py"),
        "sliding_window_view axis 5 is out of range for 2 dimensions",
        "(10, 8)",
    )


def test_validations_ok_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "validations_ok.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    run = subprocess.run(
        [sys.executable, str(FIXTURES / "validations_ok.py")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    # Every shape the checker solved (the annotations) is numpy's too.
    assert run.stdout.strip().splitlines() == [
        "(4, 3)",
        "(2, 4, 3)",
        "(2, 3, 4)",
        "(2, 3, 4)",
        "(2, 3)",
        "(3, 3)",
        "(6,)",
        "(3, 4)",
        "(12,)",
        "(3,)",
        "(3, 2)",
        "(3,)",
        "(1,)",
        "(1099511627776, 0)",
    ]


# Each fixture's f() is a call numpy always rejects; the static error
# must be backed by the runtime one.
NUMPY_REJECTS = [
    "bad_rot90_same_axes",
    "bad_flip_dup_axis",
    "bad_squeeze_dup_axis",
    "bad_gradient_dup_axis",
    "bad_roll_shift_len",
    "bad_repeat_list_len",
    "bad_repeat_flat_len",
    "bad_norm_ord_rank",
    "bad_norm_ord_fro",
    "bad_norm_fro_display",
    "bad_partition_kth",
    "bad_argpartition_kth",
    "bad_take_index_oob",
    "bad_take_flat_oob",
    "bad_matmul_scalar",
    "bad_matmul_0d",
    "bad_convolve_empty",
    "bad_correlate_empty",
    "bad_huge_dim",
    "bad_sum_dup_axis",
]


@pytest.mark.parametrize("name", NUMPY_REJECTS)
def test_numpy_rejects_at_runtime(name: str) -> None:
    f = runpy.run_path(str(FIXTURES / f"{name}.py"))["f"]
    with pytest.raises((ValueError, IndexError)):
        f()


def test_rot90_same_axes() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_rot90_same_axes.py"),
        "rot90 axes must be different (got (2, -1)",
        "(2, 3, 4)",
    )


def test_flip_duplicate_axis() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_flip_dup_axis.py"),
        "flip has duplicate axis -2 in (0, -2)",
        "(3, 4)",
    )


def test_squeeze_duplicate_axis() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_squeeze_dup_axis.py"),
        "squeeze has duplicate axis -2 in (1, -2)",
        "(2, 1, 3)",
    )


def test_gradient_duplicate_axis() -> None:
    assert_rank_mismatch(
        run_mypy(FIXTURES / "bad_gradient_dup_axis.py"),
        "gradient has duplicate axis 0 in (0, 0)",
        '"gradient"',
    )


def test_roll_shift_length_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_roll_shift_len.py"),
        "roll shift has 2 entries for 3 axes",
        "shift (1, 2), axis (0, 1, 2)",
    )


def test_repeat_list_length_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_repeat_list_len.py"),
        "repeat repeats has 3 entries for axis 0 of size 2",
        "(2, 3)",
    )


def test_repeat_flat_length_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_repeat_flat_len.py"),
        "repeat repeats has 2 entries for the flattened size 6",
    )


def test_norm_ord_rank_mismatch() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_norm_ord_rank.py"),
        "linalg.norm with ord=2 reduces 3 dimensions",
        "(2, 3, 4)",
    )


def test_norm_fro_on_one_axis() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_norm_ord_fro.py"),
        "linalg.norm ord='fro' is a matrix norm and needs 2 axes, got 1",
        "(2, 3, 4)",
    )


def test_norm_fro_display_on_one_axis() -> None:
    # Inline "fro" with a single axis is a matrix-norm misuse (issue #148):
    # the signature hook widens ord/axis so the function hook's targeted
    # [numty-axis] error survives instead of overload spam.
    assert_single_error(
        run_mypy(FIXTURES / "bad_norm_fro_display.py"),
        "linalg.norm ord='fro' is a matrix norm and needs 2 axes, got 1",
        "(2, 3, 4)",
    )


def test_partition_kth_out_of_bounds() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_partition_kth.py"),
        "partition kth 4 is out of bounds for axis -1 of size 4",
    )


def test_argpartition_kth_out_of_bounds() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_argpartition_kth.py"),
        "argpartition kth -5 is out of bounds for axis 1 of size 4",
    )


def test_take_index_out_of_bounds() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_index_oob.py"),
        "take index 7 is out of bounds for axis 1 of size 4",
    )


def test_take_flat_index_out_of_bounds() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_take_flat_oob.py"),
        "take index 12 is out of bounds for the flattened size 12",
    )


def test_matmul_scalar_operand() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_scalar.py"),
        "matmul operand 1 has no dimensions (a scalar float)",
    )


def test_matmul_0d_operand() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_0d.py"),
        "matmul operand 0 has no dimensions (a 0-d array)",
    )


def test_argmax_of_an_array_with_no_elements() -> None:
    # With no axis numty reported nothing, and with keepdims=True mypy put
    # `No overload variant` in place of the report. numpy raises ValueError.
    result = run_mypy(FIXTURES / "bad_argmax_empty.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 14, 15, 16], errors
    assert all(len(v) == 1 and v[0].endswith("[numty-shape]") for v in errors.values()), errors
    assert "argmax has no value for an axis with no elements (shape (0,))" in errors[12][0]
    assert "argmin has no value for an axis with no elements (shape (3, 0))" in errors[13][0]
    assert "nanargmax has no value" in errors[14][0]
    got = reveals_by_line(result)
    assert got[17] == '"numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]"', got
    assert got[18].startswith(f'"{_ND}[tuple[Literal[1]], numpy.dtype[numpy.signedinteger'), got
    assert _run_fixture("bad_argmax_empty.py") == ["ValueError"] * 5


def test_convolve_empty_operand() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_convolve_empty.py"),
        "convolve first array argument cannot be empty",
        "(0,) and (3,)",
    )


def test_correlate_empty_operand() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_correlate_empty.py"),
        "correlate second array argument cannot be empty",
        "(3,) and (0,)",
    )


def test_negative_dims_rejected() -> None:
    # np.zeros(-1) and the rest gave a shape with a negative size; numpy
    # raises "negative dimensions are not allowed".
    result = run_mypy(FIXTURES / "bad_negative_dims.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == list(range(8, 15)), result.stdout
    assert all(len(v) == 1 and "negative dimensions are not allowed" in v[0] for v in errors.values()), errors
    assert errors[9][0].endswith("(shape (2, -1))  [numty-shape]"), errors
    assert reveals_by_line(result)[15] == f'"{_ND}[tuple[Literal[0], Literal[2]], {_F64}]"', result.stdout
    assert _run_fixture("bad_negative_dims.py") == ["ValueError"] * 7


def test_shape_arguments_report_a_negative_size() -> None:
    # These kept the stubs' answer without a report, which would have
    # failed the stubs' overloads; the report now goes past mypy's trial.
    result = run_mypy(FIXTURES / "bad_shape_arg_negative.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 and "negative dimensions are not allowed" in v[0] for v in errors.values()), errors
    assert errors[12][0].endswith("(shape (-3, 2))  [numty-shape]"), errors
    assert "tuple[Literal[2], Literal[2], Literal[3]]" in reveals_by_line(result)[14], result.stdout
    assert _run_fixture("bad_shape_arg_negative.py") == ["ValueError"] * 5


def test_rand_and_randn_report_a_negative_size() -> None:
    # np.random.rand(-1, 3) kept the stubs' answer without a report, while
    # a sampler's size= and np.zeros already reported a negative size.
    result = run_mypy(FIXTURES / "bad_rand_negative.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [8, 9, 10], result.stdout
    assert all(len(v) == 1 and "negative dimensions are not allowed" in v[0] for v in errors.values()), errors
    assert errors[9][0].endswith("(shape (2, -3))  [numty-shape]"), errors
    assert reveals_by_line(result)[12] == f'"{_ND}[tuple[Literal[0], Literal[2]], {_F64}]"', result.stdout
    assert _run_fixture("bad_rand_negative.py") == ["ValueError"] * 3 + ["(0, 2)"]


def test_indices_from_report_input_numpy_refuses() -> None:
    # diag_indices_from of sizes that differ and tril/triu_indices_from of
    # another rank kept the stubs' answer without a report; numpy raises.
    result = run_mypy(FIXTURES / "bad_indices_from.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 14, 17, 18], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "diag_indices_from needs all dimensions of equal length, got shape (2, 3)" in errors[13][0], result.stdout
    assert "got shape (2, 2, 3)" in errors[14][0], result.stdout
    assert "tril_indices_from needs a 2-d array, got shape (3,)" in errors[17][0], result.stdout
    assert "triu_indices_from needs a 2-d array, got shape (2, 2, 2)" in errors[18][0], result.stdout
    assert _run_fixture("bad_indices_from.py") == ["ValueError"] * 4


def test_compress_reports_a_condition_or_axis_numpy_refuses() -> None:
    # A condition that is not 1-D, a literal True past the axis and an axis
    # out of range kept the stubs' answer without a report, since a report
    # failed each of the stubs' overloads; numpy raises for each.
    result = run_mypy(FIXTURES / "bad_compress_inputs.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11, 12, 13], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    assert "compress condition must be 1-dimensional, got shape (2, 2)" in errors[9][0], result.stdout
    assert "compress condition keeps index 2, out of range for axis 0 with size 2 (shape (2, 3))" in errors[10][0]
    assert "compress axis 3 is out of range for 2 dimensions (shape (2, 3))" in errors[11][0], result.stdout
    assert "compress axis -3 is out of range for 2 dimensions (shape (2, 3))" in errors[12][0], result.stdout
    assert "keeps index 6, out of range for the flattened array with size 6" in errors[13][0], result.stdout
    runtime = ["ValueError", "IndexError", "AxisError", "AxisError", "IndexError"]
    assert _run_fixture("bad_compress_inputs.py") == runtime


def test_huge_dim_rejected() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_huge_dim.py"),
        "dimension 1000000000000000000000000000000 exceeds the maximum "
        "allowed dimension 9223372036854775807",
    )


def test_sum_duplicate_axis() -> None:
    # Issue #148: duplicate-axis names op, tuple and shape (take/split/squeeze form).
    assert_single_error(
        run_mypy(FIXTURES / "bad_sum_dup_axis.py"),
        "sum has duplicate axis -2 in (0, -2)",
        "(3, 4)",
    )


def test_negative_dims_are_refused_in_every_spelling() -> None:
    # `F64[-1]` was refused, but the same size spelled `"2-3"`, `"-1"`
    # or `Literal[-1]` went through as a dim of -1 (found by fuzzing
    # the string-dim parser against Python's own arithmetic).
    result = run_mypy(FIXTURES / "bad_f64_negative.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert [line.split(": error: ")[1] for line in errors] == [
        "F64 dim -1 is negative; a size cannot be below 0  [numty-annotation]",
        "F64 dim -1 is negative; a size cannot be below 0  [numty-annotation]",
        "F64 dim -1 is negative; a size cannot be below 0  [numty-annotation]",
        "F64 dim -time-1 is negative for every size; a size cannot be below 0"
        "  [numty-annotation]",
    ], result.stdout
    assert [int(line.split(":")[1]) for line in errors] == [8, 11, 14, 17]


# Error codes (#66): each kind of numty diagnostic carries its own code, a
# sub-code of misc, so it can be silenced or selected on its own while old
# `ignore[misc]` / `disable_error_code = misc` setups keep working.
@pytest.mark.parametrize(
    ("fixture", "code"),
    [
        ("bad_matmul_inner.py", "numty-shape"),
        ("bad_concat_dim.py", "numty-shape"),
        ("bad_where_broadcast.py", "numty-broadcast"),
        ("bad_f64_conflict.py", "numty-callsite"),
        ("bad_min_axis.py", "numty-axis"),
        ("bad_index_range.py", "numty-axis"),
        ("bad_bail_code.py", "numty-bail"),
        ("bad_f64_empty.py", "numty-annotation"),
    ],
)
def test_error_code_tagged(fixture: str, code: str) -> None:
    assert_single_error(run_mypy(FIXTURES / fixture), f"  [{code}]")


def test_broadcast_operator_error_code() -> None:
    # Issue #148: single [numty-broadcast] error, no [operator] duplicate.
    assert_single_error(
        run_mypy(FIXTURES / "bad_broadcast.py"),
        "broadcast shapes disagree",
        "  [numty-broadcast]",
    )


def test_no_numty_error_falls_back_to_misc() -> None:
    # One run over every bad fixture: no diagnostic is left on the default
    # misc code (none of the fixtures trips a mypy-core misc error).
    result = run_mypy(*sorted(FIXTURES.glob("bad_*.py")))
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert errors, result.stdout
    assert not [line for line in errors if line.endswith("[misc]")], result.stdout


def test_bail_fixture_runs_cleanly() -> None:
    # Runtime oracle: the bail is on correct code.
    assert _run_fixture("bad_bail_code.py") == ["(2, 3)"]


def test_disable_bail_keeps_real_errors() -> None:
    flags = ("--disable-error-code", "numty-bail")
    result = run_mypy(FIXTURES / "bad_bail_code.py", flags=flags)
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout, result.stdout
    assert_single_error(
        run_mypy(FIXTURES / "bad_matmul_inner.py", flags=flags),
        "matmul inner dimensions disagree",
        "  [numty-shape]",
    )


def test_disable_misc_still_covers_numty_codes() -> None:
    # Backward compatibility: misc is the parent code of every numty code.
    for fixture in ("bad_bail_code.py", "bad_matmul_inner.py"):
        result = run_mypy(FIXTURES / fixture, flags=("--disable-error-code", "misc"))
        assert result.returncode == 0, result.stdout
        assert "error:" not in result.stdout, result.stdout


def test_targeted_ignores() -> None:
    # ignore[numty-bail] and ignore[misc] silence the bails, ignore[misc]
    # silences the shape error, ignore[numty-bail] does not.
    result = run_mypy(FIXTURES / "bad_ignore_codes.py")
    assert_single_error(result, ":14: error: matmul inner dimensions disagree", "[numty-shape]")
    assert 'Error code "numty-shape" not covered by "type: ignore[numty-bail]"' in (
        result.stdout
    ), result.stdout


def test_every_plugin_fail_site_passes_an_error_code() -> None:
    # Static guard: fixtures only reach some fail sites, so check them all
    # in the source. A new ctx.api.fail without code= would print [misc].
    # Scan every .py under numty_plugin/ so Phase 2 leaf moves (_*.py)
    # never silently drop coverage. Floor pinned at 232 (233 on the
    # monolith, minus one for issue #217: the broadcast check moved
    # before dtype promotion, so the datetime path no longer needs its
    # own duplicate broadcast fail) so a lost site or missed file fails
    # loudly.
    import ast

    plugin_dir = ROOT / "numty_plugin"
    files = sorted(
        p for p in plugin_dir.rglob("*.py") if "__pycache__" not in p.parts
    )
    assert files, f"no .py files found under {plugin_dir} - glob broken?"
    assert plugin_dir / "__init__.py" in files, "scan must include __init__.py"
    sites: list[tuple[Path, ast.Call]] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        sites += [
            (path, node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fail"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "api"
        ]
    # Calls to the shared axis checks (issue #323) report with their own
    # code, so each counts as a site.
    shared = sum(
        1
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {"_fail_axis", "_check_axis", "_validate_axes", "_fail_duplicate_axis"}
    )
    total = len(sites) + shared
    assert total > 100, total
    assert total >= 232, f"fail-site total dropped: {total} < 232"
    missing = [
        f"{path.relative_to(plugin_dir)}:{n.lineno}"
        for path, n in sites
        if not any(k.arg == "code" for k in n.keywords)
    ]
    assert not missing, f"ctx.api.fail without code= at {missing}"


def test_flexarray_portable_fixture_under_mypy() -> None:
    # Same fixture test_ty.py runs under ty: both checkers flag exactly
    # the `# BUG` lines, so the FlexArray spelling is safe in a dual gate.
    fixture = FIXTURES / "flex_portable.py"
    bugs = [
        i for i, line in enumerate(fixture.read_text().splitlines(), 1)
        if "# BUG" in line
    ]
    result = run_mypy(fixture, flags=("--warn-unused-ignores",))
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert [int(e.split(":")[1]) for e in errors] == bugs, result.stdout


def test_numpy_twins_keep_stub_types() -> None:
    # np.ma / np.emath / numpy.matlib share names with the ndarray API;
    # exact-fullname dispatch leaves their MaskedArray, complex and
    # matrix stub types alone (issue #59).
    result = run_mypy(FIXTURES / "numpy_twins_ok.py")
    assert result.returncode == 0, result.stdout
    assert _run_fixture("numpy_twins_ok.py") == [
        "[False, True, False] [1.0, 0.0, 3.0] 2",
        "MaskedArray (4, 3) False",
        "False 6",
        "(3, 2)",
        "complex128 complex128",
        "matrix (1, 3)",
    ]


def test_matlib_zeros_is_not_a_vector() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_matlib_vector.py"),
        "Incompatible types in assignment",
        'expression has type "matrix[tuple[int, int], dtype[float64]]"',
    )


def test_issue145_flatten_pin_ok() -> None:
    # Issue #145: method flatten paths (cumsum/cumprod axis=None, ravel,
    # flatten) pinned to the literal total like the function forms, and
    # the implicit string-spec local pin reuses the signature's dims.
    result = run_mypy(FIXTURES / "issue145_flatten_pin_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f64_12 = '"numpy.ndarray[tuple[Literal[12]], numpy.dtype[numpy.float64]]"'
    for line in (28, 29, 30, 31, 32, 33, 34):
        assert notes[line] == f64_12, result.stdout
    assert notes[39] == (
        '"numpy.ndarray[tuple[batch, out], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert notes[40] == (
        '"numpy.ndarray[tuple[batch, out], numpy.dtype[numpy.float64]]"'
    ), result.stdout
    assert _run_fixture("issue145_flatten_pin_ok.py") == ["ok"]


# README showcase: the opening examples are these fixtures verbatim, so
# the first thing a reader sees is pinned like everything else.


def test_showcase_plain_numpy_two_bugs() -> None:
    fixture = FIXTURES / "bad_showcase_plain.py"
    # The point of the example: no numty import, no annotation.
    source = fixture.read_text(encoding="utf-8")
    assert "import numty" not in source and "from numty" not in source
    assert "def " not in source and ": np." not in source
    result = run_mypy(fixture)
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 2, result.stdout
    assert errors[0].endswith(
        ":13: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]"
    ), result.stdout
    assert errors[1].endswith(
        ":17: error: true_divide shapes disagree: broadcast shapes disagree at "
        "trailing axis 0: 10 vs 64 (shapes (64, 10) vs (64,))  [numty-broadcast]"
    ), result.stdout


def test_showcase_attention_clean_and_runs() -> None:
    result = run_mypy(FIXTURES / "showcase_attention_ok.py")
    assert result.returncode == 0, result.stdout
    reveals = reveals_by_line(result)
    assert list(reveals) == [25], result.stdout
    assert "tuple[batch, heads, seq, seq]" in reveals[25], result.stdout
    assert _run_fixture("showcase_attention_ok.py") == ["(2, 4, 7, 16)"]


def test_showcase_attention_returning_weights() -> None:
    assert_single_error(
        run_mypy(FIXTURES / "bad_showcase_attention.py"),
        "Incompatible return value",
        "tuple[batch, heads, seq, seq]",
        "tuple[batch, heads, seq, dim]",
    )


def test_showcase_algebra_formulas() -> None:
    result = run_mypy(FIXTURES / "bad_showcase_algebra.py")
    reveals = reveals_by_line(result)
    golden = {
        25: "tuple[batch, time-1]",
        26: "tuple[batch, time//2+1]",
        27: "tuple[batch, time-4, Literal[5]]",
        28: "tuple[batch, time+4]",
        29: "tuple[batch, 2*time]",
        30: "tuple[batch, chan*height*width]",
        31: "tuple[batch]",
        32: "tuple[batch, time-1]",
    }
    assert sorted(reveals) == sorted(golden), result.stdout
    for line, shape in golden.items():
        assert f"ndarray[{shape}, " in reveals[line], (line, result.stdout)
    assert "numpy.complex128" in reveals[26], result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert errors[0].endswith(
        ":33: error: broadcast shapes disagree at trailing axis 0: time-1 vs time "
        "(shapes (batch, time-1) vs (batch, time))  [numty-broadcast]"
    ), result.stdout


def test_rebind_allow_redefinition_ok() -> None:
    # Issue #162: ordinary rebinds need allow_redefinition=True; with it
    # the solver stays precise (reduction/transpose/reshape, if/else
    # union with per-member matmul). The loop accumulator is the known
    # weak spot: union plus the stubs fallback, so matmul on it is Any.
    result = run_mypy(
        FIXTURES / "rebind_allow_ok.py", flags=("--allow-redefinition",)
    )
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    iu = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        22: f'"numpy.ndarray[tuple[batch], {f64}]"',
        28: f'"numpy.ndarray[tuple[Literal[3], Literal[4]], {f64}]"',
        30: f'"numpy.ndarray[tuple[Literal[4], Literal[3]], {f64}]"',
        32: f'"numpy.ndarray[tuple[Literal[12]], {iu}]"',
        34: f'"numpy.ndarray[tuple[Literal[3], Literal[4]], {iu}]"',
        38: f'"numpy.ndarray[tuple[Literal[0], Literal[3]], {f64}] | numpy.ndarray[tuple[Literal[1], Literal[3]], {f64}] | numpy.ndarray[tuple[Any, ...], numpy.dtype[Any]]"',  # noqa: E501
        46: f'"numpy.ndarray[tuple[Literal[3], Literal[4]], {f64}] | numpy.ndarray[tuple[Literal[5], Literal[4]], {f64}]"',  # noqa: E501
        47: f'"numpy.ndarray[tuple[Literal[3], Literal[2]], {f64}] | numpy.ndarray[tuple[Literal[5], Literal[2]], {f64}]"',  # noqa: E501
    }, result.stdout
    assert _run_fixture("rebind_allow_ok.py") == [
        "(5,)",
        "(4, 3)",
        "(3, 4)",
        "(3, 3)",
        "(3, 2)",
        "(5, 2)",
    ]


def test_rebind_strict_fails() -> None:
    # Same file under default flags: each rebind is an [assignment]
    # error (plus the return-value follow-on), documenting why the flag
    # is recommended.
    result = run_mypy(FIXTURES / "rebind_allow_ok.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 6, result.stdout
    assert sum("[assignment]" in line for line in errors) == 5, result.stdout
    assert sum("Incompatible return value" in line for line in errors) == 1, (
        result.stdout
    )


def test_ok_fixtures_clean_under_allow_redefinition() -> None:
    # Issue #162: every *_ok fixture stays clean with the flag (one
    # mypy run, not one subprocess per file).
    ok_files = sorted(FIXTURES.glob("*_ok.py"))
    assert ok_files, "no *_ok fixtures found"
    result = run_mypy(*ok_files, flags=("--allow-redefinition", *NAMES_OFF))
    assert result.returncode == 0, result.stdout
    # With numty-names on (the default, issue 327) the only errors are
    # the names reports these fixtures pin for two different sizes that
    # meet on purpose (their tests check the names-off mode as well).
    result = run_mypy(*ok_files, flags=("--allow-redefinition",))
    names_lines: dict[str, list[int]] = {}
    for line in result.stdout.splitlines():
        if ": error:" in line:
            assert line.endswith("[numty-names]"), result.stdout
            path, number = line.split(":")[:2]
            names_lines.setdefault(Path(path).name, []).append(int(number))
    assert names_lines == {
        "dot18_ok.py": [24],
        "index_clip_ok.py": [23, 28],
        "index_pos_ok.py": [19],
        "mask_count_ok.py": [14],
        "own_size_offset_loop_ok.py": [17, 22, 24],
        "unknown_broadcast_ok.py": [34, 36, 37],
    }, result.stdout


def test_sklearn_clean_under_allow_redefinition() -> None:
    # Issue #162: sklearn dogfood stays precise with the flag; gnb keeps
    # its ?U length (the rebind split from #163 is flag-proof).
    pytest.importorskip("sklearn")
    for name in ("sklearn_ridge.py", "sklearn_nmf.py", "sklearn_normalize.py"):
        result = run_mypy(FIXTURES / name, flags=("--allow-redefinition",))
        assert result.returncode == 0, result.stdout
    result = run_mypy(FIXTURES / "sklearn_gnb.py", flags=("--allow-redefinition",))
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert "tuple[n_samples, ?U" in errors[0] and "[return-value]" in errors[0], result.stdout


def test_any_dim_arithmetic_keeps_rank() -> None:
    # Issue 249: an `Any` dim (tuple[Any]) is a known rank. A binary
    # operation keeps the rank and the dtype; an axis that is not provable
    # is a fresh unknown, as with a plain `int` dim.
    result = run_mypy(FIXTURES / "any_dim_arith_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]"
    for line in (17, 19, 29):
        assert notes[line] == f'"numpy.ndarray[tuple[?U@{line}], {f64}]"', result.stdout
    # Issue 333: a name against an `Any` dim keeps the name.
    assert notes[18] == f'"numpy.ndarray[tuple[N], {f64}]"', result.stdout
    for line in (20, 21):
        assert notes[line] == f'"numpy.ndarray[tuple[Literal[3], N], {f64}]"', result.stdout
    assert notes[22] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.bool[bool]]]"', result.stdout
    assert notes[23] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    assert notes[28] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    # The result of the call keeps its rank in the next operations.
    assert notes[30] == f'"numpy.ndarray[tuple[?U@30c], {f64}]"', result.stdout


def test_object_array_element_is_any() -> None:
    # Issue 250: an element of an object array is the Python object that
    # the array holds. Its type is Any, as in the numpy stubs.
    result = run_mypy(FIXTURES / "object_element_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    for line in (13, 16, 17, 19, 20):
        assert notes[line] == '"Any"', result.stdout
    assert notes[18] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.object_]]"', result.stdout
    assert notes[21] == '"numpy.float64"', result.stdout


def test_stack_error_names_the_provable_axis() -> None:
    # Issue 251: (?, 3) with (?, 4) differs at axis 1. Two dynamic dims
    # are not a provable difference, and alone they give no error.
    result = run_mypy(FIXTURES / "bad_stack_int_leading.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1, result.stdout
    assert ":7:" in errors[0], result.stdout
    # Issue 266: without the stack axis, the form of the concatenate message.
    assert "stack dimension 1 differs: 3 vs 4 (shapes (?, 3) vs (?, 4))  [numty-shape]" in errors[0], (
        result.stdout
    )
    notes = reveals_by_line(result)
    assert notes[8].startswith('"numpy.ndarray[tuple[Literal[2], ?U@8, Literal[3]]'), result.stdout


def test_union_operator_broadcast_mismatch() -> None:
    # Issue 252: with an array union as the right operand, mypy calls the
    # reflected method on the union and no ndarray hook runs. The mismatch
    # is reported for each operator, once per line.
    result = run_mypy(FIXTURES / "bad_union_operator_broadcast.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    by_line: dict[int, list[str]] = {}
    for text in errors:
        by_line.setdefault(int(text.split(":")[1]), []).append(text)
    assert sorted(by_line) == [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 29], result.stdout
    for line in range(16, 26):
        assert len(by_line[line]) == 1, result.stdout
        assert "[numty-broadcast]" in by_line[line][0], result.stdout
        assert "N-1 vs N (shapes (N-1,) vs (N,))" in by_line[line][0], result.stdout
    assert "true_divide shapes disagree" in by_line[21][0], result.stdout
    # Issue 265: one error for the line, for the first member that fits none.
    assert len(by_line[29]) == 1, result.stdout
    assert "3 vs 5" in by_line[29][0], result.stdout


def test_union_operator_no_false_error() -> None:
    # Issue 252: a left operand that fits one member of the union is not
    # an error (the same union on both sides).
    result = run_mypy(FIXTURES / "union_operator_ok.py")
    assert result.returncode == 0, result.stdout


def test_union_eq_ne_broadcast_mismatch() -> None:
    # Issue 255: for `==` and `!=` mypy names the reflected call on a union
    # "__eq__ of _ArrayOrScalarCommon", the class that defines the method.
    result = run_mypy(FIXTURES / "bad_union_eq_broadcast.py")
    assert result.returncode == 1, result.stdout
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 5, result.stdout
    for line, text in zip((11, 12, 13, 14, 15), errors):
        assert f":{line}:" in text and "[numty-broadcast]" in text, result.stdout


def test_union_operator_result_is_solved() -> None:
    # Issue 256: a valid operator with an array union as the right operand
    # has the union of the solved results, not the stub answer.
    result = run_mypy(FIXTURES / "union_operator_result_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    nb = "numpy._typing._nbit_base."
    f64 = "numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]"
    f32 = f"numpy.ndarray[tuple[N], numpy.dtype[numpy.floating[{nb}_32Bit]]]"
    boolean = '"numpy.ndarray[tuple[N], numpy.dtype[numpy.bool[bool]]]"'
    for line in (15, 16, 17, 18, 19):
        assert notes[line] == f'"{f64} | {f32}"', result.stdout
    for line in (20, 21, 22):
        assert notes[line] == boolean, result.stdout
    for line in (23, 24, 25):
        assert notes[line] == f'"{f64}"', result.stdout
    assert notes[26] == (
        f'"numpy.ndarray[tuple[N], numpy.dtype[numpy.signedinteger[{nb}_64Bit]]]'
        f' | numpy.ndarray[tuple[N], numpy.dtype[numpy.signedinteger[{nb}_32Bit]]]"'
    ), result.stdout
    assert notes[27] == f'"{f64} | {f32}"'.replace("tuple[N]", "tuple[N-1]"), result.stdout
    # Only the members that fit: (3,) with (4,) is not in the result.
    assert notes[31] == (
        '"numpy.ndarray[tuple[Literal[3]], numpy.dtype[numpy.float64]]'
        ' | numpy.ndarray[tuple[Literal[4]], numpy.dtype[numpy.float64]]"'
    ), result.stdout


def test_any_dim_keeps_rank_in_ufuncs() -> None:
    # Issue 257: true division, np.where and the ufuncs read a shape with
    # an `Any` dim, as `+ - *` do since issue 249.
    result = run_mypy(FIXTURES / "any_dim_ufunc_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]"
    # Issue 333: the name of `c` is kept against the `Any` dim.
    for line in (12, 14, 15, 16, 21):
        assert notes[line] == f'"numpy.ndarray[tuple[N], {f64}]"', result.stdout
    for line in (13, 17, 18, 19, 20):
        assert notes[line] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    assert notes[22] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.bool[bool]]]"', result.stdout


def test_any_dim_keeps_rank_outside_broadcast() -> None:
    # Issue 259: np.take, the items of np.stack and np.concatenate, and the
    # reductions read a shape with an `Any` dim, as with a plain `int` dim.
    result = run_mypy(FIXTURES / "any_dim_readers_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]"
    intp = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit | numpy._typing._nbit_base._64Bit]]"
    assert notes[14] == f'"numpy.ndarray[tuple[Literal[2]], {f64}]"', result.stdout
    assert notes[15] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    for line in (16, 17, 25):
        assert notes[line] == f'"numpy.ndarray[tuple[Literal[2], ?U@{line}], {f64}]"', result.stdout
    for line in (18, 19):
        assert notes[line] == f'"numpy.ndarray[tuple[?U@{line}], {f64}]"', result.stdout
    assert notes[20] == f'"numpy.ndarray[tuple[Any], {intp}]"', result.stdout
    assert notes[21] == f'"numpy.ndarray[tuple[Any, Any], {f64}]"', result.stdout
    assert notes[22] == f'"numpy.ndarray[tuple[Any], {intp}]"', result.stdout
    assert notes[23] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    assert notes[24] == f'"numpy.ndarray[tuple[Any], {f64}]"', result.stdout
    assert notes[26] == f'"numpy.ndarray[tuple[int], {intp}]"', result.stdout


def _errors_by_line(result: "subprocess.CompletedProcess[str]") -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for text in result.stdout.splitlines():
        if ": error:" in text:
            out.setdefault(int(text.split(":")[1]), []).append(text)
    return out


def test_squeeze_of_a_named_axis_drops_it() -> None:
    # Issue 406: `np.squeeze(out, axis=2)` on (P, M, K) was `ndarray[Any, Any]`.
    # The call runs only when K is 1, and the result is then (P, M).
    result = run_mypy(FIXTURES / "squeeze_named_axis.py")
    got = {
        line: note.split("numpy.ndarray[")[1].split(", numpy.dtype")[0]
        for line, note in reveals_by_line(result).items()
    }
    assert got == {
        14: "tuple[P, K]",
        15: "tuple[P, M]",
        16: "tuple[P, M]",
        17: "tuple[M]",
        18: "tuple[P, M, K]",
        19: "tuple[Any, ...]",
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 24], errors
    assert "squeeze axis 0 has size 2, not 1" in errors[19][0], errors
    assert errors[24][0].endswith("[return-value]"), errors


def test_apply_along_axis_puts_the_result_where_the_axis_was() -> None:
    # Issue 412: `np.apply_along_axis` was `ndarray[Any, Any]`.
    result = run_mypy(FIXTURES / "apply_along_axis_shapes.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[B, N, N], {f64}" in got[18], result.stdout
    assert f"numpy.ndarray[tuple[B, B, N], {f64}" in got[19], result.stdout
    assert "numpy.ndarray[tuple[B], numpy.dtype[numpy.signedinteger[" in got[20], result.stdout
    assert f"numpy.ndarray[tuple[B, Literal[2], N], {f64}" in got[21], result.stdout
    # Extra arguments for func1d: left to the stubs.
    assert "numpy.ndarray[Any, Any]" in got[22], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23, 24, 25], errors
    # One error each: no `No overload variant` with it.
    assert errors[23] == [errors[23][0]] and errors[23][0].endswith(
        "apply_along_axis axis 2 is out of range for 2 dimensions (shape (B, N))  [numty-axis]"
    ), errors
    assert errors[24] == [errors[24][0]] and "axis -3 is out of range" in errors[24][0], errors
    assert '"ndarray[tuple[B, B, N], dtype[float64]]"' in errors[25][0], errors
    # numpy's rule: the axis is replaced by the shape of each result.
    assert _run_fixture("apply_along_axis_shapes.py") == ["(2, 3, 3)", "(2, 2, 3)", "(2,)", "(2, 2, 3)"]


def test_interp_has_the_shape_of_x() -> None:
    # Issue 406: `np.interp` was `Any`, and xp against fp was not compared.
    result = run_mypy(FIXTURES / "interp_shapes.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[K], {f64}" in got[15], result.stdout
    assert got[16].endswith('"numpy.float64"'), result.stdout
    assert f"numpy.ndarray[tuple[T, M], {f64}" in got[17], result.stdout
    # A complex fp gives a complex result: left to the stubs.
    assert got[18].endswith('"Any"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20, 23], errors
    assert errors[19][0].endswith("interp xp and fp (shapes (T,) vs (M,)): T and M are different names  [numty-names]")
    assert errors[20][0].endswith("interp xp and fp must have the same length (shapes (3,) vs (4,))  [numty-shape]")
    assert len(errors[23]) == 2 and all(e.endswith("[numty-names]") for e in errors[23]), errors
    assert _run_fixture("interp_shapes.py") == ["(2, 5) float64"]


def test_interp_reports_empty_sample_points() -> None:
    # An empty xp kept the answer without a report; numpy raises
    # ValueError ("array of sample points is empty") for an x that holds a
    # value, and returns an empty answer for an empty x.
    result = run_mypy(FIXTURES / "bad_interp_empty.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [9, 10, 11], result.stdout
    assert all(len(v) == 1 for v in errors.values()), result.stdout
    for line in (9, 10, 11):
        assert "interp needs at least one sample point, got xp of shape (0,)  [numty-shape]" in errors[line][0], (
            result.stdout
        )
    assert _run_fixture("bad_interp_empty.py") == ["ValueError"] * 3 + ["(0,) (2, 0)"]


def test_interp_reports_xp_and_fp_that_are_not_1d() -> None:
    # numpy raises ValueError for an xp or fp of any rank but 1; numty kept
    # the stubs' answer without a report.
    result = run_mypy(FIXTURES / "bad_interp_rank.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 14, 15], errors
    assert errors[12][0].endswith("interp xp must be 1-dimensional, got shape (N, 3)  [numty-shape]")
    assert errors[13][0].endswith("interp fp must be 1-dimensional, got shape (N, 3)  [numty-shape]")
    assert errors[14][0].endswith("interp xp must be 1-dimensional, got shape ()  [numty-shape]")
    assert errors[15][0].endswith("interp xp must be 1-dimensional, got shape (1, 2)  [numty-shape]")
    assert "numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]" in reveals_by_line(result)[16]
    assert _run_fixture("bad_interp_rank.py") == ["ValueError"] * 4


def test_samplers_with_a_size_have_that_shape() -> None:
    # Issue 412: `rs.chisquare(3.0, size=(m, n))` and its siblings had no
    # shape; only normal, uniform, random and standard_normal were read.
    result = run_mypy(FIXTURES / "rng_sized_samplers.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    for line in (13, 15, 18):
        assert f"numpy.ndarray[tuple[M, N], {f64}" in got[line], result.stdout
    assert f"numpy.ndarray[tuple[M], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[Literal[2], Literal[3]], {f64}" in got[16], result.stdout
    assert f"numpy.ndarray[tuple[N], {f64}" in got[17], result.stdout
    # A dtype= is left to the stubs; with no size the draw has the
    # parameter's shape.
    assert "tuple[Any, ...]" in got[19], result.stdout
    assert f"numpy.ndarray[tuple[N], {f64}" in got[20], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22], errors
    assert all(e.endswith("[numty-names]") for e in errors[22]), errors
    assert _run_fixture("rng_sized_samplers.py") == ["(2, 3)"]


def test_integer_samplers_with_a_size_have_that_shape() -> None:
    # Issue 412: poisson, binomial and the other integer samplers ignored
    # `size=`. The dtype is the stubs': int64 for Generator, the platform
    # long for RandomState.
    result = run_mypy(FIXTURES / "rng_int_samplers.py")
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"
    assert f"numpy.ndarray[tuple[N, M], {i64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[N], {i64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[Literal[4]], {i64}" in got[16], result.stdout
    assert "numpy.ndarray[tuple[N, Literal[3]], numpy.dtype[numpy.signedinteger[" in got[17], result.stdout
    # No size: one draw, the stubs' answer.
    assert got[18].endswith('"int"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22], errors
    assert '"ndarray[tuple[M, N], dtype[float64]]"' in errors[22][0], errors
    assert _run_fixture("rng_int_samplers.py") == ["(2, 3)"]


def test_samplers_with_no_size_have_the_parameters_shape() -> None:
    # Issue 412: `rs.poisson(lam)` and `rng.normal(mu, 1.0)` with array
    # parameters were `Any`: numpy draws one value per element of the
    # parameters' broadcast shape.
    result = run_mypy(FIXTURES / "rng_unsized_samplers.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[M], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[K, M], {f64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[M], {f64}" in got[16], result.stdout
    assert "numpy.ndarray[tuple[M], numpy.dtype[numpy.signedinteger[" in got[17], result.stdout
    assert "numpy.ndarray[tuple[M], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]" in got[18]
    # Scalar parameters are one draw, and a list is left to the stubs.
    assert got[19].endswith('"float"'), result.stdout
    assert "tuple[Any, ...]" in got[20], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 25], errors
    assert errors[21][0].endswith(
        "normal parameters cannot broadcast: broadcast shapes disagree at trailing axis 0: 3 vs 4 "
        "(shapes (3,) vs (4,))  [numty-broadcast]"
    ), errors
    assert '"ndarray[tuple[M], dtype[float64]]"' in errors[25][0], errors
    assert _run_fixture("rng_unsized_samplers.py") == ["(2, 3)", "(4,)"]


def test_r_with_one_item() -> None:
    # Issue 412: `np.r_[[a[0], a[1]]]` and `np.r_[x]` were `Any`: only a
    # tuple of items was read.
    result = run_mypy(FIXTURES / "r_single_item.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[Literal[2], N], {f64}" in got[13], result.stdout
    assert f"numpy.ndarray[tuple[M], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[N, N], {f64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[N+2, N], {f64}" in got[16], result.stdout
    # Rows of two different sizes are not one array: left to the stubs.
    assert got[17].endswith('"Any"'), result.stdout
    assert f"numpy.ndarray[tuple[M, Literal[1]], {f64}" in got[18], result.stdout
    assert _run_fixture("r_single_item.py") == ["(2, 3) (3,) (6, 3) (3, 1)"]


def test_union_matmul() -> None:
    # Issue 261: `@` with an array union as an operand is checked by the
    # matmul rule and solved, with one error and no [operator] error.
    result = run_mypy(FIXTURES / "bad_union_matmul.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 17], result.stdout
    for line, pair in ((12, "N-1 vs N"), (13, "N vs N-1"), (17, "N vs N-1")):
        assert len(errors[line]) == 1, result.stdout
        assert f"matmul inner dimensions disagree: {pair}  [numty-shape]" in errors[line][0], result.stdout
    notes = reveals_by_line(result)
    assert notes[14] == '"numpy.float64"', result.stdout
    assert notes[15] == '"numpy.ndarray[tuple[M], numpy.dtype[numpy.float64]]"', result.stdout
    assert notes[16] == '"numpy.ndarray[tuple[M], numpy.dtype[numpy.float64]]"', result.stdout


def test_union_chained_comparison() -> None:
    # Issue 262: each pair of a chained comparison is checked and solved.
    result = run_mypy(FIXTURES / "bad_union_chained_comparison.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 15], result.stdout
    for line in (12, 13, 15):
        assert len(errors[line]) == 1, result.stdout
        assert "N-1 vs N (shapes (N-1,) vs (N,))  [numty-broadcast]" in errors[line][0], result.stdout
    notes = reveals_by_line(result)
    assert notes[14] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.bool[bool]]]"', result.stdout


def test_union_inplace() -> None:
    # Issue 263: an in-place operator with an array union on the right is
    # an error when no member fits the target.
    result = run_mypy(FIXTURES / "bad_union_inplace.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 14, 16, 18], result.stdout
    for line in (13, 14, 16, 18):
        assert len(errors[line]) == 1, result.stdout
        assert "[numty-broadcast]" in errors[line][0], result.stdout


def test_unpack_shape_mismatch_has_one_error() -> None:
    # Issue 264: a mismatch between Unpack[Ts] shapes has no [operator] error.
    result = run_mypy(FIXTURES / "bad_unpack_operator.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [18, 19, 20, 21], result.stdout
    for line, pair in ((18, "4 vs 3"), (19, "4 vs 3"), (20, "3 vs 4"), (21, "4 vs 3")):
        assert len(errors[line]) == 1, result.stdout
        assert pair in errors[line][0] and "[numty-broadcast]" in errors[line][0], result.stdout


def test_union_operator_one_error_per_line() -> None:
    # Issue 265: one error for the first member of the left operand that
    # fits no member of the right operand.
    result = run_mypy(FIXTURES / "bad_union_one_error.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [16, 17, 18], result.stdout
    for line, pair in ((16, "3 vs 5"), (17, "4 vs 3"), (18, "3 vs 5")):
        assert len(errors[line]) == 1, result.stdout
        assert f": {pair} (shapes" in errors[line][0], result.stdout


def test_stack_messages_have_no_axis_suffix() -> None:
    # Issue 266: the `axis` argument has no effect on a stack mismatch.
    result = run_mypy(FIXTURES / "bad_stack_axis_suffix.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [7, 8], result.stdout
    assert "stack dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (2, 4))  [numty-shape]" in errors[7][0], (
        result.stdout
    )
    assert "stack ranks differ: (2, 3), (2, 3, 1)  [numty-shape]" in errors[8][0], result.stdout


def test_integer_timedelta_bitwise_dtypes() -> None:
    # Issue 267: two np.integer operands have no known dtype; timedelta64
    # divides to int64 (//) and float64 (/); a bitwise operator on integer
    # arrays with no common integer type is an error.
    result = run_mypy(FIXTURES / "bad_integer_timedelta_bitwise.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19, 20, 21, 22, 23, 24], result.stdout
    names = ("bitwise_and", "bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift")
    for line, name in zip((19, 20, 21, 22, 23, 24), names):
        assert len(errors[line]) == 1, result.stdout
        assert f"ufunc '{name}' not supported for int64 with uint64" in errors[line][0], result.stdout
        assert "[numty-broadcast]" in errors[line][0], result.stdout
    notes = reveals_by_line(result)
    nb = "numpy._typing._nbit_base."
    assert notes[15] == '"numpy.ndarray[tuple[N], numpy.dtype[Any]]"', result.stdout
    assert notes[16] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]"', result.stdout
    assert notes[17] == f'"numpy.ndarray[tuple[N], numpy.dtype[numpy.signedinteger[{nb}_64Bit]]]"', result.stdout
    assert notes[18] == '"numpy.ndarray[tuple[N], numpy.dtype[numpy.float64]]"', result.stdout
    # A common integer type exists: no error.
    assert notes[25] == f'"numpy.ndarray[tuple[N], numpy.dtype[numpy.signedinteger[{nb}_64Bit]]]"', result.stdout
    assert notes[26] == f'"numpy.ndarray[tuple[N], numpy.dtype[numpy.unsignedinteger[{nb}_64Bit]]]"', result.stdout


def test_arr_head_ok() -> None:
    # Issue #278: the generic head takes the dtype first, then flat dims
    # like a fixed head: builders with dtype=m.dtype and unary ufuncs
    # keep the dtype TypeVar, call sites solve the concrete dtype.
    result = run_mypy(FIXTURES / "arr_head_ok.py")
    assert result.returncode == 0, result.stdout
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    assert reveals_by_line(result) == {
        24: '"numpy.ndarray[tuple[E, M], numpy.dtype[T]]"',
        25: '"numpy.ndarray[tuple[E, Literal[2]], numpy.dtype[T]]"',
        31: '"numpy.ndarray[tuple[N, M], numpy.dtype[FT]]"',
        32: '"numpy.ndarray[tuple[N, M], numpy.dtype[FT]]"',
        33: '"numpy.ndarray[tuple[N, M], numpy.dtype[FT]]"',
        46: '"numpy.ndarray[tuple[N], numpy.dtype[Any]]"',
        51: f'"numpy.ndarray[tuple[E, M], {f32}]"',
        52: f'"numpy.ndarray[tuple[N, M], {f32}]"',
        53: f'"numpy.ndarray[tuple[E, M], {f32}]"',
        54: f'"numpy.ndarray[tuple[N, M], {f32}]"',
    }, result.stdout
    assert _run_fixture("arr_head_ok.py") == [
        "(2, 3) float32",
        "(2, 2) float32",
        "(2, 3) float32",
        "(2, 3) float32",
        "(2, 3) float32",
        "(2, 3) float32",
        "(2, 3) float32",
        "(2, 3) float32",
        "(2, 2) float32",
        "(2, 3) float32",
        "(2, 3) float32",
    ]


def test_arr_head_wrong_axis() -> None:
    # Issue #278: a result built on the wrong axis is reported, with the
    # dtype variable on both sides.
    assert_single_error(
        run_mypy(FIXTURES / "bad_arr_head.py"),
        'got "ndarray[tuple[E, N], dtype[T]]", expected "ndarray[tuple[E, M], dtype[T]]"',
        line=14,
    )


def test_arr_head_misuse() -> None:
    # Issue #278: a missing dtype, an int-bound dim first, and a literal
    # first all fail loudly with the dtype-first redirect.
    result = run_mypy(FIXTURES / "bad_arr_dtype.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 15, 18], result.stdout
    assert len(errors[12]) == 1 and len(errors[15]) == 1 and len(errors[18]) == 1, result.stdout
    assert "Arr takes a dtype and its dims, e.g. Arr[T, N, M], or Arr[T, ()] for a 0-d array" in errors[12][0], (
        result.stdout
    )
    assert "[numty-annotation]" in errors[12][0], result.stdout
    assert 'Arr takes a dtype as its first argument, but "N" is bound to int' in errors[15][0], (
        result.stdout
    )
    assert "[numty-annotation]" in errors[15][0], result.stdout
    assert "Arr takes a dtype as its first argument" in errors[18][0], result.stdout
    assert "[numty-annotation]" in errors[18][0], result.stdout


def test_any_bound_size_is_stable() -> None:
    # Issue 284: with an argument of unknown rank and a union argument,
    # mypy solved `T` by a join whose order changed from run to run, and
    # about one cold run in four reported `cannot be "object"`. Eight
    # cold runs must all be clean. Two at a time: each cold run reads
    # numpy's stubs from scratch, and eight at once next to the batched
    # runs of the other workers ran a CI runner out of memory.
    from concurrent.futures import ThreadPoolExecutor

    fixture = FIXTURES / "callsite_any_bound_ok.py"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run_mypy(fixture, flags=("--cache-dir", os.devnull)), range(8)))
    for result in results:
        assert result.returncode == 0, result.stdout
        nb = "numpy._typing._nbit_base."
        assert reveals_by_line(result)[17] == (
            f'"numpy.ndarray[tuple[Any, Literal[5]], numpy.dtype[numpy.floating[{nb}_32Bit]]]"'
        ), result.stdout


_NB = "numpy._typing._nbit_base."
_I64 = f"numpy.dtype[numpy.signedinteger[{_NB}_64Bit]]"
_F32 = f"numpy.dtype[numpy.floating[{_NB}_32Bit]]"
_F64 = "numpy.dtype[numpy.float64]"
_BOOL = "numpy.dtype[numpy.bool[bool]]"


def test_namedtuple_method_with_unknown_index() -> None:
    # Issue 274: `block.take(fi)` with an untyped index made the item of
    # the returned NamedTuple `(?U, Any)` and left its fallback `Block[P,
    # Any]`, so passing it on was `"Block[P, Any]"; expected "Block[P, Any]"`.
    result = run_mypy(FIXTURES / "generic_namedtuple_unknown_index_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    block = "tests.fixtures.generic_namedtuple_unknown_index_ok.Block"
    assert notes[27] == f'"tuple[numpy.ndarray[tuple[P, Any], {_F32}], fallback={block}[P, Any]]"', result.stdout
    assert notes[29] == f'"tuple[numpy.ndarray[tuple[P, R], {_F32}], fallback={block}[P, R]]"', result.stdout


def test_property_and_method_own_size_is_unknown() -> None:
    # Issue 276: a size that only the return of a property or a method
    # names is unknown at each read. A property gave the caller's size of
    # the same name, a method gave `Never`.
    result = run_mypy(FIXTURES / "property_own_size.py", flags=NAMES_OFF)
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    # Read through a variable, the size is the object's: two properties
    # declared with `E` have one size (issue 306). A method call chooses
    # a size per call (issue 307).
    assert notes[45] == f'"numpy.ndarray[tuple[?c.E], {_I64}]"', result.stdout
    assert notes[46] == f'"numpy.ndarray[tuple[?c.E], {_I64}]"', result.stdout
    assert notes[47] == f'"numpy.ndarray[tuple[?E@47], {_I64}]"', result.stdout
    # `scores: F64[E]` plus the property broadcasts to `E` (issue 333):
    # the property's size is E or 1 whenever the sum is valid.
    assert notes[48] == f'"numpy.ndarray[tuple[E], {_F64}]"', result.stdout
    # A size of the class is still the caller's.
    assert notes[49] == f'"numpy.ndarray[tuple[E], {_F64}]"', result.stdout
    assert notes[50] == (
        f'"tuple[numpy.ndarray[tuple[E], {_F64}], numpy.ndarray[tuple[?b.E], {_I64}]]"'
    ), result.stdout
    assert notes[51] == f'"numpy.ndarray[tuple[E], {_F64}]"', result.stdout
    assert notes[52] == f'"numpy.ndarray[tuple[E], {_F64}]"', result.stdout
    # By default (numty-names on, issue 327) the property's own size
    # against the caller's E is two different sizes.
    on = _errors_by_line(run_mypy(FIXTURES / "property_own_size.py"))
    assert sorted(on) == [48], on
    assert len(on[48]) == 1 and on[48][0].endswith("E and ?c.E are different names  [numty-names]"), on


def test_int_dims_keep_shape_in_bitwise_and_searchsorted() -> None:
    # Issues 270 and 275: `&` and `|` read a shape with an `int` size,
    # as a comparison does, and `searchsorted` has the shape of its
    # values. Both gave the stubs' rank-less answer, and for the results
    # of a generic call `ndarray[Any, Any]`, which hid a wrong dtype.
    result = run_mypy(FIXTURES / "bad_int_dims_bitwise.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [27, 34], result.stdout
    assert "N-1 vs N (shapes (?, N-1) vs (?, N))  [numty-broadcast]" in errors[27][0], result.stdout
    assert "[return-value]" in errors[34][0] and "numpy.bool" in errors[34][0], result.stdout
    notes = reveals_by_line(result)
    assert notes[17] == f'"numpy.ndarray[tuple[?U@17], {_BOOL}]"', result.stdout
    assert notes[18] == f'"numpy.ndarray[tuple[?U@18, N], {_BOOL}]"', result.stdout
    assert notes[19] == f'"numpy.ndarray[tuple[int, N], {_BOOL}]"', result.stdout
    assert notes[20] == f'"numpy.ndarray[tuple[int, N], {_BOOL}]"', result.stdout
    assert notes[21] == f'"numpy.ndarray[tuple[?U@21], {_I64}]"', result.stdout
    assert notes[22] == f'"numpy.ndarray[tuple[int], {_I64}]"', result.stdout
    assert notes[23] == f'"numpy.ndarray[tuple[int], {_I64}]"', result.stdout
    assert notes[24] == f'"numpy.ndarray[tuple[N], {_I64}]"', result.stdout
    assert notes[25] == f'"numpy.ndarray[tuple[int], {_I64}]"', result.stdout
    assert notes[26] == f'"numpy.ndarray[tuple[N], {_I64}]"', result.stdout
    assert notes[33] == f'"numpy.ndarray[tuple[?U@33, N], {_BOOL}]"', result.stdout


def test_setitem_symbolic_sizes() -> None:
    # Issue 290: an assignment compared sizes only when both were
    # literal, so `out[i] = v[:-1]` was silent and `out[i] + v[:-1]` was
    # an error. Two names, an unknown and an `int` stay silent with
    # numty-names off; by default the first two are names reports.
    result = run_mypy(FIXTURES / "bad_setitem_symbolic.py", flags=NAMES_OFF)
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 14, 15, 16, 18, 19], result.stdout
    expected = {
        13: "cannot assign value of shape (C-1,) into target of shape (C,)",
        14: "broadcast shapes disagree at trailing axis 0: C vs C-1",
        15: "cannot assign value of shape (S-1,) into target of shape (S,)",
        16: "cannot assign value of shape (S, C) into target of shape (S-1, C)",
        18: "cannot assign value of shape (S, C-2) into target of shape (S, C-1)",
        19: "cannot assign value of shape (S-2, C) into target of shape (S-1, C)",
    }
    for line, message in expected.items():
        assert len(errors[line]) == 1, result.stdout
        assert message in errors[line][0] and "[numty-broadcast]" in errors[line][0], result.stdout
    on = _errors_by_line(run_mypy(FIXTURES / "bad_setitem_symbolic.py"))
    assert sorted(on) == [13, 14, 15, 16, 18, 19, 20, 21], on
    assert "S and C are different names  [numty-names]" in on[20][0], on
    assert "?U@21 and C are different names  [numty-names]" in on[21][0], on


def test_container_int_sizes_and_bare_container() -> None:
    # Issue 279: at a call, `int` in a size position of a container of
    # arrays accepts a named or a literal size (NamedTuple, dataclass,
    # Optional, inside a list, a method); an array argument with an
    # `int` size does not stop the container from binding the name; a
    # bare generic NamedTuple of arrays is reported.
    result = run_mypy(FIXTURES / "bad_container_int_sizes.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [53, 64, 66, 67], result.stdout
    assert "Box used bare" in errors[53][0] and "[numty-annotation]" in errors[53][0], result.stdout
    assert '"Data[F, str]"; expected "Data[Any, int]"' in errors[64][0], result.stdout
    assert '"Box[Literal[1]]"; expected "Box[Literal[3]]"' in errors[66][0], result.stdout
    assert '"Box[F]"; expected "Box[Literal[3]]"' in errors[67][0], result.stdout
    notes = reveals_by_line(result)
    assert notes[60] == f'"numpy.ndarray[tuple[int], {_I64}]"', result.stdout
    assert notes[69] == f'"numpy.ndarray[tuple[F], {_F64}]"', result.stdout
    assert notes[70] == f'"numpy.ndarray[tuple[F], {_F64}]"', result.stdout


_ND = "numpy.ndarray"


def test_coverage_batch() -> None:
    # Issue 283: np.array of a list built at runtime or of arrays,
    # broadcast_to with runtime sizes, split at an index array, the
    # dtype of max/min ufunc methods, the dtype a builder is given when
    # every size is a runtime int, and np.histogram.
    result = run_mypy(FIXTURES / "coverage_batch_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[?U@13], {_BOOL}]"',
        14: f'"{_ND}[tuple[?U@14], {_BOOL}]"',
        15: f'"{_ND}[tuple[?U@15], numpy.dtype[numpy.signedinteger[{_NB}_32Bit]]]"',
        16: f'"{_ND}[tuple[Literal[2], N], {_F64}]"',
        17: f'"{_ND}[tuple[N, Literal[2]], {_F64}]"',
        # A comprehension over a two-item tuple has two items (issue 333).
        18: f'"{_ND}[tuple[Literal[2], N], {_F64}]"',
        19: f'"{_ND}[tuple[int, N], {_F64}]"',
        20: f'"{_ND}[tuple[int, int], {_F64}]"',
        # Split at an index array: `int` on the axis (issue 421).
        21: f'"list[{_ND}[tuple[int], {_I64}]]"',
        22: f'"list[{_ND}[tuple[int], {_I64}]]"',
        # one entry per True of `alive`: the count minted on line 21
        23: f'"{_ND}[tuple[?U@21], {_F32}]"',
        24: f'"{_ND}[tuple[N], {_F32}]"',
        25: f'"{_ND}[tuple[N], {_F64}]"',
        26: f'"{_ND}[tuple[N], {_F32}]"',
        27: f'"{_ND}[tuple[int, int], {_BOOL}]"',
        28: f'"{_ND}[tuple[int, int], {_I64}]"',
        29: f'"{_ND}[tuple[int, int], {_F32}]"',
        30: f'"{_ND}[tuple[int, int], {_F64}]"',
        31: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        35: f'"tuple[{_ND}[tuple[Literal[15]], {_I64}], {_ND}[tuple[Literal[16]], {_F64}]]"',
        36: f'"tuple[{_ND}[tuple[Literal[10]], {_I64}], {_ND}[tuple[Literal[11]], {_F64}]]"',
        37: f'"tuple[{_ND}[tuple[Literal[4]], {_I64}], {_ND}[tuple[Literal[5]], {_F32}]]"',
        38: f'"tuple[{_ND}[tuple[B-1], {_I64}], {_ND}[tuple[B], {_F64}]]"',
        39: f'"tuple[{_ND}[tuple[?U@39], {_I64}], {_ND}[tuple[?U@39b], {_F64}]]"',
        40: f'"tuple[{_ND}[tuple[Literal[3]], numpy.dtype[Any]], {_ND}[tuple[Literal[4]], {_F64}]]"',
        42: f'"{_ND}[tuple[B-1], {_F64}]"',
    }, result.stdout
    assert _run_fixture("coverage_batch_ok.py") == [
        "(15,) int64 (16,) float64",
        "(4,) int64 (5,) float32",
        "bool (7, 2)",
        "(2, 7) float32",
        "bool float64",
        "[(2,), (3,), (2,)]",
    ]


def test_dtype_generic_helpers() -> None:
    # Issue 278:  and ufuncs keep a dtype TypeVar, so the
    # body of a helper generic in its dtype is checked: a result built
    # on the wrong axis is reported.
    result = run_mypy(FIXTURES / "bad_dtype_generic.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [30], result.stdout
    assert 'got "ndarray[tuple[E, N], dtype[T]]", expected "ndarray[tuple[E, M], dtype[T]]"' in errors[30][0], (
        result.stdout
    )
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[E, M], numpy.dtype[T]]"',
        17: f'"{_ND}[tuple[E, Literal[2]], numpy.dtype[T]]"',
        23: f'"{_ND}[tuple[N, M], numpy.dtype[FT]]"',
        24: f'"{_ND}[tuple[N, M], numpy.dtype[FT]]"',
        25: f'"{_ND}[tuple[N, M], numpy.dtype[FT]]"',
        34: f'"{_ND}[tuple[E, M], {_F32}]"',
        35: f'"{_ND}[tuple[N, M], {_F32}]"',
        36: f'"{_ND}[tuple[E, M], {_F32}]"',
    }, result.stdout


def test_family_dtype_heads() -> None:
    # Issue 277: Floating / Integer heads, elementwise ops that keep the
    # shape and the family, a numpy scalar of unknown width as an
    # operand, max() of such a scalar and a float, and the heads U16,
    # U32, U64 and Intp.
    result = run_mypy(FIXTURES / "bad_family_dtype.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [48, 51, 55], result.stdout
    assert "dtype[integer[Any]]" in errors[48][0] and "[arg-type]" in errors[48][0], result.stdout
    assert "dtype[floating[Any]]" in errors[51][0] and "[arg-type]" in errors[51][0], result.stdout
    assert "N-1 vs N (shapes (N-1,) vs (N,))  [numty-broadcast]" in errors[55][0], result.stdout
    assert reveals_by_line(result) == {
        28: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        29: f'"{_ND}[tuple[N], numpy.dtype[numpy.integer[Any]]]"',
        30: f'"{_ND}[tuple[N], numpy.dtype[numpy.unsignedinteger[{_NB}_32Bit]]]"',
        31: f'"{_ND}[tuple[N, M], numpy.dtype[numpy.unsignedinteger[{_NB}_16Bit]]]"',
        32: f'"{_ND}[tuple[N], numpy.dtype[numpy.unsignedinteger[{_NB}_64Bit]]]"',
        33: f'"{_ND}[tuple[N], numpy.dtype[numpy.signedinteger[{_NB}_32Bit | {_NB}_64Bit]]]"',
        34: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        35: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        36: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        37: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        38: f'"{_ND}[tuple[int, N], numpy.dtype[numpy.floating[Any]]]"',
        39: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        40: '"numpy.floating[Any] | float"',
        # Issue 331: the `floating | float` divisor distributes per member;
        # both members keep the floating family (was dtype[Any]).
        41: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
        42: f'"{_ND}[tuple[N], numpy.dtype[numpy.integer[Any]]]"',
        43: f'"{_ND}[tuple[N], numpy.dtype[Any]]"',
        44: f'"{_ND}[tuple[N], numpy.dtype[numpy.unsignedinteger[{_NB}_32Bit]]]"',
        45: f'"{_ND}[tuple[N], numpy.dtype[numpy.floating[Any]]]"',
    }, result.stdout


def test_literal_formula_spelling() -> None:
    # Issue 282: `U8[Literal["N+1"]]` is the string spec `U8["N+1"]` in a
    # spelling that ruff's UP037 does not rewrite.
    result = run_mypy(FIXTURES / "bad_literal_formula.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [25], result.stdout
    assert "tuple[N+1, M]" in errors[25][0] and "tuple[N+1, M+1]" in errors[25][0], result.stdout
    u8 = f"numpy.dtype[numpy.unsignedinteger[{_NB}_8Bit]]"
    assert reveals_by_line(result) == {
        29: f'"numpy.ndarray[tuple[N+1, M+1], {u8}]"',
        30: f'"numpy.ndarray[tuple[Literal[4], Literal[5]], {u8}]"',
        31: f'"numpy.ndarray[tuple[N+1, M+1], {u8}]"',
    }, result.stdout


def test_polars_to_numpy() -> None:
    # Issue 272: DataFrame.to_numpy() is 2-D; Series.to_numpy() is 1-D

    # after a visible cast to a numeric or boolean dtype, and a float
    # cast names the dtype. A plain Series.to_numpy(), a cast to Array
    # or String, and structured=True keep polars' own answer.
    pytest.importorskip("polars")
    result = run_mypy(FIXTURES / "polars_to_numpy.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21], result.stdout
    assert any("too many indices for 1 dimensions" in line and "[numty-axis]" in line for line in errors[21]), (
        result.stdout
    )
    polars_answer = '"numpy.ndarray[Any, Any]"'
    reveals = reveals_by_line(result)
    # structured=True keeps polars' own answer, and polars changed it: an
    # untyped array in older releases, a 1-D array of records in 2.2.0.
    structured = reveals.pop(16)
    assert structured in (polars_answer, f'"{_ND}[tuple[int], numpy.dtype[numpy.void]]"'), result.stdout
    assert reveals == {
        7: polars_answer,
        8: f'"{_ND}[tuple[int], {_F64}]"',
        9: f'"{_ND}[tuple[int], {_F32}]"',
        10: f'"{_ND}[tuple[int], numpy.dtype[Any]]"',
        11: f'"{_ND}[tuple[int], {_F64}]"',
        12: polars_answer,
        13: polars_answer,
        14: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        15: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        17: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        19: f'"{_ND}[tuple[?U@19c], {_F64}]"',
        20: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
    }, result.stdout
    assert _run_fixture("polars_to_numpy.py") == [
        "(3,) float64",
        "float32 float64",
        "(3, 2) (3,)",
        "(3, 2)",
    ]
def test_mask_count_reuses_one_unknown_per_variable() -> None:
    # Issue #288 (1): the same mask variable gives the same unknown, so
    # ids[keep] and d[0, keep] share ?U and their sum stays clean. Index
    # arrays keep reusing their named size (K). Different masks, a
    # rebinding, different scopes and inline masks all mint fresh.
    result = run_mypy(FIXTURES / "mask_count_ok.py", flags=NAMES_OFF)
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    f64 = "numpy.dtype[numpy.float64]"
    assert notes[11] == f'"numpy.ndarray[tuple[K], {i64}]"', result.stdout
    assert notes[12] == f'"numpy.ndarray[tuple[P, K], {f64}]"', result.stdout
    assert notes[13] == f'"numpy.ndarray[tuple[K], {i64}]"', result.stdout
    # Line 14 pairs (N,) against (K,): silent with numty-names off.
    assert notes[14] == f'"numpy.ndarray[tuple[?U@14], {f64}]"', result.stdout
    # Lines 15-16 share one count for `keep`; line 17 keeps it.
    assert notes[15] == f'"numpy.ndarray[tuple[?U@15], {i64}]"', result.stdout
    assert notes[16] == f'"numpy.ndarray[tuple[?U@15], {f64}]"', result.stdout
    assert notes[17] == f'"numpy.ndarray[tuple[?U@15], {f64}]"', result.stdout
    assert _run_fixture("mask_count_ok.py") == ["ok"]
    # With numty-names on only line 14 reports (N vs K); line 17 stays clean.
    on = run_mypy(FIXTURES / "mask_count_ok.py", flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [14], on.stdout
    assert "N and K are different names" in errors[14][0], on.stdout
    assert errors[14][0].endswith("[numty-names]"), on.stdout


def test_mask_count_optin_reports_selection_counts() -> None:
    # Issue #288 (2): under the `numty-names` code (on by default since #327) a selection
    # count is a size of its own. A mask count against a named size, two
    # different masks' counts, and a call-site binding of a count against
    # a name are errors; the same mask variable stays clean. With the code
    # off all of it is silent (unknown is not an error).
    fixture = FIXTURES / "bad_mask_count_optin.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    assert "error:" not in off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [28, 29, 31, 32], on.stdout
    assert "N and ?U@28 are different names" in errors[28][0], on.stdout
    assert "?U@28 and ?U@29 are different names" in errors[29][0], on.stdout
    assert "N and P are different names" in errors[31][0], on.stdout
    assert "?U@28 and N are different names" in errors[32][0], on.stdout
    for line in (28, 29, 31, 32):
        assert len(errors[line]) == 1, on.stdout
        assert errors[line][0].endswith("[numty-names]"), on.stdout


def test_own_size_return() -> None:
    # Issues 306/307: a name of the return alone is the function's to
    # choose. Its positions in a `return` hold one size (a literal, a
    # selection count, a local that takes the name), a local annotated
    # with it names a size born in the body, and a call gives one
    # unknown per name, shared by the positions.
    result = run_mypy(FIXTURES / "own_size_return.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    notes = reveals_by_line(result)
    assert notes[27] == f'"numpy.ndarray[tuple[K], {_I64}]"', result.stdout
    assert notes[28] == f'"numpy.ndarray[tuple[K], {_I64}]"', result.stdout
    assert notes[52] == f'"numpy.ndarray[tuple[O, E], {_F64}]"', result.stdout
    assert notes[68] == f'"numpy.ndarray[tuple[?K@67], {_I64}]"', result.stdout
    assert notes[69] == f'"numpy.ndarray[tuple[?K@67], {_I64}]"', result.stdout
    assert notes[71] == f'"numpy.ndarray[tuple[?K@70], {_F64}]"', result.stdout
    assert notes[72] == f'"numpy.ndarray[tuple[?J@70], {_F64}]"', result.stdout
    assert notes[73] == f'"numpy.ndarray[tuple[?K@73], {_F64}]"', result.stdout
    assert _run_fixture("own_size_return.py") == ["(3,) (3,)", "(3,) (3,)", "(2, 3)", "(3, 2)"]
    # Nothing in it is two sizes that meet, so the opt-in adds no error.
    on = run_mypy(FIXTURES / "own_size_return.py", flags=("--enable-error-code", "numty-names"))
    assert "error:" not in on.stdout, on.stdout


def test_bad_own_size_return() -> None:
    # Issue 307: positions declared with one free name that hold two
    # sizes are refused by mypy, with the first position under the name
    # and the other under its own size. A name a parameter binds still
    # refuses a selection count. numpy: the ends are (4,) for 3 starts.
    result = run_mypy(FIXTURES / "bad_own_size_return.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 16, 20, 25, 29], result.stdout
    for line in errors:
        assert len(errors[line]) == 1 and errors[line][0].endswith("[return-value]"), result.stdout
    assert "tuple[K]" in errors[14][0] and "tuple[Literal[1]]" in errors[14][0], result.stdout
    assert "tuple[K+1]" in errors[16][0], result.stdout
    assert "tuple[?U@20b]" in errors[20][0], result.stdout
    # A local that is returned takes the name where it is assigned, so
    # here the item of the `return` is the one that keeps its own size.
    assert 'got "tuple[ndarray[tuple[?U@25]' in errors[25][0], result.stdout
    assert "tuple[?U@29]" in errors[29][0] and '"ndarray[tuple[N]' in errors[29][0], result.stdout
    assert _run_fixture("bad_own_size_return.py") == ["(3,) (4,)"]


def test_free_return_forms() -> None:
    # Issue 357: a free return name in a forwarded tuple, in a union whose
    # members differ in dtype alone, inside a formula (`K+1` takes an
    # unknown plus one), and bare in a returned tuple. At a call `K+1` and
    # a bare `K` share the unknown the call gives `K`.
    result = run_mypy(FIXTURES / "free_return_forms_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[52] == (
        f'"tuple[numpy.ndarray[tuple[?K@52], {_F64}], numpy.ndarray[tuple[?K@52], {_F64}]]"'
    ), result.stdout
    assert notes[53] == f'"numpy.ndarray[tuple[?K@48+1], {_F64}]"', result.stdout
    assert notes[54] == (
        f'"tuple[numpy.ndarray[tuple[?K@49], {_F64}], numpy.ndarray[tuple[?K@49+1], {_F64}]]"'
    ), result.stdout
    assert notes[55] == '"?K@50"', result.stdout
    assert notes[56] == f'"numpy.ndarray[tuple[?K@50], {_F64}]"', result.stdout
    assert notes[57] == f'"numpy.ndarray[tuple[?K@50], {_F64}]"', result.stdout
    # A caller whose own parameter is annotated with the same module-level
    # `K` still gets the callee's `K` as the call's size.
    assert notes[88] == (
        f'"tuple[numpy.ndarray[tuple[?K@88], {_F64}], numpy.ndarray[tuple[?K@88+1], {_F64}]]"'
    ), result.stdout
    assert notes[89] == f'"numpy.ndarray[tuple[?K@89+1], {_F64}]"', result.stdout
    # A name a `Callable` or `type[...]` parameter mentions is mypy's to solve.
    assert notes[94] == '"Literal[3]"', result.stdout
    assert notes[95] == '"int"', result.stdout
    assert notes[96] == f'"tuple[numpy.ndarray[tuple[Literal[2]], {_F64}], Literal[2]]"', result.stdout
    assert _run_fixture("free_return_forms_ok.py") == ["(2,) (2,) (3,) (3,) 2 (2,)", "3 0 2"]


def test_bad_free_return_forms() -> None:
    # Issue 357: two sizes under one free name are refused through a
    # forwarded tuple and a formula, and a value that does not fit keeps
    # its literal sizes (the name is not printed over the 3).
    result = run_mypy(FIXTURES / "bad_free_return_forms.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [18, 23, 28, 32], result.stdout
    for line in errors:
        assert len(errors[line]) == 1 and errors[line][0].endswith("[return-value]"), result.stdout
    assert "ndarray[tuple[?J@18]" in errors[18][0], result.stdout
    assert 'got "ndarray[tuple[?U@22+2]' in errors[23][0], result.stdout
    assert "ndarray[tuple[K+2]" in errors[28][0], result.stdout
    assert 'got "ndarray[tuple[Literal[3], Literal[5]]' in errors[32][0], result.stdout
    assert _run_fixture("bad_free_return_forms.py") == ["(1,)"]


def test_generic_class_sizes() -> None:
    # Issue 358: a method returning a formula over the class's names is in
    # the receiver's terms; a formula is a type argument, in an annotation
    # and (with an ignore for mypy's own expression check) a base class; a
    # free name in a class return takes a size born in the body and is the
    # call's own size. A size parameter keeps its declared variance, so a
    # method or a property setter takes the bare name without mypy's
    # covariant-parameter error.
    fixture = "generic_class_sizes_ok.py"
    result = run_mypy(FIXTURES / fixture)
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[74] == f'"numpy.ndarray[tuple[N, Literal[3]], {_F64}]"', result.stdout
    assert notes[75] == f'"numpy.ndarray[tuple[N, J-1], {_F64}]"', result.stdout
    assert notes[76] == f'"numpy.ndarray[tuple[Literal[9], Literal[4]], {_F64}]"', result.stdout
    assert notes[77] == '"tests.fixtures.generic_class_sizes_ok.Model[N, N-1]"', result.stdout
    assert notes[78] == f'"numpy.ndarray[tuple[Literal[4]], {_F64}]"', result.stdout
    assert notes[79] == f'"numpy.ndarray[tuple[?W@79], {_F64}]"', result.stdout
    assert notes[80] == f'"numpy.ndarray[tuple[Literal[4]], {_F64}]"', result.stdout
    # A protocol's formula position written `int` matches the class's formula.
    assert notes[94] == f'"numpy.ndarray[tuple[int, Literal[4]], {_F64}]"', result.stdout
    assert _run_fixture(fixture) == ["(2, 3) (9, 4) 2 (4,)"]


def test_bad_generic_class_sizes() -> None:
    # Issue 358: a class's size parameters keep their declared variance, so
    # two arguments that give one name two sizes are mypy's own error, also
    # through *args; a formula method result and a formula type argument
    # keep checking. A formula parameter is held to the size another
    # parameter gives its name, for a class's type arguments and an
    # array's axes alike (mypy solves the formula as a name of its own).
    # mypy's `Cannot infer value of type parameter` lines carry
    # `# type: ignore[misc]`, which --warn-unused-ignores proves still fire.
    result = run_mypy(FIXTURES / "bad_generic_class_sizes.py", flags=("--warn-unused-ignores",))
    errors = _messages_by_line(result)
    assert sorted(errors) == [44, 59, *range(65, 70)], result.stdout
    for line in errors:
        assert len(errors[line]) == 1, result.stdout
    assert 'got "Model[N, N]", expected "Model[N, W]"' in errors[44][0], result.stdout
    assert "J vs J-1" in errors[59][0] and errors[59][0].endswith("[numty-broadcast]"), result.stdout
    assert errors[65][0].endswith("[assignment]"), result.stdout
    assert '"Model[Literal[5], Literal[4]]"' in errors[66][0], result.stdout
    assert errors[67][0] == (
        "call-site shape conflict for 'N': N (argument 'm', type argument 0) gives N+1, "
        "not N (argument 'm', type argument 1)  [numty-callsite]"
    ), result.stdout
    assert errors[68][0] == (
        "call-site shape conflict for 'N': N = 5 (argument 'm', type argument 0) makes N+1 equal 6, "
        "not 5 (argument 'm', type argument 1)  [numty-callsite]"
    ), result.stdout
    assert errors[69][0] == (
        "call-site shape conflict for 'N': N = 5 (argument 'y', axis 0) makes N+1 equal 6, "
        "not 4 (argument 'w', axis 0)  [numty-callsite]"
    ), result.stdout
    assert _run_fixture("bad_generic_class_sizes.py") == ["(2, 2)"]


def test_protocol_class_formulas() -> None:
    # Issue 358: at a call, a user class matches a protocol whose members
    # spell the class's formulas over the protocol's names (`2*X+1` for
    # `2*N+1`), with a literal or a name for the size, through a method,
    # a subclass, a property, a literal formal and two names.
    fixture = "protocol_class_formulas_ok.py"
    result = run_mypy(FIXTURES / fixture)
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    nine_four = f'"numpy.ndarray[tuple[Literal[9], Literal[4]], {_F64}]"'
    for line in (77, 78, 81, 82):
        assert notes[line] == nine_four, result.stdout
    assert notes[79] == f'"numpy.ndarray[tuple[2*N+1, N], {_F64}]"', result.stdout
    assert notes[80] == f'"numpy.ndarray[tuple[2*N+1, N], {_F64}]"', result.stdout
    assert notes[83] == f'"numpy.ndarray[tuple[Literal[5], Literal[2], Literal[3]], {_F64}]"', result.stdout
    assert _run_fixture(fixture) == ["(9, 4) (9, 4) (5, 2, 3) (9,)"]


def test_bad_protocol_class_formulas() -> None:
    # Issue 358: a member whose formula differs from the protocol's is
    # still refused, and so is a size the other arguments do not give
    # (mypy's `Cannot infer value of type parameter`). Those lines, the
    # return and the annotated local are held by ignores under
    # --warn-unused-ignores.
    result = run_mypy(FIXTURES / "bad_protocol_class_formulas.py", flags=("--warn-unused-ignores",))
    errors = _messages_by_line(result)
    assert sorted(errors) == [62, 63], result.stdout
    for line in errors:
        assert len(errors[line]) == 1, result.stdout
    assert errors[62][0].startswith('Argument 1 to "even" has incompatible type "Merwe[Literal[4]]"'), result.stdout
    assert errors[63][0].startswith('Argument 1 to "skew" has incompatible type'), result.stdout


def test_bad_names_messages() -> None:
    # Issue 363: a `Callable` parameter binds no name at a call, so a
    # mismatched argument is mypy's `[arg-type]` alone (it was also a
    # names report naming `argument '?'`); a names report inside an
    # operand is the operator's only error, on either side of it.
    # Only a numty report in an operand does that: another error there
    # (a wrong call) keeps mypy's own check of the operand type.
    result = run_mypy(FIXTURES / "bad_names_messages.py")
    messages = _messages_by_line(result)
    assert sorted(messages) == [22, 26, 27, 28, 29, 30, 31, 36], result.stdout
    assert all(len(texts) == 1 for line, texts in messages.items() if line != 36), result.stdout
    assert messages[22][0].startswith("Argument 1 has incompatible type"), result.stdout
    assert messages[22][0].endswith("[arg-type]"), result.stdout
    assert sorted(text.rsplit("[", 1)[1] for text in messages[36]) == ["call-arg]", "operator]"], result.stdout
    for line in range(26, 32):
        assert messages[line] == [
            "matmul inner dimensions (shapes (S, S) vs (I,)): S and I are different names  [numty-names]"
        ], result.stdout
    assert _run_fixture("bad_names_messages.py") == ["(2,)"]


def test_overload_no_match_is_one_error() -> None:
    # Issue 416: `cov.colorize(x)` with x (D, P) matches neither (D,) nor
    # (P, D). mypy's [arg-type] names the first item, and the call took
    # that item's return type, so `mean + ...` and the return echoed it
    # ([operator] with the same type on both sides, [return-value]). The
    # call is Any now; a note names the item of the argument's rank.
    result = run_mypy(FIXTURES / "bad_overload_no_match.py")
    assert _messages_by_line(result) == {
        29: [
            'Argument 1 to "colorize" of "Cov" has incompatible type '
            '"ndarray[tuple[D, P], dtype[float64]]"; expected "ndarray[tuple[D], dtype[float64]]"  [arg-type]'
        ]
    }, result.stdout
    notes = [line.split(": note: ", 1)[1] for line in result.stdout.splitlines() if ": note: " in line]
    assert notes == [
        'the overload of "colorize" of "Cov" that takes rank 2 declares parameter "x" with shape (P, D); '
        "the argument has shape (D, P)"
    ], result.stdout
    assert _run_fixture("bad_overload_no_match.py") == ["(3, 2)"]


def test_overload_match_keeps_its_type() -> None:
    # Issue 416: only a call that matches no item is Any.
    result = run_mypy(FIXTURES / "overload_match_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        35: f'"{_ND}[tuple[P, D], {_F64}]"',
        36: f'"{_ND}[tuple[D], {_F64}]"',
        37: f'"{_ND}[tuple[Literal[2], Literal[3]], {_F64}]"',
    }, result.stdout
    assert _run_fixture("overload_match_ok.py") == ["(2, 3)"]


def test_dtype_generic_shapes() -> None:
    # Issue 362: `Floating` and `Arr[PT, ...]` with `PT` bound by
    # `np.inexact` keep their shapes through linalg (qr, inv), joins,
    # reductions and a scalar element (`PT`, whose product with an array
    # has the array's shape); `Arr` takes a TypeVar with values; the
    # `Bool` head is `bool[bool]` as `np.bool` is, and `np.where` of a
    # `Bool[N]` call result is rank-1 positions.
    fixture = "dtype_generic_shapes_ok.py"
    result = run_mypy(FIXTURES / fixture)
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    floating = "numpy.dtype[numpy.floating[Any]]"
    assert notes[29] == f'"numpy.ndarray[tuple[n, n], {floating}]"', result.stdout
    assert notes[30] == '"numpy.ndarray[tuple[n, n], numpy.dtype[PT]]"', result.stdout
    assert notes[31] == f'"numpy.ndarray[tuple[2*n, n], {floating}]"', result.stdout
    assert notes[32] == '"numpy.ndarray[tuple[2*n, n], numpy.dtype[PT]]"', result.stdout
    assert notes[33] == '"numpy.ndarray[tuple[n], numpy.dtype[PT]]"', result.stdout
    assert notes[34] == '"PT"', result.stdout
    assert notes[35] == '"numpy.ndarray[tuple[n, n], numpy.dtype[Any]]"', result.stdout
    assert notes[36] == f'"numpy.ndarray[tuple[int], {_BOOL}]"', result.stdout
    assert notes[37] == f'"numpy.ndarray[tuple[?U@37], {_I64}]"', result.stdout
    # The arrays of one `np.nonzero` of an `int`-sized input share their
    # unknown, so stacking them keeps the shape.
    assert notes[44] == f'"numpy.ndarray[tuple[Literal[2], ?U@44], {_I64}]"', result.stdout
    assert _run_fixture(fixture) == ["(2, 2) (4, 2) (2,) (2, 2)", "(2, 2)", "(3,) (2,)"]


def test_bad_dtype_generic_shapes() -> None:
    # Issue 362: the dtype-generic spellings catch what their F64 twins do;
    # an `Arr` TypeVar with a value that is not a numpy scalar type says so.
    result = run_mypy(FIXTURES / "bad_dtype_generic_shapes.py")
    messages = _messages_by_line(result)
    assert sorted(messages) == [13, 14, 15, 16, 19], result.stdout
    assert all(len(texts) == 1 for texts in messages.values()), result.stdout
    for line in (13, 14, 16):
        assert messages[line] == ["matmul inner dimensions disagree: n vs n-1  [numty-shape]"], result.stdout
    assert messages[15][0].endswith("2*n and n are different sizes  [numty-names]"), result.stdout
    assert messages[19] == [
        'Arr dtype "U" must be a TypeVar whose values are numpy scalar types'
        ' (e.g. TypeVar("T", np.float64, np.complex128))  [numty-annotation]'
    ], result.stdout
    assert _run_fixture("bad_dtype_generic_shapes.py") == ["(2, 2) (1, 2)"]


def test_bad_own_size_optin() -> None:
    # Issues 306/307 (opt-in): the size a call chose, and the size an
    # object's properties name, are sizes of their own. Silent with numty-names off.
    fixture = FIXTURES / "bad_own_size_optin.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    assert "error:" not in off.stdout
    assert reveals_by_line(off)[74] == f'"numpy.ndarray[tuple[?ctx.E, T], {_F64}]"', off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [58, 65, 67, 75, 81], on.stdout
    # A local that took a free name is that count: only another count reports.
    assert "K and ?U@58 are different names" in errors[58][0], on.stdout
    assert "N and ?K@63 are different names" in errors[65][0], on.stdout
    assert "?K@66 and ?J@66 are different names" in errors[67][0], on.stdout
    assert "?ctx.E and T are different names" in errors[75][0], on.stdout
    assert "?a.E and ?b.E are different names" in errors[81][0], on.stdout
    for line in errors:
        assert len(errors[line]) == 1, on.stdout
        assert errors[line][0].endswith("[numty-names]"), on.stdout
    assert _run_fixture("bad_own_size_optin.py") == ["(3, 4)"]


def test_local_name_and_flatnonzero_count() -> None:
    # An `int` size fits a declared name at an annotated local, as at a
    # `return`, and `np.flatnonzero(mask)` has the count of the mask
    # variable. Silent with numty-names off; the names code reports the two mistakes.
    fixture = FIXTURES / "local_name_flatnonzero.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    notes = reveals_by_line(off)
    assert notes[20] == f'"numpy.ndarray[tuple[S, C], {_F64}]"', off.stdout
    assert notes[33] == f'"numpy.ndarray[tuple[?U@30], {_I64}]"', off.stdout
    assert notes[34] == f'"numpy.ndarray[tuple[?U@30], {_F64}]"', off.stdout
    assert notes[35] == f'"numpy.ndarray[tuple[?U@30], {_F64}]"', off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [23, 38], on.stdout
    assert "?U@21 and C are different names" in errors[23][0], on.stdout
    assert "?U@30 and F are different names" in errors[38][0], on.stdout
    assert _run_fixture("local_name_flatnonzero.py") == ["(2, 3)", "(5,)"]


def test_bad_local_name() -> None:
    # The annotation of a local takes an `int` size only: a literal, a
    # selection count, a transposed value and an axis declared with a
    # literal are still refused.
    result = run_mypy(FIXTURES / "bad_local_name.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 15, 16, 17], result.stdout
    for line in errors:
        assert len(errors[line]) == 1 and errors[line][0].endswith("[assignment]"), result.stdout


def test_keepdims_with_an_unread_axis_keeps_the_rank_only() -> None:
    # Issue 420: `a.sum(axis=ax, keepdims=True)` with an `int` axis was the
    # input shape (N, K), the stubs' answer, which is the runtime shape
    # only when the reduced axis is 1 already. Each size is now unknown.
    result = run_mypy(FIXTURES / "keepdims_unread_axis.py")
    got = {
        line: note.split("numpy.ndarray[")[1].split(", numpy.dtype")[0]
        for line, note in reveals_by_line(result).items()
    }
    assert got[13] == "tuple[N, Literal[1]]", result.stdout
    for line in (14, 15, 16, 17, 18, 19, 20, 22):
        assert got[line] == f"tuple[?U@{line}, ?U@{line}b]", (line, result.stdout)
    assert got[21] == "tuple[?U@21, Literal[1]]", result.stdout
    # Without keepdims the rank depends on the axis: unchanged.
    assert got[23] == got[24] == "tuple[Any, ...]", result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [28, 33], errors
    assert errors[28][0].endswith("[assignment]") and errors[33][0].endswith("[return-value]"), errors


def test_set_operations_give_one_unknown_axis() -> None:
    # Issue 406: `np.intersect1d` and `np.union1d` were `ndarray[Any, Any]`.
    result = run_mypy(FIXTURES / "set_ops_1d.py")
    assert result.returncode == 0, result.stdout
    got = reveals_by_line(result)
    i64 = "numpy.dtype[numpy.signedinteger["
    for line in (15, 16, 17):
        assert f"numpy.ndarray[tuple[?U@{line}], {i64}" in got[line], result.stdout
    # The two dtypes promote; setdiff1d keeps the first array's.
    assert "numpy.ndarray[tuple[?U@18], numpy.dtype[numpy.float64]]" in got[18], result.stdout
    assert f"numpy.ndarray[tuple[?U@19], {i64}" in got[19], result.stdout
    # return_indices makes a tuple: left to the stubs.
    assert got[20].endswith('"tuple[Any, ...]"'), result.stdout
    assert "numpy.ndarray[tuple[?U@21, N], numpy.dtype[numpy.float64]]" in got[21], result.stdout
    assert _run_fixture("set_ops_1d.py") == ["float64 int64"]


def test_transpose_of_a_list_of_arrays() -> None:
    # Issue 421: `np.transpose(rows)` of a `list[F64[N]]` was
    # `ndarray[Any, Any]`, where `np.array(rows).T` was `(N, ?U)`.
    result = run_mypy(FIXTURES / "transpose_list_of_arrays.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert f"numpy.ndarray[tuple[N, ?U@13], {f64}" in got[13], result.stdout
    assert f"numpy.ndarray[tuple[N, ?U@14], {f64}" in got[14], result.stdout
    assert f"numpy.ndarray[tuple[M, N, ?U@15], {f64}" in got[15], result.stdout
    assert f"numpy.ndarray[tuple[N, ?U@16, M], {f64}" in got[16], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [19] and errors[19][0].endswith("[assignment]"), errors
    assert _run_fixture("transpose_list_of_arrays.py") == ["(3, 2)"]


def test_ix_gives_an_open_mesh() -> None:
    # Issue 412: `np.ix_(s, r)` was `tuple[Any, ...]`, so `a[np.ix_(s, r)]`
    # had no shape and a rows-only `a[np.ix_(s)]` passed as the block.
    result = run_mypy(FIXTURES / "ix_mesh.py")
    got = reveals_by_line(result)
    assert "tuple[numpy.ndarray[tuple[M, Literal[1]], " in got[14], result.stdout
    assert "numpy.ndarray[tuple[Literal[1], K], " in got[14], result.stdout
    assert "numpy.ndarray[tuple[M, K], numpy.dtype[numpy.float64]]" in got[15], result.stdout
    assert "numpy.ndarray[tuple[M, M], numpy.dtype[numpy.float64]]" in got[16], result.stdout
    # A boolean array becomes the positions of its True entries: not solved.
    assert got[17].endswith('"tuple[Any, ...]"'), result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [18] and errors[18][0].endswith("[return-value]"), errors
    assert _run_fixture("ix_mesh.py") == ["[(2, 1), (1, 3)]"]


def test_array_any_items() -> None:
    # `np.array` of rows or of a display with `Any` items next to a
    # certain scalar: one value per item, or numpy refuses the ragged
    # display. An item indexing every axis with an integer is a scalar.
    fixture = FIXTURES / "array_any_items.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    notes = reveals_by_line(off)
    assert notes[25] == f'"numpy.ndarray[tuple[?U@22, Literal[6]], {_F64}]"', off.stdout
    assert notes[26] == f'"numpy.ndarray[tuple[?U@22-1], {_F64}]"', off.stdout
    assert notes[39] == f'"numpy.ndarray[tuple[Literal[2]], {_F64}]"', off.stdout
    assert notes[40] == '"numpy.ndarray[tuple[Literal[2]], numpy.dtype[Any]]"', off.stdout
    # A row of the grid is an array, and a dict is not a scalar: no claim.
    assert notes[41] == '"numpy.ndarray[tuple[Literal[2], T], numpy.dtype[Any]]"', off.stdout
    assert "tuple[Any, ...]" in notes[42], off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [27], on.stdout
    assert "?U@22 and ?U@22-1 are 1 apart" in errors[27][0], on.stdout
    assert errors[27][0].endswith("[numty-names]"), on.stdout
    assert _run_fixture("array_any_items.py") == ["(3, 4)", "(3,)", "ragged"]


def test_repeat_counts() -> None:
    # Issue 289: `np.repeat(x, counts)` is `(int,)`, which a declared
    # name takes at an annotated local and at a `return`; the per-run
    # array assigned where the per-entry one is declared is refused.
    result = run_mypy(FIXTURES / "repeat_counts.py")
    notes = reveals_by_line(result)
    assert notes[23] == f'"numpy.ndarray[tuple[int], {_F64}]"', result.stdout
    assert notes[24] == f'"numpy.ndarray[tuple[int], {_F64}]"', result.stdout
    assert notes[25] == f'"numpy.ndarray[tuple[2*?U@18], {_F64}]"', result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [26], result.stdout
    assert "tuple[?U@18]" in errors[26][0] and errors[26][0].endswith("[assignment]"), result.stdout
    assert _run_fixture("repeat_counts.py") == ["[False, True, False, True, False] (5,)"]


def test_symbolic_slice() -> None:
    # A slice bound that is a formula over `int` variables gives a size
    # over them (`N-?k+1`). Nothing is proved from it with numty-names
    # off; the names code reports the window written one entry late.
    fixture = FIXTURES / "symbolic_slice.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    assert "error:" not in off.stdout
    notes = reveals_by_line(off)
    assert notes[24] == f'"numpy.ndarray[tuple[-?k+N+1], {_F64}]"', off.stdout
    assert notes[25] == f'"numpy.ndarray[tuple[-?k+N+1], {_F64}]"', off.stdout
    assert notes[26] == f'"numpy.ndarray[tuple[-?k+N], {_F64}]"', off.stdout
    assert notes[27] == f'"numpy.ndarray[tuple[?k-1], {_F64}]"', off.stdout
    # Bounds over names alone inside the axis (issue 333): `len(values) - 1`
    # is `N-1`, as `values[:-1]` is (the axis is assumed long enough).
    assert notes[28] == f'"numpy.ndarray[tuple[N-1], {_F64}]"', off.stdout
    assert notes[40] == f'"numpy.ndarray[tuple[-?k+N+1], {_F64}]"', off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [29, 41], on.stdout
    assert "-?k+N+1 and -?k+N are 1 apart" in errors[29][0], on.stdout
    assert "-?k+N+1 and -?k+N are 1 apart" in errors[41][0], on.stdout
    assert _run_fixture("symbolic_slice.py") == ["(4,)"]


def test_join_int_items() -> None:
    # Issue 316: items with an `int` size have a shape; they bailed
    # with "the items have no known shape".
    result = run_mypy(FIXTURES / "join_int_items.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[11] == f'"numpy.ndarray[tuple[N, ?U@11], {_F64}]"', result.stdout
    assert notes[12] == f'"numpy.ndarray[tuple[int, ?U@12], {_F64}]"', result.stdout
    assert notes[13] == f'"numpy.ndarray[tuple[int, ?U@13], {_F64}]"', result.stdout
    assert notes[14] == f'"numpy.ndarray[tuple[?U@14], {_F64}]"', result.stdout


def test_bad_bincount_weights() -> None:
    # Issue 317: numpy raises "The weights and list don't have the same length".
    result = run_mypy(FIXTURES / "bad_bincount_weights.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 19], result.stdout
    assert "bincount weights must have the length of x: (N,) vs (N-1,)" in errors[13][0], result.stdout
    assert "(4,) vs (3,)" in errors[19][0] and errors[19][0].endswith("[numty-shape]"), result.stdout
    assert _run_fixture("bad_bincount_weights.py") == ["The weights and list don't have the same length."]


def test_bincount_reports_inputs_numpy_refuses() -> None:
    # numpy raises ValueError for an x or weights of any rank but 1 and for
    # a negative minlength; numty kept the stubs' answer without a report.
    result = run_mypy(FIXTURES / "bad_bincount_inputs.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [12, 13, 14, 15], errors
    assert all(len(v) == 1 for v in errors.values()), errors
    assert errors[12][0].endswith("bincount x must be 1-dimensional, got shape (N, 3)  [numty-shape]")
    assert errors[13][0].endswith("bincount x must be 1-dimensional, got shape ()  [numty-shape]")
    assert errors[14][0].endswith("bincount weights must be 1-dimensional, got shape (N, 1)  [numty-shape]")
    assert errors[15][0].endswith("bincount minlength must be non-negative, got -1  [numty-shape]")
    assert reveals_by_line(result)[16] == f'"{_ND}[tuple[int], {_F64}]"', result.stdout
    assert _run_fixture("bad_bincount_inputs.py") == ["ValueError"] * 4


def test_array_unpack() -> None:
    # Issue 318: the items of an iterated or unpacked array keep their
    # shape, and a literal first axis is checked against the names.
    result = run_mypy(FIXTURES / "array_unpack.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [6, 16], result.stdout
    assert "cannot unpack an array of shape (3, 2) into 2 names: axis 0 has size 3" in errors[6][0], result.stdout
    notes = reveals_by_line(result)
    assert notes[9] == '"numpy.ndarray[tuple[?U@7], numpy.dtype[Any]]"', result.stdout
    assert notes[11] == f'"numpy.ndarray[tuple[Literal[2]], {_F64}]"', result.stdout
    assert _run_fixture("array_unpack.py") == ["too many values to unpack (expected 2)"]


def test_union_index_optin() -> None:
    # Issue 319: an index assigned in both branches of an `if` is a
    # union under allow_redefinition. It is solved member by member,
    # and the positions check runs for each.
    fixture = FIXTURES / "union_index_optin.py"
    off = run_mypy(fixture, flags=("--allow-redefinition", *NAMES_OFF))
    assert off.returncode == 0, off.stdout
    notes = reveals_by_line(off)
    assert notes[20] == f'"numpy.ndarray[tuple[?U@20, A, Literal[3]], {_F64}]"', off.stdout
    assert notes[21] == f'"numpy.ndarray[tuple[?U@21, A], {_F64}]"', off.stdout
    on = run_mypy(fixture, flags=("--allow-redefinition", "--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [14, 20, 21], on.stdout
    for line in (14, 20, 21):
        assert "F and S are different names" in errors[line][0], on.stdout


def test_index_clip_ok() -> None:
    # Issue 315: `np.clip(np.searchsorted(a, v), 0, len(a) - 1)` and
    # `np.minimum(...)` changed the values, so the name assigned from
    # them holds no record; the plain call and the method still do.
    fixture = FIXTURES / "index_clip_ok.py"
    assert run_mypy(fixture, flags=NAMES_OFF).returncode == 0
    errors = _errors_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    assert sorted(errors) == [23, 28], errors
    for line in (23, 28):
        assert "they may run past the axis" in errors[line][0], errors


def test_local_only_name() -> None:
    # A size TypeVar the signature does not mention can be named in the
    # body (mypy alone: `Type variable "Rows" is unbound`). One name is
    # one size per function; at module level it is still unbound.
    fixture = FIXTURES / "local_only_name.py"
    off = _errors_by_line(run_mypy(fixture, flags=NAMES_OFF))
    assert sorted(off) == [26, 37], off
    assert "Rows-1 vs Rows" in off[26][0] and off[26][0].endswith("[numty-broadcast]"), off
    assert 'Rows" is unbound' in off[37][0], off
    on_result = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    on = _errors_by_line(on_result)
    assert sorted(on) == [25, 26, 33, 37], on
    assert "Rows and Other are different names" in on[25][0], on
    assert "N and Rows are different names" in on[33][0], on
    assert reveals_by_line(on_result)[24] == '"numpy.ndarray[tuple[Rows], numpy.dtype[Any]]"', on_result.stdout
    assert _run_fixture("local_only_name.py") == ["7.0"]


def test_callsite_symbolic_conflict() -> None:
    # A callee's size name bound to `R` and to `R-1` at one call was
    # silent: only literal sizes were compared (issue #53). Positional,
    # keyword and `X | None` formals are all covered.
    result = run_mypy(FIXTURES / "bad_callsite_symbolic.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 22, 23, 24], result.stdout
    for line in errors:
        assert len(errors[line]) == 1, result.stdout
        want = "call-site shape conflict for 'N': R (argument 'values', axis 0) vs R-1"
        assert want in errors[line][0], result.stdout
        assert errors[line][0].endswith("[numty-callsite]"), result.stdout


def test_numba_dispatcher_call() -> None:
    # Issue 281: a call of a jitted function is checked as a call of the
    # function: sizes are solved (they were `Never`), a formula return is
    # put in the caller's terms, and the call-site checks apply.
    pytest.importorskip("numba")
    result = run_mypy(FIXTURES / "numba_dispatch.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [34, 35, 36], result.stdout
    assert "call-site shape conflict for 'N': 5 (argument 'a', axis 0) vs 6 (argument 'b', axis 0)" in errors[34][0], (
        result.stdout
    )
    assert 'Argument 1 to "total"' in errors[35][0] and "[arg-type]" in errors[35][0], result.stdout
    assert 'Argument 2 to "total" has incompatible type "str"; expected "float"' in errors[36][0], result.stdout
    assert "Never" not in "".join(line for lines in errors.values() for line in lines if "total" not in line)
    assert reveals_by_line(result) == {
        29: f'"{_ND}[tuple[M], {_F32}]"',
        30: f'"{_ND}[tuple[M-1], {_F32}]"',
        31: f'"tuple[{_ND}[tuple[M+1], {_F32}], {_ND}[tuple[N+1, M+1], {_F32}]]"',
        32: f'"tuple[{_ND}[tuple[M+1], {_F32}], {_ND}[tuple[N+1, M+1], {_F32}]]"',
        33: f'"{_ND}[tuple[Literal[5]], {_F32}]"',
    }, result.stdout
    assert _run_fixture("numba_dispatch.py") == ["(4,) [(5,), (4, 5)]"]


def test_names_opt_in() -> None:
    # Issue 280: two different names where one size is needed. With the
    # code off: `F64[N] + F64[M]` runs when N == M, and nothing is said
    # (not even mypy's own [operator] error). With the code on (the
    # default since issue 327), each such line of a generic body has one
    # [numty-names] error.
    fixture = FIXTURES / "names_opt_in.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert sorted(_errors_by_line(off)) == [30], off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    expected = {
        19: "boolean index on axis 0 (shape (A, B)): B and A are different names",
        21: "broadcast at trailing axis 0 (shapes (B, A) vs (B,)): A and B are different names",
        22: "broadcast at trailing axis 0 (shapes (B,) vs (A,)): B and A are different names",
        23: "assignment of shape (A,) into target of shape (B,): A and B are different names",
        24: "boolean index on axis 0 (shape (A, B)): B and A are different names",
        25: "concatenate dimension 0 (shapes (A, B) vs (B, A)): A and B are different names",
        26: "stack dimension 0 (shapes (B,) vs (A,)): B and A are different names",
        28: "call-site binding of 'K' (argument 'ids', axis 0, and argument 'd', axis 1): "
        "B and A are different names",
        29: "broadcast at trailing axis 0 (shapes (A,) vs (B,)): A and B are different names",
        31: "broadcast at trailing axis 0 (shapes (?U@18,) vs (A,)): ?U@18 and A are different names",
        34: "broadcast at trailing axis 0 (shapes (B-1,) vs (A,)): B-1 and A are different sizes",
    }
    assert sorted(errors) == sorted([*expected, 30]), on.stdout
    for line, message in expected.items():
        assert len(errors[line]) == 1, on.stdout
        assert message in errors[line][0] and errors[line][0].endswith("[numty-names]"), on.stdout
    assert errors[30][0].endswith("[numty-broadcast]"), on.stdout


def _names_route_run(
    tmp_path: Path, config: str, header: str = "", flags: tuple[str, ...] = ()
) -> dict[int, list[str]]:
    """Messages per line for names_opt_in.py checked as module `gen` under `config`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gen.py").write_text(header + (FIXTURES / "names_opt_in.py").read_text())
    (tmp_path / "mypy.ini").write_text("[mypy]\nplugins = numty_plugin\n" + config)
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", "mypy.ini",
         "--cache-dir", str(tmp_path / "cache"), *flags, "gen.py"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode in (0, 1), result.stdout + result.stderr
    shift = header.count("\n")
    return {line - shift: texts for line, texts in _messages_by_line(result).items()}


def test_names_on_by_default_and_disable_restores_names_off(tmp_path: Path) -> None:
    # Issue 327: numty-names is on by default. `--disable-error-code
    # numty-names` gives back the old default exactly: no names report,
    # and no mypy [operator] error either (the plugin asks mypy's own
    # rule whether the code is on before it reports).
    fixture = FIXTURES / "names_opt_in.py"
    default = _messages_by_line(run_mypy(fixture))
    on = _messages_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    off = _messages_by_line(run_mypy(fixture, flags=NAMES_OFF))
    assert default == on, default
    assert len(default) == 12 and sum("[numty-names]" in t for ts in default.values() for t in ts) == 11, default
    assert sorted(off) == [30] and len(off[30]) == 1 and off[30][0].endswith("[numty-broadcast]"), off
    # Every other way to turn it off is the same names-off mode: the
    # config file, a per-module section, and a `# mypy:` comment.
    routes = {
        "config": ("disable_error_code = numty-names\n", ""),
        "per-module": ("[mypy-gen]\ndisable_error_code = numty-names\n", ""),
        "inline": ("", '# mypy: disable-error-code="numty-names"\n'),
    }
    for name, (config, header) in routes.items():
        assert _names_route_run(tmp_path / name, config, header) == off, name
    # A per-module section for another module leaves this one on, and an
    # enable beats a disable, as everywhere in mypy.
    assert _names_route_run(tmp_path / "other", "[mypy-elsewhere]\ndisable_error_code = numty-names\n") == on
    assert _names_route_run(
        tmp_path / "both", "", flags=("--disable-error-code", "numty-names", "--enable-error-code", "numty-names")
    ) == on
    assert _names_route_run(
        tmp_path / "module-on",
        "disable_error_code = numty-names\n[mypy-gen]\nenable_error_code = numty-names\n",
    ) == on
    # numty-names is not a sub-code of misc: disabling misc leaves it on
    # (and turns off line 30's [numty-broadcast], which is one).
    names_only = {line: texts for line, texts in on.items() if line != 30}
    assert _names_route_run(tmp_path / "misc", "disable_error_code = misc\n") == names_only


def test_index_overrun_certain_or_possible() -> None:
    # A recorded size above the axis is an error by default only when the
    # index holds every position below it (`arange`, `argsort`). For
    # `searchsorted`, `argmax` and `flatnonzero` the size is an upper
    # bound on the values: the usual ways to use such positions safely
    # (a guard, values known to be in range) are clean, and the possible
    # overrun is a numty-names report (on by default). Positions fixed in
    # place (an item assignment, `out=`) keep no record.
    fixture = FIXTURES / "bad_index_overrun.py"
    off = _errors_by_line(run_mypy(fixture, flags=NAMES_OFF))
    assert sorted(off) == [13, 14, 16], off
    for line in (13, 14, 16):
        assert len(off[line]) == 1 and off[line][0].endswith("[numty-axis]"), off
    assert "index positions on 5 used on axis 0 of size 3 (shape (3,))" in off[13][0], off
    assert "index positions on N+1 used on axis 0 of size N (shape (N,))" in off[14][0], off
    on = _errors_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    possible = [22, 23, 25, 43, 48, 56]
    assert sorted(on) == sorted([13, 14, 16, *possible]), on
    for line in possible:
        assert len(on[line]) == 1, on
        assert "they may run past the axis" in on[line][0] and on[line][0].endswith("[numty-names]"), on


def test_return_of_helper_result() -> None:
    # Issues 269/271: the return rule covered the result of a numpy call
    # only, so `return np.zeros(n)` passed and `return helper(n)`, with
    # `helper(...) -> F64[int]`, did not. A call of a project function or
    # method is covered through its signature. A literal that disagrees,
    # two names and a bare parameter (which is no call) are still errors.
    # `a + helper(n)` is `(N,)` since issue 333: the name is kept against `int`.
    result = run_mypy(FIXTURES / "bad_ret_helper.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [39, 52, 56], result.stdout
    for line in (39, 52, 56):
        assert len(errors[line]) == 1 and errors[line][0].endswith("[return-value]"), result.stdout
    assert "tuple[Any, Literal[3]]" in errors[39][0] and "tuple[N, Literal[4]]" in errors[39][0], result.stdout
    assert "tuple[int]" in errors[52][0], result.stdout
    notes = reveals_by_line(result)
    # A local that is returned has `Any` there; one that is not keeps `int`.
    assert notes[30] == '"numpy.ndarray[tuple[Any], numpy.dtype[numpy.float64]]"', result.stdout
    assert notes[44] == '"numpy.ndarray[tuple[int], numpy.dtype[numpy.float64]]"', result.stdout


_FAM = "numpy.dtype[numpy.floating[Any]]"
_INTP = f"numpy.dtype[numpy.signedinteger[{_NB}_32Bit | {_NB}_64Bit]]"


def test_coverage_batch_2() -> None:
    # Issue 298: np.arange with an arithmetic bound or a literal start.
    # Issue 300: np.array of numpy scalars and of rows written as tuples.
    # Issue 301: axis reductions and cumsum on the float family.
    # Issue 302: a comparison with a numpy scalar of any width.
    # Issue 303: a builder whose dtype= argument is Any keeps its shape.
    # Issue 304: reduceat with an int-sized index array, and the dtype of
    # add / multiply / logical_* in reduce, accumulate and reduceat.
    result = run_mypy(FIXTURES / "coverage_batch_2.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [23, 43, 48, 65], result.stdout
    assert "cannot assign value of shape (M+1,) into target of shape (M,)" in errors[23][0], result.stdout
    assert "tuple[Literal[2]]" in errors[43][0] and "tuple[Literal[3]]" in errors[43][0], result.stdout
    assert "Literal[3]]" in errors[48][0] and "tuple[int, Literal[4]]" in errors[48][0], result.stdout
    assert "tuple[M]" in errors[65][0] and "tuple[N]" in errors[65][0], result.stdout
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[M+1], {_INTP}]"',
        15: f'"{_ND}[tuple[M], {_INTP}]"',
        16: f'"{_ND}[tuple[M+1], {_INTP}]"',
        17: f'"{_ND}[tuple[N+1], {_INTP}]"',
        18: f'"{_ND}[tuple[Literal[5]], {_INTP}]"',
        19: f'"{_ND}[tuple[int], {_INTP}]"',
        20: f'"{_ND}[tuple[int], {_INTP}]"',
        27: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        28: f'"{_ND}[tuple[Literal[2]], {_F32}]"',
        29: f'"{_ND}[tuple[Literal[2]], numpy.dtype[Any]]"',
        30: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        31: f'"{_ND}[tuple[Literal[2]], numpy.dtype[Any]]"',
        32: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        33: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        # an `Any` next to a certain scalar: one value, or numpy refuses the ragged display
        34: f'"{_ND}[tuple[Literal[2]], numpy.dtype[Any]]"',
        36: f'"{_ND}[tuple[?U@36, Literal[3]], numpy.dtype[Any]]"',
        37: f'"{_ND}[tuple[?U@37, Literal[3]], {_F64}]"',
        38: f'"{_ND}[tuple[Literal[3], Literal[2]], {_F32}]"',
        39: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
        52: f'"{_ND}[tuple[N], {_FAM}]"',
        53: f'"{_ND}[tuple[N], {_FAM}]"',
        54: f'"{_ND}[tuple[M], {_FAM}]"',
        55: f'"{_ND}[tuple[Literal[1], M], {_FAM}]"',
        56: f'"{_ND}[tuple[N], {_FAM}]"',
        57: f'"{_ND}[tuple[N], {_FAM}]"',
        58: f'"{_ND}[tuple[N], {_FAM}]"',
        59: f'"{_ND}[tuple[N, M], {_FAM}]"',
        60: f'"{_ND}[tuple[M*N], {_FAM}]"',
        61: '"numpy.floating[Any]"',
        69: f'"{_ND}[tuple[N], {_BOOL}]"',
        70: f'"{_ND}[tuple[N], {_BOOL}]"',
        71: f'"{_ND}[tuple[N], {_BOOL}]"',
        72: f'"{_ND}[tuple[N], {_BOOL}]"',
        73: f'"{_ND}[tuple[N], {_BOOL}]"',
        74: f'"{_ND}[tuple[N], {_BOOL}]"',
        75: f'"{_ND}[tuple[N], {_BOOL}]"',
        76: f'"{_ND}[tuple[N], {_BOOL}]"',
        80: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        81: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        82: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        83: f'"{_ND}[tuple[N, Literal[3]], numpy.dtype[Any]]"',
        84: f'"{_ND}[tuple[N], numpy.dtype[Any]]"',
        85: f'"{_ND}[tuple[int, int], {_F32}]"',
        86: f'"{_ND}[tuple[Literal[2], Literal[3]], numpy.dtype[Any]]"',
        87: f'"{_ND}[tuple[int, Literal[2]], numpy.dtype[Any]]"',
        91: f'"{_ND}[tuple[int], {_F64}]"',
        92: f'"{_ND}[tuple[K], {_F64}]"',
        93: f'"{_ND}[tuple[int], {_F32}]"',
        94: f'"{_ND}[tuple[K], {_BOOL}]"',
        95: f'"{_ND}[tuple[int], {_BOOL}]"',
        96: f'"{_ND}[tuple[K], {_I64}]"',
        97: f'"{_ND}[tuple[N], {_F32}]"',
        98: '"numpy.bool[bool]"',
    }, result.stdout
    assert _run_fixture("coverage_batch_2.py") == [
        "(4,) (5,) (5,) (5,)",
        "float64 float32 float64",
        "float64 float64 float32",
        "(2, 3) (2,)",
        "(3,) (4,) (1, 4) (3, 4)",
        "float32 float32 float32 float32 (12,)",
        "(3,) bool (3,)",
        "(2, 3) float32",
        "(2,) float32 bool",
        "int64 float32 bool",
    ]


def test_return_transposed_is_not_let_through() -> None:
    # Issue 297: a plain `int` size fits a declared name at a return
    # (issues 269/271), and a name fits a declared `int`, so `(int, N)`
    # passed where `(N, int)` is declared. The `int` is kept when the
    # name declared on its axis is a size of the value on another axis.
    result = run_mypy(FIXTURES / "bad_ret_transposed.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 18, 24, 28], result.stdout
    for line in (13, 18, 24, 28):
        assert len(errors[line]) == 1 and errors[line][0].endswith("[return-value]"), result.stdout
    assert 'got "ndarray[tuple[int, N]' in errors[13][0] and "tuple[N, int]" in errors[13][0], result.stdout
    assert 'got "ndarray[tuple[N, int]' in errors[18][0] and "tuple[int, N]" in errors[18][0], result.stdout
    assert "| None" in errors[24][0], result.stdout
    assert "tuple[N, int, Any]" in errors[28][0] and "tuple[int, N, int]" in errors[28][0], result.stdout
    assert _run_fixture("bad_ret_transposed.py") == ["(2, 3) (3, 2) (3, 2) (3, 2, 4)"]


def test_index_record_survives_a_selection() -> None:
    # Issue 305: `rows[known]`, `rows[1:]` and `rows[order]` still hold
    # positions on the size `rows` does. Silent with numty-names off, like every
    # report of one named size on an axis of another.
    fixture = FIXTURES / "index_selection.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    on = _errors_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    assert sorted(on) == [15, 17, 19, 20, 31], on
    for line in (15, 17, 19, 20):
        assert len(on[line]) == 2, on
        assert "index positions on axis 0 (shape (P, E)): E and P are different names" in on[line][0], on
        assert "index positions on axis 1 (shape (P, E)): P and E are different names" in on[line][1], on
        assert all(text.endswith("[numty-names]") for text in on[line]), on
    # The demo's IndexError line: since issue 333 `np.array([True, ...])`
    # is a bool mask, so `c[k]` keeps the record of `np.arange(5)`. The
    # tuple target `r, c = np.array(...), np.arange(5)` gives that record
    # to `c` alone, so `t[r[k], c[k]]` on line 29 is clean.
    assert len(on[31]) == 1, on
    assert "index positions on 5 used on axis 0 of size 3 (shape (3, 5))" in on[31][0], on
    assert _run_fixture("index_selection.py") == ["(3,)", "IndexError"]


def test_polars_to_numpy_cast_chain() -> None:
    # Issue 299: the cast is seen behind the Series methods that keep the
    # dtype (fill_null, fill_nan, drop_nulls, sort, head, ...), `astype`
    # names the dtype of an array of unknown rank for `float` as for
    # `np.float64`, and `astype(d)` with a dtype variable keeps an
    # `int`-sized array. A method that is not on the list (`cum_sum`)
    # and a plain `fill_null` with no cast keep polars' own answer.
    pytest.importorskip("polars")
    result = run_mypy(FIXTURES / "polars_cast_chain.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [36], result.stdout
    assert "tuple[int, Literal[1]]" in errors[36][0] and errors[36][0].endswith("[return-value]"), result.stdout
    polars_answer = '"numpy.ndarray[Any, Any]"'
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[int], {_F64}]"',
        17: f'"{_ND}[tuple[int], {_F32}]"',
        18: f'"{_ND}[tuple[int], {_F64}]"',
        19: f'"{_ND}[tuple[int], {_F64}]"',
        20: f'"{_ND}[tuple[int], numpy.dtype[Any]]"',
        21: polars_answer,
        22: f'"{_ND}[tuple[int, int], numpy.dtype[Any]]"',
        23: polars_answer,
        24: f'"{_ND}[Any, {_F64}]"',
        25: f'"{_ND}[Any, {_F64}]"',
        26: f'"{_ND}[Any, {_BOOL}]"',
        30: f'"{_ND}[tuple[N], numpy.dtype[FloatT]]"',
        31: f'"{_ND}[tuple[int], numpy.dtype[FloatT]]"',
        32: f'"{_ND}[tuple[int], {_F32}]"',
    }, result.stdout
    assert _run_fixture("polars_cast_chain.py") == [
        "(3,) float32",
        "(2,) float64",
        "float64 (3,)",
    ]


# Issue 329: in-place results must equal a symbolic target, and indexed
# assignment into a buffer with an `int` axis checks the known axes.
def test_bad_inplace_symbolic_fit() -> None:
    # A size over names that grows a literal-1 axis fits only at size 1,
    # as `4` into `1` does not; literal value sizes that set one target
    # size to two values fit no size, and `(3, 3)` does not even
    # broadcast with `(N, N+1)`. An `int` target axis keeps the other
    # axes checked.
    result = run_mypy(FIXTURES / "bad_inplace_symbolic_fit.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 19, 23, 28], result.stdout
    assert "in-place result (N, N, M) does not fit target (N, 1, M)" in errors[15][0], result.stdout
    assert "in-place result (2, 3) does not fit target (d, d)" in errors[19][0], result.stdout
    assert "N+1 vs 3 at trailing axis 0 never fit at once (shapes (N, N+1) vs (3, 3))" in errors[23][0], result.stdout
    assert "N vs N+1" in errors[28][0], result.stdout
    for line in errors:
        assert errors[line][0].endswith("[numty-broadcast]"), result.stdout
    assert _run_fixture("bad_inplace_symbolic_fit.py") == [
        "non-broadcastable output operand",
        "operands could not be broadcast together",
    ]


def test_bad_setitem_int_axis() -> None:
    result = run_mypy(FIXTURES / "bad_setitem_int_axis.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 19], result.stdout
    assert "cannot assign value of shape (N+1,) into target of shape (N,)" in errors[14][0], result.stdout
    assert "cannot assign value of shape (N, 4) into target of shape (N, 3)" in errors[19][0], result.stdout
    assert _run_fixture("bad_setitem_int_axis.py") == ["could not broadcast input array from shape (5,)"]


def test_inplace_setitem_int_ok() -> None:
    # A literal against one symbolic size, two different names, and an
    # `int` axis on either side are never errors by themselves.
    result = run_mypy(FIXTURES / "inplace_setitem_int_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[24] == f'"numpy.ndarray[tuple[N, N, M], {_F64}]"', result.stdout
    assert notes[43] == f'"numpy.ndarray[tuple[N, int], {_F64}]"', result.stdout
    assert _run_fixture("inplace_setitem_int_ok.py") == ["ok"]


def test_own_size_bindings() -> None:
    # Issue 332: a local returned under a free name takes it at every
    # binding that holds one size (a tuple target, a conditional, both
    # branches of an `if`, where an `int` fits); `np.nonzero(m)[0]` is a
    # selection count as `np.flatnonzero(m)` is, and fits `I64[K]` and
    # `Intp[K]`; a free name next to an `int` axis is an unknown at the
    # call (it was `Never`); a property read through a union receiver
    # is the object's size (it leaked the class's raw `K`).
    result = run_mypy(FIXTURES / "own_size_bindings.py")
    assert result.returncode == 0, result.stdout
    assert "error:" not in result.stdout
    notes = reveals_by_line(result)
    assert notes[86] == f'"numpy.ndarray[tuple[?k.K], {_F64}]"', result.stdout
    assert notes[103] == f'"numpy.ndarray[tuple[?R@102, int], {_F64}]"', result.stdout
    assert notes[104] == (
        f'"tuple[numpy.ndarray[tuple[?R@104, int], {_F64}], numpy.ndarray[tuple[?R@104], {_F64}]]"'
    ), result.stdout
    assert _run_fixture("own_size_bindings.py") == [
        "(2,) (2,) (2,)",
        "(0,) (2,)",
        "(2,) (2,) (2,)",
        "(3, 2) (3, 2) (3,)",
        "(4,) 3",
    ]
    on = run_mypy(FIXTURES / "own_size_bindings.py", flags=("--enable-error-code", "numty-names"))
    assert "error:" not in on.stdout, on.stdout


def test_own_size_rebound() -> None:
    # Issue 332: a rebound parameter or local takes the free name where
    # it is rebound. mypy's default keeps a variable's first type, so
    # there the rebinding is mypy's own [assignment] error, and so is
    # the second branch of `grad` (its (N, N, D) is not (N, N, K)): the
    # binding that disagrees, not the first `return`. With redefinition
    # allowed the file checks clean.
    fixture = FIXTURES / "own_size_rebound.py"
    errors = _errors_by_line(run_mypy(fixture))
    assert sorted(errors) == [21, 22, 27, 28, 35], errors
    for line in (21, 27):
        assert errors[line][0].endswith("[assignment]") and '"ndarray[tuple[K]' in errors[line][0], errors
    assert errors[35][0].endswith("[assignment]") and "tuple[N, N, D]" in errors[35][0], errors
    clean = run_mypy(fixture, flags=("--allow-redefinition",))
    assert clean.returncode == 0, clean.stdout
    assert _run_fixture("own_size_rebound.py") == ["(2,) (2,) (2, 2, 1)"]


def test_bad_own_size_bindings() -> None:
    # Issue 332: two selection counts under one free name are still
    # refused when a local holds them: the binding that disagrees keeps
    # its own size and is reported there (at the `return` with
    # redefinition allowed). A plain local is no declaration, so a
    # rebinding of one that holds `K` does not take `K` from it, and a
    # name a parameter binds still refuses `np.nonzero(m)[0]`.
    fixture = FIXTURES / "bad_own_size_bindings.py"
    errors = _errors_by_line(run_mypy(fixture))
    assert sorted(errors) == [17, 27, 33, 42, 46, 50, 56], errors
    for line in (17, 27, 56):
        assert len(errors[line]) == 1 and errors[line][0].endswith("[assignment]"), errors
    for line in (33, 42, 46, 50):
        assert len(errors[line]) == 1 and errors[line][0].endswith("[return-value]"), errors
    assert "?J@41" in errors[42][0], errors
    assert '"ndarray[tuple[?U@50]' in errors[50][0] and "tuple[N]" in errors[50][0], errors
    redef = _errors_by_line(run_mypy(fixture, flags=("--allow-redefinition",)))
    assert sorted(redef) == [18, 28, 33, 42, 46, 50], redef
    assert all(text.endswith("[return-value]") for texts in redef.values() for text in texts), redef
    assert _run_fixture("bad_own_size_bindings.py") == ["(2,) (1,)"]


# Issue 331: unions with `None` or a scalar, `.T`, call-site binding and
# co-derived pairing on unions.


def test_optional_average_weights() -> None:
    # Issue 331: `weights: F64[7] | None` is checked and solved per member
    # (it was `ndarray[Any, Any]` and silent); named sizes are numty-names.
    fixture = FIXTURES / "bad_optional_weights.py"
    result = run_mypy(fixture, flags=NAMES_OFF)
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16], result.stdout
    for line in (15, 16):
        assert "average weights length 7 does not match axis 1 size 2" in errors[line][0], result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        13: f'"{_ND}[tuple[Literal[2]], {_F64}]"',
        14: f'"{_ND}[tuple[K], {_F64}]"',
    }, result.stdout
    on = _errors_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    assert sorted(on) == [15, 16, 17], on
    assert "N and K are different names  [numty-names]" in on[17][0], on


def test_union_scalar_ok() -> None:
    # Issue 331: `F64[M] | float` and a `float | int` threshold keep the
    # shape (they were `ndarray[Any, Any]` and `(Any, ...)`).
    result = run_mypy(FIXTURES / "union_scalar_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N, M], {_F64}]"',
        13: f'"{_ND}[tuple[N, M], {_F64}]"',
        14: f'"{_ND}[tuple[N, M], {_F64}]"',
        20: f'"{_ND}[tuple[N], {_BOOL}]"',
        21: f'"{_ND}[tuple[N], {_BOOL}]"',
    }, result.stdout


def test_bad_union_scalar() -> None:
    # Issue 331: the array member of `F64[3] | float` is checked.
    result = run_mypy(FIXTURES / "bad_union_scalar.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [6, 7], result.stdout
    assert all(len(errors[line]) == 1 for line in (6, 7)), result.stdout
    assert "(shapes (2, 2) vs (3,))  [numty-broadcast]" in errors[6][0], result.stdout
    assert "(shapes (3,) vs (2, 2))  [numty-broadcast]" in errors[7][0], result.stdout


def test_union_concat_ok() -> None:
    # Issue 331: concatenate / hstack over an if-joined union distribute
    # per member (they were `(Any, ...)`); a loop accumulator still ends
    # on the stubs, not on the members of the last pass.
    result = run_mypy(FIXTURES / "union_concat_ok.py", flags=("--allow-redefinition",))
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[N+1], {_F64}] | {_ND}[tuple[?U@12+1], {_F64}]"',
        14: f'"{_ND}[tuple[2*N], {_F64}] | {_ND}[tuple[2*?U@12], {_F64}]"',
        15: f'"{_ND}[tuple[N+1], {_F64}] | {_ND}[tuple[?U@12+1], {_F64}]"',
        23: (
            f'"{_ND}[tuple[Literal[0], Literal[3]], {_F64}] | {_ND}[tuple[Literal[1], Literal[3]], {_F64}]'
            f' | {_ND}[tuple[Any, ...], numpy.dtype[Any]]"'
        ),
    }, result.stdout


def test_union_transpose_ok() -> None:
    # Issue 331: `.T` of `(M, N) | (Any, ...)` had the untransposed (M, N)
    # as a third member, which failed the return.
    result = run_mypy(FIXTURES / "union_transpose_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[N, M], {_F64}] | {_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
    }, result.stdout


def test_bad_union_callsite() -> None:
    # Issue 331: a union (or optional) actual is checked per member at a
    # call of a user function; co-derived actuals pair index-wise.
    fixture = FIXTURES / "bad_union_callsite.py"
    result = run_mypy(fixture, flags=NAMES_OFF)
    errors = _errors_by_line(result)
    assert sorted(errors) == [23, 24], result.stdout
    for line in (23, 24):
        assert len(errors[line]) == 1, result.stdout
        assert "call-site shape conflict for 'N': 3" in errors[line][0], result.stdout
        assert errors[line][0].endswith("[numty-callsite]"), result.stdout
    on = _errors_by_line(run_mypy(fixture, flags=("--enable-error-code", "numty-names")))
    assert sorted(on) == [23, 24, 29], on
    assert "call-site binding of 'T'" in on[29][0] and "T and N are different names" in on[29][0], on


def test_union_append_ok() -> None:
    # Issue 331: `np.append(1 - y, y)` with `y` a union pairs the members
    # index-wise; the cartesian (N, 3*K) member was impossible.
    result = run_mypy(FIXTURES / "union_append_ok.py", flags=("--allow-redefinition",))
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N, 2*K], {_F64}] | {_ND}[tuple[N, 4*K], {_F64}]"',
    }, result.stdout


# Issue 324: a string-spec word and the declared TypeVar of the same name
# are one size: a bare or string body annotation, a union local, a local
# variable named like the word, and overloads (formula specs included).
def test_strspec_declared_word_ok() -> None:
    result = run_mypy(FIXTURES / "strspec_declared_word_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        77: f'"tuple[{_ND}[tuple[K, G], {_F64}], {_ND}[tuple[K], {_F64}]]"',
        81: f'"{_ND}[tuple[Literal[3], Literal[3]], {_F64}]"',
        82: f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}]"',
        83: f'"tuple[{_ND}[tuple[Literal[2], Literal[3]], {_F64}], {_ND}[tuple[Literal[2]], {_F64}]]"',
        84: f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}]"',
    }, result.stdout
    assert _run_fixture("strspec_declared_word_ok.py") == [
        "(3, 3)",
        "(5, 3)",
        "[(2, 3), (2,)]",
        "(5, 3)",
        "[(2, 4), (2,)]",
    ]


# Issue 324: the bad twin. Sharing the word's size must not merge it
# with others: a size the body binds alone stays its own (it once took
# an id of a signature word), and real mismatches are still reported.
def test_bad_strspec_declared_word() -> None:
    result = run_mypy(FIXTURES / "bad_strspec_declared_word.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 18, 19, 24, 35], result.stdout
    got_t = 'type "ndarray[tuple[T], dtype[float64]]", variable has type "ndarray[tuple[N]'
    got_r = 'type "ndarray[tuple[R], dtype[float64]]", variable has type "ndarray[tuple[N]'
    assert got_t in errors[14][0], result.stdout
    assert got_r in errors[19][0], result.stdout
    assert "tuple[n_samples, n_features]" in errors[24][0], result.stdout
    assert "tuple[n_features, n_samples]" in errors[24][0], result.stdout
    assert "tuple[Literal[3], Literal[3]]" in errors[35][0], result.stdout
    assert all(text.endswith("[assignment]") for line in errors.values() for text in line), result.stdout
    assert _run_fixture("bad_strspec_declared_word.py") == ["(3, 3)"]


def _run_mypy_env(
    path: Path, cache: Path, *, strict: bool
) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("NUMTY_STRICT", None)
    if strict:
        env["NUMTY_STRICT"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(cache), str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_strict_mode_keeps_every_type(tmp_path: Path) -> None:
    # Issue 334: NUMTY_STRICT=1 changed what was inferred. Its report was
    # raised inside mypy's overload, union and operator checks, which
    # take any error as "this does not match": correct calls got
    # [call-overload] / [operator] / [arg-type] and other types. The
    # same file now gives identical output apart from [numty-unsolved].
    fixture = FIXTURES / "strict_mode.py"
    plain = _run_mypy_env(fixture, tmp_path / "plain", strict=False)
    strict = _run_mypy_env(fixture, tmp_path / "strict", strict=True)
    assert plain.returncode == 1 and strict.returncode == 1, strict.stdout
    assert reveals_by_line(plain) == reveals_by_line(strict), (plain.stdout, strict.stdout)
    lines = strict.stdout.splitlines()
    unsolved = [line for line in lines if line.endswith("[numty-unsolved]")]
    others = [line for line in lines if not line.endswith("[numty-unsolved]") and not line.startswith("Found ")]
    assert others == [line for line in plain.stdout.splitlines() if not line.startswith("Found ")], (
        plain.stdout,
        strict.stdout,
    )
    # Only calls numty does not solve: not `.dtype`, `finfo(...).eps` or
    # a `for` over range() (lines 35-38), and not the in-place ops, whose
    # shapes are checked (39-42; 42 is the broadcast error). np.diagonal
    # (22) and np.unique's tuple (31) are solved since issue 330; `Q.T @ X`
    # with an `int` dim and the svd of it (27, 29) since issues 333 and 330.
    assert sorted(int(line.split(":")[1]) for line in unsolved) == [14, 15, 16], strict.stdout
    errors = _errors_by_line(plain)
    assert sorted(errors) == [42], plain.stdout
    assert "H vs H-1" in errors[42][0] and errors[42][0].endswith("[numty-broadcast]"), plain.stdout


def test_strict_mode_fixture_keeps_eps_shape() -> None:
    # Issue 334: the eps sum keeps its shape (strict made it Any, with an
    # [operator] error). A union argsort stays the stubs' answer in both
    # modes: solving it per member made free-name returns of rebound
    # locals fail on correct code (sklearn's _binary_clf_curve).
    notes = reveals_by_line(run_mypy(FIXTURES / "strict_mode.py"))
    assert notes[21] == f'"{_ND}[tuple[c], {_F64}]"', notes


def test_strict_mode_is_in_the_cache_key(tmp_path: Path) -> None:
    # Issue 334: a NUMTY_STRICT=1 run on a cache written without it
    # reported the cached success. The setting is plugin config data now.
    fixture = FIXTURES / "strict_mode.py"
    cache = tmp_path / "cache"
    first = _run_mypy_env(fixture, cache, strict=False)
    assert "[numty-unsolved]" not in first.stdout, first.stdout
    second = _run_mypy_env(fixture, cache, strict=True)
    assert "[numty-unsolved]" in second.stdout, second.stdout
    third = _run_mypy_env(fixture, cache, strict=False)
    assert "[numty-unsolved]" not in third.stdout, third.stdout



def test_size_int_is_a_scalar_in_arithmetic(tmp_path: Path) -> None:
    # Issue 325: an `int` typed by a size TypeVar (`X.shape[0]`, `len(X)`)
    # is a Python int in array arithmetic, like `float(X.shape[0])` is a
    # Python float: `X / len(X)` kept no rank, and under NUMTY_STRICT=1
    # `n_samples * p` was Any. The transposed covariance and the mean over
    # the wrong axis are now reported at the return.
    bad = run_mypy(FIXTURES / "bad_size_scalar_cov.py")
    assert bad.returncode == 1, bad.stdout
    errors = _errors_by_line(bad)
    assert sorted(errors) == [12, 16], bad.stdout
    assert 'got "ndarray[tuple[N, N]' in errors[12][0] and errors[12][0].endswith("[return-value]"), bad.stdout
    assert 'got "ndarray[tuple[D]' in errors[16][0] and errors[16][0].endswith("[return-value]"), bad.stdout
    assert _run_fixture("bad_size_scalar_cov.py") == ["(5, 5) (3,)"]
    fixture = FIXTURES / "size_scalar_arith_ok.py"
    ok = run_mypy(fixture)
    assert ok.returncode == 0, ok.stdout
    assert reveals_by_line(ok) == {
        14: f'"{_ND}[tuple[N, D], {_F64}]"',
        15: f'"{_ND}[tuple[N, D], {_F64}]"',
        16: f'"{_ND}[tuple[C], {_F64}]"',
        17: f'"{_ND}[tuple[N, D], {_F64}]"',
        18: f'"{_ND}[tuple[N], {_F64}]"',
        19: f'"{_ND}[tuple[N], {_I64}]"',
        20: f'"{_ND}[tuple[D], {_F32}]"',
        21: f'"{_ND}[tuple[N, D], {_F64}]"',
    }, ok.stdout
    assert _run_fixture("size_scalar_arith_ok.py") == ["(5, 3) (5, 3) (3, 3)", "float64 int64 float32"]
    # Under NUMTY_STRICT=1 the function body proves every step.
    strict = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), str(fixture)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), "NUMTY_STRICT": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    in_body = [
        line for line in strict.stdout.splitlines() if ": error:" in line and int(line.split(":")[1]) < 23
    ]
    assert in_body == [], strict.stdout
    assert reveals_by_line(strict) == reveals_by_line(ok), strict.stdout


def test_own_size_a_constant_apart() -> None:
    # Issue 328: a size a call chose (`?K@17`) and one mask's count are
    # one size, like a name, so `?K-1` against `?K-2` is a default error
    # worded like `N-2` against `N-1`, not two names, and the `np.where`
    # around one no longer gets a `tuple[Never, ...]` [arg-type].
    fixture = FIXTURES / "bad_own_size_offset.py"
    for result in (run_mypy(fixture, flags=NAMES_OFF), run_mypy(fixture)):
        assert result.returncode == 1, result.stdout
        errors = _errors_by_line(result)
        assert sorted(errors) == [16, 18, 19, 21, 24], result.stdout
        assert all(len(errors[line]) == 1 for line in errors), result.stdout
        assert all(errors[line][0].endswith("[numty-broadcast]") for line in errors), result.stdout
        assert "?K@17-1 vs ?K@17-2 (shapes (?K@17-1,) vs (?K@17-2,))" in errors[18][0], result.stdout
        assert "?K@17-1 vs ?K@17 " in errors[19][0], result.stdout
        assert "?K@17-2 vs ?K@17-1 " in errors[21][0], result.stdout
        assert "?U@23-1 vs ?U@23 " in errors[24][0], result.stdout
        assert "Never" not in result.stdout and "different names" not in result.stdout, result.stdout
    assert _run_fixture("bad_own_size_offset.py") == [
        "operands could not be broadcast together with shapes (3,) (2,) ",
        "operands could not be broadcast together with shapes (3,) (4,)",
    ]
    # A call or a mask variable in a loop or a comprehension gives a size
    # per run: two runs may differ by one, so only numty-names reports it,
    # as `1 apart` and with no [operator] follow-on.
    fixture = FIXTURES / "own_size_offset_loop_ok.py"
    assert run_mypy(fixture, flags=NAMES_OFF).returncode == 0
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [17, 22, 24], on.stdout
    for line in (17, 22, 24):
        assert len(errors[line]) == 1 and errors[line][0].endswith("are 1 apart  [numty-names]"), on.stdout
    assert "?K@16-1 and ?K@16 are 1 apart" in errors[17][0], on.stdout
    assert _run_fixture("own_size_offset_loop_ok.py") == ["(3,) (2,) (2,)"]


def test_free_name_rebound_union_ok() -> None:
    # Regression guard for the issue 331/332/334 bundle: solving a union
    # argument per member made `y = y[order]` after an if-joined filter a
    # different unknown per array, so correct free-name returns failed.
    result = run_mypy(FIXTURES / "free_name_rebound_union_ok.py", flags=("--allow-redefinition",))
    assert result.returncode == 0, result.stdout


def _messages_by_line(result: "subprocess.CompletedProcess[str]") -> dict[int, list[str]]:
    """Error messages per line, without the `path:line: error: ` prefix."""
    return {
        line: [text.split(": error: ", 1)[1] for text in texts]
        for line, texts in _errors_by_line(result).items()
    }

# Issue 335: `F64[()]` is a 0-d array for every head, and `Arr[T, ()]`
# for the generic one; it was refused ("takes at least one dim") and
# the parameter became Any.
def test_zero_d_head_ok() -> None:
    result = run_mypy(FIXTURES / "zero_d_head_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        27: f'"{_ND}[tuple[()], numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]"',
        28: f'"{_ND}[tuple[()], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]]"',
        29: f'"{_ND}[tuple[()], numpy.dtype[numpy.bool[bool]]]"',
        30: f'"{_ND}[tuple[()], numpy.dtype[numpy.floating[Any]]]"',
        31: f'"{_ND}[tuple[()], {_F64}]"',
        39: f'"{_ND}[tuple[()], {_F64}]"',
        40: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        41: f'"{_ND}[tuple[()], numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._32Bit]]]"',
    }, result.stdout
    assert _run_fixture("zero_d_head_ok.py") == [
        "() float64",
        "(3,) float64",
        "() int32",
        "() float32",
        "() int64",
        "() bool",
        "() float64",
        "() float64",
    ]


def test_bad_zero_d_head() -> None:
    result = run_mypy(FIXTURES / "bad_zero_d_head.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [11, 14, 17], result.stdout
    assert all(len(errors[line]) == 1 for line in errors), result.stdout
    assert errors[11][0].endswith(
        'Incompatible return value type (got "ndarray[tuple[N], dtype[float64]]",'
        ' expected "ndarray[tuple[()], dtype[float64]]")  [return-value]'
    ), result.stdout
    assert errors[14][0].endswith(
        "F64 takes () only on its own, for a 0-d array; other dims go flat,"
        " e.g. F64[N, M]  [numty-annotation]"
    ), result.stdout
    assert errors[17][0].endswith(
        'F64 string dims must name at least one dim, e.g. "batch features";'
        " a 0-d array is F64[()]  [numty-annotation]"
    ), result.stdout
    assert _run_fixture("bad_zero_d_head.py") == ["(3,)"]


# Issue 335: a head inside a generic container alias (`list[F64[N, int]]`)
# said 'F64 dim "N" must be a TypeVar', although N is one: mypy analyzes
# the right-hand side once with TypeVars left unbound, before it knows
# the line is an alias.
def test_head_generic_alias_ok() -> None:
    result = run_mypy(FIXTURES / "head_generic_alias_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        28: f'"tuple[{_ND}[tuple[N, H], {_F64}], {_ND}[tuple[H], {_F64}]]"',
        29: f'"dict[str, {_ND}[tuple[N, Literal[3]], {_F64}]]"',
        30: f'"list[{_ND}[tuple[N], numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]]]"',
        35: f'"tuple[{_ND}[tuple[Literal[2], Literal[4]], {_F64}], {_ND}[tuple[Literal[4]], {_F64}]]"',
    }, result.stdout
    assert _run_fixture("head_generic_alias_ok.py") == ["[(2, 4), (4,)]", "[(2, 4), (4,)]", "[(2, 3)]", "[(2,)]"]


def test_bad_head_generic_alias() -> None:
    result = run_mypy(FIXTURES / "bad_head_generic_alias.py")
    errors = _messages_by_line(result)
    assert sorted(errors) == [14, 18], result.stdout
    assert errors[14] == [
        'Incompatible return value type (got "tuple[ndarray[tuple[N, H], dtype[float64]],'
        ' ndarray[tuple[H], dtype[float64]]]", expected "tuple[ndarray[tuple[H, N], dtype[float64]],'
        ' ndarray[tuple[N], dtype[float64]]]")  [return-value]'
    ], result.stdout
    assert errors[18] == [
        'Incompatible return value type (got "ndarray[tuple[H], dtype[float64]]",'
        ' expected "ndarray[tuple[N], dtype[float64]]")  [return-value]'
    ], result.stdout
    assert _run_fixture("bad_head_generic_alias.py") == ["(2, 4) (4,)"]


# Issue 335: an einsum error came with one [arg-type] per operand quoting
# the bool overload, a correct operand included. Every einsum error is
# now the one numty error.
def test_bad_einsum_followon() -> None:
    result = run_mypy(FIXTURES / "bad_einsum_followon.py")
    errors = _messages_by_line(result)
    assert errors == {
        13: ["einsum subscript 'ijl' has 3 labels but operand has rank 2 (shape (N, N))  [numty-shape]"],
        14: ["einsum subscript 'jk' has 2 labels but operand has rank 3 (shape (N, N, T))  [numty-shape]"],
        15: ["einsum subscripts describe 2 operand(s) but 1 array(s) given  [numty-shape]"],
        16: ["einsum output subscript 'q' never appeared in an input  [numty-axis]"],
    }, result.stdout
    assert _run_fixture("bad_einsum_followon.py") == ["(2, 2)"]


# Issue 335: a call through a callback Protocol with positional-only
# parameters named them `argument '?'` in the call-site reports.
def test_bad_callsite_posonly() -> None:
    fixture = FIXTURES / "bad_callsite_posonly.py"
    conflict = (
        "call-site shape conflict for 'U': 3 (argument 'Z', axis 1)"
        " vs 4 (argument 'delta', axis 1)  [numty-callsite]"
    )
    assert _messages_by_line(run_mypy(fixture, flags=NAMES_OFF)) == {27: [conflict]}
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    names = (
        "call-site binding of 'U' (argument 'Z', axis 1, and argument 'delta', axis 1):"
        " H and K are different names  [numty-names]"
    )
    assert _messages_by_line(on) == {22: [names], 23: [names], 27: [conflict]}, on.stdout
    assert _run_fixture("bad_callsite_posonly.py") == ["(2, 3) (2, 3)", "(2, 3) (2, 3)"]


def test_matrix_ops_symbolic() -> None:
    # Issue 330: np.eye / np.identity of a size read from a shape (or a
    # formula over one), np.diag / np.diagonal / .diagonal(), np.outer,
    # np.cov, np.count_nonzero(axis=) and np.unique(return_*) keep
    # symbolic shapes; they were ndarray[Any, Any] or (int, int) before.
    result = run_mypy(FIXTURES / "matrix_symbolic_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[D, D], {_F64}]"',
        16: f'"{_ND}[tuple[D, D], {_F64}]"',
        17: f'"{_ND}[tuple[D+1, D+1], {_F64}]"',
        18: f'"{_ND}[tuple[D, N], {_I64}]"',
        19: f'"{_ND}[tuple[D, D], {_F64}]"',
        20: f'"{_ND}[tuple[D, D], {_F64}]"',
        24: f'"{_ND}[tuple[D], {_F64}]"',
        25: f'"{_ND}[tuple[D, D], {_F64}]"',
        26: f'"{_ND}[tuple[D+2, D+2], {_F64}]"',
        27: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        28: f'"{_ND}[tuple[?U@28], {_F64}]"',
        29: f'"{_ND}[tuple[D], {_F64}]"',
        30: f'"{_ND}[tuple[D], {_F64}]"',
        31: f'"{_ND}[tuple[C, D], {_F64}]"',
        32: '"numpy.float64"',
        36: f'"{_ND}[tuple[N, D], {_F64}]"',
        37: f'"{_ND}[tuple[D*N, D], {_F64}]"',
        38: f'"{_ND}[tuple[N, D], {_F64}]"',
        42: f'"{_ND}[tuple[D, D], {_F64}]"',
        43: f'"{_ND}[tuple[D, D], {_F64}]"',
        44: f'"{_ND}[tuple[N, N], {_F64}]"',
        45: f'"{_ND}[tuple[()], {_F64}]"',
        50: f'"{_ND}[tuple[N], {_I64}]"',
        51: f'"{_ND}[tuple[Literal[1], D], {_I64}]"',
        # The values and their counts share one unknown size.
        53: f'"{_ND}[tuple[?U@52], {_INTP}]"',
        54: f'"{_ND}[tuple[?U@52], {_I64}]"',
        55: f'"{_ND}[tuple[?U@52], {_F64}]"',
        # The inverse maps every input element back: the input's shape.
        57: f'"{_ND}[tuple[N], {_I64}]"',
        58: f'"tuple[{_ND}[tuple[?U@58], numpy.dtype[numpy.bool[bool]]], {_ND}[tuple[N, D], {_I64}]]"',
    }, result.stdout
    assert _run_fixture("matrix_symbolic_ok.py") == [
        "(3, 3) (4, 4) (3, 5) (3, 3)",
        "(3,) (3, 3) (5, 5) (3,) (3,) (4, 3)",
        "(5, 3) (15, 3)",
        "(3, 3) (3, 3) (5, 5) ()",
        "(5,) (1, 3) (3,) (5,)",
        "(5, 3)",
    ]


def test_matrix_ops_symbolic_errors() -> None:
    # Issue 330: an off-by-one identity, cov over the wrong axis, swapped
    # outer operands, a diagonal over the batch axis and a per-label
    # count where a per-sample one is declared, all from sklearn.
    result = run_mypy(FIXTURES / "bad_matrix_symbolic.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 19, 23, 27, 31, 35], result.stdout
    assert all(len(errors[line]) == 1 for line in errors), result.stdout
    assert errors[14][0].endswith(
        "broadcast shapes disagree at trailing axis 0: D vs D+1 (shapes (D, D) vs (D+1, D+1))  [numty-broadcast]"
    ), result.stdout
    assert 'got "ndarray[tuple[N, N], dtype[float64]]", expected "ndarray[tuple[D, D]' in errors[19][0]
    assert 'got "ndarray[tuple[C, N], dtype[float64]]", expected "ndarray[tuple[N, C]' in errors[23][0]
    assert 'got "ndarray[tuple[D, ?U@27], dtype[float64]]", expected "ndarray[tuple[C, D]' in errors[27][0]
    assert 'got "ndarray[tuple[D], dtype[signedinteger[_64Bit]]]"' in errors[31][0], result.stdout
    assert all(errors[line][0].endswith("[return-value]") for line in (19, 23, 27, 31)), result.stdout
    assert errors[35][0].endswith("eye dimensions must be non-negative, got (-1, -1)  [numty-shape]")
    assert _run_fixture("bad_matrix_symbolic.py") == [
        "operands could not be broadcast together with shapes (3,3) (4,4) (3,3) ",
        "negative dimensions are not allowed",
        "(5, 5) (5, 2)",
        "(3, 3) (3,)",
    ]


def test_held_function_and_masked_array() -> None:
    # Issue 330: a numpy function held in a variable (a conditional pick,
    # a local alias, a module-level alias) is solved by its own hook, and
    # np.ma.masked_array keeps its data's shape through the ndarray
    # solvers (.min(axis=), .reshape, .T, comparisons, np.sum).
    result = run_mypy(FIXTURES / "aliases_ok.py")
    assert result.returncode == 0, result.stdout
    ma = "numpy.ma.core.MaskedArray"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N], {_F64}]"',
        18: f'"{_ND}[tuple[M], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[1], N], {_F64}]"',
        20: f'"{_ND}[tuple[N], {_F64}]"',
        25: f'"{ma}[tuple[N, M], {_F64}]"',
        27: f'"{ma}[tuple[N, Literal[1]], {_F64}]"',
        28: f'"{ma}[tuple[M, N], {_F64}]"',
        29: f'"{ma}[tuple[M], {_F64}]"',
        30: f'"{ma}[tuple[N], {_F64}]"',
        31: f'"{ma}[tuple[N, M], {_F64}]"',
        33: f'"{ma}[tuple[N], {_I64}]"',
        # .filled() is the stubs' own: a plain array of the same shape.
        34: f'"{_ND}[tuple[N], {_I64}]"',
    }, result.stdout
    assert _run_fixture("aliases_ok.py") == [
        "(3,) (2,) (1, 3)",
        "MaskedArray (2, 1) (3, 2) (3,) (2,)",
        "MaskedArray (2,) (2,)",
    ]
    bad = FIXTURES / "bad_aliases.py"
    for flags in (NAMES_OFF, ()):
        names_on = flags != NAMES_OFF
        result = run_mypy(bad, flags=flags)
        assert result.returncode == 1, result.stdout
        errors = _errors_by_line(result)
        assert sorted(errors) == ([13, 18, 23, 28, 30] if names_on else [13, 18, 23]), result.stdout
        assert 'got "ndarray[tuple[M], dtype[float64]]", expected "ndarray[tuple[N]' in errors[13][0]
        assert 'got "MaskedArray[tuple[Literal[3]], dtype[float64]]"' in errors[18][0], result.stdout
        # The MaskedArray operator also gets mypy's [operator] follow-on:
        # the duplicate suppression (issue 148) covers ndarray's only.
        assert errors[23][0].endswith("N-1 vs N (shapes (N-1, M) vs (N, M))  [numty-broadcast]"), result.stdout
        assert len(errors[23]) == 2 and errors[23][1].endswith("[operator]"), result.stdout
        if names_on:
            assert "(shapes (M,) vs (N,)): M and N are different names  [numty-names]" in errors[28][0]
            assert "(shapes (N,) vs (N, M)): N and M are different names  [numty-names]" in errors[30][0]
    assert _run_fixture("bad_aliases.py") == [
        "(2,) (3,)",
        "operands could not be broadcast together with shapes (3,3) (4,3) ",
        "operands could not be broadcast together with shapes (2,) (3,)",
    ]


def test_matmul_names_optin() -> None:
    # Issue 326: a contraction over two different names (the forgotten
    # `.T`) was silent even under numty-names. With the code off it stays silent
    # and keeps the outer dims, which are the result's own whenever the
    # call runs; under numty-names (the default) each spelling is reported once,
    # with no [operator] or [arg-type] follow-on.
    fixture = FIXTURES / "bad_matmul_names_optin.py"
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert off.returncode == 0, off.stdout
    notes = reveals_by_line(off)
    for line in (19, 20, 21, 22):
        assert notes[line] == f'"{_ND}[tuple[N, H], {_F64}]"', off.stdout
    assert notes[23] == f'"{_ND}[tuple[N, K], {_F64}]"', off.stdout
    assert notes[27] == notes[28] == f'"{_ND}[tuple[N], {_F64}]"', off.stdout
    assert notes[29] == f'"{_ND}[tuple[M], {_F64}]"', off.stdout
    assert notes[36] == f'"{_ND}[tuple[M, M], {_F64}]"', off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-names"))
    errors = _errors_by_line(on)
    assert sorted(errors) == [19, 20, 21, 22, 27, 28, 33, 34, 35, 37], on.stdout
    assert all(len(errors[line]) == 1 for line in errors), on.stdout
    assert all(errors[line][0].endswith("[numty-names]") for line in errors), on.stdout
    for line in (19, 20, 21, 22):
        assert errors[line][0].endswith(
            "error: matmul inner dimensions (shapes (N, H) vs (K, H)): H and K are different names  [numty-names]"
        ), on.stdout
    for line in (27, 28):
        assert "matmul inner dimensions (shapes (N,) vs (M, N)): N and M are different names" in errors[line][0]
    assert "dot contracted dimensions (shapes (2, N, K) vs (M, K)): K and M are different names" in errors[33][0]
    assert "tensordot contracted dimensions (shapes (2, N, K) vs (M, K)): K and M" in errors[34][0]
    assert "einsum label 'j' (shapes (M, K) vs (M, K)): K and M are different names" in errors[35][0]
    assert "inner contracted dimensions (shapes (M, K) vs (K, M)): K and M are different names" in errors[37][0]
    # np.matmul and np.dot keep the outer dims after the report; `@`
    # is Any after it, as a reported `a + w` is.
    on_notes = reveals_by_line(on)
    assert on_notes[20] == on_notes[21] == f'"{_ND}[tuple[N, H], {_F64}]"', on.stdout
    assert on_notes[23] == f'"{_ND}[tuple[N, K], {_F64}]"', on.stdout
    assert _run_fixture("bad_matmul_names_optin.py") == [
        "shapes (4,3) and (5,3)",
        "shapes (3,) and (5,3)",
        "(4, 5) (5,)",
    ]


def test_matmul_names_optin_union_operand() -> None:
    # Issue 326: with a union operand mypy checks each pair of members
    # with errors held back, so a report there made the result Any with
    # no error. The opt-in report is not made there and the result stays.
    result = run_mypy(
        FIXTURES / "matmul_names_union_ok.py",
        flags=("--allow-redefinition", "--enable-error-code", "numty-names"),
    )
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[20] == f'"{_ND}[tuple[D-1], {_F64}] | {_ND}[tuple[D], {_F64}]"', result.stdout
    assert notes[21] == notes[22] == f'"{_ND}[tuple[N], {_F64}]"', result.stdout
    assert _run_fixture("matmul_names_union_ok.py") == ["(4,) (4,)"]


def test_matmul_int_dim_keeps_rank() -> None:
    # Issue 333: an `int` dim next to a named one lost the rank (`@`:
    # tuple[Any, ...], np.matmul: Any, np.dot: (int, int)). An `int` dim
    # is taken as matching and the outer dims are kept.
    result = run_mypy(FIXTURES / "matmul_int_dim_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[17] == f'"{_ND}[tuple[N, H], {_F64}]"', result.stdout
    for line in (18, 19, 20):
        assert notes[line] == f'"{_ND}[tuple[N, int], {_F64}]"', result.stdout
    assert notes[21] == f'"{_ND}[tuple[int, int], {_F64}]"', result.stdout
    assert notes[26] == notes[27] == f'"{_ND}[tuple[int, M], {_F64}]"', result.stdout
    assert notes[28] == f'"{_ND}[tuple[N, M], {_F64}]"', result.stdout
    assert _run_fixture("matmul_int_dim_ok.py") == ["(4, 3) (2, 3)"]


def test_svd_qr_symbolic() -> None:
    # Issue 330: svd/qr of a symbolic matrix were SVDResult[Any, Any] /
    # QRResult[Any]. K = min(M, N) is one unknown per call, shared by the
    # factors; full_matrices=True and a square input are exact; the
    # NamedTuple fields stay readable.
    result = run_mypy(FIXTURES / "svd_qr_symbolic_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    svd = "numpy.linalg._linalg.SVDResult[Any, Any]"
    assert notes[21] == f'"{_ND}[tuple[M, min(M, N)], {_F64}]"', result.stdout
    assert notes[22] == f'"{_ND}[tuple[min(M, N), N], {_F64}]"', result.stdout
    assert notes[24] == f'"{_ND}[tuple[M, min(M, N)], {_F64}]"', result.stdout
    assert notes[25] == f'"{_ND}[tuple[min(M, N)], {_F64}]"', result.stdout
    assert notes[26] == f'"{_ND}[tuple[min(M, N), N], {_F64}]"', result.stdout
    assert notes[27] == (
        f'"tuple[{_ND}[tuple[M, M], {_F64}], {_ND}[tuple[min(M, N)], {_F64}], '
        f'{_ND}[tuple[N, N], {_F64}], fallback={svd}]"'
    ), result.stdout
    assert notes[28] == f'"{_ND}[tuple[min(M, N)], {_F64}]"', result.stdout
    assert notes[29] == (
        f'"tuple[{_ND}[tuple[D, D], {_F64}], {_ND}[tuple[D], {_F64}], '
        f'{_ND}[tuple[D, D], {_F64}], fallback={svd}]"'
    ), result.stdout
    assert notes[30] == (
        f'"tuple[{_ND}[tuple[Literal[3], M, min(M, N)], {_F64}], {_ND}[tuple[Literal[3], min(M, N)], {_F64}], '
        f'{_ND}[tuple[Literal[3], min(M, N), N], {_F64}], fallback={svd}]"'
    ), result.stdout
    assert notes[31] == f'"{_ND}[tuple[min(M, N), N], {_F64}]"', result.stdout
    assert notes[32] == f'"{_ND}[tuple[M, N], {_F64}]"', result.stdout
    assert notes[40] == f'"{_ND}[tuple[M, int], {_F64}]"', result.stdout
    names = run_mypy(FIXTURES / "svd_qr_symbolic_ok.py", flags=("--enable-error-code", "numty-names"))
    assert names.returncode == 0, names.stdout
    assert _run_fixture("svd_qr_symbolic_ok.py") == [
        "(5, 3) (3, 3) (5, 3) (3,) (3, 3)",
        "(5, 5) (3, 3) (3,)",
        "(5, 3) (3, 3)",
    ]


def test_svd_qr_symbolic_reduced_is_not_square() -> None:
    # Issue 330: returning the reduced Vt (or R) of an (n, d) matrix
    # where (d, d) is declared was silent; with full_matrices it fits.
    result = run_mypy(FIXTURES / "bad_svd_symbolic.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 17], result.stdout
    assert '(got "ndarray[tuple[min(d, n), d], dtype[float64]]", expected "ndarray[tuple[d, d]' in errors[13][0]
    assert '(got "ndarray[tuple[min(d, n), d], dtype[float64]]", expected "ndarray[tuple[d, d]' in errors[17][0]
    assert all(errors[line][0].endswith("[return-value]") for line in errors), result.stdout
    assert _run_fixture("bad_svd_symbolic.py") == ["(2, 3) (2, 3) (3, 3)"]


def test_setitem_cast_optin() -> None:
    # Issue 308: an indexed assignment casts with casting="unsafe", so
    # floats written into an integer array are truncated silently. The
    # opt-in `numty-cast` code reports a value whose kind the target
    # cannot hold (numpy's can_cast(..., "same_kind") is False); default
    # mode is silent, and the in-place `rows += times` the stubs refuse
    # is not a setitem and is not reported again.
    fixture = FIXTURES / "bad_setitem_cast.py"
    off = run_mypy(fixture)
    assert off.returncode == 0, off.stdout
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-cast"))
    messages = _messages_by_line(on)
    assert sorted(messages) == [17, 18, 19, 20, 21, 22, 23, 24, 28, 29, 30, 31, 32, 33, 37], on.stdout
    assert all(len(messages[line]) == 1 for line in messages), on.stdout
    assert all(messages[line][0].endswith("use .astype(...) if this is meant  [numty-cast]") for line in messages)
    truncated = "(values are truncated); use .astype(...) if this is meant  [numty-cast]"
    for line in (17, 18, 20, 21, 24):
        assert messages[line] == [f"assignment casts float32 into int64 {truncated}"], on.stdout
    assert messages[19] == messages[22] == [f"assignment casts float into int64 {truncated}"], on.stdout
    assert messages[23] == messages[37] == [f"assignment casts float64 into int64 {truncated}"], on.stdout
    assert messages[28][0].startswith("assignment casts complex128 into float64 (the imaginary part is dropped);")
    assert messages[29][0].startswith(
        "assignment casts complex128 into int32 (the imaginary part is dropped and values are truncated);"
    )
    assert messages[30][0].startswith("assignment casts float64 into bool (values become True or False);")
    assert messages[31][0].startswith("assignment casts int32 into bool (values become True or False);")
    assert messages[32][0].startswith("assignment casts int into bool (values become True or False);")
    assert messages[33][0].startswith("assignment casts int32 into uint8 (negative values wrap around);")
    assert _run_fixture("bad_setitem_cast.py") == ["[0, 1, 2, 3]", "[255, 3]", "[False, True]"]


def test_setitem_cast_ok_stays_clean() -> None:
    # Issue 308: integer into float, same-kind widths, Python scalars that
    # fit, `.astype(...)` and unknown dtypes are silent with the code on.
    fixture = FIXTURES / "setitem_cast_ok.py"
    assert run_mypy(fixture).returncode == 0
    on = run_mypy(fixture, flags=("--enable-error-code", "numty-cast"))
    assert on.returncode == 0, on.stdout
    assert _run_fixture("setitem_cast_ok.py") == ["[1.0, 2.0, 3.0] [0, 1, 2] [False, True]"]


# Issue 333: a named size stays named where numty knows it. A broadcast
# of a name against an `int`, `Any` or `?U` size is the name; a reshape
# to a target in names has that shape (also from a `?U` input, a
# `W.shape` target and the method form); a join keeps the names of the
# axes it does not grow and reads union items of one rank; an unfiltered
# comprehension over a known size has that many items; `np.array([True])`
# is bool.
def test_kept_names_ok() -> None:
    result = run_mypy(FIXTURES / "kept_names_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    assert notes[27] == f'"{_ND}[tuple[N, N], {_F64}]"', result.stdout
    assert notes[28] == f'"{_ND}[tuple[N], {_F64}]"', result.stdout
    assert notes[34] == f'"{_ND}[tuple[N, c], {_F64}]"', result.stdout
    for line in (39, 40, 41, 42, 43):
        assert notes[line] == f'"{_ND}[tuple[N, H], {_F64}]"', result.stdout
    assert notes[54] == f'"{_ND}[tuple[N, 2*N, ?U@54], {_F64}]"', result.stdout
    assert notes[55] == f'"{_ND}[tuple[?U@55], {_F64}]"', result.stdout
    assert notes[59] == f'"{_ND}[tuple[Literal[3], d], {_F64}]"', result.stdout
    assert notes[61] == f'"{_ND}[tuple[N], {_F64}]"', result.stdout
    assert notes[66] == f'"{_ND}[tuple[Literal[1]], {_BOOL}]"', result.stdout
    assert notes[68] == f'"{_ND}[tuple[N], {_BOOL}]"', result.stdout
    names = run_mypy(FIXTURES / "kept_names_ok.py", flags=("--enable-error-code", "numty-names"))
    assert names.returncode == 0, names.stdout
    assert _run_fixture("kept_names_ok.py") == ["(3, 3) (4, 2)", "(2, 3)", "(4,) (4,)", "(9,) (3, 6, 1)"]


def test_kept_names_catch_later_bugs() -> None:
    result = run_mypy(FIXTURES / "bad_kept_names.py")
    messages = _messages_by_line(result)
    assert sorted(messages) == [13, 17, 25, 29, 33, 38], result.stdout
    assert all(len(texts) == 1 for texts in messages.values()), result.stdout
    swapped = (
        'Incompatible return value type (got "ndarray[tuple[H, N], dtype[float64]]", '
        'expected "ndarray[tuple[N, H], dtype[float64]]")  [return-value]'
    )
    assert messages[13] == messages[17] == [swapped], result.stdout
    # The value does not fit (2*N on axis 1), so its own unknown is not
    # renamed `K` (issue 357).
    assert messages[25] == [
        'Incompatible return value type (got "ndarray[tuple[N, 2*N, ?U@25], dtype[float64]]", '
        'expected "ndarray[tuple[N, N, K], dtype[float64]]")  [return-value]'
    ], result.stdout
    assert messages[29] == [
        "broadcast shapes disagree at trailing axis 0: N-1 vs N (shapes (N-1,) vs (N,))  [numty-broadcast]"
    ], result.stdout
    assert messages[33] == [
        "broadcast shapes disagree at trailing axis 0: H vs H-1 (shapes (?U@33, H) vs (H-1,))  [numty-broadcast]"
    ], result.stdout
    assert messages[38] == [
        "boolean index did not match indexed array along axis 0; size of axis is (N,) but size of "
        "corresponding boolean axis is (N+1,) (shape (N,))  [numty-axis]"
    ], result.stdout
    assert _run_fixture("bad_kept_names.py") == ["(2, 4, 1) (2, 2, 2)", "ValueError", "ValueError", "IndexError"]


# Issue 333, indexing: a slice bound over names inside the axis is a size
# over names; a step that is a size divides the axis exactly or takes the
# flat diagonal; a slice object in a variable keeps its axis; `range(k)`
# indexes like `np.arange(k)`; a tuple target gives each name the record
# of its own item.
def test_index_kept_names_ok() -> None:
    result = run_mypy(FIXTURES / "index_kept_names_ok.py")
    assert result.returncode == 0, result.stdout
    notes = reveals_by_line(result)
    for line in (23, 24, 47):
        assert notes[line] == f'"{_ND}[tuple[M], {_F64}]"', result.stdout
    assert notes[25] == f'"{_ND}[tuple[M-1], {_F64}]"', result.stdout
    assert notes[32] == notes[33] == f'"{_ND}[tuple[c, f], {_F64}]"', result.stdout
    assert notes[40] == f'"{_ND}[tuple[?U@40, N], {_F64}]"', result.stdout
    assert notes[41] == f'"{_ND}[tuple[N-1, M], {_F64}]"', result.stdout
    assert notes[42] == f'"{_ND}[tuple[N, ?U@42], {_F64}]"', result.stdout
    assert notes[48] == f'"{_ND}[tuple[Literal[3], N], {_F64}]"', result.stdout
    # `r, k = np.zeros(n, ...), np.arange(n)`: `r` used on the other axis is
    # clean; `fps[sl]` and `fns[sl]` share one count where `K` is declared.
    names = run_mypy(FIXTURES / "index_kept_names_ok.py", flags=("--enable-error-code", "numty-names"))
    assert names.returncode == 0, names.stdout
    assert _run_fixture("index_kept_names_ok.py") == ["(3,) (2, 3)", "[-3.  2.  1.]", "[(2,), (2,)]"]


def test_index_kept_names_catch_later_bugs() -> None:
    result = run_mypy(FIXTURES / "bad_index_kept_names.py", flags=NAMES_OFF)
    assert _messages_by_line(result) == {
        15: ["broadcast shapes disagree at trailing axis 0: M vs M+1 (shapes (M,) vs (M+1,))  [numty-broadcast]"],
        20: ["broadcast shapes disagree at trailing axis 0: f vs f-1 (shapes (c, f) vs (c, f-1))  [numty-broadcast]"],
        25: ["broadcast shapes disagree at trailing axis 1: N-1 vs N (shapes (N-1, M) vs (N, M))  [numty-broadcast]"],
        # One error: no mechanical `[index]` from the `range` key.
        29: ["index positions on M+1 used on axis 0 of size M (shape (M, N))  [numty-axis]"],
    }, result.stdout
    on = _messages_by_line(run_mypy(FIXTURES / "bad_index_kept_names.py", flags=("--enable-error-code", "numty-names")))
    assert sorted(on) == [15, 20, 25, 29, 34], on
    assert on[34] == [
        "index positions on axis 1 (shape (M, N)): M and N are different names  [numty-names]",
        "broadcast at trailing axis 0 (shapes (M,) vs (N,)): M and N are different names  [numty-names]",
    ], on
    raised = ["ValueError", "ValueError", "ValueError", "IndexError", "IndexError"]
    assert _run_fixture("bad_index_kept_names.py") == raised


def test_clash_unknown_is_not_absorbed_by_a_later_name() -> None:
    # Follow-up to issue 333: a name against an unknown keeps the name,
    # but not against the unknown minted where two different names met
    # (role "clash"), nor one carried from it; otherwise a missing
    # `[:, None]` reaches a declared return unnoticed with names off.
    off = _messages_by_line(run_mypy(FIXTURES / "bad_clash_unknown.py", flags=NAMES_OFF))
    assert sorted(off) == [22, 26], off
    assert all("[return-value]" in m and "?U@" in m for line in off.values() for m in line), off
    on = _messages_by_line(run_mypy(FIXTURES / "bad_clash_unknown.py"))
    assert sorted(on) == [21, 26], on
    assert all("D and N are different names  [numty-names]" in m for line in on.values() for m in line), on
    assert _run_fixture("bad_clash_unknown.py") == ["ValueError", "[2.0, 1.5, 1.3333333333333333]", "(3, 3)", "(2, 3)"]


def test_reshape_targets_ok() -> None:
    # Issue 353: a -1 next to a size name on an `int`-sized input is
    # unknown, `Any` (never `Literal[-1]`), a list target reads like a tuple, a
    # -1 next to the input's own leading axis is its trailing axis, and
    # a `.shape` of unknown length gives an unknown rank, not 0-d.
    result = run_mypy(FIXTURES / "reshape_targets_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        23: f'"{_ND}[tuple[K, Any], {f64}]"',
        24: f'"{_ND}[tuple[K, Any], {f64}]"',
        25: f'"{_ND}[tuple[int], {f64}]"',
        31: f'"{_ND}[tuple[X, N], {f64}]"',
        32: f'"{_ND}[tuple[X, N], {f64}]"',
        33: f'"{_ND}[tuple[Literal[3], Literal[2]], {f64}]"',
        34: f'"{_ND}[tuple[X, ?U@34], {f64}]"',
        39: f'"{_ND}[tuple[n-1, c], {f64}]"',
        41: f'"{_ND}[tuple[-?start+?stop, c], {f64}]"',
        42: f'"{_ND}[tuple[n, c], {f64}]"',
        48: f'"{_ND}[Any, {f64}]"',
    }, result.stdout


def test_reshape_targets_bad() -> None:
    # Issue 353: the sizes read above are checked where they are declared.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_reshape_targets.py"))
    assert errors == {
        14: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[K, Any], dtype[float64]]", '
            'variable has type "ndarray[tuple[N, int], dtype[float64]]")  [assignment]'
        ],
        18: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[X, N], dtype[float64]]", '
            'variable has type "ndarray[tuple[N, X], dtype[float64]]")  [assignment]'
        ],
        23: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[n-1, c], dtype[float64]]", '
            'variable has type "ndarray[tuple[n-1, n], dtype[float64]]")  [assignment]'
        ],
    }, errors
    assert _run_fixture("bad_reshape_targets.py") == ["(3, 2)"]


def test_index_rows_ok() -> None:
    # Issue 361: a list of integers is a 1-D fancy index (a display has
    # its length, a `list[int]` value an unknown one), and `list()`,
    # `iter()`, `enumerate()` and `zip()` give an array's rows.
    result = run_mypy(FIXTURES / "index_rows_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        17: f'"{_ND}[tuple[N, Literal[1]], {f64}]"',
        18: f'"{_ND}[tuple[Literal[2], K], {f64}]"',
        19: f'"{_ND}[tuple[?U@19, K], {f64}]"',
        20: f'"{_ND}[tuple[N, Literal[1]], {f64}]"',
        25: f'"list[{_ND}[tuple[X], {f64}]]"',
        26: f'"typing.Iterator[{_ND}[tuple[X], {f64}]]"',
        28: f'"{_ND}[tuple[X], {f64}]"',
        30: f'"{_ND}[tuple[X], {f64}]"',
        32: f'"{_ND}[tuple[N], {f64}]"',
        33: '"list[numpy.float64]"',
    }, result.stdout


def test_index_rows_bad() -> None:
    # Issue 361: a named value size into a literal-1 target axis fits
    # only when the name is 1, as the in-place rule says for `col += P`.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_index_rows.py"))
    assign = 'Incompatible types in assignment (expression has type "ndarray[tuple[{}], dtype[float64]]", ' \
        'variable has type "ndarray[tuple[{}], dtype[float64]]")  [assignment]'
    assert errors == {
        18: [assign.format("Literal[1], K", "N, Literal[1]")],
        22: ["cannot assign value of shape (N, N) into target of shape (N, 1)  [numty-broadcast]"],
        23: ["cannot assign value of shape (N, N) into target of shape (N, 1)  [numty-broadcast]"],
        24: ["cannot assign value of shape (1, N) into target of shape (N, 1)  [numty-broadcast]"],
        28: [assign.format("X", "N")],
        30: [assign.format("N", "X")],
        # The runtime demo writes a union value; issue 354 checks each member.
        37: ["cannot assign value of shape (2, 2) into target of shape (2, 1)  [numty-broadcast]"],
    }, errors
    assert _run_fixture("bad_index_rows.py") == ["ValueError", "ValueError"]


def test_sizes_in_ints_ok() -> None:
    # Issue 359: sizes spelled through an `int` expression, a local,
    # `.size` or `len()` keep what numty knows, and an `int` size fits a
    # name declared on an earlier line as on the annotated line. A local
    # bound to a product stays `int` (line 36): a free name of the return
    # may stand for it (`kp = k * p` declared `F64["kp kp"]`). A local
    # bound again (`total += y.size`, `rows = x[test]`) keeps main's
    # `int` / Any, so `rebound` checks.
    result = run_mypy(FIXTURES / "sizes_in_ints_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        22: f'"{_ND}[tuple[c, Literal[1]], {f64}]"',
        23: f'"{_ND}[tuple[?U@23, c, ?ws], {f64}]"',
        24: f'"{_ND}[tuple[c, n-?m], {f64}]"',
        28: f'"{_ND}[tuple[K, K], {f64}]"',
        34: f'"{_ND}[tuple[N+1], {f64}]"',
        36: f'"{_ND}[tuple[int], {f64}]"',
        41: '"S"',
        42: '"Literal[12]?"',
        43: '"S*X"',
        44: f'"{_ND}[tuple[X, S], {f64}]"',
        46: f'"{_ND}[tuple[S], {f64}]"',
        55: '"?K@54"',
        67: f'"{_ND}[tuple[N-S, K*S], {f64}]"',
        # A constant width over a cancelled `int` stays unknown (the last
        # batch is clipped), and so does `range(N, 2)`, never `2-N`.
        87: f'"{_ND}[tuple[?U@87, K], {f64}]"',
        88: f'"{_ND}[tuple[?U@88, K], {f64}]"',
    }, result.stdout


def test_sizes_in_ints_bad() -> None:
    # Issue 359: what the sizes above read is checked.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_sizes_in_ints.py"))
    assert errors == {
        15: [
            "broadcast at trailing axis 0 (shapes (-?k+N-1,) vs (-?k+N,)): -?k+N-1 and -?k+N are 1 apart"
            "  [numty-names]"
        ],
        20: [
            'Incompatible return value type (got "ndarray[tuple[N+2], dtype[float64]]", '
            'expected "ndarray[tuple[N+1], dtype[float64]]")  [return-value]'
        ],
        25: ["assignment of shape (X,) into target of shape (S,): X and S are different names  [numty-names]"],
        35: [
            "r_ dimension 1 differs: ?K@33-1 vs ?K@33-2 (shapes (1, ?K@33-1) vs (?K@33-1, ?K@33-2))"
            "  [numty-shape]"
        ],
    }, errors
    assert _run_fixture("bad_sizes_in_ints.py") == ["(5,)", "ValueError"]


def test_block_slices_ok() -> None:
    # Issue 359: a slice whose bounds hold the loop variable times a size
    # (`k * m:(k + 1) * m`) is the size, on an axis that is a product too.
    # A constant width (`k * 32:(k + 1) * 32`) stays unknown, as `X[i:i + 32]`
    # does, and so does an end before the start.
    result = run_mypy(FIXTURES / "block_slices_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        22: f'"{_ND}[tuple[N, M], {f64}]"',
        23: f'"{_ND}[tuple[N, M], {f64}]"',
        24: f'"{_ND}[tuple[N, M], {f64}]"',
        31: f'"{_ND}[tuple[?m], {f64}]"',
        32: f'"{_ND}[tuple[?U@32], {f64}]"',
        33: f'"{_ND}[tuple[?U@33], {f64}]"',
    }, result.stdout


def test_block_slices_bad() -> None:
    # Issue 359: python-control's `ctrb` with the product in the wrong order,
    # and a block written with a value of another shape.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_block_slices.py"))
    assert errors == {
        17: ["matmul inner dimensions (shapes (N, M) vs (N, N)): M and N are different names  [numty-names]"],
        24: ["assignment of shape (N, N) into target of shape (N, M): N and M are different names  [numty-names]"],
    }, errors
    assert _run_fixture("bad_block_slices.py") == ["ValueError", "ValueError"]


def test_union_axis_index_ok() -> None:
    # Issue 408: `1 if c else B.shape[1]` is `int | M` to mypy. An axis of
    # that size is read as `int`, so indexing and `.T` keep the other axes
    # instead of the stubs' `tuple[Any, ...]`.
    result = run_mypy(FIXTURES / "union_axis_index_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[N, T], {f64}]"',
        17: f'"{_ND}[tuple[int, T], {f64}]"',
        18: f'"{_ND}[tuple[T, int, N], {f64}]"',
    }, result.stdout


def test_union_axis_index_bad() -> None:
    # Issue 408: the row block `xout[:, 0, :]` is (N, T), so a (P, T)
    # written into it or added to it is reported.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_union_axis_index.py"))
    assert errors == {
        17: ["assignment of shape (P, T) into target of shape (N, T): P and N are different names  [numty-names]"],
        23: ["broadcast at trailing axis 1 (shapes (N, T) vs (P, T)): N and P are different names  [numty-names]"],
    }, errors
    assert _run_fixture("bad_union_axis_index.py") == ["ValueError", "ValueError"]


def test_name_bounds_ok() -> None:
    # Issue 407: a slice bound that is another axis's size is assumed inside
    # the axis, as an `int` variable is: `E[:, :m]` on a `P+S` axis is `M`,
    # and `B[m:, n:]` of `(N+S, M+P)` is `(N+S-M, M+P-N)`.
    result = run_mypy(FIXTURES / "name_bounds_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = "numpy.dtype[numpy.float64]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[M, P], {f64}]"',
        17: f'"{_ND}[tuple[M, S], {f64}]"',
        18: f'"{_ND}[tuple[M, M], {f64}]"',
        19: f'"{_ND}[tuple[M-P], {f64}]"',
        20: f'"{_ND}[tuple[-M+P], {f64}]"',
        28: f'"{_ND}[tuple[-M+N+S, M-N+P], {f64}]"',
    }, result.stdout


def test_name_bounds_bad() -> None:
    # Issue 407: python-control's `feedback` split at the wrong size and
    # `append` with the block offsets swapped.
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_name_bounds.py"))
    assert errors == {
        16: ["broadcast at trailing axis 0 (shapes (P, P) vs (P, M)): P and M are different names  [numty-names]"],
        22: [
            "assignment of shape (S, P) into target of shape (-M+N+S, M-N+P): S and -M+N+S are different sizes"
            "  [numty-names]",
            "assignment of shape (S, P) into target of shape (-M+N+S, M-N+P): P and M-N+P are different sizes"
            "  [numty-names]",
        ],
        28: [
            "assignment of shape (N, M) into target of shape (M, N): N and M are different names  [numty-names]",
            "assignment of shape (N, M) into target of shape (M, N): M and N are different names  [numty-names]",
        ],
    }, errors
    assert _run_fixture("bad_name_bounds.py") == ["ValueError", "ValueError", "ValueError"]


# Issue 352: np.dot / np.matmul / linalg.solve / lstsq gave Any for a scalar
# operand, a union operand with a member that fits nothing, rows that are not
# provably equal, and one unknown shared by both operands.
def test_contraction_operands_ok() -> None:
    result = run_mypy(FIXTURES / "contraction_operands_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[Literal[5], Literal[2]], {_F64}]"',
        13: f'"{_ND}[tuple[Literal[5], Literal[1]], {_F64}]"',
        14: f'"{_ND}[tuple[Literal[5], Literal[2]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}] | {_ND}[tuple[Literal[5]], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}] | {_ND}[tuple[Literal[5]], {_F64}]"',
        # The (3,) member fits nothing, but the (2, 3) one does: as for `@`.
        23: f'"{_ND}[tuple[Literal[5], Literal[3]], {_F64}]"',
        27: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        28: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        33: f'"{_ND}[tuple[M, N], {_F64}]"',
        35: f'"{_ND}[tuple[M, N], {_F64}]"',
        36: f'"{_ND}[tuple[M, N], {_F64}]"',
        37: f'"{_ND}[tuple[min(M, N)], {_F64}]"',
        # Every pair, as `a @ b` gives: two parameters vary apart.
        41: (
            f'"{_ND}[tuple[Literal[2], Literal[1]], {_F64}] | {_ND}[tuple[Literal[2], Literal[7]], {_F64}] | '
            f'{_ND}[tuple[Literal[4], Literal[1]], {_F64}] | {_ND}[tuple[Literal[4], Literal[7]], {_F64}]"'
        ),
    }, result.stdout


def test_contraction_operands_catch() -> None:
    result = run_mypy(FIXTURES / "bad_contraction_operands.py")
    assert _messages_by_line(result) == {
        13: [
            'Incompatible return value type (got "ndarray[tuple[Literal[5], Literal[2]], dtype[float64]]", '
            'expected "ndarray[tuple[Literal[5], Literal[1]], dtype[float64]]")  [return-value]'
        ],
        17: ["matmul inner dimensions disagree: 3 vs 5  [numty-shape]"],
        18: ["matmul inner dimensions disagree: 3 vs 5  [numty-shape]"],
        19: ["matmul inner dimensions disagree: 4 vs 5  [numty-shape]"],
        23: ["linalg.solve inner dimensions disagree: N vs N-1 (shapes (N, N) vs (N-1, N))  [numty-shape]"],
        24: ["linalg.solve inner dimensions (shapes (N, N) vs (P, N)): N and P are different names  [numty-names]"],
        25: ["linalg.lstsq inner dimensions (shapes (N, P) vs (P,)): N and P are different names  [numty-names]"],
        30: [
            'Incompatible return value type (got "ndarray[tuple[M, M], dtype[float64]]", '
            'expected "ndarray[tuple[N, N], dtype[float64]]")  [return-value]'
        ],
        # Issue 364: no `Never` [arg-type] follow-on from the overload trial.
        34: ["matmul inner dimensions disagree: 1 vs 5  [numty-shape]"],
    }, result.stdout


def test_dot_nested_names_no_follow_on() -> None:
    # Issue 364: the inner np.dot's report failed each overload of the outer one.
    result = run_mypy(FIXTURES / "bad_dot_nested_names.py")
    assert _messages_by_line(result) == {
        12: [
            "broadcast at trailing axis 0 (shapes (N, N) vs (N, K)): N and K are different names  [numty-names]",
            "matmul inner dimensions (shapes (K, K) vs (N, K)): K and N are different names  [numty-names]",
        ],
    }, result.stdout


# Issue 354: atleast_2d / atleast_1d of a union, a right `| Any` operand,
# a union value written into a target, `.shape` of a union with a literal
# member and `u + u` skipped or misread members.
def test_diag_and_ravel_of_a_union_answer_per_member() -> None:
    # Issue 414: `np.diag(d)` and `np.ravel(u)` of a union were
    # `ndarray[Any, Any]`; each member alone was solved, and `u.ravel()`
    # already answered per member.
    result = run_mypy(FIXTURES / "union_diag_ravel.py")
    got = reveals_by_line(result)
    f64 = "numpy.dtype[numpy.float64]]"
    assert got[15].endswith(
        f'"numpy.ndarray[tuple[N, N], {f64} | numpy.ndarray[tuple[N], {f64}"'
    ), result.stdout
    assert got[16].endswith(
        f'"numpy.ndarray[tuple[K], {f64} | numpy.ndarray[tuple[K*M], {f64}"'
    ), result.stdout
    assert f"numpy.ndarray[tuple[K*M, Literal[1]], {f64}" in got[17], result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [21], errors
    assert "[return-value]" in errors[21][0], errors


def test_union_entry_points_ok() -> None:
    result = run_mypy(FIXTURES / "union_entry_points_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        # A union and a list keep the stubs' answer: scipy's `normalize`
        # lifts `F64[N] | F64[R, N]` and narrows on `.ndim`, which numty
        # does not follow, and a list's rows are not followed into a
        # declared size (filterpy's `self.sigmas_h: F64[n_sig, n_z]`).
        16: f'"{_ND}[Any, Any]"',
        17: f'"{_ND}[Any, Any]"',
        18: f'"{_ND}[Any, Any]"',
        22: f'"{_ND}[tuple[Literal[5], Literal[1]], {_F64}] | Any"',
        23: f'"{_ND}[tuple[Literal[5], Literal[1]], {_F64}] | Any"',
        28: '"N | Literal[0]"',
        29: f'"{_ND}[tuple[N], {_F64}] | {_ND}[tuple[Literal[0]], {_F64}]"',
        # Index-wise, as np.add(u, u): no names report on the cross pairs.
        33: f'"{_ND}[tuple[A], {_F64}] | {_ND}[tuple[B], {_F64}]"',
        # A union size in a tuple builds one array per size; line 41's
        # `v += W.sum(axis=0)` keeps each member of `v` (no cross pair).
        42: f'"{_ND}[tuple[N, Literal[3]], {_F64}] | {_ND}[tuple[Literal[0], Literal[3]], {_F64}]"',
        # One size on every member keeps mypy's widening form.
        45: '"int"',
        47: f'"{_ND}[tuple[Literal[3], Literal[2]], {_F64}] | {_ND}[tuple[Literal[4], Literal[2]], {_F64}]"',
    }, result.stdout


def test_union_entry_points_catch() -> None:
    result = run_mypy(FIXTURES / "bad_union_entry_points.py")
    assert _messages_by_line(result) == {
        17: ["broadcast shapes disagree at trailing axis 1: 3 vs 5 (shapes (3, 1) vs (5, 1))  [numty-broadcast]"],
        21: ["cannot assign value of shape (4,) into target of shape (3,)  [numty-broadcast]"],
        22: ["cannot assign value of shape (3, 3) into target of shape (3,)  [numty-broadcast]"],
        23: ["in-place result (3, 3) does not fit target (3,)  [numty-broadcast]"],
        28: [
            'Incompatible return value type (got "ndarray[tuple[N], dtype[float64]] | '
            'ndarray[tuple[Literal[0]], dtype[float64]]", expected "ndarray[tuple[Literal[0]], dtype[float64]]")  '
            "[return-value]"
        ],
        # A union target: each member is checked in place.
        32: [
            "in-place result (2, 3) does not fit target (3,)  [numty-broadcast]",
            "broadcast shapes disagree at trailing axis 0: 4 vs 3 (shapes (4,) vs (2, 3))  [numty-broadcast]",
        ],
    }, result.stdout


# Issue 359: `np.arange(ws, we)` with `int` bounds has `we - ws` entries, as
# the slice `x[ws:we]` has, so the two are compared.
def test_arange_int_bounds() -> None:
    result = run_mypy(FIXTURES / "arange_int_bounds.py")
    assert _messages_by_line(result) == {
        25: [
            "broadcast at trailing axis 0 (shapes (c, ?we-?ws) vs (?we-?ws+1,)): "
            "?we-?ws and ?we-?ws+1 are 1 apart  [numty-names]"
        ],
    }, result.stdout
    notes = reveals_by_line(result)
    # A float start: the dtype is the stubs' own.
    assert notes.pop(22).startswith(f'"{_ND}[tuple[int], '), result.stdout
    assert notes == {
        12: f'"{_ND}[tuple[?we-?ws], {_INTP}]"',
        13: f'"{_ND}[tuple[?we-?ws], {_INTP}]"',
        14: f'"{_ND}[tuple[?we-?ws], {_INTP}]"',
        15: f'"{_ND}[tuple[-?i+N], {_INTP}]"',
        # The variable cancels: the count holds for every value of it.
        16: f'"{_ND}[tuple[Literal[3]], {_INTP}]"',
        17: f'"{_ND}[tuple[Literal[0]], {_INTP}]"',
        18: f'"{_ND}[tuple[?we-?ws], {_F64}]"',
        21: f'"{_ND}[tuple[int], {_INTP}]"',
        23: f'"{_ND}[tuple[int], {_INTP}]"',
        31: f'"{_ND}[tuple[int], {_INTP}]"',
    }, result.stdout
    assert _run_fixture("arange_int_bounds.py") == ["(3,) (3,) (0,)"]


# A size behind a `*Ts` in a formal was read at its index in the formal, so
# it came from the right axis of the argument only where `*Ts` stood for one
# axis. Found by the differential oracle (seeds 101 to 125).
def test_ts_callsite_axes_ok() -> None:
    result = run_mypy(FIXTURES / "ts_callsite_axes_ok.py")
    assert result.returncode == 0, result.stdout

    def arr(shape: str) -> str:
        return f'"{_ND}[tuple[{shape}], {_F64}]"'

    def lit(*sizes: int) -> str:
        return arr(", ".join(f"Literal[{size}]" for size in sizes))

    assert reveals_by_line(result) == {
        23: lit(7, 4),
        24: lit(2, 7, 4),
        25: lit(2, 6, 7, 4),
        26: lit(8, 8),
        27: lit(2, 6, 8, 8),
        28: lit(8),
        29: lit(2, 6, 4, 14),
        30: lit(7, 8),
        31: lit(7, 6, 4, 4),
        35: arr("B, A"),
        36: arr("Literal[5], Literal[6], B+1, 2*A"),
        37: arr("A, 2*B"),
        38: arr("A"),
        39: arr("Literal[5], Literal[6], A"),
        40: arr("Literal[5], A"),
        # The argument has a `*Us` of its own: counted from its end.
        41: arr("*Us, B, A"),
        42: arr("*Us, A, 2*B"),
    }, result.stdout


def test_ts_callsite_axes_catch() -> None:
    result = run_mypy(FIXTURES / "bad_ts_callsite_axes.py")

    def names(first: str, second: str, a: str, b: str) -> str:
        return f"call-site binding of 'N' ({first}, and {second}): {a} and {b} are different names  [numty-names]"

    def formula(k_axis: int) -> str:
        return (
            f"call-site shape conflict for 'K': K = 4 (argument 'x', axis {k_axis}) makes K+2 equal 6, "
            f"not 7 (argument 'x', axis {k_axis + 1})  [numty-callsite]"
        )

    assert _messages_by_line(result) == {
        19: [names("argument 'x', axis 1", "argument 'y', axis 0", "B", "A")],
        20: [names("argument 'x', axis 3", "argument 'y', axis 0", "B", "A")],
        21: [names("argument 'x', axis 0", "argument 'x', axis 1", "A", "B")],
        22: [names("argument 'x', axis 2", "argument 'x', axis 3", "A", "B")],
        23: [formula(0)],
        24: [formula(2)],
    }, result.stdout


# 3 elements into `(3, 3, M, -1)`: 9*M never divides 3, so numpy raises for
# every M, and the -1 was a fresh unknown. Found by the differential oracle
# (seeds 101 to 125) as `np.reshape(a0, (*a1.shape, -1))`.
def test_reshape_literal_sizes_never_divide() -> None:
    result = run_mypy(FIXTURES / "bad_reshape_literal_names.py")
    prefix = "reshape cannot infer -1: total size "
    assert _messages_by_line(result) == {
        13: [prefix + "3 is not divisible by 9 (shape (3,) vs (3, 3, M, -1))  [numty-shape]"],
        14: [prefix + "3 is not divisible by 2 (shape (3,) vs (2, M, -1))  [numty-shape]"],
        15: [prefix + "12 is not divisible by 5 (shape (12,) vs (M, 5, -1))  [numty-shape]"],
        16: [prefix + "6 is not divisible by 4 (shape (6, N) vs (4, N, K, -1))  [numty-shape]"],
    }, result.stdout
    u8 = "numpy.dtype[numpy.unsignedinteger[numpy._typing._nbit_base._8Bit]]"
    # Some size makes these fit, so nothing is said.
    assert reveals_by_line(result) == {
        20: f'"{_ND}[tuple[M, ?U@20], {u8}]"',
        21: f'"{_ND}[tuple[M, Literal[4], ?U@21], {u8}]"',
        22: f'"{_ND}[tuple[Literal[4], K, ?U@22], {u8}]"',
        23: f'"{_ND}[tuple[Literal[3], N, Literal[2]], {u8}]"',
    }, result.stdout
    # numpy refuses the four calls for each of these sizes, 0 included.
    assert _run_fixture("bad_reshape_literal_names.py") == [
        *(f"{m} ValueError ValueError ValueError ValueError" for m in (0, 1, 2, 3, 4, 6, 12)),
        "(3, 1) (3, 4, 1) (4, 1, 3)",
    ]


# Issue 355: the call-site check missed a conflict next to an `int` axis or
# in a union-of-heads formal, read an overload item mypy did not select, and
# a free name in the callee's return turned `int` + name into `object`.
def test_callsite_binding_ok() -> None:
    result = run_mypy(FIXTURES / "callsite_binding_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        23: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
        31: f'"{_ND}[tuple[?K@31], {_F64}]"',
        32: f'"{_ND}[tuple[?K@32], {_F64}]"',
    }, result.stdout


def test_callsite_binding_catch() -> None:
    result = run_mypy(FIXTURES / "bad_callsite_binding.py")
    i_conflict = (
        "call-site shape conflict for 'I': 1 (argument 'b', axis 0) vs 3 (argument 'u', axis 1)  [numty-callsite]"
    )
    n_conflict = (
        "call-site shape conflict for 'N': 4 (argument 'x', axis 0) vs 3 (argument 'P', axis 0)  [numty-callsite]"
    )
    assert _messages_by_line(result) == {
        20: [i_conflict],
        21: [i_conflict],
        22: [n_conflict],
        23: [n_conflict],
    }, result.stdout


# Issue 356: a size TypeVar bound through an `int` argument reaches a formula
# return and an inline call; one fixed by the receiver is not solved again.
def test_size_tvar_call_ok() -> None:
    result = run_mypy(FIXTURES / "size_tvar_call_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        21: f'"{_ND}[tuple[K+1], {_F64}]"',
        22: f'"{_ND}[tuple[Literal[11]], {_F64}]"',
        23: f'"{_ND}[tuple[K, k], {_F64}]"',
    }, result.stdout


def test_size_tvar_call_catch() -> None:
    result = run_mypy(FIXTURES / "bad_size_tvar_call.py")
    g_arg = (
        'Argument 1 to "g" of "C" has incompatible type "ndarray[tuple[M], dtype[float64]]"; '
        'expected "ndarray[tuple[N], dtype[float64]]"  [arg-type]'
    )
    assert _messages_by_line(result) == {
        23: [g_arg],
        24: [
            'Argument 1 has incompatible type "ndarray[tuple[M], dtype[float64]]"; '
            'expected "ndarray[tuple[N], dtype[float64]]"  [arg-type]'
        ],
        # No follow-on: the result is (N,), and `+ n` is checked quietly.
        25: [g_arg],
        29: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[S, k], dtype[float64]]", '
            'variable has type "ndarray[tuple[T, k], dtype[float64]]")  [assignment]'
        ],
    }, result.stdout
    assert reveals_by_line(result) == {
        23: f'"{_ND}[tuple[N], {_F64}]"',
        24: f'"{_ND}[tuple[N], {_F64}]"',
    }, result.stdout


# Issue 349: `np.float64` (a class of its own, not a generic class with a
# width tag) names the dtype like `float` and `np.float32` do.
def test_dtype_float64_ok() -> None:
    result = run_mypy(FIXTURES / "dtype_float64_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[P+1], {_F64}]"',
        13: f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"',
        14: f'"{_ND}[tuple[S], {_F64}]"',
        15: f'"{_ND}[tuple[n], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[3], Literal[4]], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[3], Literal[4]], numpy.dtype[numpy.complex128]]"',
    }, result.stdout


def test_dtype_float64_catch() -> None:
    result = run_mypy(FIXTURES / "bad_dtype_float64.py")
    assert _messages_by_line(result) == {
        11: [
            'Incompatible types in assignment (expression has type '
            '"ndarray[tuple[Literal[3], Literal[4]], dtype[float64]]", variable has type '
            '"ndarray[tuple[Literal[4], Literal[3]], dtype[float64]]")  [assignment]'
        ],
        12: ["broadcast shapes disagree at trailing axis 0: 4 vs 3 (shapes (4,) vs (4, 3))  [numty-broadcast]"],
        13: [
            'Incompatible return value type (got "ndarray[tuple[P+1], dtype[float64]]", '
            'expected "ndarray[tuple[P+2], dtype[float64]]")  [return-value]'
        ],
    }, result.stdout


def test_block_rows_of_unknown_heights_are_two_sizes() -> None:
    # Issue 405: each join inside one np.block minted the same unknown,
    # so two rows whose heights are not known had a height of `2*?U`,
    # which says the rows are as tall as each other. np.vstack of
    # np.hstacks gives a sum of two unknowns for the same matrix.
    result = run_mypy(FIXTURES / "block_row_unknowns.py")
    got = reveals_by_line(result)
    assert f"{_ND}[tuple[?U@11+?U@11c, ?U@11e], {_F64}]" in got[11], result.stdout
    assert f"{_ND}[tuple[?U@12+?U@12c, ?U@12e], {_F64}]" in got[12], result.stdout
    assert f"{_ND}[tuple[?U@13+?U@13b, Literal[6]], {_F64}]" in got[13], result.stdout


# Issue 350: functions with a hooked sibling are solved like it: eigvalsh
# like eigh, np.block like hstack/vstack, np.c_ like column_stack; np.poly
# has one coefficient more than roots. eigvals is checked like eig and
# typed by the stubs.
def test_coverage_functions_ok() -> None:
    result = run_mypy(FIXTURES / "coverage_functions_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        12: f'"{_ND}[Any, Any]"',
        13: f'"{_ND}[tuple[n], {_F64}]"',
        14: f'"{_ND}[tuple[n, k+n], {_F64}]"',
        15: f'"{_ND}[tuple[k+n, n], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[2], Literal[2]], {_F64}]"',
        17: f'"{_ND}[tuple[n, n+1], {_F64}]"',
        18: f'"{_ND}[tuple[Literal[3], Literal[3]], {_F64}]"',
        19: f'"{_ND}[tuple[k+1], {_F64}]"',
        20: (
            f'"{_ND}[tuple[?U@20], numpy.dtype[numpy.complexfloating[Any, Any]]]'
            f' | {_ND}[tuple[?U@20], numpy.dtype[numpy.floating[Any]]]"'
        ),
    }, result.stdout


def test_coverage_functions_catch() -> None:
    result = run_mypy(FIXTURES / "bad_coverage_functions.py")
    assert _messages_by_line(result) == {
        # Alone: the linalg hooks report past mypy's overload trial.
        7: ["linalg.eigvals requires a square (..., M, M) array, got shape (3, 4)  [numty-shape]"],
        8: ["block dimension 1 differs: 5 vs 4 (shapes (2, 5) vs (3, 4))  [numty-shape]"],
        9: ["c_ dimension 0 differs: 2 vs 4 (shapes (2, 5) vs (4, 1))  [numty-shape]"],
        10: ["poly requires a 1-D or square 2-D array, got shape (3, 4)  [numty-shape]"],
        11: ["roots requires a 1-D array, got shape (3, 3)  [numty-shape]"],
    }, result.stdout


# Issue 351: kron multiplies symbolic dims, `** 2` is a product, squeeze
# drops literal 1s and keeps names, ravel / pad / sliding_window_view /
# delete keep the rank with an unknown where the size is not known,
# concatenate of one array joins its items, svd with a `bool`
# full_matrices is the union of both answers.
def test_symbolic_args_ok() -> None:
    result = run_mypy(FIXTURES / "symbolic_args_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[a*b, a*b], {_F64}]"',
        # `** 2` is not read as a product (a local's size stays `int`).
        17: f'"{_ND}[tuple[int, int], {_F64}]"',
        18: f'"{_ND}[tuple[n], {_F64}]"',
        19: f'"{_ND}[tuple[t, p], {_F64}]"',
        # A `?U` axis may be 1: any rank, the dtype kept.
        20: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        21: f'"{_ND}[tuple[?U@21], {_F64}]"',
        25: f'"{_ND}[tuple[?U@25], {_F64}]"',
        # A size window keeps its name on the window axis; the shortened
        # axis is `int` (scipy pads to a name of its own first).
        26: f'"{_ND}[tuple[c, int, W], {_F64}]"',
        27: f'"{_ND}[tuple[c, int, int], {_F64}]"',
        # A product of two names is an unknown, as a local bound to one is `int`.
        28: f'"{_ND}[tuple[n, ?U@28], {_F64}]"',
        29: f'"{_ND}[tuple[Literal[6], Literal[4]], {_F64}]"',
        31: f'"{_ND}[tuple[min(c, n)], {_F64}]"',
        32: f'"{_ND}[tuple[?U@30b, n], {_F64}]"',
        33: f'"{_ND}[tuple[c, n-1], {_F64}]"',
        34: f'"{_ND}[tuple[Literal[4], Literal[3]], {_F64}]"',
        35: f'"{_ND}[tuple[c, ?U@35], {_F64}]"',
    }, result.stdout


def test_symbolic_args_catch() -> None:
    result = run_mypy(FIXTURES / "bad_symbolic_args.py")
    assert _messages_by_line(result) == {
        19: ["too many indices for 2 dimensions (got 3, shape (a*a, a*a))  [numty-axis]"],
        20: [
            'Argument 1 to "lsim0" has incompatible type "ndarray[tuple[n, n], dtype[float64]]"; '
            'expected "ndarray[tuple[Never], dtype[float64]]"  [arg-type]'
        ],
        21: ["too many indices for 1 dimensions (got 2, shape (?U@21,))  [numty-axis]"],
        22: ["too many indices for 3 dimensions (got 4, shape (c, ?, W))  [numty-axis]"],
        24: ["cannot assign value of shape (6, 4) into target of shape (3, 8)  [numty-broadcast]"],
        25: [
            'Incompatible types in assignment (expression has type '
            '"ndarray[tuple[Literal[4], Literal[3]], dtype[float64]]", variable has type '
            '"ndarray[tuple[Literal[4], Literal[4]], dtype[float64]]")  [assignment]'
        ],
    }, result.stdout


# Issue 360: np.array / np.asarray of a scalar is 0-d; a nested display
# has one axis per level; `[x] * n` repeats the items (`n` a size, else
# an unknown); items with an `int` size join like np.stack.
def test_array_rank_ok() -> None:
    result = run_mypy(FIXTURES / "array_rank_ok.py")
    assert result.returncode == 0, result.stdout
    any_dt = "numpy.dtype[Any]"
    i64 = "numpy.dtype[numpy.signedinteger[numpy._typing._nbit_base._64Bit]]"
    assert reveals_by_line(result) == {
        12: f'"{_ND}[tuple[()], {_F64}]"',
        # A value typed `float` may hold an int: the dtype stays open.
        13: f'"{_ND}[tuple[()], {any_dt}]"',
        14: f'"{_ND}[tuple[()], {_F64}]"',
        # A scalar member of a union keeps the stubs' answer.
        15: f'"{_ND}[tuple[Any, ...], {any_dt}] | {_ND}[tuple[N], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[1], Literal[2]], {_F64}]"',
        17: f'"{_ND}[tuple[Literal[2], Literal[2]], {i64}]"',
        18: f'"{_ND}[tuple[Literal[3]], {_F64}]"',
        19: f'"{_ND}[tuple[Literal[3], N], {_F64}]"',
        20: f'"{_ND}[tuple[N], {_F64}]"',
        # filterpy's missing-measurement marker: an object array; an `int`
        # count is an unknown (`Any`) size, which a declared `(n_z, 1)` takes.
        21: f'"{_ND}[tuple[Any, Literal[1]], {any_dt}]"',
        22: f'"{_ND}[tuple[Literal[2], ?U@22], {_F64}]"',
        # Ragged rows are numpy's error: the stubs' answer.
        23: f'"{_ND}[tuple[Any, ...], {any_dt}]"',
    }, result.stdout


def test_array_rank_catch() -> None:
    result = run_mypy(FIXTURES / "bad_array_rank.py")
    assert _messages_by_line(result) == {
        11: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[Literal[3]], dtype[float64]]", '
            'variable has type "ndarray[tuple[N, N], dtype[float64]]")  [assignment]'
        ],
        12: ["too many indices for 2 dimensions (got 3, shape (2, ?U@12))  [numty-axis]"],
        13: ["matmul inner dimensions disagree: 2 vs 3  [numty-shape]"],
        14: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[()], dtype[float64]]", '
            'variable has type "ndarray[tuple[N], dtype[float64]]")  [assignment]'
        ],
    }, result.stdout


# Issues 349-351, 360: the new answers stay out of the way of real code
# that numty cannot follow: an empty stand-in in a conditional, a local
# grown in a loop, `.squeeze()` of a union narrowed on `.ndim`, a window
# over an input padded to a size of its own name, `full_matrices` from a
# flag, a product of names the return names on its own, and eigvals'
# stub-typed values (scipy, statsmodels, filterpy).
def test_coverage_idioms_ok() -> None:
    result = run_mypy(FIXTURES / "coverage_idioms_ok.py")
    assert result.returncode == 0, result.stdout


# Review of issues 349-351, 360: a zero-size stand-in turns only its 0s
# into `int`; r_/c_ read a 0-d array as a scalar; a 1-D object array's
# concatenate is the stubs'; np.poly keeps float32; an attribute set
# again in its class, or a module name bound again, keeps the stubs'
# answer for a display or a scalar.
def test_coverage_review_ok() -> None:
    result = run_mypy(FIXTURES / "coverage_review_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        13: f'"{_ND}[tuple[int, Literal[3]], {_F64}]"',
        15: f'"{_ND}[tuple[N+1], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[1], Literal[2]], {_F64}]"',
        19: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
        21: f'"{_ND}[tuple[N+1], {_F32}]"',
        22: f'"{_ND}[tuple[N+1], {_F32}]"',
        33: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
        34: f'"{_ND}[tuple[Literal[2], Literal[2]], {_F64}]"',
        46: f'"{_ND}[tuple[Literal[2], Literal[2]], {_F64}]"',
        51: f'"{_ND}[tuple[()], {_F64}]"',
    }, result.stdout


def test_coverage_review_catch() -> None:
    result = run_mypy(FIXTURES / "bad_coverage_review.py")
    assert _messages_by_line(result) == {
        12: ["matmul inner dimensions disagree: 3 vs 4  [numty-shape]"],
        19: [
            'Incompatible types in assignment (expression has type '
            '"ndarray[tuple[Literal[2], Literal[2]], dtype[float64]]", variable has type '
            '"ndarray[tuple[Literal[3], Literal[3]], dtype[float64]]")  [assignment]'
        ],
        22: [
            'Incompatible types in assignment (expression has type '
            '"ndarray[tuple[Literal[2], Literal[2]], dtype[float64]]", variable has type '
            '"ndarray[tuple[Literal[3], Literal[3]], dtype[float64]]")  [assignment]'
        ],
    }, result.stdout


# Issue 415: a union formal with a formula member (`F64[K] | F64["K-1"]`)
# was solved to `Never` and refused a `(K-1,)` argument; the call-site
# checks skipped a union formal with a scalar member.
def test_union_formula_formal_ok() -> None:
    result = run_mypy(FIXTURES / "union_formula_formal_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        43: f'"{_ND}[tuple[N-1], {_F64}]"',
        44: f'"{_ND}[tuple[N, M], {_F64}]"',
        45: f'"{_ND}[tuple[Literal[5]], {_F64}]"',
    }, result.stdout


def test_union_formula_formal_catch() -> None:
    result = run_mypy(FIXTURES / "bad_union_formula_formal.py")

    def arg(got: str, members: tuple[str, str]) -> str:
        expected = " | ".join(f"ndarray[tuple[{m}], dtype[float64]]" for m in members)
        return (
            f'Argument 2 to "fill" has incompatible type "ndarray[tuple[{got}], dtype[float64]]"; '
            f'expected "{expected}"  [arg-type]'
        )

    def names(axis: int) -> str:
        return (
            f"call-site binding of 'N' (argument 'mean', axis 0, and argument 'rowcov', axis {axis}): "
            "M and N are different names  [numty-names]"
        )

    assert _messages_by_line(result) == {
        21: [arg("K-2", ("K", "K-1"))],
        22: [arg("Literal[4]", ("Literal[6]", "Literal[5]"))],
        24: [names(0), names(1)],
        25: [
            "call-site shape conflict for 'N': 3 (argument 'mean', axis 0) vs 4 (argument 'rowcov', axis 0)"
            "  [numty-callsite]"
        ],
    }, result.stdout


def test_ts_batch_axes_shifted_against_themselves_are_reported() -> None:
    # Issue 411: `(*Ts,)` against `(*Ts, K)` runs only for some batch
    # shapes, so it is the names report, as `(B,)` against `(B, K)` is;
    # one error per line, without mypy's `[operator]` or `[arg-type]`.
    result = run_mypy(FIXTURES / "bad_ts_batch_axes.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 15, 16, 17, 18, 19, 20], result.stdout
    for line in errors:
        assert len(errors[line]) == 1 and "[numty-names]" in errors[line][0], result.stdout
    assert "the last axis of *Ts and K are different names" in errors[14][0], result.stdout
    assert "*Ts meets itself 1 axis off" in errors[15][0], result.stdout
    assert "einsum label 'j'" in errors[20][0], result.stdout
    off = run_mypy(FIXTURES / "bad_ts_batch_axes.py", flags=("--disable-error-code", "numty-names"))
    assert off.returncode == 0, off.stdout


def test_ts_batch_axes_through_the_rules() -> None:
    # Issue 411, shaperules 0.7: `*Ts` goes into the rules as a run of
    # axes, so broadcast, matmul, argmax, the axis movers and the joins
    # answer for every length of the batch. `x.swapaxes(-1, -2)` was
    # `(*Ts, N, K)`, the stubs' unmoved shape.
    result = run_mypy(FIXTURES / "ts_rules_ok.py")
    assert result.returncode == 0, result.stdout
    k, nm, kn = (f'"{_ND}[tuple[*Ts, {tail}], {_F64}]"' for tail in ("K", "N, M", "K, N"))
    reveals = reveals_by_line(result)
    assert reveals[17].startswith(f'"{_ND}[tuple[*Ts], numpy.dtype[numpy.signedinteger'), result.stdout
    del reveals[17]
    assert reveals == {
        15: k, 16: nm, 18: kn, 19: kn, 20: kn,
        21: f'"{_ND}[tuple[*Ts, K, Literal[1]], {_F64}]"',
        22: f'"{_ND}[tuple[*Ts, K, Literal[2]], {_F64}]"',
        23: f'"{_ND}[tuple[*Ts, 2*K], {_F64}]"',
    }, result.stdout


def test_ts_products_through_the_rules() -> None:
    # shaperules 0.12.1 (shaperules#80): dot, inner, vecdot and tensordot
    # take a `*Ts` operand as a run of axes. Each was the stubs' `Any`;
    # where the summed axes come after `*Ts` the result keeps it, and two
    # summed sizes that never fit are the error at every length of it.
    result = run_mypy(FIXTURES / "ts_products.py")
    shape = {tail: f'"{_ND}[tuple[*Ts{tail}], {_F64}]"' for tail in (", M", ", N, M", "")}
    assert reveals_by_line(result) == {
        15: shape[", M"], 16: shape[", N, M"], 17: shape[", M"], 18: shape[", N, M"],
        19: shape[""], 20: shape[", M"], 21: '"numpy.ndarray[Any, Any]"',
    }, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [22, 23, 24, 25], result.stdout
    ops = {22: "dot contracted", 23: "inner contracted", 24: "vecdot inner", 25: "tensordot contracted"}
    for line, op in ops.items():
        assert f"{op} dimensions disagree: 3 vs 4  [numty-shape]" in errors[line][0], result.stdout


def test_ts_batch_axes_refused_by_the_rules() -> None:
    # Issue 411, shaperules 0.7: a settled axis after `*Ts` that never
    # fits is the broadcast error; an axis of `*Ts` against a name is
    # the names report, as two names are; the moved axes are checked
    # against the declared return. shaperules 0.8.1: items holding `*Ts`
    # beside different numbers of other axes differ in rank at every
    # length of it, which concatenate and stack report as known ranks.
    result = run_mypy(FIXTURES / "bad_ts_rules.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 16, 20, 24, 28, 29], result.stdout
    assert "concatenate ranks differ: (*Ts, K), (*Ts,)  [numty-shape]" in errors[28][0], result.stdout
    assert "stack ranks differ: (*Ts, K), (*Ts,)  [numty-shape]" in errors[29][0], result.stdout
    assert [e.split("): ")[-1] for e in errors[15]] == [
        "K and M are different names  [numty-names]",
        "the last axis of *Ts and K are different names  [numty-names]",
    ], result.stdout
    assert "disagree at trailing axis 0: 2 vs 3 (shapes (*Ts, 2) vs (2, 3))  [numty-broadcast]" in errors[16][0]
    assert '"ndarray[tuple[*Ts, K, N], dtype[float64]]"' in errors[20][0], result.stdout
    assert "K and the last axis of *Ts are different names  [numty-names]" in errors[24][0], result.stdout
    assert "24: note: s[..., None] in place of s gives (*Ts, K), the declared shape" in result.stdout


def test_concatenate_of_runs_whose_ranks_differ_is_reported() -> None:
    # (*Ts,) beside (K, *Ts) on axis 0 or axis 3, and (*Ts, K) beside (*Ts,) on axis 5.
    # An operand has no axes, or the axis is out of range, before the ranks are compared.
    # The ranks differ at every length of *Ts, so the call is reported.
    result = run_mypy(FIXTURES / "bad_join_ranks_apart.py")
    assert result.returncode == 1, result.stdout
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 19, 24], result.stdout
    assert "concatenate ranks differ: (*Ts,), (K, *Ts)  [numty-shape]" in errors[14][0], result.stdout
    assert "concatenate ranks differ: (*Ts,), (K, *Ts), (*Ts,)  [numty-shape]" in errors[19][0], result.stdout
    assert "concatenate ranks differ: (*Ts, K), (*Ts,)  [numty-shape]" in errors[24][0], result.stdout


def test_repair_note_under_a_shape_report() -> None:
    # shaperules 0.7 `repairs`: under a broadcast, matmul, concatenate or
    # stack report whose result has a declared shape, a note names the
    # edit of the operands (as written) that gives it. No note without a
    # declared shape, for an operand that is not a name, when no edit
    # gives the shape, or when `# type: ignore[code]` silences the report.
    result = run_mypy(FIXTURES / "bad_repairs.py")
    notes = {
        int(line.split(":")[1]): line.split(": note: ")[1]
        for line in result.stdout.splitlines()
        if ": note: " in line
    }
    assert notes == {
        14: "w.swapaxes(-2, -1) in place of w gives (N, M), the declared shape",
        18: "w @ x gives (M, N), the declared shape",
        22: "b.squeeze(-1) in place of b gives (2, N), the declared shape",
        26: "s[..., None] in place of s gives (N, K), the declared shape",
        31: "s[..., None] in place of s gives (3, 4), the declared shape",
        35: "s[..., None] in place of s gives (N, K), the declared shape",
        48: "s[..., None] in place of s gives (N, K), the declared shape",
    }, result.stdout
    assert sorted(_errors_by_line(result)) == [14, 18, 22, 26, 31, 35, 39, 43, 48, 52, 56], result.stdout


def test_ts_batch_axes_from_builders_reshape_einsum_and_index_arrays() -> None:
    # Issue 411: a bare `shape: tuple[*Ts]` fits the builders and reshape
    # with no `[type-var]` or `[arg-type]`; einsum reads `*Ts` inside
    # `...`; index arrays after a leading `...` gather in place.
    result = run_mypy(FIXTURES / "ts_batch_axes_ok.py")
    assert result.returncode == 0, result.stdout
    kk = f'"{_ND}[tuple[*Ts, K, K], {_F64}]"'
    k = f'"{_ND}[tuple[*Ts, K], {_F64}]"'
    assert reveals_by_line(result) == {
        13: kk, 14: f'"{_ND}[tuple[*Ts], {_F64}]"', 15: k, 16: k, 17: k, 18: k, 19: kk, 20: k, 21: k, 22: kk,
    }, result.stdout


def test_size_fixed_at_one_by_a_test() -> None:
    # Issue 404: where a test has fixed a size at 1 (`if C.shape[1] ==
    # 1:`, `assert B.shape[0] == 1`, `if B.shape[1] != 1: raise`, a
    # parameter `n: N`, a local holding `a.shape[0]`, an attribute set
    # from `A.shape[0]`, a property returning `B.shape[1]` declared after
    # its use), a broadcast reads it as 1, two names fixed at 1 are one
    # size, and a returned or annotated 1 is the declared name.
    result = run_mypy(FIXTURES / "size_at_one_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {53: f'"{_ND}[tuple[M], {_F64}]"'}, result.stdout


def test_size_test_that_does_not_hold_keeps_the_report() -> None:
    # Issue 404: no test, the else branch, the code after the if-block,
    # a name rebound after the test (or later in a loop the test is
    # outside of), a branch that does not leave, another value, one side
    # of an `or`, and a nested function: the report stays.
    result = run_mypy(FIXTURES / "bad_size_at_one.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 22, 28, 34, 40, 47, 52, 57, 65, 71], result.stdout
    for line, messages in errors.items():
        code = "[return-value]" if line == 71 else "[numty-names]"
        assert all(code in message for message in messages), result.stdout


def test_ndim_test_narrows_a_union_of_ranks() -> None:
    # Issues 354, 414: `x.ndim == c` and `x.ndim != c` narrow a union of
    # arrays of several ranks (as mypy narrows a tagged union): in an
    # if/else, after an assert or an early exit, in a ternary, and for a
    # numpy scalar member (rank 0). `len(x.shape) == c` narrows by the
    # length of the shape tuple. A local holding `x.ndim` stays `int`.
    # An array of unknown rank stays in every branch, and so does a
    # member that mypy finds overlaps it.
    result = run_mypy(FIXTURES / "ndim_narrowing_ok.py")
    assert result.returncode == 0, result.stdout
    both = f'"{_ND}[tuple[N], {_F64}] | {_ND}[Any, {_F64}]"'
    assert reveals_by_line(result) == {59: both, 61: both}, result.stdout


def test_ndim_test_that_does_not_narrow_keeps_the_report() -> None:
    # Issues 354, 414: a lift in the wrong place, or in the wrong branch,
    # is checked against the one member the branch has. An ordering test
    # (`x.ndim < 2`), a test on a local holding `x.ndim`, a test on
    # another name, and a name bound again after the test do not narrow.
    # A test against a rank a non-union array does not have leaves the
    # branch checked. A parameter lifted in place keeps its declared
    # union: the assignment is refused.
    result = run_mypy(FIXTURES / "bad_ndim_narrowing.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [14, 20, 21, 27, 34, 40, 47, 52, 58, 59], result.stdout
    codes = {52: "[numty-axis]", 58: "[assignment]"}
    for line, messages in errors.items():
        assert all(codes.get(line, "[return-value]") in message for message in messages), result.stdout


def test_asarray_scalar_member_is_zero_d_in_a_local() -> None:
    # Issue 414: np.asarray of a union with a scalar member, as the value
    # of a local bound once, gives the scalar member as a 0-d array, so a
    # test on `.ndim` dispatches over 0-d, 1-D and 2-D. A local bound
    # again (`w = np.array(weights)`, then `w = np.repeat(w, n)` under
    # `if w.shape == ():`) and an argument whose parameter refuses the
    # 0-d member keep the stubs' answer for it.
    result = run_mypy(FIXTURES / "asarray_scalar_member_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        14: f'"{_ND}[tuple[N], {_F64}] | {_ND}[tuple[()], {_F64}]"',
        44: f'"{_ND}[tuple[N], {_F64}] | {_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
    }, result.stdout


def test_asarray_scalar_member_is_checked_in_its_branch() -> None:
    # Issue 414: the 0-d member returned where (N,) is declared, a
    # matrix lifted with the point axis first, and an index into the
    # 0-d member are reported.
    result = run_mypy(FIXTURES / "bad_asarray_scalar_member.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [15, 25, 34], result.stdout
    codes = {15: "[return-value]", 25: "[assignment]", 34: "[numty-axis]"}
    for line, messages in errors.items():
        assert all(codes[line] in message for message in messages), result.stdout


def test_broadcast_to_over_ts() -> None:
    # shaperules' `broadcast_to` takes runs of axes (shaperules#99): an
    # array or a target over `*Ts` is solved, and sizes outside the run
    # that never stretch are reported at every length of it.
    result = run_mypy(FIXTURES / "broadcast_to_over_ts.py")
    ts3 = '"numpy.ndarray[tuple[*Ts, Literal[3]], numpy.dtype[numpy.float64]]"'
    assert reveals_by_line(result) == {12: ts3, 13: ts3}, result.stdout
    assert _messages_by_line(result) == {
        14: [
            "broadcast_to of shape (4,) is incompatible with target shape (*Ts, 3): 4 vs 3 at trailing axis 0  "
            "[numty-shape]"
        ],
        15: [
            "broadcast_to of shape (5, *Ts, 3) is incompatible with target shape (4, *Ts, 3): 5 vs 4 before the *Ts  "
            "[numty-shape]"
        ],
    }, result.stdout
    assert _run_fixture("broadcast_to_over_ts.py") == ["(2, 7, 3) (2, 7, 3)", "ValueError", "ValueError"]


def test_index_rule_keys() -> None:
    # The getitem solver is shaperules' `index` (shaperules#92): index
    # arrays beside a `*Ts` are placed, a 0-d mask beside an array is
    # solved, and positions on an axis of size 0 are numpy's IndexError.
    result = run_mypy(FIXTURES / "index_rule_keys.py")
    ts = '"numpy.ndarray[tuple[Literal[2], *Ts], numpy.dtype[numpy.float64]]"'
    assert reveals_by_line(result) == {
        12: ts,
        13: ts,
        14: '"numpy.ndarray[tuple[Literal[2], Literal[4]], numpy.dtype[numpy.float64]]"',
    }, result.stdout
    assert _messages_by_line(result) == {
        15: ["an index array indexes axis 0, of size 0 (shape (0, 3))  [numty-axis]"],
    }, result.stdout
    assert _run_fixture("index_rule_keys.py") == ["(2, 6, 6) (2, 6, 6) (2, 4)", "IndexError"]


# A Python number NumPy refuses for its value beside an array is a
# `numty-value` error (shaperules 0.16.0 answers by the value). The
# script run of the fixture is the oracle: each reported call raises,
# each silent one runs. `bool ** 2` is int8 by the operator's rule.
def test_value_operands() -> None:
    result = run_mypy(FIXTURES / "bad_value_operands.py")
    overflow = "raises OverflowError: the Python int {} does not fit the type NumPy casts it to  [numty-value]"
    assert _messages_by_line(result) == {
        24: ["`+` " + overflow.format(1000)],
        28: ["`+` " + overflow.format(1000)],
        32: ["`-` " + overflow.format(-200)],
        36: ["`&` " + overflow.format(-1)],
        40: ["`<<` " + overflow.format(200)],
        44: ["`+` " + overflow.format(2**40)],
        48: ["`*` " + overflow.replace("the Python int {}", "a Python int of 65 bits")],
        52: ["`**` raises ValueError: integers to negative integer powers are not allowed  [numty-value]"],
        56: ["add " + overflow.format(1000)],
        60: ["power raises ValueError: integers to negative integer powers are not allowed  [numty-value]"],
        65: ["`+=` " + overflow.format(1000)],
    }, result.stdout
    int8 = f"numpy.dtype[numpy.signedinteger[{_NB}_8Bit]]"
    assert reveals_by_line(result) == {
        86: f'"{_ND}[tuple[Literal[3]], {int8}]"',
        87: f'"{_ND}[tuple[Literal[3]], {_I64}]"',
        88: f'"{_ND}[tuple[Literal[3]], {_I64}]"',
    }, result.stdout
    assert _run_fixture("bad_value_operands.py") == [
        " ".join(["OverflowError"] * 7 + ["ValueError", "OverflowError", "ValueError", "OverflowError"] + ["ok"] * 4),
        "int8 int64 int64",
    ]


def test_value_code_can_be_disabled() -> None:
    result = run_mypy(FIXTURES / "bad_value_operands.py", flags=("--disable-error-code", "numty-value"))
    assert "error:" not in result.stdout, result.stdout


def test_builder_count_consistency_ok() -> None:
    # Issue 306: consistent `int` count expressions in builders pass at
    # annotated locals and returns, in both default and names-off modes,
    # and unannotated rebinding stays plain `int`.
    fixture = FIXTURES / "builder_count_consistency_ok.py"
    for flags in ((), NAMES_OFF):
        result = run_mypy(fixture, flags=flags)
        assert result.returncode == 0, result.stdout


def test_builder_count_consistency_catch() -> None:
    # Issue 306: provable contradictions between `int` count expressions and
    # the declared shape of an annotated local or return (`(2 * n, n)` for
    # `("2*N+1", N)`) are `[numty-shape]` errors in both modes; distinct counts
    # given to one declared name (or one count equating two declared names)
    # are `[numty-names]` reports, silent with `numty-names` disabled.
    fixture = FIXTURES / "bad_builder_count_consistency.py"
    shape_errors = {
        17: [
            "shape (2*dim_x,) cannot match declared (2*N+1,): "
            "axis 0 has no integer solution for 2*dim_x == 2*N+1  [numty-shape]"
        ],
        22: [
            "shape (2*self._dim_x, self._dim_x) cannot match declared (2*N+1, N): "
            "axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"
        ],
        32: ["shape (2*n, n) cannot match declared (2*N+1, N): axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"],
        33: ["shape (n, n+1) cannot match declared (N+1, N): axes 0 and 1 require N+1 == N-1  [numty-shape]"],
        34: ["shape (n, n+1) cannot match declared (N, N): axes 0 and 1 require N == N-1  [numty-shape]"],
        35: ["shape (n, n) cannot match declared (N, N+1): axes 0 and 1 require N == N+1  [numty-shape]"],
        36: ["shape (2*n, n) cannot match declared (2*N+1, N): axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"],
        37: [
            "shape (2*len(items), len(items)) cannot match declared (2*N+1, N): "
            "axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"
        ],
        39: ["shape (2*n, n) cannot match declared (2*N+1, N): axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"],
        44: ["shape (2*n, n) cannot match declared (2*K+1, K): axes 0 and 1 require 2*K+1 == 2*K  [numty-shape]"],
        48: ["shape (2*n, n) cannot match declared (2*N+1, N): axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"],
        53: ["shape (2*n, n) cannot match declared (2*N+1, N): axes 0 and 1 require 2*N+1 == 2*N  [numty-shape]"],
    }
    names_errors = {
        18: ["shape (dim_x, dim_x) for declared (N, M): axes 0 and 1 equate different names (N vs M)  [numty-names]"],
        27: [
            "shape (S, self._dim_x, self._dim_z) for declared (S, N, N): "
            "axes 1 and 2 give different sizes for N (self._dim_x vs self._dim_z)  [numty-names]"
        ],
        57: [
            "shape (2*a+1, b) for declared (2*N+1, N): "
            "axes 0 and 1 give different sizes for N (2*a+1 vs b)  [numty-names]"
        ],
        58: [
            "shape (len(xs), len(ys)) for declared (N, N): "
            "axes 0 and 1 give different sizes for N (len(xs) vs len(ys))  [numty-names]"
        ],
        59: [
            "shape (data.shape[0], data.shape[1]) for declared (N, N): "
            "axes 0 and 1 give different sizes for N (data.shape[0] vs data.shape[1])  [numty-names]"
        ],
        60: ["shape (a, b) for declared (N, N): axes 0 and 1 give different sizes for N (a vs b)  [numty-names]"],
        61: ["shape (a, b) for declared (K, K): axes 0 and 1 give different sizes for K (a vs b)  [numty-names]"],
    }
    on = run_mypy(fixture)
    assert _messages_by_line(on) == {**shape_errors, **names_errors}, on.stdout
    off = run_mypy(fixture, flags=NAMES_OFF)
    assert _messages_by_line(off) == shape_errors, off.stdout


def test_layer_nongeneric_scope_leak() -> None:
    # Issue #560 (#28 audit A): method-scoped dims stored on `self` in a
    # non-generic class must not silently match same-named dims in other methods.
    result = run_mypy(FIXTURES / "layer_nongeneric_scope_leak.py")
    assert result.returncode != 0, result.stdout
    assert "holds method-scoped dims inp, out (bound in __init__)" in result.stdout, result.stdout
    assert "[numty-annotation]" in result.stdout, result.stdout


def test_layer_generic_derived_method() -> None:
    # Issue #560 (finishes #128): generic class method signatures substitute
    # class type args into expression dims (`"I+2"` -> `Literal[5]`), and
    # single-site `?U` attributes stay isolated per instance.
    result = run_mypy(FIXTURES / "layer_generic_derived_method.py")
    assert result.returncode != 0, result.stdout
    assert (
        '22: note: Revealed type is "numpy.ndarray[tuple[Literal[5], Literal[6]], numpy.dtype[numpy.float64]]"'
        in result.stdout
    ), result.stdout
    assert (
        '23: note: Revealed type is "numpy.ndarray[tuple[Literal[8], Literal[6]], numpy.dtype[numpy.float64]]"'
        in result.stdout
    ), result.stdout
    assert "24: error:" in result.stdout and "Literal[5]" in result.stdout and "Literal[6]" in result.stdout, (
        result.stdout
    )
    assert "28: note: Revealed type is" in result.stdout and "?pl.?U@15" in result.stdout, result.stdout
    assert "29: error:" in result.stdout and "[numty-names]" in result.stdout, result.stdout
    assert result.stdout.count(": error:") == 2, result.stdout


def test_model_demo_numpy() -> None:
    # Issue #563 (#28): Generic NumPy Linear + MLP end-to-end demo.
    result = run_mypy(FIXTURES / "model_demo_numpy.py")
    assert result.returncode != 0, result.stdout
    assert (
        '32: note: Revealed type is "numpy.ndarray[tuple[Literal[32], Literal[10]], numpy.dtype[numpy.float64]]"'
        in result.stdout
    ), result.stdout
    assert "33: error:" in result.stdout and "Literal[100]" in result.stdout and "Literal[784]" in result.stdout, (
        result.stdout
    )
    assert result.stdout.count(": error:") == 1, result.stdout



def test_issue580_correct_code_is_clean() -> None:
    # Issue 580: a size that cancels back to a bare name (`len(x) + 1`
    # less one, `np.zeros(k + 1)[1:]`) is the function's own name even
    # when another function names the same TypeVar; a forwarded tuple
    # with a union item takes its free name; an array of no rank with a
    # ranked one keeps the promoted dtype (the stubs' answer differed per
    # overload trial and mypy erased it to `ndarray[Any, Any]`); an
    # overload implementation may return a formula; `len(z) == 1` and a
    # local bound to `N` in both arms fix `N` at 1; `b: Box[K] = Box()`
    # takes `K` from the declared type, also nested (`Shelf[Shelf[K]]`),
    # through a base class and for `Pair[K, K]` declared `Pair[N, N]`.
    # A shape of `tuple[int, ...]` has no rank either.
    result = run_mypy(FIXTURES / "issue580_ok.py")
    assert result.returncode == 0, result.stdout
    c128 = f'"{_ND}[tuple[Any, ...], numpy.dtype[numpy.complex128]]"'
    assert reveals_by_line(result) == {44: c128, 45: c128, 134: c128}, result.stdout


def test_issue580_mistakes_are_still_reported() -> None:
    # Issue 580: each fix leaves the mistake next to it reported: a size
    # that does not cancel, a forwarded signature name where a free one is
    # declared, a complex value returned as float64 (claimed float64,
    # and so silent, before), a body that returns the wrong formula, a
    # local bound to two sizes or rebound by `+=`, the length of another
    # array, the `!=` branch, a class of another name, and one name
    # declared as two sizes (`Pair[N, M]` for `-> Pair[K, K]`).
    result = run_mypy(FIXTURES / "bad_issue580.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [21, 25, 33, 37, 47, 56, 64, 70, 76, 87, 99], result.stdout
    codes = {87: "[assignment]", 99: "[assignment]", **dict.fromkeys((56, 64, 70, 76), "[numty-names]")}
    for line, messages in errors.items():
        code = codes.get(line, "[return-value]")
        assert all(code in message for message in messages), result.stdout
    # An implementation returning another formula than an item's is
    # mypy's own overload error, on the default misc code (so this
    # fixture is not one of the `bad_*` ones).
    assert_single_error(
        run_mypy(FIXTURES / "issue580_overload_formula_mismatch.py"),
        "cannot produce return type of signature 2",
        line=14,
    )


# Issue 581: a scalar member of a union was `Any` in `np.dot` and
# `np.atleast_1d/2d`, `np.squeeze` of a union was `ndarray[Any, Any]`, and
# a one-letter dtype code (`"d"`) dropped the shape and the dtype.
def test_union_scalar_member_lifts_ok() -> None:
    result = run_mypy(FIXTURES / "union_scalar_member_lifts.py")
    assert result.returncode == 0, result.stdout
    f32 = "numpy.dtype[numpy.floating[numpy._typing._nbit_base._32Bit]]"
    any_dt = "numpy.dtype[Any]"
    assert reveals_by_line(result) == {
        15: f'"{_ND}[tuple[Literal[5], Literal[1]], {_F64}] | {_ND}[tuple[Literal[5], Literal[2]], {_F64}]"',
        16: f'"{_ND}[tuple[Literal[5], Literal[1]], {_F64}] | {_ND}[tuple[Literal[5], Literal[2]], {_F64}]"',
        20: f'"{_ND}[tuple[Literal[1], Literal[1]], {any_dt}]"',
        21: f'"{_ND}[tuple[Literal[1]], {any_dt}]"',
        22: f'"{_ND}[tuple[Literal[1], Literal[3]], {_F64}] | {_ND}[tuple[Literal[1], Literal[1]], {any_dt}]"',
        23: f'"{_ND}[tuple[Literal[3]], {_F64}] | {_ND}[tuple[Literal[1]], {any_dt}]"',
        24: f'"{_ND}[tuple[Literal[1], Literal[1], Literal[1]], {f32}]"',
        28: f'"{_ND}[tuple[N, N], {_F64}] | {_ND}[tuple[N], {_F64}]"',
        33: f'"{_ND}[tuple[L+1, L+1], {_F64}]"',
        34: f'"{_ND}[tuple[L, L], {f32}]"',
        35: f'"{_ND}[tuple[L], numpy.dtype[numpy.complex128]]"',
    }, result.stdout


def test_union_scalar_member_lifts_catch() -> None:
    result = run_mypy(FIXTURES / "bad_union_scalar_member_lifts.py")
    errors = _errors_by_line(result)
    assert sorted(errors) == [13, 20, 24], result.stdout
    assert "[return-value]" in errors[13][0] and "Literal[5], Literal[2]" in errors[13][0], errors
    assert "[arg-type]" in errors[20][0] and "tuple[N, N]" in errors[20][0], errors
    assert "[return-value]" in errors[24][0] and "Literal[1], Literal[1]" in errors[24][0], errors


# Issue 581: `np.zeros(list(y.shape))` lost the rank, fft with a runtime
# `n` was `ndarray[Any, Any]`, and a runtime `axis` skipped the rank check
# of a join.
def test_runtime_axis_and_sizes_ok() -> None:
    result = run_mypy(FIXTURES / "runtime_axis_and_sizes.py")
    assert result.returncode == 0, result.stdout
    c128 = "numpy.dtype[numpy.complex128]"
    assert reveals_by_line(result) == {
        16: f'"{_ND}[tuple[C, M], {_F64}]"',
        19: f'"{_ND}[tuple[C, int], {_F64}]"',
        22: f'"{_ND}[tuple[int, int], {_F64}]"',
        # `.append` may grow it: the stubs' answer.
        25: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        29: f'"{_ND}[tuple[B, int], {c128}]"',
        30: f'"{_ND}[tuple[B, M], {c128}]"',
        31: f'"{_ND}[tuple[2*N], {c128}]"',
        32: f'"{_ND}[tuple[int], {c128}]"',
        33: f'"{_ND}[tuple[M//2+1], {c128}]"',
        34: f'"{_ND}[tuple[int, N], {c128}]"',
        35: f'"{_ND}[tuple[M], {_F64}]"',
    }, result.stdout


def test_runtime_axis_and_sizes_catch() -> None:
    result = run_mypy(FIXTURES / "bad_runtime_axis_and_sizes.py")
    assert _messages_by_line(result) == {
        15: ["concatenate ranks differ: (N,), (C, M)  [numty-shape]"],
        16: ["concatenate ranks differ: (N,), (C, M)  [numty-shape]"],
        17: ["stack ranks differ: (N,), (C, M)  [numty-shape]"],
        24: ["concatenate ranks differ: (N,), (C, ?)  [numty-shape]"],
    }, result.stdout


# Issue 581: `x + x` re-minted a slice count, an `int` axis of an argument
# erased the callee's formula return, lists bound to a name or built by
# `append` in a `range` loop had no length, `[...] + [...]` was `Any` in
# `column_stack`, and two arguments sharing one `*Shape` were not compared.
def test_kept_sizes_and_lengths_ok() -> None:
    result = run_mypy(FIXTURES / "kept_sizes_and_lengths.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        20: f'"{_ND}[tuple[?m], {_F64}]"',
        21: f'"{_ND}[tuple[-?m+N], {_F64}]"',
        23: f'"{_ND}[tuple[?m, 2*K], {_F64}]"',
        31: f'"{_ND}[tuple[N-2, int], {_F64}]"',
        32: f'"{_ND}[tuple[-M+N, int], {_F64}]"',
        38: f'"{_ND}[tuple[P, K, K], {_F64}]"',
        39: f'"{_ND}[tuple[P, K, K], {_F64}]"',
        # A `continue` may skip the `append`: the count is unknown.
        55: f'"{_ND}[tuple[?U@55, K, K], {_F64}]"',
        59: f'"{_ND}[tuple[N, Literal[3]], {_F64}]"',
        60: f'"{_ND}[tuple[N, Literal[5]], {_F64}]"',
        65: f'"{_ND}[tuple[S, ?U@65], {_F64}]"',
    }, result.stdout


def test_kept_sizes_and_lengths_catch() -> None:
    result = run_mypy(FIXTURES / "bad_kept_sizes_and_lengths.py")
    assert _messages_by_line(result) == {
        21: [
            "call-site shape conflict for '*Ts': (C, M) (argument 'x') vs (N,) (argument 'y'): "
            "runs of different lengths  [numty-callsite]"
        ],
        22: [
            "call-site binding of '*Ts' (argument 'x', axis 1, and argument 'y', axis 1): "
            "M and N are different names  [numty-names]"
        ],
        23: [
            "call-site shape conflict for '*Ts': C-1 (argument 'x', axis 0) vs C (argument 'y', axis 0)  "
            "[numty-callsite]"
        ],
        28: [
            "vstack: the items have mixed ranks ((N,), (N, K, K)) that do not vstack; "
            "annotate the items or ignore  [numty-bail]"
        ],
    }, result.stdout


def test_list_writes_and_int_axes_ok() -> None:
    # PR 583 review: `del`, `+=`, unpacked and loop-target writes of a
    # list local; tuple and array sums; an `int` axis binds nothing;
    # atleast of a union with two array members keeps the stubs' answer.
    result = run_mypy(FIXTURES / "list_writes_and_int_axes.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        20: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        23: f'"{_ND}[tuple[int, M], {_F64}]"',
        26: f'"{_ND}[tuple[int, int], {_F64}]"',
        29: f'"{_ND}[tuple[Any, ...], {_F64}]"',
        33: f'"{_ND}[tuple[int, M], {_F64}]"',
        39: f'"{_ND}[tuple[?U@39, K, K], {_F64}]"',
        44: f'"{_ND}[tuple[?U@44, K, K], {_F64}]"',
        63: f'"{_ND}[tuple[M+1, L+1], {_F64}]"',
        64: f'"{_ND}[tuple[M-P, int], {_F64}]"',
        68: f'"{_ND}[tuple[Any, ...], numpy.dtype[Any]]"',
        69: (
            f'"{_ND}[tuple[Literal[1], Literal[3]], {_F64}] | '
            f'{_ND}[tuple[Literal[1], Literal[1]], numpy.dtype[Any]]"'
        ),
    }, result.stdout


def test_list_writes_and_int_axes_catch() -> None:
    result = run_mypy(FIXTURES / "bad_list_writes_and_int_axes.py")
    assert _messages_by_line(result) == {
        17: [
            "call-site shape conflict for '*Ts': (C, ?) (argument 'x') vs (N,) (argument 'y'): "
            "runs of different lengths  [numty-callsite]"
        ],
        18: [
            "call-site binding of '*Ts' (argument 'x', axis 0, and argument 'y', axis 0): "
            "C and M are different names  [numty-names]"
        ],
    }, result.stdout


def test_issues_586_587_ok() -> None:
    result = run_mypy(FIXTURES / "issues_586_587_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = f"{_ND}[tuple[{{}}], {_F64}]"
    i_any = f"{_ND}[tuple[Literal[1], max(M, N)], numpy.dtype[numpy.signedinteger[{_NB}_32Bit | {_NB}_64Bit]]]"
    assert reveals_by_line(result) == {
        27: f'"{f64.format("Literal[1], max(M, N)-1")}"',
        28: f'"{f64.format("Literal[1], max(M, N)-1")}"',
        29: f'"{f64.format("Literal[1], max(M, N)-1")}"',
        30: f'"{f64.format("Literal[1], max(M, N)-1")}"',
        32: f'"{i_any}"',
        34: f'"{f64.format("Literal[1], min(M, N)")}"',
        43: f'"{f64.format("C, int")}"',
        44: f'"{f64.format("C, int")}"',
        45: f'"{f64.format("C, int")}"',
        46: f'"{f64.format("C, Literal[4]")}"',
        48: f'"{f64.format("C, int")}"',
        52: f'"{f64.format("max(L, N)-min(L, N)+1")}"',
        53: f'"{f64.format("max(L, N)")}"',
        58: f'"{f64.format("M+N+1")}"',
        59: f'"{f64.format("M")}"',
        60: f'"{f64.format("max(M, N)")}"',
        65: f'"{f64.format("K")} | {f64.format("?U@65")}"',
        66: f'"{f64.format("Literal[3]")} | {f64.format("?U@66")}"',
        77: f'"{_ND}[tuple[Literal[2]], numpy.dtype[Any]]"',
        78: f'"{f64.format("Literal[2]")}"',
        79: f'"{f64.format("Literal[1]")}"',
    }, result.stdout
    assert _run_fixture("issues_586_587_ok.py") == [
        "(4, 3)",
        "(3,)",
        "(4,)",
        "(3,) (4, 3) (4, 3)",
        "int64 float64",
    ]


def test_issues_586_587_bad() -> None:
    result = run_mypy(FIXTURES / "bad_issues_586_587.py")
    assert _messages_by_line(result) == {
        18: ["cannot assign value of shape (K, M) into target of shape (M,)  [numty-broadcast]"],
        20: ["cannot assign value of shape (2, 3) into target of shape (3,)  [numty-broadcast]"],
        21: ["cannot assign value of shape (1, 4) into target of shape (3,)  [numty-broadcast]"],
        22: ["cannot assign value of shape (1,) into scalar target (shape (4, 3))  [numty-broadcast]"],
        32: ["cannot assign value of shape (3,) into scalar target (shape (2, 3))  [numty-broadcast]"],
        33: ["cannot assign value of shape (3,) into scalar target (shape (2, 3))  [numty-broadcast]"],
        34: ["cannot assign value of shape (N,) into scalar target (shape (5, 2))  [numty-broadcast]"],
        38: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[C, int], dtype[float64]]", '
            'variable has type "ndarray[tuple[C], dtype[float64]]")  [assignment]'
        ],
        43: ["broadcast shapes disagree at trailing axis 0: 3 vs 2 (shapes (3,) vs (2,))  [numty-broadcast]"],
        44: ["broadcast shapes disagree at trailing axis 0: 3 vs 2 (shapes (3,) vs (2,))  [numty-broadcast]"],
        48: ["broadcast at trailing axis 0 (shapes (N,) vs (M,)): N and M are different names  [numty-names]"],
        49: ["broadcast at trailing axis 0 (shapes (N,) vs (M,)): N and M are different names  [numty-names]"],
        54: [
            "assignment of shape (max(L+1, N)-min(L+1, N)+1,) into target of shape (-L+N+1,): "
            "max(L+1, N)-min(L+1, N)+1 and -L+N+1 are different sizes  [numty-names]"
        ],
    }, result.stdout


def test_issues_590_591_ok() -> None:
    result = run_mypy(FIXTURES / "issues_590_591_ok.py")
    assert result.returncode == 0, result.stdout
    f64 = f"{_ND}[tuple[{{}}], {_F64}]"
    c128 = f"{_ND}[tuple[{{}}], numpy.dtype[numpy.complex128]]"
    f_any = f"{_ND}[tuple[{{}}], numpy.dtype[numpy.floating[Any]]]"
    dt_any = f"{_ND}[tuple[{{}}], numpy.dtype[Any]]"
    assert reveals_by_line(result) == {
        75: f'"{f64.format("P+1")}"',
        76: f'"{f64.format("P")}"',
        81: f'"{f64.format("int")}"',
        82: f'"{f64.format("int")}"',
        86: f'"{f64.format("P+1")}"',
        87: f'"{f64.format("int")}"',
        93: f'"{f64.format("N, ?U@93")}"',
        94: f'"{f64.format("N, ?U@94")}"',
        96: f'"{f64.format("N, Literal[3]")}"',
        107: f'"{f64.format("S, ?U@107")}"',
        108: f'"{f64.format("S, ?U@108")}"',
        109: f'"{f64.format("S, ?U@109")}"',
        110: f'"{f64.format("?U@110, S")}"',
        111: f'"{f64.format("?U@111")}"',
        112: f'"{f_any.format("?U@112, S")}"',
        113: f'"{dt_any.format("?U@113, S")}"',
        114: f'"{f64.format("S, K+2")}"',
        127: f'"{f64.format("K")} | {f64.format("K, Literal[1]")}"',
        128: f'"{f64.format("K")} | {f64.format("K, Literal[1]")}"',
        129: f'"{f64.format("K")} | {f64.format("K, Literal[1]")}"',
        130: f'"{f64.format("K")} | {f64.format("K, Literal[1]")}"',
        135: f'"{f64.format("N")} | float"',
        136: f'"{f64.format("N")} | float"',
        137: f'"{f64.format("N")} | float"',
        138: f'"{f64.format("N")} | numpy.float64"',
        139: f'"{f64.format("N")} | numpy.float64"',
        146: f'"{f64.format("N, P")} | {f64.format("N, Literal[1]")}"',
        147: f'"{f64.format("N, N")} | {f64.format("Literal[1], Literal[1]")}"',
        148: f'"{f64.format("N, N")} | {f64.format("Literal[1], Literal[1]")}"',
        149: f'"{f64.format("N, N")} | {f64.format("Literal[1], Literal[1]")}"',
        150: f'"{f64.format("N, N")} | {f64.format("Literal[1], N")}"',
        152: f'"{f64.format("int, int")}"',
        153: f'"{f64.format("int, int")}"',
        154: f'"{c128.format("int")}"',
        155: f'"{f64.format("int")}"',
        165: f'"{f64.format("N")} | {_ND}[tuple[()], numpy.dtype[Any]]"',
        167: f'"{_ND}[tuple[()], numpy.dtype[Any]]"',
        174: f'"{f64.format("N, ?U@174")}"',
        175: f'"{f64.format("?U@175, K")}"',
        176: f'"{f64.format("?U@176, N, K")}"',
        186: f'"{f64.format("int")}"',
        187: f'"{f64.format("int")}"',
        188: f'"{f64.format("int")}"',
        193: f'"{f64.format("int")}"',
        194: '"numpy.float64"',
        195: f'"{f64.format("-K+N")}"',
        200: f'"{f64.format("N, Literal[2]")}"',
        201: f'"{f64.format("N, Literal[2]")}"',
        203: f'"{f64.format("N, Literal[2]")}"',
    }, result.stdout
    assert _run_fixture("issues_590_591_ok.py") == [
        "(3,) (3,)",
        "(5,)",
        "(3,)",
        "(4, 5)",
        "(3, 3) (3,)",
        "() (4,)",
        "(4, 3) (1, 2, 3)",
        "(4,) (2,)",
        "(4, 2) float64",
    ]


def test_issues_590_591_bad() -> None:
    result = run_mypy(FIXTURES / "bad_issues_590_591.py")
    assert _messages_by_line(result) == {
        23: [
            'Incompatible return value type (got "tuple[ndarray[tuple[K], dtype[float64]], '
            'ndarray[tuple[?J@22], dtype[float64]]]", expected "tuple[ndarray[tuple[K], dtype[float64]], '
            'ndarray[tuple[K], dtype[float64]]]")  [return-value]'
        ],
        32: [
            'Incompatible return value type (got "ndarray[tuple[Any], dtype[float64]]", '
            'expected "ndarray[tuple[P, P], dtype[float64]]")  [return-value]'
        ],
        36: [
            'Incompatible return value type (got "ndarray[tuple[?U@36+Z], dtype[float64]]", '
            'expected "ndarray[tuple[P], dtype[float64]]")  [return-value]'
        ],
        50: [
            'Incompatible return value type (got "ndarray[tuple[P+1], dtype[float64]]", '
            'expected "ndarray[tuple[P], dtype[float64]]")  [return-value]'
        ],
        59: [
            'Argument 1 to "take_col" has incompatible type "ndarray[tuple[K], dtype[float64]] | '
            'ndarray[tuple[K, Literal[1]], dtype[float64]]"; expected '
            '"ndarray[tuple[K, Literal[1]], dtype[float64]]"  [arg-type]'
        ],
        61: [
            'Argument 1 to "take_col" has incompatible type "ndarray[tuple[K], dtype[float64]] | '
            'ndarray[tuple[K, Literal[1]], dtype[float64]]"; expected '
            '"ndarray[tuple[K, Literal[1]], dtype[float64]]"  [arg-type]'
        ],
        63: [
            'Argument 1 to "take_col" has incompatible type "ndarray[tuple[K], dtype[float64]] | '
            'ndarray[tuple[K, Literal[1]], dtype[float64]]"; expected '
            '"ndarray[tuple[K, Literal[1]], dtype[float64]]"  [arg-type]'
        ],
        65: [
            'Argument 1 to "take_col" has incompatible type "ndarray[tuple[K], dtype[float64]] | '
            'ndarray[tuple[K, Literal[1]], dtype[float64]]"; expected '
            '"ndarray[tuple[K, Literal[1]], dtype[float64]]"  [arg-type]'
        ],
        70: ["cannot assign value of shape (3,) into scalar target (shape (4, 2))  [numty-broadcast]"],
        71: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[Literal[3]], '
            'dtype[float64]] | float", variable has type "ndarray[tuple[Literal[2]], '
            'dtype[float64]] | float")  [assignment]'
        ],
        81: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[N, N], dtype[float64]] | '
            'ndarray[tuple[Literal[1], Literal[1]], dtype[float64]]", variable has type '
            '"ndarray[tuple[N, P], dtype[float64]]")  [assignment]'
        ],
        83: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[int, int], '
            'dtype[float64]]", variable has type "ndarray[tuple[int], dtype[float64]]")  [assignment]'
        ],
        84: ["linalg.solve inner dimensions (shapes (P, P) vs (N, N)): P and N are different names  [numty-names]"],
        89: [
            'Incompatible return value type (got "ndarray[tuple[?U@89, K], dtype[float64]]", '
            'expected "ndarray[tuple[K], dtype[float64]]")  [return-value]'
        ],
        98: [
            'Incompatible types in assignment (expression has type "ndarray[tuple[int], '
            'dtype[float64]]", variable has type "ndarray[tuple[int, int], dtype[float64]]")  [assignment]'
        ],
        103: [
            'Incompatible return value type (got "ndarray[tuple[Any], dtype[float64]]", '
            'expected "ndarray[tuple[N, N], dtype[float64]]")  [return-value]'
        ],
        107: [
            'Incompatible return value type (got "ndarray[tuple[N, Literal[2]], dtype[float64]]", '
            'expected "ndarray[tuple[Literal[2], N], dtype[float64]]")  [return-value]'
        ],
    }, result.stdout


def test_slice_bounds_past_an_end_or_from_the_end() -> None:
    # `x[1:n+1]` was `(N,)` and `x[k-1:1-k]` had a size below 0: a bound
    # past the end was not clipped, and one of 0 or less was read from the front.
    result = run_mypy(FIXTURES / "slice_bounds_ok.py")
    assert result.returncode == 0, result.stdout
    assert reveals_by_line(result) == {
        line: f'"{_ND}[tuple[{size}], {_F64}]"'
        for line, size in {
            40: "N", 41: "-K+N+1", 42: "N-3", 43: "K",
            **{one: f"?U@{one}" for one in (44, 46, 47, 48, 49, 50)}, 45: "?U@45b",
            56: "N", 57: "N, M", 58: "Literal[3]", 59: "N-2", 60: "?j", 61: "-K+N+1", 62: "?U@62", 63: "?U@63",
            64: "?j+N", 65: "-K+N+1", 66: "M",
        }.items()
    }, result.stdout
    assert _run_fixture("slice_bounds_ok.py") == [
        "(4,) (7,)", "(6,) (6,)", "(5,) (3,)", "(8,) (3,) (6,) (6,) (1,)", "(9,) (3,) (7,) (6,) (1,)",
    ]


def test_slice_bounds_bad() -> None:
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_slice_bounds.py"))
    assert errors == {
        14: [
            "broadcast shapes disagree at trailing axis 0: N vs N-1 (shapes (N,) vs (N-1,))  [numty-broadcast]"
        ],
        19: [
            'Incompatible return value type (got "ndarray[tuple[-K+N+1], dtype[float64]]", expected '
            '"ndarray[tuple[-K+N+2], dtype[float64]]")  [return-value]'
        ],
        24: [
            'Incompatible return value type (got "ndarray[tuple[?U@24, Literal[3]], dtype[float64]]", expected '
            '"ndarray[tuple[N, Literal[3]], dtype[float64]]")  [return-value]'
        ],
        28: [
            'Incompatible return value type (got "ndarray[tuple[K], dtype[float64]]", expected '
            '"ndarray[tuple[K+1], dtype[float64]]")  [return-value]'
        ],
        34: [
            "broadcast shapes disagree at trailing axis 0: N vs N-1 (shapes (N,) vs (N-1,))  [numty-broadcast]"
        ],
    }, errors
    assert _run_fixture("bad_slice_bounds.py") == ["ValueError", "ValueError", "(6,) (0, 3) (3,)"]


def test_changed_index_positions_keep_no_record() -> None:
    # `np.arange(n + 1) % n` starts at the column of `np.arange(n + 1)`,
    # whose record it was given; the parts of `np.unravel_index` and
    # `divmod` got the record of the call inside.
    result = run_mypy(FIXTURES / "index_changed_ok.py")
    assert result.returncode == 0, result.stdout
    assert _run_fixture("index_changed_ok.py") == [
        "(6,) (9,)", "(7,) (4,)", "(6,) (4,) (2,)", "(5,)", "(12,) (10,)",
    ]


def test_index_positions_followed_to_their_use() -> None:
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_index_producers.py"))
    literal = "index positions on 5 used on axis 0 of size 3 (shape (3,))  [numty-axis]"
    named = "index positions on N+1 used on axis 0 of size N (shape (N,))"
    possible = f"{named}: they may run past the axis  [numty-names]"
    assert errors == {
        **{line: [literal] for line in (13, 15, 16, 17, 18, 20, 22, 25, 30, 32, 44, 50, 56)},
        23: [f"{named}  [numty-axis]"],
        **{line: [possible] for line in (36, 38, 39)},
    }, errors
    assert _run_fixture("bad_index_producers.py") == ["IndexError"] * 3


def test_mask_written_in_place_has_another_count() -> None:
    result = run_mypy(FIXTURES / "mask_written_ok.py")
    assert result.returncode == 0, result.stdout
    assert _run_fixture("mask_written_ok.py") == ["(2,) (6,)", "(3,) (3,)"]
    errors = _errors_by_line(run_mypy(FIXTURES / "bad_mask_written.py"))
    assert sorted(errors) == [14, 17], errors
    assert all(len(texts) == 1 and texts[0].endswith("[numty-broadcast]") for texts in errors.values()), errors
    assert _run_fixture("bad_mask_written.py") == ["ValueError"]


def test_counts_of_a_written_mask_in_turn() -> None:
    # The count of each pass was a type of its own: `return x[keep], y[keep]`
    # and `sel = x[keep]` after a write were errors.
    for flags in ((), ("--allow-redefinition",)):
        result = run_mypy(FIXTURES / "mask_written_flow_ok.py", flags=flags)
        assert result.returncode == 0, result.stdout
    assert _run_fixture("mask_written_flow_ok.py") == [
        "[(2,), (2,)] [(2,), (3,), (1,)]", "[(2,), (8, 2), (8,)] (2,)", "[(2,), (2,)]", "(2,) (6,) (6, 3)",
        "[(2,), (2,)] [(3,), (3,)]",
    ]
    errors = _messages_by_line(run_mypy(FIXTURES / "bad_mask_written_loop.py"))
    shapes = "broadcast at trailing axis 0 (shapes"
    assert errors == {
        14: [f"{shapes} (?U@14-1,) vs (?U@14,)): ?U@14-1 and ?U@14 are 1 apart  [numty-names]"],
        15: [f"{shapes} (?U@14,) vs (?U@15,)): ?U@14 and ?U@15 are different names  [numty-names]"],
        16: [f"{shapes} (?U@14,) vs (N,)): ?U@14 and N are different names  [numty-names]"],
    }, errors
    assert _run_fixture("bad_mask_written_loop.py") == ["ValueError"]


def test_index_array_on_an_empty_axis() -> None:
    # An index array of unknown length may be empty, and an empty one is
    # right on an axis of size 0. Three positions and an integer are not.
    result = run_mypy(FIXTURES / "index_empty_axis.py")
    assert reveals_by_line(result) == {
        18: f'"{_ND}[tuple[Literal[2], ?U@14], {_F64}]"',
        19: f'"{_ND}[tuple[K, Literal[3]], {_F64}]"',
        20: f'"{_ND}[tuple[K], {_F64}]"',
    }, result.stdout
    assert _messages_by_line(result) == {
        30: ["an index array indexes axis 0, of size 0 (shape (0, P))  [numty-axis]"],
        39: [
            "an index array indexes axis 0, of size 0 (shape (0, 3))  [numty-axis]",
            "an integer indexes axis 0, of size 0 (shape (0, 3))  [numty-axis]",
        ],
        48: ["indexing arrays could not be broadcast together (shape (0, P))  [numty-broadcast]"],
    }, result.stdout
    assert _run_fixture("index_empty_axis.py") == [
        *["(2, 0) (0,)", "(0,) (0,) (0,)", "(0,)"] * 2, *["IndexError"] * 5,
    ]


def test_dmypy_drops_the_index_positions_of_an_edited_line(tmp_path: Path) -> None:
    # The daemon keeps the plugin's state: the record of `np.arange(5)`
    # must not outlive the line that made it.
    dmypy = Path(sys.executable).parent / "dmypy"
    if not dmypy.exists():
        pytest.skip("dmypy is not installed")
    src = tmp_path / "edited.py"
    made = "np.arange(5)"
    text = (
        "import numpy as np\n"
        "from numty import F64, Index, N, hid\n"
        "\n"
        "def f(b: F64[3], x: F64[N], i: Index['N+1', hid]) -> None:\n"
        f"    idx = {made}\n"
        "    b[idx]\n"
        "    x[i]\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": str(ROOT)}
    base = [str(dmypy), "--status-file", str(tmp_path / "dmypy.json")]
    flags = ["--config-file", str(ROOT / "mypy.ini"), "--cache-dir", str(tmp_path / "cache")]

    def check(source: str) -> str:
        src.write_text(source)
        return subprocess.run(
            [*base, "run", "--", *flags, "edited.py"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
        ).stdout

    overrun = "index positions on 5 used on axis 0 of size 3"
    declared = "edited.py:7: error: index positions on N+1 used on axis 0 of size N"
    try:
        first = check(text)
        assert f"edited.py:6: error: {overrun}" in first and declared in first, first
        edited = check(text.replace(made, "np.array([0, 1, 2, 0, 1])"))
        assert overrun not in edited and declared in edited, edited
        again = check(text)
        assert f"edited.py:6: error: {overrun}" in again and declared in again, again
    finally:
        subprocess.run([*base, "stop"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


SOURCE_READERS = '''\
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def positive(x: F64[N]) -> F64[K]:
    kept = x[x > 0]
    return kept


def wrong(n: int) -> F64[N, N]:
    return np.zeros((n, n + 1))


print(positive(np.array([2.0, -3.0, 4.0])).shape, wrong(2).shape)
'''


@pytest.mark.parametrize("how", ["bom", "latin", "shadow", "command"])
def test_the_source_is_read_as_mypy_reads_it(how: str, tmp_path: Path) -> None:
    """A byte order mark, an encoding cookie, `--shadow-file` and `-c`: the rules that read the source work."""
    path = tmp_path / "case.py"
    args, first = [str(path)], 1
    if how == "bom":
        path.write_bytes(b"\xef\xbb\xbf" + SOURCE_READERS.encode())
    elif how == "latin":
        path.write_bytes(b"# -*- coding: latin-1 -*-  caf\xe9\n" + SOURCE_READERS.encode())
        first = 2
    elif how == "shadow":
        path.write_text("import numty\n")
        (tmp_path / "edited.py").write_text(SOURCE_READERS)
        args = ["--shadow-file", str(path), str(tmp_path / "edited.py"), str(path)]
    else:
        args = ["-c", SOURCE_READERS]
    done = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), *args],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
    )
    errors = [line for line in done.stdout.splitlines() if ": error:" in line]
    assert len(errors) == 1 and f":{16 + first}: error:" in errors[0], done.stdout + done.stderr
    assert "[numty-shape]" in errors[0], done.stdout
    if how in ("bom", "latin"):
        ran = subprocess.run(
            [sys.executable, str(path)], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=60,
        )
        assert ran.stdout == "(2,) (2, 3)\n", ran.stderr


TWO_PASSES = '''\
from typing import TypeVar

import numpy as np

from numty import F64, Bool

N = TypeVar("N", bound=int)


def gaps(x: F64[N], masks: list[Bool[N]]) -> None:
    last = None
    for mask in masks:
        kept = x[np.asarray(mask)]
        if last is not None:
            reveal_type(last + kept)
            reveal_type(kept + kept)
        last = kept


def wrong(n: int) -> F64[N, N]:
    return np.zeros((n, n + 1))
'''


@pytest.mark.parametrize("how", ["-c ", "-c", "--command=", "--comm="])
def test_the_program_of_each_command_flag_is_read(how: str, tmp_path: Path) -> None:
    """Two passes of a loop select two numbers of items, however the program is given to mypy."""
    args = ["-c", TWO_PASSES] if how == "-c " else [how + TWO_PASSES]
    done = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), *args],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
    )
    sizes = [line.split("ndarray[tuple[")[1].split("]")[0] for line in done.stdout.splitlines() if "Revealed" in line]
    assert len(sizes) == 2 and sizes[0] == "?U@15", done.stdout + done.stderr
    assert sizes[1] != sizes[0], done.stdout
    errors = [line for line in done.stdout.splitlines() if ": error:" in line]
    assert how == "--comm=" or (len(errors) == 1 and ":21: error:" in errors[0]), done.stdout


def test_shapes_hold_no_any() -> None:
    """The fallback of a shape is no Any that the author wrote: the strict flags leave valid operators alone."""
    result = run_mypy(FIXTURES / "strict_any.py", flags=("--disallow-any-expr", "--disallow-any-explicit"))
    errors = [line.split(":", 2)[1:] for line in result.stdout.splitlines() if ": error:" in line]
    assert [int(line) for line, _ in errors] == [23, 23], result.stdout
    assert "matmul inner dimensions" in errors[0][1] and 'Expression has type "Any"' in errors[1][1], result.stdout


@pytest.mark.parametrize("flag", ["disallow_any_explicit", "disallow_any_expr"])
def test_strict_flag_of_another_module(flag: str, tmp_path: Path) -> None:
    """mypy still sees an Any in the arrays, so a call numty does not solve has no claim, with a warm cache too."""
    name = "strict_neighbour.py"
    (tmp_path / "core.py").write_text("SIZE = 1\n")
    shutil.copy(FIXTURES / name, tmp_path / name)
    config = tmp_path / "mypy.ini"
    plain = "[mypy]\nplugins = numty_plugin\n"
    runs = [plain, f"{plain}[mypy-core]\n{flag} = True\n"]
    runs += [f"{plain}{flag} = True\n"] if flag == "disallow_any_explicit" else []
    for text in runs:
        config.write_text(text)
        done = subprocess.run(
            [sys.executable, "-m", "mypy", "--config-file", str(config), "--cache-dir", str(tmp_path / flag),
             name, "core.py"],
            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
        )
        errors = [line.split(":", 3)[1::2] for line in done.stdout.splitlines() if ": error:" in line]
        assert [int(line) for line, _ in errors] == [29, 29], done.stdout
        assert errors[0][1].startswith(" matmul inner dimensions"), done.stdout
