"""JAX support: `jax.numpy` code checked by the solvers written for NumPy.

Three kinds of test:

- fixtures under tests/jax_fixtures, with each revealed type and each
  error pinned by line;
- the differential oracle (tests/jax_differential.py): generated
  `jax.numpy` expressions, and a fixed list of calls only JAX has,
  type-checked by numty and evaluated by JAX. The two must agree;
- the runtime side of `numty.jax`.

JAX is optional: without it every test here is skipped. CI installs it
for this file (`uv run --with jax pytest tests/test_jax.py`).

A longer hunt:

    NUMTY_JAX_SEEDS=1-20 NUMTY_JAX_COUNT=400 uv run --with jax pytest tests/test_jax.py
    PYTHONPATH=. uv run --with jax python -m tests.jax_differential --seeds 1-20 --count 400
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("jax")

from tests import jax_differential as jd  # noqa: E402
from tests._mypy_cache import ensure_seeded_dir, get_seed_cache, run_sharded_batch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "jax_fixtures"
_JAX_BATCH: dict[str, tuple[int, str]] = {}
_JAX_BATCH_READY = False


def _jax_seed(*, x64: bool = False) -> Path:
    key = "jax-x64" if x64 else "jax-f32"
    env_extra = {"JAX_ENABLE_X64": "1"} if x64 else {"JAX_ENABLE_X64": ""}
    return get_seed_cache(
        key,
        imports=(
            "import numpy as np",
            "import jax",
            "import jax.numpy as jnp",
            "from numty.jax import F32",
        ),
        env_extra=env_extra,
    )


def _ensure_jax_batch() -> None:
    global _JAX_BATCH_READY
    if _JAX_BATCH_READY:
        return
    _JAX_BATCH_READY = True
    files = sorted(p for p in FIXTURES.glob("*.py") if not p.name.startswith("_tmp_"))
    if files:
        _JAX_BATCH.update(
            run_sharded_batch(
                "jax-fixtures-f32",
                files,
                seed=_jax_seed(x64=False),
                env_extra={"JAX_ENABLE_X64": ""},
                cwd=ROOT,
            )
        )


_NBIT = "numpy._typing._nbit_base."
A = "numty.jax.Array"
ND = "numpy.ndarray"
F32 = f"numpy.dtype[numpy.floating[{_NBIT}_32Bit]]"
F64 = "numpy.dtype[numpy.float64]"
I32 = f"numpy.dtype[numpy.signedinteger[{_NBIT}_32Bit]]"
I64 = f"numpy.dtype[numpy.signedinteger[{_NBIT}_64Bit]]"
BOOL = "numpy.dtype[numpy.bool[bool]]"


def _shape(*dims: object) -> str:
    if not dims:
        return "tuple[()]"
    return "tuple[" + ", ".join(f"Literal[{d}]" if isinstance(d, int) else str(d) for d in dims) + "]"


def _arr(dtype: str, *dims: object) -> str:
    return f'"{A}[{_shape(*dims)}, {dtype}]"'


def _mypy(
    path: Path, cache: Path, *, x64: bool = False, use_batch: bool = True
) -> "subprocess.CompletedProcess[str]":
    if use_batch and not x64 and path.parent == FIXTURES and path.suffix == ".py":
        _ensure_jax_batch()
        hit = _JAX_BATCH.get(path.name)
        if hit is not None:
            return subprocess.CompletedProcess(args=[], returncode=hit[0], stdout=hit[1], stderr="")
    ensure_seeded_dir(cache, _jax_seed(x64=x64))
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("JAX_ENABLE_X64", None)
    if x64:
        env["JAX_ENABLE_X64"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(cache), str(path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )


def _reveals(result: "subprocess.CompletedProcess[str]") -> dict[int, str]:
    out: dict[int, str] = {}
    for text in result.stdout.splitlines():
        if "Revealed type is" in text:
            out[int(text.split(":")[1])] = text.split("Revealed type is", 1)[1].strip()
    return out


def _errors(result: "subprocess.CompletedProcess[str]") -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for text in result.stdout.splitlines():
        if ": error:" in text:
            out.setdefault(int(text.split(":")[1]), []).append(text.split(": error: ", 1)[1])
    return out


def test_jax_numpy_calls(tmp_path: Path) -> None:
    # float32 and int32 are JAX's defaults, a reduction over every axis
    # is an array of no axes (JAX has no scalar types), and what numty
    # solves is a `numty.jax.Array`, which is a `jax.Array`.
    result = _mypy(FIXTURES / "arrays.py", tmp_path)
    assert _reveals(result) == {
        10: _arr(F32, 2, 3),
        11: _arr(I32, 6),
        12: _arr(F32, 2, 4),
        13: _arr(F32, 2, 3),
        14: _arr(F32, 6),
        15: _arr(F32, 3, 2),
        16: _arr(F32, 3),
        17: _arr(F32),
        18: _arr(I32, 2, 3),
        19: _arr(F32, 6),
        20: _arr(F32, 3),
        21: _arr(F32, 2, 2),
        22: '"tuple[Literal[2]?, Literal[3]?]"',
        23: _arr(F32, 2, 3),
        24: _arr(F32, 2, 3),
        25: _arr(F32, 4, 3),
        26: _arr(F32, 2, 2, 3),
        27: _arr(I32, 2, 3),
        28: _arr(F32, 2, 3),
        29: _arr(BOOL, 2, 3),
        30: _arr(F32, 2, 3),
        31: _arr(F32, 2, 3),
        32: _arr(F32, 2),
        33: _arr(F32, 2, 4),
        34: _arr(F32, 2),
        35: _arr(F32, 3, 3),
        36: _arr(F32, 5, 2),
        37: _arr(F32, 2, 3),
        38: _arr(F32, 2, 4),
        39: _arr(F32, 2, 2),
        40: _arr(F32, 2, 3),
        # float64 is asked for and float32 is made: 64-bit types are off.
        41: _arr(F32, 2, 3),
        42: '"Literal[2]?"',
        # An index past the end is clamped by JAX, not refused.
        43: _arr(F32),
        44: _arr(F32, "?U@44"),
        # `-> jax.Array`: an array of which nothing is known.
        51: f'"{A}[Any, Any]"',
    }, result.stdout
    assert _errors(result) == {
        53: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
        54: ["broadcast shapes disagree at trailing axis 0: 3 vs 4 (shapes (2, 3) vs (4,))  [numty-broadcast]"],
        55: ["reshape changes total size: 6 -> 8 (shapes (2, 3) vs (4, 2))  [numty-shape]"],
        56: ["concatenate dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (3, 4))  [numty-shape]"],
        57: ["sum axis 2 is out of range for 2 dimensions (shape (2, 3))  [numty-axis]"],
        58: ["JAX does not take a list as an index: write a tuple or an array (x[jnp.array([0, 2])])  [numty-shape]"],
        59: ["linalg.solve inner dimensions disagree: 3 vs 4 (shapes (3, 3) vs (4,))  [numty-shape]"],
        60: ["linalg.inv requires a square (..., N, N) array, got shape (2, 3)  [numty-shape]"],
        61: ["einsum label 'j' has conflicting sizes: 3 vs 2 (shapes (2, 3) vs (2, 3))  [numty-shape]"],
    }, result.stdout


def test_annotated_functions_and_jit(tmp_path: Path) -> None:
    # The heads of numty.jax bind sizes at a call as numty's do, and a
    # call of a function under `jax.jit` is checked as a call of the
    # function: without that it takes anything and returns `Any`.
    result = _mypy(FIXTURES / "functions.py", tmp_path)
    assert _reveals(result) == {
        19: _arr(F32, "batch", "classes"),
        # `y[:, None]` is (batch, 1), and so is what take_along_axis picks with it.
        21: _arr(F32, "batch", 1),
        38: _arr(F32, 3, 4),
        39: _arr(F32, 4, 3),
        47: _arr(F32, 8, 3),
        48: _arr(F32),
        49: _arr("numpy.dtype[numpy.floating[Any]]", 2, 5, 4),
        50: _arr(BOOL, 8, 4),
        # `jax.Array` in an annotation goes where a head is declared.
        66: f'"{A}[Any, Any]"',
        67: _arr(BOOL, "Any", "Any"),
    }, result.stdout
    errors = _errors(result)
    assert sorted(errors) == [26, 52, 53, 54, 55], result.stdout
    assert errors[26] == [
        'Incompatible return value type (got "Array[tuple[features], dtype[floating[_32Bit]]]", '
        'expected "Array[tuple[batch], dtype[floating[_32Bit]]]")  [return-value]'
    ]
    assert errors[52] == [
        "call-site shape conflict for 'features': 4 (argument 'w', axis 0) vs 5 (argument 'x', axis 1)  "
        "[numty-callsite]"
    ]
    assert errors[53] == [
        "call-site shape conflict for 'features': 8 (argument 'w', axis 0) vs 3 (argument 'x', axis 1)  "
        "[numty-callsite]",
        "call-site shape conflict for 'classes': 4 (argument 'w', axis 1) vs 3 (argument 'b', axis 0)  "
        "[numty-callsite]",
    ]
    assert errors[54] == [
        "call-site shape conflict for 'batch': 8 (argument 'x', axis 0) vs 7 (argument 'y', axis 0)  [numty-callsite]"
    ]
    assert len(errors[55]) == 1 and errors[55][0].startswith('Argument 4 to "loss" has incompatible type'), (
        result.stdout
    )
    assert errors[55][0].endswith("[arg-type]"), result.stdout


def test_functions_under_vmap_scan_and_a_decorated_jit(tmp_path: Path) -> None:
    # `jax.vmap(f)` and the step of `jax.lax.scan` see one row of a stack,
    # and JAX's stubs write one type for both. `jit` over another
    # decorator jits what that one returns.
    unknown = f"{A}[Any, Any]"
    result = _mypy(FIXTURES / "transforms.py", tmp_path)
    assert _reveals(result) == {
        76: f'"{unknown}"',
        77: f'"tuple[{unknown}, {unknown}]"',
        78: f'"{unknown}"',
        79: f'"{unknown}"',
        80: '"Any"',
        81: f'"tuple[{A}[{_shape(6)}, {F32}], float]"',
        82: _arr(F32, 6),
        87: _arr(F32, 3),
        88: f'"{unknown}"',
        89: f'"tuple[{A}[{_shape(3)}, {F32}], {unknown}]"',
        90: f'"tuple[{A}[tuple[Any], {F32}], Any]"',
        # Only the `R` has a parameter left that says what it is.
        113: f'"tuple[Any, {A}[{_shape(5, 3)}, {F32}]]"',
        114: _arr(F32, 5, 3),
    }, result.stdout
    errors = _errors(result)
    assert sorted(errors) == [83, 84, 91, 115], result.stdout
    assert errors[83] == [
        "call-site shape conflict for 'N': 6 (argument 'a', axis 0) vs 5 (argument 'b', axis 0)  [numty-callsite]"
    ]
    assert errors[84] == ['Too many arguments for "total"  [call-arg]']
    assert errors[115] == ['Too many arguments for "first"  [call-arg]']
    # The carry of a scan has one shape.
    assert errors[91][0].startswith('Argument 1 to "scan" has incompatible type'), result.stdout


def test_jax_functions_as_values(tmp_path: Path) -> None:
    # A function of JAX that is a value keeps the return type of the stubs, the plain class.
    result = _mypy(FIXTURES / "as_values.py", tmp_path)
    assert _reveals(result) == {19: f'"{A}[Any, Any]"'}, result.stdout
    errors = _errors(result)
    assert sorted(errors) == [33], result.stdout
    assert errors[33][0].startswith('Argument 1 to "same" has incompatible type'), result.stdout


def test_a_decorated_jit_read_from_the_cache(tmp_path: Path) -> None:
    (tmp_path / "lib.py").write_text((FIXTURES / "transforms.py").read_text().partition("x = jnp.ones")[0])
    caller = tmp_path / "caller.py"
    lines = [
        "import jax.numpy as jnp",
        "from lib import double, norms, slope",
        "norms(jnp.ones((5, 3)))[4]",
        "slope(jnp.ones(3))[2]",
        "reveal_type(double(jnp.ones(3)))",
    ]
    for extra in ([], ["reveal_type(norms(jnp.ones((5, 3))))"]):
        caller.write_text("\n".join([*lines, *extra]) + "\n")
        result = subprocess.run(
            [sys.executable, "-m", "mypy", "--config-file", str(ROOT / "mypy.ini"), "--cache-dir", "cache",
             "caller.py"],
            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=600,
        )
        assert _errors(result) == {}, result.stdout
        reveals = _reveals(result)
        assert reveals[5] == f'"tuple[{A}[{_shape(3)}, {F32}], float]"', result.stdout
    assert reveals[6] == f'"{A}[Any, Any]"', result.stdout


def test_numpy_and_jax_in_one_file(tmp_path: Path) -> None:
    # Each call is answered by its own library's rules: float64 and a
    # numpy scalar for NumPy, float32 and an array of no axes for JAX.
    result = _mypy(FIXTURES / "mixed.py", tmp_path)
    reveals = _reveals(result)
    assert reveals.pop(21).startswith(f'"{ND}['), result.stdout  # np.asarray(jax array): numpy's stubs
    assert reveals == {
        10: f'"{ND}[{_shape(2, 3)}, {F64}]"',
        11: _arr(F32, 2, 3),
        12: f'"{ND}[{_shape(4)}, {I64}]"',
        13: _arr(I32, 4),
        14: '"numpy.float64"',
        15: _arr(F32),
        16: f'"{ND}[{_shape(3)}, {F64}]"',
        17: _arr(F32, 3),
        18: f'"{ND}[{_shape(2, 5)}, {F64}]"',
        19: _arr(F32, 2, 5),
        20: _arr(F32, 2, 3),
        32: f'"{ND}[{_shape(2)}, {F64}]"',
        33: _arr(F32, 2),
    }, result.stdout
    assert _errors(result) == {
        34: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
        35: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
    }, result.stdout


_DOCUMENTED = {
    "doc_model.py": (("README.md", "docs/index.md"), [
        "19: error: call-site shape conflict for 'features': 10 (argument 'w', axis 0) vs 784 (argument "
        "'x', axis 1)  [numty-callsite]",
        "19: error: call-site shape conflict for 'classes': 784 (argument 'w', axis 1) vs 10 (argument "
        "'b', axis 1)  [numty-callsite]",
        "20: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 32 "
        "(shapes (32, 10) vs (32,))  [numty-broadcast]",
    ]),
    "doc_train.py": (("docs/guide/jax.md",), [
        "10: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]",
        "14: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 64 "
        "(shapes (64, 10) vs (64,))  [numty-broadcast]",
    ]),
    "doc_predict.py": (("docs/guide/jax.md",), [
        "23: error: call-site shape conflict for 'classes': 10 (argument 'w', axis 1) vs 12 (argument "
        "'b', axis 1)  [numty-callsite]",
        "24: error: call-site shape conflict for 'batch': 32 (argument 'probs', axis 0) vs 16 (argument "
        "'labels', axis 0)  [numty-callsite]",
    ]),
    "doc_first.py": (("docs/get-started.md",), [
        "5: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]",
    ]),
}


def test_documented_examples(tmp_path: Path) -> None:
    """The JAX examples of the README and the docs: the code and the messages, as printed there."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("JAX_ENABLE_X64", None)
    paths = [str(FIXTURES / name) for name in (*_DOCUMENTED, "doc_rules.py")]
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(tmp_path / "cache"), *paths],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    lines: dict[str, list[str]] = {}
    for text in result.stdout.splitlines():
        if ".py:" in text:
            path, rest = text.split(".py:", 1)
            lines.setdefault(Path(path).name + ".py", []).append(rest)
    for name, (pages, expected) in _DOCUMENTED.items():
        assert lines.get(name) == expected, (name, result.stdout)
        source = (FIXTURES / name).read_text()
        for page in pages:
            text = (ROOT / page).read_text()
            assert source in text, f"{page} no longer shows {name}"
            for message in expected:
                assert message.split(": ", 1)[1] in text, (page, message)

    # doc_rules.py: the table "JAX's rules, not NumPy's" of docs/guide/jax.md.
    rules = lines["doc_rules.py"]
    reveal = {int(r.split(":")[0]): r.split("Revealed type is ", 1)[1] for r in rules if "Revealed type" in r}
    errors = {int(r.split(":")[0]): r.split("error: ", 1)[1] for r in rules if "error: " in r}
    assert reveal == {
        5: _arr(F32, 2, 3), 6: _arr(F32, 3, 2), 7: _arr(F32), 8: _arr(I32, 6),
        9: _arr(F32, 2, 3), 10: _arr(I32, 3),
        11: f'"{A}[{_shape(3)}, numpy.dtype[numpy.floating[{_NBIT}_16Bit]]]"',
        12: _arr(F32),
        16: f'"{ND}[{_shape(2, 3)}, {F64}]"', 17: '"numpy.float64"',
        18: f'"{ND}[{_shape(3)}, {I64}]"', 19: f'"{ND}[{_shape(3)}, {F64}]"',
    }, result.stdout
    assert errors == {
        13: "JAX does not take a list as an index: write a tuple or an array (x[jnp.array([0, 2])])  [numty-shape]",
        20: "index 7 is out of range for axis 1 with size 3 (shape (2, 3))  [numty-axis]",
    }, result.stdout


def test_arguments_jax_has_and_numpy_does_not(tmp_path: Path) -> None:
    # A keyword NumPy lacks (`preferred_element_type`, `promote_integers`,
    # `total_repeat_length`, the `dtype` of argsort), and the answers
    # where JAX's rule is another than NumPy's.
    fixture = FIXTURES / "arguments.py"
    result = _mypy(fixture, tmp_path)
    u8 = f"numpy.dtype[numpy.unsignedinteger[{_NBIT}_8Bit]]"
    u32 = f"numpy.dtype[numpy.unsignedinteger[{_NBIT}_32Bit]]"
    i16 = f"numpy.dtype[numpy.signedinteger[{_NBIT}_16Bit]]"
    pieces = f'"list[{_arr(F32, 1)[1:-1]}]"'
    assert _reveals(result) == {
        11: _arr(F32, 4, 4),
        12: _arr(F32, 4, 4),
        13: _arr(u8),
        14: _arr(u8, 3),
        15: _arr(i16, 4, 3),
        16: _arr(u32),
        18: _arr(F32, 5, 3),
        19: _arr(F32, 9),
        21: _arr(I32, 4),
        22: _arr(I32, 2),
        24: _arr(I32, 4, 3),
        25: _arr(u32, 4, 3),
        26: _arr(F32, 4, 3),
        27: _arr(F32, 4),
        28: _arr(F32, 4, 3),
        30: pieces,
    }, result.stdout
    assert _errors(result) == {
        32: ["vsplit cannot divide axis 0 of size 3 into 2 equal sections (shape (3,))  [numty-shape]"],
        33: ["vsplit needs at least 1 dimension, got shape ()  [numty-shape]"],
        34: ["matmul inner dimensions disagree: 3 vs 4  [numty-shape]"],
        35: ["sum axis 2 is out of range for 2 dimensions (shape (4, 3))  [numty-axis]"],
        36: ["repeat axis 2 is out of range for 2 dimensions (shape (4, 3))  [numty-axis]"],
    }, result.stdout
    # In x64 mode an int32 still gives float32 here, and a sum widens to 64 bits.
    wide = _reveals(_mypy(fixture, tmp_path, x64=True))
    assert wide[24] == _arr(I64, 4, 3), wide
    assert wide[26] == _arr(F32, 4, 3), wide
    assert wide[27] == _arr(F32, 4), wide


def test_sizes_and_dtypes_read_from_another_array(tmp_path: Path) -> None:
    # `total_repeat_length=2 * n` is the size it says, but for an axis of
    # size 0, which JAX returns as it is; `x.dtype` is the dtype of `x`.
    import jax.numpy as jnp

    result = _mypy(FIXTURES / "named_sizes.py", tmp_path)
    f16 = f"numpy.dtype[numpy.floating[{_NBIT}_16Bit]]"

    def named(shape: str, dtype: str = F32) -> str:
        return f'"{A}[tuple[{shape}], {dtype}]"'

    assert _reveals(result) == {
        15: named("2*N, M"),
        16: named("N, M+1"),
        17: named("M*N//2"),
        18: named("?U@18, M"),
        24: named("N, N", f16),
        25: named("N, M", f16),
        26: named("N, M"),
        31: _arr(F32, 0, 3),
        32: _arr(F32, 0, 5),
        33: _arr(F32, 0),
        34: _arr(F32, 3, 4),
    }, result.stdout
    assert _errors(result) == {
        19: ["reshape changes total size: 2*M*N -> M*N (shapes (2*N, M) vs (N, M))  [numty-shape]"],
    }, result.stdout
    none, x, h = jnp.zeros((0, 3)), jnp.ones((4, 3)), jnp.ones((4, 3), dtype=jnp.float16)
    assert jnp.repeat(none, 2, axis=0, total_repeat_length=5).shape == (0, 3)
    assert jnp.repeat(none, 2, axis=1, total_repeat_length=5).shape == (0, 5)
    assert none.repeat(2, total_repeat_length=5).shape == (0,)
    assert jnp.repeat(x, 2, axis=0, total_repeat_length=8).shape == (8, 3)
    assert jnp.tensordot(h, h.T, 1, preferred_element_type=h.dtype).dtype == jnp.float16


def test_arrays_of_two_dtypes_in_one_dict(tmp_path: Path) -> None:
    """An item of a dict of a float32 and a uint8 array is an array of an unknown dtype."""
    path = tmp_path / "batch.py"
    path.write_text(
        "import jax.numpy as jnp\n"
        "batch = {'x': jnp.zeros((8, 28)), 'mask': jnp.ones((8, 28), dtype=jnp.uint8)}\n"
        "print(batch['x'].sum())\n"
        "reveal_type(batch['x'])\n"
        "batch['x'] @ jnp.zeros((27, 2))\n"
    )
    result = _mypy(path, tmp_path / "cache")
    assert _reveals(result) == {4: _arr("Any", 8, 28)}, result.stdout
    assert set(_errors(result)) == {5}, result.stdout


def test_x64_mode(tmp_path: Path) -> None:
    # JAX_ENABLE_X64 is the variable JAX reads. Set for the mypy run, the
    # defaults are float64 and int64 and a 64-bit type stays one.
    result = _mypy(FIXTURES / "mixed.py", tmp_path, x64=True)
    reveals = _reveals(result)
    assert reveals[11] == _arr(F64, 2, 3), result.stdout
    assert reveals[13] == _arr(I64, 4), result.stdout
    assert reveals[15] == _arr(F64), result.stdout
    assert reveals[17] == _arr(F64, 3), result.stdout
    assert reveals[10] == f'"{ND}[{_shape(2, 3)}, {F64}]"', result.stdout


def test_x64_is_part_of_the_cache_key(tmp_path: Path) -> None:
    # One cache directory, the mode switched between runs: the second run
    # must not serve the first one's float32.
    fixture = FIXTURES / "mixed.py"
    assert _reveals(_mypy(fixture, tmp_path, use_batch=False))[11] == _arr(F32, 2, 3)
    assert _reveals(_mypy(fixture, tmp_path, x64=True, use_batch=False))[11] == _arr(F64, 2, 3)
    assert _reveals(_mypy(fixture, tmp_path, use_batch=False))[11] == _arr(F32, 2, 3)


@pytest.mark.parametrize("name", ["arrays.py", "functions.py", "mixed.py"])
def test_warm_cache_matches_cold(name: str, tmp_path: Path) -> None:
    # `numty.jax.Array` is in the types of a file that never imports
    # numty.jax; the plugin adds the dependency so the cache can load it.
    cold = _mypy(FIXTURES / name, tmp_path, use_batch=False)
    warm = _mypy(FIXTURES / name, tmp_path, use_batch=False)
    assert "INTERNAL ERROR" not in cold.stdout + cold.stderr + warm.stdout + warm.stderr
    assert warm.stdout == cold.stdout


@pytest.mark.parametrize("workers", ["0", "2"])
def test_a_caller_that_imports_no_jax(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call reads the arrays of a callee from the cache, or from another process (`mypy -n`)."""
    (tmp_path / "lib.py").write_text('''\
import jax.numpy as jnp

from numty.jax import F32


def lin(x: F32["b i"], w: F32["i o"]) -> F32["b o"]:
    return x @ w


def data() -> tuple[F32[3, 4], F32[5, 7]]:
    return jnp.zeros((3, 4)), jnp.zeros((5, 7))
''')
    use = tmp_path / "use.py"
    use.write_text('''\
from lib import *

x, w = data()
reveal_type(len(x))
try:
    lin(x, w)
except TypeError:
    print("raises")
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    cold = _mypy(use, tmp_path / "cache")
    use.write_text(use.read_text() + "# edit\n")
    warm = _mypy(use, tmp_path / "cache")
    assert "call-site shape conflict for 'i': 4 (argument 'x', axis 1) vs 5 (argument 'w', axis 0)" in cold.stdout
    assert 'Revealed type is "Literal[3]?"' in cold.stdout, cold.stdout
    assert warm.stdout == cold.stdout
    run = subprocess.run(
        [sys.executable, "-c", "reveal_type = print; exec(open('use.py').read())"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
    )
    assert run.stdout.split()[-1:] == ["raises"], run.stdout + run.stderr


@pytest.mark.parametrize("workers", ["0", "2"])
def test_jax_array_annotation_in_a_worker(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`jax.Array` is read as numty's class in a process that did not parse the file."""
    path = tmp_path / "plain.py"
    path.write_text('''\
import jax

from numty.jax import F32


def norm(x: F32["b k"]) -> F32["b k"]:
    return x


def f(x: jax.Array) -> None:
    norm(x)
    reveal_type(x)
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    result = _mypy(path, tmp_path / "cache")
    assert "error" not in result.stdout and "numty.jax.Array[Any, Any]" in result.stdout, result.stdout


def _seeds() -> list[int]:
    spec = os.environ.get("NUMTY_JAX_SEEDS", "1-2")
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


COUNT = int(os.environ.get("NUMTY_JAX_COUNT", "300"))


@pytest.mark.parametrize("seed", _seeds())
def test_numty_agrees_with_jax(seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NUMTY_DIFF_SEED_CACHE", str(_jax_seed(x64=False)))
    cases = jd.jax_cases(seed, COUNT)
    report = jd.check(cases, tmp_path)
    assert not report.findings, (
        f"{len(report.findings)} disagreement(s) with JAX (seed {seed}):\n"
        + "\n".join(str(f) for f in report.findings)
    )
    # The oracle must be looking at real answers: if reveals stopped
    # parsing, or the plugin stopped solving, everything would "agree".
    assert report.counts["agree"] >= len(cases) // 3, dict(report.counts)
    assert report.counts["error, both"] >= len(cases) // 20, dict(report.counts)


def test_calls_only_jax_has(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # jax.nn, jax.random, the jitted functions of jnp.linalg, and the
    # calls JAX takes otherwise than NumPy.
    monkeypatch.setenv("NUMTY_DIFF_SEED_CACHE", str(_jax_seed(x64=False)))
    cases = jd.library_cases()
    report = jd.check(cases, tmp_path)
    assert not report.findings, "\n".join(str(f) for f in report.findings)
    assert report.counts["agree"] >= len(cases) // 3, dict(report.counts)
    assert report.counts["agree: nn"] >= 100, dict(report.counts)
    assert report.counts["agree: random"] >= 60, dict(report.counts)


@pytest.mark.parametrize(
    "args",
    [["--library"], ["--seeds", "1", "--count", str(COUNT)]],
    ids=["library", "seeds"],
)
def test_numty_agrees_with_jax_in_x64_mode(args: list[str], tmp_path: Path) -> None:
    # JAX reads JAX_ENABLE_X64 when it is imported, so this mode runs in
    # a process of its own.
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "JAX_ENABLE_X64": "1",
        "NUMTY_DIFF_SEED_CACHE": str(_jax_seed(x64=True)),
    }
    result = subprocess.run(
        [sys.executable, "-m", "tests.jax_differential", *args, "--workdir", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert " 0 findings" in result.stdout, result.stdout[-2000:]


def test_generated_text_is_jax() -> None:
    assert jd.to_jax("np.zeros((2, 3)).sum(axis=0)") == "jnp.zeros((2, 3)).sum(axis=0)"
    # NumPy-only: a random generator, an `out=` argument, an in-place sort.
    assert jd.to_jax("np.random.rand(3)") is None
    assert jd.to_jax("np.add(a, b, out=c)") is None
    assert jd.to_jax("np.ones(3).sort()") is None


def test_runtime_heads_match_jax_arrays() -> None:
    import jax.numpy as jnp
    import numpy as np

    import numty.jax as nj

    x = jnp.zeros((2, 3))
    assert isinstance(x, nj.Array)
    assert isinstance(x, nj.F32) and not isinstance(x, nj.I32)
    assert isinstance(x, nj.Floating) and not isinstance(x, nj.Integer)
    assert isinstance(jnp.arange(3), nj.I32) and isinstance(jnp.arange(3), nj.Integer)
    assert isinstance(x > 0, nj.Bool)
    assert isinstance(x, nj.Arr)
    # A numpy array is not a JAX array.
    assert not isinstance(np.zeros((2, 3), dtype=np.float32), nj.F32)
    assert not isinstance(np.zeros(3), nj.Array)
    # Subscripts are annotations: they do not build anything.
    assert nj.F32.__class_getitem__("batch features") is nj.F32
    assert nj.Array[tuple[int], np.dtype[np.float32]] is nj.Array
    with pytest.raises(TypeError, match="annotation, not a constructor"):
        nj.F32(3)
    with pytest.raises(TypeError, match="not a constructor"):
        nj.Array()
    assert nj.batch is __import__("numty").batch


def test_import_numty_does_not_import_jax() -> None:
    code = "import sys, numty, numty_plugin; assert 'jax' not in sys.modules, 'jax imported'"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_allowlists_name_real_functions() -> None:
    # Every name numty answers for must exist in JAX and have a NumPy
    # hook: a typo here would be a function silently left unsolved.
    import jax
    import jax.numpy as jnp
    import numpy as np

    from numty_plugin import _jax

    import numty_plugin

    for name in _jax.JAX_FUNCTIONS | _jax.JAX_UFUNC_FUNCTIONS:
        assert hasattr(np, name), name
    hooked: dict[str, set[str]] = {}
    for fullname in numty_plugin._NUMPY_FUNCTION_HOOKS:
        module, _, short = fullname.rpartition(".")
        hooked.setdefault(short, set()).add(module)
    assert not sorted(name for name in _jax.JAX_FUNCTIONS if name not in hooked)
    for names, prefix in ((_jax.JAX_LINALG, "numpy.linalg"), (_jax.JAX_FFT, "numpy.fft")):
        assert not sorted(n for n in names if not any(m.startswith(prefix) for m in hooked.get(n, ())))
    missing = sorted(name for name in _jax.JAX_FUNCTIONS if not hasattr(jnp, name))
    assert not missing, missing
    assert not [name for name in _jax.JAX_LINALG if not hasattr(jnp.linalg, name)]
    assert not [name for name in _jax.JAX_FFT if not hasattr(jnp.fft, name)]
    assert not [name for name in _jax.JAX_NN if not hasattr(jax.nn, name)]
    assert not [name for name in _jax.JAX_RANDOM if not hasattr(jax.random, name)]
    array = jnp.zeros((1,))
    assert not [name for name in _jax.JAX_METHODS if not (hasattr(np.ndarray, name) and hasattr(array, name))]


def test_positions_past_the_end(tmp_path: Path) -> None:
    # `take` fills by default and an index array is clamped. JAX raises
    # only for a position on an axis of size 0.
    path = tmp_path / "past.py"
    source = (
        "import jax.numpy as jnp\n"
        "a = jnp.ones((4, 3))\n"
        "reveal_type(jnp.take(a, 99, axis=1))\n"
        "reveal_type(a.take(99, axis=0))\n"
        "reveal_type(jnp.take(a, 99))\n"
        "jnp.take(jnp.ones((0, 3)), 0, axis=0)\n"
        "a[jnp.arange(5)]\n"
    )
    path.write_text(source)
    result = _mypy(path, tmp_path)
    assert _reveals(result) == {3: _arr(F32, 4), 4: _arr(F32, 3), 5: _arr(F32)}, result.stdout
    assert _errors(result) == {
        6: ["take index 0 is out of bounds for axis 0 of size 0 (shape (0, 3))  [numty-axis]"],
        7: ["index positions on 5 used on axis 0 of size 4 (shape (4, 3)): they may run past the axis  [numty-names]"],
    }, result.stdout
    import jax.numpy as jnp

    a = jnp.ones((4, 3))
    assert jnp.take(a, 99, axis=1).shape == (4,) and a.take(99, axis=0).shape == (3,) and jnp.take(a, 99).shape == ()
    assert a[jnp.arange(5)].shape == (5, 3)
    with pytest.raises(IndexError):
        jnp.take(jnp.ones((0, 3)), 0, axis=0)


def test_python_numbers_by_value(tmp_path: Path) -> None:
    # `numty-value`: JAX wraps an int that fits its default integer and
    # refuses one past it, int32 in the 32-bit mode and int64 in x64.
    # `bool ** 2` is JAX's default integer by the operator's rule.
    path = FIXTURES / "values.py"
    result = _mypy(path, tmp_path)
    wide = "raises OverflowError: the Python int 1099511627776 does not fit the type JAX casts it to  [numty-value]"
    negative = "`**` raises TypeError: integers to negative integer powers are not allowed  [numty-value]"
    assert _errors(result) == {14: ["`+` " + wide], 18: [negative], 22: ["add " + wide]}, result.stdout
    assert _reveals(result) == {26: _arr(I32, 3), 27: _arr(I32, 3)}, result.stdout
    x64 = _mypy(path, tmp_path / "x64", x64=True)
    assert _errors(x64) == {18: [negative]}, x64.stdout
    env = {key: value for key, value in os.environ.items() if key != "JAX_ENABLE_X64"}
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip().splitlines() == ["ok OverflowError TypeError OverflowError", "int32 int32"]


def test_results_numpy_gives_otherwise(tmp_path: Path) -> None:
    path = FIXTURES / "results.py"
    result = _mypy(path, tmp_path)
    assert _reveals(result) == {
        19: f'"list[{_arr(F32, 5, 7)[1:-1]}]"', 20: _arr(F32, 5, 7), 21: _arr(F32, 5, 7),
        22: _arr(F32, 3), 23: _arr(I32.replace("_32Bit", "_8Bit"), 3), 24: _arr(F32.replace("_32Bit", "_16Bit"), 3),
    }, result.stdout
    assert list(_errors(result)) == [28, 32], result.stdout
    env = {key: value for key, value in os.environ.items() if key != "JAX_ENABLE_X64"}
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "list 3 float32 float32"


def test_weakly_typed_arrays(tmp_path: Path) -> None:
    # The dtype of `jnp.where(q, 1.0, 0.0)` is float32 alone. With a
    # float16 array the result is float16, and numty claims no dtype.
    path = FIXTURES / "weak.py"
    result = _mypy(path, tmp_path)
    assert _reveals(result) == {
        44: _arr(F32, 3), 45: _arr("Any", 3), 46: _arr(F32, 3), 47: _arr(F32, 3), 48: _arr(BOOL, 3),
    }, result.stdout
    errors = _errors(result)
    assert list(errors) == [27, 31, 35, 39], result.stdout
    assert all("[return-value]" in errors[line][0] for line in (27, 31, 35)), result.stdout
    assert "[numty-broadcast]" in errors[39][0], result.stdout
    env = {key: value for key, value in os.environ.items() if key != "JAX_ENABLE_X64"}
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == "float16 float16 uint8 float32 float32 float32 float32".split()


def _prints(path: Path) -> list[str]:
    env = {key: value for key, value in os.environ.items() if key != "JAX_ENABLE_X64"}
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0, run.stderr
    return run.stdout.strip().splitlines()


def test_number_of_arrays_from_gradient(tmp_path: Path) -> None:
    # The type of the list says nothing of its length, so a list that grew has an unknown one.
    path = FIXTURES / "gradient_count.py"
    result = _mypy(path, tmp_path)
    stacked = _arr(F32, 2, 3, 4)
    assert _reveals(result) == {
        56: stacked, 57: stacked, 58: _arr(F32, 3, 4, 2), 59: _arr(F32, 3, 8), 60: stacked,
        61: _arr(F32, "?U@61", 3, 4), 62: _arr(F32, "?U@62", 3, 4), 63: _arr(F32, "?U@63", 3, 4),
    }, result.stdout
    assert _errors(result) == {
        31: ["broadcast shapes disagree at trailing axis 0: 2 vs 3 (shapes (n, m, 2) vs (n, m, 3))  "
             "[numty-broadcast]"],
        35: ["cannot unpack the 2 arrays of gradient into 3 names  [numty-shape]"],
        39: ["index 2 is out of range: gradient returned 2 arrays  [numty-shape]"],
    }, result.stdout
    assert _prints(path) == [
        "(4, 5) (2, 4, 5) (2, 4, 5)", "3 3 3", "(3, 4, 2) (3, 8)", "TypeError", "ValueError", "IndexError",
    ]


def test_shapes_after_a_weakly_typed_array(tmp_path: Path) -> None:
    path = FIXTURES / "weak_shapes.py"
    result = _mypy(path, tmp_path)
    f16 = F32.replace("_32Bit", "_16Bit")
    pair = ", ".join(_arr(dtype, 3, 3)[1:-1] for dtype in (F32, f16))
    assert _reveals(result) == {
        58: _arr("Any", 3), 59: _arr("Any"), 60: _arr("Any", 2, 2), 61: _arr("Any", 3), 62: _arr("Any", 2),
        63: _arr("Any", 3, 2), 64: _arr("Any", 2, 3), 65: _arr(I32, 3), 66: _arr(F32, 3), 67: f'"tuple[{pair}]"',
    }, result.stdout
    errors = _errors(result)
    assert list(errors) == [40, 44, 48, 52], result.stdout
    assert "[numty-names]" in errors[40][0], result.stdout
    assert all("[return-value]" in errors[line][0] for line in (44, 48, 52)), result.stdout
    assert "Literal[1]], Any]" in errors[44][0], result.stdout
    assert _prints(path) == [
        "float16 float16 uint8", "float16 int32 float16", "(2, 1) int32", "float32", "ValueError",
    ]


def test_members_of_one_union_variable_pair(tmp_path: Path) -> None:
    result = _mypy(FIXTURES / "union_one_source.py", tmp_path)
    assert list(_errors(result)) == [20], result.stdout
    assert _reveals(result) == {17: f'"{_arr(F32, "D-1", "D-1")[1:-1]} | {_arr(F32, "D", "D")[1:-1]}"'}, result.stdout
