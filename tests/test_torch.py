"""PyTorch support: torch code checked by the solvers written for NumPy.

Three kinds of test:

- fixtures under tests/torch_fixtures, with each revealed type and each
  error pinned by line;
- the differential oracle (tests/torch_differential.py): generated
  NumPy expressions rewritten as the torch calls of the same meaning,
  and a fixed list of calls only torch has, type-checked by numty and
  evaluated by torch. The two must agree;
- the runtime side of `numty.torch`.

torch is optional: without it every test here is skipped. CI installs it
for this file (`uv run --extra torch --with jax pytest tests/test_torch.py`).

A longer hunt:

    NUMTY_TORCH_SEEDS=1-20 NUMTY_TORCH_COUNT=400 uv run --extra torch pytest tests/test_torch.py
    PYTHONPATH=. uv run --extra torch python -m tests.torch_differential --seeds 1-20 --count 400
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from tests import torch_differential as td  # noqa: E402
from tests._mypy_cache import ensure_seeded_dir, get_seed_cache, run_sharded_batch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "torch_fixtures"
_TORCH_BATCH: dict[str, tuple[int, str]] = {}
_TORCH_BATCH_READY = False


def _torch_seed() -> Path:
    imports = [
        "import numpy as np",
        "import torch",
        "import torch.nn as nn",
        "from numty.torch import F32",
    ]
    if importlib.util.find_spec("jax") is not None:
        imports.append("import jax\nimport jax.numpy as jnp\nfrom numty.jax import F32 as _JF32")
    return get_seed_cache("torch", imports=imports)


def _ensure_torch_batch() -> None:
    global _TORCH_BATCH_READY
    if _TORCH_BATCH_READY:
        return
    _TORCH_BATCH_READY = True
    files = sorted(p for p in FIXTURES.glob("*.py") if not p.name.startswith("_tmp_"))
    if files:
        _TORCH_BATCH.update(
            run_sharded_batch(
                "torch-fixtures",
                files,
                seed=_torch_seed(),
                env_extra={"JAX_ENABLE_X64": ""},
                cwd=ROOT,
            )
        )

_NBIT = "numpy._typing._nbit_base."
T = "numty.torch.Tensor"
A = "numty.jax.Array"
ND = "numpy.ndarray"
F16 = f"numpy.dtype[numpy.floating[{_NBIT}_16Bit]]"
F32 = f"numpy.dtype[numpy.floating[{_NBIT}_32Bit]]"
F64 = "numpy.dtype[numpy.float64]"
I64 = f"numpy.dtype[numpy.signedinteger[{_NBIT}_64Bit]]"
BOOL = "numpy.dtype[numpy.bool[bool]]"
# `np.arange(4)`: NumPy's stubs do not say which of the two the platform makes.
NUMPY_INT = f"numpy.dtype[numpy.signedinteger[{_NBIT}_32Bit | {_NBIT}_64Bit]]"
UNKNOWN = f'"{T}[Any, Any]"'


def _shape(*dims: object) -> str:
    if not dims:
        return "tuple[()]"
    return "tuple[" + ", ".join(f"Literal[{d}]" if isinstance(d, int) else str(d) for d in dims) + "]"


def _t(dtype: str, *dims: object) -> str:
    return f'"{T}[{_shape(*dims)}, {dtype}]"'


def _n(dtype: str, *dims: object) -> str:
    return f'"{ND}[{_shape(*dims)}, {dtype}]"'


def _j(dtype: str, *dims: object) -> str:
    return f'"{A}[{_shape(*dims)}, {dtype}]"'


def _mypy(cache: Path, *paths: Path, use_batch: bool = True) -> "subprocess.CompletedProcess[str]":
    if use_batch and len(paths) == 1:
        single = paths[0]
        if single.parent == FIXTURES and single.suffix == ".py":
            _ensure_torch_batch()
            hit = _TORCH_BATCH.get(single.name)
            if hit is not None:
                return subprocess.CompletedProcess(args=[], returncode=hit[0], stdout=hit[1], stderr="")
    ensure_seeded_dir(cache, _torch_seed())
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("JAX_ENABLE_X64", None)
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--cache-dir", str(cache), *map(str, paths)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900,
    )


def _reveals(result: "subprocess.CompletedProcess[str]") -> dict[int, str]:
    out: dict[int, str] = {}
    for text in result.stdout.splitlines():
        if "Revealed type is" in text:
            out[int(text.split(":")[1])] = text.split("Revealed type is", 1)[1].strip()
    return out


def _errors(result: "subprocess.CompletedProcess[str]") -> dict[int, list[str]]:
    """Each line's errors, and the notes numty adds to them (`note: ...`)."""
    out: dict[int, list[str]] = {}
    for text in result.stdout.splitlines():
        if ": error: " in text:
            out.setdefault(int(text.split(":")[1]), []).append(text.split(": error: ", 1)[1])
        elif ": note: " in text and "Revealed type is" not in text:
            out.setdefault(int(text.split(":")[1]), []).append("note: " + text.split(": note: ", 1)[1])
    return out


def test_torch_calls(tmp_path: Path) -> None:
    # float32 and int64 are torch's defaults, a reduction over every axis
    # is a tensor of no axes, and what numty solves is a
    # `numty.torch.Tensor`, which is a `torch.Tensor`.
    result = _mypy(tmp_path, FIXTURES / "tensors.py")
    assert _reveals(result) == {
        10: _t(F32, 2, 3),
        11: _t(I64, 6),
        12: _t(F32, 2, 4),
        13: _t(F32, 2, 3),
        14: _t(F32, 6),
        15: _t(F32, 3, 2),
        16: _t(F32, 3),
        17: _t(F32),
        18: _t(I64, 2, 3),
        19: _t(F32, 6),
        20: _t(F32, 2, 1),
        21: _t(F32, 3, 3),
        22: '"tuple[Literal[2]?, Literal[3]?, fallback=torch._C.Size]"',
        23: '"Literal[3]?"',
        24: _t(F32, 3, 2),
        25: _t(F32, 1, 2, 3),
        26: _t(F32, 2, 3),
        27: _t(F32, 4, 3),
        28: _t(F32, 2, 2, 3),
        29: _t(F32, 6),
        30: _t(I64, 2, 3),
        31: _t(BOOL, 2, 3),
        32: _t(F32, 2, 3),
        33: _t(F32, 2, 3),
        34: _t(F32, 2, 3),
        # The positions of `argmax` and of `max(dim)` are int64.
        35: _t(I64, 2),
        36: _t(F32, 2),
        37: _t(I64, 2),
        38: _t(F32, 2, 2),
        39: _t(F32, 4, 2, 3),
        40: _t(F32, 4, 6),
        41: _t(F32, 2, 2),
        42: _t(F32, 3),
        43: _t(F32, 2, 2),
        44: _t(F32, 1, 2, 3),
        45: _t(F64, 2, 4),
        # An int tensor divided, or met by a Python float, is float32.
        46: _t(F32, 6),
        47: _t(F32, 6),
        # A tensor of no axes does not widen a tensor of the same kind.
        48: _t(F32, 2, 3),
        49: _t(I64, 4),
        50: _t(I64, 6, 6),
        51: _t(F32, 5),
        52: _n(F32, 2, 3),
        53: '"Literal[2]"',
        54: _t(F32, "?U@54"),
        55: _t(F32, 2, 3),
        # `nn.Linear` carries its feature sizes and dtype (#558).
        56: _t(F32, 2, 4),
        58: _t(F32, 2, 3),
        60: _t(F32, 3),
        # `-> torch.Tensor`: a tensor of which nothing is known.
        67: UNKNOWN,
        # torch's `__iter__` is not annotated: the stubs give `Any` for a row.
        83: _t(F32, 3),
    }, result.stdout
    assert _errors(result) == {
        69: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
        70: ["broadcast shapes disagree at trailing axis 0: 3 vs 4 (shapes (2, 3) vs (4,))  [numty-broadcast]"],
        71: ["reshape changes total size: 6 -> 8 (shapes (2, 3) vs (4, 2))  [numty-shape]"],
        # The message names the torch call, not the NumPy function that solved it.
        72: ["view cannot infer -1: total size 6 is not divisible by 5 (shape (5, -1))  [numty-shape]"],
        73: ["cat dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (3, 4))  [numty-shape]"],
        74: ["sum axis 2 is out of range for 2 dimensions (shape (2, 3))  [numty-axis]"],
        75: ["permute axis 2 is out of range for 2 dimensions (shape (2, 3))  [numty-axis]"],
        76: ["einsum label 'i' has conflicting sizes: 2 vs 3 (shapes (2, 3) vs (3, 2))  [numty-shape]"],
        77: ["index 5 is out of range for axis 1 with size 3 (shape (2, 3))  [numty-axis]"],
        78: ["torch does not take a negative slice step: reverse an axis with torch.flip(x, dims)  [numty-axis]"],
        79: ["flatten dims 2 to -1 are out of range for 2 dimensions  [numty-shape]"],
        80: ["stack dimension 0 differs: 2 vs 3 (shapes (2, 3) vs (3, 2))  [numty-shape]"],
        81: ["unsqueeze axis 4 is out of range for 2 dimensions with 1 new axes (shape (2, 3))  [numty-axis]"],
        84: ["cannot unpack a tensor of shape (2, 3) into 3 names: axis 0 has size 2  [numty-shape]"],
    }, result.stdout


def _arg_type(callee: str, got: str, expected: str) -> str:
    return f'Argument 1 to {callee} has incompatible type "Tensor[{got}]"; expected "Tensor[{expected}]"  [arg-type]'


_F32 = "dtype[floating[_32Bit]]"


def test_annotated_functions_and_modules(tmp_path: Path) -> None:
    # The heads of numty.torch declare shapes as the heads of numty do.
    # A size bound by a call is carried to the result, and `model(x)`
    # of an `nn.Module` is checked against its `forward`.
    result = _mypy(tmp_path, FIXTURES / "functions.py")
    assert _reveals(result) == {
        23: _t(F32, "batch", "chan*height*width"),
        55: _t(F32, 8, 5),
        56: _t(F32, 8, 8),
        57: _t(F32, 16, "int"),
        58: _t(I64, 8),
        59: _t(I64, 5),
        60: UNKNOWN,
        # An unknown tensor is accepted where a shape is declared, and takes it.
        61: _t(F32, "Any", "Any"),
        62: _t(F32, 16, 64),
        63: _t(F32, 4, 64),
        64: _t(F32, 4, 28),
        72: _t(F32, "batch", "2*time"),
        73: _t(F32, "batch", "time-1"),
        79: _t(BOOL, "batch"),
        80: f'"{T}[tuple[batch], numpy.dtype[numpy.floating[Any]]]"',
        81: f'"{T}[tuple[Any, ...], numpy.dtype[Any]]"',
        82: f'"{T}[tuple[?U@82], numpy.dtype[numpy.floating[Any]]]"',
    }, result.stdout
    wide = "tuple[Literal[16], Literal[3], Literal[4], Literal[4]]"
    assert _errors(result) == {
        68: [
            f'Incompatible return value type (got "Tensor[tuple[d, d], {_F32}]", '
            f'expected "Tensor[tuple[n, n], {_F32}]")  [return-value]',
        ],
        74: [
            "broadcast shapes disagree at trailing axis 0: time-1 vs time "
            "(shapes (batch, time-1) vs (batch, time))  [numty-broadcast]",
        ],
        85: [
            _arg_type('"normalise"', f"{wide}, {_F32}", f"tuple[Never, Never], {_F32}"),
            'note: "normalise" declares parameter "x" with shape (batch, features); '
            "the argument has shape (16, 3, 4, 4) (rank 4, not 2)",
        ],
        86: [_arg_type(
            '"normalise"', "tuple[Literal[8], Literal[5]], dtype[float64]", f"tuple[Literal[8], Literal[5]], {_F32}",
        )],
        87: [_arg_type(
            '"pick"', "tuple[Literal[8], Literal[5]], dtype[signedinteger[_64Bit]]",
            f"tuple[Literal[8], Literal[5]], {_F32}",
        )],
        88: [
            _arg_type(
                '"forward" of "Encoder"', f"{wide}, {_F32}", f"tuple[Never, Literal[28], Literal[28]], {_F32}",
            ),
            'note: "forward" of "Encoder" declares parameter "images" with shape (batch, 28, 28); '
            "the argument has shape (16, 3, 4, 4) (rank 4, not 3)",
        ],
        89: [
            _arg_type(
                '"gram"', f"tuple[Literal[3], Literal[4], Literal[5]], {_F32}", f"tuple[Never, Never], {_F32}",
            ),
            'note: "gram" declares parameter "x" with shape (n, d); the argument has shape (3, 4, 5) (rank 3, not 2)',
        ],
        90: [
            f'Incompatible types in assignment (expression has type "Tensor[tuple[Literal[2], Literal[2]], {_F32}]", '
            'variable has type "Tensor[tuple[Literal[2], Literal[2]], dtype[float64]]")  [assignment]',
        ],
        91: [
            f'Incompatible types in assignment (expression has type "Tensor[tuple[Literal[3], Literal[2]], {_F32}]", '
            f'variable has type "Tensor[tuple[Literal[2], Literal[3]], {_F32}]")  [assignment]',
            "note: torch.zeros(3, 2).transpose(0, 1) gives (2, 3), the declared shape",
        ],
    }, result.stdout


def test_a_function_under_vmap(tmp_path: Path) -> None:
    # The mapped function takes a stack of what the function takes.
    result = _mypy(tmp_path, FIXTURES / "transforms.py")
    assert _reveals(result) == {line: '"numty.torch.Tensor[Any, Any]"' for line in (18, 19, 20)}, result.stdout
    assert _errors(result) == {21: ["Too many arguments  [call-arg]"]}, result.stdout


def test_torch_functions_and_parameters_as_values(tmp_path: Path) -> None:
    # A function of torch that is a value keeps the return type of the
    # stubs, the plain class, and `parameters()` yields plain ones.
    result = _mypy(tmp_path, FIXTURES / "as_values.py")
    unknown = "numty.torch.Tensor[Any, Any]"
    assert _reveals(result) == {
        43: f'"{unknown}"',
        44: f'"{unknown} | {_t(F32, 2, 3)[1:-1]}"',
        61: '"typing.Iterator[numty.torch.Parameter[Any, Any]]"',
        68: _t(F32, 3),
    }, result.stdout
    errors = _errors(result)
    assert sorted(errors) == [69, 70], result.stdout
    assert errors[69][0].startswith('Argument 1 to "same" has incompatible type'), result.stdout
    assert "[assignment]" in errors[70][0], result.stdout


def test_a_tensor_tested_for_a_parameter(tmp_path: Path) -> None:
    # mypy narrows it to a class of its own, which numty's `Parameter` is no base of.
    path = FIXTURES / "tested_parameters.py"
    result = _mypy(tmp_path, path)
    marked = [i for i, line in enumerate(path.read_text().splitlines(), 1) if "# E: " in line]
    assert sorted(_errors(result)) == marked, result.stdout
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)
    assert run.stdout.strip() == "2 ['p'] torch.Size([4, 3])", run.stderr


def test_numpy_and_torch_in_one_file(tmp_path: Path) -> None:
    # Each call is answered by its own library: `np.zeros` is float64 and
    # `torch.zeros` float32, `a.sum()` a scalar and `t.sum()` a tensor.
    result = _mypy(tmp_path, FIXTURES / "mixed.py")
    assert _reveals(result) == {
        10: _n(F64, 2, 3),
        11: _t(F32, 2, 3),
        12: _n(NUMPY_INT, 4),
        13: _t(I64, 4),
        14: '"numpy.float64"',
        15: _t(F32),
        # int32 with a Python float: float64 in NumPy, float32 in torch.
        16: _n(F64, 3),
        17: _t(F32, 3),
        18: _n(F64, 3),
        19: _t(F32, 3),
        20: _n(F64, 2, 5),
        21: _t(F32, 2, 5),
        # `from_numpy` and `.numpy()` keep the shape and the dtype.
        22: _t(F64, 2, 3),
        23: _n(F32, 2, 3),
        24: _n(F64, 2),
        25: _t(F32, 2),
        36: _n(F64, 2),
        37: _t(F32, 2),
        38: _n(F64, 2),
        39: _t(F32, 2),
    }, result.stdout
    assert _errors(result) == {
        40: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
        41: ["matmul inner dimensions disagree: 3 vs 2  [numty-shape]"],
        # NumPy refuses to squeeze an axis of size 3; torch leaves it (line 43).
        42: ["squeeze axis 1 has size 3, not 1 (shape (2, 3))  [numty-shape]"],
        # A negative step is NumPy's (line 44); torch refuses it.
        45: ["torch does not take a negative slice step: reverse an axis with torch.flip(x, dims)  [numty-axis]"],
    }, result.stdout


def test_numpy_jax_and_torch_in_one_file(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    result = _mypy(tmp_path, FIXTURES / "trilogy.py")
    assert _reveals(result) == {
        22: _n(F64, 8, 3),
        23: _j(F32, 8, 3),
        24: _t(F32, 8, 3),
        25: '"numpy.float64"',
        26: _j(F32),
        27: _t(F32),
        28: _n(F64, 4),
        29: _j(F32, 4),
        30: _t(F32, 4),
    }, result.stdout
    eight = "tuple[Literal[8], Literal[3]]"
    assert _errors(result) == {
        31: ["matmul inner dimensions disagree: 3 vs 8  [numty-shape]"],
        32: ["matmul inner dimensions disagree: 3 vs 8  [numty-shape]"],
        33: ["matmul inner dimensions disagree: 3 vs 8  [numty-shape]"],
        # An array of one library is not an array of another.
        34: [
            f'Argument 1 to "centre_numpy" has incompatible type "Tensor[{eight}, {_F32}]"; '
            'expected "ndarray[tuple[Never, Never], dtype[float64]]"  [arg-type]',
        ],
        35: [
            f'Argument 1 to "centre_torch" has incompatible type "Array[{eight}, {_F32}]"; '
            f'expected "Tensor[tuple[Never, Never], {_F32}]"  [arg-type]',
        ],
    }, result.stdout


# The examples of the README and the docs: each file's code is on the
# pages named, with the messages below.
_MODULE_ARGUMENT = (
    '21: error: Argument 1 to "forward" of "Classifier" has incompatible type '
    f'"Tensor[tuple[Literal[64], Literal[3], Literal[28], Literal[28]], {_F32}]"; '
    f'expected "Tensor[tuple[Never, Literal[28], Literal[28]], {_F32}]"  [arg-type]'
)
_DOCUMENTED: dict[str, tuple[tuple[str, ...], list[str]]] = {
    "doc_first.py": (("docs/get-started.md",), [
        "5: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]",
    ]),
    "doc_plain.py": (("docs/guide/torch.md",), [
        "8: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]",
        "12: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 64 "
        "(shapes (64, 10) vs (64,))  [numty-broadcast]",
        "13: error: cat dimension 1 differs: 10 vs 12 (shapes (64, 10) vs (64, 12))  [numty-shape]",
    ]),
    "doc_model.py": (("docs/guide/torch.md",), [
        "17: error: call-site shape conflict for 'features': 10 (argument 'w', axis 0) vs 784 (argument 'x', "
        "axis 1)  [numty-callsite]",
        "17: error: call-site shape conflict for 'classes': 784 (argument 'w', axis 1) vs 10 (argument 'b', "
        "axis 1)  [numty-callsite]",
        "18: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 32 "
        "(shapes (32, 10) vs (32,))  [numty-broadcast]",
    ]),
    "doc_module.py": (("README.md", "docs/index.md", "docs/guide/torch.md"), [
        "20: error: broadcast shapes disagree at trailing axis 0: 64 vs 32 (shapes (64,) vs (32,))  "
        "[numty-broadcast]",
        _MODULE_ARGUMENT,
        '21: note: "forward" of "Classifier" declares parameter "images" with shape (batch, 28, 28); '
        "the argument has shape (64, 3, 28, 28) (rank 4, not 3)",
    ]),
}


def test_documented_examples(tmp_path: Path) -> None:
    """The torch examples of the README and the docs: the code and the messages, as printed there."""
    result = _mypy(tmp_path / "cache", *(FIXTURES / name for name in (*_DOCUMENTED, "doc_rules.py")))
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
                assert message.split(": ", 2)[2] in text, (page, message)

    # doc_rules.py: the table "torch's rules, not NumPy's" of docs/guide/torch.md.
    rules = lines["doc_rules.py"]
    reveal = {int(r.split(":")[0]): r.split("Revealed type is ", 1)[1] for r in rules if "Revealed type" in r}
    errors = {int(r.split(":")[0]): r.split("error: ", 1)[1] for r in rules if "error: " in r}
    assert reveal == {
        5: _t(F32, 2, 3), 6: _t(I64, 6), 7: _t(F32), 8: _t(F32, 6), 9: _t(F16, 3), 10: _t(F32, 2, 3),
        11: _t(F32, 2, 3), 12: _t(F32, 4, 2, 3), 13: _t(F32),
        17: _n(F64, 2, 3), 18: _n(NUMPY_INT, 6), 19: '"numpy.float64"', 20: _n(F64, 6), 21: _n(F64, 3),
        22: _n(F64, 2, 3), 24: _n(F64, 2, 3),
    }, result.stdout
    assert errors == {
        14: "torch does not take a negative slice step: reverse an axis with torch.flip(x, dims)  [numty-axis]",
        23: "squeeze axis 1 has size 3, not 1 (shape (2, 3))  [numty-shape]",
    }, result.stdout


def test_mypy_alone_reports_nothing_on_the_plain_examples(tmp_path: Path) -> None:
    # What the docs say of torch's stubs: every tensor is `torch.Tensor`,
    # so without the plugin these files pass.
    config = tmp_path / "mypy.ini"
    config.write_text("[mypy]\n")
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(config), "--cache-dir", str(tmp_path / "cache"),
         str(FIXTURES / "doc_first.py"), str(FIXTURES / "doc_plain.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    assert "Success: no issues found" in result.stdout, result.stdout


@pytest.mark.parametrize(
    "name", ["tensors.py", "functions.py", "mixed.py", "linear.py", "parameter.py", "nn_layers.py", "spatial_seq.py"]
)
def test_warm_cache_matches_cold(name: str, tmp_path: Path) -> None:
    # `numty.torch.Tensor` is in the types of a file that never imports
    # numty.torch; the plugin adds the dependency so the cache can load it.
    cold = _mypy(tmp_path, FIXTURES / name, use_batch=False)
    warm = _mypy(tmp_path, FIXTURES / name, use_batch=False)
    assert "INTERNAL ERROR" not in cold.stdout + cold.stderr + warm.stdout + warm.stderr
    assert warm.stdout == cold.stdout


@pytest.mark.parametrize("workers", ["0", "2"])
def test_a_caller_that_imports_no_torch(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call reads the arrays of a callee from the cache, or from another process (`mypy -n`)."""
    (tmp_path / "lib.py").write_text('''\
import torch
from torch import nn

from numty.torch import F32


def lin(x: F32["b i"], w: F32["i o"]) -> F32["b o"]:
    return x @ w


def data() -> tuple[F32[3, 4], F32[5, 7]]:
    return torch.zeros(3, 4), torch.zeros(5, 7)


class Enc(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 8)

    def forward(self, x: F32["b 4"]) -> F32["b 8"]:
        return self.fc(x)
''')
    use = tmp_path / "use.py"
    use.write_text('''\
from lib import *

x, w = data()
reveal_type(len(x))
reveal_type(Enc()(x))
try:
    Enc()(w)
except RuntimeError:
    print("raises")
try:
    lin(x, w)
except RuntimeError:
    print("raises")
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    cold = _mypy(tmp_path / "cache", use, use_batch=False)
    use.write_text(use.read_text() + "# edit\n")
    warm = _mypy(tmp_path / "cache", use, use_batch=False)
    assert "call-site shape conflict for 'i': 4 (argument 'x', axis 1) vs 5 (argument 'w', axis 0)" in cold.stdout
    assert 'Revealed type is "Literal[3]?"' in cold.stdout, cold.stdout
    assert _reveals(cold)[5] == _t(F32, 3, 8)
    assert 'Argument 1 to "forward" of "Enc" has incompatible type' in cold.stdout, cold.stdout
    assert warm.stdout == cold.stdout
    run = subprocess.run(
        [sys.executable, "-c", "reveal_type = print; exec(open('use.py').read())"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=300,
    )
    assert run.stdout.split()[-1:] == ["raises"], run.stdout + run.stderr


@pytest.mark.parametrize("workers", ["0", "2"])
def test_torch_tensor_annotation_in_a_worker(workers: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`torch.Tensor` is read as numty's class in a process that did not parse the file."""
    path = tmp_path / "plain.py"
    path.write_text('''\
import torch

from numty.torch import F32


def norm(x: F32["b k"]) -> F32["b k"]:
    return x


def f(x: torch.Tensor) -> None:
    norm(x)
    reveal_type(x)
''')
    monkeypatch.setenv("MYPY_NUM_WORKERS", workers)
    result = _mypy(tmp_path / "cache", path)
    assert "error" not in result.stdout and "numty.torch.Tensor[Any, Any]" in result.stdout, result.stdout


def _seeds() -> list[int]:
    spec = os.environ.get("NUMTY_TORCH_SEEDS", "1-2")
    lo, _, hi = spec.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


COUNT = int(os.environ.get("NUMTY_TORCH_COUNT", "300"))


@pytest.mark.parametrize("seed", _seeds())
def test_numty_agrees_with_torch(seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NUMTY_DIFF_SEED_CACHE", str(_torch_seed()))
    cases = td.torch_cases(seed, COUNT)
    report = td.check(cases, tmp_path)
    assert not report.findings, (
        f"{len(report.findings)} disagreement(s) with torch (seed {seed}):\n"
        + "\n".join(str(f) for f in report.findings)
    )
    # The oracle must be looking at real answers: if reveals stopped
    # parsing, or the plugin stopped solving, everything would "agree".
    assert report.counts["agree"] >= len(cases) // 3, dict(report.counts)
    assert report.counts["error, both"] >= len(cases) // 20, dict(report.counts)


def test_calls_only_torch_has(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The activations, the tensor methods with no NumPy name (`view`,
    # `expand`, `topk`, `unbind`), in-place operations, and the calls
    # torch takes otherwise than NumPy, over nine dtypes.
    monkeypatch.setenv("NUMTY_DIFF_SEED_CACHE", str(_torch_seed()))
    cases = td.library_cases()
    report = td.check(cases, tmp_path)
    assert not report.findings, "\n".join(str(f) for f in report.findings)
    assert report.counts["agree"] >= len(cases) // 2, dict(report.counts)
    assert report.counts["error, both"] >= 100, dict(report.counts)


def test_generated_text_is_torch() -> None:
    assert td.to_torch("np.zeros((2, 3)).sum(axis=0)") == "torch.zeros((2, 3)).sum(dim=0)"
    assert td.to_torch("np.concatenate([np.ones((2, 3)), np.ones((2, 3))], axis=1)") == (
        "torch.cat([torch.ones((2, 3)), torch.ones((2, 3))], dim=1)"
    )
    assert td.to_torch("np.transpose(np.ones((2, 3, 4)), (2, 0, 1))") == (
        "torch.permute(torch.ones((2, 3, 4)), (2, 0, 1))"
    )
    assert td.to_torch("np.expand_dims(np.ones(3), 0)") == "torch.unsqueeze(torch.ones(3), 0)"
    assert td.to_torch("np.ones(3, dtype=bool)") == "torch.ones(3, dtype=torch.bool)"
    # No torch call of the same meaning: a random generator, an `out=` argument, numpy.linalg.
    assert td.to_torch("np.random.rand(3)") is None
    assert td.to_torch("np.add(a, b, out=c)") is None
    assert td.to_torch("np.linalg.inv(np.eye(3))") is None


def test_runtime_heads_match_torch_tensors() -> None:
    import numpy as np
    import torch

    import numty.torch as nt

    x = torch.zeros(2, 3)
    assert isinstance(x, nt.Tensor)
    assert isinstance(x, nt.F32) and not isinstance(x, nt.F64) and not isinstance(x, nt.I64)
    assert isinstance(x, nt.Floating) and not isinstance(x, nt.Integer)
    assert isinstance(torch.arange(3), nt.I64) and isinstance(torch.arange(3), nt.Integer)
    assert isinstance(x > 0, nt.Bool) and not isinstance(x > 0, nt.Integer)
    assert isinstance(x.double(), nt.F64)
    assert isinstance(x, nt.Arr)
    # A numpy array is not a torch tensor.
    assert not isinstance(np.zeros((2, 3), dtype=np.float32), nt.F32)
    assert not isinstance(np.zeros(3), nt.Tensor)
    # Subscripts are annotations: they do not build anything.
    assert nt.F32.__class_getitem__("batch features") is nt.F32
    assert nt.Tensor[tuple[int], np.dtype[np.float32]] is nt.Tensor
    assert isinstance(torch.nn.Linear(3, 4), nt.Linear)
    assert not isinstance(torch.nn.ReLU(), nt.Linear)
    assert nt.Linear[int, int] is nt.Linear
    assert isinstance(torch.nn.Parameter(torch.zeros(2, 3)), nt.Parameter)
    assert not isinstance(torch.zeros(2, 3), nt.Parameter)
    assert nt.Parameter[tuple[int], np.dtype[np.float32]] is nt.Parameter
    assert isinstance(torch.nn.Embedding(10, 4), nt.Embedding)
    assert isinstance(torch.nn.LayerNorm(4), nt.LayerNorm)
    assert isinstance(torch.nn.BatchNorm1d(4), nt.BatchNorm1d)
    assert isinstance(torch.nn.BatchNorm2d(4), nt.BatchNorm2d)
    assert isinstance(torch.nn.BatchNorm3d(4), nt.BatchNorm3d)
    assert isinstance(torch.nn.GroupNorm(2, 4), nt.GroupNorm)
    assert isinstance(torch.nn.Flatten(), nt.Flatten)
    assert isinstance(torch.nn.Softmax(dim=-1), nt.Softmax)
    assert isinstance(torch.nn.LogSoftmax(dim=-1), nt.LogSoftmax)
    assert isinstance(torch.nn.Conv1d(3, 8, 3), nt.Conv1d)
    assert isinstance(torch.nn.Conv2d(3, 8, 3), nt.Conv2d)
    assert isinstance(torch.nn.Conv3d(3, 8, 3), nt.Conv3d)
    assert isinstance(torch.nn.MaxPool1d(2), nt.MaxPool1d)
    assert isinstance(torch.nn.MaxPool2d(2), nt.MaxPool2d)
    assert isinstance(torch.nn.AvgPool1d(2), nt.AvgPool1d)
    assert isinstance(torch.nn.AvgPool2d(2), nt.AvgPool2d)
    assert isinstance(torch.nn.AdaptiveAvgPool2d(1), nt.AdaptiveAvgPool2d)
    assert isinstance(torch.nn.Sequential(), nt.Sequential)
    with pytest.raises(TypeError, match="annotation, not a constructor"):
        nt.F32(3)
    with pytest.raises(TypeError, match="not a constructor"):
        nt.Tensor()
    with pytest.raises(TypeError, match="not a constructor"):
        nt.Linear(3, 4)
    with pytest.raises(TypeError, match="not a constructor"):
        nt.Parameter(torch.zeros(2))
    assert nt.batch is __import__("numty").batch


def test_import_numty_does_not_import_torch() -> None:
    code = "import sys, numty, numty_plugin; assert 'torch' not in sys.modules, 'torch imported'"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_tables_name_real_functions() -> None:
    # Every torch name numty answers for must exist in torch, and its
    # NumPy twin must have a hook: a typo here would be a call silently
    # left unsolved.
    import importlib

    import numpy as np
    import torch
    import torch.nn.functional as F

    import numty_plugin
    from numty_plugin import _torch

    def in_torch(name: str) -> bool:
        return hasattr(torch, name) or hasattr(torch.Tensor, name) or hasattr(F, name)

    assert not sorted(name for name in _torch.TWINS if not in_torch(name))
    assert not sorted(name for name in (*_torch._ACTIVATIONS, *_torch._OWN) if not in_torch(name))
    for name in (*_torch._METHODS, *_torch._KEEPS, *_torch._CASTS):
        assert hasattr(torch.Tensor, name), name
    # Newer releases add in-place reshapes (`movedim_`): most of the list must be real.
    assert sum(hasattr(torch.Tensor, name) for name in _torch._INPLACE_RESHAPES) >= 10
    for fullname in _torch._SAME_SHAPE_MODULES:
        module, _, cls = fullname.rpartition(".")
        assert issubclass(getattr(importlib.import_module(module), cls), torch.nn.Module), fullname
    for name in _torch.TORCH_DTYPE_NAMES:
        assert isinstance(getattr(torch, name), torch.dtype), name

    hooked = {fullname.rpartition(".")[2] for fullname in numty_plugin._NUMPY_FUNCTION_HOOKS}
    for name, twin in _torch.TWINS.items():
        if twin.numpy.startswith("ufunc:"):
            assert isinstance(getattr(np, twin.numpy[len("ufunc:"):]), np.ufunc), name
        else:
            assert twin.numpy in hooked, (name, twin.numpy)
        # A formal renamed must be one NumPy's function is read by.
        formals = _torch._FORMALS.get(twin.numpy)
        if formals is not None:
            assert not [to for _, to in twin.rename if to and to not in formals], name


def _script(path: Path) -> list[str]:
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    return run.stdout.strip().splitlines()


def test_torch_linear_carrier(tmp_path: Path) -> None:
    """`nn.Linear` carrier: monomorphic/polymorphic modules, weights, bias, errors (#558)."""
    result = _mypy(tmp_path, FIXTURES / "linear.py")
    assert _reveals(result) == {
        24: _t(F32, "batch", 128),
        50: _t(F32, 32, 128),
        55: _t(F32, 3),
        56: _t(F32, 2, 3),
        57: _t(F32, 2, 5, 3),
        58: _t(F32, 2, 3),
        59: _t(F32, 3, 4),
        60: _t(F32, 3),
        63: '"None"',
        66: _t(F64, 2, 3),
        67: _t(F64, 3, 4),
        69: '"Any"',
        74: _t(F32, "batch", "int"),
    }, result.stdout
    errors = _errors(result)
    assert errors[25] == [
        "Linear expects last dimension 64, got 128 (shape (batch, 128))  [numty-shape]"
    ], result.stdout
    assert any("[return-value]" in msg for msg in errors[35]), result.stdout
    assert any("[arg-type]" in msg for msg in errors[51]), result.stdout
    assert errors[81] == ["Linear input must be at least 1-D, got 0-D  [numty-shape]"], result.stdout
    assert errors[82] == [
        "Linear expects last dimension 4, got 5 (shape (2, 5))  [numty-shape]"
    ], result.stdout
    assert errors[83] == ["Linear in_features must be non-negative, got -1  [numty-value]"], result.stdout
    assert errors[84] == ["Linear out_features must be non-negative, got -2  [numty-value]"], result.stdout
    assert set(errors) == {25, 35, 51, 81, 82, 83, 84}, result.stdout


def test_torch_parameter_carrier(tmp_path: Path) -> None:
    """`nn.Parameter` carrier preserves shape and dtype in custom `nn.Module` layers (#560)."""
    result = _mypy(tmp_path, FIXTURES / "parameter.py")
    p = "numty.torch.Parameter"
    assert _reveals(result) == {
        24: f'"{p}[{_shape(4, 3)}, {F32}]"',
        25: f'"{p}[{_shape(3)}, {F32}]"',
        26: _t(F32, 8, 3),
        30: f'"{p}[{_shape(2, 5)}, {F64}]"',
        31: _t(F64, 5, 2),
    }, result.stdout
    errors = _errors(result)
    assert set(errors) == {27}, result.stdout
    assert any("[arg-type]" in msg for msg in errors[27]), result.stdout


def test_a_copy_of_a_parameter_is_a_tensor(tmp_path: Path) -> None:
    """`p.clone()` is a tensor, so another tensor can take its place, and `p.requires_grad_()` is `p`."""
    path = FIXTURES / "parameter_copies.py"
    result = _mypy(tmp_path, path)
    assert _reveals(result) == {
        38: _t(F32, 3, 4),
        39: _t(F32, 3, 4),
        40: _t(F32, 3, 4).replace(T, "numty.torch.Parameter"),
        41: _t(F32, 3, 4),
    }, result.stdout
    errors = _errors(result)
    assert set(errors) == {42} and "[assignment]" in errors[42][0], result.stdout
    assert _script(path) == [
        "Tensor Tensor Tensor Parameter", "{'weight': (2, 4), 'bias': (2,)} 2 2 torch.Size([3, 4])",
    ]


def test_torch_nn_layer_carriers(tmp_path: Path) -> None:
    """Embedding, LayerNorm, BatchNorm*, GroupNorm, Flatten, Softmax carriers (#561)."""
    result = _mypy(tmp_path, FIXTURES / "nn_layers.py")
    assert _reveals(result) == {
        9: _t(F32, 4, 16, 32),
        10: _t(F32, 32),
        11: _t(F32, 100, 32),
        16: _t(F32, 4, 16, 32),
        17: _t(F32, 32),
        21: _t(F32, 4, 8, 32),
        26: _t(F32, 4, 16),
        27: _t(F32, 4, 16, 10),
        28: _t(F32, 16),
        33: _t(F32, 2, 3, 8, 8),
        37: _t(F32, 2, 3, 4, 8, 8),
        40: _t(F32, 4, 6, 8, 8),
        46: _t(F32, 4, 192),
        49: _t(F32, 6, 4),
        53: _t(F32, 4, 10),
        57: _t(F32, 4, 10),
        74: _t(F32, 8, 12, 10),
    }, result.stdout
    errors = _errors(result)
    assert errors[12] == ["Embedding indices must be int32 or int64, got float32  [numty-shape]"], result.stdout
    assert errors[18] == ["LayerNorm expects last dimension 32, got 64 (shape (4, 16, 64))  [numty-shape]"], (
        result.stdout
    )
    assert any("[numty-shape]" in m for m in errors[22]), result.stdout
    assert errors[29] == ["BatchNorm1d expects 2D or 3D input, got 1D (shape (16,))  [numty-shape]"], result.stdout
    assert errors[30] == [
        "BatchNorm1d expects channel dimension (axis 1) 16, got 8 (shape (4, 8))  [numty-shape]"
    ], result.stdout
    assert errors[34] == ["BatchNorm2d expects 4D input, got 3D (shape (2, 3, 8))  [numty-shape]"], result.stdout
    assert errors[41] == [
        "GroupNorm expects channel dimension (axis 1) 6, got 8 (shape (4, 8, 8, 8))  [numty-shape]"
    ], result.stdout
    assert errors[42] == ["GroupNorm num_channels (6) must be divisible by num_groups (4)  [numty-value]"], (
        result.stdout
    )
    assert errors[47] == ["Flatten dims 1 to -1 are out of range for 1 dimensions  [numty-axis]"], result.stdout
    assert errors[54] == ["Softmax dim 2 is out of range for 2 dimensions (shape (4, 10))  [numty-axis]"], (
        result.stdout
    )
    assert set(errors) == {12, 18, 22, 29, 30, 34, 41, 42, 47, 54}, result.stdout


def test_torch_spatial_and_sequential_carriers(tmp_path: Path) -> None:
    """Conv1d/2d/3d, Pool, AdaptiveAvgPool2d, and Sequential carriers (#562)."""
    result = _mypy(tmp_path, FIXTURES / "spatial_seq.py")
    assert _reveals(result) == {
        9: _t(F32, 2, 8, 8),
        10: _t(F32, 8, 8),
        15: _t(F32, 2, 8, 4, 4),
        16: _t(F32, 8, 3, 3, 3),
        17: _t(F32, 8),
        19: '"None"',
        21: _t(F32, 2, 8, 8, 8),
        26: _t(F32, 1, 8, 3, 4, 5),
        34: _t(F32, "batch", 8, "height", "width"),
        35: _t(F32, "batch", 8, "height-2", "width-2"),
        36: _t(F32, "batch", 8, "height//2", "width//2"),
        41: _t(F32, 2, 3, 4),
        43: _t(F32, 2, 3, 4, 4),
        45: _t(F32, 2, 3, 5, 5),
        47: _t(F32, 2, 3, 4, 4),
        49: _t(F32, 2, 8, 4, 5),
        51: _t(F32, 2, 8, 7, 5),
        62: _t(F32, 4, 10),
    }, result.stdout
    errors = _errors(result)
    assert errors[11] == [
        "Conv1d expects channel dimension (axis 1) 3, got 4 (shape (2, 4, 10))  [numty-shape]"
    ], result.stdout
    assert errors[12] == [
        "Conv1d spatial axis 0: padded input size 2 is smaller than effective kernel size 3 "
        "(shape (2, 3, 2))  [numty-shape]"
    ], result.stdout
    assert errors[22] == ["Conv2d in_channels (5) must be divisible by groups (2)  [numty-value]"], result.stdout
    assert errors[23] == ["Conv2d padding='same' is not supported for strided convolutions  [numty-value]"], (
        result.stdout
    )
    assert errors[69] == ["Linear expects last dimension 64, got 128 (shape (4, 128))  [numty-shape]"], (
        result.stdout
    )
    assert set(errors) == {11, 12, 22, 23, 69}, result.stdout


def test_model_demo_torch(tmp_path: Path) -> None:
    """End-to-end PyTorch CNN + TransformerFFN model demo (#563, #28)."""
    result = _mypy(tmp_path, FIXTURES / "model_demo_torch.py")
    assert _reveals(result) == {
        44: _t(F32, 4, 10),
        50: _t(F32, 8, 12, 64),
    }, result.stdout
    errors = _errors(result)
    assert set(errors) == {45, 51}, result.stdout
    assert any("[arg-type]" in m for m in errors[45]), result.stdout
    assert any("[arg-type]" in m for m in errors[51]), result.stdout


def test_calls_torch_answers_otherwise(tmp_path: Path) -> None:
    # `cat` leaves out a tensor of shape (0,), `masked_fill` broadcasts
    # with its mask, `softmax` takes a dtype, `expand_as` is held to
    # broadcast_to's rule, and the note names torch's own calls.
    result = _mypy(tmp_path, FIXTURES / "arguments.py")
    assert _reveals(result) == {
        18: _t(F32, 4, 3),
        19: _t(F32, 4, 3),
        20: _t(F32, 4, 3),
        21: _t(F32, 0),
        23: _t(F32, 4, 3),
        24: _t(F32, 4, 3),
        25: _t(F32, 4, 3),
        26: UNKNOWN,
        28: _t(F64, 4, 3),
        29: _t(F64, 4, 3),
        30: _t(F32, 4, 3),
        31: UNKNOWN,
        33: _t(F32, 4, 3),
        34: _t(F32, 2, 6),
        35: _t(F32, 12),
        36: _t(F32, 4, 3),
        44: f'"{T}[Any, {F32}]"',
    }, result.stdout
    errors = _errors(result)
    assert errors[40][:2] == [
        "broadcast at trailing axis 1 (shapes (N, M, K) vs (N, K)): M and N are different names  [numty-names]",
        "note: y.unsqueeze(-2) in place of y gives (N, M, K), the declared shape",
    ], result.stdout
    del errors[40]
    assert errors == {
        47: ["cat dimension 1 differs: 5 vs 3 (shapes (4, 5) vs (4, 3))  [numty-shape]"],
        48: ["hstack ranks differ: (4, 3), (3,)  [numty-shape]"],
        49: [
            "masked_fill shapes disagree: broadcast shapes disagree at trailing axis 0: 3 vs 4 "
            "(shapes (4, 3) vs (4,))  [numty-broadcast]"
        ],
        50: ["expand_as of shape (4, 3) cannot broadcast to fewer dimensions (3,)  [numty-shape]"],
        51: ["view_as changes total size: 12 -> 10 (shapes (4, 3) vs (2, 5))  [numty-shape]"],
        52: ["reshape_as changes total size: 12 -> 5 (shapes (4, 3) vs (5,))  [numty-shape]"],
        53: ["roll shift has 2 entries for 1 axes (shift (1, 2), shape (4, 3))  [numty-axis]"],
        54: ["roll shift has 1 entries for 2 axes (shift (1,), axis (0, 1), shape (4, 3))  [numty-axis]"],
        55: ["roll shift has 2 entries for 1 axes (shift (1, 2), axis (0,), shape (4, 3))  [numty-axis]"],
    }, result.stdout


def test_expand_with_minus_one(tmp_path: Path) -> None:
    # -1 keeps an axis, one of a plain `int` size too. An empty tuple of
    # axes is no axis to `roll`, and `x.dtype` is the dtype of `x`.
    import torch

    result = _mypy(tmp_path, FIXTURES / "expand.py")
    f16 = F32.replace("32Bit", "16Bit")

    def named(shape: str, dtype: str = F32) -> str:
        return f'"{T}[tuple[{shape}], {dtype}]"'

    assert _reveals(result) == {
        15: named("B, int, D"),
        16: named("Literal[4], int, D"),
        17: named("int, int, D"),
        18: named("Literal[1], Literal[7], D"),
        23: named("Literal[3], B, int"),
        34: named("N, D"),
        35: named("N, D", f16),
        36: named("D", f16),
        37: named("Literal[3]", f16),
        38: named("N, D", "Any"),
        42: _t(F32, 2, 3),
        43: _t(F32, 5, 2, 3),
        44: _t(F32, 2, 3),
        45: _t(F32, 2, 3),
    }, result.stdout
    assert _errors(result) == {
        46: ["roll shift has 2 entries for 1 axes (shift (1, 2), axis (), shape (2, 3))  [numty-axis]"],
        47: [
            "expand of shape (2, 3) is incompatible with target shape (4, 4): 2 vs 4 at trailing axis 1  [numty-shape]"
        ],
    }, result.stdout
    a = torch.ones(2, 3)
    assert a.unsqueeze(1).expand(-1, 3, -1).shape == (2, 3, 3)
    assert a.expand([-1, 3]).shape == a.roll((1,), dims=()).shape == torch.roll(a, 1, ()).shape == (2, 3)
    with pytest.raises(RuntimeError):
        torch.roll(a, (1, 2), ())


def test_python_numbers_by_value(tmp_path: Path) -> None:
    # `numty-value`: torch wraps an int that fits int64 into an int8
    # tensor and refuses one from 2**64, and refuses some exponents by
    # their value. The script run of the fixture is the oracle.
    path = FIXTURES / "values.py"
    result = _mypy(tmp_path, path)
    wide = "raises OverflowError: a Python int of 65 bits does not fit the type torch casts it to  [numty-value]"
    refused = "raises RuntimeError: torch refuses the Python int 128 among int8, 128  [numty-value]"
    assert _errors(result) == {
        15: ["`+` " + wide],
        19: ["`+` " + wide],
        23: ["`**` " + refused],
        27: ["`**` raises RuntimeError: torch refuses the Python float 1e+300 among float16, 1e+300  [numty-value]"],
        31: ["`**` raises RuntimeError: integers to negative integer powers are not allowed  [numty-value]"],
        35: ["power " + refused],
        40: ["`+=` " + wide],
    }, result.stdout
    assert _reveals(result) == {45: _t(I64, 3)}, result.stdout
    assert _script(path) == [
        "ok OverflowError OverflowError RuntimeError RuntimeError RuntimeError RuntimeError OverflowError",
        "torch.int64",
    ]


def test_tensors_and_layers_in_containers(tmp_path: Path) -> None:
    """A list or dict of tensors or layers goes to torch, and an item read from it is used."""
    path = FIXTURES / "containers.py"
    result = _mypy(tmp_path, path)
    assert _reveals(result) == {
        67: _t(F32, "?U@67", 4),
        68: _t(F32, 2, "?U@68"),
        69: f'"{T}[Any, Any]"',
        70: _t("Any", 3),
        71: _t(F32, 2, "int"),
        72: _t(F32, 1, 8, "int", "int"),
        73: _t(F32, "int", 4),
    }, result.stdout
    errors = _errors(result)
    assert set(errors) == {77, 78, 79, 80, 81, 82, 83}, result.stdout
    assert 'incompatible type "deque[' in errors[77][0], result.stdout
    assert 'incompatible type "list[int]"' in errors[78][1], result.stdout
    assert errors[79] == ["cat dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (2, 4))  [numty-shape]"], result.stdout
    assert errors[80] == ["Linear expects last dimension 4, got 5 (shape (2, 5))  [numty-shape]"], result.stdout
    assert 'expected "list[Linear]"' in errors[81][0], result.stdout
    assert errors[82] == [
        "broadcast shapes disagree at trailing axis 0: 4 vs 3 (shapes (4,) vs (3,))  [numty-broadcast]"
    ], result.stdout
    assert 'expected "list[Linear]"' in errors[83][0], result.stdout
    assert _script(path)[-3:] == ["2 1", "2", "torch.Size([2, 5])"]


def test_calls_torch_reads_in_its_own_way(tmp_path: Path) -> None:
    """`bmm`, uint8 and 0-d masks, `ceil_mode`, `axis=`, and keyword arguments of a module."""
    path = FIXTURES / "rules_of_torch.py"
    result = _mypy(tmp_path, path)
    assert _reveals(result) == {
        48: _t(F32, 2, 3, 5),
        49: UNKNOWN,
        50: _t(F32, "?U@50"),
        51: _t(F32, "?U@16", 5),
        52: _t(F32, 2, 5),
        53: _t(F32, 1, 3, 1, 3),
        54: UNKNOWN,
        55: _t(F32, 3, 5),
        56: _t(F32, 3, 2),
    }, result.stdout
    assert _errors(result) == {
        60: ["bmm batch sizes disagree: 2 vs 1 (shapes (2, 3, 4) vs (1, 4, 5))  [numty-shape]"],
        61: ["matmul inner dimensions disagree: 4 vs 5  [numty-shape]"],
        62: [
            "boolean index did not match indexed array along axis 0; size of axis is 4 but size of "
            "corresponding boolean axis is 3 (shape (4, 5))  [numty-axis]"
        ],
        63: ["MaxPool2d spatial axis 0: output size would be 0 (< 1) (shape (1, 3, 2, 2))  [numty-shape]"],
        64: [
            "MaxPool2d spatial axis 0: padded input size 1 is smaller than effective kernel size 2 "
            "(shape (1, 3, 1, 5))  [numty-shape]"
        ],
        65: ["cat dimension 1 differs: 3 vs 4 (shapes (2, 3) vs (2, 4))  [numty-shape]"],
        66: [
            "call-site shape conflict for 'd': 4 (argument 'x', axis 1) vs 3 (argument 'keys', axis 1)  "
            "[numty-callsite]"
        ],
        67: ['Unexpected keyword argument "scael" for "forward" of "Scores"; did you mean "scale"?  [call-arg]'],
        68: ["Linear expects last dimension 4, got 5 (shape (3, 5))  [numty-shape]"],
    }, result.stdout
    assert _script(path)[-1] == "torch.Size([3, 2])"


def test_batch_sizes_of_bmm(tmp_path: Path) -> None:
    """Two names are two sizes for `numty-names` only. `matmul` broadcasts them, so its result has neither."""
    path = FIXTURES / "bmm_batches.py"
    result = _mypy(tmp_path, path)
    errors = _errors(result)
    assert {line: [text.rsplit("[", 1)[1] for text in texts] for line, texts in errors.items()} == {
        12: ["numty-names]"], 20: ["numty-names]", "return-value]"], 24: ["numty-names]", "return-value]"],
    }, result.stdout
    assert "tuple[b, t, k]" in errors[20][1] and "tuple[?U@24, t, k]" in errors[24][1], result.stdout
    assert _reveals(result) == {29: _t(F32, "c", "t", "k"), 31: _t(F32, "?U@30", "t", "t")}, result.stdout
    assert _script(path) == ["torch.Size([3, 2, 5])", "torch.Size([3, 2, 5])", "RuntimeError"]


def test_a_tensor_put_in_a_container_of_several_dtypes_or_ranks(tmp_path: Path) -> None:
    """The joined type of the first items, a tensor of dtype `object`, is not asked of a new one."""
    path = FIXTURES / "mixed_containers.py"
    result = _mypy(tmp_path, path)
    errors = _errors(result)
    assert list(errors) == [20, 21, 23], result.stdout
    assert 'target has type "Tensor[Any, Any]"' in errors[20][0], result.stdout
    assert 'incompatible type "str"' in errors[21][0], result.stdout
    assert "[arg-type]" in errors[23][0], result.stdout
    assert _script(path) == ["['k', 'mask', 'v', 'w', 'x', 'y'] 5 3"]


def test_a_second_batch_of_tensors_of_several_dtypes(tmp_path: Path) -> None:
    """No array is a tensor of dtype `object`, so that type of the first items takes the tensors of a second display."""
    path = FIXTURES / "mixed_containers_again.py"
    result = _mypy(tmp_path, path)
    errors = _errors(result)
    assert list(errors) == [25, 27, 29], result.stdout
    assert "[arg-type]" in errors[25][0] and "[dict-item]" in errors[27][0] and "[list-item]" in errors[29][0]
    assert [len(errors[line]) for line in errors] == [1, 1, 1], result.stdout
    assert _script(path) == [
        "2 torch.Size([4, 5]) torch.Size([3]) 4 ['mask', 'x', 'y'] 3",
    ]


def test_layers_that_are_replaced_or_changed(tmp_path: Path) -> None:
    """A layer that is bound twice, a `Sequential` that is changed, and a layer that is one of two."""
    path = FIXTURES / "replaced_layers.py"
    result = _mypy(tmp_path, path)
    assert _errors(result) == {
        82: ["Linear expects last dimension 4, got 5 (shape (b, 5))  [numty-shape]"],
        83: ["Linear expects last dimension 4, got 5 (shape (b, 5))  [numty-shape]"],
        85: ["Linear expects last dimension 4, got 5 (shape (b, 5))  [numty-shape]"],
        87: [
            f"Linear expects last dimension {size}, got {given} (shape (3, {given}))  [numty-shape]"
            for size in (4, 16) for given in (7, 8)
        ],
        91: ["Linear expects last dimension 4, got 5 (shape (b, 5))  [numty-shape]"],
        93: ["Linear expects last dimension 2, got 5 (shape (b, 5))  [numty-shape]"],
    }, result.stdout
    assert _script(path) == [
        "torch.Size([3, 2]) torch.Size([2, 3])", "torch.Size([3, 2])", "torch.Size([3, 5])", "torch.Size([1, 3])",
        "torch.Size([1, 6])", "torch.Size([1, 7])", "torch.Size([2, 5])",
    ]


def test_layers_of_one_name_in_several_classes(tmp_path: Path) -> None:
    """`t.fc = nn.Linear(...)` in a function counts for the class of `t`, and for no other class of the file."""
    path = FIXTURES / "layers_of_other_classes.py"
    result = _mypy(tmp_path, path)
    lines = path.read_text().splitlines()
    marked = {i: line.partition("# E: ")[2] for i, line in enumerate(lines, 1) if "# E: " in line}
    errors = _errors(result)
    assert {line: [text.partition("  [")[2].rstrip("]") for text in found] for line, found in errors.items()} == {
        line: [code] for line, code in marked.items()
    }, result.stdout
    assert _script(path) == [
        "torch.Size([3, 7])", "torch.Size([3, 3])", "torch.Size([3, 2])", "torch.Size([3, 4])",
    ]


def test_a_layer_that_is_set_again_and_is_the_same(tmp_path: Path) -> None:
    """`net = net.to(device)`, one constructor in two branches, a parameter of the same sizes, and two names alike."""
    path = FIXTURES / "layers_set_again.py"
    result = _mypy(tmp_path, path)
    linear = "Linear expects last dimension 4, got 5 (shape (3, 5))  [numty-shape]"
    errors = _errors(result)
    assert "[assignment]" in errors.pop(59)[0], result.stdout
    assert errors == {
        54: [linear],
        55: [linear],
        56: [linear],
        57: ["broadcast shapes disagree at trailing axis 0: 4 vs 5 (shapes (4,) vs (3, 5))  [numty-broadcast]"],
        58: [linear, '"None" not callable  [misc]'],
        62: [linear],
    }, result.stdout
    assert _script(path) == [
        "torch.Size([3, 2]) torch.float64",
        "torch.Size([2, 4]) torch.Size([2, 4]) torch.Size([3, 4]) torch.Size([3])",
    ]


def test_a_layer_that_is_cast_in_place(tmp_path: Path) -> None:
    """`e.half()` changes `e` too: its dtype is unknown, and its sizes stay."""
    path = FIXTURES / "layers_cast_in_place.py"
    result = _mypy(tmp_path, path)
    errors = _errors(result)
    assert list(errors) == [30, 31, 32, 33], result.stdout
    assert "[numty-shape]" in errors[30][0] and "[assignment]" in errors[31][0], result.stdout
    assert "[numty-shape]" in errors[32][0] and "[assignment]" in errors[33][0], result.stdout
    assert _script(path) == ["torch.float16 torch.float64 torch.float64"]


def test_a_layer_that_is_set_again_with_other_settings(tmp_path: Path) -> None:
    """The device, a dropout rate and an `eps` are not in the type of a layer. Its sizes are, and one that differs in
    the dtype or the bias keeps them."""
    path = FIXTURES / "layers_set_again_settings.py"
    result = _mypy(tmp_path, path)
    linear = "Linear expects last dimension 4, got 5 (shape (3, 5))  [numty-shape]"
    errors = _errors(result)
    assert errors == {
        51: [linear],
        52: [linear],
        54: [linear],
        55: [linear],
        56: [linear],
        57: ["LayerNorm expects last dimension 4, got 5 (shape (3, 5))  [numty-shape]"],
        58: ["BatchNorm1d expects channel dimension (axis 1) 4, got 5 (shape (3, 5))  [numty-shape]"],
        63: [linear],
        73: ["Linear expects last dimension 12, got 6 (shape (b, 6))  [numty-shape]"],
    }, result.stdout
    assert _script(path) == ["torch.Size([3, 8]) torch.Size([3, 9]) torch.float64 True", "torch.Size([2, 3])"]


def test_layer_parameters_after_a_cast_and_without_affine(tmp_path: Path) -> None:
    """`half`, `double`, `float` and `to` give the parameters a dtype, and `affine=False` gives none."""
    path = FIXTURES / "layer_parameters.py"
    result = _mypy(tmp_path, path)
    assert _reveals(result) == {
        16: _t(F64, 3, 3),
        17: _t(F64, 4, 3, 1, 1),
        18: _t(F32, 4, 8),
        19: _t("Any", 4, 8),
        20: '"None"',
        21: '"None"',
        22: _t(F32, 8),
        23: '"None"',
        24: _t(F32, 8),
        25: '"None"',
        26: _t(F32, 6),
        27: '"None"',
    }, result.stdout
    assert _errors(result) == {
        31: ["LayerNorm expects last dimension 8, got 7 (shape (2, 7))  [numty-shape]"],
        32: ["Linear expects last dimension 8, got 5 (shape (3, 5))  [numty-shape]"],
    }, result.stdout
    assert _script(path) == ["torch.float16 torch.float64 torch.float64", "None None", "None None"]


def test_members_of_one_union_variable_pair(tmp_path: Path) -> None:
    result = _mypy(tmp_path, FIXTURES / "union_one_source.py")
    assert list(_errors(result)) == [20], result.stdout
    assert _reveals(result) == {17: f'"{_t(F32, "N-1", "N-1")[1:-1]} | {_t(F32, "N", "N")[1:-1]}"'}, result.stdout


def test_a_result_narrowed_to_a_subclass(tmp_path: Path) -> None:
    """mypy does not narrow the stubs' plain tensor, which `map(torch.tanh, xs)` gave."""
    path = FIXTURES / "narrowed_results.py"
    result = _mypy(tmp_path, path)
    errors = _errors(result)
    assert set(errors) == {36}, result.stdout
    assert '"Tensor[Any, Any]" has no attribute "kind"' in errors[36][0], result.stdout
    assert _script(path) == ["['mask', 'mask', 'mask', 'mask']", "torch.Size([2])"]


def test_members_of_two_union_variables_keep_each_pair(tmp_path: Path) -> None:
    result = _mypy(tmp_path, FIXTURES / "union_two_choices.py")
    assert set(_errors(result)) == {23, 24}, result.stdout
    assert _reveals(result) == {
        15: f'"{_t(F32, "D", "N")[1:-1]} | {_t(F32, "N")[1:-1]}"',
        17: _t(F32, "D", "N"),
    }, result.stdout
