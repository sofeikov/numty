"""numty_infer reads the element type that a call states with ``dtype=`` (issue 606).

Where the library is installed, the function also runs, and the array it
returns must have the inferred element type.
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from numty_infer import infer_source

_HEADS = {
    "F16": "float16", "F32": "float32", "F64": "float64", "I8": "int8", "I32": "int32", "I64": "int64",
    "U32": "uint32", "Bool": "bool",
    "C64": "complex64", "C128": "complex128",
}
_UNKNOWN = "no annotation"


def _function(src: str, default_dtype: str | None, name: str = "f") -> Any:
    return next((fn for fn in infer_source(src, default_dtype=default_dtype).functions if fn.name == name), None)


def _head(src: str, default_dtype: str | None) -> str:
    found = _function(src, default_dtype)
    return _UNKNOWN if found is None or found.returns is None else found.returns.head


_NUMPY = [
    # By name and by position, for functions and methods.
    ("np.sum(x, axis=0, dtype=np.float32)", "F32"),
    ("np.sum(x, 0, np.float32)", "F32"),
    ("x.sum(axis=0, dtype=np.float32)", "F32"),
    ("x.sum(0, np.float32)", "F32"),
    ("np.mean(x, axis=1, dtype=np.float32)", "F32"),
    ("np.std(x, axis=0, dtype=np.float32)", "F32"),
    ("np.prod(x, axis=0, dtype=np.float32)", "F32"),
    ("np.cumsum(x, axis=0, dtype=np.float32)", "F32"),
    ("x.cumsum(0, np.float32)", "F32"),
    ("np.exp(x, dtype=np.float32)", "F32"),
    ("np.add(x, x, dtype=np.float32)", "F32"),
    ("np.matmul(x, x.T, dtype=np.float32)", "F32"),
    ("np.concatenate([x, x], dtype=np.float32)", "F32"),
    ("np.stack([x, x], dtype=np.float32)", "F32"),
    ("np.zeros(x.shape[0], np.float32)", "F32"),
    ("np.zeros(x.shape[0], dtype=np.float32)", "F32"),
    ("np.full((3, 4), 1.0, np.float32)", "F32"),
    # The ways to write an element type.
    ("np.sum(x, axis=0, dtype='float32')", "F32"),
    ("np.sum(x, axis=0, dtype='f4')", "F32"),
    ("np.sum(x, axis=0, dtype='<f4')", "F32"),
    ("np.sum(x, axis=0, dtype=np.dtype('f4'))", "F32"),
    ("np.sum(x, axis=0, dtype=np.single)", "F32"),
    ("np.sum(x, axis=0, dtype=y.dtype)", "F32"),
    ("np.sum(x, axis=0, dtype=float)", "F64"),
    ("np.sum(x, axis=0, dtype=None)", "F64"),
    ("x.astype(int)", "I64"),
    ("x.astype('f4')", "F32"),
    ("np.isnan(x)", "Bool"),
    ("x + np.zeros(x.shape[1], np.float32)", "F64"),
    # An element type that cannot be read gives no annotation.
    ("np.sum(x, axis=0, dtype=DT)", _UNKNOWN),
    ("np.zeros(x.shape[0], DT)", _UNKNOWN),
    ("x.astype(DT)", _UNKNOWN),
    ("x + x.astype(DT)", _UNKNOWN),
    ("np.exp(x.astype(DT))", _UNKNOWN),
    ("np.sum(x, axis=0, dtype=np.longdouble)", _UNKNOWN),
    ("np.std(x, axis=0, dtype=np.complex64)", _UNKNOWN),
    # `numty` has no complex heads.
    ("x.astype(complex)", _UNKNOWN),
    ("x.astype('complex64')", _UNKNOWN),
    ("np.abs(x.astype(np.complex64))", _UNKNOWN),
    ("x.astype(np.complex64) * x", _UNKNOWN),
]


@pytest.mark.parametrize("expr, expected", _NUMPY)
def test_numpy(expr: str, expected: str) -> None:
    src = (
        "import numpy as np\nfrom numty import F32, F64\nDT = np.float32\n\n"
        f'def f(x: F64["N K"], y: F32["N"]):\n    return {expr}\n'
    )
    assert _head(src, "F64") == expected
    scope: dict[str, Any] = {}
    exec(src, scope)
    out = scope["f"](np.ones((3, 4)), np.ones(3, np.float32))
    if expected != _UNKNOWN:
        assert str(out.dtype) == _HEADS[expected]


_TORCH = [
    ("x.sum(dim=0, dtype=torch.float64)", "F64"),
    ("torch.softmax(x, dim=-1, dtype=torch.float64)", "F64"),
    ("torch.zeros(n, k, dtype=torch.int64)", "I64"),
    ("x.to(torch.float64)", "F64"),
    ("x.to('cpu', dtype=torch.float16)", "F16"),
    ("x.type(torch.float64)", "F64"),
    ("x.half()", "F16"),
    ("x.to('cpu')", "F32"),
    ("x.to(x.device)", "F32"),
    ("x.to(torch.device('cpu'))", "F32"),
    ("x.to('cpu', torch.float64)", "F64"),
    ("x.to(x.device, torch.float64)", "F64"),
    ("x.to(torch.float64, True)", "F64"),
    ("x.to(torch.zeros(3, dtype=torch.float64))", _UNKNOWN),
    ("torch.softmax(x, -1, torch.float64)", "F64"),
    ("torch.log_softmax(x, -1, torch.float64)", "F64"),
    ("x.softmax(-1, torch.float64)", "F64"),
    ("F.softmax(x, -1, 3, torch.float64)", "F64"),
    ("F.softmax(x, -1)", "F32"),
    ("x.to(torch.cfloat)", "C64"),
    ("x.to(torch.cfloat).abs()", "F32"),
    ("torch.abs(x.to(torch.cfloat))", "F32"),
    ("x.to(torch.cfloat).std(0)", "F32"),
    ("x.to(torch.cfloat) * x.float()", "C64"),
    ("x.to(torch.cfloat) * 2", "C64"),
    ("x.to(torch.cfloat) / 2", "C64"),
    ("x.to(torch.cfloat) * x.to(torch.cdouble)", "C128"),
    ("x.to(DT)", _UNKNOWN),
    ("x.to('cpu', DT)", _UNKNOWN),
    ("x.to(dtype=DT)", _UNKNOWN),
    ("x.sum(dim=0, dtype=DT)", _UNKNOWN),
]
_JAX = [
    ("x.sum(0, jnp.float16)", "F16"),
    ("jnp.zeros((n, k), jnp.int32)", "I32"),
    ("x.astype(x.dtype) + jnp.zeros((n, k), x.dtype)", "F32"),
    # 32 bits, unless a setting that can be in another file says 64.
    ("x.sum(0, jnp.float64)", _UNKNOWN),
    ("jnp.zeros((n, k), dtype=jnp.int64)", _UNKNOWN),
    ("x.astype(jnp.complex64)", _UNKNOWN),
    ("x.astype(jnp.bfloat16)", _UNKNOWN),
]
_MLX = [
    ("mx.zeros((n, k), mx.int32)", "I32"),
    ("x.astype(mx.float16)", "F16"),
    ("mx.sum(x, 0, True)", "F32"),
    ("mx.abs(x.astype(mx.complex64))", "F32"),
    ("x.astype(mx.complex64) * x.astype(mx.float32)", "C64"),
    ("x.astype(DT)", _UNKNOWN),
    # A sum of small integers has 32 bits.
    ("mx.vecdot(x.astype(mx.int8), x.astype(mx.int8))", "I32"),
    ("mx.vecdot(x.astype(mx.int16), x.astype(mx.uint8))", "I32"),
    ("mx.vecdot(x.astype(mx.uint8), x.astype(mx.uint8))", "U32"),
    ("mx.vecdot(x.astype(mx.bool_), x.astype(mx.bool_))", "I32"),
    ("mx.vecdot(x.astype(mx.int64), x.astype(mx.int8))", "I64"),
    ("mx.vecdot(x, x.astype(mx.int8))", "F32"),
    ("mx.outer(x[0].astype(mx.int8), x[0].astype(mx.int8))", "I8"),
]
_IMPORTS = {
    "torch": "import torch\nimport torch.nn.functional as F\nDT = torch.float64\n",
    "jax": "import jax.numpy as jnp\n",
    "mlx.core": "import mlx.core as mx\nDT = mx.float16\n",
}


@pytest.mark.filterwarnings("ignore:Explicitly requested dtype")
@pytest.mark.parametrize(
    "library, expr, expected",
    [
        *(("torch", *case) for case in _TORCH),
        *(("jax", *case) for case in _JAX),
        *(("mlx.core", *case) for case in _MLX),
    ],
)
def test_other_libraries(library: str, expr: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    src = f"{_IMPORTS[library]}\ndef f(x):\n    n, k = x.shape\n    return {expr}\n"
    assert _head(src, "F32") == expected
    try:
        module = importlib.import_module("jax.numpy" if library == "jax" else library)
    except ImportError:
        return
    if library == "jax" and importlib.import_module("jax").config.jax_enable_x64:
        return
    scope: dict[str, Any] = {}
    exec(src, scope)
    out = scope["f"](module.ones((3, 4), dtype=module.float32))
    if expected != _UNKNOWN:
        assert str(out.dtype).split(".")[-1] == _HEADS[expected]


@pytest.mark.parametrize(
    "argument, expected",
    [
        ("np.zeros(3)", "F64"),
        ("np.zeros(3, np.float32)", "F32"),
        ("np.zeros(3, dtype='f4')", "F32"),
        ("np.full(3, 1.0, np.float32)", "F32"),
        ("np.arange(3, dtype=np.int32)", "I32"),
        ("np.zeros(3).astype('f4')", "F32"),
        ("np.zeros(3).astype(dtype=np.float32)", "F32"),
        ("np.linspace(0, 1, 5, True, False, np.float32)", "F32"),
        ("np.zeros(3, dtype=complex)", None),
        ("np.zeros(3, dtype=DT)", None),
        ("np.zeros(3, DT)", None),
        ("np.zeros(3).astype(DT)", None),
        # The arguments decide the type of `arange` and `full`.
        ("np.arange(3)", "I64"),
        ("np.arange(len(w))", "I64"),
        ("np.arange(w.shape[0], 9, 2)", "I64"),
        ("np.arange(count)", "I64"),
        ("np.arange(3.0)", "F64"),
        ("np.arange(0, 1, 0.1)", "F64"),
        ("np.arange(0, stop=1, step=STEP)", "F64"),
        ("np.arange(0, 1, unread)", None),
        ("np.arange(count / 2)", "F64"),
        ("np.arange(unread / 2)", None),
        ("np.arange(w.max())", None),
        ("np.full(3, 1)", "I64"),
        ("np.full(3, -1)", "I64"),
        ("np.full(3, -1.5)", "F64"),
        ("np.full(3, 1 + 2)", "I64"),
        ("np.full(3, np.nan)", "F64"),
        ("np.full(3, not 1)", "Bool"),
        ("np.full(3, STEP)", "F64"),
        ("np.full(3, 1j)", None),
        ("np.full(3, unread)", None),
        ("np.full(3, np.arange(3))", None),
        # Masks, and parts of arrays.
        ("w[:, 0]", "F64"),
        ("w[:, 0] > 0", "Bool"),
        ("2 <= np.arange(3)", "Bool"),
        ("np.arange(3) % 2 == 0", "Bool"),
        ("(w[:, 0] > 0) & (w[:, 1] < 2)", "Bool"),
        ("np.arange(3) & 1", None),
        ("np.isfinite(w[:, 0])", "Bool"),
        ("np.isfinite(unread)", "Bool"),
        ("~np.isnan(w).any(axis=1)", "Bool"),
        ("np.logical_and(w[:, 0] > 0, unread)", "Bool"),
        ("-np.arange(3)", "I64"),
        ("w[0] > unread[:2]", "Bool"),
        ("unread > 0", None),
    ],
)
def test_call_sites(argument: str, expected: str | None) -> None:
    """A call that states an unknown element type does not decide the parameter's."""
    src = (
        "import numpy as np\nDT = np.float32\nSTEP = 0.5\n\ndef f(q):\n    (n,) = q.shape\n    return q * 2\n\n"
        f"def main(count: int, unread):\n    w = np.ones((3, 2))\n    f({argument})\n"
    )
    found = _function(src, None)
    assert (None if found is None or "q" not in found.params else found.params["q"].head) == expected
    if expected is not None:
        scope: dict[str, Any] = {"np": np, "DT": np.float32, "STEP": 0.5, "w": np.ones((3, 2)), "count": 3}
        assert eval(argument, scope | {"unread": np.ones(3)}).dtype == _HEADS[expected]


@pytest.mark.parametrize("library, argument, expected", [
    ("jax.numpy", "arange(4)", "I32"),
    ("jax.numpy", "arange(4.0)", "F32"),
    ("jax.numpy", "full((4,), -1)", "I32"),
    ("torch", "arange(4)", "I64"),
    ("torch", "arange(0, 1, 0.5)", "F32"),
    ("torch", "arange(0, end=1, step=0.5)", "F32"),
    ("torch", "full((4,), -1)", "I64"),
    ("torch", "full((4,), 1.5)", "F32"),
    ("torch", "ones(4).isnan()", "Bool"),
    ("torch", "ones(4).gt(0)", "Bool"),
    ("mlx.core", "arange(4)", "I32"),
    ("mlx.core", "arange(4.0)", "F32"),
    ("mlx.core", "full((4,), -1)", "I32"),
])
def test_call_sites_of_other_libraries(library: str, argument: str, expected: str) -> None:
    src = f"import {library} as xp\n\ndef f(q):\n    return q * 2\n\nf(xp.{argument})\n"
    assert _function(src, None).params["q"].head == expected
    module = pytest.importorskip(library)
    if library == "jax.numpy" and importlib.import_module("jax").config.jax_enable_x64:
        return
    assert str(eval(f"xp.{argument}", {"xp": module}).dtype).split(".")[-1] == _HEADS[expected]


@pytest.mark.parametrize("calls, expected", [
    (("np.ones(3, np.int64)", "np.ones(3, np.float32)"), None),
    (("np.arange(3)", "np.ones(3) > 0"), None),
    (("np.arange(3)", "np.isfinite(y)"), None),
    (("np.ones(3)", "np.ones(3, np.float32)"), "Floating"),
    (("np.ones(3, DT)",), "F64"),  # the type is not known, and the default says it
    # `numty` has no head for complex numbers.
    (("np.ones(3, np.complex128)",), None),
    (("np.ones(3, np.complex128)", "np.arange(3)"), None),
    (("np.ones(3, 'complex64')", "np.ones(3, complex)"), None),
    (("np.ones(3).astype(complex)", "np.ones(3)"), None),
    (("np.abs(np.ones(3, np.complex128))", "np.ones(3)"), "F64"),
])
def test_calls_with_other_types(calls: tuple[str, ...], expected: str | None) -> None:
    """The default type is not for a parameter whose calls give types that no head fits."""
    src = (
        "import numpy as np\n\ndef f(q, r):\n    (n,) = q.shape\n    (m,) = r.shape\n    return r * 2\n\n"
        "def main(y, DT):\n" + "".join(f"    f({call}, np.ones(4))\n" for call in calls)
    )
    found = _function(src, "F64")
    assert (found.params["q"].head if "q" in found.params else None) == expected
    assert found.params["r"].head == found.returns.head == "F64"


@pytest.mark.parametrize("types, expected", [
    (("complex64",), "C64"), (("complex64", "complex128"), None), (("complex128", "float64"), None),
])
def test_calls_with_complex_tensors(types: tuple[str, ...], expected: str | None) -> None:
    calls = "".join(f"f(torch.zeros(3, dtype=torch.{name}))\n" for name in types)
    found = _function(f"import torch\n\ndef f(q):\n    return q * 2\n\n{calls}", "F32")
    assert (found.params["q"].head if "q" in found.params else None) == expected


def test_calls_with_other_types_alone() -> None:
    src = "import numpy as np\n\ndef f(q):\n    return q * 2\n\nf(np.arange(3))\nf(np.ones(3))\n"
    assert _function(src, "F64").skipped_reason == "the calls give parameter 'q' the types F64, I64"


@pytest.mark.parametrize("calls, expected", [
    ("f(jnp.tanh(y))", "jax"),
    ("h = jnp.tanh(y) * 2\n    f(h)", "jax"),
    ("f(jax.nn.relu(y))", "jax"),
    ("jax.lax.map(f, y)", "jax"),
    ("f(np.tanh(y))", "numpy"),
    ("f(jnp.tanh(y))\n    f(np.tanh(y))", "numpy"),
    ("f(jnp.shape(y))", "numpy"),
    ("f(y)", "numpy"),
])
def test_library_of_an_argument_that_is_not_read(calls: str, expected: str) -> None:
    src = (
        "import jax\nimport jax.numpy as jnp\nimport numpy as np\n\n"
        f"def f(x):\n    n, d = x.shape\n    return x - x.mean(axis=0)\n\ndef main(y):\n    {calls}\n"
    )
    assert _function(src, "F32").library == expected
    # What the body calls comes first.
    assert _function(src.replace("x.mean(", "np.mean(x, "), "F32").library == "numpy"


@pytest.mark.parametrize("cast, expected", [
    ("to(torch.float64)", "F64"),
    ("to('cpu', torch.float64)", "F64"),
    ("to(dtype=torch.float64)", "F64"),
    ("type(torch.float64)", "F64"),
    ("to('cpu')", "F32"),
    ("to(DT)", None),
])
def test_call_sites_with_a_torch_cast(cast: str, expected: str | None) -> None:
    src = f"import torch\nDT = torch.float64\n\ndef f(q):\n    return q * 2\n\nf(torch.zeros(3).{cast})\n"
    found = _function(src, None)
    assert (None if found is None or "q" not in found.params else found.params["q"].head) == expected


@pytest.mark.parametrize("setting", [
    "from numty.jax import F64",
    "import jax\njax.config.update('jax_enable_x64', True)",
])
def test_jax_with_64_bits(setting: str) -> None:
    src = f"{setting}\nimport jax.numpy as jnp\n\ndef f(x):\n    n, k = x.shape\n    return x.sum(0, jnp.float64)\n"
    assert _head(src, "F64") == "F64"


@pytest.mark.parametrize("layer, expected", [
    ("Linear(4, 5)", "F32"),
    ("Linear(4, 5, dtype=torch.float64)", "F64"),
    ("Linear(4, 5, True, None, torch.float64)", "F64"),
    ("Linear(4, 5, True, None, None)", "F32"),
])
def test_layers(layer: str, expected: str) -> None:
    src = (
        "import torch\nfrom torch import nn\nfrom numty.torch import F32, F64\n\n"
        f"class A(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.l = nn.{layer}\n\n"
        f"    def forward(self, x: {expected}['N 4']):\n        return self.l(x)\n"
    )
    found = _function(src, None, "forward")
    assert found.returns.head == expected


@pytest.mark.parametrize("library, given, expected", [
    ("torch", "F64", "F64"),
    ("torch", "F16", "F16"),
    ("torch", "F32", "F32"),
    ("torch", "I64", "F32"),  # PyTorch raises
    ("mlx", "F16", "F32"),  # MLX takes another type than the one of the weights
])
def test_the_type_of_a_linear_layer(library: str, given: str, expected: str) -> None:
    """``net.double()`` is not seen, and the input has the type of the weights."""
    module, method = ("torch", "forward") if library == "torch" else ("mlx", "__call__")
    src = (
        f"import {module}\nimport {module}.nn as nn\nfrom numty.{library} import {given}\n\n"
        "class A(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
        "        self.a = nn.Linear(4, 5)\n        self.b = nn.Linear(5, 6)\n\n"
        f"    def {method}(self, x: {given}['N 4']):\n        return self.b(self.a(x) * 2)\n"
    )
    assert _function(src, None, method).returns.head == expected
