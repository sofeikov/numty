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
    ],
)
def test_call_sites(argument: str, expected: str | None) -> None:
    """A call that states an unknown element type does not decide the parameter's."""
    src = f"import numpy as np\nDT = np.float32\n\ndef f(q):\n    return q * 2\n\nf({argument})\n"
    found = _function(src, None)
    assert (None if found is None or "q" not in found.params else found.params["q"].head) == expected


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
