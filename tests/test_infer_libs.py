"""Tests for JAX, PyTorch, mixed-library, and expanded op coverage in numty_infer."""
from __future__ import annotations

import ast
import itertools
from pathlib import Path

import pytest

from numty_infer import infer_repo, infer_source, render_stub
from numty_infer._cli import verify_source
from numty_infer._guards import guard_for_source

# ---------------------------------------------------------------------------
# JAX (pure AST + shaperules — runs without JAX installed)
# ---------------------------------------------------------------------------


def test_jax_jit_mlp_infers_numty_jax_f32() -> None:
    src = """\
import jax
import jax.numpy as jnp


@jax.jit
def forward(x, w, b):
    return jax.nn.relu(x @ w + b)


def run():
    return forward(jnp.zeros((8, 4)), jnp.zeros((4, 2)), jnp.zeros((2,)))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.name == "forward")
    assert fn.library == "jax"
    assert fn.params["x"].head == "F32"
    assert fn.params["w"].head == "F32"
    assert fn.params["b"].head == "F32"
    assert fn.returns is not None and fn.returns.head == "F32"
    assert fn.params["x"].dims[1] == fn.params["w"].dims[0]
    assert fn.params["w"].dims[1] == fn.params["b"].dims[0]
    assert fn.returns.dims == (fn.params["x"].dims[0], fn.params["w"].dims[1])
    assert "from numty.jax import F32" in res.source_out
    ast.parse(res.source_out)


def test_jax_full_reduction_returns_0d_array() -> None:
    src = """\
import jax
import jax.numpy as jnp


@jax.jit
def loss(logits):
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.sum(probs)


def run(key):
    return loss(jax.random.normal(key, (8, 10)))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.name == "loss")
    assert fn.library == "jax"
    assert fn.params["logits"].head == "F32"
    assert len(fn.params["logits"].dims) == 2
    assert fn.returns is not None
    assert fn.returns.format() == "F32[()]"
    assert "from numty.jax import F32" in res.source_out


def test_jax_argmax_uses_i32_not_intp() -> None:
    src = """\
import jax.numpy as jnp


def predict(logits):
    b, c = logits.shape
    return jnp.argmax(logits, axis=1)
"""
    res = infer_source(src, default_dtype="F32")
    fn = next(f for f in res.functions if f.name == "predict")
    assert fn.library == "jax"
    assert fn.returns is not None
    assert fn.returns.head == "I32"
    assert "Intp" not in res.source_out
    assert "from numty.jax import F32, I32" in res.source_out


def test_jax_refine_replaces_bare_jax_array() -> None:
    src = """\
import jax
import jax.numpy as jnp


def scale(x: jax.Array, w: jax.Array) -> jax.Array:
    return x @ w


def run():
    return scale(jnp.zeros((8, 4)), jnp.zeros((4, 2)))
"""
    res = infer_source(src, refine=True)
    fn = next(f for f in res.functions if f.name == "scale")
    assert fn.library == "jax"
    assert fn.params["x"].head == "F32"
    assert "jax.Array" not in res.source_out.split("def run")[0]
    assert "from numty.jax import F32" in res.source_out


def test_jax_stub_imports_from_numty_jax() -> None:
    src = """\
import jax
import jax.numpy as jnp


@jax.jit
def step(x, w):
    return x @ w


def run():
    return step(jnp.zeros((4, 3)), jnp.zeros((3, 2)))
"""
    res = infer_source(src)
    stub = render_stub(src, res.functions)
    assert "from numty.jax import F32" in stub
    assert "def step(" in stub


# ---------------------------------------------------------------------------
# PyTorch (pure AST + shaperules — runs without torch installed)
# ---------------------------------------------------------------------------


def test_torch_nn_module_forward_and_callsite() -> None:
    src = """\
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearReLU(nn.Module):
    def forward(self, x, w):
        return F.relu(x @ w)


def run():
    layer = LinearReLU()
    return layer(torch.randn(8, 4), torch.randn(4, 2))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.qualname == "LinearReLU.forward")
    assert fn.library == "torch"
    assert fn.params["x"].head == "F32"
    assert fn.params["w"].head == "F32"
    assert fn.params["x"].dims[1] == fn.params["w"].dims[0]
    assert fn.returns is not None
    assert fn.returns.dims == (fn.params["x"].dims[0], fn.params["w"].dims[1])
    assert "from numty.torch import F32" in res.source_out
    ast.parse(res.source_out)


def test_torch_view_permute_transpose_cat_flatten_and_dim_kwargs() -> None:
    src = """\
import torch


def attention_proj(x):
    b, t, d = x.size()
    y = x.view(b, t, 4, -1).permute(0, 2, 1, 3)
    return y.transpose(1, 2)


def flatten_batch(img):
    b, c, h, w = img.size()
    return img.flatten(1)


def concat_and_pool(a, b):
    x = torch.cat([a, b], dim=1)
    return x.sum(dim=-1, keepdim=True)


def run():
    concat_and_pool(torch.zeros(4, 3, 5), torch.zeros(4, 2, 5))
"""
    res = infer_source(src, default_dtype="F32")
    by_name = {f.name: f for f in res.functions}

    att = by_name["attention_proj"]
    assert att.library == "torch"
    assert att.params["x"].dims == ("b", "t", "d")
    assert att.returns is not None
    assert att.returns.dims[:2] == ("b", "t")
    assert att.returns.dims[2] == "4"
    assert any("d % 4 == 0" in g for g in att.guard_notes)

    flat = by_name["flatten_batch"]
    assert flat.library == "torch"
    assert flat.params["img"].dims == ("b", "c", "h", "w")
    assert flat.returns is not None
    assert flat.returns.dims == ("b", "int")

    pool = by_name["concat_and_pool"]
    assert pool.library == "torch"
    assert pool.params["a"].dims[0] == pool.params["b"].dims[0]
    assert pool.params["a"].dims[2] == pool.params["b"].dims[2]
    assert pool.returns is not None
    assert pool.returns.dims[2] == "1"
    assert "+" in pool.returns.dims[1]


def test_torch_squeeze_dialect_is_noop_on_symbolic_axis() -> None:
    src = """\
import torch


def maybe_squeeze(x):
    b, c = x.size()
    return x.squeeze(1)
"""
    res = infer_source(src, default_dtype="F32")
    fn = next(f for f in res.functions if f.name == "maybe_squeeze")
    assert fn.library == "torch"
    # In PyTorch, squeeze(1) does NOT require axis 1 to equal 1 (unlike NumPy).
    assert fn.params["x"].dims == ("b", "c")
    # But the result has one axis less where the size is 1.
    assert fn.returns is None


def test_torch_expand_takes_size_one() -> None:
    src = """\
import torch


def grow(o):
    return o.expand(o.shape[0], 5) + 1


def row(x, b):
    return x + torch.broadcast_to(b, x.shape)


grow(torch.ones(4, 1))
row(torch.ones(4, 3), torch.ones(1))
"""
    res = infer_source(src)
    assert 'def grow(o: F32["n int"]) -> F32["n 5"]:' in res.source_out
    assert 'def row(x: F32["n m"], b: F32[int]) -> F32["n m"]:' in res.source_out
    assert res.functions[0].guard_notes == ("o.shape[1] == 5 or o.shape[1] == 1",)
    pytest.importorskip("torch")
    ok, diagnostics = verify_source(res.source_out)
    assert ok, diagnostics


def test_torch_full_reduction_and_argmax_and_casts() -> None:
    src = """\
import torch


def total_loss(x):
    b, c = x.size()
    return x.float().sum()


def top_class(logits):
    b, c = logits.size()
    return torch.argmax(logits, dim=-1)
"""
    res = infer_source(src, default_dtype="F32")
    by_name = {f.name: f for f in res.functions}
    assert by_name["total_loss"].returns is not None
    assert by_name["total_loss"].returns.format() == "F32[()]"
    assert by_name["top_class"].returns is not None
    assert by_name["top_class"].returns.head == "I64"
    assert "Intp" not in res.source_out


def test_torch_refine_replaces_bare_tensor() -> None:
    src = """\
import torch


def proj(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x @ w


def run():
    return proj(torch.randn(8, 4), torch.randn(4, 2))
"""
    res = infer_source(src, refine=True)
    fn = next(f for f in res.functions if f.name == "proj")
    assert fn.library == "torch"
    assert "torch.Tensor" not in res.source_out.split("def run")[0]
    assert "from numty.torch import F32" in res.source_out


def test_torch_stub_imports_from_numty_torch() -> None:
    src = """\
import torch


def proj(x, w):
    return x @ w


def run():
    return proj(torch.randn(8, 4), torch.randn(4, 2))
"""
    res = infer_source(src)
    stub = render_stub(src, res.functions)
    assert "from numty.torch import F32" in stub


# ---------------------------------------------------------------------------
# Mixed-library file
# ---------------------------------------------------------------------------


def test_mixed_numpy_and_jax_in_one_file_qualifies_secondary() -> None:
    src = """\
import jax
import jax.numpy as jnp
import numpy as np


def np_step(x, w):
    return np.matmul(x, w)


@jax.jit
def jax_step(x, w):
    return jnp.matmul(x, w)


def run():
    np_step(np.zeros((4, 3)), np.zeros((3, 2)))
    jax_step(jnp.zeros((4, 3)), jnp.zeros((3, 2)))
"""
    res = infer_source(src)
    by_name = {f.name: f for f in res.functions}
    assert by_name["np_step"].library == "numpy"
    assert by_name["jax_step"].library == "jax"
    assert "from numty import F64" in res.source_out
    assert "import numty.jax as _numty_jax" in res.source_out
    assert "_numty_jax.F32[" in res.source_out
    ast.parse(res.source_out)


# ---------------------------------------------------------------------------
# Expanded ops & guard-and-raise
# ---------------------------------------------------------------------------


def test_expanded_ops_tile_repeat_vecdot_and_guard_raise() -> None:
    src = """\
import numpy as np


def tile_grid(x):
    m, n = x.shape
    return np.tile(x, (2, 3))


def upsample(x):
    m, n = x.shape
    return np.repeat(x, 2, axis=1)


def cosine_dot(a, b):
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("need 2d")
    return np.vecdot(a, b)


def guarded_diff(x):
    b, t = x.shape
    if t < 2:
        raise ValueError("need at least 2 steps")
    return np.diff(x, axis=1)
"""
    res = infer_source(src, default_dtype="F64")
    by_name = {f.name: f for f in res.functions}

    tg = by_name["tile_grid"]
    assert tg.returns is not None
    assert tg.returns.dims == ("2*m", "3*n")

    up = by_name["upsample"]
    assert up.returns is not None
    assert up.returns.dims == ("m", "2*n")

    vd = by_name["cosine_dot"]
    assert vd.complete is True
    assert vd.params["a"].dims[1] == vd.params["b"].dims[1]
    assert vd.returns is not None and len(vd.returns.dims) == 1

    gd = by_name["guarded_diff"]
    assert gd.complete is True
    assert gd.returns is not None
    assert gd.returns.dims == ("b", "t-1")
    # The `if t < 2: raise` guard already guarantees `t >= 2`, so no redundant guard note.
    assert not any("t >= 2" in g for g in gd.guard_notes)

    ok, out = verify_source(res.source_out)
    assert ok, f"mypy rejected inferred output:\n{res.source_out}\n{out}"


# ---------------------------------------------------------------------------
# Real end-to-end mypy verification with JAX & PyTorch (when installed)
# ---------------------------------------------------------------------------


def test_jax_e2e_multi_file_jit_harvest_and_bug_catch(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    (tmp_path / "layers.py").write_text(
        """\
import jax
import jax.numpy as jnp


@jax.jit
def linear(x, w, b):
    return jax.nn.relu(x @ w + b)
"""
    )
    (tmp_path / "train.py").write_text(
        """\
import jax.numpy as jnp
from layers import linear


def run():
    x = jnp.zeros((8, 4))
    w = jnp.zeros((4, 2))
    b = jnp.zeros((2,))
    return linear(x, w, b)
"""
    )
    repo_res = infer_repo([tmp_path], verify=True)
    assert repo_res.verified is True, f"verify failed: {[d.raw for d in repo_res.verify_diagnostics]}"
    layers_out = repo_res.files[(tmp_path / "layers.py").resolve()].source_out
    assert "from numty.jax import F32" in layers_out

    # Now introduce a bad call site (wrong inner dim) and ensure mypy catches it.
    buggy = (
        layers_out
        + "\n\ndef bad() -> object:\n    return linear(jnp.zeros((8, 4)), jnp.zeros((5, 2)), jnp.zeros((2,)))\n"
    )
    ok, _ = verify_source(buggy)
    assert not ok


def test_torch_e2e_multi_file_nn_module_harvest_and_bug_catch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    (tmp_path / "net.py").write_text(
        """\
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def forward(self, x, w):
        return F.relu(x @ w)
"""
    )
    (tmp_path / "run.py").write_text(
        """\
import torch
from net import Block


def run():
    block = Block()
    return block(torch.randn(8, 4), torch.randn(4, 2))
"""
    )
    repo_res = infer_repo([tmp_path], verify=True)
    assert repo_res.verified is True, f"verify failed: {[d.raw for d in repo_res.verify_diagnostics]}"
    net_out = repo_res.files[(tmp_path / "net.py").resolve()].source_out
    assert "from numty.torch import F32" in net_out

    buggy = net_out + "\n\ndef bad() -> object:\n    return Block()(torch.randn(8, 4), torch.randn(5, 2))\n"
    ok, _ = verify_source(buggy)
    assert not ok


# ---------------------------------------------------------------------------
# Stateful __init__ nn.Linear lowering (#559)
# ---------------------------------------------------------------------------


def test_infer_nn_linear_zero_callsites() -> None:
    src = """\
import torch
from torch import nn

IN_DIM = 784


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, 128)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        b, d = x.shape
        return self.fc2(self.act(self.fc1(x)))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.qualname == "MLP.forward")
    assert fn.library == "torch"
    assert fn.params["x"].format() == 'F32["b 784"]'
    assert fn.returns is not None and fn.returns.format() == 'F32["b 10"]'
    assert "from numty.torch import F32" in res.source_out


def test_infer_nn_linear_flatten_guard_and_constants() -> None:
    src = """\
import torch
from torch import nn


class Classifier(nn.Module):
    HIDDEN = 128

    def __init__(self) -> None:
        super().__init__()
        out_dim = 10
        self.hidden = nn.Linear(784, HIDDEN)
        self.out = nn.Linear(HIDDEN, out_dim)

    def forward(self, images):
        b, h, w = images.shape
        flat = images.flatten(1)
        return self.out(torch.relu(self.hidden(flat)))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.qualname == "Classifier.forward")
    assert fn.library == "torch"
    assert fn.params["images"].format() == 'F32["b h w"]'
    assert fn.returns is not None and fn.returns.format() == 'F32["b 10"]'
    assert any("784" in g for g in fn.guard_notes), fn.guard_notes


def test_infer_nn_linear_dynamic_and_weight_attr() -> None:
    src = """\
import torch
from torch import nn


class DynamicNet(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d, h)

    def forward(self, x):
        b, n = x.shape
        return self.fc(x)


class WeightReader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4, dtype=torch.float64)

    def forward(self, x):
        b, d = x.shape
        return x @ self.fc.weight.T + self.fc.bias
"""
    res = infer_source(src, default_dtype="F64")
    dyn = next(f for f in res.functions if f.qualname == "DynamicNet.forward")
    assert dyn.returns is None  # dynamic Linear degrades without guessing
    wr = next(f for f in res.functions if f.qualname == "WeightReader.forward")
    assert wr.params["x"].format() == 'F64["b 8"]'
    assert wr.returns is not None and wr.returns.format() == 'F64["b 4"]'


def test_infer_nn_linear_e2e_verify() -> None:
    pytest.importorskip("torch")
    src = """\
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        b, d = x.shape
        return self.fc2(torch.relu(self.fc1(x)))
"""
    res = infer_source(src)
    ok, out = verify_source(res.source_out)
    assert ok, f"mypy rejected inferred output:\n{res.source_out}\n{out}"
    # Passing wrong feature size to inferred MLP must now fail mypy.
    bad = res.source_out + "\n\nMLP()(torch.zeros(4, 100))\n"
    ok_bad, _ = verify_source(bad)
    assert not ok_bad


def test_infer_embedding_layernorm_flatten_softmax_block() -> None:
    src = """\
import torch
from torch import nn


class TokenHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(1000, 64)
        self.norm = nn.LayerNorm(64)
        self.proj = nn.Linear(64, 10)
        self.probs = nn.Softmax(dim=-1)

    def forward(self, ids):
        b, s = ids.shape
        return self.probs(self.proj(self.norm(self.emb(ids))))


class FlatHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(48, 5)

    def forward(self, x):
        b, c, h, w = x.shape
        return self.fc(self.flat(self.bn(x)))
"""
    res = infer_source(src)
    th = next(f for f in res.functions if f.qualname == "TokenHead.forward")
    assert th.params["ids"].format() == 'I64["b s"]'
    assert th.returns is not None and th.returns.format() == 'F32["b s 10"]'
    fh = next(f for f in res.functions if f.qualname == "FlatHead.forward")
    assert fh.params["x"].format() == 'F32["b 3 h w"]'
    assert fh.returns is not None and fh.returns.format() == 'F32["b 5"]'
    assert any("48" in g for g in fh.guard_notes) or any("16" in g for g in fh.guard_notes), fh.guard_notes


def test_infer_sequential_and_same_conv_block() -> None:
    src = """\
import torch
from torch import nn


class SeqMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        b, d = x.shape
        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        return self.stem(x)
"""
    res = infer_source(src)
    mlp = next(f for f in res.functions if f.qualname == "SeqMLP.forward")
    assert mlp.params["x"].format() == 'F32["b 784"]'
    assert mlp.returns is not None and mlp.returns.format() == 'F32["b 10"]'
    cb = next(f for f in res.functions if f.qualname == "ConvBlock.forward")
    assert cb.params["x"].format() == 'F32["b 3 h w"]'
    assert cb.returns is not None and cb.returns.format() == 'F32["b 16 h w"]'


def test_mlx_compile_infers_numty_mlx_f32() -> None:
    src = """\
import mlx.core as mx


@mx.compile
def forward(x, w, b):
    return mx.sigmoid(x @ w + b)


def scores(x):
    return mx.argmax(x, axis=1)


def run():
    out = forward(mx.zeros((8, 4)), mx.random.normal((4, 2)), mx.zeros((2,)))
    return scores(mx.sigmoid(mx.zeros((8, 2))))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.name == "forward")
    assert fn.library == "mlx"
    assert {p.head for p in fn.params.values()} == {"F32"}
    assert fn.params["x"].dims[1] == fn.params["w"].dims[0]
    assert fn.params["w"].dims[1] == fn.params["b"].dims[0]
    assert fn.returns is not None and fn.returns.head == "F32"
    assert fn.returns.dims == (fn.params["x"].dims[0], fn.params["w"].dims[1])
    sc = next(f for f in res.functions if f.name == "scores")
    assert sc.library == "mlx"
    assert sc.params["x"].head == "F32"
    assert sc.returns is not None and sc.returns.head == "U32"
    assert "from numty.mlx import" in res.source_out
    ast.parse(res.source_out)


def test_mlx_dtype_and_constructor_defaults() -> None:
    src = """\
import mlx.core as mx


def double(x):
    return x * 2


def run():
    return double(mx.zeros((3, 5), dtype=mx.int32))
"""
    res = infer_source(src)
    fn = next(f for f in res.functions if f.name == "double")
    assert fn.library == "mlx"
    assert fn.params["x"].head == "I32"
    ast.parse(res.source_out)


def test_mlx_module_layers_lower_channels_last() -> None:
    src = """\
import mlx.core as mx
import mlx.nn as nn

IN_DIM = 784


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, 128)
        self.act = nn.ReLU()
        self.norm = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 10)

    def __call__(self, x):
        b, d = x.shape
        return self.fc2(self.norm(self.act(self.fc1(x))))


class ConvBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.BatchNorm(16))

    def __call__(self, x):
        b, h, w, c = x.shape
        return self.body(x)


class Tokens(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(1000, 64)

    def __call__(self, ids):
        b, t = ids.shape
        return self.embed(ids)
"""
    res = infer_source(src)
    fns = {f.qualname: f for f in res.functions}
    mlp, block, tokens = fns["MLP.__call__"], fns["ConvBlock.__call__"], fns["Tokens.__call__"]
    assert {mlp.library, block.library, tokens.library} == {"mlx"}
    assert mlp.params["x"].format() == 'F32["b 784"]'
    assert mlp.returns is not None and mlp.returns.format() == 'F32["b 10"]'
    assert block.params["x"].format() == 'F32["b h w 3"]'
    assert block.returns is not None and block.returns.format() == 'F32["b h w 16"]'
    assert tokens.params["ids"].format() == 'I32["b t"]'
    assert tokens.returns is not None and tokens.returns.format() == 'F32["b t 64"]'
    assert "from numty.mlx import" in res.source_out


def test_mlx_module_layers_verify(tmp_path: Path) -> None:
    pytest.importorskip("mlx.core")
    (tmp_path / "net.py").write_text(
        "import mlx.core as mx\n"
        "import mlx.nn as nn\n\n\n"
        "class MLP(nn.Module):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__()\n"
        "        self.fc1 = nn.Linear(784, 128)\n"
        "        self.fc2 = nn.Linear(128, 10)\n\n"
        "    def __call__(self, x):\n"
        "        b, d = x.shape\n"
        "        return self.fc2(nn.relu(self.fc1(x)))\n"
    )
    repo_res = infer_repo([tmp_path], verify=True)
    assert repo_res.verified is True, f"verify failed: {[d.raw for d in repo_res.verify_diagnostics]}"
    out = repo_res.files[(tmp_path / "net.py").resolve()].source_out
    assert 'F32["b 784"]' in out


def test_mlx_refine_bare_array() -> None:
    src = """\
import mlx.core as mx


def gram(x: mx.array):
    n, m = x.shape
    return x @ x.T
"""
    res = infer_source(src, default_dtype="F32", refine=True)
    fn = next(f for f in res.functions if f.name == "gram")
    assert fn.params["x"].format() == 'F32["n m"]'
    assert fn.returns is not None and fn.returns.format() == 'F32["n n"]'


def test_mlx_cross_file_harvest(tmp_path: Path) -> None:
    pytest.importorskip("mlx.core")
    (tmp_path / "lib.py").write_text(
        "import mlx.core as mx\n\n"
        "def proj(x, w):\n"
        "    return x @ w\n"
    )
    (tmp_path / "caller.py").write_text(
        "import mlx.core as mx\n"
        "from lib import proj\n\n"
        "def run():\n"
        "    return proj(mx.zeros((8, 4)), mx.zeros((4, 2)))\n"
    )
    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, f"verify failed: {[d.raw for d in res.verify_diagnostics]}"
    lib_out = res.files[(tmp_path / "lib.py").resolve()].source_out
    assert "from numty.mlx import F32" in lib_out
    assert "def proj(x: F32[" in lib_out


def test_jax_repeat_with_a_total_length() -> None:
    def returned(call: str) -> str | None:
        src = f"import jax.numpy as jnp\n\ndef f(x):\n    n, m = x.shape\n    return {call}\n"
        fn = infer_source(src, default_dtype="F32").functions[0]
        return None if fn.returns is None else " ".join(fn.returns.dims)

    assert returned("jnp.repeat(x, 2, axis=0, total_repeat_length=5)") is None
    assert returned("jnp.repeat(x, 2, axis=0, total_repeat_length=n)") is None
    assert returned("x.repeat(2, axis=0, total_repeat_length=5)") is None
    assert returned("jnp.repeat(x, 2, axis=0, total_repeat_length=None)") == "2*n m"
    assert returned("jnp.repeat(x, 2, axis=0)") == "2*n m"


@pytest.mark.parametrize("args, expected", [
    ("start_axis=0, end_axis=1", "int k"),
    ("start_axis=1", "n int"),
    ("end_axis=1", "int k"),
    ("0, end_axis=1", "int k"),
    ("0, 1", "int k"),
    ("", "int"),
])
def test_mlx_flatten_of_some_axes(args: str, expected: str) -> None:
    src = f"import mlx.core as mx\n\ndef f(x):\n    return x.flatten({args})\n\nf(mx.ones((2, 4, 3)))\n"
    fn = infer_source(src).functions[0]
    assert fn.returns is not None and " ".join(fn.returns.dims) == expected
    mx = pytest.importorskip("mlx.core")
    out = eval(f"x.flatten({args})", {"x": mx.ones((2, 4, 3))})
    known = {"n": 2, "k": 3}
    assert out.ndim == len(fn.returns.dims)
    assert all(size == "int" or known[size] == n for size, n in zip(fn.returns.dims, out.shape))


_TWO_TENSORS = {
    "x.masked_fill(y > 0, 0.0)": ("n m", "n m", "n m"),
    "torch.masked_fill(x, mask=y > 0, value=0.0)": ("n m", "n m", "n m"),
    "x.expand_as(y)": ("int int", "n m", "n m"),
    "x.expand_as(other=y.T)": ("int int", "n m", "m n"),
    "x.view_as(y)": ("n m", "k p", "k p"),
    "x.reshape_as(y)": ("n m", "k p", "k p"),
    "x.where(x > 0, y)": ("n m", "n m", "n m"),
    "x.add(y).mul(2.0).sub(y)": ("n m", "n m", "n m"),
    "x.div(y, rounding_mode='floor')": ("n m", "n m", "n m"),
}


def test_torch_methods_of_two_tensors() -> None:
    """The plugin accepts what is written, so the two arrays must have sizes that fit."""
    src = "import torch\n\n" + "".join(
        f"def f{i}(x, y):\n    return {body}\n\n"
        f"f{i}(torch.ones(2, 3), torch.ones({'3, 2' if '.T' in body else '2, 3'}))\n\n"
        for i, body in enumerate(_TWO_TENSORS)
    )
    res = infer_source(src)
    for fn, (x, y, returned) in zip(res.functions, _TWO_TENSORS.values()):
        assert fn.returns is not None
        assert [" ".join(spec.dims) for spec in (*fn.params.values(), fn.returns)] == [x, y, returned]
    torch = pytest.importorskip("torch")
    exec(src, {"torch": torch})
    ok, out = verify_source(res.source_out)
    assert ok, out
    ok, out = verify_source(res.source_out + "f0(torch.ones(2, 3), torch.ones(4, 3))\n")
    assert not ok and "numty-callsite" in out


def test_the_mask_of_masked_fill_holds_bools() -> None:
    src = (
        "import torch\n\ndef f(x, mask):\n    n, t = x.shape\n    b, s = mask.shape\n"
        "    return x.masked_fill(mask, float('-inf'))\n"
    )
    fn = infer_source(src, default_dtype="F32").functions[0]
    assert [spec.format() for spec in fn.params.values()] == ['F32["n t"]', 'Bool["n t"]']


def test_a_mask_that_the_body_makes_from_a_parameter() -> None:
    body = "    n, d = scores.shape\n    a, b = mask.shape\n{}    return scores.masked_fill(mask, 0.0)\n"
    src = "import torch\n\n\ndef attend(scores, mask):\n" + body
    assert 'mask: Bool["n d"]' in infer_source(src.format(""), default_dtype="F32").source_out
    inner = "import torch\n\n\ndef hide(x, mask):\n    b, t = mask.shape\n    {}\n"
    for made in (
        "return (lambda mask: x.masked_fill(mask, 0.0))(mask == 0)",
        "return sum(x.masked_fill(mask, 0.0) for mask in (mask == 0, mask == 1))",
    ):
        assert 'mask: F32["b t"]' in infer_source(inner.format(made), default_dtype="F32").source_out
    for line in ("mask = mask == 0", "mask = mask.bool()", "mask = ~mask.to(torch.bool)"):
        assert 'mask: F32["n d"]' in infer_source(src.format(f"    {line}\n"), default_dtype="F32").source_out


@pytest.mark.parametrize("mask, given, head", [
    ("torch.arange(t) >= m.unsqueeze(1)", "torch.tensor([1, 2])", "I64[b]"),
    ("torch.arange(t)[None, :] >= m[:, None]", "torch.tensor([1, 2])", "I64[b]"),
    ("m.isnan()", "torch.ones(3)", "F32[t]"),
    ("m.isinf().logical_not()", "torch.ones(3)", "F32[t]"),
])
def test_a_mask_from_lengths(mask: str, given: str, head: str) -> None:
    src = (
        "import torch\n\n\ndef hide(scores, m):\n    b, t = scores.shape\n"
        f"    return scores.masked_fill({mask}, 0.0)\n\n\nhide(torch.ones(2, 3), {given})\n"
    )
    out = infer_source(src, default_dtype="F32").source_out
    assert f'def hide(scores: F32["b t"], m: {head}) -> F32["b t"]:' in out


@pytest.mark.parametrize("made, size", [
    ("torch.arange(t)", "t"), ("torch.arange(t, device=x.device)", "t"), ("torch.arange(0, end=t)", None),
    ("torch.arange(1, end=t, step=1)", None), ("torch.arange(t, **options)", None),
])
def test_the_length_of_arange(made: str, size: str | None) -> None:
    src = f"import torch\n\noptions = {{}}\n\n\ndef f(x):\n    b, t = x.shape\n    return {made}\n"
    out = infer_source(src, default_dtype="F32").source_out
    assert ("->" not in out) if size is None else (f"-> I64[{size}]:" in out)


def test_a_mask_that_a_call_repeats() -> None:
    src = (
        "import torch\n\ndef f(x, mask):\n    return x.masked_fill(mask > 0, 0.0)\n\n"
        "f(torch.ones(4, 5), torch.ones(4, 1))\n"
    )
    res = infer_source(src)
    assert [spec.format() for spec in res.functions[0].params.values()] == ['F32["n m"]', 'F32["n int"]']
    pytest.importorskip("torch")
    ok, out = verify_source(res.source_out)
    assert ok, out


_GUARDS = [
    "x.masked_fill(y > 0, 0.0)", "torch.masked_fill(x, y > 0, 0.0)", "x.expand_as(y)", "x.expand_as(y.T)",
    "x.view_as(y)", "x.where(x > 0, y)", "x.mul(y)",
]


@pytest.mark.parametrize("body", _GUARDS)
def test_guard_of_torch_methods_of_two_tensors(body: str) -> None:
    head = "import torch\nfrom numty.torch import F32\n\n"
    guard = guard_for_source(f'{head}def f(x: F32["a b"], y: F32["c d"]):\n    return {body}\n', "f")
    assert guard is not None and guard.complete, guard
    torch = pytest.importorskip("torch")
    for a, b, c, d in itertools.product((1, 2, 3), repeat=4):
        try:
            eval(body, {"torch": torch, "x": torch.ones(a, b), "y": torch.ones(c, d)})
            runs = True
        except RuntimeError:
            runs = False
        sizes = {"a": a, "b": b, "c": c, "d": d}
        assert (str(guard.guard.substitute(sizes)) != "False") == runs, (guard.guard_str, sizes)


@pytest.mark.parametrize("body, param, returned", [
    ("np.broadcast_to(x, (5, c)) + x", "int c", "int c"),  # the plugin does not know that `x` has 5 rows
    ("np.where(x > 0, np.broadcast_to(x, (5, c)), 2 * x).T", "int c", "c int"),
    ("np.broadcast_to(x, (5, c)) + x.sum()", "int c", "5 c"),
    ("np.broadcast_to(x, (5, c)).T", "int c", "c 5"),
    ("torch.sin(x.expand(5, c)) * x", "int c", "int c"),
    ("x.expand(5, c) * 2", "int c", "5 c"),
])
def test_returned_size_of_an_axis_that_is_repeated(body: str, param: str, returned: str) -> None:
    library, head = ("torch", "F32") if "expand" in body else ("numpy", "F64")
    if library == "torch":
        pytest.importorskip("torch")
    short = "np" if library == "numpy" else "torch"
    src = (
        f"import {library} as {short}\n\ndef f(x):\n    n, c = x.shape\n    return {body}\n\n"
        f"f({short}.ones((1, 3)))\nf({short}.ones((5, 3)))\n"
    )
    res = infer_source(src)
    fn = res.functions[0]
    assert fn.returns is not None
    assert (fn.params["x"].format(), fn.returns.format()) == (f'{head}["{param}"]', f'{head}["{returned}"]')
    exec(src, {})
    ok, out = verify_source(res.source_out)
    assert ok, out


@pytest.mark.parametrize("params, body, call, returned", [
    ("y", "    z = y + np.ones(6)\n    return y\n", "np.ones(6)", "F64[6]"),
    ("x, y", "    c = x * np.pad(y, 1)\n    return x.T\n", "np.ones((5, 6)), np.ones((3, 4))", 'F64["m+2 n+2"]'),
])
def test_returned_size_that_the_body_fixes(params: str, body: str, call: str, returned: str) -> None:
    """The return has the sizes as the parameters have them, and no name of the solver such as `y__0`."""
    src = f"import numpy as np\n\ndef f({params}):\n{body}\n\nf({call})\n"
    res = infer_source(src)
    fn = res.functions[0]
    assert fn.returns is not None and fn.returns.format() == returned
    exec(src, {})
    ok, out = verify_source(res.source_out)
    assert ok, out
