"""Pin every example in docs/examples/infer-repo.md verbatim against numty_infer."""
from __future__ import annotations

from pathlib import Path

from numty_infer import infer_repo, infer_source


def test_docs_infer_repo_three_file_example(tmp_path: Path) -> None:
    (tmp_path / "layers.py").write_text(
        """\
import numpy as np


def linear(x, w, b):
    return x @ w + b
"""
    )
    (tmp_path / "model.py").write_text(
        """\
import numpy as np
from layers import linear


def mlp(x, w1, b1, w2, b2):
    h = np.maximum(linear(x, w1, b1), 0.0)
    return linear(h, w2, b2)
"""
    )
    (tmp_path / "train.py").write_text(
        """\
import numpy as np
from model import mlp


def step():
    x = np.zeros((32, 16), dtype=np.float32)
    w1 = np.zeros((16, 8), dtype=np.float32)
    b1 = np.zeros((8,), dtype=np.float32)
    w2 = np.zeros((8, 4), dtype=np.float32)
    b2 = np.zeros((4,), dtype=np.float32)
    return mlp(x, w1, b1, w2, b2)
"""
    )
    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True
    assert res.rounds == 3
    layers_out = res.files[(tmp_path / "layers.py").resolve()].source_out
    model_out = res.files[(tmp_path / "model.py").resolve()].source_out
    assert 'def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:' in layers_out
    assert (
        'def mlp(x: F32["n m"], w1: F32["m k"], b1: F32[k], w2: F32["k p"], b2: F32[p]) -> F32["n p"]:'
        in model_out
    )
    stub = res.stubs[(tmp_path / "layers.py").resolve()]
    assert 'def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]: ...' in stub


def test_docs_infer_repo_rollback_example(tmp_path: Path) -> None:
    (tmp_path / "layers.py").write_text(
        """\
import numpy as np


def linear(x, w, b):
    return x @ w + b
"""
    )
    (tmp_path / "model.py").write_text(
        """\
import numpy as np
from layers import linear


def mlp(x, w1, b1, w2, b2):
    h = np.maximum(linear(x, w1, b1), 0.0)
    return linear(h, w2, b2)
"""
    )
    (tmp_path / "train.py").write_text(
        """\
import numpy as np
from model import mlp


def step() -> object:
    x = np.zeros((32, 16), dtype=np.float32)
    w1 = np.zeros((16, 8), dtype=np.float32)
    b1 = np.zeros((8,), dtype=np.float32)
    w2 = np.zeros((4, 8), dtype=np.float32)  # transposed: should be (8, 4)
    b2 = np.zeros((4,), dtype=np.float32)
    return mlp(x, w1, b1, w2, b2)
"""
    )
    res = infer_repo([tmp_path], verify=True, rollback=True)
    assert res.verified is True
    assert len(res.rolled_back) == 1
    rb = res.rolled_back[0]
    assert rb.rel_path == "model.py"
    assert rb.qualname == "mlp"
    assert any("[numty-callsite]" in d for d in rb.diagnostics)
    assert 'def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:' in res.combined_diff
    assert "def mlp(" not in res.combined_diff


def test_docs_infer_repo_jax_and_torch_examples() -> None:
    jax_src = """\
import jax
import jax.numpy as jnp


@jax.jit
def loss(x, w, b):
    probs = jax.nn.softmax(x @ w + b, axis=-1)
    return jnp.sum(probs)


def run(key):
    return loss(
        jax.random.normal(key, (32, 16)),
        jax.random.normal(key, (16, 4)),
        jnp.zeros((4,)),
    )
"""
    jres = infer_source(jax_src, filename="jax_model.py")
    assert "from numty.jax import F32" in jres.source_out
    assert 'def loss(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32[()]:' in jres.source_out

    torch_src = """\
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def forward(self, x, w):
        b, t, d = x.size()
        h = x.view(b, t, 4, -1).permute(0, 2, 1, 3)
        return F.relu(h.transpose(1, 2).reshape(b, t, d) @ w)


def run():
    head = Head()
    return head(torch.randn(8, 16, 64), torch.randn(64, 32))
"""
    tres = infer_source(torch_src, filename="torch_model.py")
    assert "from numty.torch import F32" in tres.source_out
    assert 'def forward(self, x: F32["b t d"], w: F32["d n"]) -> F32["b t n"]:' in tres.source_out
    fn = next(f for f in tres.functions if f.qualname == "Head.forward")
    assert any("d % 4 == 0" in g for g in fn.guard_notes)


def test_torch_products_of_one_rank() -> None:
    """`bmm` takes two stacks of one batch size and `mm` two matrices, where `matmul` broadcasts."""
    result = infer_source("""\
import torch


def scores(x, y):
    return torch.bmm(x, y)


def product(x, y):
    return x.mm(y)


scores(torch.zeros(2, 3, 4), torch.zeros(2, 4, 5))
product(torch.zeros(2, 4), torch.zeros(4, 5))
""", filename="products.py")
    assert 'def scores(x: F32["n m k"], y: F32["n k p"]) -> F32["n m p"]:' in result.source_out
    assert 'def product(x: F32["n m"], y: F32["m k"]) -> F32["n k"]:' in result.source_out
