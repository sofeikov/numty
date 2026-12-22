<h1 align="center">numty</h1>

<p align="center">
  <b>Static shape checking, symbolic dim algebra, stateful layers, and whole-repo shape inference for NumPy, JAX, PyTorch, MLX and the Array API standard.</b><br>
  Wrong-shaped arrays, tensors, and neural-network layers become mypy errors before anything runs.
</p>

<p align="center">
  <a href="https://sofeikov.github.io/numty/"><b>Docs</b></a> ·
  <a href="https://sofeikov.github.io/numty/get-started/">Get started</a> ·
  <a href="https://sofeikov.github.io/numty/guide/layers/">Stateful layers</a> ·
  <a href="https://sofeikov.github.io/numty/guide/infer/">Infer annotations</a> ·
  <a href="https://sofeikov.github.io/numty/guide/jax/">JAX</a> ·
  <a href="https://sofeikov.github.io/numty/guide/torch/">PyTorch</a> ·
  <a href="https://sofeikov.github.io/numty/guide/mlx/">MLX</a> ·
  <a href="https://sofeikov.github.io/numty/guide/array-api/">Array API</a> ·
  <a href="https://sofeikov.github.io/numty/internals/limitations/">Limitations</a>
</p>

<p align="center">
  <a href="https://github.com/sofeikov/numty/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sofeikov/numty/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-blue">
  <img alt="NumPy 2.5+" src="https://img.shields.io/badge/numpy-2.5%2B-blue">
  <img alt="JAX 0.12+" src="https://img.shields.io/badge/jax-0.12%2B-blue">
  <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/pytorch-2.6%2B-blue">
  <img alt="MLX 0.32.5+" src="https://img.shields.io/badge/mlx-0.32.5%2B-blue">
  <img alt="Array API 2025.12" src="https://img.shields.io/badge/array%20API-2025.12-blue">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p align="center">
  <img src="docs/assets/hero.svg" width="920" alt="Twelve lines of plain NumPy in an editor. numty infers each shape and mypy reports a transposed weight matrix and a missing keepdims before the code runs.">
</p>

Zero imports, zero annotations: numty tracks `reshape(64, -1)` → `(64, 784)` into `@` and catches the missing `keepdims=True` (which NumPy would silently broadcast along the wrong axis when batch size is 10).

<details>
<summary>The same example as text</summary>

```python
import numpy as np

images = np.zeros((64, 28, 28))
weights = np.zeros((10, 784))  # transposed: should be (784, 10)
bias = np.zeros(10)

flat = images.reshape(64, -1)
logits = flat @ weights + bias

scores = np.zeros((64, 10))
exp = np.exp(scores)
probs = exp / exp.sum(axis=1)  # forgot keepdims=True
```

```text
train.py:8: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]
train.py:12: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 64 (shapes (64, 10) vs (64,))  [numty-broadcast]
```

</details>

## What numty does

| Capability | Details | Guide |
|---|---|---|
| **Four libraries, one plugin** | NumPy (`numpy.ndarray`), JAX (`numty.jax.Array`, `jax.jit`, `JAX_ENABLE_X64`), PyTorch (`numty.torch.Tensor`, `nn.Module`), MLX (`numty.mlx.Array`, `mx.compile`), each checked by its own dtype/shape rules — even in the same file. | [JAX](https://sofeikov.github.io/numty/guide/jax/) · [PyTorch](https://sofeikov.github.io/numty/guide/torch/) · [MLX](https://sofeikov.github.io/numty/guide/mlx/) |
| **Portable code** | Functions over `xp: Namespace` (`numty.array_api`), checked by the rules of the [Array API standard](https://data-apis.org/array-api/) and called with the arrays of any library. | [Array API](https://sofeikov.github.io/numty/guide/array-api/) |
| **Symbolic dim algebra** | jaxtyping-style heads (`F64["batch time"]`, `F32["batch 3 height width"]`) solve `time-1`, `time//2+1`, `2*time`, `*Ts` rank polymorphism, and index-bound checks statically. | [Annotations](https://sofeikov.github.io/numty/guide/annotations/) · [Symbolic](https://sofeikov.github.io/numty/guide/symbolic/) |
| **Stateful layers & models** | `nn.Linear`, `nn.Conv1d/2d/3d`, `nn.Embedding`, `nn.LayerNorm`, `nn.BatchNorm*`, `nn.GroupNorm`, `nn.MaxPool*`/`AvgPool*`, `nn.Flatten`, `nn.Softmax`, `nn.Sequential`, `nn.Parameter`, plus `Generic[I, O]` custom layers with derived dims and scope-leak checks. MLX's `mlx.nn` layers (channels last), including `nn.RNN`/`GRU`/`LSTM` and `nn.MultiHeadAttention`. | [Stateful layers](https://sofeikov.github.io/numty/guide/layers/) |
| **Whole-repo shape inference** | `python -m numty_infer` infers heads across unannotated NumPy/JAX/PyTorch/MLX repos (including `__init__`-bound `nn.Module` and `mlx.nn.Module` layers) with **zero LLMs**, `--stubs`, `--refine`, `--verify --rollback`, and `--show-guards`. | [Infer](https://sofeikov.github.io/numty/guide/infer/) · [Guards](https://sofeikov.github.io/numty/guide/guards/) |

## Stateful models (PyTorch, MLX, NumPy, JAX)

PyTorch's stubs type every tensor as `torch.Tensor`, every `model(x)` as `Any`, and drop constructor sizes on `nn.Linear` / `nn.Conv2d`. numty tracks stateful layers through generic carriers (`numty.torch.Linear`, `Conv2d`, `Sequential`, ...) and sees through `nn.Module.forward` — no extra boilerplate on monomorphic models:

```python
import torch
from torch import nn
from numty.torch import F32


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 10"]:
        flat = images.flatten(1)                # (batch, 784)
        return self.out(torch.relu(self.hidden(flat)))


model = Classifier()
logits = model(torch.ones(64, 28, 28))          # (64, 10), float32
labels = logits.argmax(dim=1)                   # (64,), int64
correct = labels == torch.zeros(32, dtype=torch.long)   # targets of another batch
model(torch.ones(64, 3, 28, 28))                # a channel axis the model does not take
```

```text
model.py:20: error: broadcast shapes disagree at trailing axis 0: 64 vs 32 (shapes (64,) vs (32,))  [numty-broadcast]
model.py:21: error: Argument 1 to "forward" of "Classifier" has incompatible type "Tensor[tuple[Literal[64], Literal[3], Literal[28], Literal[28]], dtype[floating[_32Bit]]]"; expected "Tensor[tuple[Never, Literal[28], Literal[28]], dtype[floating[_32Bit]]]"  [arg-type]
model.py:21: note: "forward" of "Classifier" declares parameter "images" with shape (batch, 28, 28); the argument has shape (64, 3, 28, 28) (rank 4, not 3)
```

Change `self.out = nn.Linear(128, 10)` to `nn.Linear(64, 10)` (or chain `nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(256, 10))`) and mypy catches wiring mismatches inside `forward` too. Reusable custom layers across NumPy, JAX, and PyTorch use standard `Generic[I, O]` (or PEP 695 `class Linear[I: int, O: int]`) with full derived-dim substitution (`"I+2"`) and scope-leak diagnostics — see [Stateful layers](https://sofeikov.github.io/numty/guide/layers/) and [PyTorch](https://sofeikov.github.io/numty/guide/torch/). MLX's `mlx.nn` layers are checked the same way, channels last: see [Stateful layers](https://sofeikov.github.io/numty/guide/layers/#mlx-mlxnnmodule-channels-last).

## JAX (`jax.numpy` & `jax.jit`)

`@jax.jit` is seen through and checked by JAX's own rules (float32/int32 defaults, 0-d reductions, `JAX_ENABLE_X64=1` support; see [JAX guide](https://sofeikov.github.io/numty/guide/jax/)):

```python
import jax
import jax.numpy as jnp
from numty.jax import F32


@jax.jit
def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return jax.nn.softmax(x @ w + b)


key = jax.random.key(0)
w = jax.random.normal(key, (784, 10))           # (784, 10), float32
b = jnp.zeros((1, 10))
images = jnp.ones((32, 28, 28))

probs = predict(w, b, images.reshape(32, -1))   # (32, 10), float32
predict(w.T, b, images.reshape(32, -1))         # transposed weights
probs / probs.sum(axis=1)                       # forgot keepdims=True
```

```text
model.py:19: error: call-site shape conflict for 'features': 10 (argument 'w', axis 0) vs 784 (argument 'x', axis 1)  [numty-callsite]
model.py:19: error: call-site shape conflict for 'classes': 784 (argument 'w', axis 1) vs 10 (argument 'b', axis 1)  [numty-callsite]
model.py:20: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 32 (shapes (32, 10) vs (32,))  [numty-broadcast]
```

## MLX (`mlx.core` & `mlx.nn`)

A file that imports `mlx` is checked by MLX's rules (float32/int32 defaults, uint32 positions, floats-only `matmul`, no boolean index; see [MLX guide](https://sofeikov.github.io/numty/guide/mlx/)):

```python
import mlx.core as mx
from numty.mlx import F32


def predict(w1: F32["784 128"], w2: F32["128 10"], x: F32["batch 784"]) -> F32["batch 10"]:
    return mx.softmax((x @ w1) @ w2, axis=-1)


w1 = mx.random.normal((784, 128))
w2 = mx.random.normal((64, 10))  # should be (128, 10)
images = mx.zeros((64, 784))
hidden = images @ w1 @ w2
logits = predict(w1, mx.zeros((128, 10)), images)

steps = mx.arange(64)
labels = mx.argmax(logits, axis=1)
counts = steps @ steps  # MLX multiplies floats only
picked = logits[logits > 0]  # MLX has no boolean index
```

```text
model.py:12: error: matmul inner dimensions disagree: 128 vs 64  [numty-shape]
model.py:17: error: MLX's matmul takes floats only: int32 and int32  [numty-shape]
model.py:18: error: MLX takes no boolean index (shape (64, 10)): select with mx.where(mask, x, other)  [numty-axis]
```

## Portable code: the Array API standard

A function that takes its namespace as `xp` runs on NumPy, JAX, PyTorch or CuPy arrays. numty checks it by the rules of the [Array API standard](https://data-apis.org/array-api/), which leaves out much of what NumPy accepts (see [Array API guide](https://sofeikov.github.io/numty/guide/array-api/)):

```python
import numpy as np
from numty.array_api import F64, I64, Namespace


def standardize(xp: Namespace, x: F64["n k"]) -> F64["n k"]:
    return (x - xp.mean(x, axis=0)) / xp.std(x, axis=0)


def rates(xp: Namespace, counts: I64["n k"]) -> F64["n k"]:
    first = counts[0]  # NumPy takes a partial key
    share = counts / counts[0, :]  # NumPy makes integers float64
    return xp.dot(share, share)  # NumPy has a dot


scaled = standardize(np, np.zeros((100, 4)))
reveal_type(scaled)
standardize(np, np.zeros(100))
```

```text
model.py:10: error: the Array API asks for '...' where a key names fewer axes than the array has (shape (n, k))  [numty-axis]
model.py:11: error: the Array API's divide takes floating-point arrays, got int64: convert it with xp.astype  [numty-shape]
model.py:12: error: "Namespace" has no attribute "dot"  [attr-defined]
model.py:16: note: Revealed type is "numpy.ndarray[tuple[Literal[100], Literal[4]], numpy.dtype[numpy.float64]]"
model.py:17: error: Argument 2 to "standardize" has incompatible type "ndarray[tuple[Literal[100]], dtype[float64]]"; expected "ndarray[tuple[Never, Never], dtype[float64]]"  [arg-type]
model.py:17: note: "standardize" declares parameter "x" with shape (n, k); the argument has shape (100,) (rank 1, not 2)
```

## Symbolic dim algebra

Write names once in the signature — numty derives exact formulas (`time-1`, `time//2+1`, `2*time`, `chan*height*width`) and flags provable off-by-ones before any concrete size is passed:

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numty import F64, I64

def features(
    signal: F64["batch time"],
    image: F64["batch chan height width"],
    offsets: I64["batch+1"],
) -> None:
    np.diff(signal, axis=1)                     # (batch, time-1)
    np.fft.rfft(signal, axis=1)                 # (batch, time//2+1), complex128
    sliding_window_view(signal, 5, axis=1)      # (batch, time-4, 5)
    np.pad(signal, ((0, 0), (2, 2)))            # (batch, time+4)
    np.concatenate([signal, signal], axis=1)    # (batch, 2*time)
    image.reshape(image.shape[0], -1)           # (batch, chan*height*width)
    np.diff(offsets)                            # (batch,)
    signal[:, 1:] - signal[:, :-1]              # (batch, time-1)
    signal[:, 1:] - signal                      # off by one
```

```text
error: broadcast shapes disagree at trailing axis 0: time-1 vs time (shapes (batch, time-1) vs (batch, time))  [numty-broadcast]
```

## Infer annotations for existing code

`numty_infer` deterministically infers static shape annotations across unannotated NumPy, JAX, PyTorch, MLX and Array API codebases (including `__init__`-bound `nn.Module` and `mlx.nn.Module` layers) with **zero LLMs and zero guessing**:

```sh
python -m numty_infer --default-dtype F64 model.py
python -m numty_infer src/ --in-place --verify --rollback
```

```diff
--- a/model.py
+++ b/model.py
@@ -1,14 +1,15 @@
 import numpy as np
+from numty import F64, hid
 
 
-def forward(x, w, b):
+def forward(x: F64["batch inp"], w: F64["inp hid"], b: F64[hid]) -> F64["batch hid"]:
     batch, inp = x.shape
     _, hid = w.shape
     (c,) = b.shape
     return x @ w + b
 
 
-def diff_features(signal, offsets):
+def diff_features(signal: F64["b t"], offsets: F64["b+1"]) -> F64["b t-1"]:
     b, t = signal.shape
     (o,) = offsets.shape
     return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]
```

See [Inferring annotations](https://sofeikov.github.io/numty/guide/infer/) and the [Whole-repo walkthrough](https://sofeikov.github.io/numty/examples/infer-repo/) (`--stubs`, `--refine`, `--rollback`, `--show-guards`).

## Why trust it

| Check | Evidence |
|---|---|
| **Differential oracles** | Checked against real NumPy (42,000 expressions), JAX 32-bit & 64-bit (11,504 each), PyTorch (7,948 generated + fixed library/layer suite), MLX (a fixed suite of 231 calls, layers included), and array-api-strict (11,836 expressions) with zero disagreements. [Details](https://sofeikov.github.io/numty/internals/checked-against-numpy/) |
| **Seeded bug hunt** | Catches 17/18 realistic seeded bugs in [bench/](bench) before execution; examples above are pinned verbatim in `tests/`. |
| **Real library code** | scikit-learn's Cholesky ridge solver checks clean and matches runtime results. [See it](https://sofeikov.github.io/numty/examples/ridge/) |
| **Unknown is not an error** | Dynamic sizes stay silent rather than producing false positives on unannotated code. |

## Install

Requires Python 3.13+, NumPy 2.5+, and mypy 2.4 (`numty` on PyPI is unrelated, so install from GitHub):

```sh
pip install "numty @ git+https://github.com/sofeikov/numty" mypy          # NumPy
pip install "numty[jax] @ git+https://github.com/sofeikov/numty" mypy     # + JAX
pip install "numty[torch] @ git+https://github.com/sofeikov/numty" mypy   # + PyTorch
pip install "numty[mlx] @ git+https://github.com/sofeikov/numty" mypy     # + MLX
pip install "numty[array-api-strict] @ git+https://github.com/sofeikov/numty" mypy   # + array-api-strict, to test portable code
```

Enable the plugin in `mypy.ini` (pass `disable_error_code = numty-names` to silence different-name warnings):

```ini
[mypy]
plugins = numty_plugin
allow_redefinition = True
```

## Documentation & notes

- **Guides:** [Get started](https://sofeikov.github.io/numty/get-started/) · [Annotations](https://sofeikov.github.io/numty/guide/annotations/) · [Stateful layers](https://sofeikov.github.io/numty/guide/layers/) · [Infer](https://sofeikov.github.io/numty/guide/infer/) · [Size guards](https://sofeikov.github.io/numty/guide/guards/) · [JAX](https://sofeikov.github.io/numty/guide/jax/) · [PyTorch](https://sofeikov.github.io/numty/guide/torch/) · [MLX](https://sofeikov.github.io/numty/guide/mlx/) · [Array API](https://sofeikov.github.io/numty/guide/array-api/) · [Coming from jaxtyping](https://sofeikov.github.io/numty/jaxtyping/)
- **Reference:** [Operations](https://sofeikov.github.io/numty/reference/operations/) · [Error codes](https://sofeikov.github.io/numty/reference/error-codes/) · [Bug gallery](https://sofeikov.github.io/numty/examples/bug-gallery/) · [Limitations](https://sofeikov.github.io/numty/internals/limitations/) · [How it works](https://sofeikov.github.io/numty/internals/how-it-works/)
- **Other checkers:** The solver is a mypy plugin; pyright and ty check rank and fixed sizes through plain `ndarray` types without the solver. Preview docs locally with `uv run --only-group docs mkdocs serve`.
- **License:** MIT — see [LICENSE](LICENSE) and [LICENSES/](LICENSES).
