---
title: Static shape checking for NumPy, JAX, PyTorch and MLX
description: numty catches wrong-shaped NumPy arrays, JAX arrays and PyTorch tensors in mypy, before anything runs. No annotations needed to start.
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# Shape bugs, caught before anything runs

<p class="lead">
numty is a mypy plugin that knows the shape of every NumPy array, JAX array and PyTorch tensor in your code. A transposed matrix or a missing <code>keepdims</code> becomes a type error on the line that caused it.
</p>

[Get started](get-started.md){ .md-button .md-button--primary } [JAX](guide/jax.md){ .md-button } [PyTorch](guide/torch.md){ .md-button } [Browse the bug gallery](examples/bug-gallery.md){ .md-button }

![Twelve lines of plain NumPy in an editor. numty infers each shape and mypy reports a transposed weight matrix and a missing keepdims.](assets/hero.svg)

</div>

## Plain NumPy, no annotations

The file above imports nothing from numty and annotates nothing. Here it is as text:

```python title="train.py"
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

mypy reports both without executing a line. numty worked out that `reshape(64, -1)` of `(64, 28, 28)` is `(64, 784)`, carried that into the `@`, and saw that `sum(axis=1)` drops an axis the division needs.

!!! danger "The second bug is the dangerous kind"

    With 10 samples instead of 64, NumPy would broadcast `(10, 10) / (10,)` without complaint and return probabilities normalised along the wrong axis. No exception, no warning, wrong numbers.

## Not only NumPy: JAX, PyTorch and MLX

The same plugin checks `jax.numpy`, `torch` and `mlx.core` code, each by its own library's rules. A file that imports `jax`, `torch` or `mlx` needs no other setup, and one file can mix them.

| | NumPy | JAX | PyTorch | MLX |
|---|---|---|---|---|
| Checked when the file imports | `numpy` | `jax` | `torch` | `mlx` |
| The array type | `numpy.ndarray` | `numty.jax.Array` | `numty.torch.Tensor` | `numty.mlx.Array` |
| Heads for annotations | `from numty import F64` | `from numty.jax import F32` | `from numty.torch import F32` | `from numty.mlx import F32` |
| `zeros` of `(2, 3)` | float64 | float32 | float32 | float32 |
| `arange(6)` | int64 | int32 | int64 | int32 |
| `arange(6) / 2` | float64 | float32 | float32 | float32 |
| `x.sum()` | a scalar | an array of no axes | a tensor of no axes | an array of no axes |

### JAX

A function under `jax.jit`, annotated with the heads of `numty.jax`:

```python title="model.py"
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

JAX's stubs type every array as `jax.Array`, with no shape and no dtype, and a call of a function under `jax.jit` as `Any`, so mypy alone reports none of the three. numty answers by JAX's rules: `jnp.zeros((2, 3))` is float32, `x.sum()` is an array of no axes, and `JAX_ENABLE_X64=1` on the mypy run turns the 64-bit defaults on. NumPy and JAX can share a file; each call is answered by its own library's rules.

[The JAX guide](guide/jax.md) lists every solved name and where JAX and NumPy differ.

### PyTorch

An `nn.Module` whose `forward` is annotated with the heads of `numty.torch`:

```python title="model.py"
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

torch's stubs type every tensor as `torch.Tensor`, with no shape and no dtype, and the call `model(x)` as `Any`. numty checks `model(x)` against the `forward` of its class, and answers by torch's rules: `torch.zeros(2, 3)` is float32, `x.sum()` is a tensor of no axes, and `x.squeeze(1)` leaves an axis whose size is not 1. `view`, `permute`, `unsqueeze`, `cat` and `dim=` are read as written. A file of plain torch calls, with no annotation, gets the same checks.

[The PyTorch guide](guide/torch.md) lists every solved name and where torch and NumPy differ.

### MLX

A function on `mlx.core` arrays, annotated with the heads of `numty.mlx`:

```python title="model.py"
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

MLX's stubs type every array as `mlx.core.array`, with no shape and no dtype, so mypy alone reports none of the three. numty answers by MLX's rules: `mx.zeros((2, 3))` is float32, `mx.arange(6)` int32, positions from `argmax` uint32, and `matmul` refuses integer arrays as MLX does. `mlx.nn` layers are checked channels last ([Stateful layers](guide/layers.md#mlx-mlxnnmodule-channels-last)).

[The MLX guide](guide/mlx.md) lists every solved name and where MLX and NumPy differ.

### One function for every library: the Array API standard

A function that takes its namespace as `xp`, annotated with the heads of `numty.array_api`:

```python title="model.py"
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

The body is checked by the rules of the [Python array API standard](https://data-apis.org/array-api/), so what runs on NumPy only is reported. A call takes the arrays of any library and returns that library's: `scaled` is a NumPy array.

[The Array API guide](guide/array-api.md) lists where the standard and NumPy differ.

## Name the sizes once and it does the algebra

One signature, no annotations in the body. Every comment is the shape numty infers, as a formula over the names in the signature:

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

`batch`, `time`, `chan`, `height` and `width` are never declared: the strings mint them. The sizes are unknown until the function is called, and the off-by-one on the last line is still an error, because `time-1` cannot equal `time` whatever `time` is.

## A whole attention block from one signature

```python
import numpy as np
from numty import F32

def attention(
    q: F32["batch heads seq dim"],
    k: F32["batch heads seq dim"],
    v: F32["batch heads seq dim"],
) -> F32["batch heads seq dim"]:
    scores = q @ k.swapaxes(-1, -2)            # (batch, heads, seq, seq)
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ v
```

```text
Success: no issues found in 1 source file
```

Four symbolic dims through a batched matmul, a transpose, two keepdims reductions and two broadcasts, with the return checked against the signature. Drop the `@ v` and return the weights by mistake, and the two shapes are named side by side:

```text
error: Incompatible return value type (got "ndarray[tuple[batch, heads, seq, seq], dtype[floating[_32Bit]]]", expected "ndarray[tuple[batch, heads, seq, dim], dtype[floating[_32Bit]]]")  [return-value]
```

## Why trust it

<div class="grid cards" markdown>

-   :material-scale-balance: **Checked against NumPy itself**

    ---

    A differential test generates NumPy expressions and compares numty's answer with what NumPy returns. The latest long run covered 42,000 expressions with no disagreements.

    [How the oracle works](internals/checked-against-numpy.md)

-   :material-scale-balance: **Checked against JAX itself**

    ---

    The same test on `jax.numpy` expressions, evaluated by JAX in its 32-bit and 64-bit modes. The latest long run compared 11,504 expressions in each mode with no disagreements.

    [The JAX oracle](internals/checked-against-numpy.md#and-against-jax)

-   :material-scale-balance: **Checked against PyTorch itself**

    ---

    The same expressions, rewritten as the torch calls of the same meaning and evaluated by torch, with a fixed list for the calls only torch has. The latest long run compared 7,948 generated expressions with no disagreements.

    [The PyTorch oracle](internals/checked-against-numpy.md#and-against-pytorch)

-   :material-bug-check: **It finds seeded bugs**

    ---

    The benchmark hides 18 realistic mistakes in MLP-training and math-library code. 17 are reported before anything runs.

    [Bug gallery](examples/bug-gallery.md)

-   :material-library: **It runs on real library code**

    ---

    scikit-learn's Cholesky ridge solver is annotated, checks clean, and agrees with scikit-learn's own results in the test suite.

    [Ridge regression](examples/ridge.md)

-   :material-volume-off: **Unknown is not an error**

    ---

    When a size cannot be known statically numty says nothing and keeps checking the dims around it, so unannotated code stays quiet.

    [Limitations, stated plainly](internals/limitations.md)

</div>

Every example on this page is a file in [tests/fixtures](https://github.com/sofeikov/numty/tree/main/tests/fixtures), [tests/jax_fixtures](https://github.com/sofeikov/numty/tree/main/tests/jax_fixtures) or [tests/torch_fixtures](https://github.com/sofeikov/numty/tree/main/tests/torch_fixtures) and is pinned by the test suite, message for message.

## Where next

<div class="grid cards" markdown>

-   :material-rocket-launch: **[Get started](get-started.md)**

    Install, add two lines to `mypy.ini`, run mypy.

-   :material-book-open-variant: **[Guide](guide/annotations.md)**

    Annotating shapes, named sizes, symbolic arithmetic, unknown dims, indexing.

-   :material-function-variant: **[JAX](guide/jax.md)**

    `jax.numpy`, `jax.jit` and the heads of `numty.jax`, by JAX's rules.

-   :material-fire: **[PyTorch](guide/torch.md)**

    `torch`, `nn.Module` and the heads of `numty.torch`, by torch's rules.

-   :material-auto-fix: **[Inferring annotations](guide/infer.md)**

    Infer `F64[...]` signatures for unannotated NumPy functions with `python -m numty_infer`.

-   :material-swap-horizontal: **[Coming from jaxtyping](jaxtyping.md)**

    The same look, checked statically. A converter rewrites existing files.

-   :material-format-list-checks: **[Reference](reference/operations.md)**

    Every supported operation, the eleven error codes, tracing and strict mode.

</div>
