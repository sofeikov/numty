# MLX: `mlx.core`

numty checks `mlx.core` code with the solvers it runs on NumPy code, answering by MLX's rules: shaperules' `library("mlx")`, measured against MLX 0.32.5 on its CPU device. A file that imports `mlx` is checked by MLX's rules, a file that imports `numpy` by NumPy's, and a file that imports both gets each call answered by its own library.

```sh
pip install "numty[mlx] @ git+https://github.com/sofeikov/numty" mypy
```

The `mlx` extra installs MLX 0.32.5 or later, and its CPU build on Linux. The plugin itself does not import it.

## An example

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

MLX's own stubs type every array as `mlx.core.array`, with no shape and no dtype, so mypy alone reports nothing here. `labels` is `(64,)` of `uint32`, the type MLX gives positions.

## The type: `numty.mlx.Array`

With the plugin on, an `mlx.core` call returns `numty.mlx.Array[shape, dtype]`: a subclass of `mlx.core.array` that exists only for the type checker and holds the same two parameters `numpy.ndarray` does. The dtype is named as NumPy names it, `np.dtype[np.float32]`. `mx.array` written in an annotation is read as `numty.mlx.Array[Any, Any]`, an array of which nothing is known, so it fits every head.

The heads are `F16`, `F32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `Bool`, `C64`, `Arr`, `Floating` and `Integer`, imported from `numty.mlx` and spelled as `numty`'s are. MLX has no `complex128`, and `bfloat16` has no NumPy name, so an array of it has no dtype in its type.

## Where MLX differs from NumPy

These come from shaperules' MLX rules; its [MLX guide](https://sofeikov.github.io/shaperules/guide/mlx/) lists every difference measured.

- **Defaults.** `mx.zeros((2, 3))` is float32 and `mx.arange(5)` int32. A Python int beside an array is int32, and `int32` or `int64` with `float32` gives `float32`.
- **Positions** from `argmax`, `argmin` and `argsort` are `uint32`.
- **Products.** `matmul`, `@`, `inner` and `tensordot` take floats only.
- **Indexing.** A boolean index is refused. `x[7]` of an axis of 5 is taken, unchecked, as MLX takes it, and reported as nothing.
- **Axes.** An array with no axes takes no axis: `mx.zeros(()).sum(axis=0)` is reported. `moveaxis` moves one axis.

## What is checked

The `mlx.core` functions and array methods with a NumPy counterpart: the constructors, the ufuncs and operators, reshaping and joining, the reductions, indexing, `where`, `clip`, `take` and the products. `mx.max` is NumPy's `amax`, `mx.abs` its `absolute`. `mx.random.normal`, `uniform`, `truncated_normal`, `gumbel` and `laplace` give an array of the shape asked. `sigmoid`, `erf`, `erfinv`, `rsqrt`, `softmax` and `stop_gradient` keep a float array's shape and dtype. `@mx.compile` keeps the function's signature, so a call of a compiled function is checked as a call of the function.

`tests/test_mlx.py` type-checks about 125 expressions with numty and evaluates each with MLX on the CPU; their shapes, dtypes and refusals agree.

## Inferring annotations

`python -m numty_infer` reads `import mlx.core as mx` and writes `numty.mlx` heads for functions whose arrays are MLX's: a function under `@mx.compile`, or one that calls `mx.*` and not `np.*`. Constructors default to float32 and int32, positions from `argmax` to `uint32`, and `mx.random.normal(shape)` and `uniform(low, high, shape)` give the shape asked.

```python
@mx.compile
def forward(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:
    return mx.sigmoid(x @ w + b)
```

## What stays unknown

- `mlx.nn` layers other than `nn.Linear`, `nn.Embedding`, the norms, `nn.Dropout`, `nn.Conv1d`, `nn.Conv2d`, the 1-d and 2-d pools and the activations. `nn.Embedding(n, d)(x)` of integer positions is `x`'s shape and `d`, float32; `nn.LayerNorm(d)`, `nn.RMSNorm(d)`, `nn.GroupNorm(g, d)` and `nn.BatchNorm(d)` check that a float32 array's last axis is `d` and keep its shape, and `nn.Dropout(p)` keeps a float array's shape and dtype. `nn.Conv1d` and `nn.Conv2d` take MLX's channels-last layout, `(batch, *spatial, channels)`: a call checks the channel axis against `in_channels` and gives each spatial size from the kernel, stride, padding and dilation, written as literals. `nn.MaxPool1d`, `MaxPool2d`, `AvgPool1d` and `AvgPool2d` give each spatial size the same way and keep the channels. `nn.Linear(784, 128)` is `numty.mlx.Linear[784, 128]`: a call checks the last axis of its input and gives the output size, and `weight` is `(128, 784)`, `bias` `(128,)`. `nn.relu(x)`, `nn.ReLU()(x)` and the other activations keep a float array's shape and dtype.
- `mx.linalg`, `mx.fft`, `mx.fast`, the quantized products, `mx.vmap` and `mx.grad`.
- `x.flatten(start_axis, end_axis)`, `mx.arange(stop, step)`, `mx.split`, `mx.topk`, `mx.searchsorted`.
- `argmax` and `argmin` of an empty array, which MLX refuses, are not reported.
- Devices and streams: the rules answer for the CPU, so a `float64` array, which MLX refuses on the GPU, is not reported.
