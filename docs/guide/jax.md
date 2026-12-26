# JAX: `jax.numpy`

numty checks `jax.numpy` code with the solvers it runs on NumPy code. There is nothing to configure beyond the plugin: a file that imports `jax` is checked by JAX's rules, a file that imports `numpy` by NumPy's, and a file that imports both gets each call answered by its own library.

```sh
pip install "numty[jax] @ git+https://github.com/sofeikov/numty" mypy
```

The `jax` extra installs JAX. The plugin itself does not import it.

## Plain JAX, no annotations

```python title="train.py"
import jax
import jax.numpy as jnp

key = jax.random.key(0)
images = jax.random.normal(key, (64, 28, 28))
weights = jnp.zeros((10, 784))  # transposed: should be (784, 10)
bias = jnp.zeros(10)

flat = images.reshape(64, -1)
logits = flat @ weights + bias

scores = jnp.zeros((64, 10))
exp = jnp.exp(scores)
probs = exp / exp.sum(axis=1)  # forgot keepdims=True
```

```text
train.py:10: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]
train.py:14: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 64 (shapes (64, 10) vs (64,))  [numty-broadcast]
```

JAX's own stubs type every array as `jax.Array`, with no shape and no dtype, so mypy alone reports nothing here.

## The type: `numty.jax.Array`

`jax.Array` takes no type parameters, so it cannot hold a shape. With the plugin on, a `jax.numpy` call returns `numty.jax.Array[shape, dtype]` instead: a subclass of `jax.Array` that exists only for the type checker and holds the same two parameters `numpy.ndarray` does.

```python
x = jnp.zeros((2, 3))
reveal_type(x)        # numty.jax.Array[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.floating[_32Bit]]]
reveal_type(x.T)      # (3, 2)
reveal_type(x.sum())  # numty.jax.Array[tuple[()], ...]: an array of no axes
```

It is a `jax.Array` to every signature that asks for one. At runtime nothing changes: the arrays are JAX's own, and `isinstance(x, numty.jax.Array)` is true for any JAX array.

## Annotating functions

`numty.jax` has the heads of `numty`, with the same spelling. They expand to `numty.jax.Array` in place of `numpy.ndarray`:

```python
import jax
import jax.numpy as jnp
from numty.jax import F32, I32


@jax.jit
def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return jax.nn.softmax(x @ w + b)


def accuracy(probs: F32["batch classes"], labels: I32["batch 1"]) -> F32[()]:
    hits = jnp.argmax(probs, axis=1, keepdims=True) == labels
    return jnp.mean(hits)


w = jnp.zeros((784, 10))
b = jnp.zeros((1, 10))
x = jnp.ones((32, 784))

probs = predict(w, b, x)                                 # (32, 10) float32
predict(w, jnp.zeros((1, 12)), x)
accuracy(probs, jnp.zeros((16, 1), dtype=jnp.int32))
```

```text
error: call-site shape conflict for 'classes': 10 (argument 'w', axis 1) vs 12 (argument 'b', axis 1)  [numty-callsite]
error: call-site shape conflict for 'batch': 32 (argument 'probs', axis 0) vs 16 (argument 'labels', axis 0)  [numty-callsite]
```

The heads are `F32`, `F16`, `F64`, `I32`, `I16`, `I8`, `I64`, `U8`, `U16`, `U32`, `U64`, `Bool`, the family heads `Floating` and `Integer`, and the generic `Arr[dtype, ...]`. Everything in [Annotating shapes](annotations.md) applies: string dims, the ready-made names (`batch`, `features`, ...), integers, `F32[()]` for an array of no axes, `*Ts` for any rank. `isinstance(x, F32)` is true at runtime for a JAX array of that dtype.

### `jax.jit`

`jax.jit` returns an object whose call takes anything and returns `Any`, so mypy checks neither the arguments nor the result of a jitted function. `jit` changes neither, so numty checks the call against the signature as written. `predict` above is under `@jax.jit` and its call-site error is reported. The same holds for the functions of `jnp.linalg` that JAX defines under `jit` (`solve`, `inv`, `det`, `norm`, ...).

### Code that already says `jax.Array`

In a file that imports JAX, the annotation `jax.Array` is read as `numty.jax.Array[Any, Any]`: an array of which nothing is known. So a function declared `-> jax.Array` can pass its result to one declared `x: F32["n d"]`, and the other way round, with no error. A `jax.numpy` call numty has no solver for returns the same type, as an unsolved NumPy call returns `ndarray[Any, Any]`. A function of JAX given as a value, such as `jnp.tanh` where `Callable[[jax.Array], jax.Array]` is declared, returns such an array too.

To infer `numty.jax` heads automatically on an existing JAX codebase (or upgrade bare `jax.Array` annotations with `--refine`), see [Inferring annotations](infer.md) and [Inferring a whole repo](../examples/infer-repo.md).

## JAX's rules, not NumPy's

The rules come from [shaperules](https://sofeikov.github.io/shaperules/guide/jax/), which answers for JAX under NumPy's rule names. Where the two libraries differ, numty follows the one the call belongs to:

| | NumPy | JAX |
| --- | --- | --- |
| `zeros((2, 3))` | float64 | float32 |
| `arange(6)` | int64 | int32 |
| `zeros((2, 3), dtype=float64)` | float64 | float32 unless 64-bit types are on |
| `x.sum()` | a scalar, `np.float64` | an array of no axes |
| `int32 + uint32` | int64 | int32 unless 64-bit types are on |
| `float16 + int32` | float64 | float16 |
| `x[0, 7]` on `(2, 3)` | `[numty-axis]`: out of range | accepted: JAX clamps the index |
| `take(x, 7, axis=1)` on `(2, 3)` | `[numty-axis]`: out of range | accepted: JAX fills with NaN |
| `x[[0, 1]]` | rows 0 and 1 | `[numty-shape]`: JAX refuses a list as an index |

### 64-bit types

JAX makes 64-bit types only when `jax_enable_x64` is on. Tell the mypy run the same way JAX is told, with the environment variable JAX reads:

```sh
JAX_ENABLE_X64=1 mypy train.py
```

With it set, `jnp.zeros((2, 3))` is float64 and `jnp.arange(6)` is int64. The setting is part of the plugin's cache key, so switching it between runs does not serve stale types. A `jax.config.update` call in the code is not read.

## What is solved

Each name below is solved by the hook of the NumPy function of the same name, run with JAX's rules.

- **Constructors:** `zeros`, `ones`, `empty`, `full` and their `_like` forms, `eye`, `identity`, `arange`, `linspace`, `logspace`, `geomspace`, `asarray`, `array`, `tri`, `vander`, `diagflat`, `meshgrid`.
- **Shape:** `reshape`, `ravel`, `transpose`, `swapaxes`, `moveaxis`, `rollaxis`, `squeeze`, `expand_dims`, `broadcast_to`, `broadcast_arrays`, `flip`, `fliplr`, `flipud`, `roll`, `rot90`, `tile`, `repeat`, `pad`, `atleast_1d`/`2d`/`3d`, `matrix_transpose`, `permute_dims`.
- **Joins and splits:** `concatenate`, `concat`, `stack`, `vstack`, `hstack`, `dstack`, `column_stack`, `block`, `unstack`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit`, `delete`.
- **Products:** `@`, `matmul`, `dot`, `inner`, `outer`, `tensordot`, `einsum`, `kron`, `vdot`, `cross`, `convolve`, `correlate`.
- **Reductions:** `sum`, `prod`, `mean`, `std`, `var`, `max`, `min`, `ptp`, `all`, `any`, `argmax`, `argmin`, `argsort`, `sort`, `cumsum`, `cumprod`, `average`, `median`, the `nan` forms, `count_nonzero`, `diff`, `trace`, `gradient`, `trapezoid`, `cov`, `corrcoef`. The list `gradient` returns for two axes or more has a known length in the function that made it, unless that function changes the list or gives it a second name.
- **Elementwise:** every ufunc JAX has (`add`, `exp`, `maximum`, ..., called as functions or through operators), `where`, `clip`, `round`, `real`, `imag`, `angle`, `isclose`, `nan_to_num`, `sinc`.
- **Indexing and search:** `x[...]`, `take`, `take_along_axis`, `diag`, `diagonal`, `tril`, `triu`, `searchsorted`, `nonzero`, `argwhere`, `isin`, `unique`, `digitize`.
- **`jnp.linalg`:** `solve`, `inv`, `det`, `slogdet`, `norm`, `cholesky`, `qr`, `svd`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `lstsq`, `pinv`, `matrix_power`, `matrix_rank`, `multi_dot`, `cond`.
- **`jnp.fft`:** `fft`, `ifft`, `rfft`, `irfft` and their `2` and `n` forms, `fftshift`, `ifftshift`.
- **Arguments only JAX has:** `preferred_element_type` of the products, `promote_integers` of `sum` and `prod`, the `dtype` of `argsort`, and `total_repeat_length` of `repeat` (a literal or a size: `2 * n` gives `2*N`).
- **Array methods and attributes:** the operators, `reshape`, `ravel`, `flatten`, `transpose`, `swapaxes`, `squeeze`, `astype`, `repeat`, the reductions, `dot`, `clip`, `round`, `take`, `diagonal`, `trace`, `shape`, `size`, `ndim`, `T`, `mT`, and `x.at[i].set(v)` and the other `.at` updates, which keep `x`'s shape and dtype. `divide` gives a float array for an integer or bool `x`.
- **`jax.random`:** `normal`, `uniform`, `cauchy`, `exponential`, `gumbel`, `laplace`, `logistic` return floats of the `shape` they are given.
- **`jax.nn`:** `relu`, `relu6`, `sigmoid`, `softplus`, `silu`, `swish`, `mish`, `log_sigmoid`, `selu`, `gelu`, `elu`, `celu`, `leaky_relu`, `soft_sign`, `hard_sigmoid`, `hard_silu`, `hard_swish`, `hard_tanh`, `sparse_plus`, `softmax`, `log_softmax`, `squareplus` return a float array with the shape and dtype it had.

## What stays unknown

Anything not listed returns `numty.jax.Array[Any, Any]` or the type of JAX's stubs, and nothing is reported about it:

- `jax.grad`, `jax.value_and_grad` and the other transformations return a plain callable, so the result of `jax.grad(loss)(w)` is `Any`. `jax.vmap(f)` takes arrays of any shape, and its results are arrays of unknown shape. `jax.jit` is the one transformation seen through.
- `jax.lax`, `jax.scipy`, and the `jax.random` and `jax.nn` functions outside the lists above. Of `jax.lax.scan`, the carry keeps its shape, the row the step takes is `Any`, and the stacked outputs have no shape.
- Pytrees: a dict or tuple of arrays keeps the type mypy gives it.
- The dtype of an array JAX types weakly, next to an array whose dtype wins over it. `jnp.where(q, 1.0, 0.0)`, `jnp.sqrt(2.0)` and `counts + 0.5` are float32 on their own, and `h * jnp.where(q, 1.0, 0.0)` is float16 for a float16 `h`. The result of such a call, and of a call on that result, has its shape and no dtype.
- A NumPy array on the left of a JAX one (`np_array + jax_array`) is typed by NumPy's stubs, as `Any`. `jax_array + np_array` is solved.
- Some calls JAX and NumPy answer differently and shaperules does not decide are left unanswered rather than guessed: `clip` or `divmod` of a complex array, a power with a bool array, `convolve` or `correlate` of integer arrays (JAX returns floats), `cross` of bool arrays (JAX raises), `percentile` and `quantile`, `append` and `insert`, and in 64-bit mode `jnp.linalg`, `jnp.fft`, `angle` and `gradient` of an integer array.
- `F64` in the default 32-bit mode names a dtype JAX does not make there: `jnp.mean` of an `F64["n d"]` parameter is float32, and a return declared `F64["n"]` is an `[return-value]` error.

## Held against JAX

`tests/jax_differential.py` type-checks generated `jax.numpy` expressions with numty and evaluates the same text with JAX. A run fails when numty claims a shape or dtype JAX does not produce, gives a concrete type to an expression JAX rejects, or reports an error on an expression JAX accepts. A fixed list covers the calls only JAX has (`jax.nn`, `jax.random`, the jitted `jnp.linalg`), and both run in the 32-bit and the 64-bit mode. See [Checked against numpy](../internals/checked-against-numpy.md#and-against-jax).
