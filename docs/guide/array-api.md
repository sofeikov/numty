# The Array API standard: `xp`

SciPy, scikit-learn and other libraries write a function once and run it on the arrays of NumPy, JAX, PyTorch or CuPy, through a namespace argument named `xp`. Such a function may use only what every library has, which the [Python array API standard](https://data-apis.org/array-api/) specifies. numty checks the function by the standard's rules: shaperules' `library("array-api-strict")`, for the standard's version 2025.12.

```sh
pip install "numty @ git+https://github.com/sofeikov/numty" mypy
```

Nothing else is needed. The `array-api-strict` extra installs [array-api-strict](https://data-apis.org/array-api-strict/), the library to run such code against in tests.

## An example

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

Lines 10 to 12 run on NumPy arrays and fail on array-api-strict's. A test that runs on NumPy alone does not find them.

## `Namespace` and the array type

`xp: Namespace` is the namespace. It has the functions, constants and element types of the standard, with `xp.linalg` and `xp.fft`, and no other name. A module fits it: `numpy`, `jax.numpy`, `torch`, `mlx.core`, `array_api_strict`, `array_api_compat.torch`. The namespace of an array, `x.__array_namespace__()`, is a `Namespace` too.

The heads are `F32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `Bool`, `C64`, `C128`, `Arr`, `Floating` and `Integer`, imported from `numty.array_api` and spelled as `numty`'s are. `F64["n k"]` means `numty.array_api.Array[shape, dtype]`, a protocol that the arrays of every library fit. It has the operators, the attributes and the indexing of the standard's array, and no other method: `x.sum()` is an error, and `xp.sum(x)` is not. `Array[Any, Any]` is an array of which nothing is known.

At runtime the annotations check nothing and raise nothing, whatever library the arrays come from.

## Calls

A call gives the function a real library's namespace and arrays. The sizes are checked as for any annotated function, and the result is an array of the caller's library:

```python
import torch
from numty.array_api import F32, Namespace, batch, features


def norms(xp: Namespace, x: F32[batch, features]) -> F32[batch]:
    return xp.sqrt(xp.sum(x * x, axis=1))

lengths = norms(torch, torch.zeros(5, 3))  # numty.torch.Tensor of (5,), float32
```

- NumPy, JAX, PyTorch and MLX arrays give their own type back.
- The arrays of another library (CuPy's, array-api-strict's) hold no shape in their type. The call is accepted and its result is `Any`.
- A result declared `F64[()]` is `Any` for NumPy arrays, because NumPy returns a scalar from most functions. A parameter declared `F64[()]` takes a NumPy scalar.

## Where the standard is stricter than NumPy

Each of these runs on NumPy and is reported for `xp`. The same code written for `np` stays accepted.

- **Indexing.** A key names every axis or has `...`: `x[0, ...]`, not `x[0]`. A list and a `bool` are no index. Index arrays go beside integers and `None`, not beside slices. A mask is the whole key: `x[mask]`, not `x[mask, 0]`. A slice stays within the axis: `x[:9, :]` of 3 rows is reported. An array is not written to by an index array.
- **Element types.** Integers and floats do not mix: `int64 + float32` needs `xp.astype`. `x / y`, `xp.mean`, `xp.sqrt` and the other floating-point functions take no integers. `+`, `xp.sum` and the other arithmetic take no `bool`. There is no `float16`.
- **Arguments.** `xp.squeeze` needs its axis. `xp.linalg.outer` takes vectors. `xp.vecdot` and `xp.linalg.cross` take a negative axis. `xp.take` of a matrix needs its axis. `xp.zeros_like` and its kind take no `shape=`.
- **Axes.** `x.T` is for matrices: use `x.mT` or `xp.permute_dims`. Only a one-dimensional array is iterated over.
- **Names.** `xp.dot`, `xp.pad`, `xp.nanmax`, `xp.hstack`, `xp.vstack` and the array methods are not in the standard, and mypy reports each as `attr-defined`.

## What the standard leaves open

The default element types are the library's: `xp.zeros((2, 3))` is float64 on NumPy and float32 on PyTorch. numty gives such an array its shape and no element type; `dtype=xp.float64` gives it one. Positions and counts (`xp.argmax`, `xp.nonzero`, `xp.count_nonzero`) are signed integers of no known width, and so are the sums of narrow integers.

## What is checked

Every function of the standard with a NumPy counterpart is solved as that NumPy function: `xp.concat` as `np.concatenate`, `xp.permute_dims` as `np.transpose`, `xp.pow` as `np.power`. The elementwise functions, the operators, the constructors, the reductions, joining, reshaping, sorting, indexing, `xp.linalg` and `xp.fft` are solved.

`tests/test_array_api.py` type-checks 11,836 expressions, over every pair of the 13 element types and seven shapes, and evaluates each with array-api-strict 2.6.1. Their shapes, element types and refusals agree. See [Checked against NumPy](../internals/checked-against-numpy.md#and-against-the-array-api-standard).

## array-api-strict itself

`import array_api_strict as xp` gives the same answers for arrays annotated with the heads of `numty.array_api`. Its own arrays, from `xp.zeros(3)` at the top of a script, keep its own type `Array`, which holds no shape. Annotate the function, or write `xp: Namespace = array_api_strict`.

## Inferring annotations

`python -m numty_infer` writes `numty.array_api` heads for a function with a parameter `xp: Namespace`, one that says `xp = x.__array_namespace__()` or `xp = array_namespace(x)`, and one in a file with `import array_api_strict as xp`. It checks the body by the standard's rules, so a function the standard refuses gets no annotation. A parameter named `xp` with no annotation is not read as the standard's, since CuPy code uses the name for `numpy` or `cupy`.

```python
def standardize(xp: Namespace, x: F32["n m"]) -> F32["n m"]:
    return (x - xp.mean(x, axis=0)) / xp.std(x, axis=0)
```

## What stays unknown

- `xp.unique_all`, `xp.unique_counts` and `xp.unique_inverse` give arrays of no known shape or element type.
- `float(x)`, `int(x)` and `bool(x)` of an array with axes, which the standard refuses, are not reported. Neither is an index that is out of range only by its values, as in `xp.take(x, i, axis=0)`.
- `x.to_device`, `x.device` and DLPack are typed, and a device is `Any`.
- `len(x)` is an error in mypy: the standard's array has no length. Write `x.shape[0]`.
- `np.testing.assert_allclose(x, y)` inside the portable function is an error in mypy too, since the standard does not make an array a NumPy one. Write `np.asarray(x)`.
