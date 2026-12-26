# Repairing a function: `numty_codmod --repairs`

A type checker reports a shape error where two shapes meet. The mistake is often some lines above. Here both reductions drop an axis, and the error is on the `return`:

```python
import numpy as np

from numty import F64, I64


def layer_norm(x: F64["B N"]) -> F64["B N"]:
    mean = x.mean(axis=-1)  # one number for each row
    std = x.std(axis=-1)
    return (x - mean) / std


def scores(q: F64["N D"], k: F64["K D"]) -> F64["N K"]:
    return q @ k / np.sqrt(k.shape[1])


def busiest(x: F64["T H B"]) -> I64["H"]:
    peak = x.max(axis=2)
    return peak.argmax(axis=1)
```

```text
model.py:9: error: broadcast at trailing axis 0 (shapes (B, N) vs (B,)): N and B are different names  [numty-names]
```

`numty_codmod --repairs` reads the whole function and asks [shaperules](https://sofeikov.github.io/shaperules/) for the edits after which every step fits and the result has the declared shape:

```sh
python -m numty_codmod --repairs model.py                  # print the result
python -m numty_codmod --repairs model.py model_fixed.py   # write it to a file
```

The edits go to stderr:

```text
model.py: line 6: repaired layer_norm: line 7, x.mean(axis=-1): keepdims False -> True and line 8, x.std(axis=-1): keepdims False -> True
model.py: line 12: repaired scores: line 13: k.swapaxes(0, 1) in place of k
model.py: line 16: repair skipped for busiest: 2 edits would do: line 17, x.max(axis=2): axis 2 -> 0; or line 18, peak.argmax(axis=1): axis 1 -> 0
```

Only the changed arguments and operands differ in the result:

```python
def layer_norm(x: F64["B N"]) -> F64["B N"]:
    mean = x.mean(axis=-1, keepdims=True)  # one number for each row
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / std


def scores(q: F64["N D"], k: F64["K D"]) -> F64["N K"]:
    return q @ k.swapaxes(0, 1) / np.sqrt(k.shape[1])
```

## What is changed

- An argument of a step: `keepdims`, the axis of a reduction, the axes of `swapaxes` or `transpose`, the axis of `concatenate`, `stack`, `squeeze` or `expand_dims`. PyTorch calls get `keepdim`.
- An operand of a step, or the returned value: `swapaxes`, `reshape` and similar calls are added after it.
- The order of a matrix product: `x @ x.T` becomes `x.T @ x`.
- Two of these at most, and two only when one is not enough. `x.sum(axis=1) @ w` can become `x.sum(axis=1, keepdims=True) @ w.swapaxes(0, 1)`.

The tool reads the changed function again. It keeps an edit only when the function then returns its declared shape. A second run changes nothing.

## When the source is left alone

- **The function fits already.**
- **More than one edit would do.** The tool prints them all, unless one comes first in this order: a changed argument, an added call, another axis for a reduction. So `keepdims=True` is taken before `[..., None]` on the sum, and both before another axis, because another axis sums other numbers. Of two edits, as few as possible are added calls.
- **An added call would change what a reduction runs over.** `x.swapaxes(0, 1)` at the top of a function changes what `mean(axis=0)` averages two lines down, and the shape does not show it.
- **The edit would mix the values of two axes.** The tool follows each axis from the parameters to the edit. `x.ravel()` of an `(N, M)` is N rows of M, so it is not reshaped to `(M, N)`. An annotation counts as well: `H*D` is H rows of D. So with `x: F64["H*T"]` and `m: F64["T H"]`, the `m` in `x * m` is not reshaped to `(T*H,)`. An axis that `concatenate`, indexing or another step not followed made is moved whole and never split.
- **A PyTorch `view` would then raise.** `y.transpose(1, 2)` is not contiguous, so it is not put in front of a later `.view(...)`. With `.reshape(...)` it is.
- **The edit has no exact place in the source**, or needs a size that no parameter gives. The tool prints the edit.
- **Something in the function is not known**: a parameter without an annotation, a call to another function of yours, an axis held in a variable, a `mlx.core` function (methods and operators of MLX arrays are read).
- **The function is not straight-line code.** Assignments to names, `assert`, `if ...: raise` and one `return` at the end are read. Loops, other branches and `y /= z` are not.
- **A guard line about sizes is not understood**, as `assert a.shape == b.shape` or `if not n == k > 0: raise`. The function can be right for the arrays that pass. A test on values or `ndim` does not matter.
- **Another line reads the shape of a local**, as `assert mean.ndim == 1` or `len(mean)`. An edit could break that line.
- **The edit would make an annotation of a local false.** With `s: F64[N] = x.sum(axis=1)`, `s` keeps its shape, so `x / s` becomes `x / s[..., None]`. Where the annotation is not one that numty reads, as an alias of your own, the value under it is not changed.
- **A shape has `*Batch`, `...` or a plain `int`.** Only named and literal sizes are used.
- **A shape has more than eight axes or factors**: `(N*N*M*M*D, N*N*M*M*D)` has ten. The search would take too long.

The tool says nothing about a function in the last seven groups, nor when an edit would mix values or break a `view`, or none is found.

## What is proven

The edit gives the declared shape for every size of the names, with no axis empty. The shape does not prove the values. When two mistakes are in one function, or two axes have the same size, an edit can give the right shape and other numbers than you meant. Read the diff before you commit it.

For one expression, `mypy` shows a similar edit as a note: see [the note under a shape mismatch](../reference/diagnostics.md#the-view-that-gives-the-declared-shape-the-note-under-a-mypy-error).
