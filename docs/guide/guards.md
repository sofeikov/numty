# Function size guards: `reveal_guard` and `numty_codmod --guards`

Normal type checking reports shape errors one call at a time. When a function's parameters have named sizes — `F64["a b"]`, `F32["batch seq 16"]` — a different question often comes up: **what must the caller guarantee about those sizes so that no call inside the function raises `ValueError` (or copies where a view was meant)?**

`numty` answers that question statically via [shaperules](https://sofeikov.github.io/shaperules/) `sr.requires` in two ways:

1. **`reveal_guard(fn)`**: a runtime no-op (like `reveal_type`) that asks the `mypy` plugin to emit a `note` with the exact Python guard in the parameters' own dim names.
2. **`python -m numty_codmod --guards`**: an opt-in pre-pass that splices `if not (...): raise ValueError(...)` directly at the top of each function as plain Python. The rewritten file imports nothing from `numty` at runtime and still enforces under `python -O`.

## Reporting a guard under `mypy`

Import `reveal_guard` from `numty` (or `numty.jax` / `numty.torch`) and call it on any annotated function or use it as a decorator:

```python title="blocks.py"
import numpy as np
from numty import F64, reveal_guard


@reveal_guard
def split_project(x: F64["a b"], y: F64["c d"]):
    r = x.reshape(x.shape[0], 4, -1)
    return r @ y
```

Running `mypy blocks.py` emits:

```text
blocks.py:5: note: guard for split_project: a >= 1 and b % 4 == 0 and b//4 == c
```

A function whose guard is always `True` (every size combination runs without raising) emits no note. One whose guard is always `False` emits no note either — the failing call already carries the static error.

## Holding `reshape` and `ravel` to a view (`no_copy=True`)

Pass `no_copy=True` on NumPy functions to require that every `reshape` and `ravel` keeps its buffer instead of copying:

```python
def flat_view(x: F64["a b"]):
    return x.T.reshape(-1)


reveal_guard(flat_view)                # always succeeds -> no note
reveal_guard(flat_view, no_copy=True)  # note: guard (no_copy) for flat_view: b == 0 or a == 0 or b == 1 or (b >= 2 and a == 1)
```

`no_copy=True` is NumPy-only (reflecting `shaperules.layout` C-order view rules); requesting it on a JAX or PyTorch function emits a note explaining that it applies to NumPy only.

## Branch facts and incomplete guards

Calls inside an `if` branch inherit that branch's size tests as facts (and `else` inherits the negation), and `assert` statements add facts for statements after them:

```python
def safe_squeeze(x: F64["a b"]):
    if x.shape[1] == 1:
        return np.squeeze(x, axis=1)
    return x  # guard is True -> no note


def maybe_split(x: F64["a b"]):
    if x.shape[0] >= 2:
        return x.reshape(x.shape[0], 4, -1)
    return x  # note: guard for maybe_split: a <= 1 or b % 4 == 0
```

The code after a branch that returns is checked only for the calls that reach it:

```python
def merge(x: F64["n k"], y: F64["m k"]):
    if x.shape[0] == 0 or y.shape[0] == 0:
        return None
    return x + y  # not reached when n == 0 or m == 0
```

A test about sizes compares two of them, or reads `x.size`, `len(x)`, `x.ndim` or `x.shape == y.shape`. So `x.max() if x.size else 0.0` asks for nothing. An `Optional` array has its declared shape where a test says that it is not `None`: `z + b if b is not None else z`.

When the test is not about sizes (`if flag:`) and the two ways need different sizes, the guard is incomplete, because a check at the top of the function cannot tell which way the call goes. The same holds for `x @ y if flag else x` and for `flag and x @ y`. After `z = x if flag else y`, a guard is incomplete when the function computes something from `z` and the two shapes differ. When the shapes are equal, only a PyTorch `view` of `z`, or a `reshape` with `no_copy=True`, can leave the guard incomplete, because the order of the axes in the memory can differ.

Loops (`for`, `while`), comprehensions that compute something from an array, and calls `numty` does not lower to `shaperules.chains` (such as `np.linalg.solve` or an unknown helper) leave the guard incomplete. So does a size that depends on the values: `x[mask]`, `np.flatnonzero(x)`, `np.argwhere(x)`. So does the use of a name after a branch, a loop, `:=` or a nested function gave it another value, and arithmetic with a value that is not known to be a number, such as `x * self.scale`. A write such as `x[0] = y` asks that the place is there and that `y` fits in it; a place or a value that is not known leaves the guard incomplete. A function that the body defines is read where the body calls it, when it has no parameters and only returns an expression, as `h = lambda: x @ y`. A call of a longer one that computes something from `x` leaves the guard incomplete. The note still reports the conditions collected from solved calls and names the construct that left the guard open:

```text
note: guard for with_solve: a >= 1 (incomplete: line 7: np.linalg.solve)
```

## Library dialects: NumPy, JAX and PyTorch

Each function gets its own library's guard from `sr.library(dialect).requires`. For example, `squeeze` on an axis whose size is not `1` raises in NumPy and JAX, but is a no-op in PyTorch:

- `jnp.squeeze(x, axis=1)` on `F32["a b"]` → `guard for sq_jax: b == 1`
- `torch.squeeze(x, 1)` on `F32["a b"]` → always `True` (no note)
- `x.view(x.shape[0], 4, -1)` on `F32["a b"]` → `guard for view_torch: a >= 1 and b % 4 == 0`

PyTorch refuses a `view` that needs a copy, as after a `transpose`. The guard is then incomplete, unless `contiguous()`, `reshape`, `softmax` or `masked_fill` comes between the two, or the view keeps the moved axes apart. A parameter is taken to be contiguous.

## Inserting runtime guards with `numty_codmod`

To enforce the computed guard at runtime without adding any runtime dependency on `numty`, run `numty_codmod --guards` (add `--no-copy` to include view constraints):

```sh
python -m numty_codmod --guards blocks.py blocks_guarded.py
python -m numty_codmod --guards --no-copy views.py views_guarded.py
```

For `split_project`, the codemod splices the check right below any docstring, rewriting dim names to parameter `.shape[i]` expressions:

```python
def split_project(x: F64["a b"], y: F64["c d"]):
    if not (x.shape[0] >= 1 and x.shape[1] % 4 == 0 and x.shape[1]//4 == y.shape[0]):
        raise ValueError('shape guard failed: a >= 1 and b % 4 == 0 and b//4 == c')
    r = x.reshape(x.shape[0], 4, -1)
    return r @ y
```

Key properties of the codemod transform:

- **Static-only `numty`**: the generated check is plain Python (`if not (...): raise ValueError(...)`), imports nothing from `numty`, and still runs under `python -O`.
- **Safe by default**: functions whose guard is incomplete or unsatisfiable are left untouched and reported as warnings on stderr, so the codemod never inserts a check that rejects valid inputs.
- **Idempotent and formatting-preserving**: running `--guards` a second time makes zero edits, and comments, docstrings, blank lines, and line endings stay byte-identical.

See a full walkthrough in [Function size guards](../examples/guards.md).
