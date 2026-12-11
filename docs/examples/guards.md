# Function size guards

This walkthrough shows how `reveal_guard` and `numty_codmod --guards` derive exact size preconditions for NumPy, JAX, and PyTorch functions using `shaperules.requires`.

## 1. Multi-step NumPy function: positivity, divisibility, and alignment

Start with a function whose parameters have named sizes `a`, `b`, `c`, `d`:

```python title="pipeline.py"
import numpy as np
from numty import F64, reveal_guard


@reveal_guard
def reduce_pairs(x: F64["a b"], y: F64["c d"]):
    """Reshape into 4-row chunks and 2-way pairs, then project."""
    m = np.min(x, axis=0)
    r = x.reshape(-1, 4, x.shape[1])
    s = x.reshape(x.shape[0], 2, -1)
    return s @ y + m[0] + np.sum(r, axis=(0, 1))[0]
```

Running `mypy pipeline.py` reports the exact condition under which none of the five operations (`min`, two `reshape`s, `@`, and `[0]`) raises:

```text
pipeline.py:5: note: guard for reduce_pairs: a >= 1 and b >= 1 and a % 4 == 0 and b % 2 == 0 and b//2 == c
```

Now materialize that guard as plain Python with `numty_codmod`:

```sh
python -m numty_codmod --guards pipeline.py pipeline_guarded.py
```

```python title="pipeline_guarded.py"
import numpy as np
from numty import F64, reveal_guard


@reveal_guard
def reduce_pairs(x: F64["a b"], y: F64["c d"]):
    """Reshape into 4-row chunks and 2-way pairs, then project."""
    if not (x.shape[0] >= 1 and x.shape[1] >= 1 and x.shape[0] % 4 == 0 and x.shape[1] % 2 == 0 and x.shape[1]//2 == y.shape[0]):
        raise ValueError('shape guard failed: a >= 1 and b >= 1 and a % 4 == 0 and b % 2 == 0 and b//2 == c')
    m = np.min(x, axis=0)
    r = x.reshape(-1, 4, x.shape[1])
    s = x.reshape(x.shape[0], 2, -1)
    return s @ y + m[0] + np.sum(r, axis=(0, 1))[0]
```

Every call that passes the guard succeeds in NumPy (e.g. `(4, 6)` and `(3, 2)`); every call that violates it (e.g. `(0, 6)`, `(5, 6)`, `(4, 3)`, or `(4, 6)` with `(4, 2)`) fails immediately at the top with a readable `ValueError`, even under `python -O`.

## 2. Keeping a transpose + reshape as a zero-copy view (`--no-copy`)

`x.T.reshape(-1)` never raises in NumPy, so without `no_copy` its guard is `True` (no note, no edit). Adding `no_copy=True` computes the exact sizes where NumPy keeps the underlying buffer instead of copying:

```python title="views.py"
import numpy as np
from numty import F64, reveal_guard


def flat_view(x: F64["a b"]):
    return x.T.reshape(-1)


reveal_guard(flat_view, no_copy=True)
```

`mypy views.py` reports:

```text
views.py:9: note: guard (no_copy) for flat_view: b == 0 or a == 0 or b == 1 or (b >= 2 and a == 1)
```

And `python -m numty_codmod --guards --no-copy views.py` inserts:

```python
def flat_view(x: F64["a b"]):
    if not (x.shape[1] == 0 or x.shape[0] == 0 or x.shape[1] == 1 or (x.shape[1] >= 2 and x.shape[0] == 1)):
        raise ValueError('shape guard (no_copy) failed: b == 0 or a == 0 or b == 1 or (b >= 2 and a == 1)')
    return x.T.reshape(-1)
```

At `(1, 4)` and `(4, 1)` the transpose stays C-contiguous (`np.shares_memory(out, x)` is `True`); at `(2, 3)` NumPy would silently allocate a copy, so the guard raises `ValueError` upfront.

## 3. Dialect-aware guards: JAX vs PyTorch

```python title="squeeze_compare.py"
# JAX: jnp.squeeze raises unless axis 1 has size 1
import jax.numpy as jnp
from numty.jax import F32, reveal_guard


def sq_jax(x: F32["a b"]):
    return jnp.squeeze(x, axis=1)


reveal_guard(sq_jax)  # note: guard for sq_jax: b == 1
```

```python title="squeeze_torch.py"
# PyTorch: torch.squeeze leaves non-unit axes alone (guard is True -> no note)
import torch
from numty.torch import F32, reveal_guard


def sq_torch(x: F32["a b"]):
    return torch.squeeze(x, 1)


reveal_guard(sq_torch)  # no note
```
