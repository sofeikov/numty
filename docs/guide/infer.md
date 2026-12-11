# Inferring annotations: `numty_infer`

Already have unannotated NumPy functions? `numty_infer` infers their `F64[...]`-style signatures directly from the body and same-file call sites, using [shaperules](https://sofeikov.github.io/shaperules/) `sr.requires` to solve which axes must match and what shape each function returns.

```sh
python -m numty_infer --default-dtype F64 model.py
```

By default it prints a unified diff and leaves the file untouched. Add `--in-place` to write it back, and `--verify` to run `mypy` with `numty_plugin` on the candidate output before touching disk.

## Before and after

Given plain, unannotated NumPy:

```python title="model.py"
import numpy as np


def forward(x, w, b):
    batch, inp = x.shape
    _, hid = w.shape
    (c,) = b.shape
    return x @ w + b


def diff_features(signal, offsets):
    b, t = signal.shape
    (o,) = offsets.shape
    return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]
```

Running `python -m numty_infer --default-dtype F64 model.py` produces:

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

The edits are spliced directly into the original text: comments, blank lines, docstrings, `from __future__ import annotations` and line endings stay byte-identical.

Once annotated, a transposed weight matrix or mismatched bias at any call site becomes a `[numty-callsite]` error under `mypy`.

## How ranks, names and dtypes are found

`numty_infer` never guesses a rank or dtype out of thin air:

- **Ranks** come from `.shape` unpacking (`batch, inp = x.shape`), `assert x.ndim == 3`, explicit `transpose((0, 2, 1))`, `np.einsum("ij,jk->ik", a, b)`, existing partial numty annotations, equal-rank propagation across `concatenate` / `stack`, or same-file calls with NumPy constructors (`np.zeros((32, 784))`).
- **Axis names** reuse the names already written in `.shape` unpacking, `einsum` subscripts, or existing partial annotations, falling back to short non-colliding letters (`n`, `m`, `k`, ...). Ready-made prelude names (`batch`, `hid`, `features`, ...) are imported from `numty`; only non-prelude 1-d dim names emit a `TypeVar`.
- **Dtypes** come from same-file call sites when present (mixed float dtypes widen to `Floating`, mixed integer dtypes to `Integer`), or from `--default-dtype HEAD` (for example `--default-dtype F64` or `--default-dtype F32`). Functions whose dtype is still unknown are skipped rather than guessed.
- **Relationships and return shapes** come from lowering the straight-line body into a `shaperules.chains.Chain` and solving `sr.requires(chain).parts(generic=True)`: shared axes unify, linear equalities become formulas (`"b+1"`, `"t-1"`, `"c1+n"`), and non-linear dims (such as `d // 4` from `reshape(..., 4, -1)`) degrade honestly to `int`.

Existing user-written annotations on parameters or returns are never overwritten.

## CLI options

| Flag | Effect |
| --- | --- |
| *(default)* | Print a unified diff to stdout; leave the file unchanged. |
| `--default-dtype HEAD` | Head to use when a parameter's dtype is not observed from call sites (`F64`, `F32`, `I64`, `Floating`, ...). |
| `--in-place` | Splice inferred annotations back into the file. |
| `--verify` | Run `mypy` with `numty_plugin` on the candidate output; if checking fails, print diagnostics to stderr and leave the file untouched. |
| `--show-guards` | Print residual size preconditions annotations cannot spell (such as `k >= 2` or `d % 4 == 0`) to stderr. |
| `--json` | Emit inferred signatures and guard notes as structured JSON. |

```sh
python -m numty_infer --default-dtype F64 --in-place --verify model.py
```

## Residual guards

Some conditions that a function's calls need cannot be written in a shape annotation — for instance, `np.max(..., axis=-1)` needs a non-empty last axis (`k >= 2` on the generic path), and `x.reshape(b, s, 4, -1)` needs `d % 4 == 0`. Pass `--show-guards` (or `--json`) to inspect those residual preconditions from `shaperules.requires`:

```sh
python -m numty_infer --default-dtype F32 --show-guards heads.py
```

```text
heads.py:4: note: split_heads requires d % 4 == 0; b*s >= 1
```

## Current scope

`numty_infer` is being built incrementally for [#27](https://github.com/sofeikov/numty/issues/27):

- **Now:** single-file, straight-line NumPy functions and methods (function boundaries, same-file constructor call sites, `--diff` / `--in-place` / `--verify` / `--show-guards` / `--json`).
- **Next:** whole-repo cross-file call-site harvesting via `numty_plugin`, multi-round fixed-point propagation, `.pyi` stub output, and JAX / PyTorch dialect support.

The examples on this page are pinned by [tests/test_infer.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer.py).
