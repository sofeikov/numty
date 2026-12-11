# Inferring annotations: `numty_infer`

Already have an unannotated NumPy file or repository? `numty_infer` infers `F64[...]` / `F32[...]` signatures from function bodies and cross-file call sites, using [shaperules](https://sofeikov.github.io/shaperules/) `sr.requires` to solve which axes must match and what shape each function returns.

```sh
python -m numty_infer src/                         # whole repo (prints unified diff)
python -m numty_infer --default-dtype F64 model.py # single file with no callers
```

By default it prints a unified diff and leaves files untouched. Add `--in-place` to edit files in place, `--stubs DIR` to emit `.pyi` stub files instead, and `--verify` (optionally with `--rollback`) to check the result with `mypy` + `numty_plugin`.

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

## Whole-repo inference across files

Pass a directory (or multiple files) and `numty_infer` runs a multi-round fixed-point pass:

1. It runs `mypy` with `numty_plugin` and `NUMTY_INFER_EXPORT` in an isolated shadow directory to harvest observed array ranks and dtypes at every cross-file call site (no `--default-dtype` needed when functions are called anywhere in the repo).
2. It lowers straight-line function bodies — inlining imported same-repo helpers — into `shaperules.chains.Chain` and solves unified signatures with `sr.requires(...).parts(generic=True)`.
3. Newly inferred signatures feed into the next round (up to `--max-rounds`, default 3) so types propagate across `train.py` → `model.py` → `layers.py` until convergence.

For example, given an unannotated 3-file project (`train.py` calls `model.mlp` with `float32` arrays, which calls `layers.linear`):

```sh
python -m numty_infer src/ --in-place --verify --rollback
```

- `model.py`: `def mlp(x: F32["n m"], w1: F32["m k"], b1: F32[k], w2: F32["k p"], b2: F32[p]) -> F32["n p"]:`
- `layers.py`: `def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:`

With `--rollback`, any inferred function whose signature surfaces a new `mypy` error (such as a real transposed-weight bug in a caller) is rolled back while every other verified function stays annotated, and the surfaced diagnostic is printed to stderr.

Prefer not to touch `.py` files at all? Emit `.pyi` stubs instead:

```sh
python -m numty_infer src/ --stubs stubs/
MYPYPATH=stubs mypy src/
```

Already have bare `np.ndarray` or `npt.NDArray[np.float32]` annotations? Pass `--refine` to upgrade them to shaped `F32[...]` / `F64[...]` heads without touching already-shaped signatures.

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
| *(default)* | Print a unified diff to stdout; leave files unchanged. |
| `--default-dtype HEAD` | Head to use when a parameter's dtype is not observed from call sites (`F64`, `F32`, `I64`, `Floating`, ...). |
| `--in-place` | Splice inferred annotations back into the source files. |
| `--stubs DIR` | Write inferred `.pyi` stub files mirroring the source tree under `DIR` without modifying `.py` files. |
| `--refine` | Upgrade bare unshaped annotations (`np.ndarray`, `NDArray[...]`, `LooseArray`) to shaped heads. |
| `--max-rounds N` | Maximum fixed-point inference rounds for multi-file repos (default: `3`). |
| `--no-harvest` | Skip cross-file `mypy` call-site harvesting (fast AST-only pass). |
| `--verify` | Run `mypy` with `numty_plugin` on the candidate output; fail without modifying files if new errors appear. |
| `--rollback` | Roll back only the inferred function(s) that introduce new `mypy` errors, keep verified functions, and report surfaced diagnostics to stderr. |
| `--show-guards` | Print residual size preconditions annotations cannot spell (such as `k >= 2` or `d % 4 == 0`) to stderr. |
| `--json` | Emit inferred signatures, guard notes, and rollback records as structured JSON. |

```sh
python -m numty_infer --default-dtype F64 --in-place --verify model.py
python -m numty_infer src/ --in-place --verify --rollback
python -m numty_infer src/ --stubs stubs/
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

- **Now:** single-file and whole-repo NumPy inference (straight-line function/method boundaries, cross-file call-site harvesting via `NUMTY_INFER_EXPORT`, multi-round fixed-point convergence, callee-chain inlining, `--diff` / `--in-place` / `--stubs` / `--refine` / `--verify` / `--rollback` / `--show-guards` / `--json`).
- **Next:** JAX (`numty.jax.*`, `@jax.jit`) and PyTorch (`numty.torch.*`, `nn.Module.forward`) dialect support and broader op coverage.

The examples on this page are pinned by [tests/test_infer.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer.py) and [tests/test_infer_repo.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer_repo.py).
