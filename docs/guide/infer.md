# Inferring annotations: `numty_infer`

Already have an unannotated NumPy, JAX, PyTorch, MLX or Array API file or repository? `numty_infer` infers `F64[...]` / `F32[...]` signatures (`numty`, `numty.jax`, `numty.torch`, `numty.mlx`, `numty.array_api`) from function bodies and cross-file call sites, using [shaperules](https://sofeikov.github.io/shaperules/) `sr.requires` to solve which axes must match and what shape each function returns.

!!! info "Deterministic static analysis — not an LLM"
    `numty_infer` uses **no LLM, no API keys, and no probabilistic guessing**. Every inferred dimension, linear formula (`"b+1"`, `"t-1"`), and residual precondition (`d % 4 == 0`) is derived algebraically from AST lowering, `shaperules.requires`, and `mypy` call-site observations. Runs offline, produces the same byte-exact diff on every run, and skips anything it cannot prove rather than inventing shapes.

```sh
python -m numty_infer src/                         # whole repo (prints unified diff)
python -m numty_infer --default-dtype F64 model.py # single file with no callers
```

By default it prints a unified diff and leaves files untouched. Add `--in-place` to edit files in place, `--stubs DIR` to emit `.pyi` stub files instead, and `--verify` (optionally with `--rollback`) to check the result with `mypy` + `numty_plugin`. On PyTorch `nn.Module` classes, `numty_infer` also reads `__init__`-bound stateful layers (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.BatchNorm*`, `nn.Flatten`, `nn.Softmax`, `nn.Sequential`, spatial-preserving `nn.Conv*`) to infer `forward` signatures even without call sites.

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

1. It runs `mypy` with `numty_plugin` and `NUMTY_INFER_EXPORT` in an isolated shadow directory to harvest observed array ranks and dtypes at every cross-file call site (including calls through `@jax.jit` and `nn.Module.__call__` — no `--default-dtype` needed when functions are called anywhere in the repo).
2. It lowers straight-line function bodies — inlining imported same-repo helpers — into `shaperules.chains.Chain` and solves unified signatures with `sr.library(lib).requires(...).parts(generic=True)`.
3. Newly inferred signatures feed into the next round (up to `--max-rounds`, default 3) so types propagate across `train.py` → `model.py` → `layers.py` until convergence.

For example, given an unannotated 3-file project (`train.py` calls `model.mlp` with `float32` arrays, which calls `layers.linear`):

```sh
python -m numty_infer src/ --in-place --verify --rollback
```

- `model.py`: `def mlp(x: F32["n m"], w1: F32["m k"], b1: F32[k], w2: F32["k p"], b2: F32[p]) -> F32["n p"]:`
- `layers.py`: `def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:`

With `--rollback`, any inferred function whose signature surfaces a new `mypy` error (such as a real transposed-weight bug in a caller) is rolled back while every other verified function stays annotated, and the surfaced diagnostic is printed to stderr. See the full walkthrough in [Inferring a whole repo](../examples/infer-repo.md).

Prefer not to touch `.py` files at all? Emit `.pyi` stubs instead, and check the code that calls yours:

```sh
python -m numty_infer src/ --stubs stubs/
MYPYPATH=stubs:src mypy app.py
```

Name only the callers on the command line, and put `stubs` before `src` in `MYPYPATH`. mypy reads a file that you name in place of its stub, so `mypy src/` does not use the stubs. To check the calls inside `src/` too, annotate the files with `--in-place`.

Give `numty_infer` the directory that your imports start from: `stubs/` gets the same tree. A package with a stub in it gets an `__init__.pyi`, since mypy skips the stub without one.

A stub is partial. It states the inferred signatures, the classes with their bases, the members of each enum, and the fields of each `TypedDict` and `NamedTuple`. The rest is `Any`: `def __getattr__(name: str) -> Any` in the stub answers for each name that it does not state. So `from layers import SCALE` is no error, and a misspelled name, as in `from layers import SCALES`, is no error either. mypy without the stubs reports that one.

Some functions and classes have no signature in a stub, since a caller would get an error for right code: a class that is `Generic`, a `Protocol` or has a metaclass, an enum with a base that `numty_infer` does not know, and a function under a decorator that adds attributes, such as `@jax.custom_vjp` or `@functools.lru_cache`. `@jax.jit` stays in the stub, so `step.lower(x)` and the shape of `step(x)` are both there. A stub starts with `# mypy: ignore-errors`. It is about the stub alone: a method can override another one with other sizes. The errors in your callers stay.

Already have bare `np.ndarray`, `npt.NDArray[np.float32]`, `jax.Array`, or `torch.Tensor` annotations? Pass `--refine` to upgrade them to shaped `F32[...]` / `F64[...]` heads without touching already-shaped signatures.

## NumPy, JAX, PyTorch and MLX

`numty_infer` detects each function's library automatically and runs `shaperules` in that library's dialect. The array annotations of the parameters decide first (`x: torch.Tensor`, or `F32` from `numty.torch`), then the call sites, then the calls in the body. Where the body calls no library, an argument that is not read further still says the library: `f(jnp.tanh(xs))` gives `f` the types of `numty.jax`. An annotation such as `device: torch.device` does not count:

| | NumPy | JAX | PyTorch | MLX |
| --- | --- | --- | --- | --- |
| Emitted import | `from numty import ...` | `from numty.jax import ...` | `from numty.torch import ...` | `from numty.mlx import ...` |
| Detected from | `np.*`, `ndarray` calls | `@jax.jit`, `jnp.*`, `jax.nn.*`, `jax.random.*` | `nn.Module`, `torch.*`, `F.*`, `view`/`permute`/`dim=` | `@mx.compile`, `mx.*`, an `mlx.nn.Module` in a file without `torch` |
| Full reduction (`sum()`) | scalar (not array-typed) | `F32[()]` (0-d array) | `F32[()]` (0-d tensor) | `F32[()]` (0-d array) |
| `argmax` return head | `Intp` | `I32` (`I64` if `JAX_ENABLE_X64=1`) | `I64` | `U32` |
| `squeeze(1)` on `(b, c)` | pins `c = 1` | pins `c = 1` | `c` stays symbolic, no return annotation | pins `c = 1` |
| `--refine` targets | `np.ndarray`, `NDArray[...]`, `LooseArray` | `jax.Array` | `torch.Tensor` | `mx.array` |
| Model method | | | `forward` | `__call__` |

In NumPy, `x[0]`, `x.sum(axis=0)` and `x @ y` of 1-d arrays are numbers too, as `x.sum()` is, so a function that returns one gets no return annotation. `x[0, ...]` is an array, `F64[()]`.

A function over the Array API standard (`xp: Namespace`, `xp = x.__array_namespace__()`, or `import array_api_strict as xp`) gets `from numty.array_api import ...`, whatever arrays its callers give it. A full reduction is `F32[()]`, and `argmax` returns `Integer`, since the standard fixes no width. See [The Array API standard](array-api.md#inferring-annotations).

If a single file mixes libraries (for example a NumPy helper and a `@jax.jit` function), the primary library uses `from numty import ...` and secondary heads are qualified (`import numty.jax as _numty_jax` → `_numty_jax.F32[...]`) so names never collide. The heads are qualified as well (`_numty.F64[...]`) when the file has its own `F64`, and in a whole-repo run also when a module that has its own `F64` imports all of the file with `*`.

## How ranks, names and dtypes are found

`numty_infer` never guesses a rank or dtype out of thin air:

- **Ranks** come from `.shape` / `.size()` unpacking (`batch, inp = x.shape`), `assert x.ndim == 3`, guard-and-raise checks (`if x.ndim != 3: raise ValueError(...)`), explicit `transpose((0, 2, 1))` / `permute(0, 2, 1)`, `einsum("ij,jk->ik", a, b)`, existing partial numty annotations, equal-rank propagation across `concatenate` / `cat` / `stack`, or call sites (same-file constructors or cross-file `NUMTY_INFER_EXPORT` harvesting). The body states a rank only where each call runs the code: not in a branch, a loop or a `try`, and not after an `if` that can return. A parameter for which the function has a branch, as in `if x.ndim == 1: ...`, takes more than one rank and gets no annotation. The same goes for a parameter that the calls give arrays of different ranks. A function that passes its own argument on counts as such a call: after `def report(x): return normalize(x)`, `normalize` gets the ranks that `report` gets. It gets them too when `report` passes `v` on after `v = np.asarray(x)`. An argument whose type is not known does not count. When you give one file and no directory, a call of a method such as `model.fit(x)` does not count either, and neither does `unit(v)` in `for v in vs:`.
- **Axis names** reuse the names already written in `.shape` / `.size()` unpacking, `einsum` subscripts, or existing partial annotations, falling back to short non-colliding letters (`n`, `m`, `k`, ...). A name that the module or the class uses for something else is not taken: after `hid = 64`, the axis `hid` gets another name. After `from config import *`, the same goes for each name that the module reads and does not define, and in a whole-repo run for each name of `config`. Ready-made prelude names (`batch`, `hid`, `features`, ...) are imported from `numty` / `numty.jax` / `numty.torch`; only non-prelude 1-d dim names emit a `TypeVar`.
- **Dtypes** come from call sites when present (mixed float dtypes widen to `Floating`, mixed integer dtypes to `Integer`), or from `--default-dtype HEAD` (for example `--default-dtype F64` or `--default-dtype F32`). A parameter that gets integers from one call and floats from another has no head that fits, so it gets no annotation, with `--default-dtype` too. Functions whose dtype is still unknown are skipped rather than guessed. A parameter that gets complex numbers has no head in `numty` and `numty.jax`, so it gets no annotation there either. A `dtype` that a call states is read, by name or by position: `np.sum(x, axis=0, dtype=np.float32)` gives `F32`. When its value is not known, as in `x.astype(DT)`, the function gets no return annotation. The same goes for `np.sum(x, **options)`, where `options` can hold `keepdims=True`. Without a `dtype`, the result type follows the rules of the library: for `x: I32["n"]`, `np.exp(x)` and `x / 2` give `F64` in NumPy, and `jnp.exp(x)` gives `F32` in JAX.
- **Numbers** are told from arrays before `x * s` gets the shape of `x`. A name counts as a number when its value is one: `eps = 1e-6`, `d = x.shape[1]`, `np.sqrt(d)`, `x.sum()` in NumPy, a constant at the top of the module, or a parameter that is annotated as a number. A parameter with no annotation counts as a number too, unless its default is `None` or an array, the body uses it as an array, or another function gives it an array that it computes, as in `add_bias(x @ w, b)`. When the value is something else that `numty_infer` does not follow, such as `w = self.w` or `w = table[idx]`, `x * w` has an unknown shape and the function gets no return annotation.
- **Relationships and return shapes** come from lowering the straight-line body (including `matmul`/`@`, broadcasting, slicing, `reshape`/`view`, `flatten(start_dim)`, `transpose`/`permute`/`swapaxes`/`moveaxis`, `squeeze`/`unsqueeze`/`expand_dims`, `concatenate`/`cat`/`stack`, `diff`, `pad`, `tile`, `repeat`/`repeat_interleave`, `vecdot`, `einsum`, `where`, `masked_fill`, `view_as`/`expand_as`, reductions, `cumsum`/`cumprod`, `jax.nn.*` / `F.*` activations, and `assert` / `if ... raise` guards) into a `shaperules.chains.Chain` and solving `sr.library(lib).requires(chain).parts(generic=True)`: shared axes unify, linear equalities become formulas (`"b+1"`, `"t-1"`, `"2*m"`), and non-linear dims (such as `d // 4` or `c*h*w`) degrade honestly to `int`.

A name has the shape of the value it holds at that line. `a, b = b.T, a.T` and `a, *rest = (b.T, 1)` are followed. After a loop, a branch, `with ... as x`, `:=` or a nested function that gives `x` another value, the shape of `x` is not known, and nothing is inferred from it. A function that can return from inside a block gets no return annotation, and neither does a generator.

A parameter with the default `None` gets `F64[n] | None`. With a number as the default it gets no annotation. The same goes for a parameter that one call gives a number or a list and another an array, as in `scale(x, 2.0)` and `scale(x, np.ones((8, 3)))`. When the body cannot run for a number, as with `n, m = x.shape`, the annotation is written, and mypy reports the call with the number. With an array as the default, such as `np.zeros(3)`, it gets one only when that has no named size, since the default does not have the size of every call.

The sizes that your annotations state are used as they are: `x: F64["N 4"]` with `return x.T` gives `F64["4 N"]`. A return annotation is written only when it is right for every call that the annotations allow. With `a: F64["N"]` and `b: F64["M"]`, `a + b` has size `N` except when `N` is 1, so it gets none. `assert a.shape == b.shape` in the body settles it. In PyTorch, `x.squeeze(1)` with `x: F32["n m"]` has one axis less when `m` is 1, so it gets none either.

For `a + b` with no annotations, both arrays get the same sizes. An array that a call gives with size 1 gets `int` there: with `f(np.ones((4, 3)), np.ones((1, 3)))` in the file, `a: F64["n m"]` and `b: F64["int m"]`. `expand` and `broadcast_to` are there to repeat an axis of size 1, so `o.expand(o.shape[0], 5)` gives `o: F32["n int"]` and the return `F32["n 5"]`, whatever the calls are.

Two names say that two sizes differ. An operation that `numty_infer` does not follow can need them equal: `x[m > 0]`, an operation in a branch or a loop, or a call of a function that it does not know. Two sizes that meet in such an operation get two names only when a call in the file shows that they differ. Otherwise one of them gets `int`. For example, `p[np.arange(len(y)), y]` gives `p: F64["n m"]`, `y: I64[int]`, and `p[y, 0]` with 4 rows and 6 positions gives `y: I64[k]`. A call shows nothing when it does not always run the operation, when one of the sizes is 1, or when the operation gets a part such as `x[1:]`. A size that the body names, as in `k = y.shape[0]`, keeps its name, and the other array gets `int`. When the body names both, the later parameter gets `int`. Two axes of one array follow the same rule: `a + a.T` in a loop gives `a: F64["int int"]`. When the body gives them two names, as in `b, t, d = x.shape`, they keep the names, unless each call in the file gives them one size. An array such as `np.eye(3)` makes the last two axes equal, so `x + np.eye(3)` gives `x: F64["int int"]`, and `x * np.array([1.0, 2.0, 0.5])` keeps the names.

Existing user-written annotations on parameters or returns are never overwritten (unless `--refine` is passed for bare unshaped array annotations).

## CLI options

| Flag | Effect |
| --- | --- |
| *(default)* | Print a unified diff to stdout; leave files unchanged. |
| `--default-dtype HEAD` | Head to use when a parameter's dtype is not observed from call sites (`F64`, `F32`, `I64`, `Floating`, ...). |
| `--in-place` | Splice inferred annotations back into the source files. |
| `--stubs DIR` | Write inferred `.pyi` stub files mirroring the source tree under `DIR` without modifying `.py` files. Check the callers with `MYPYPATH=DIR:src mypy app.py`. |
| `--refine` | Upgrade bare unshaped annotations (`np.ndarray`, `NDArray[...]`, `LooseArray`, `jax.Array`, `torch.Tensor`) to shaped heads. |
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

If the function already checks a condition with `assert t >= 2`, `assert a != b` or `if t < 2: raise ValueError(...)`, `numty_infer` feeds that fact into `shaperules` and omits the satisfied guard.

## What it infers and what it leaves alone

- **Inferred:** straight-line top-level functions and class methods (including `@jax.jit`, `@mx.compile`, `nn.Module.forward` and `mlx.nn.Module.__call__`) across NumPy, JAX, PyTorch and MLX, with cross-file call-site harvesting, multi-round fixed-point convergence, and same-repo helper inlining. A helper is inlined only when the call runs its body as written: not under a decorator such as `@jax.vmap`, and not when the caller has its own variable of that name.
- **Left alone (never guessed):** `@overload` functions, functions under a decorator that calls them for each row, such as `@jax.vmap` or `np.vectorize` (the body gets `(d,)` and the callers give `(n, d)`), functions with loops or non-guard branches (`for`/`while`/`if-else`/`try`), functions whose parameter ranks or dtypes cannot be observed (unless `--default-dtype` is supplied), dynamic reshape/slice targets, and stateful PyTorch layers (`nn.Linear`, `nn.Conv2d`) whose shapes live in `__init__` arguments.

The examples on this page and in [Inferring a whole repo](../examples/infer-repo.md) are pinned by [tests/test_infer.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer.py), [tests/test_infer_repo.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer_repo.py), [tests/test_infer_libs.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer_libs.py), and [tests/test_infer_docs.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer_docs.py).
