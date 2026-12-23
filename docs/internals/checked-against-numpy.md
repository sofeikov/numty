# Checked against numpy

The fixtures pin the cases someone thought of. The differential oracle covers the ones nobody did: it generates numpy expressions, asks mypy+numty for the type of each, evaluates the same text with numpy, and compares. A run fails when

- numty claims a shape or dtype numpy does not produce,
- numpy rejects an expression that numty gave a fully concrete type with no diagnostic (concrete mode, `CLAIM_ON_ERROR`),
- numpy rejects a symbolic expression under *every* small size assignment (1-3 for each name, including equal names) with no diagnostic (issue #183, `MISSED_ERROR`), or
- numty reports a shape error on an expression numpy accepts. For a symbolic expression that means accepts at every set of sizes tried: an error there is about sizes in general (see [Limitations](limitations.md#symbolic-sizes)).

Losing precision (an unknown dim, `Any`, a bail) is allowed only when the rejection is unprovable: some size assignment would make the expression work (`F64[N] + F64[M]` with `N == M`). An assignment-proof rejection is a miss, not prudence. `SIZE_ASSIGNMENTS` keeps names distinct (and never 1) by design, so it cannot make this distinction on its own; the oracle probes 1-3 including equal names separately. TypeError dtype loops, `cross` with a repeated name, `repeat`/`vdot`/ stacking with cross-position same-name conflicts, and helpers / formulas / `*Ts` (which need formula/prefix reasoning) stay unprovable for now as follow-up. Two modes share the machinery. Concrete mode builds operands with literal shapes across twelve dtypes. Symbolic mode wraps the expression in a function with `F64[N, M]`-style parameters, calls it with fixed sizes, and substitutes them into the revealed dims, so `N+1`, `N*M` and `N//2+1` are checked as arithmetic. A symbolic answer is a claim about every size, so each case is evaluated under four assignments from one mypy run: odd sizes, even sizes, and two with an empty axis. Parameters may carry formulas themselves (`F64[N, "N+1"]`), so rules also meet inputs that are already expressions. Parameters may also carry a variadic prefix (`F64[Unpack[Ts], N, M]`), instantiated at runtime with prefixes of rank 0, 1 and 2; every such case is evaluated under each prefix, and a revealed `*Ts` is substituted with the prefix before the shape is compared.

Symbolic mode also calls generic functions it writes itself, such as `def g(x0: F64[N, "N+1"]) -> F64["2*N", M]`, with arguments in the caller's own names. There is no numpy answer for those, so the oracle carries its own reading of a signature: bind the names from the argument shapes, then build what the return spells. numty's answer at the call site has to match it. Half of these are declared on a class, as an instance method, a static method, a class method or `__call__`, since methods reach the plugin by a different path than functions. Some helpers carry `*Ts` themselves (e.g. `def g(x0: F64[Unpack[Ts], M]) -> F64[Unpack[Ts], "M+1"]`); the reference binds the shared prefix from the actual arrays and solves the suffix like before.

The suite runs a small fixed-seed sample of both modes plus every expression the oracle has caught so far, pinned by hand. For a longer hunt:

```bash
NUMTY_FUZZ_SEEDS=1-30 NUMTY_FUZZ_COUNT=700 uv run pytest tests/test_differential.py
```

```bash
PYTHONPATH=. python -m tests.differential --seeds 1-30 --count 700
```

Each disagreement prints the expression, numty's type and numpy's result:

```text
CLAIM_ON_ERROR: np.searchsorted(np.ones((3, 3)), np.ones((6,)))
    numty: numpy.ndarray[tuple[Literal[6]], numpy.dtype[numpy.signedinteger[...]]]
    numpy: raises ValueError: object too deep for desired array
```

What it does not cover: wrong answers that come from numpy's own stubs on calls numty does not hook are listed in `KNOWN_GAPS` in `tests/differential.py` rather than failed (two entries today: `cov`/`corrcoef` and `digitize` on complex input). In symbolic mode, rejections that survive every small size assignment are split from the unprovable bucket (`numpy raises, not flagged (unprovable)`) and fail as `MISSED_ERROR`; the remaining unprovable (e.g. `N` vs `M`, reshape with `-1` on a size that could divide) stays allowed by design. A symbolic dim that comes out negative at the sizes used (`N-1` on an empty axis) is counted as a known gap too; see [Limitations](limitations.md#symbolic-sizes).

## Rules found by calling numpy

`tests/test_found_rules.py` checks numty's hand-written rules for `kron`, `outer`, `matmul`, `convolve`, `correlate`, `append`, `meshgrid`, `take`, `tile`, `repeat` and `pad` against rules found by calling numpy. shaperules' `find_rule` calls the function on arrays of zeros at many small sizes, fits each axis of the result with a formula over the operands' sizes, and holds the formula to sizes the fit never saw. It also lists the sizes the function needs equal. For each case the test writes two calls: one where those sizes share a name, whose revealed shape must be the found formula, and one where every size is a name of its own, which numty must report exactly when the function needs two sizes equal.

A found rule is evidence on the sizes tried, not a proof, so it checks numty's rules and does not replace them. It runs on the numpy under test, so both numpy versions in CI check it.

## And against JAX

`tests/jax_differential.py` is the same oracle for JAX. `jax.numpy` keeps NumPy's names, so each concrete expression the generator writes is also a JAX expression once `np.` is read as `jnp.`. Text JAX has no reading of (an `out=` argument, an in-place write, a NumPy-only module) is dropped. mypy+numty gives the type of the rest and JAX evaluates it. A run fails when

- numty claims a shape or dtype JAX does not produce,
- JAX rejects an expression that numty gave a fully concrete type with no diagnostic, or
- numty reports a shape error on an expression JAX accepts.

The generator cannot write the calls only JAX has, so a fixed list (`library_cases`) covers them: the activations of `jax.nn` and the samplers of `jax.random` over eight dtypes and four shapes, the functions of `jnp.linalg` that JAX defines under `jax.jit`, and each call JAX takes otherwise than NumPy that an earlier run found (`abs` of a complex array, a power with a bool array, `argsort` of an array of no axes, a list as an index).

JAX has two modes, and the oracle runs in both. `JAX_ENABLE_X64=1` turns the 64-bit types on for JAX and for the plugin alike; JAX reads it at import, so that mode runs in a process of its own.

The latest long run (seeds 101-130 at 400 expressions each, JAX 0.12.1, NumPy 2.5.4, mypy 2.4.1, shaperules 0.14.0) compared 11,504 expressions in each mode and had **no disagreements**. In the 32-bit mode 7,077 types matched JAX's, and of the 3,654 expressions JAX rejects 2,804 were reported before running. In the 64-bit mode 6,934 matched and 2,713 were reported. For the rest (773 and 916 expressions JAX accepts) numty claimed no concrete type. The fixed list is 1,422 expressions, with no disagreements in either mode.

The suite runs a small fixed-seed sample (`tests/test_jax.py`, skipped without JAX; CI installs it). For a longer hunt:

```bash
NUMTY_JAX_SEEDS=1-20 NUMTY_JAX_COUNT=400 uv run --with jax pytest tests/test_jax.py
```

```bash
PYTHONPATH=. uv run --with jax python -m tests.jax_differential --seeds 1-20 --count 400
```

```bash
JAX_ENABLE_X64=1 PYTHONPATH=. uv run --with jax python -m tests.jax_differential --seeds 1-20 --count 400
```

What it does not cover: named sizes (the symbolic mode of the NumPy oracle is not run for JAX; the solvers are the same code, and the JAX fixtures pin a few annotated functions), and the transformations (`jax.grad`, `jax.vmap`), whose results numty does not type.

## And against PyTorch

`tests/torch_differential.py` is the oracle for torch. torch spells most calls otherwise than NumPy, so each concrete expression the generator writes is rewritten as the torch text that calls the same operation: `np.concatenate(..., axis=1)` becomes `torch.cat(..., dim=1)`, `np.transpose` becomes `torch.permute`, `astype` becomes `to`. Text torch has no call for (an `out=` argument, `numpy.linalg`, a NumPy-only function) is dropped. The torch text need not compute what the NumPy text did; only numty's answer for the torch text is compared, with torch's. A run fails when

- numty claims a shape or dtype torch does not produce,
- torch rejects an expression that numty gave a fully concrete type with no diagnostic, or
- numty reports a shape error on an expression torch accepts.

Two outcomes are not compared: a call torch has no kernel for on the CPU (`NotImplementedError`, as for `bool @ bool`), which says nothing about shapes, and an integer division by a zero among the values.

The fixture tests also pass on torch 2.6, the oldest release the `torch` extra takes. There the fixed list has two disagreements, both a call a later release added: `nansum` and `nanmean` of a complex tensor have a type, and torch 2.6 refuses them.

The generator cannot write the calls only torch has, so a fixed list (`library_cases`) covers them over nine dtypes: the activations of `torch.nn.functional` and the activation modules of `torch.nn`, the tensor methods with no NumPy name (`view`, `expand`, `repeat`, `topk`, `unbind`, the casts), the in-place operations, tensors of no axes and Python numbers in arithmetic, and each call torch takes otherwise than NumPy that an earlier run found.

The latest long run (seeds 101-130 at 400 expressions each, torch 2.15.0, NumPy 2.5.4, mypy 2.4.1, shaperules 0.15.0) compared 7,948 expressions and had **no disagreements**: 4,931 types matched torch's, and of the 2,816 expressions torch rejects 1,350 were reported before running. For the rest (201 expressions torch accepts) numty claimed no concrete type. The fixed list compared 4,659 expressions, with no disagreements.

The suite runs a small fixed-seed sample (`tests/test_torch.py`, skipped without torch; CI installs it). For a longer hunt:

```bash
NUMTY_TORCH_SEEDS=1-20 NUMTY_TORCH_COUNT=400 uv run --extra torch pytest tests/test_torch.py
```

```bash
PYTHONPATH=. uv run --extra torch python -m tests.torch_differential --seeds 1-20 --count 400
```

What it does not cover: named sizes (the torch fixtures pin a few annotated functions and modules), layers with parameters, and autograd, none of which numty types.

## And against MLX

`tests/test_mlx.py` holds a fixed list of 273 MLX expressions (`mlx.core` calls, `mlx.nn` layer calls and parameters, and calls MLX refuses), plus a matrixed dtype-by-op differential test (`test_mlx_differential_matrix`). Each is type-checked by mypy+numty and evaluated by MLX 0.32.5 on its CPU device, the device shaperules measured. A run fails when

- numty claims a shape or dtype MLX does not produce,
- MLX rejects an expression numty gave a type with no diagnostic, or
- numty reports an error on an expression MLX accepts.

On the latest run (MLX 0.32.5, shaperules 0.20.1) there were **no disagreements**: 224 types matched MLX's, the 45 expressions MLX rejects were all reported, and for 4 (`mx.where(m, a, 0.0)`, `mx.clip(a, 0, 1)`, and non-float32 inputs to `nn.Linear`) numty conservatively left the dtype or type unclaimed.

```bash
uv run --extra mlx pytest tests/test_mlx.py
```

## And against the Array API standard

`tests/test_array_api.py` type-checks 11,836 expressions over `xp: Namespace` and evaluates each with array-api-strict, the standard's reference: every elementwise function, operator and linear-algebra function over the 13 element types or their 169 pairs, every function that has an axis over seven shapes, and 81 keys, read and, where Python allows, written. A run fails when numty claims a shape or element type that array-api-strict does not produce, reports an expression it accepts, or gives a type to one it refuses.

On the latest run (array-api-strict 2.6.1, shaperules 0.20.1) there were **no disagreements**: 5,889 expressions are accepted by both, 5,947 are refused by both. The expressions leave out what numty is known not to report, which the [guide](../guide/array-api.md#what-stays-unknown) lists.

```bash
uv run --extra array-api-strict --with jax pytest tests/test_array_api.py
```
