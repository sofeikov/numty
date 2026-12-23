# Development

## Working from a checkout

```sh
uv venv
uv pip install mypy numpy pytest ty==0.0.97
```

```sh
PYTHONPATH=. uv run mypy demo.py      # expect 2 errors: rank, size
uvx ty@0.0.97 check numty/__init__.py demo.py  # the same 2 errors, none in numty/
uv run pytest                         # full suite: runtime, mypy- and ty-driven
```

JAX is optional, as polars and numba are. The JAX tests skip without it, so run them with it installed:

```sh
uv run --with jax pytest tests/test_jax.py
```

The same holds for PyTorch. The `torch` extra takes torch's CPU wheel when installed from this checkout:

```sh
uv run --extra torch --with jax pytest tests/test_torch.py
```

The ty run ends in `Found 2 diagnostics`, both `invalid-argument-type` on `demo.py:30` and `demo.py:34`; `uvx pyright@1.1.408 --pythonpath .venv/bin/python numty/__init__.py demo.py` reports the same two (without `--pythonpath` it cannot find numpy). ty 0.0.97 is pinned in the dev group, and `tests/test_ty.py` holds the ty line to exactly those two.

## Writing Markdown

One paragraph or list item per line, however long: no manual line breaks, and no line-length limit to track. The editor wraps it. `tests/test_markdown.py` fails on a wrapped paragraph in any tracked `.md` file, and this rewrites them:

```sh
python -m tests.markdown_lines --write
```

Code blocks, tables and HTML are left as written.

## The rules it shares: shaperules

The dim algebra (the canonical forms `N+1`, `N//2`, `H*W` and their arithmetic), the dtype promotion and the result type of each ufunc are not in this repository. They are [shaperules](https://github.com/sofeikov/shaperules), a library of NumPy's shape and dtype rules with no type checker in it, so that code other than a mypy plugin can use the same rules. [numty_plugin/_forms.py](https://github.com/sofeikov/numty/tree/main/numty_plugin/_forms.py) and [numty_plugin/_dtypes.py](https://github.com/sofeikov/numty/tree/main/numty_plugin/_dtypes.py) re-export them under the plugin's names and keep what is numty's own: how an unknown size is named, and the names numpy's stubs give the element types. The plugin has no list of ufuncs of its own: which solver a ufunc call goes to, what it returns and whether NumPy has a loop for the operand types are read from shaperules' tables, which are generated from NumPy. So are the dtype a reduction or a running total returns (`reduce_dtype`: the sum of an int8 array is int64) and what several operands promote to together (`result_type`, Python numbers included).

The rules that drop, add or reorder axes are shaperules' too: the reductions, `squeeze`, `expand_dims`, `transpose`, `swapaxes` and `moveaxis`, and so is whether a `partition` or `argpartition` kth fits its axis. [numty_plugin/_rules.py](https://github.com/sofeikov/numty/tree/main/numty_plugin/_rules.py) carries a shape into the rule and its answer back. A literal size goes in as itself and every other size as a name of its own, since these rules move sizes and never compare two of them. A `*Ts` goes in as a shaperules run of axes, one per TypeVarTuple (`_run`), so every rule that takes runs answers for `*Ts` shapes too, and the plugin has no `*Ts` logic of its own for them. The plugin reads the shape and the axis out of mypy's types, and writes the error message and its code from what the rule refused.

Broadcasting and the products are shaperules' as well (`_broadcast_result`, `_matmul_result`, and `_product_result` for `dot`, `inner`, `vecdot` and `tensordot`, whose operands may hold a `*Ts`), and so is which tensordot axes are refused and which source shapes `broadcast_to` refuses, a `*Ts` in the array or the target included. These rules compare sizes, so a size goes in as what the plugin knows of it (`_rule_size`): a literal as itself, a named size or a formula as its canonical form, and an unknown minted at a call site, a plain `int` or `Any` as a name of its own, from which nothing is proven. The rule answers with the proven axes, the sizes that never fit, and a `Doubt` for each axis it could not decide. What a doubtful axis becomes is the plugin's policy (`_doubtful_axis`): the `[numty-names]` report for two different names, the named side against an unknown, a fresh unknown otherwise; for `broadcast_to` the rule's doubts name the axes. `concatenate`, `stack` and the stacking helpers ask the rule the same way which sizes never agree across the items, one name that two axes need to be two different sizes included. `tile`, `repeat` and `pad` ask the rule for the shape, counts and widths that are sizes included, and whether a negative one is refused; a size the rule computes comes back through `_rule_back`. The `[numty-cast]` report asks the rule's `can_cast` with `casting="same_kind"`, and the size tests around the call (`if n == m:`, `assert d % 4 == 0`) are given to a rule in doubt as facts (`_asked` in [numty_plugin/_guards.py](https://github.com/sofeikov/numty/tree/main/numty_plugin/_guards.py)). The length of a slice with literal bounds over a named axis is the rule's `slice_length` (`_sliced_size`). A reshape asks the rule what -1 stands for and whether the element counts can ever be equal (`_reshape_inferred`, `_reshape_never_fits`); how a request that cannot be checked is tracked stays the plugin's. `a[key]` is the rule's `index` (`_solve_getitem`), for a fixed rank and around a `*Ts` alike: which axes the key takes, where the block of index arrays and masks goes, integer bounds, mask fits and too many indices. The plugin reads the key out of mypy's types and keeps four things: the length of a slice it has a reading of its own for (bounds that are sizes or variables, literal bounds on a named axis), given to the rule as a whole axis of a size that comes back as that length; the broadcast of the index arrays and mask counts (`_broadcast_result`); a mask's count; and the check of the positions an index array holds.

To try a change to shaperules against numty before it is released, build its wheel and install it over the published one:

```sh
(cd ../shaperules && uv build --wheel)
uv pip install --reinstall ../shaperules/dist/shaperules-*.whl
```

## Repository layout

- [numty](https://github.com/sofeikov/numty/tree/main/numty/__init__.py) — rank aliases, generic shape bases, `FlexArray` rank-polymorphic base, `narrow` witness helper, shape-preserving `ident`, loose `matmul` fallback, familiar-style heads (`F64` and friends) with ready-made dims (`batch`, `features`, …) plus the PEP 561 `py.typed` marker.
- [numty/jax.py](https://github.com/sofeikov/numty/tree/main/numty/jax.py) — `numty.jax`: the array type `Array[shape, dtype]` and the heads for JAX. Importing it imports JAX; `import numty` does not.
- [numty/torch.py](https://github.com/sofeikov/numty/tree/main/numty/torch.py) — `numty.torch`: the tensor type `Tensor[shape, dtype]` and the heads for PyTorch. Importing it imports torch; `import numty` does not.
- [numty_plugin](https://github.com/sofeikov/numty/tree/main/numty_plugin/) — the solver.
- [tests/test_jax.py](https://github.com/sofeikov/numty/tree/main/tests/test_jax.py) — the JAX fixtures ([tests/jax_fixtures](https://github.com/sofeikov/numty/tree/main/tests/jax_fixtures)), pinned line by line, and the differential test against JAX ([tests/jax_differential.py](https://github.com/sofeikov/numty/tree/main/tests/jax_differential.py)).
- [tests/test_torch.py](https://github.com/sofeikov/numty/tree/main/tests/test_torch.py) — the PyTorch fixtures ([tests/torch_fixtures](https://github.com/sofeikov/numty/tree/main/tests/torch_fixtures)), pinned line by line, and the differential test against torch ([tests/torch_differential.py](https://github.com/sofeikov/numty/tree/main/tests/torch_differential.py)).
- [demo.py](https://github.com/sofeikov/numty/tree/main/demo.py) — good and bad usages, clean under both checkers except the two intentional errors.
- [bench/](https://github.com/sofeikov/numty/tree/main/bench) — realistic benchmark (MLP training, math library, 17 of 18 seeded mistakes caught), with its own scorecard in [bench/README.md](https://github.com/sofeikov/numty/tree/main/bench/README.md).
- [bench/hunt/](https://github.com/sofeikov/numty/tree/main/bench/hunt) — the bug-hunt bench: code extracted from six libraries with 674 seeded shape bugs. It is scored on demand, locally with `score.py --jobs N` or with the `Bug-hunt bench` workflow, and is not part of CI; see [bench/hunt/README.md](https://github.com/sofeikov/numty/tree/main/bench/hunt/README.md).
- [tests/test_runtime.py](https://github.com/sofeikov/numty/tree/main/tests/test_runtime.py) — shapes, values, narrowing accept/reject (also under `python -O`), `isinstance` against heads.
- [tests/test_static.py](https://github.com/sofeikov/numty/tree/main/tests/test_static.py) — runs real mypy over [fixtures](https://github.com/sofeikov/numty/tree/main/tests/fixtures/static_ok.py): each bad one must fail with our message, and `reveal_type` pins must show precise shapes on the good paths. The `f64_ok` + `bad_f64_*` fixtures do the same for the familiar-style heads (clean end-to-end MLP included).
- [tests/test_differential.py](https://github.com/sofeikov/numty/tree/main/tests/test_differential.py) + [tests/differential.py](https://github.com/sofeikov/numty/tree/main/tests/differential.py) — the differential oracle: generated numpy expressions, numty's type against numpy's result (see [Checked against numpy](internals/checked-against-numpy.md)).
- [tests/test_dim_algebra.py](https://github.com/sofeikov/numty/tree/main/tests/test_dim_algebra.py) — properties of the symbolic dim algebra, generated with Hypothesis and checked at every assignment of small sizes, 0 and 1 included: form arithmetic matches integer arithmetic, a size has one spelling however it was built, "provably unequal" is never claimed for forms some sizes make equal, forms survive the cache round trip, and a printed formula evaluates to its form. String dims are checked through mypy against Python's own arithmetic.
- [tests/test_ty.py](https://github.com/sofeikov/numty/tree/main/tests/test_ty.py) — runs the pinned ty over `numty/__init__.py demo.py` (exactly the 2 demo errors) and over [flex_portable.py](https://github.com/sofeikov/numty/tree/main/tests/fixtures/flex_portable.py) (`FlexArray` keeps its rank checks without the plugin).
- [numty_convert](https://github.com/sofeikov/numty/tree/main/numty_convert/) + [tests/test_convert.py](https://github.com/sofeikov/numty/tree/main/tests/test_convert.py) — the jaxtyping bridge: one-time annotation rewrite with goldens for every dim kind and an end-to-end MLP (clean + seeded-bug twins in [fixtures](https://github.com/sofeikov/numty/tree/main/tests/fixtures/jaxtyping_mlp.py)).
- [numty_infer](https://github.com/sofeikov/numty/tree/main/numty_infer/) + [tests/test_infer.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer.py) — annotation inference built on `shaperules.requires`, decoupled from `numty_plugin` and sharing span-splicing helpers in [_numty_source](https://github.com/sofeikov/numty/tree/main/_numty_source/) with `numty_convert` and `numty_codmod`.
- [tests/test_codmod_repairs.py](https://github.com/sofeikov/numty/tree/main/tests/test_codmod_repairs.py) and [tests/test_adapter_notes.py](https://github.com/sofeikov/numty/tree/main/tests/test_adapter_notes.py) — the edits `numty_codmod --repairs` makes and the notes under mypy's shape errors. The changed code is checked with mypy and run with the library.
