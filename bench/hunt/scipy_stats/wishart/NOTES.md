# scipy.stats wishart and invwishart: notes

Upstream: scipy v1.18.1, commit e4e854eaa8f18d807cd3496028e257e36caa93cc.
numty: branch `claude/hunt-scipy-stats`, commit 28c2530 (mypy 2.4.1, numpy 2.5.4).

## What was extracted

| clean.py | upstream |
| --- | --- |
| `_squeeze_output` | `scipy/stats/_multivariate.py:60-68` |
| `w_process_parameters`, `w_process_quantiles`, `_process_size` | `wishart_gen._process_parameters` `2740-2766`, `._process_quantiles` `2768-2803`, `._process_size` `2805-2817` |
| `w_logpdf_core`, `w_logpdf` | `._logpdf` `2819-2863`, `.logpdf` `2865-2892` |
| `w_mean_core`, `w_mean`, `w_mode_core`, `w_mode`, `w_var_core`, `w_var` | `._mean` `2916-2931`, `.mean` `2933-2947`, `._mode` `2949-2968`, `.mode` `2970-2987`, `._var` `2989-3008`, `.var` `3010-3024` |
| `w_standard_rvs`, `w_rvs_core`, `w_rvs` | `._standard_rvs` `3026-3076`, `._rvs` `3078-3121`, `.rvs` `3123-3152` |
| `w_entropy_core`, `w_entropy`, `_cholesky_logdet` | `._entropy` `3154-3180`, `.entropy` `3182-3201`, `._cholesky_logdet` `3203-3229` |
| `iw_logpdf_core`, `iw_logpdf` | `invwishart_gen._logpdf` `3428-3469`, `.logpdf` `3471-3495` |
| `iw_mean_core`, `iw_mean`, `iw_mode_core`, `iw_mode`, `iw_var_core`, `iw_var` | `._mean` `3519-3538`, `.mean` `3540-3558`, `._mode` `3560-3575`, `.mode` `3577-3592`, `._var` `3594-3616`, `.var` `3618-3635` |
| `iw_inv_standard_rvs`, `iw_rvs_core`, `iw_rvs` | `._inv_standard_rvs` `3637-3689`, `._rvs` `3691-3732`, `.rvs` `3734-3763` |
| `iw_entropy_core`, `iw_entropy` | `._entropy` `3765-3772`, `.entropy` `3774-3777` |
| `_multigammaln`, `_psi` | stand-ins for `scipy.special.multigammaln` and `psi` (recurrence plus the asymptotic series) |

Left out: `pdf`, the frozen distributions. `scipy.linalg.cholesky(lower=True)` is numpy's;
`cho_solve` and the BLAS `trsm`/`trmm` calls are `np.linalg.solve` and a matmul.

`ref_check.py` compares 92 cases against the installed scipy 1.18.1, all PASS: scalar, diagonal and
full scales, quantiles given as a scalar, a diagonal, one matrix and `(dim, dim, n_pts)`, draws with
a fixed seed for an integer size, a 1-tuple and a `(2, 6)` size, and the error branches.

## Annotation choices

- Sizes: `dim`, `n_pts` (quantiles; the points are on the LAST axis, `(dim, dim, n_pts)`),
  `n_draws`.
- Draws put the sample axes first: `(*size, dim, dim)`. The typed API has one sample axis:
  `shape: tuple[n_draws]`, result `F64[n_draws, dim, dim]`. A `tuple[*Ts]` shape was tried first and
  dropped: the numpy stubs refuse it in `np.zeros(shape + (d, d))`, `reshape`, `np.ndindex` and
  `size=` (`[type-var]` / `[arg-type]`), so the body needed an ignore on every sampler line. A size
  of several axes still runs (the harness uses `(2, 6)`), it has no spelling.
- `scale` is `F64[dim, dim] | F64[dim] | float`; `x` is
  `F64[dim, dim, n_pts] | F64[dim, dim] | F64[dim] | float`.
- `_squeeze_output(out: F64[*Ts]) -> ndarray[tuple[int, ...], float64] | np.float64`: the result
  rank is data.
- `*_core` functions that can return no value (`w_mode_core`, `iw_mean_core`, `iw_var_core`) return
  `F64[dim, dim] | None`.

## NUMTY ignores

| line | code | why |
| --- | --- | --- |
| 118 | `assignment` | scalar scale: `scale_a[np.newaxis, np.newaxis]`; a test on `.ndim` does not narrow the union, and the `(1, 1)` result cannot be declared for the name the scalar case fixes at 1 |
| 128 | `assignment` | same test: the 1-D and 0-d members reach the 2-D branch |
| 150 | `assignment` | same: the 2-D member is broadcast to `(dim, dim, dim)` and the 0-d member is `Any` |
| 153 | `assignment` | same: every member is lifted |
| 161 | `numty-axis, assignment` | same: the 1-D member is indexed with two slices, which numty reports as an axis error on a member the branch excludes |
| 168 | `assignment` | same: every member reaches the 3-D branch |

## Imprecision probes (reveal_type on clean.py intermediates)

Exact: `x[:, :, i]` `(dim, dim)`; `np.empty(x.shape[-1])` `(n_pts,)`; `np.empty(x.shape)`;
`np.outer(diag, diag)` `(dim, dim)`; `np.zeros(shape + (d, d))` with `shape: tuple[n_draws]`
`(n_draws, dim, dim)`; `A[..., rows, rows]` with `rows = np.arange(d)`; `np.dot(C, A[index])`.

Lost:

- `a.trace()` and `np.trace(a)` of `(dim, dim)`: `Any` (a scalar at run time).
- `np.tril(a)` and `np.triu(a)`: `ndarray[Any, Any]`, shape and dtype.
- `np.diag(x)` of a union (`F64[dim] | ...`): `ndarray[Any, Any]`.
- `np.r_[[...list comprehension...]]`: `Any`.
- `random_state.chisquare(..., size=...)` in every form: the stub type. `normal(size=(*shape,
  n_tril))` with an `int` member: `(Any, ...)`.
- `.reshape(shape + (n_tril,))` and `.reshape((d,) + shape[::-1])` with a tuple built by `+`:
  `Any`.
- `np.ndindex(A.shape[:-2])` items index `A` to `(Any, ...)`.
- `np.tril_indices` / `np.diag_indices` items: `(int,)`; `A[size_idx + tril_idx]` (a tuple built at
  run time): `Any`.

## Upstream observations (scipy 1.18.1)

None that change a result. `wishart._standard_rvs` builds the chi-square block with
`np.r_[[...]].reshape((dim,) + size[::-1]).T`, which is right only together with the reversed shape
and the transpose (mutants m13-m15 remove one of the three).

## Seeded bugs

28 mutants, each with one bug in a function body, written before numty was run on any of them.
Scored with `bench/hunt/score.py`: clean.py has 0 errors in both modes, all 28 mutants change
behaviour on the harness (21 crash, 7 silent). numty catches 11 (both modes; numty-names is on by
default) and none of the 7 silent ones. 9 cannot be caught by any shape checker, and 8 are numty
false negatives.

| file | bug kind | runtime | default | names | class |
| --- | --- | --- | --- | --- | --- |
| m01_quantiles_scalar_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m02_quantiles_diag_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`np.diag` of a union is `Any`) |
| m03_quantiles_2d_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (masked by the line-161 ignore, which the `.ndim` test forces) |
| m04_quantiles_shape_check | wrong_index | crash | - | - | uncatchable_data_dependent (a runtime comparison of shape tuples) |
| m05_w_logpdf_logdet_len | wrong_builder_dim | crash | yes | yes | caught |
| m06_w_logpdf_buffer_reversed | wrong_builder_dim | crash | yes | yes | caught |
| m07_w_logpdf_loop_bound | wrong_index | crash | - | - | uncatchable_value_only (the range of a loop index) |
| m08_w_logpdf_point_first_axis | wrong_axis | crash | yes | yes | caught |
| m09_w_logpdf_store_first_axis | wrong_axis | crash | yes | yes | caught |
| m10_w_logpdf_cho_solve_order | forgot_T | silent | - | - | uncatchable_square |
| m11_w_var_outer_scale | wrong_index | crash | yes | yes | caught |
| m12_std_rvs_cov_reshape | wrong_builder_dim | crash | - | - | numty_false_negative (reshape to a tuple built with `+` is `Any`; the assignment through a run-time index tuple is `Any` too) |
| m13_std_rvs_var_reshape_direct | other | silent | - | - | uncatchable_value_only (same shape, scrambled draws) |
| m14_std_rvs_var_no_T | forgot_T | crash | - | - | numty_false_negative (`np.r_[[...]]` and the reshape are `Any`) |
| m15_std_rvs_var_shape_not_reversed | other | crash | - | - | uncatchable_value_only (differs only for a size of several axes, which the typed API cannot spell) |
| m16_std_rvs_zeros_order | wrong_builder_dim | crash | yes | yes | caught |
| m17_std_rvs_tril_k | off_by_one_slice | crash | - | - | numty_false_negative (`tril_indices` counts are `int`, the indexed assignment is unchecked) |
| m18_w_rvs_AtA | forgot_T | silent | - | - | uncatchable_square |
| m19_w_rvs_ndindex_slice | off_by_one_slice | silent | - | - | numty_false_negative (`A[index]` with an `ndindex` item is `(Any, ...)`, so `np.dot(C, A[index])` with a 1-D row is unchecked) |
| m20_iw_logpdf_logdet_shape | wrong_builder_dim | crash | yes | yes | caught |
| m21_iw_logpdf_point_mid_axis | wrong_axis | crash | yes | yes | caught |
| m22_iw_logpdf_solve_swapped | swapped_operands | silent | - | - | uncatchable_square |
| m23_iw_var_no_outer | other | silent | - | - | uncatchable_value_only (`(dim,)` broadcasts against `(dim, dim)`) |
| m24_inv_std_zeros_order | wrong_builder_dim | crash | yes | yes | caught |
| m25_inv_std_normal_size | wrong_builder_dim | crash | - | - | numty_false_negative (`normal(size=(n_tril, *shape))` with an `int` member is `(Any, ...)`) |
| m26_inv_std_chi_size | wrong_builder_dim | crash | - | - | numty_false_negative (`chisquare(size=...)` is not solved) |
| m27_inv_std_diag_no_ellipsis | wrong_index | crash | yes | yes | caught |
| m28_iw_entropy_range | off_by_one_slice | silent | - | - | uncatchable_value_only (the sum hides the count) |

What the misses come from:

- Samplers: `chisquare` has no shape for any `size=`; `normal` loses it when one member of the
  size tuple is an `int` (m25, m26). The values are then written with an indexed assignment that is
  unchecked.
- `np.r_[[...]]`, reshape to a tuple built with `+`, and an index tuple built at run time: the whole
  `w_standard_rvs` body is `Any` up to the return (m12, m14, m17).
- `np.ndindex` items (m19).
- `np.diag` of a union (m02); the `.ndim` ignores hide one mutant (m03).

Message quality: the numty-names messages name both shapes and the two sizes. m11 reads
`broadcast at trailing axis 0 (shapes (dim, dim) vs (dim, dim*dim)): dim and dim*dim are different
names`: `dim*dim` is a product, not a name. m05 and m20 are reported 9 to 10 lines after the wrong
builder, at the first use. m08 and m21 name the callee's parameter twice (`argument 'scale', axis 0,
and argument 'scale', axis 1`), which is accurate and reads oddly.
