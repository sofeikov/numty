# scipy.stats matrix_normal and matrix_t: notes

Upstream: scipy v1.18.1, commit e4e854eaa8f18d807cd3496028e257e36caa93cc.
numty: branch `claude/hunt-scipy-stats`, commit 28c2530 (mypy 2.4.1, numpy 2.5.4).

## What was extracted

| clean.py | upstream |
| --- | --- |
| `_squeeze_output` | `scipy/stats/_multivariate.py:60-68` |
| `_eigvalsh_to_eps`, `_pinv_1d` | `_multivariate.py:71-102`, `105-121` |
| `PSD` (`__init__`, `_support_mask`, `pinv`) | `_PSD`, `_multivariate.py:168-253` |
| `mn_process_parameters`, `mn_process_quantiles` | `matrix_normal_gen._process_parameters` `1230-1294`, `._process_quantiles` `1296-1307` |
| `mn_logpdf_core`, `mn_logpdf` | `._logpdf` `1309-1345`, `.logpdf` `1347-1373` |
| `mn_rvs` | `.rvs` `1396-1435` |
| `mn_entropy_core`, `mn_entropy` | `.entropy` `1437-1473` |
| `mt_process_parameters`, `mt_process_quantiles` | `matrix_t_gen._process_parameters` `1746-1831`, `._process_quantiles` `1833-1846` |
| `mt_logpdf_core`, `mt_logpdf` | `._logpdf` `1848-1911`, `.logpdf` `1913-1976` |
| `mt_rvs` | `.rvs` `2023-2072` |
| `_cholesky_invwishart_rvs` | `_multivariate.py:2128-2163` |
| `_inv_standard_rvs`, `_invwishart_rvs` | `invwishart_gen._inv_standard_rvs` `3637-3689`, `._rvs` `3691-3732` |
| `_multigammaln` | stand-in for `scipy.special.multigammaln`, written with `math.lgamma` |

Left out:

- The frozen distributions and `pdf` (`exp` of `logpdf`).
- `scipy.linalg.eigh` and `cholesky(lower=True)` are numpy's; the BLAS `trsm`/`trmm` calls of
  `invwishart._rvs` are `np.linalg.solve` and a matmul.
- `check_random_state`: the typed API takes a `RandomState`.

`ref_check.py` compares 95 cases against the installed scipy 1.18.1, all PASS: scalar, diagonal and
full covariances, a missing mean, quantiles of rank 2, 3 and (matrix_t) 4, draws with a fixed seed,
the tall and the wide branch of `matrix_t.rvs`, and the error branches (same exception type).

## Annotation choices

- Sizes: `n_rows` (upstream's m, numrows), `n_cols` (n, numcols), `n_draws` (size), `batch` (leading
  axis of the quantiles), `batch2` (second leading axis, matrix_t only), `dim` (a square side).
- The methods of the two `*_gen` classes are module functions (`mn_*`, `mt_*`).
- Covariances are `F64[n, n] | F64[n] | float`: upstream accepts a scalar, a diagonal or a matrix.
  `mean` is `F64[n_rows, n_cols] | None`.
- `mn_process_quantiles` and `mt_process_quantiles` are overloaded on the rank of `X`; the rank-2
  overload returns `F64[1, n_rows, n_cols]`.
- `mt_logpdf_core` is overloaded on rank 3 and rank 4 (`F64[batch, batch2, n_rows, n_cols]`).
- `PSD` is `Generic[dim]`; `U` is `F64[dim, int]` (the rank is data).
- `mn_rvs` returns `F64[n_draws, n_rows, n_cols]` for every size, as upstream does before the squeeze;
  the `size == 1` reshape to the mean's shape is in a separate branch with its own return member.

Code changes that are mypy-isms, not numty: locals rebound to a new shape got new names (`rowcov2`,
`colcov2`, `row2`, `col2`, `X3`, `mean_f`).

## NUMTY ignores

| line | code | why |
| --- | --- | --- |
| 162, 183, 329, 349 | `assignment` | scalar covariance: `np.asarray(cov) * np.identity(1)` is `(1, 1)`, which cannot be declared for the name that the scalar case fixes at 1 |
| 222, 399 | `assignment` | `X` is the parameter, declared as the union: the lifted `(1, n_rows, n_cols)` is not one of its members |
| 225, 402 | `return-value` | the refused assignment above leaves `X` as declared, with its 2-D member |
| 444 | `assignment` | the ordering test `X.ndim > 3` does not narrow the union, so the rank-4 member reaches the rank-3 branch of `mt_logpdf_core` |

The ignores at 166, 187, 333 and 353 are gone (issues 354, 414): `x.ndim == k` narrows a union of
ranks (see `docs/guide/unions.md`), and `np.asarray` of the `float` member, held in a local bound
once, is a 0-d array.

## Imprecision probes (reveal_type on clean.py intermediates)

Exact: `np.moveaxis(X - mean, 0, -1)` `(n_rows, n_cols, batch)`; the `np.dot` and `np.tensordot` of
`mn_logpdf_core`; `np.einsum("jp,ipq,kq->ijk", rowchol, std_norm, colchol)` `(n_draws, n_rows,
n_cols)`; `std_norm` in `mn_rvs` after the transpose; `A` in `_inv_standard_rvs`
`(n_draws, dim, dim)`; `np.diag(rowcov)` of a 1-D member; `mean[np.newaxis, ...]`.

Lost:

- `np.linalg.norm(a, axis=-1)` where `a` has an `int` axis (`x @ self.V` with `V: F64[dim, int]`) is
  `ndarray[(Any, ...), ...]`; `np.sum` on the same input keeps `(batch,)`.
- `np.einsum` with a label that is the literal 1 on one operand and a name on another (the
  `(1, n, n)` spreads of `mt_logpdf_core` against `(batch, m, n)`) is `Any`.
- `out.reshape(mean_f.shape)` of a `(n_draws, n_rows, n_cols)` array (the `size == 1` branch, where
  the total cannot be proven equal) and `retval.reshape(X_shape[:-2])` are `ndarray[Any, Any]`.
- `random_state.normal(size=(n_draws, n_tril))` with `n_tril` an `int` is `(Any, ...)`.
- `X.reshape(-1, m, n)` of rank 4 prints `(batch*batch2, m, n)` as a union with the rank-3 member,
  since the ordering test `X.ndim > 3` above it does not narrow.
- `np.tril_indices(d, k=-1)` items are `(int,)`.

## Upstream observations (scipy 1.18.1)

1. `matrix_normal._process_parameters` tests `np.any(meanshape == 0)` where `meanshape` is a tuple.
   A tuple never equals 0, so the check "Array `mean` has invalid shape" for an empty mean cannot
   fire from this line.
2. `matrix_normal(mean=None, rowcov=<scalar>, colcov=<scalar>)` gives a 1 x 1 distribution: the
   sizes come from the covariances only when they are 2-D or 1-D.

Neither changes a result for valid input; neither was reported.

## Seeded bugs

32 mutants, each with one bug in a function body, written before numty was run on any of them.
Scored with `bench/hunt/score.py`: clean.py has 0 errors in both modes, all 32 mutants change
behaviour on the harness (25 crash, 7 silent). numty catches 18 (numty-names is on by default at
this commit, so the two modes give the same count). It catches 1 of the 7 silent ones. 4 cannot be
caught by any shape checker, and 10 are numty false negatives.

| file | bug kind | runtime | default | names | class |
| --- | --- | --- | --- | --- | --- |
| m01_psd_scale_rows | missing_newaxis_or_keepdims | silent | - | - | uncatchable_square |
| m02_psd_V_rows | wrong_index | crash | yes | yes | caught |
| m03_support_norm_axis | wrong_axis | silent | - | - | numty_false_negative (`linalg.norm` with an `int` axis in the operand is `(Any, ...)`) |
| m04_mn_params_rowcov_identity | wrong_builder_dim | crash | yes | yes | caught |
| m05_mn_params_mean_zeros_swapped | wrong_builder_dim | crash | yes | yes | caught |
| m06_mn_params_dims_swapped | swapped_operands | crash | yes | yes | caught |
| m07_mn_quantiles_newaxis_place | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (masked by the line-222 ignore: `X` is lifted in place, and its declared union refuses the lift) |
| m08_mn_logpdf_moveaxis_swapped | wrong_axis | crash | yes | yes | caught |
| m09_mn_logpdf_dot_swapped | swapped_operands | crash | yes | yes | caught |
| m10_mn_logpdf_row_for_col | wrong_index | crash | yes | yes | caught |
| m11_mn_logpdf_col_forgot_T | forgot_T | silent | - | - | uncatchable_square |
| m12_mn_logpdf_sum_axis | wrong_axis | silent | yes | yes | caught |
| m13_mn_logpdf_factors_swapped | swapped_operands | crash | yes | yes | caught |
| m14_mn_rvs_size_dims | wrong_builder_dim | crash | yes | yes | caught |
| m15_mn_rvs_einsum_out | other | crash | yes | yes | caught |
| m16_mn_rvs_rowchol_T | forgot_T | silent | - | - | uncatchable_square |
| m17_mn_rvs_reshape_reversed | wrong_builder_dim | silent | - | - | numty_false_negative (`reshape(mean.shape[::-1])` is `Any`, and passes the declared return) |
| m18_mn_entropy_dummy_swapped | wrong_builder_dim | crash | - | - | numty_false_negative (a `(n_cols, n_rows)` mean next to two covariances whose formals are unions, `F64[n, n] \| F64[n] \| float`, is not reported; with plain `F64[n, n]` formals it is) |
| m19_mt_logpdf_reshape_swapped | wrong_builder_dim | crash | yes | yes | caught |
| m20_mt_logpdf_forgot_transpose | forgot_T | crash | - | - | numty_false_negative (einsum with a literal-1 label against a name is `Any`) |
| m21_mt_logpdf_spreads_swapped | swapped_operands | crash | - | - | numty_false_negative (same) |
| m22_mt_logpdf_identity_m | wrong_builder_dim | crash | - | - | numty_false_negative (same: the sum with the einsum result is `Any`) |
| m23_mt_logpdf_mean_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m24_mt_logpdf_reshape_back | wrong_index | crash | - | - | numty_false_negative (`reshape(X_shape[:-1])` with a sliced shape tuple is `Any`) |
| m25_mt_logpdf_wrong_psd | wrong_index | crash | - | - | numty_false_negative (a call to an overloaded function is not checked against the names, as documented) |
| m26_inv_std_zeros_order | wrong_builder_dim | crash | yes | yes | caught |
| m27_inv_std_normal_size | wrong_builder_dim | crash | - | - | numty_false_negative (`normal(size=(n_tril, n_draws))` with an `int` member is `(Any, ...)`, so the indexed assignment is unchecked) |
| m28_invwishart_solve_no_T | forgot_T | silent | - | - | uncatchable_square |
| m29_chol_reshape_order | wrong_builder_dim | crash | yes | yes | caught |
| m30_mt_rvs_colchol_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m31_mt_rvs_colchol_from_row | wrong_index | crash | yes | yes | caught |
| m32_mt_rvs_mean_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |

What the misses come from:

- einsum: `np.einsum("nij,njk,nkl->nil", a, b, c)` where one operand has a literal 1 on the label
  `n` and another has a name gives `Any`, with no check on the other labels (m20, m21, m22).
- Reshape to a shape tuple that is sliced or reversed (`X_shape[:-1]`, `mean.shape[::-1]`) is `Any`
  (m17, m24).
- `np.linalg.norm(..., axis=-1)` loses the shape when one axis is `int` (m03).
- Random draws with an `int` in the size tuple are `(Any, ...)` (m27).
- The call-site binding check skips a name whose other occurrences are in union formals (m18).
- Calls to overloaded functions are not checked (m25).
- The lift in place of the parameter `X` needs an ignore, which hides one mutant (m07).

Message quality: the numty-names messages name both shapes and the two sizes (m04, m08-m10, m13,
m14). m02 is reported at the assignment as `(?U@116, dim)` against `(dim, int)`: the boolean row
selection is the cause, and the message does not point at it. m32 has a mypy `[operator]` error
next to the numty-names error for the same expression. m19's message shows a union with the rank-3
member that the `.ndim` branch excludes. m23 prints an `int` axis as `?` in `(?, n_rows, n_cols)`.
