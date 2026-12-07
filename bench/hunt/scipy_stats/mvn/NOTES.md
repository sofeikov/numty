# scipy.stats multivariate_normal, multivariate_t and Covariance: notes

Upstream: scipy v1.18.1, commit e4e854eaa8f18d807cd3496028e257e36caa93cc.
numty: branch `claude/hunt-scipy-stats`, commit 28c2530 (mypy 2.4.1, numpy 2.5.4).

## What was extracted

| clean.py | upstream |
| --- | --- |
| `_squeeze_output`, `_eigvalsh_to_eps`, `_pinv_1d` | `scipy/stats/_multivariate.py:60-68`, `71-102`, `105-121` |
| `_validate_marginal_input` | `_multivariate.py:124-165` |
| `PSD` | `_PSD`, `_multivariate.py:168-253` |
| `mvn_process_parameters`, `mvn_process_parameters_covariance`, `mvn_process_parameters_psd` | `multivariate_normal_gen._process_parameters` `459-481`, `._process_parameters_Covariance` `483-492`, `._process_parameters_psd` `494-547` |
| `mvn_process_quantiles` | `._process_quantiles` `549-564` |
| `mvn_logpdf_core`, `mvn_logpdf` | `._logpdf` `566-591`, `.logpdf` `593-619` |
| `mvn_rvs`, `mvn_entropy`, `mvn_fit`, `mvn_marginal` | `.rvs` `803-838`, `.entropy` `840-858`, `.fit` `860-923`, `.marginal` `925-952` |
| `mvt_process_parameters` | `multivariate_t_gen._process_parameters` `5450-5507` |
| `mvt_logpdf_core`, `mvt_logpdf`, `mvt_rvs`, `mvt_marginal` | `._logpdf` `5216-5257`, `.logpdf` `5179-5214`, `.rvs` `5388-5433`, `.marginal` `5509-5536` |
| `Covariance` (`whiten`, `colorize`, the properties) | `scipy/stats/_covariance.py:341-469` |
| `CovViaPrecision`, `_dot_diag`, `CovViaDiagonal` | `_covariance.py:491-523`, `526-530`, `533-565` |
| `CovViaCholesky`, `CovViaEigendecomposition`, `CovViaPSD` | `_covariance.py:568-591`, `594-649`, `652-672` |

Left out:

- `cdf` / `logcdf` (they call the Fortran/C integrators) and the frozen distributions.
- The `Covariance.from_*` static constructors: the classes are built directly.
- `scipy.linalg.eigh` is numpy's; `solve_triangular` and `cho_solve` are `np.linalg.solve`;
  `scipy.special.gammaln` of a scalar is `math.lgamma`.
- `marginal` returns the parameters of the marginal instead of a frozen distribution.

`ref_check.py` compares 186 cases against the installed scipy 1.18.1, all PASS: every Covariance
class on one point and on a 2-D array of points, the scalar / diagonal / full / Covariance-object
forms of `cov`, singular covariances with `allow_singular`, `fit` with fixed mean or covariance,
marginals, draws with a fixed seed, `df = inf` for multivariate_t, and the error branches.

## Annotation choices

- Sizes: `dim` (the event size), `n_pts` (quantiles), `n_draws` (size), `n_keep` (the dimensions a
  marginal keeps).
- `Covariance` and its subclasses are `Generic[dim]`. `whiten` and `colorize` are overloaded on one
  point (`F64[dim]`) and on points (`F64[n_pts, dim]`); the `_whiten` / `_colorize` implementations
  take and return the union.
- `cov` is `F64[dim, dim] | F64[dim] | float | Covariance[dim]`, `mean` is `F64[dim] | None`.
- `mvn_process_quantiles` is overloaded: one point gives `F64[1, dim]`.
- `mvn_marginal` returns `tuple[F64[n_keep], F64[n_keep, n_keep]]`.
- `mvt_process_parameters` declares its working arrays as `ndarray[Any, dtype[float64]]`, because
  each branch rebuilds them at another rank; the return is checked through one final annotated pair.

Code changes that are mypy-isms, not numty: `np.asarray(log_det_cov)[..., np.newaxis]` and
`np.asarray(rank)[..., np.newaxis]` in `mvn_logpdf` (the numpy stubs refuse `(..., None)` as an
index of a scalar); new names for locals rebound to a new shape.

## NUMTY ignores

| line | code | why |
| --- | --- | --- |
| 256 | `return-value` | `_dot_diag`: the ordering test `x.ndim < 2` does not narrow the union, so the 1-D member reaches the 2-D branch and gives `(1, dim)` |
| 420 | `assignment` | `mean.reshape(1)`: `dim` is 1 only by the runtime test `d == 1`, and the `(1,)` result is refused where `dim` is declared |
| 443 | `assignment` | `cov_a` is bound again under `d == 1`, so `np.asarray` keeps the stubs' array of unknown rank for the `float` member, and no `.ndim` test drops it |
| 495 | `assignment` | `mvn_process_quantiles`: no member is 0-d, so `x.ndim == 0` does not narrow and every member is lifted |
| 498, 500 | `assignment` | `x` is the parameter, declared as the union: the lifted `(1, dim)` is not one of its members; `(n, 1)` for `dim == 1` has no spelling next to `(1, dim)` |
| 502 | `return-value` | the refused assignments above leave `x` as declared, with its 1-D member |

## Imprecision probes (reveal_type on clean.py intermediates)

Exact: `x @ self.U` and `np.sum(np.square(...), axis=-1)` in `mvn_logpdf_core` `(n_pts,)`;
`centered_data.T @ centered_data` `(dim, dim)`; `np.mean(x, axis=0)` `(dim,)`;
`mean_f[dims]` with `dims: I64[n_keep]` `(n_keep,)`; `np.expand_dims(d, -2)` `(1, dim)`;
`random_state.normal(size=(size, dim))` with two named sizes `(n_draws, dim)`.

Lost:

- `np.linalg.solve(a, b)` with `b` a union (`F64[dim, 1] | F64[dim, n_pts]`, from
  `x.T.reshape(m, -1)` of the union `x`) is `ndarray[Any, Any]`, so `CovViaPrecision._colorize` and
  `CovViaCholesky._whiten` are `Any` from the solve on.
- `np.ix_(dims, dims)` and the indexing with it: `(Any, ...)`.
- `RandomState.multivariate_normal(mean, cov, size)` and `Generator.multivariate_normal`: the stub
  type, no shape; the arguments are not compared.
- `np.broadcast_arrays(a, b)` items and `np.broadcast_to(x, d)` with a scalar `d` (the tuple form
  `(d,)` is solved): `ndarray[Any, Any]`.
- `np.asarray(cov)` of `F64[dim, dim] | F64[dim] | float`: the `float` member is
  `ndarray[(Any, ...), dtype[Any]]`; `np.asarray(1.0)` alone is `()`.
- `cov_a.reshape(1, 1)` of `(dim, dim)` is `(int, int)`, not `(1, 1)`.
- `np.zeros((d, d))` with `d: int` prints as `(Any, Any)` in messages.
- `isinstance(cov, Covariance)` narrows to `Covariance[Any]` (mypy, not numty).

## Upstream observations (scipy 1.18.1)

1. `multivariate_normal(mean=None, cov=<1-D array of length 4>)` fails with
   `ValueError: cannot reshape array of size 4 into shape (1,1)`: with no mean the dimension is taken
   as 1 unless `cov` is 2-D, and the diagonal form is reshaped as if it were a scalar. `matrix_normal`
   takes the size from a 1-D covariance in the same position. Not reported.
2. `mean=None` with a scalar `cov` gives a one-dimensional distribution, as the docstring says.

## Seeded bugs

32 mutants, each with one bug in a function body, written before numty was run on any of them.
Scored with `bench/hunt/score.py`: clean.py has 0 errors in both modes, all 32 mutants change
behaviour on the harness (21 crash, 11 silent). numty catches 21 (both modes; numty-names is on by
default). It catches 7 of the 11 silent ones. 3 cannot be caught by any shape checker, and 8 are
numty false negatives.

| file | bug kind | runtime | default | names | class |
| --- | --- | --- | --- | --- | --- |
| m01_psd_support_swapped | swapped_operands | crash | yes | yes | caught |
| m02_precision_whiten_swapped | swapped_operands | crash | yes | yes | caught |
| m03_precision_cov_solve_order | forgot_T | silent | - | - | uncatchable_square |
| m04_precision_colorize_forgot_T | forgot_T | silent | - | - | uncatchable_value_only (same shape, scrambled values) |
| m05_precision_colorize_no_final_T | forgot_T | crash | - | - | numty_false_negative (`linalg.solve` with a union `b` is `Any`) |
| m06_diagonal_support_expand_axis | wrong_axis | crash | yes | yes | caught |
| m07_diagonal_support_any_axis | wrong_axis | crash | yes | yes | caught |
| m08_cholesky_whiten_m | wrong_index | crash | - | - | numty_false_negative (same `solve`) |
| m09_cholesky_whiten_reshape | wrong_builder_dim | crash | - | - | numty_false_negative (same `solve`) |
| m10_eigen_expand_axis | wrong_axis | silent | yes | yes | caught |
| m11_eigen_support_axis | wrong_axis | crash | yes | yes | caught |
| m12_mvn_params_mean_zeros | wrong_builder_dim | crash | yes | yes | caught |
| m13_mvn_params_cov_broadcast | wrong_builder_dim | crash | yes | yes | caught |
| m14_mvn_quantiles_newaxis_place | missing_newaxis_or_keepdims | silent | - | - | numty_false_negative (masked by the line-500 ignore: `x` is lifted in place, and its declared union refuses the lift) |
| m15_mvn_logpdf_sum_axis | wrong_axis | crash | yes | yes | caught |
| m16_mvn_rvs_shape_swapped | wrong_builder_dim | crash | yes | yes | caught |
| m17_mvn_rvs_mean_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m18_mvn_rvs_args_swapped | swapped_operands | crash | - | - | numty_false_negative (`RandomState.multivariate_normal` is not solved, the annotated target accepts the stub type) |
| m19_mvn_fit_mean_axis | wrong_axis | crash | yes | yes | caught |
| m20_mvn_fit_cov_outer | swapped_operands | silent | yes | yes | caught |
| m21_mvn_fit_shape_unpack | swapped_operands | crash | - | - | uncatchable_value_only (the two ints feed comparisons and a division, no shape) |
| m22_mvn_marginal_diag_index | wrong_index | silent | yes | yes | caught |
| m23_mvn_marginal_mean_slice | off_by_one_slice | silent | yes | yes | caught |
| m24_mvt_params_loc_column | wrong_builder_dim | crash | - | - | numty_false_negative (the local is declared `ndarray[Any, ...]`; the annotation is the gap, see above) |
| m25_mvt_logpdf_dot_swapped | swapped_operands | crash | yes | yes | caught |
| m26_mvt_logpdf_sum_axis | wrong_axis | silent | yes | yes | caught |
| m27_mvt_logpdf_loc_column | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m28_mvt_rvs_missing_newaxis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m29_mvt_rvs_zeros_size | wrong_builder_dim | crash | - | - | numty_false_negative (`Generator.multivariate_normal` is not solved) |
| m30_mvt_rvs_ones_column | wrong_builder_dim | silent | yes | yes | caught |
| m31_mvt_marginal_ix_one | wrong_index | silent | - | - | numty_false_negative (`np.ix_` is not solved, the result is `(Any, ...)`) |
| m32_mvn_marginal_rows_only | wrong_index | silent | yes | yes | caught |

What the misses come from:

- `np.linalg.solve(a, b)` where `b` is a union of two 2-D shapes: `Any`, no check (m05, m08, m09).
- `multivariate_normal(mean, cov, size)` of `RandomState` and `Generator`: `mean` `(d,)` against
  `cov` `(d, d)` is not compared and the result has no shape (m18, m29).
- `np.ix_` (m31). The marginal of `mvn` is caught only because the mean is indexed too.
- The lift in place of the parameter `x` needs an ignore, which hides one mutant (m14).
- m24 is on the annotation: a branch-rebuilt local declared with `Any` shape.

Message quality: most catches are an assignment or return error with both shapes, or a
numty-names message with the two sizes. m16 is reported two lines after the bug as
`Unsupported operand types for + ("ndarray[tuple[dim], ...]" and "ndarray[tuple[dim], ...]")`: the two
printed types are the same, and the second error (`Argument 1 to "colorize" ... has incompatible type
"ndarray[tuple[dim, n_draws], ...]"; expected "ndarray[tuple[dim], ...]"`) names only the first
overload. m12 prints `(Any, Any)` for `np.zeros((d, d))` with `d: int`. m23 prints `?U@620` for the
slice count and `(Any, ...)` for the `np.ix_` result in the same tuple.
