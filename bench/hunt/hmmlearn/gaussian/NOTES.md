# hmmlearn Gaussian emissions and GaussianHMM M-step: hunt notes

- Upstream: hmmlearn commit e01a10e (0.3.3 plus a changelog typo fix; installed 0.3.3 for `ref_check.py`).
- numty: 28c2530 (main). The files were written at c7b427f and rechecked at 28c2530.
- Sub-issue: sofeikov/numty#342, parent #25.
- Status: `score.py` reports 0 clean errors in both modes. The file has 4
  `type: ignore` (one cause, see below) and no `cast`. `ref_check.py` passes 405 cases.

## What was extracted

| clean.py | upstream |
| --- | --- |
| `log_multivariate_normal_density` and `_log_multivariate_normal_density_{diag,spherical,tied,full}` | `stats.py` 5-98 |
| `logdet`, `split_X_lengths`, `_validate_covars`, `distribute_covar_matrix_to_match_covariance_type` | `_utils.py` 8-84 |
| `fill_covars` | `utils.py` 58-71 |
| `GaussianHMM._compute_log_likelihood`, `_initialize_sufficient_statistics`, `_accumulate_sufficient_statistics`, `_generate_sample_from_state` | `_emissions.py` 112-181 (`BaseGaussianHMM`) |
| `GaussianHMM.covars_`, the validation of the setter, `_do_mstep`; `init_covars` | `hmm.py` 158-387 |

scipy stand-ins: `np.linalg.cholesky` for `linalg.cholesky(lower=True)`, `np.linalg.solve`
for `linalg.solve_triangular`, `np.linalg.eigvalsh` for `linalg.eigvalsh`.

Left out: the KMeans initialisation of `means_` (sklearn), the start and transition
parts of the model (they are in `base_discrete`), `_get_n_fit_scalars_per_param`, and the
dead branch `if not cv.shape: cv.shape = (1, 1)` of `_init` (`np.cov` of one feature is
0-d, but adding `min_covar * np.eye(1)` already makes it `(1, 1)`).

## Structure and annotation choices

- **Sizes:** `n_samples`, `n_components`, `n_features` are TypeVars. `GaussianHMM` is
  `Generic[n_components, n_features]` and is built from `means` and `covars`, which is
  upstream's `init_params=""` path with the attributes set.
- **The covariance changes shape with `covariance_type`.** It is annotated without `Any`
  and without `cast`:
  - `Covars[n_components, n_features]` is a generic alias for the union of the four
    stored shapes: `(nc,) | (nc, nf) | (nf, nf) | (nc, nf, nf)`.
  - The free functions (`log_multivariate_normal_density`, `fill_covars`,
    `distribute_covar_matrix_to_match_covariance_type`) are overloaded on
    `Literal["spherical"]`, `Literal["diag"]`, `Literal["tied"]`, `Literal["full"]`, so a
    caller that names the type gets the named shape and a wrong tag is an error
    (mutant m31).
  - mypy does not narrow a union of array shapes on a string tag or on `.ndim`. The
    class has four `TypeGuard` methods (`_is_spherical`, `_is_diag`, `_is_tied`,
    `_is_full`) that test `covariance_type` and name the member. They are `TypeGuard`,
    not `TypeIs`: "spherical" and "diag" both store `(nc, nf)`, and "diag" and "tied"
    are both rank 2, so the tag does not split the union by type.
  - The overload implementations take the union without names
    (`AnyCovars = F64[int] | F64[int, int] | F64[int, int, int]`) and pick a member
    with `TypeIs` helpers on `.ndim` (`_is_1d`, `_is_2d`, `_is_3d`). So the bodies of
    `fill_covars` and of the dispatcher are checked with `int` sizes only; four seeded
    bugs there are missed for that reason (m15 to m18).
  - A union attribute accepts any member. Storing the "diag" shape in a "tied" model
    type checks (m29).
- **Dispatch by `if`:** upstream dispatches through a dict of four functions with
  different signatures. That dict has no precise type, so the dispatcher is an
  `if`/`elif` chain.
- **The spherical helper:** upstream writes `if covars.ndim == 1: covars = covars[:, np.newaxis]`.
  Rebinding the union parameter is mypy's `[assignment]` error and `.ndim` does not
  narrow, so the line is `covars.reshape(nc, -1)`, which gives the same array for the
  three accepted shapes.
- **The full helper:** upstream appends each row to a list and returns
  `np.transpose(log_prob)`. `np.transpose` of a list is `ndarray[Any, Any]` (finding),
  so the rows are written into `np.empty((nc, n_samples))`.
- **`fill_covars`, diag:** upstream is `np.array(list(map(np.diag, covars)))`; `map`
  gives `Any` (documented), so it is a comprehension.
- **`_validate_covars`, tied:** `covars.shape[0] != covars.shape[1]` on a union that has
  a 1-d member is mypy's "tuple index out of range"; it is `covars.shape[-1]`.
- **Statistics:** upstream keeps them in a dict with keys `'post'`, `'obs'`, `'obs**2'`,
  `'obs*obs.T'`. They are a generic dataclass `GaussianStats[n_components, n_features]`;
  `obs_obsT` is `None` unless the type is "tied" or "full".
- **Priors:** `means_prior` and `means_weight` are `F64[n_features] | float`,
  `covars_prior` and `covars_weight` are `float`. See "Upstream observations".
- **Renamed locals:** `c_n` holds a `(nc, nf)` array in one branch and `(nc, nf, nf)` in
  another; the second is `c_n3`. The diag result is `cv_diag`.

## NUMTY ignores

Four, all one gap: `np.tile` with a repeat count that is a size name gives `?U`.

- `distribute_covar_matrix_to_match_covariance_type`: `np.tile(v, (n_components, 1))`
  for "spherical" and "diag", `np.tile(tied_cv, (n_components, 1, 1))` for "full"
  (`[return-value]`).
- `_do_mstep`, spherical: `np.tile(cv_diag.mean(1)[:, None], (1, cv_diag.shape[1]))`
  is `(nc, ?U)` (`[assignment]`).

Three seeded bugs sit on these lines and are hidden by the ignores (m13, m14, m27).

## Imprecision probes

- **Precise:** the diag density (`X[:, None, :] - means` is `(ns, nc, nf)`), the loop
  over `zip(means, covars)` (`mu` is `(nf,)`, `cv` is `(nf, nf)`), `np.linalg.cholesky`
  and `np.linalg.solve`, `np.broadcast_to(covars, (nc, nf, nf))`, the three-operand
  einsum `'ij,ik,il->jkl'`, `np.outer`, the M-step broadcasts.
- **`np.ravel(covars)` of the union is `ndarray[Any, Any]`**; `covars.ravel()` gives
  `(nc,) | (nc*nf,)`.
- **`np.broadcast_to(u, shape)` of a union is `Any` when a member cannot reach the
  target**, and so is a single array that cannot reach it; no error is reported
  (m04, m05).
- **`RandomState.multivariate_normal(mean, cov)` is `tuple[Any, ...]`**; a mean of the
  wrong length is not reported (m32).
- **`np.split(X, cs)` with an index array is `list[Any]`.**

## Upstream observations

- **`GaussianHMM.covars_` has the wrong shape for "spherical" after `_init` or an
  M-step.** Both store `_covars_` as `(n_components, n_features)` (a tile of the
  per-state variance). `fill_covars` flattens it with `np.ravel` and returns
  `(n_components * n_features, n_features, n_features)`: `(12, 3, 3)` for 4 states and
  3 features. `covars_[state]` then reads the matrix of state `state // n_features`,
  so `sample()` draws state 1 with the variance of state 0 when `n_features >= 2`.
  The docstring says `(n_components, n_features, n_features)`. A user-set
  `(n_components,)` covariance is expanded correctly until the first M-step.
  numty reports this once the return is annotated with the documented shape:

  ```python
  def fill_spherical(covars: F64[nc, nf]) -> F64[nc, nf, nf]:
      flat = np.ravel(covars)
      eye = np.eye(covars.shape[1])[np.newaxis, :, :]
      return eye * flat[:, np.newaxis, np.newaxis]
  ```

  ```text
  error: Incompatible return value type (got "ndarray[tuple[nc*nf, nf, nf], dtype[float64]]", expected "ndarray[tuple[nc, nf, nf], dtype[float64]]")  [return-value]
  ```

  clean.py keeps upstream's behaviour, so that overload returns
  `F64[int, n_features, n_features]`; `nc*nf` is inferred but cannot be written in an
  annotation ("not linear (name * name)").
- **`params` with `'c'` and without `'m'` breaks the covariance update.** `stats['post']`
  and `stats['obs']` are accumulated only when `'m'` is in `params`, and the covariance
  M-step divides by `stats['post']`. With `params="stc"` one EM step gives variances
  near 2e7 for "diag" and "spherical" (the `1e-5` floor of the denominator) and `inf`
  for "tied" and "full".
- **Documented prior shapes do not work.** The docstring gives `means_prior`,
  `means_weight`, `covars_prior` and `covars_weight` as "array, shape (n_components, )".
  With 3 states and 2 features the first, second and fourth raise a broadcast error in
  the M-step ((3,) against (3, 2)), and an array `covars_weight` raises "truth value
  of an array is ambiguous" in `max(covars_weight - 1, 0)`.

## Seeded bugs

33 mutants in `mutants/`, one bug each; the first line of each file says what was changed.

`score.py` at 28c2530: clean has 0 errors in default mode and 0 with `numty-names`. 33 of 33 are real bugs on the harness. 21 are caught by default and 0 more under `numty-names` (the code is on by default at this commit, so the two modes agree). 5 are silent at runtime, and 2 of those are caught.

| file | runtime | default | names | class |
| --- | --- | --- | --- | --- |
| m01_diag_missing_newaxis | crash | Y | Y | caught |
| m02_diag_logdet_axis0 | crash | Y | Y | caught |
| m03_diag_newaxis_wrong_place | crash | Y | Y | caught |
| m04_spherical_broadcast_swapped | crash | - | - | numty_false_negative (`np.broadcast_to` to a shape the input cannot reach is silent) |
| m05_spherical_reshape_row | crash | - | - | numty_false_negative (`np.broadcast_to` to a shape the input cannot reach is silent) |
| m06_tied_broadcast_dims | silent | Y | Y | caught |
| m07_full_solve_forgot_T | crash | Y | Y | caught |
| m08_full_solve_no_final_T | crash | Y | Y | caught |
| m09_full_no_transpose | silent | Y | Y | caught |
| m10_full_buffer_swapped | crash | Y | Y | caught |
| m11_full_retry_eye_nc | crash | Y | Y | caught |
| m12_split_keeps_tail | silent | - | - | uncatchable_data_dependent (a list length) |
| m13_distribute_spherical_ones_dim | silent | - | - | hidden_by_escape (the `np.tile` ignore) |
| m14_distribute_diag_tile_swapped | silent | - | - | hidden_by_escape (the `np.tile` ignore) |
| m15_fill_diag_columns | crash | - | - | annotation_too_weak (overload body is checked with `int` sizes) |
| m16_fill_tied_reps | crash | - | - | annotation_too_weak (overload body is checked with `int` sizes) |
| m17_fill_spherical_newaxis | crash | - | - | annotation_too_weak (overload body is checked with `int` sizes; `np.ravel` of a union is `Any`) |
| m18_fill_spherical_eye_dim | crash | - | - | annotation_too_weak (overload body is checked with `int` sizes; `np.ravel` of a union is `Any`) |
| m19_init_covars_no_T | crash | Y | Y | caught |
| m20_init_stats_obs_swapped | crash | Y | Y | caught |
| m21_init_stats_obsT_dims | crash | Y | Y | caught |
| m22_accumulate_post_axis1 | crash | Y | Y | caught |
| m23_accumulate_obs_swapped | crash | Y | Y | caught |
| m24_accumulate_einsum_output | crash | Y | Y | caught |
| m25_accumulate_einsum_operand | crash | Y | Y | caught |
| m26_mstep_denom_no_newaxis | crash | Y | Y | caught |
| m27_mstep_spherical_mean_axis0 | crash | - | - | hidden_by_escape (the `np.tile` ignore) |
| m28_mstep_cn_buffer_dims | crash | Y | Y | caught |
| m29_mstep_tied_sum_axis1 | crash | - | - | uncatchable_union_member (the wrong shape is the diag member of the union attribute) |
| m30_mstep_full_post_newaxis | crash | Y | Y | caught |
| m31_loglik_tied_as_full | crash | Y | Y | caught |
| m32_sample_means_column | crash | - | - | numty_false_negative (`multivariate_normal` is not solved) |
| m33_covars_spherical_sizes_swapped | crash | Y | Y | caught |
