# hmmlearn GMMHMM emissions, statistics and M-step: hunt notes

- Upstream: hmmlearn commit e01a10e (0.3.3 plus a changelog typo fix; installed 0.3.3 for `ref_check.py`).
- numty: 28c2530 (main). The files were written at c7b427f and rechecked at 28c2530.
- Sub-issue: sofeikov/numty#342, parent #25.
- Status: `score.py` reports 0 clean errors in both modes. The file has no
  `type: ignore` and no `cast`. `ref_check.py` passes 550 cases.

## What was extracted

| clean.py | upstream |
| --- | --- |
| `GMMHMM._compute_log_weighted_gaussian_densities`, `_compute_log_likelihood`, `_initialize_sufficient_statistics`, `_accumulate_sufficient_statistics`, `_generate_sample_from_state` | `_emissions.py` 184-307 (`BaseGMMHMM`) |
| `GMMHMM._init_covar_priors`, `_fix_priors_shape`, `_check`, `_do_mstep`; `init_weights`, `init_covars`; `outer_f`, `outer_f4` | `hmm.py` 390-809 |
| `log_normalize` | `utils.py` 32-55 |
| `fill_covars`, `log_multivariate_normal_density` and helpers | `utils.py` 58-71, `stats.py` 5-98 (the same text as in `gaussian`; no mutant touches them here) |

scipy stand-ins: `logsumexp_rows` and `logsumexp_keepdims` for `special.logsumexp`, and the
`np.linalg` routines listed in `gaussian/NOTES.md`.

Left out: the two-level KMeans initialisation of `means_`, the base class (see
`base_discrete`), the `_log.warning` calls of `_check`, `_get_n_fit_scalars_per_param`.

## Structure and annotation choices

- **Sizes:** `n_samples`, `n_components`, `n_mix`, `n_features`. `GMMHMM` is
  `Generic[n_components, n_mix, n_features]`, built from `weights`, `means` and
  `covars`; the constructor runs `_init_covar_priors`, `_fix_priors_shape` and `_check`.
- **Three attributes change shape with `covariance_type`**, annotated without `Any` and
  without `cast`:
  - `GmmCovars[nc, nm, nf]`, for `covars_`, `covars_prior` and the `c_n` statistic:
    `(nc, nm) | (nc, nf, nf) | (nc, nm, nf) | (nc, nm, nf, nf)`.
  - `GmmCovWeight[nc, nm, nf]`, for `covars_weight`: `(nc, nm) | (nc,) | (nc, nm, nf)`.
  - Four `TypeGuard` methods on the covariance type name the `GmmCovars` member, and
    three `TypeIs` methods on `.ndim` name the `GmmCovWeight` member. Each M-step
    branch needs three of them (`covars_prior`, `stats.c_n`, `covars_weight`), so the
    upstream `if self.covariance_type == 'full':` reads
    `if self._is_full(covars_prior) and self._is_full(stats_c_n) and self._is_per_mix(covars_weight):`.
  - A union attribute accepts any member, so `_fix_priors_shape` storing the wrong
    member for a type is not an error (m09, m10).
- **Priors:** upstream rewrites `self.weights_prior`, `self.means_prior`, ... from a
  number to an array in `_fix_priors_shape`. Here the constructor arguments are
  `array | float` and the attributes are arrays from the start;
  `_init_covar_priors` returns the two defaults instead of assigning them.
- **Per-branch names in the M-step:** upstream assigns `c_n` and `c_d` in four branches
  with four shapes and divides once at the end. One name cannot have four array types,
  so the branches use `c_n`, `c_n_diag`, `c_n_sph`, `c_n_tied` and each ends with
  `self.covars_ = ... / ...`.
- **`outer_f`** is a local closure upstream, called with a rank-3 array in the M-step and
  a rank-4 array in the statistics. It is two functions, `outer_f` and `outer_f4`.
- **`init_covars`** is overloaded on the covariance type, like the free functions of the
  `gaussian` area.
- **Statistics:** a generic dataclass `GMMStats[nc, nm, nf]`; `m_n` and `c_n` are `None`
  when `'m'` or `'c'` is not in `params`, where upstream leaves the key out.

## NUMTY ignores

None.

## Imprecision probes

- **Precise:** every rank-3 to rank-5 expression of the statistics and of the M-step:
  `post_comp[:, :, None] * post_mix` is `(ns, nc, nm)`, `X[:, None, None, :] - self.means_`
  is `(ns, nc, nm, nf)`, `outer_f4` is `(ns, nc, nm, nf, nf)`, the einsums
  `'ijk,il->jkl'`, `'ijk,ijklm->jklm'`, `'ijk,ijkl->jkl'`, `'...i,...i'`, `'ijk,ijk->jk'`,
  `'ijk,ijklm->jlm'`, `'ij,ijkl->ikl'`, `np.transpose(prior, axes=(0, 1, 3, 2))`,
  `np.zeros_like` of the union, `covars[:, i_gauss]` per member.
- **`np.broadcast_to(prior, shape)` is `Any` for the covariance priors**: the argument is
  `GmmCovars | float`, and the members of the other covariance types cannot reach the
  target. The result is assigned to a union attribute, so nothing is checked there.
- **`np.amax(a, axis=axis, keepdims=True)` with `axis: int | None` is `ndarray[Any, Any]`**,
  and `x.sum(axis=axis, keepdims=True)` keeps the input's `(n, k)`, which is not the
  runtime shape (finding).
- **`RandomState.multivariate_normal(mean, cov)`** is `tuple[Any, ...]`.

## Upstream observations

- `_generate_sample_from_state` carries the upstream comment "shouldn't that be
  (n_mix, ...)?" on the tied branch. The tied covariance is per state, `(nc, nf, nf)`,
  everywhere else, so the code is consistent and the comment is stale.
- `_init` calls `super()._init(X, lengths=None)`, dropping `lengths`. `BaseHMM._init`
  does not read it, so this has no effect.

## Seeded bugs

37 mutants in `mutants/`, one bug each; the first line of each file says what was changed.

`score.py` at 28c2530: clean has 0 errors in default mode and 0 with `numty-names`. 37 of 37 are real bugs on the harness. 32 are caught by default and 0 more under `numty-names` (the code is on by default at this commit, so the two modes agree). 5 are silent at runtime, and 4 of those are caught.

| file | runtime | default | names | class |
| --- | --- | --- | --- | --- |
| m01_logsumexp_rows_axis0 | crash | Y | Y | caught |
| m02_logsumexp_rows_no_keepdims | crash | Y | Y | caught |
| m03_init_weights_swapped | silent | Y | Y | caught |
| m04_init_covars_diag_no_diag | crash | Y | Y | caught |
| m05_init_covars_spherical_swapped | silent | Y | Y | caught |
| m06_init_covars_full_dims | silent | Y | Y | caught |
| m07_outer_f_same_axis | silent | Y | Y | caught |
| m08_fix_priors_weights_swapped | crash | Y | Y | caught |
| m09_fix_priors_tied_weight | crash | - | - | uncatchable_union_member (the wrong shape is another member of the union attribute) |
| m10_fix_priors_full_prior_dims | crash | - | - | uncatchable_union_member (the wrong shape is another member of the union attribute) |
| m11_densities_means_column | crash | Y | Y | caught |
| m12_densities_weights_column | crash | Y | Y | caught |
| m13_densities_tied_all_states | crash | Y | Y | caught |
| m14_loglik_buffer_swapped | crash | Y | Y | caught |
| m15_stats_post_mix_swapped | crash | Y | Y | caught |
| m16_stats_m_n_newaxis | crash | Y | Y | caught |
| m17_accumulate_post_mix_dims | crash | Y | Y | caught |
| m18_accumulate_post_mix_index | crash | Y | Y | caught |
| m19_accumulate_post_comp_newaxis | crash | Y | Y | caught |
| m20_accumulate_post_mix_sum_axis1 | crash | Y | Y | caught |
| m21_accumulate_m_n_einsum | crash | Y | Y | caught |
| m22_accumulate_centered_newaxis | crash | Y | Y | caught |
| m23_accumulate_full_einsum | crash | Y | Y | caught |
| m24_accumulate_spherical_einsum | crash | Y | Y | caught |
| m25_accumulate_tied_einsum | crash | Y | Y | caught |
| m26_sample_diag_cov_row | crash | Y | Y | caught |
| m27_mstep_w_d_no_newaxis | crash | Y | Y | caught |
| m28_mstep_means_newaxis | crash | Y | Y | caught |
| m29_mstep_zero_weight_mask_axis | crash | Y | Y | caught |
| m30_mstep_full_lambdas_newaxis | crash | Y | Y | caught |
| m31_mstep_full_transpose_axes | crash | Y | Y | caught |
| m32_mstep_diag_lambdas_no_newaxis | crash | Y | Y | caught |
| m33_mstep_tied_einsum | crash | Y | Y | caught |
| m34_mstep_tied_cd_newaxis | crash | Y | Y | caught |
| m35_mstep_tied_prior_no_transpose | silent | - | - | uncatchable_square (the two feature axes have one size) |
| m36_sample_mean_index_swapped | crash | - | - | uncatchable_data_dependent (two `int` indices) |
| m37_accumulate_log_normalize_axis0 | crash | - | - | uncatchable_value_only (the shape is unchanged; a later sum-to-1 check raises) |
