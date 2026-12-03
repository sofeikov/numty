# hmmlearn base class with the categorical, multinomial and Poisson models: hunt notes

- Upstream: hmmlearn commit e01a10e (0.3.3 plus a changelog typo fix; installed 0.3.3 for `ref_check.py`).
- numty: 28c2530 (main). The files were written at c7b427f and rechecked at 28c2530.
- Sub-issue: sofeikov/numty#342, parent #25.
- Status: `score.py` reports 0 clean errors in both modes. The file has 4
  `type: ignore` (two causes, see below) and no `cast`. `ref_check.py` passes 246 cases.

## What was extracted

| clean.py | upstream |
| --- | --- |
| `normalize`, `log_normalize` | `utils.py` 5-55 |
| `split_X_lengths` | `_utils.py` 17-26 |
| `ConvergenceMonitor` (without printing) | `base.py` 21-126 |
| `BaseHMM`: `score_samples`, `score`, `_score_log`, `_score_scaling`, `_decode_viterbi`, `_decode_map`, `decode`, `predict`, `predict_proba`, `sample`, `fit`, `_compute_posteriors_*`, `_check_sum_1`, `_check`, `_initialize_sufficient_statistics`, `_accumulate_sufficient_statistics_*`, `_do_estep`, `get_stationary_distribution`, `_fit_scaling`, `_fit_log`, `_do_mstep`, `aic`, `bic`; `init_startprob`, `init_transmat` | `base.py` 129-1025 (`_AbstractHMM` and `BaseHMM` merged) |
| `CategoricalHMM`, `init_emissionprob` | `_emissions.py` 30-109, `hmm.py` 26-155 |
| `MultinomialHMM` | `_emissions.py` 310-369, `hmm.py` 812-942 |
| `PoissonHMM`, `init_lambdas` | `_emissions.py` 372-410, `hmm.py` 945-1075 |

Stand-ins, not part of the hunt (no mutant touches them):

- `forward_log`, `backward_log`, `forward_scaling`, `backward_scaling`,
  `compute_log_xi_sum`, `compute_scaling_xi_sum`, `viterbi`: numpy versions of
  `ext/_hmmc.cpp`. `ref_check.py` compares each with `hmmlearn._hmmc`.
- `log_factorial`, `poisson_logpmf`, `multinomial_logpmf` for `scipy.special.gammaln`
  and the `scipy.stats` pmfs; `logsumexp_keepdims` for `special.logsumexp`;
  `np.linalg.eig` for `scipy.linalg.eig`.

Left out: sklearn's `check_array`, `check_is_fitted` and `check_random_state`, the
deprecated `X.shape[1] != 1` path of `CategoricalHMM`, verbose reporting, the
"model is not converging" warning, `VariationalBaseHMM`.

## Structure and annotation choices

- **Sizes:** `n_samples`, `n_components`; `n_x` is the number of columns of `X` and
  `n_obs` the number of columns of the emission parameters. `BaseHMM` is
  `Generic[n_components, n_x, n_obs]`. `MultinomialHMM` and `PoissonHMM` are
  `BaseHMM[n_components, n_features, n_features]`; `CategoricalHMM` is
  `BaseHMM[n_components, Literal[1], n_symbols]`, so `X: I64[n_samples, 1]` and
  `X.squeeze(1)` is `(n_samples,)`.
- **Observations are `I64`.** The three models take integer data; the Gaussian models
  are in their own areas with their emission code only.
- **Statistics:** upstream's dict (`'nobs'`, `'start'`, `'trans'`, `'post'`, `'obs'`) is one
  generic dataclass `Stats[n_components, n_obs]`.
- **Emission hooks:** upstream subclasses override `_accumulate_sufficient_statistics`
  and `_do_mstep` and call `super()`. The override would narrow the `stats` parameter,
  so the base methods call two hooks instead, `_accumulate_emission_statistics` and
  `_do_emission_mstep`. The order of the updates is upstream's.
- **Dispatch by `if`:** `{"scaling": ..., "log": ...}[self.implementation]` is written
  as an `if`; `implementation` is `Literal["log", "scaling"]`.
- **`sub_posteriors`** needs an annotation: `[np.empty((0, nc))]` is inferred as a list of
  `(0, nc)` arrays, and mypy then solves the `n_samples` of
  `_compute_posteriors_log` to `Literal[0]` from the `append` context and refuses the
  arguments.
- **`fit`:** upstream sets `lengths = np.asarray([X.shape[0]])` when it is `None`;
  `split_X_lengths` handles `None`, so the line is dropped instead of rebinding the
  parameter to another type.
- **`normalize`:** upstream assigns `a_sum.shape = shape`; here `a_sum.reshape(shape)`.
  The axis is an `int | None` value, so the body is `Any`-typed after `a.sum(axis)`.
- **`_check_sum_1`** takes the array instead of `getattr(self, name)`.
- **`n_components`** comes from `startprob`, so the length check of `_check` cannot fail;
  the transition shape check reports a wrong start vector.

## NUMTY ignores

- `_score_log`, `_score_scaling`, `decode` (3): `np.concatenate` over the list of
  per-sequence results is `(?U, nc)`. The pieces of `split_X_lengths` add up to
  `n_samples`, which has no spelling.
- `sample` (1): the list of states is filled by a loop of `n_samples - 1` appends, and
  `np.atleast_2d` of a list of arrays is `ndarray[Any, Any]`.

One seeded bug sits on the `sample` line and is hidden (m06).

## Imprecision probes

- **Precise:** the lattices (`(ns, nc)`), `fwdlattice[:-1]` is `(ns-1, nc)`, the einsum
  `'ti,ij,tj->ij'`, `posteriors.T @ X` is `(nc, nf)`, `emissionprob_[:, X.squeeze(1)].T` is
  `(ns, nc)`, `stats.obs.T` is `(n_symbols, nc)`, `np.where(self.startprob_ == 0, 0, startprob_)`,
  `np.cumsum(transmat_, axis=1)`, `np.linalg.eig` (`(nc, nc)` complex), the per-model
  M-steps.
- **Random methods are not solved.** `random_state.dirichlet(alpha)`,
  `dirichlet(alpha, size=n)`, `gamma(shape, scale, size=(a, b))`, `poisson(lam)`,
  `multinomial(n, pvals)` are `tuple[Any, ...]`, on `RandomState` and on `Generator`.
  `rand(a, b)` and `normal(size=...)` are solved. Five seeded bugs are missed for this
  (m13, m14, m26, m31, m32).
- **`np.add.at(a, idx, b)` is not checked**; `a[idx] += b` with the same operands is
  (m18).
- **`X.squeeze(0)` of `I64[n_samples, 1]` is `tuple[Any, ...]`** (m17).
- **`np.real_if_close(v)` is `ndarray[Any, Any]`**, so `get_stationary_distribution`'s
  result is unchecked.
- **`np.split(X, cs)` with an index array is `list[Any]`.**
- **`a.max(axis=axis)` with `axis: Literal[0, 1]` is `tuple[Any, ...]`** (in a stand-in).

## Upstream observations

- **`PoissonHMM._do_mstep` weighs every state with the total number of samples.** The
  update is `(alphas + n * y_bar) / (betas + n)` with `n = stats['post'].sum()`, the
  count over all states, and `y_bar` the mean of one state. The conjugate update of
  one state is `(alphas + stats['obs']) / (betas + stats['post'][:, None])`. The two
  agree for the default `lambdas_prior = lambdas_weight = 0`. With a prior of
  `(4.0, 2.0)`, four samples of 3 in state 0 and one sample of 9 in state 1, upstream
  gives 2.71 and 7.0; the conjugate posterior means are 2.67 and 4.33. This is a
  value bug, not a shape bug.
- `viterbi` in `_hmmc.cpp` breaks ties towards the larger state index in the backward
  pass (`std::max` over `(value, index)` pairs) and towards the smaller one for the
  last frame (`std::max_element`). The stand-in uses `argmax` for both.

## Seeded bugs

32 mutants in `mutants/`, one bug each; the first line of each file says what was changed.

`score.py` at 28c2530: clean has 0 errors in default mode and 0 with `numty-names`. 32 of 32 are real bugs on the harness. 18 are caught by default and 0 more under `numty-names` (the code is on by default at this commit, so the two modes agree). 11 are silent at runtime, and 1 of those are caught.

| file | runtime | default | names | class |
| --- | --- | --- | --- | --- |
| m01_normalize_flat_sum | crash | - | - | annotation_too_weak (the axis is an `int` value, the sum is `Any`) |
| m02_score_log_empty_dims | crash | Y | Y | caught |
| m03_posteriors_scaling_axis0 | silent | - | - | uncatchable_value_only |
| m04_decode_map_argmax_axis0 | silent | Y | Y | caught |
| m05_sample_cdf_axis0 | silent | - | - | uncatchable_square |
| m06_sample_concatenate | silent | - | - | hidden_by_escape (the `sample` ignore) |
| m07_stats_trans_dims | crash | Y | Y | caught |
| m08_stats_obs_swapped | crash | Y | Y | caught |
| m09_stats_start_dim | crash | Y | Y | caught |
| m10_accumulate_start_column | crash | Y | Y | caught |
| m11_stationary_no_T | silent | - | - | uncatchable_square |
| m12_mstep_trans_stray_T | silent | - | - | uncatchable_square |
| m13_init_transmat_no_size | silent | - | - | numty_false_negative (`dirichlet` is not solved) |
| m14_init_emissionprob_swapped | silent | - | - | numty_false_negative (`rand` is solved, the result of the in-place `normalize` call is not tied to the return) |
| m15_categorical_likelihood_no_T | crash | Y | Y | caught |
| m16_categorical_likelihood_rows | crash | Y | Y | caught |
| m17_categorical_likelihood_squeeze0 | crash | - | - | numty_false_negative (`squeeze` of a named axis is `Any`) |
| m18_categorical_accumulate_no_T | crash | - | - | numty_false_negative (`np.add.at` is not checked) |
| m19_multinomial_likelihood_buffer | crash | Y | Y | caught |
| m20_multinomial_trials_axis0 | crash | Y | Y | caught |
| m21_multinomial_logprob_row | crash | Y | Y | caught |
| m22_multinomial_emission_column | crash | Y | Y | caught |
| m23_multinomial_accumulate_swapped | crash | Y | Y | caught |
| m24_multinomial_mstep_no_keepdims | crash | Y | Y | caught |
| m25_multinomial_mstep_axis0 | silent | - | - | uncatchable_value_only (`(1, nf)` broadcasts) |
| m26_multinomial_sample_column | silent | - | - | numty_false_negative (`multinomial` is not solved) |
| m27_poisson_loglik_sum_axis0 | crash | Y | Y | caught |
| m28_poisson_lambda_column | crash | Y | Y | caught |
| m29_poisson_accumulate_post_axis1 | crash | Y | Y | caught |
| m30_poisson_mstep_no_newaxis | crash | Y | Y | caught |
| m31_poisson_sample_column | crash | - | - | numty_false_negative (`poisson` is not solved) |
| m32_init_lambdas_size_swapped | silent | - | - | numty_false_negative (`gamma` is not solved) |
