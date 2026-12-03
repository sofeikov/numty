# scipy.stats multinomial, dirichlet_multinomial and dirichlet: notes

Upstream: scipy v1.18.1, commit e4e854eaa8f18d807cd3496028e257e36caa93cc.
numty: branch `claude/hunt-scipy-stats`, commit 28c2530 (mypy 2.4.1, numpy 2.5.4).

## What was extracted

| clean.py | upstream |
| --- | --- |
| `_squeeze_output` | `scipy/stats/_multivariate.py:60-68` |
| `_dirichlet_check_parameters`, `_dirichlet_check_input`, `_lnB` | `_multivariate.py:2190-2197`, `2200-2241`, `2244-2262` |
| `dir_logpdf_core`, `dir_logpdf` | `dirichlet_gen._logpdf` `2380-2397`, `.logpdf` `2399-2418` |
| `dir_mean`, `dir_var`, `dir_cov`, `dir_entropy`, `dir_rvs` | `.mean` `2441-2457`, `.var` `2459-2477`, `.cov` `2479-2497`, `.entropy` `2499-2522`, `.rvs` `2524-2544` |
| `mnom_process_parameters`, `mnom_process_quantiles`, `_checkresult` | `multinomial_gen._process_parameters` `4004-4023`, `._process_quantiles` `4025-4046`, `._checkresult` `4048-4057` |
| `mnom_logpmf_core`, `mnom_logpmf` | `._logpmf` `4059-4060`, `.logpmf` `4062-4092` |
| `mnom_mean`, `mnom_cov`, `mnom_entropy`, `mnom_rvs` | `.mean` `4114-4128`, `.cov` `4130-4151`, `.entropy` `4153-4191`, `.rvs` `4193-4218` |
| `_dm_check_parameters` | `_dirichlet_multinomial_check_parameters`, `_multivariate.py:6741-6771` |
| `dm_logpmf`, `dm_mean`, `dm_var`, `dm_cov` | `dirichlet_multinomial_gen.logpmf` `6889-6912`, `.mean` `6933-6948`, `.var` `6950-6966`, `.cov` `6968-6990` |
| `_gammaln`, `_xlogy`, `_entr`, `_psi`, `_binom_pmf`, `_lgamma_scalar` | stand-ins for `scipy.special.gammaln` / `loggamma` (real positive arguments), `xlogy`, `entr`, `psi` and `scipy.stats.binom.pmf`, written with numpy and `math.lgamma` |

Left out: `pmf` / `pdf`, the frozen distributions.

Deviations from upstream: `mnom_mean` and `mnom_cov` write `result[npcond] = np.nan` inline
instead of calling `_checkresult` (its return rank depends on the data); `_dm_check_parameters`
always returns a 4-tuple (upstream returns 3 values when `x` is not given).

`ref_check.py` compares 115 cases against the installed scipy 1.18.1, all PASS: no batch, a batch of
3 and a 2 x 3 batch for every multinomial and dirichlet_multinomial function, invalid `n`, `p` and
`x` (the `nan` / `-inf` results), every accepted layout of the Dirichlet points, and the helpers
against `scipy.special`.

## Annotation choices

- Sizes: `k` (the event size), `n_pts`, `n_draws`, and the TypeVarTuple `*batch` for the leading
  axes that `n`, `p` (or `alpha`) and `x` share: `n: I64[*batch]`, `p: F64[*batch, k]`,
  `x: I64[*batch, k]`. This is the spelling upstream's broadcasting asks for: the functions work for
  no batch axis, one, or several.
- For dirichlet the event size is the FIRST axis and the points are on the last: `x` is
  `F64[k] | F64["k-1"] | F64[k, n_pts] | F64["k-1", n_pts]` (the last component may be left out).
- The elementwise helpers take and return `F64[*shape]`.
- `mnom_logpmf` returns `F64[*batch] | float`, `dm_logpmf` `F64[*batch] | np.float64` (the scalar
  for no batch axis).
- `dir_mean`, `dir_var`, `dir_cov` return `ndarray[tuple[int, ...], float64] | np.float64`: they
  end in `_squeeze_output`.
- `_dirichlet_check_input` was first written as four overloads. The implementation was then refused
  (`[misc]` "does not accept all possible arguments of signature 2") and the union call got
  `Never` errors, so it is one function with a union parameter and one ignore at the call.

## NUMTY ignores

| line | code | why |
| --- | --- | --- |
| 151 | `assignment` | the test `x.shape[0] != alpha.shape[0]` does not drop the `k-1` members of the union |
| 164 | `numty-names` | the 1-D member of `xeq0` is paired with the 2-D `alphalt1` that only the 2-D branch builds (cross pair of two unions) |
| 197 | `arg-type` | a union parameter with `F64[k]` and `F64["k-1"]` members is solved to `Never` for the `k-1` members, so the same union is refused as an argument |

## Imprecision probes (reveal_type on clean.py intermediates)

Exact: `p.sum(axis=-1)` `(*batch,)`; `np.any(p < 0, axis=-1)` `(*batch,)`; `p - q` of two
`(*batch, k)`; `n < 0`; `(n < 0) | pcond`; `a[..., :, np.newaxis] * a[..., np.newaxis, :]`
`(*batch, k, k)`; `n[..., np.newaxis]` `(*batch, 1)`; everything in the dirichlet moments
(`np.outer(a, a)` `(k, k)`, `np.diag(a)`).

Lost, all with `*batch` operands:

- `n * p`, `p / n` with `n: (*batch,)` and `p: (*batch, k)`: `ndarray[Any, Any]`, no report. With one
  batch TypeVar the same expression reports `nb and k are different names`.
- `n[..., np.newaxis] + p.sum(axis=-1)`: `Any`.
- `np.einsum("...j,...k->...jk", p, p)`: `Any` (solved for a fixed rank).
- `c[..., ii, ii]` with `ii = np.arange(k)`, `p[0]`, `c[0, 0]`, `p.sum(axis=0)`: `(Any, ...)` or `Any`.
- `np.array([1 - np.sum(x, 0)])` with `x` a union: `(Any, ...)` with dtype `Any`, so the
  `np.vstack` / `np.append` that follow have no shape.
- A helper `f(x: F64[*shape], y: F64[*shape]) -> F64[*shape]` called with two different ranks
  returns `tuple[n_pts | k, ...]` and reports nothing.

Other:

- `np.floor(n)` of an int64 array is typed int64 (float64 at run time). This is the numpy stub's
  signature, not numty.
- `RandomState.multinomial(n, p, size)` and `.dirichlet(alpha, size)`: the stub type, no shape.

## The same code with one batch axis

To separate the TypeVarTuple from the rest, the area was re-scored with `*batch` replaced by one
TypeVar `nb` (`n: I64[nb]`, `p: F64[nb, k]`) in clean.py and in every mutant, static check only.
clean.py then has 3 errors (the no-batch call in `mnom_rvs`, a true rank conflict under that
typing), and numty catches 17 of the 28 mutants instead of 3. The 14 that differ are marked
`*batch` in the table below.

## Upstream observations (scipy 1.18.1)

None. `multinomial.entropy` for a negative `n` returns `nan` through `_checkresult` after computing
with the invalid value; the stand-in `_lgamma_scalar` returns `inf` at the poles to follow it.

## Seeded bugs

28 mutants, each with one bug in a function body, written before numty was run on any of them.
Scored with `bench/hunt/score.py`: clean.py has 0 errors in both modes, all 28 mutants change
behaviour on the harness (24 crash, 4 silent). numty catches 3 (both modes; numty-names is on by
default) and none of the 4 silent ones. 6 cannot be caught by any shape checker, and 19 are numty
false negatives, 14 of them only because the batch axes are a TypeVarTuple.

| file | bug kind | runtime | default | names | class |
| --- | --- | --- | --- | --- | --- |
| m01_dir_input_last_axis | wrong_axis | crash | yes | yes | caught |
| m02_dir_input_hstack | wrong_axis | crash | - | - | numty_false_negative (`np.array([1 - np.sum(x, 0)])` of a union is `(Any, ...)`, so `hstack` and `vstack` of it have no shape) |
| m03_dir_input_tile | other | silent | - | - | uncatchable_value_only (same shape, wrong layout) |
| m04_dir_input_reshape_reversed | wrong_builder_dim | crash | - | - | numty_false_negative (`reshape(xf.shape[::-1])` is `(Any, ...)`) |
| m05_dir_input_simplex_axis | wrong_axis | crash | yes | yes | caught |
| m06_dir_logpdf_no_T | forgot_T | crash | - | - | numty_false_negative (a `F64[*shape]` helper given `(k,)` and `(k, n_pts)` joins the sizes instead of reporting) |
| m07_dir_logpdf_sum_axis | wrong_axis | crash | - | - | numty_false_negative (same helper result, then a union return) |
| m08_dir_cov_forgot_diag | other | silent | - | - | uncatchable_value_only (`(k,)` broadcasts against `(k, k)`) |
| m09_mnom_params_sum_axis | wrong_axis | crash | - | - | numty_false_negative (`p.sum(axis=0)` with `*batch` is `Any`; with one batch axis the `\|=` with a `(k,)` left side is not reported either) |
| m10_mnom_params_any_no_axis | wrong_axis | silent | - | - | uncatchable_value_only (a 0-d flag broadcasts) |
| m11_mnom_quantiles_sum_axis | wrong_axis | crash | - | - | numty_false_negative (`*batch`) |
| m12_mnom_logpmf_sum_all | wrong_axis | silent | - | - | uncatchable_value_only (a 0-d total broadcasts) |
| m13_mnom_logpmf_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`*batch`) |
| m14_mnom_mean_missing_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`*batch`) |
| m15_mnom_cov_one_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`*batch`) |
| m16_mnom_cov_einsum_inner | other | crash | - | - | numty_false_negative (`*batch`: einsum with `...`) |
| m17_mnom_cov_diag_no_ellipsis | wrong_index | crash | - | - | numty_false_negative (`*batch`) |
| m18_mnom_cov_p_first_axis | wrong_index | crash | - | - | numty_false_negative (`*batch`) |
| m19_mnom_entropy_sum_axis | wrong_axis | crash | - | - | numty_false_negative (`*batch`) |
| m20_mnom_entropy_new_shape | wrong_builder_dim | crash | - | - | uncatchable_data_dependent (a shape tuple of run-time length) |
| m21_mnom_entropy_sum_one_axis | wrong_axis | crash | - | - | uncatchable_data_dependent (same) |
| m22_dm_check_sum_axis | wrong_axis | crash | - | - | numty_false_negative (`*batch`) |
| m23_dm_logpmf_sum_axis | wrong_axis | crash | - | - | numty_false_negative (`*batch`) |
| m24_dm_mean_missing_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`*batch`) |
| m25_dm_cov_aiaj_same_axis | missing_newaxis_or_keepdims | crash | yes | yes | caught |
| m26_dm_cov_one_newaxis | missing_newaxis_or_keepdims | crash | - | - | numty_false_negative (`*batch`) |
| m27_dm_cov_diag_no_ellipsis | wrong_index | crash | - | - | numty_false_negative (`*batch`) |
| m28_dm_cov_arange_first_axis | wrong_index | crash | - | - | numty_false_negative (`*batch`) |

What the misses come from:

- With `(*batch,)` against `(*batch, k)`, numty cannot align the trailing axes, and instead of
  reporting or keeping an unknown rank it returns `ndarray[Any, Any]`. Reductions over a positive
  axis, integer indices from the front, and einsum with `...` do the same. 14 of the 19 false
  negatives are this; the fixed-rank run above reports each of them.
- A helper generic in `*shape` unifies two different ranks without a report (m06, m07).
- Unions in `_dirichlet_check_input`: `hstack` for `vstack` and a reversed reshape pass (m02, m04).

Message quality: m01 and m05 are `sum axis 1 is out of range for 1 dimensions (shape (k,))`, once
per 1-D member of the union: the bug is caught through the member for which the axis does not
exist, not through the 2-D member where the axis is wrong. m25 is a return error that prints
`(*batch, k, 1)` against `(*batch, k, k)`.
