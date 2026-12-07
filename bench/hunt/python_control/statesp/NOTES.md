# python-control: MIMO state-space systems (area notes)

Pins: python-control main `bfe9380` (2026-10-27; the source of the
extract), control 0.10.2 from PyPI (the reference `ref_check.py` runs
against), numty `c7b427f`, mypy 2.4.1, numpy 2.5.4.
Sub-issue sofeikov/numty#341 of #25.

## What was extracted

All from `control/statesp.py` unless noted, into one numpy-only `clean.py`:

| clean.py | upstream lines | notes |
| --- | --- | --- |
| `_ssmatrix` | 2274-2345 | as upstream |
| `ss` | `StateSpace.__init__` 207-228, 262-272 | the array-like normalisation of the constructor: 1-D `B`/`C`, scalar zero `D`, static gains |
| `StateSpace.__init__` | 262-272 | takes four 2-D float matrices and checks them with `_check_shape` |
| `__neg__`, `__add__`, `__radd__`, `__sub__`, `__rsub__`, `__mul__`, `__rmul__` | 556-733 | the three branches of each operator (scalar, array, system) are the helpers `_add_scalar`, `_add_array`, `_parallel`, `_mul_scalar`, `_mul_array`, `_series`, `_rmul_scalar`, `_rmul_array`, so each has a typed signature; the operators are overloads over them |
| `inverse` | `__pow__` 747-771, exponent -1 | |
| `horner` | 849-923 | the numpy fallback; the Slycot path is left out |
| `__call__`, `_process_frequency_response`, `dcgain` | 773-790, `lti.py` 727-754, 154-160 | the squeeze rules |
| `feedback` | 992-1059 | `other` is a state-space system |
| `lft` | 1061-1163 | as upstream (`np.block`, `int` arguments `nu`, `ny`) |
| `append` | 1246-1283 | |
| `__getitem__`, `_process_subsys_index` | 1285-1303, `iosys.py` 1341-1360 | integer, slice and list indices; no signal names |
| `dynamics`, `output` | 1433-1528 | |
| `remove_useless_states` | `_remove_useless_states` 350-377 | a function over `A`, `B`, `C` |
| `common_timebase`, `_check_shape` | `namedio.py`, `mateqn.py` 755-796 | reduced to what the extract needs |

Left out: signal names, the `NonlinearIOSystem` base class, transfer
function operands, complex scalar gains, the Slycot path of `horner`,
`zeros`, `minreal`, `sample`, and the promotion of a SISO operand to a
MIMO one (`bdalg.append`).

Behaviour-preserving edits: `shape` -> `shape2` in `_ssmatrix` and
`A`/`B`/`C`/`D` -> `A_m`... in `ss` (mypy's first-binding rule), the
backslash continuation in `horner` became parentheses (to carry the
escape comment), `inverse` raises the `TypeError` Python raises for
upstream's `NotImplemented`.

`ref_check.py` runs every harness case through clean.py and through
`control.StateSpace`, plus randomized MIMO cases `(n, m, p)` in
`(6,3,2)`, `(5,1,4)`, `(3,4,5)`, `(1,2,3)`. 101/101 PASS.

## Annotation choices

- Sizes: `n_states`, `n_inputs`, `n_outputs` (class parameters,
  covariant, as in `bench/hunt/scipy_signal/ltisys`), `n_s2`, `n_in2`,
  `n_out2` (the other system), `n_io` (a square system in `inverse`),
  `k_cols`/`k_rows` (a matrix gain), `n_freq`, `n_kept`.
- Connections return `StateSpace[int, ...]`: the state count
  `n_s2+n_states` has no spelling as a type argument (#358, decided).
- `lft` and `append` return `StateSpace[int, int, int]`. Inside `append`
  the four buffers are typed exactly (`(n_s2+n_states, n_in2+n_inputs)`).
- `ss` returns `StateSpace[int, int, int]`: the rank of an array-like
  argument is known at runtime only.
- `__call__` and `dcgain` return `Any`: the rank depends on the `squeeze`
  flag, on whether `x` is a scalar, and on the system being SISO.
- `inverse` is annotated on `self: StateSpace[n_states, n_io, n_io]`, so
  a non-square system is refused at the call.

## NUMTY escapes

One `# type: ignore` line:

- line 180, `remove_useless_states` return (`[return-value]`): each
  `np.delete(..., useless, axis)` gives its own unknown size, and the
  declared `n_kept` on all three results cannot be proven. The first
  result's first axis takes the name; the others are refused.

The `horner` one-state fast path multiplies `(n_outputs, n_states,
n_freq)` by `(n_states, n_inputs, 1)`. It carried a
`# type: ignore[numty-names]` until issue 404: the branch is guarded by
`self.nstates == 1`, and numty now reads `n_states` as 1 there, so the
product is `(n_outputs, n_inputs, n_freq)` with no ignore. The mutant
patches were rebuilt against the edited clean.py.

## Imprecision probes (reveal_type on every assignment)

Precise: every block of `_parallel`, `_series` and `feedback`
(`(n_s2+n_states, n_s2+n_states)`, the solve of `(n_inputs,
n_outputs+n_s2)` and its two slices `(n_inputs, n_outputs)` and
`(n_inputs, n_s2)`), the `append` buffers, `inverse`, the `horner` loop
(`xr` is `(n_states, n_inputs)` complex128), `dynamics`/`output` columns.

Lost:

- `lft`: slices bounded by the `int` arguments are named after them
  (`(?ny, ?nu)`, `(-?ny+n_outputs, n_states)`), but `np.eye(ny)` is
  `(int, int)`, and `np.block([[np.eye(ny), -D22], [-Dbar11,
  np.eye(nu)]])` is `(2*?U, ?U)`: one unknown for two rows of different
  height. `np.linalg.solve(F, ...)` is then `ndarray[Any, Any]`, and the
  eight slices of `TH` and the four result blocks are `Any`.
- `np.squeeze(out, axis=2)` of `(n_outputs, n_inputs, n_freq)` is
  `ndarray[Any, Any]`.
- `np.atleast_1d(x)` of `complex | Arr[...]` has no shape (#354,
  decided), so `out` in `__call__` is `(n_outputs, n_inputs, Any)`.
- `np.intersect1d` and `np.union1d` are `ndarray[Any, Any]`.
- `self.B[:, inpdx]` with `inpdx: slice | list[int]` is `(n_states, ?U)`.

## Upstream observations

- `StateSpace.__add__` with an array (lines 582, also `__radd__`,
  `__sub__`, `__rsub__`): the check is `self.ninputs != other.shape[0]`,
  but the array is added to `D`, which is `(noutputs, ninputs)`. For a
  system with 2 inputs and 3 outputs `sys + np.ones((3, 2))` raises
  `ValueError: array has incompatible shape`; a `(2, 2)` array passes the
  check and fails in numpy. Only systems with as many inputs as outputs
  work. clean.py keeps the check (`_add_array`), and the harness records
  the error (`add_matrix_nonsquare`). numty does not report it: the
  comparison is between two `int`s.
- The 0.10.2 release differs from the pinned commit in the extracted
  code in two places: `A.shape = (0, 0)` against `A.reshape((0, 0))`
  for static systems, and `feedback` with a scalar `other`. Neither
  changes a harness result.

## Seeded bugs

34 mutants in `mutants/`. Each is a copy of clean.py with one bug in a
function body. Score: `bench/hunt/score.py` at numty `c7b427f`
(`numty-names` is on by default, so the two modes of the scorer agree).
Runtime is the harness outcome. No mutant came out `same`.

| file | runtime | caught | class |
| --- | --- | --- | --- |
| m01_parallel_B_axis | crash | yes | caught |
| m02_parallel_C_axis | crash | yes | caught |
| m03_parallel_zeros_dims | crash | yes | caught |
| m04_series_BC_swapped | crash | yes | caught |
| m05_series_B_forgot_D | crash | yes | caught |
| m06_series_C_order | silent | - | uncatchable_value_only (the two blocks swap inside one `n_s2+n_states` axis) |
| m07_series_D_swapped | crash | yes | caught |
| m08_mul_array_T | crash | yes | caught |
| m09_rmul_array_swapped | crash | yes | caught |
| m10_add_array_T | silent | yes | caught |
| m11_inverse_Bi_swapped | crash | yes | caught |
| m12_inverse_Ci_swapped | crash | yes | caught |
| m13_horner_out_dims | crash | yes | caught |
| m14_horner_D_T | crash | yes | caught |
| m15_horner_static_newaxis | crash | yes | caught |
| m16_horner_eye_dim | crash | yes | caught |
| m17_freq_squeeze_axis | crash | - | numty_false_negative (`np.squeeze(out, axis=k)` of a named axis is `ndarray[Any, Any]`) |
| m18_feedback_F_swapped | crash | yes | caught |
| m19_feedback_split_attr | crash | - | numty_false_negative (a slice bound that is another axis's size gives `?U`, and an unknown against a name is silent) |
| m20_feedback_T1_eye | crash | yes | caught |
| m21_feedback_A_block | crash | yes | caught |
| m22_feedback_C_axis | crash | yes | caught |
| m23_feedback_D_swapped | crash | yes | caught |
| m24_lft_F_blocks | silent | - | uncatchable_value_only (both orders have the same block shapes) |
| m25_lft_Bres_H | crash | - | annotation_too_weak (`nu`, `ny` are `int` arguments; two different unknowns are silent, and after `np.linalg.solve` the blocks are `Any`) |
| m26_lft_D21_slice | crash | - | annotation_too_weak (as m25) |
| m27_append_B_offsets | crash | - | numty_false_negative (slice bounds named for the other axis, `B[ninputs:, nstates:]`, give `?U`) |
| m28_append_C_dims | crash | yes | caught |
| m29_getitem_D_swapped | crash | - | uncatchable_data_dependent (the index is a slice or a list; the selected count is data) |
| m30_getitem_B_axis | crash | - | uncatchable_data_dependent (as m29) |
| m31_dynamics_no_reshape | silent | yes | caught |
| m32_output_B_for_D | crash | yes | caught |
| m33_ssmatrix_axis | crash | - | uncatchable_data_dependent (array-like input; the rank is known at runtime only) |
| m34_remove_useless_axis | crash | - | hidden_by_ignore (the error is on the `return` line that carries the `np.delete` escape) |


Totals: 34 real bugs, 23 caught. With `numty-names` turned off: 16 (with the names check off clean.py itself had one error, at the `horner` return behind the escape; since issue 404 it has none, and the mutants were not scored again).
4 are silent, and 2 of those are caught. 5 are uncatchable (2 value-only,
3 data-dependent). 3 are numty false negatives, 2 have `int` arguments
where upstream has them, and 1 is hidden by an escape.

Of the 23 catches, 21 are reported as two different names on the line of
the bug; `m28` is reported at the constructor call (call-site binding)
and `m31` at the declared return.
