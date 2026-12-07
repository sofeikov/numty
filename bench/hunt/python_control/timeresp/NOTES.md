# python-control: time responses (area notes)

Pins: python-control main `bfe9380` (2026-10-27; the source of the
extract), control 0.10.2 from PyPI (the reference `ref_check.py` runs
against), numty `c7b427f`, mypy 2.4.1, numpy 2.5.4.
Sub-issue sofeikov/numty#341 of #25.

## What was extracted

All from `control/timeresp.py`, into one numpy-only `clean.py`:

| clean.py | upstream lines | notes |
| --- | --- | --- |
| `TimeResponseData.__init__`, `outputs`, `states`, `inputs` | 280-452, 528-611 | without labels |
| `_process_time_response` | 1266-1331 | the squeeze rules |
| `_check_convert_array` | 811-916 | |
| `_forced_response_arrays`, `forced_response` | 920-1262 | state-space systems; the body up to the result arrays is `_forced_response_arrays`, and `forced_response` wraps them |
| `step_response`, `initial_response`, `impulse_response` | 1334-1531, 1765-1889, 1892-2093 | one system, a given time vector |
| `StateSpace` | | a container for `A`, `B`, `C`, `D`, `dt` |
| `expm`, `_dlsim` | scipy | numpy stand-ins: Pade 13 (the one of `bench/hunt/scipy_signal/ltisys`), and `scipy.signal.dlsim` for a state-space system with a given `t` |

Left out: transfer functions and nonlinear systems, lists of systems,
the default time vector, `interpolate=True`, labels, plotting,
`step_info`.

One structural change: upstream's `step_response` and `impulse_response`
call `forced_response` per input and read `response.y`/`response.x`
back from the `TimeResponseData`. Here they call
`_forced_response_arrays`, so the per-input results stay
`(n_outputs, n_steps)` and `(n_states, n_steps)` on the way into the
`(n_outputs, n_inputs, n_steps)` buffers. Through `TimeResponseData` the
arrays have no rank (2-D or 3-D, by construction).

Other edits: `U`/`T`/`X0` -> `U_in`, `T_arr`, `X0_arr`, ... after each
conversion (mypy's first-binding rule); `impulse_response` builds its
`uout` with `np.empty` (upstream: `np.full(..., None)`, an object array
whose entries are all overwritten).

`ref_check.py` runs every harness case through clean.py and through
`control`, plus randomized MIMO cases `(n, m, p, T)` in `(6,3,2,17)`,
`(5,1,4,9)`, `(3,4,5,13)`, `(1,2,3,7)`, continuous and discrete (also
decimated). Each case compares time, the processed outputs, states and
inputs, and the raw `y`, `x`, `u`. 94/94 PASS.

## Annotation choices

- Sizes: `n_states`, `n_inputs`, `n_outputs` (class parameters of
  `StateSpace`), `n_steps` (time points), `n_out` (the samples `_dlsim`
  produces, a size it chooses).
- `T`, `U` and `X0` are `ArrayLike`, as upstream: scalars, lists, a
  `(1, n_steps)` time row, a `(n_states, 1)` column and, with
  `transpose=True`, time-first inputs are all accepted and sorted out by
  `_check_convert_array`. After the conversion the locals are declared:
  `T_arr: F64["n_steps"]`, `X0_arr: F64["n_states"]`,
  `U_arr: F64["n_inputs n_steps"]`. `n_steps` is a size
  `_forced_response_arrays` chooses.
- `TimeResponseData` holds `y`, `x`, `u` as float64 arrays of any rank
  (`AnyF64`), and its `outputs`/`states`/`inputs` return the same: the
  rank depends on `squeeze`, `issiso`, `transpose` and the trace count.
  numty has no way to state it, and the squeeze code checks nothing.
- At the calls in `step_response` the chosen size is `?n_steps@line`,
  not the caller's `n_steps`: the time vector goes in as `ArrayLike`.
  A chosen size against a name is reported under `numty-names`
  (issues 306/307, by design). Since issue 408 the buffers with a union
  dim (below) are checked, so the call's `y` and `x` are bound to
  annotated locals in the caller's `n_steps`, one escape each.

## NUMTY escapes

Five `# type: ignore[assignment]` lines:

- line 526, `_forced_response_arrays`: `U_chk.reshape(1, -1)` is declared
  `F64["n_inputs n_steps"]`. A 1-D `U` is only legal when `n_inputs == 1`
  (the `legal_shapes` list just above), so the `(1, n_steps)` row is
  `(n_inputs, n_steps)`. numty refuses the literal 1 against the name.
  Since issue 404 a test that fixes a size at 1 narrows it where the test
  holds, but here `n_inputs == 1` is only in the conditional expression
  that builds `legal_shapes`, so the escape stays.

- lines 682-683 (`step_response`) and 777-778 (`impulse_response`):
  `y: F64["n_outputs n_steps"] = y_c` and the same for `x`. The call
  chooses `?n_steps@line` for the time axis, as `T_arr` goes in as
  `ArrayLike`; the buffers are `T_arr.size` long. The escape is on these
  lines alone, so the buffer writes below them are checked on every axis.

## Imprecision probes (reveal_type on every assignment)

Precise: the whole continuous path (`M` is
`(2*n_inputs+n_states, 2*n_inputs+n_states)`, the three slices of
`expM` are `(n_states, n_states)` and `(n_states, n_inputs)`), `_dlsim`
(`(n_out, n_states)`, `(n_out, n_outputs)`), the decimated
`yout_d[::inc, :]` (accepted as `(n_steps, n_outputs)`).

Lost:

- `ninputs = sys.ninputs if input is None else 1` is `n_inputs | int`,
  and `np.empty((noutputs, ninputs, T_arr.size))` is
  `(n_outputs | int, n_inputs | int, n_steps)`. Since issue 408 such an
  axis is read as `int`: an index keeps the other axes, so the buffer
  writes are checked, but the `int` axes fit any size (m21, m23).
- `np.interp(tout, t, u[:, j])` is `Any`.
- `u_dt = np.zeros((out_samples, B.shape[1]))` is `(int, n_inputs)`,
  while `xout` and `yout`, built the same way, are `(n_out, ...)` because
  they are returned under that name.
- Everything through `_check_convert_array`, `_process_time_response`
  and `TimeResponseData` (any-rank arrays).

## Upstream observations

- `step_response(sys, T, input=[0])` raises `TypeError: object of type
  'NoneType' has no len()`: lines 1474 and 1481 test
  `len(input_indices)` and `len(output_indices)`, the canonical keyword
  names, after the value was resolved from the alias into `input` and
  `output`. `input_indices=[0]` works. The same code is in
  `impulse_response` (2022, 2029).
- `impulse_response` stores its inputs in an object array
  (`np.full(..., None)`), so `response.inputs` has dtype `object`, where
  `step_response` gives float64.

## Seeded bugs

32 mutants in `mutants/`. Each is a copy of clean.py with one bug in a
function body. Score: `bench/hunt/score.py` at numty `c7b427f`
(`numty-names` is on by default, so the two modes of the scorer agree).
Runtime is the harness outcome. No mutant came out `same`.

| file | runtime | caught | class |
| --- | --- | --- | --- |
| m01_dlsim_xout_dims | crash | yes | caught |
| m02_dlsim_yout_cols | crash | yes | caught |
| m03_dlsim_Bu_swapped | crash | yes | caught |
| m04_dlsim_u_axis | crash | yes | caught (since #432; was: `np.interp` is `Any`) |
| m05_dlsim_y_D_state | crash | yes | caught |
| m06_fr_xout_dims | crash | yes | caught |
| m07_fr_x0_axis | crash | yes | caught |
| m08_fr_yout_transposed | crash | yes | caught |
| m09_fr_expAdt_axis | crash | yes | caught |
| m10_fr_M_zero_block | crash | yes | caught |
| m11_fr_M_identity | crash | yes | caught |
| m12_fr_Bd1_slice | crash | yes | caught |
| m13_fr_Bd0_rows | crash | yes | caught |
| m14_fr_Ad_offset | silent | - | uncatchable_square (another block of the same shape) |
| m15_fr_U_index_axis | crash | yes | caught |
| m16_fr_yout_D_T | crash | yes | caught |
| m17_fr_dlsim_U_no_transpose | crash | yes | caught |
| m18_fr_discrete_x_no_transpose | crash | yes | caught |
| m19_fr_legal_shapes_U | crash | - | uncatchable_data_dependent (the legal shapes are runtime tuples) |
| m20_fr_legal_shapes_X0 | crash | - | uncatchable_data_dependent (as m19) |
| m21_step_yout_dims | crash | - | numty_false_negative (the swapped axes are both `n_inputs | int` / `n_outputs | int`, read as `int`, issue 408) |
| m22_step_xout_dims | crash | yes | caught (since issue 408) |
| m23_step_trace_axis | crash | - | numty_false_negative (as m21: the index lands on an `int` axis) |
| m24_step_U_axis | crash | yes | caught |
| m25_step_x_gets_y | crash | yes | caught (since issue 408) |
| m26_impulse_X0_row | crash | - | annotation_too_weak (`X0` is `ArrayLike`, as upstream accepts scalars and columns) |
| m27_impulse_pulse_index | silent | - | uncatchable_value_only |
| m28_initial_output_axis | crash | - | uncatchable_data_dependent (the result goes into a container whose rank depends on the flags) |
| m29_ptr_siso_one_index | silent | - | uncatchable_data_dependent (squeeze rules: the rank depends on runtime flags) |
| m30_ptr_roll_direction | silent | - | uncatchable_value_only (an axis permutation of an array of unknown rank) |
| m31_trd_ntraces_swapped | crash | - | uncatchable_data_dependent (as m29) |
| m32_states_siso_axis | silent | - | uncatchable_data_dependent (as m29) |


Totals at `c7b427f`: 32 real bugs, 17 caught. With `numty-names` turned
off: 6. 5 are silent, and none of those is caught: all five are in the
squeeze code or change values only. 9 are uncatchable (6 data-dependent,
most of them in the squeeze rules, 2 value-only, 1 square). 5 are numty
false negatives (4 behind the union dim, 1 `np.interp`), and 1 has an
`ArrayLike` argument where upstream has it.

Rescored statically after issue 408: 20 caught. `np.interp` (#432)
added m04, and indexing past the union dim added m22 and m25; m21 and
m23 stay behind the `int` axes.
