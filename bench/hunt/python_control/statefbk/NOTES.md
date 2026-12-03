# python-control: state feedback design (area notes)

Pins: python-control main `bfe9380` (2026-10-27; the source of the
extract), control 0.10.2 from PyPI (the reference `ref_check.py` runs
against), numty `c7b427f`, mypy 2.4.1, numpy 2.5.4.
Sub-issue sofeikov/numty#341 of #25.

## What was extracted

| clean.py | upstream | notes |
| --- | --- | --- |
| `ctrb`, `obsv` | `statefbk.py` 1034-1117 | the `(n, t*m)` and `(t*p, n)` loops as upstream |
| `place_acker` | `statefbk.py` 211-255 | |
| `lqr`, `dlqr` | `statefbk.py` 258-538 | matrices as arguments; the plain and the `integral_action` branch are the helpers `_lqr_plain`, `_lqr_integral`, `_dlqr_plain`, `_dlqr_integral`, and the augmentation is `_augment` |
| `care`, `dare` | `mateqn.py` 458-741 | `method='scipy'` path, without `E` |
| `lyap`, `dlyap` | `mateqn.py` 84-451 | `lyap` with and without `C`; `dlyap` without `C`, `E` |
| `_check_shape`, `_is_symmetric` | `mateqn.py` 755-806 | |
| `_check_gain` | `statefbk.py` 780-792 | the integral-action setup of `create_statefbk_iosystem` |
| `control_update`, `control_output` | `statefbk.py` 893-935 | the nonlinear controller's maps, with the closure variables as arguments |
| `_trajgen_matrices`, `_refgain_matrices`, `linear_controller` | `statefbk.py` 965-1011 | the linear controller's `A`, `B`, `C`, `D` for the two feed-forward patterns |
| `_solve_care`, `_solve_dare`, `_solve_sylvester`, `_solve_discrete_lyapunov` | scipy.linalg | numpy stand-ins: stable invariant subspace from `np.linalg.eig` of the Hamiltonian / symplectic matrix; Kronecker-product systems |

Left out: system objects as arguments, Slycot (`place_varga`, `gram`),
`place` (it calls `scipy.signal.place_poles`, which is in
`bench/hunt/scipy_signal/ltisys`), the generalized (`E`) equations, gain
scheduling, signal names, the closed-loop interconnection.

`_solve_dare` needs an invertible `A` (scipy's QZ-based solver does not);
the harness uses `0.2*A + I`.

`ref_check.py` runs every harness case through clean.py and through
`control` (`method='scipy'`), plus randomized cases `(n, m, p, ni)` in
`(6,3,2,2)`, `(5,1,4,1)`, `(3,2,5,1)`, `(7,4,3,2)`. 89/89 PASS, where:

- `place_acker` returns `(1, n)` at the pinned commit and `(n,)` in
  0.10.2; the values are compared after a reshape.
- the `refgain` controller with integral action raises
  `ControlDimension` in 0.10.2 (see below); those 5 cases are printed
  `KNOWN` and not compared.

## Annotation choices

- Sizes: `n` (states), `m` (inputs), `p` (outputs), `ni` (integrators).
  All four are declared TypeVars: a string spec with one name
  (`F64["n"]`) is a forward reference for mypy.
- `lqr`/`dlqr` are two overloads each: without `integral_action`, `Q` is
  `(n, n)` and the gain is `(m, n)`; with it, `Q` is `(n+ni, n+ni)` and
  the gain is `(m, n+ni)`.
- `ctrb` returns `F64[n, int]` and `obsv` `F64[int, n]`. The honest
  sizes are `n*m` and `n*p` (for `t=None`); a product of two names
  cannot be written in an annotation (documented, #335).
- `linear_controller` takes `sys_nstates` and `sys_ninputs` as `int`s,
  like the closure variables upstream, and returns four `F64[int, int]`:
  the shapes depend on the pattern. The two helpers it dispatches to
  take the sizes from `C` and `K` and declare exact returns
  (`(ni, 2*n+m)`, `(m, 2*n+m)`, `(ni, m+n)`, `(m, m+n)`).
- `control_update`/`control_output` keep the `int` arguments.
- The closed-loop eigenvalues are returned as `Arr[complex128, n]` through
  `.astype(complex128)`: `eigvals` is typed by the stubs (#350, decided),
  and `eig` gives `(n,)` complex128.
- `p: F64[int] = np.real(np.poly(poles))` in `place_acker`: without the
  annotation `np.poly` of an array-like is `Any` and the Ackermann sum
  is unchecked.

## NUMTY escapes

None.

## Imprecision probes (reveal_type on every assignment)

Precise: the Riccati stand-ins (`H` is `(2*n, 2*n)`, the eigenvector
split `(2*n, n)` -> `(n, n)`), the Kronecker systems (`(m*n, m*n)`,
`(n*n, n*n)`), `care`/`dare` gains `(m, n)`, `_augment`
(`(n+ni, n+ni)`, `(n+ni, m)`), both controller helpers.

Lost:

- `ctrb`: `np.zeros((n, t * m))` with `t: int` is `(n, Any)`, and the
  block slices `ctrb[:, k*m:(k+1)*m]` are `(n, ?U)`. The same in `obsv`.
  With `t = n` the buffer is `(n, m*n)`, but the slices are still `?U`.
- `np.linalg.solve(ct, pmat)` with `ct: (n, int)` is
  `ndarray[Any, Any]`, so the last-row slice of `place_acker` is unchecked.
- `eigvals(...)` is `ndarray[Any, Any]` (decided in #350).
- The bodies of `lyap`, `lqr`, `dlqr` (overload implementations with
  `Any` parameters).
- `control_output`: slices by the `int` arguments are `(?sys_nstates,)`
  and `(?sys_ninputs,)`.

## Upstream observations

- 0.10.2, `create_statefbk_iosystem(..., feedfwd_pattern='refgain',
  integral_action=C)`: `D_lqr = np.hstack([Kf, -K])` uses all `n + ni`
  columns of `K`, and the controller's `ss(...)` raises
  `ControlDimension: Incompatible dimensions of D matrix; expected (2, 6)
  but found (2, 7)`. The pinned commit slices `K[:, :sys_nstates]`.
  Mutant `m34_refgain_D_full_K` is that release code; numty reports it
  at the helper's return.
- `place_acker` with a multi-input `B` raises `LinAlgError: Last 2
  dimensions of the array must be square` from `np.linalg.solve`; the
  docstring describes `B` as a 2-D input matrix and does not say the
  method is single-input.
- `gram(sys, 'cf')` (Slycot only, not run here) writes
  `B[0:m, 0:n] = sys.B.transpose()` into `np.zeros_like(A)`, which cannot
  hold the `(m, n)` block when there are more inputs than states. Not
  verified.

## Seeded bugs

34 mutants in `mutants/`. Each is a copy of clean.py with one bug in a
function body. Score: `bench/hunt/score.py` at numty `c7b427f`
(`numty-names` is on by default, so the two modes of the scorer agree).
Runtime is the harness outcome. No mutant came out `same`.

| file | runtime | caught | class |
| --- | --- | --- | --- |
| m01_ctrb_zeros_dims | crash | yes | caught |
| m02_ctrb_dot_swapped | crash | - | numty_false_negative (a block slice `k*m:(k+1)*m` is `?U`, and the `(n, t*m)` buffer is `(n, Any)`) |
| m03_ctrb_slice_offbyone | crash | - | uncatchable_data_dependent (one column more or less in an unknown-width slice) |
| m04_obsv_zeros_dims | crash | yes | caught |
| m05_obsv_dot_swapped | crash | - | numty_false_negative (as m02) |
| m06_obsv_init_axis | crash | - | numty_false_negative (the slice bound `p` on the `n` axis gives `?U`; the buffer's other axis is `Any`) |
| m07_acker_last_column | silent | - | numty_false_negative (`np.linalg.solve` with an `int` axis in the first argument is `ndarray[Any, Any]`) |
| m08_acker_solve_swapped | silent | - | uncatchable_square |
| m09_care_K_noT | crash | yes | caught |
| m10_care_closed_loop_swapped | crash | yes | caught |
| m11_care_S_noT | crash | yes | caught |
| m12_dare_G_lhs | crash | yes | caught |
| m13_dare_S_noT | crash | yes | caught |
| m14_solve_care_G_order | crash | yes | caught |
| m15_solve_care_H_noT | crash | - | uncatchable_square |
| m16_solve_care_split_axis | crash | yes | caught |
| m17_solve_dare_Z_swapped | crash | - | uncatchable_square |
| m18_solve_care_S_noT | crash | yes | caught |
| m19_sylvester_kron_eye | crash | yes | caught |
| m20_sylvester_reshape_dims | silent | yes | caught |
| m21_dlyap_eye_dim | crash | yes | caught |
| m22_augment_zeros_dims | crash | yes | caught |
| m23_augment_B_hstack | crash | yes | caught |
| m24_augment_discrete_eye | crash | yes | caught |
| m25_lqr_integral_not_augmented | crash | yes | caught |
| m26_dlqr_N_default_dims | crash | yes | caught |
| m27_control_output_K_half | crash | - | annotation_too_weak (`sys_nstates` is an `int` argument, as upstream; the slices are `?sys_nstates`) |
| m28_control_output_ud_start | crash | - | annotation_too_weak (as m27) |
| m29_control_update_x_slice | crash | - | annotation_too_weak (as m27) |
| m30_trajgen_B_zeros | silent | yes | caught |
| m31_trajgen_D_eye | crash | yes | caught |
| m32_trajgen_C_half | silent | yes | caught |
| m33_refgain_B_eye | crash | yes | caught |
| m34_refgain_D_full_K | silent | yes | caught |


Totals: 34 real bugs, 23 caught. With `numty-names` turned off: 16.
6 are silent, and 4 of those are caught, all at a declared return. 4 are
uncatchable (3 square, 1 data-dependent). 4 are numty false negatives,
and 3 have `int` arguments where upstream has them.

Misleading message: `m31_trajgen_D_eye` gets, next to the names report on
the `hstack`, mypy's `Argument 1 to "hstack" has incompatible type
"list[object]"; expected "Sequence[_SupportsArray[dtype[Never]] | ...]"`.
