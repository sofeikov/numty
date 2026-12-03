"""Harness for the python-control state-space extract.

Sizes never coincide: 4 states, 2 inputs, 3 outputs for the main system;
5 states and 6 inputs for the series partner; 5 states for the parallel
and feedback partners; 7 rows for an output gain; 5 frequencies.
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_X, N_U, N_Y, N_W = 4, 2, 3, 5


def _system(rng: np.random.Generator, n: int, m: int, p: int) -> tuple[np.ndarray, ...]:
    A = rng.standard_normal((n, n)) - 2.5 * np.eye(n)
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))
    D = rng.standard_normal((p, m))
    return A, B, C, D


def _ss(sys: Any) -> list[np.ndarray]:
    return [np.asarray(sys.A), np.asarray(sys.B), np.asarray(sys.C), np.asarray(sys.D)]


def _err(fn: Any) -> str:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return "no error"


def run(mod: Any) -> dict[str, object]:
    rng = np.random.default_rng(341)
    out: dict[str, object] = {}

    A, B, C, D = _system(rng, N_X, N_U, N_Y)
    sys1 = mod.ss(A, B, C, D)
    out["ss"] = _ss(sys1)

    # --- construction and normalisation -----------------------------------
    out["ss_1d_B_C"] = _ss(mod.ss(A, B[:, 0], C[0, :], 0))
    out["ss_scalar_D_zero"] = _ss(mod.ss(A, B, C, 0))
    out["ss_static"] = _ss(mod.ss([], [], [], D))
    out["ss_scalar"] = _ss(mod.ss(-1.0, 2.0, 3.0, 4.0))
    out["ss_lists"] = _ss(mod.ss([[-1.0, 0.5], [0.0, -2.0]], [1.0, 3.0], [1.0, 0.0], 0))
    out["err_A_not_square"] = _err(lambda: mod.ss(B, B, C, D))
    out["err_B_rows"] = _err(lambda: mod.ss(A, C, C, D))
    out["err_D_shape"] = _err(lambda: mod.ss(A, B, C, D.T))
    out["err_3d"] = _err(lambda: mod.ss(np.zeros((2, 2, 2)), B, C, D))

    # --- arithmetic --------------------------------------------------------
    out["neg"] = _ss(-sys1)
    A2, B2, C2, D2 = _system(rng, 5, 6, N_U)       # series: outputs = sys1 inputs
    sys2 = mod.ss(A2, B2, C2, D2)
    out["series"] = _ss(sys1 * sys2)
    A3, B3, C3, D3 = _system(rng, 5, N_U, N_Y)     # parallel: same inputs/outputs
    sys3 = mod.ss(A3, B3, C3, D3)
    out["parallel"] = _ss(sys1 + sys3)
    out["difference"] = _ss(sys1 - sys3)
    out["add_scalar"] = _ss(sys1 + 0.75)
    out["radd_scalar"] = _ss(0.75 + sys1)
    out["mul_scalar"] = _ss(sys1 * 2.5)
    out["rmul_scalar"] = _ss(1.5 * sys1)
    K_in = rng.standard_normal((N_U, 6))
    out["mul_matrix"] = _ss(sys1 * K_in)
    K_out = rng.standard_normal((7, N_Y))
    out["rmul_matrix"] = _ss(K_out * sys1)
    out["add_matrix_nonsquare"] = _err(lambda: sys1 + np.ones((N_Y, N_U)))
    sq = mod.ss(A, B, C[:N_U], D[:N_U])
    D_sq = rng.standard_normal((N_U, N_U))
    out["add_matrix_square"] = _ss(sq + D_sq)
    out["rsub_matrix_square"] = _ss(D_sq - sq)
    out["err_series_dims"] = _err(lambda: sys1 * sys3)
    out["err_parallel_dims"] = _err(lambda: sys1 + sys2)
    out["err_mul_matrix"] = _err(lambda: sys1 * np.ones((N_Y, 6)))
    out["err_rmul_matrix"] = _err(lambda: np.ones((7, N_U)) * sys1)
    out["err_dt"] = _err(lambda: mod.ss(A, B, C, D, 0.1) + mod.ss(A3, B3, C3, D3, 0.2))
    out["inverse"] = _ss(sq.inverse())
    out["err_inverse"] = _err(lambda: sys1.inverse())

    # --- frequency response --------------------------------------------------
    x = 1j * np.linspace(0.3, 4.0, N_W)
    out["horner"] = sys1.horner(x)
    one_state = mod.ss(A[:1, :1], B[:1], C[:, :1], D)
    out["horner_one_state"] = one_state.horner(x)
    static = mod.ss([], [], [], D)
    out["horner_static"] = static.horner(x)
    out["call_array"] = sys1(x)
    out["call_scalar"] = sys1(0.5j)
    out["call_squeeze"] = sys1(x, squeeze=True)
    siso = mod.ss(A, B[:, :1], C[:1], D[:1, :1])
    out["call_siso"] = siso(x)
    out["call_siso_scalar"] = siso(0.5j)
    out["call_siso_nosqueeze"] = siso(x, squeeze=False)
    out["call_siso_scalar_nosqueeze"] = siso(0.5j, squeeze=False)
    simo = mod.ss(A, B[:, :1], C, D[:, :1])
    out["call_simo_squeeze"] = simo(x, squeeze=True)
    out["call_simo_scalar_squeeze"] = simo(0.5j, squeeze=True)
    out["dcgain"] = sys1.dcgain()
    out["dcgain_siso"] = siso.dcgain()
    out["dcgain_discrete"] = mod.ss(0.1 * A, B, C, D, 0.1).dcgain()

    # --- feedback, lft, append, indexing ------------------------------------
    A4, B4, C4, D4 = _system(rng, 5, N_Y, N_U)     # feedback path: outputs -> inputs
    sys4 = mod.ss(A4, B4, C4, 0.3 * D4)
    out["feedback"] = _ss(sys1.feedback(sys4))
    out["feedback_positive"] = _ss(sys1.feedback(sys4, 1))
    out["err_feedback_dims"] = _err(lambda: sys1.feedback(sys2))
    A5, B5, C5, D5 = _system(rng, 6, 5, 7)
    plant = mod.ss(A5, B5, C5, 0.2 * D5)           # 5 inputs, 7 outputs
    A6, B6, C6, D6 = _system(rng, 3, 4, 3)
    ctrl = mod.ss(A6, B6, C6, 0.2 * D6)            # 4 inputs, 3 outputs
    out["lft_default"] = _ss(plant.lft(ctrl))
    out["lft_partial"] = _ss(plant.lft(ctrl, 2, 3))
    out["lft_small"] = _ss(sys1.lft(mod.ss(A6, B6[:, :1], C6[:1], 0.2 * D6[:1, :1])))
    out["append"] = _ss(sys1.append(sys2))
    out["getitem_slices"] = _ss(sys1[1:, :])
    out["getitem_int"] = _ss(sys1[2, 1])
    out["getitem_lists"] = _ss(sys1[[0, 2], [1]])
    out["getitem_list_slice"] = _ss(sys1[[2, 0], :1])
    out["err_getitem"] = _err(lambda: sys1[1])

    # --- dynamics, output ----------------------------------------------------
    x0 = rng.standard_normal(N_X)
    u0 = rng.standard_normal(N_U)
    out["dynamics"] = sys1.dynamics(0.0, x0)
    out["dynamics_u"] = sys1.dynamics(0.0, x0, u0)
    out["output"] = sys1.output(0.0, x0)
    out["output_u"] = sys1.output(0.0, x0, u0)
    out["err_dynamics_x"] = _err(lambda: sys1.dynamics(0.0, u0))
    out["err_output_u"] = _err(lambda: sys1.output(0.0, x0, x0))

    # --- useless states ------------------------------------------------------
    Au = A.copy()
    Bu = B.copy()
    Cu = C.copy()
    Au[1, :] = 0.0          # state 1: zero row in A and B
    Bu[1, :] = 0.0
    Au[:, 3] = 0.0          # state 3: zero column in A and C
    Cu[:, 3] = 0.0
    out["remove_useless"] = list(mod.remove_useless_states(Au, Bu, Cu))
    out["remove_useless_none"] = list(mod.remove_useless_states(A, B, C))
    return out
