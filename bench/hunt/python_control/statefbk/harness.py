"""Harness for the python-control state feedback extract.

Sizes never coincide: 4 states, 2 inputs, 3 outputs, 1 integrator
(5 augmented states); 6 columns for the Sylvester right-hand side.
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_X, N_U, N_Y, N_I, N_S = 4, 2, 3, 1, 6


def _system(rng: np.random.Generator, n: int, m: int, p: int) -> tuple[np.ndarray, ...]:
    A = rng.standard_normal((n, n)) - 2.5 * np.eye(n)
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))
    return A, B, C


def _spd(rng: np.random.Generator, n: int) -> np.ndarray:
    M = rng.standard_normal((n, n))
    return M @ M.T + n * np.eye(n)


def _sorted_eigs(E: Any) -> np.ndarray:
    E = np.asarray(E)
    return E[np.lexsort((np.round(E.imag, 8), np.round(E.real, 8)))]


def _lqr(res: Any) -> list[np.ndarray]:
    K, S, E = res
    return [np.asarray(K), np.asarray(S), _sorted_eigs(E)]


def _are(res: Any) -> list[np.ndarray]:
    X, L, G = res
    return [np.asarray(X), _sorted_eigs(L), np.asarray(G)]


def _err(fn: Any) -> str:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return "no error"


def run(mod: Any) -> dict[str, object]:
    rng = np.random.default_rng(3410)
    out: dict[str, object] = {}

    A, B, C = _system(rng, N_X, N_U, N_Y)
    Ad = 0.2 * A + np.eye(N_X)
    Q = _spd(rng, N_X)
    R = _spd(rng, N_U)
    N = 0.1 * rng.standard_normal((N_X, N_U))
    Ci = C[:N_I]
    Qa = _spd(rng, N_X + N_I)
    Na = 0.1 * rng.standard_normal((N_X + N_I, N_U))

    # --- ctrb / obsv ---------------------------------------------------------
    out["ctrb"] = mod.ctrb(A, B)
    out["ctrb_t2"] = mod.ctrb(A, B, 2)
    out["ctrb_t_large"] = mod.ctrb(A, B, 9)
    out["ctrb_1d_B"] = mod.ctrb(A, B[:, 0])
    out["obsv"] = mod.obsv(A, C)
    out["obsv_t3"] = mod.obsv(A, C, 3)
    out["err_ctrb_rows"] = _err(lambda: mod.ctrb(A, C))
    out["err_obsv_cols"] = _err(lambda: mod.obsv(A, B))

    # --- Ackermann -----------------------------------------------------------
    poles = [-1.0, -2.0, -3.0 + 1.0j, -3.0 - 1.0j]
    out["acker"] = mod.place_acker(A, B[:, :1], poles)
    out["acker_1d_B"] = mod.place_acker(A, B[:, 1], [-0.5, -1.5, -2.5, -3.5])
    out["err_acker_unreachable"] = _err(
        lambda: mod.place_acker(np.diag([1.0, 2.0, 3.0, 4.0]), np.array([[1.0], [0.0], [1.0], [1.0]]), poles))

    # --- Lyapunov / Sylvester ------------------------------------------------
    out["lyap"] = mod.lyap(A, Q)
    As = rng.standard_normal((N_S, N_S)) - 3.0 * np.eye(N_S)
    Cs = rng.standard_normal((N_X, N_S))
    out["sylvester"] = mod.lyap(A, As, Cs)
    out["dlyap"] = mod.dlyap(0.3 * A, Q)
    out["err_lyap_Q"] = _err(lambda: mod.lyap(A, R))
    out["err_lyap_Q_asym"] = _err(lambda: mod.lyap(A, A))
    out["err_sylvester_C"] = _err(lambda: mod.lyap(A, As, Cs.T))

    # --- Riccati -------------------------------------------------------------
    out["care"] = _are(mod.care(A, B, Q, R))
    out["care_default_R"] = _are(mod.care(A, B, Q))
    out["care_S"] = _are(mod.care(A, B, Q, R, N))
    out["dare"] = _are(mod.dare(Ad, B, Q, R))
    out["dare_S"] = _are(mod.dare(Ad, B, Q, R, N))
    out["err_care_B"] = _err(lambda: mod.care(A, C, Q, R))
    out["err_care_R"] = _err(lambda: mod.care(A, B, Q, Q))
    out["err_dare_S"] = _err(lambda: mod.dare(Ad, B, Q, R, N.T))

    # --- LQR -----------------------------------------------------------------
    out["lqr"] = _lqr(mod.lqr(A, B, Q, R))
    out["lqr_N"] = _lqr(mod.lqr(A, B, Q, R, N))
    out["lqr_integral"] = _lqr(mod.lqr(A, B, Qa, R, integral_action=Ci))
    out["lqr_integral_N"] = _lqr(mod.lqr(A, B, Qa, R, Na, integral_action=Ci))
    out["dlqr"] = _lqr(mod.dlqr(Ad, B, Q, R))
    out["dlqr_N"] = _lqr(mod.dlqr(Ad, B, Q, R, N))
    out["dlqr_integral"] = _lqr(mod.dlqr(Ad, B, Qa, R, integral_action=Ci))
    out["err_lqr_Q"] = _err(lambda: mod.lqr(A, B, Qa, R))
    out["err_lqr_integral_cols"] = _err(lambda: mod.lqr(A, B, Qa, R, integral_action=Ci[:, :3]))
    out["err_dlqr_R"] = _err(lambda: mod.dlqr(Ad, B, Q, Q))

    # --- state feedback controller ------------------------------------------
    K = rng.standard_normal((N_U, N_X + N_I))
    Kp = K[:, :N_X]
    Kf = rng.standard_normal((N_U, N_U))
    inputs = rng.standard_normal(2 * N_X + N_U)
    z = rng.standard_normal(N_I)
    out["control_update"] = mod.control_update(Ci, inputs, N_X)
    out["control_output"] = mod.control_output(K, z, inputs, N_X, N_U)
    out["control_output_no_integral"] = mod.control_output(Kp, np.zeros(0), inputs, N_X, N_U)
    out["linear_trajgen"] = list(mod.linear_controller(K, Ci, N_X, N_U))
    out["linear_trajgen_discrete"] = list(mod.linear_controller(K, Ci, N_X, N_U, continuous=False))
    out["linear_trajgen_no_integral"] = list(mod.linear_controller(Kp, None, N_X, N_U))
    out["linear_refgain"] = list(mod.linear_controller(K, Ci, N_X, N_U, "refgain", Kf))
    out["linear_refgain_no_integral"] = list(mod.linear_controller(Kp, None, N_X, N_U, "refgain", Kf))
    out["err_gain_shape"] = _err(lambda: mod.linear_controller(Kp, Ci, N_X, N_U))
    out["err_refgain_Kf"] = _err(lambda: mod.linear_controller(K, Ci, N_X, N_U, "refgain", Kf[:1]))
    return out
