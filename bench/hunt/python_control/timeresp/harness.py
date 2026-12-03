"""Harness for the python-control time response extract.

Sizes never coincide: 4 states, 2 inputs, 3 outputs, 11 time samples
(21 for the decimated discrete-time run).
"""

from __future__ import annotations

from typing import Any

import numpy as np

N_X, N_U, N_Y, N_T = 4, 2, 3, 11


def _system(rng: np.random.Generator, n: int, m: int, p: int) -> tuple[np.ndarray, ...]:
    A = rng.standard_normal((n, n)) - 2.5 * np.eye(n)
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))
    D = rng.standard_normal((p, m))
    return A, B, C, D


def _resp(r: Any) -> list[Any]:
    """Raw and processed arrays of a response."""
    out = [np.asarray(r.time), np.asarray(r.outputs)]
    for v in (r.states, r.inputs, r.y, r.x, r.u):
        # upstream's impulse_response stores its inputs in an object array
        out.append("none" if v is None else np.asarray(v).astype(float))
    return out


def _err(fn: Any) -> str:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return "no error"


def run(mod: Any) -> dict[str, object]:
    rng = np.random.default_rng(34100)
    out: dict[str, object] = {}

    A, B, C, D = _system(rng, N_X, N_U, N_Y)
    sys = mod.StateSpace(A, B, C, D)
    Ad = 0.2 * A + np.eye(N_X)
    dsys = mod.StateSpace(Ad, B, C, D, 0.1)
    dsys_true = mod.StateSpace(Ad, B, C, D, True)
    siso = mod.StateSpace(A, B[:, :1], C[:1], D[:1, :1])
    dsiso = mod.StateSpace(Ad, B[:, :1], C[:1], D[:1, :1], 0.1)
    simo = mod.StateSpace(A, B[:, :1], C, D[:, :1])
    miso = mod.StateSpace(A, B, C[:1], D[:1])

    T = np.linspace(0.0, 1.0, N_T)
    U = rng.standard_normal((N_U, N_T))
    u1 = rng.standard_normal(N_T)
    x0 = rng.standard_normal(N_X)

    # --- forced_response, continuous ----------------------------------------
    out["forced"] = _resp(mod.forced_response(sys, T, U, x0))
    out["forced_zero_input"] = _resp(mod.forced_response(sys, T, 0.0, x0))
    out["forced_no_x0"] = _resp(mod.forced_response(sys, T, U))
    out["forced_T_row"] = _resp(mod.forced_response(sys, T[np.newaxis, :], U, x0))
    out["forced_x0_column"] = _resp(mod.forced_response(sys, T, U, x0[:, np.newaxis]))
    out["forced_transpose"] = _resp(mod.forced_response(sys, T, U.T, x0, transpose=True))
    out["forced_squeeze"] = _resp(mod.forced_response(sys, T, U, x0, squeeze=True))
    out["forced_siso"] = _resp(mod.forced_response(siso, T, u1, x0))
    out["forced_siso_row_input"] = _resp(mod.forced_response(siso, T, u1[np.newaxis, :], x0))
    out["forced_siso_nosqueeze"] = _resp(mod.forced_response(siso, T, u1, x0, squeeze=False))
    out["forced_siso_transpose"] = _resp(mod.forced_response(siso, T, u1, x0, transpose=True))
    out["forced_simo"] = _resp(mod.forced_response(simo, T, u1, x0))
    out["forced_simo_squeeze"] = _resp(mod.forced_response(simo, T, u1, x0, squeeze=True))
    out["forced_miso"] = _resp(mod.forced_response(miso, T, U, x0))
    out["forced_miso_squeeze"] = _resp(mod.forced_response(miso, T, U, x0, squeeze=True))
    out["forced_scalar_input"] = _resp(mod.forced_response(sys, T, 0.5, x0))
    out["err_forced_no_T"] = _err(lambda: mod.forced_response(sys, None, U, x0))
    out["err_forced_U_shape"] = _err(lambda: mod.forced_response(sys, T, U.T, x0))
    out["err_forced_U_1d"] = _err(lambda: mod.forced_response(sys, T, u1, x0))
    out["err_forced_x0"] = _err(lambda: mod.forced_response(sys, T, U, x0[:3]))
    out["err_forced_T_spacing"] = _err(lambda: mod.forced_response(sys, T**2, U, x0))
    out["err_forced_dtype"] = _err(lambda: mod.forced_response(sys, T, np.array([["a"] * N_T] * N_U), x0))

    # --- forced_response, discrete -------------------------------------------
    Td = 0.1 * np.arange(N_T)
    out["dforced"] = _resp(mod.forced_response(dsys, Td, U, x0))
    out["dforced_no_T"] = _resp(mod.forced_response(dsys, None, U, x0))
    out["dforced_dt_true"] = _resp(mod.forced_response(dsys_true, None, U, x0))
    out["dforced_offset_T"] = _resp(mod.forced_response(dsys, Td + 0.3, U, x0))
    out["dforced_decimated"] = _resp(mod.forced_response(dsys, 0.2 * np.arange(N_T), U, x0))
    out["dforced_siso"] = _resp(mod.forced_response(dsiso, Td, u1, x0))
    out["dforced_siso_no_T"] = _resp(mod.forced_response(dsiso, None, u1, x0))
    out["dforced_scalar_input"] = _resp(mod.forced_response(dsys, Td, 0.5, x0))
    out["err_dforced_no_T_no_U"] = _err(lambda: mod.forced_response(dsys, None, 0.0, x0))
    out["err_dforced_small_step"] = _err(lambda: mod.forced_response(dsys, 0.05 * np.arange(N_T), U, x0))
    out["err_dforced_not_multiple"] = _err(lambda: mod.forced_response(dsys, 0.15 * np.arange(N_T), U, x0))

    # --- step response -------------------------------------------------------
    out["step"] = _resp(mod.step_response(sys, T))
    out["step_x0"] = _resp(mod.step_response(sys, T, x0))
    out["step_input"] = _resp(mod.step_response(sys, T, input=1))
    out["step_output"] = _resp(mod.step_response(sys, T, output=2))
    out["step_input_output"] = _resp(mod.step_response(sys, T, input=1, output=2))
    out["step_squeeze"] = _resp(mod.step_response(sys, T, squeeze=True))
    out["step_transpose"] = _resp(mod.step_response(sys, T, transpose=True))
    out["step_siso"] = _resp(mod.step_response(siso, T))
    out["step_siso_nosqueeze"] = _resp(mod.step_response(siso, T, squeeze=False))
    out["step_simo"] = _resp(mod.step_response(simo, T))
    out["step_simo_squeeze"] = _resp(mod.step_response(simo, T, squeeze=True))
    out["step_miso"] = _resp(mod.step_response(miso, T))
    out["step_discrete"] = _resp(mod.step_response(dsys, Td))

    # --- initial response ----------------------------------------------------
    out["initial"] = _resp(mod.initial_response(sys, T, x0))
    out["initial_output"] = _resp(mod.initial_response(sys, T, x0, output=1))
    out["initial_siso"] = _resp(mod.initial_response(siso, T, x0))
    out["initial_squeeze"] = _resp(mod.initial_response(sys, T, x0, squeeze=True))
    out["initial_discrete"] = _resp(mod.initial_response(dsys, Td, x0))

    # --- impulse response ----------------------------------------------------
    out["impulse"] = _resp(mod.impulse_response(sys, T))
    out["impulse_input"] = _resp(mod.impulse_response(sys, T, input=0))
    out["impulse_input_output"] = _resp(mod.impulse_response(sys, T, input=1, output=0))
    out["impulse_siso"] = _resp(mod.impulse_response(siso, T))
    out["impulse_transpose"] = _resp(mod.impulse_response(sys, T, transpose=True))
    out["impulse_discrete"] = _resp(mod.impulse_response(dsys, Td))
    out["impulse_discrete_siso"] = _resp(mod.impulse_response(dsiso, Td))
    return out
