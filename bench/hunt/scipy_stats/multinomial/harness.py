"""Harness for the multinomial / dirichlet_multinomial / dirichlet extract: ``run(mod) -> dict``.

Sizes never coincide: 4 categories, a batch of 3 (and a 2 x 3 batch), 5
Dirichlet points on the last axis, 6 draws.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np


def _try(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except (ValueError, IndexError, np.linalg.LinAlgError) as e:
        return f"raises {type(e).__name__}"


def run(mod: Any) -> dict[str, object]:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20240705)
    k, b, n_pts, draws = 4, 3, 5, 6
    RS = np.random.RandomState
    out: dict[str, object] = {}

    p1 = rng.dirichlet(np.ones(k))
    pb = rng.dirichlet(np.ones(k), size=b)
    pbb = rng.dirichlet(np.ones(k), size=(2, b))
    nb = np.array([7, 5, 9])
    nbb = np.array([[7, 5, 9], [4, 6, 8]])
    x1 = RS(1).multinomial(7, p1)
    xb = np.stack([RS(2 + i).multinomial(nb[i], pb[i]) for i in range(b)])
    xbb = np.stack([[RS(9 + 3 * i + j).multinomial(nbb[i, j], pbb[i, j]) for j in range(b)] for i in range(2)])
    xb_bad = xb.copy()
    xb_bad[1, 0] += 1
    pb_bad = pb.copy()
    pb_bad[2] = [0.5, 0.6, -0.1, 0.0]

    # helpers
    grid = np.array([[0.5, 1.0, 2.5], [7.0, 11.5, 40.0]])
    out["gammaln"] = mod._gammaln(grid)
    out["gammaln_int"] = mod._gammaln(np.array([1, 2, 5, 9]))
    out["xlogy"] = mod._xlogy(np.array([[0, 1, 2], [3, 0, 5]]), np.array([[0.0, 0.5, 2.0], [1.5, 0.0, 0.25]]))
    out["entr"] = mod._entr(np.array([[0.0, 0.25, 1.0], [0.5, -0.1, 2.0]]))
    out["psi"] = mod._psi(grid)
    out["binom_pmf"] = mod._binom_pmf(
        np.array([[0, 1, 5], [9, 3, 6]]), np.array([[5, 5, 5], [8, 8, 6]]), np.array([[0.2, 0.2, 0.2], [0.7, 0.0, 1.0]])
    )
    out["squeeze"] = (mod._squeeze_output(grid), mod._squeeze_output(np.array([[2.5]])), mod._squeeze_output(grid[:1]))
    out["checkresult"] = mod._checkresult(np.array([1.0, 2.0, 3.0]), np.array([False, True, False]), -np.inf)
    out["checkresult_0d"] = (
        mod._checkresult(np.asarray(1.5), np.asarray(True), np.nan),
        mod._checkresult(np.asarray(1.5), np.asarray(False), np.nan),
    )

    # dirichlet: the event size is the first axis, the points are on the last
    alpha = np.array([0.8, 2.0, 3.5, 1.2])
    xd = rng.dirichlet(alpha, size=n_pts).T
    out["dir_check_params_bad"] = _try(lambda: mod._dirichlet_check_parameters(np.array([1.0, -1.0, 2.0])))
    out["dir_check_input_full"] = mod._dirichlet_check_input(alpha, xd)
    out["dir_check_input_short"] = mod._dirichlet_check_input(alpha, xd[:-1])
    out["dir_check_input_1d"] = mod._dirichlet_check_input(alpha, xd[:, 0])
    out["dir_check_input_1d_short"] = mod._dirichlet_check_input(alpha, xd[:-1, 0])
    out["dir_check_input_points_first"] = _try(lambda: mod._dirichlet_check_input(alpha, xd.T))
    out["dir_check_input_off_simplex"] = _try(lambda: mod._dirichlet_check_input(alpha, xd * 0.9))
    xz = xd.copy()
    xz[0, 1], xz[1, 1] = 0.0, xd[0, 1] + xd[1, 1]
    out["dir_check_input_zero"] = _try(lambda: mod._dirichlet_check_input(alpha, xz))
    out["dir_lnB"] = mod._lnB(alpha)
    out["dir_logpdf_core"] = mod.dir_logpdf_core(xd, alpha)
    out["dir_logpdf"] = mod.dir_logpdf(xd, alpha)
    out["dir_logpdf_short"] = mod.dir_logpdf(xd[:-1], alpha)
    out["dir_logpdf_one"] = mod.dir_logpdf(xd[:, 2], alpha)
    out["dir_logpdf_one_short"] = mod.dir_logpdf(xd[:-1, 2], alpha)
    out["dir_stats"] = (mod.dir_mean(alpha), mod.dir_var(alpha), mod.dir_cov(alpha), mod.dir_entropy(alpha))
    out["dir_rvs"] = mod.dir_rvs(alpha, draws, RS(20))

    # multinomial: the event size is the last axis
    out["mnom_params"] = mod.mnom_process_parameters(nb, pb)
    out["mnom_params_bad"] = mod.mnom_process_parameters(np.array([7, -1, 9]), pb_bad)
    out["mnom_params_two_axes"] = mod.mnom_process_parameters(nbb, pbb)
    out["mnom_quantiles"] = mod.mnom_process_quantiles(xb, nb, pb)
    out["mnom_quantiles_bad"] = mod.mnom_process_quantiles(xb_bad, nb, pb)
    out["mnom_quantiles_size"] = _try(lambda: mod.mnom_process_quantiles(xb[:, :3], nb, pb))
    for name, f in (("logpmf", mod.mnom_logpmf),):
        out[f"mnom_{name}"] = f(xb, nb, pb)
        out[f"mnom_{name}_one"] = f(x1, np.asarray(7), p1)
        out[f"mnom_{name}_two_axes"] = f(xbb, nbb, pbb)
        out[f"mnom_{name}_bad_x"] = f(xb_bad, nb, pb)
        out[f"mnom_{name}_bad_p"] = f(xb, nb, pb_bad)
        out[f"mnom_{name}_one_bad"] = f(x1 + 1, np.asarray(7), p1)
    for name in ("mean", "cov", "entropy"):
        f = getattr(mod, f"mnom_{name}")
        out[f"mnom_{name}"] = f(nb, pb)
        out[f"mnom_{name}_one"] = f(np.asarray(7), p1)
        out[f"mnom_{name}_two_axes"] = f(nbb, pbb)
        out[f"mnom_{name}_bad_p"] = f(nb, pb_bad)
    out["mnom_rvs"] = mod.mnom_rvs(7, p1, draws, RS(21))
    out["mnom_rvs_bad"] = _try(lambda: mod.mnom_rvs(7, pb_bad[2], draws, RS(22)))

    # dirichlet_multinomial: the event size is the last axis
    ab = rng.uniform(0.5, 3.0, (b, k))
    abb = rng.uniform(0.5, 3.0, (2, b, k))
    out["dm_check"] = mod._dm_check_parameters(ab, nb)[:3]
    out["dm_check_x"] = mod._dm_check_parameters(ab, nb, xb)
    out["dm_check_bad_alpha"] = _try(lambda: mod._dm_check_parameters(-ab, nb))
    out["dm_check_bad_n"] = _try(lambda: mod._dm_check_parameters(ab, -nb))
    out["dm_check_bad_x"] = _try(lambda: mod._dm_check_parameters(ab, nb, -xb))
    out["dm_logpmf"] = mod.dm_logpmf(xb, ab, nb)
    out["dm_logpmf_one"] = mod.dm_logpmf(x1, ab[0], np.asarray(7))
    out["dm_logpmf_two_axes"] = mod.dm_logpmf(xbb, abb, nbb)
    out["dm_logpmf_bad_x"] = mod.dm_logpmf(xb_bad, ab, nb)
    for name in ("mean", "var", "cov"):
        f = getattr(mod, f"dm_{name}")
        out[f"dm_{name}"] = f(ab, nb)
        out[f"dm_{name}_one"] = f(ab[0], np.asarray(7))
        out[f"dm_{name}_two_axes"] = f(abb, nbb)
    return out
