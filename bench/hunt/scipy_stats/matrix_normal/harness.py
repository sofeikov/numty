"""Harness for the matrix_normal / matrix_t extract: ``run(mod) -> dict``.

Sizes never coincide: 3 rows, 5 columns, a batch of 4 quantiles (and a
4 x 2 batch for matrix_t), 6 draws. The second parameter set is 5 x 2, so
both branches of ``mt_rvs`` (rows <= columns and rows > columns) run.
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


def _spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def run(mod: Any) -> dict[str, object]:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20240702)
    m, n, b, b2, draws = 3, 5, 4, 2, 6
    mean = rng.standard_normal((m, n))
    rowcov = _spd(rng, m)
    colcov = _spd(rng, n)
    rowdiag = rng.uniform(0.5, 2.0, m)
    coldiag = rng.uniform(0.5, 2.0, n)
    X = rng.standard_normal((b, m, n))
    X4 = rng.standard_normal((b, b2, m, n))
    mean_t = rng.standard_normal((n, 2))
    row_t = _spd(rng, n)
    col_t = _spd(rng, 2)
    out: dict[str, object] = {}

    # helpers
    out["squeeze_vec"] = mod._squeeze_output(np.array([1.0, 2.0, 3.0]))
    out["squeeze_one"] = mod._squeeze_output(np.array([1.5]))
    s = np.linalg.eigvalsh(rowcov)
    out["eps"] = mod._eigvalsh_to_eps(s)
    out["eps_rcond"] = mod._eigvalsh_to_eps(s, rcond=1e-3)
    out["pinv_1d"] = mod._pinv_1d(np.array([2.0, 1e-9, -4.0, 0.5]), 1e-6)
    out["multigammaln"] = mod._multigammaln(4.25, 3)

    # PSD: full rank and singular
    psd = mod.PSD(rowcov)
    out["psd_pinv"] = psd.pinv
    out["psd_UUt"] = psd.U @ psd.U.T
    out["psd_scalars"] = (psd.rank, psd.log_pdet, psd.eps, psd.V.shape)
    half = rng.standard_normal((n, 2))
    sing = mod.PSD(half @ half.T)
    out["psd_sing"] = (sing.rank, sing.log_pdet, sing.V.shape, sing.pinv)
    pts = np.vstack([(half @ rng.standard_normal((2, b))).T, rng.standard_normal((1, n))])
    out["psd_support"] = sing._support_mask(pts)
    out["psd_not_pd"] = _try(lambda: mod.PSD(half @ half.T, allow_singular=False))
    out["psd_negative"] = _try(lambda: mod.PSD(-rowcov))

    # matrix_normal
    out["mn_params_full"] = mod.mn_process_parameters(mean, rowcov, colcov)
    out["mn_params_diag"] = mod.mn_process_parameters(mean, rowdiag, coldiag)
    out["mn_params_scalar"] = mod.mn_process_parameters(mean, 2.0, 0.5)
    out["mn_params_nomean"] = mod.mn_process_parameters(None, rowcov, coldiag)
    out["mn_params_nomean_scalar"] = mod.mn_process_parameters(None, 2.0, colcov)
    out["mn_params_bad_rows"] = _try(lambda: mod.mn_process_parameters(mean, colcov, colcov))
    out["mn_params_bad_cols"] = _try(lambda: mod.mn_process_parameters(mean, rowcov, rowcov))
    out["mn_params_nonsquare"] = _try(lambda: mod.mn_process_parameters(mean, mean, colcov))
    out["mn_quantiles_2d"] = mod.mn_process_quantiles(X[0], (m, n))
    out["mn_quantiles_3d"] = mod.mn_process_quantiles(X, (m, n))
    out["mn_quantiles_bad"] = _try(lambda: mod.mn_process_quantiles(X.transpose(0, 2, 1), (m, n)))
    out["mn_logpdf"] = mod.mn_logpdf(X, mean, rowcov, colcov)
    out["mn_logpdf_one"] = mod.mn_logpdf(X[1], mean, rowcov, colcov)
    out["mn_logpdf_diag"] = mod.mn_logpdf(X, mean, rowdiag, coldiag)
    out["mn_logpdf_scalar"] = mod.mn_logpdf(X, mean, 2.0, 0.5)
    out["mn_logpdf_nomean"] = mod.mn_logpdf(X, None, rowcov, colcov)
    out["mn_logpdf_bad"] = _try(lambda: mod.mn_logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov))
    out["mn_rvs"] = mod.mn_rvs(mean, rowcov, colcov, draws, np.random.RandomState(7))
    out["mn_rvs_one"] = mod.mn_rvs(mean, rowcov, colcov, 1, np.random.RandomState(8))
    out["mn_rvs_diag"] = mod.mn_rvs(None, rowdiag, coldiag, draws, np.random.RandomState(9))
    out["mn_entropy"] = mod.mn_entropy(rowcov, colcov)

    # matrix_t
    out["mt_params_full"] = mod.mt_process_parameters(mean, rowcov, colcov, 4.5)
    out["mt_params_diag"] = mod.mt_process_parameters(None, rowdiag, coldiag, None)
    out["mt_params_scalar"] = mod.mt_process_parameters(mean, 2.0, 0.5, 3.0)
    out["mt_params_bad_df"] = _try(lambda: mod.mt_process_parameters(mean, rowcov, colcov, -1.0))
    out["mt_params_bad_cols"] = _try(lambda: mod.mt_process_parameters(mean, rowcov, rowcov, 2.0))
    out["mt_quantiles_2d"] = mod.mt_process_quantiles(X[0], (m, n))
    out["mt_quantiles_4d"] = mod.mt_process_quantiles(X4, (m, n))
    out["mt_logpdf"] = mod.mt_logpdf(X, mean, rowcov, colcov, 4.5)
    out["mt_logpdf_one"] = mod.mt_logpdf(X[2], mean, rowcov, colcov, 4.5)
    out["mt_logpdf_diag"] = mod.mt_logpdf(X, mean, rowdiag, coldiag, 2.0)
    out["mt_logpdf_nomean"] = mod.mt_logpdf(X, None, rowcov, coldiag, None)
    psd_r, psd_c = mod.PSD(rowcov), mod.PSD(colcov)
    out["mt_logpdf_core_4d"] = mod.mt_logpdf_core(
        (m, n), X4, mean, 4.5, psd_r.pinv, psd_c.pinv, psd_r.log_pdet, psd_c.log_pdet
    )
    out["mt_logpdf_bad"] = _try(lambda: mod.mt_logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov, 4.5))
    out["inv_standard_rvs"] = mod._inv_standard_rvs(draws, m, 7.5, np.random.RandomState(10))
    out["invwishart_rvs"] = mod._invwishart_rvs(7.5, rowcov, draws, np.random.RandomState(11))
    out["invwishart_rvs_1x1"] = mod._invwishart_rvs(3.5, np.array([[2.0]]), draws, np.random.RandomState(12))
    out["chol_invwishart"] = mod._cholesky_invwishart_rvs(4.5, colcov, draws, np.random.RandomState(13))
    out["mt_rvs_wide"] = mod.mt_rvs(mean, rowcov, colcov, 4.5, draws, np.random.RandomState(14))
    out["mt_rvs_tall"] = mod.mt_rvs(mean_t, row_t, col_t, 3.0, draws, np.random.RandomState(15))
    out["mt_rvs_one"] = mod.mt_rvs(mean, rowcov, colcov, 4.5, 1, np.random.RandomState(16))
    out["mt_rvs_diag"] = mod.mt_rvs(None, rowdiag, coldiag, None, draws, np.random.RandomState(17))
    return out
