"""Harness for the multivariate_normal / multivariate_t / Covariance extract: ``run(mod) -> dict``.

Sizes never coincide: 4 components, 6 quantiles, 5 draws, 2 kept
variables in the marginals; the singular covariance has rank 3.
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
    rng = np.random.default_rng(20240703)
    d, n_pts, draws = 4, 6, 5
    mean = rng.standard_normal(d)
    cov = _spd(rng, d)
    diag = rng.uniform(0.5, 2.0, d)
    x = rng.standard_normal((n_pts, d))
    low = rng.standard_normal((d, 3))
    sing = low @ low.T
    xs = np.vstack([(low @ rng.standard_normal((3, n_pts - 1))).T, rng.standard_normal((1, d))])
    keep = np.array([2, -4])
    RS = np.random.RandomState
    out: dict[str, object] = {}

    # helpers
    out["squeeze_2d"] = mod._squeeze_output(x)
    out["squeeze_row"] = mod._squeeze_output(x[:1])
    out["squeeze_col"] = mod._squeeze_output(x[:, :1])
    out["squeeze_one"] = mod._squeeze_output(np.array([1.5]))
    out["pinv_1d"] = mod._pinv_1d(np.array([2.0, 1e-9, -4.0, 0.5]), 1e-6)
    out["marginal_dims"] = mod._validate_marginal_input(np.array([0, -1, 2]), d)
    out["marginal_dims_dup"] = _try(lambda: mod._validate_marginal_input(np.array([1, -3]), d))
    out["marginal_dims_oob"] = _try(lambda: mod._validate_marginal_input(np.array([1, 4]), d))
    out["marginal_dims_empty"] = _try(lambda: mod._validate_marginal_input(np.zeros(0, dtype=np.int64), d))

    # PSD
    psd = mod.PSD(cov)
    out["psd"] = (psd.pinv, psd.U @ psd.U.T, psd.rank, psd.log_pdet, psd.V.shape)
    psd_s = mod.PSD(sing)
    out["psd_sing"] = (psd_s.pinv, psd_s.rank, psd_s.log_pdet, psd_s.V.shape, psd_s._support_mask(xs))

    # Covariance classes
    w, v = np.linalg.eigh(cov)
    chol = np.linalg.cholesky(cov)
    diag0 = diag.copy()
    diag0[1] = 0.0
    w0 = w.copy()
    w0[0] = 0.0
    covs = {
        "psd": mod.CovViaPSD(mod.PSD(cov)),
        "precision": mod.CovViaPrecision(np.linalg.inv(cov)),
        "precision_cov": mod.CovViaPrecision(np.linalg.inv(cov), cov),
        "diagonal": mod.CovViaDiagonal(diag),
        "diagonal0": mod.CovViaDiagonal(diag0),
        "cholesky": mod.CovViaCholesky(chol),
        "eigen": mod.CovViaEigendecomposition((w, v)),
        "eigen0": mod.CovViaEigendecomposition((w0, v)),
    }
    for name, c in covs.items():
        out[f"cov_{name}_whiten"] = np.sum(np.square(c.whiten(x)), axis=-1)
        out[f"cov_{name}_whiten_1d"] = np.sum(np.square(c.whiten(x[0])))
        out[f"cov_{name}_scalars"] = (c.log_pdet, c.rank, c.shape, c.covariance)
        if name != "psd":
            col = c.colorize(x)
            out[f"cov_{name}_colorize"] = col.T @ col
            out[f"cov_{name}_colorize_1d"] = c.colorize(x[0]).shape
    out["cov_diagonal0_support"] = covs["diagonal0"]._support_mask(x * (diag0 > 0))
    out["cov_diagonal0_support_out"] = covs["diagonal0"]._support_mask(x)
    out["cov_eigen0_support"] = covs["eigen0"]._support_mask(x)
    out["cov_precision_mismatch"] = _try(lambda: mod.CovViaPrecision(np.linalg.inv(cov), cov[:3, :3]))

    # multivariate_normal
    def params(*a: Any) -> Any:
        dd, m, c = mod.mvn_process_parameters(*a)
        return dd, m, c.covariance, c.rank, c.log_pdet

    out["mvn_params_full"] = params(mean, cov)
    out["mvn_params_diag"] = params(mean, diag)
    out["mvn_params_scalar"] = params(mean, 2.5)
    out["mvn_params_nomean"] = params(None, cov)
    out["mvn_params_default"] = params(None, 1.0)
    out["mvn_params_nomean_diag"] = _try(lambda: params(None, diag))
    out["mvn_params_covobj"] = params(mean, covs["cholesky"])
    out["mvn_params_covobj_nomean"] = params(None, covs["diagonal"])
    out["mvn_params_bad_mean"] = _try(lambda: params(mean[:3], cov))
    out["mvn_params_bad_cov"] = _try(lambda: params(mean, x))
    out["mvn_params_covobj_bad"] = _try(lambda: params(mean[:3], covs["cholesky"]))
    out["mvn_params_singular"] = _try(lambda: params(mean, sing, False))
    out["mvn_quantiles_1d"] = mod.mvn_process_quantiles(x[0], d)
    out["mvn_quantiles_2d"] = mod.mvn_process_quantiles(x, d)
    out["mvn_quantiles_dim1"] = mod.mvn_process_quantiles(x[:, 0], 1)
    out["mvn_logpdf"] = mod.mvn_logpdf(x, mean, cov)
    out["mvn_logpdf_one"] = mod.mvn_logpdf(x[0], mean, cov)
    out["mvn_logpdf_diag"] = mod.mvn_logpdf(x, mean, diag)
    out["mvn_logpdf_scalar"] = mod.mvn_logpdf(x, mean, 2.5)
    out["mvn_logpdf_singular"] = mod.mvn_logpdf(xs, None, sing, True)
    for name in ("precision", "diagonal0", "cholesky", "eigen0"):
        out[f"mvn_logpdf_{name}"] = mod.mvn_logpdf(x, mean, covs[name])
    out["mvn_logpdf_bad"] = _try(lambda: mod.mvn_logpdf(x[:, :3], mean, cov))
    out["mvn_rvs"] = mod.mvn_rvs(mean, cov, draws, RS(3))
    out["mvn_rvs_one"] = mod.mvn_rvs(mean, cov, 1, RS(4))
    out["mvn_rvs_diag"] = mod.mvn_rvs(mean, diag, draws, RS(5))
    for name in ("precision", "diagonal", "cholesky", "eigen"):
        out[f"mvn_rvs_{name}"] = mod.mvn_rvs(mean, covs[name], draws, RS(6))
    out["mvn_entropy"] = (mod.mvn_entropy(mean, cov), mod.mvn_entropy(None, covs["eigen0"]))
    out["mvn_fit"] = mod.mvn_fit(x)
    out["mvn_fit_fix_mean"] = mod.mvn_fit(x, fix_mean=mean)
    out["mvn_fit_fix_cov"] = mod.mvn_fit(x, fix_cov=cov)
    out["mvn_fit_bad_mean"] = _try(lambda: mod.mvn_fit(x, fix_mean=mean[:3]))
    out["mvn_fit_bad_cov"] = _try(lambda: mod.mvn_fit(x, fix_cov=-cov))
    out["mvn_marginal"] = mod.mvn_marginal(keep, mean, cov)
    out["mvn_marginal_covobj"] = mod.mvn_marginal(keep, mean, covs["precision"])

    # multivariate_t
    out["mvt_params_full"] = mod.mvt_process_parameters(mean, cov, 3.5)
    out["mvt_params_diag"] = mod.mvt_process_parameters(mean, diag, None)
    out["mvt_params_noloc"] = mod.mvt_process_parameters(None, cov, 2.0)
    out["mvt_params_noshape"] = mod.mvt_process_parameters(mean, None, 2.0)
    out["mvt_params_default"] = mod.mvt_process_parameters(None, None, 2.0)
    out["mvt_params_bad_shape"] = _try(lambda: mod.mvt_process_parameters(mean, x, 2.0))
    out["mvt_params_bad_df"] = _try(lambda: mod.mvt_process_parameters(mean, cov, 0.0))
    out["mvt_logpdf"] = mod.mvt_logpdf(x, mean, cov, 3.5)
    out["mvt_logpdf_one"] = mod.mvt_logpdf(x[0], mean, cov, 3.5)
    out["mvt_logpdf_diag"] = mod.mvt_logpdf(x, mean, diag, 1.0)
    out["mvt_logpdf_inf"] = mod.mvt_logpdf(x, mean, cov, np.inf)
    out["mvt_logpdf_singular"] = mod.mvt_logpdf(xs, mean, sing, 3.5)
    out["mvt_rvs"] = mod.mvt_rvs(mean, cov, 3.5, draws, RS(7))
    out["mvt_rvs_one"] = mod.mvt_rvs(mean, cov, 3.5, 1, RS(8))
    out["mvt_rvs_inf"] = mod.mvt_rvs(mean, diag, np.inf, draws, RS(9))
    out["mvt_marginal"] = mod.mvt_marginal(keep, mean, cov, 3.5)
    return out
