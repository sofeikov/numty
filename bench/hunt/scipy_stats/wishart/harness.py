"""Harness for the wishart / invwishart extract: ``run(mod) -> dict``.

Sizes never coincide: 3 x 3 matrices, 5 quantiles on the last axis, 4
draws, and a two-axis size of (2, 6) for the Bartlett factors (outside the
typed API, which names one sample axis; it runs the ``shape[::-1]`` code).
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
    rng = np.random.default_rng(20240704)
    d, n_pts, draws = 3, 5, 4
    scale = _spd(rng, d)
    diag = rng.uniform(0.5, 2.0, d)
    x = np.stack([_spd(rng, d) for _ in range(n_pts)], axis=-1)
    df = 6.5
    RS = np.random.RandomState
    out: dict[str, object] = {}

    # helpers
    out["squeeze_3d"] = mod._squeeze_output(x)
    out["squeeze_one"] = mod._squeeze_output(np.array([[[1.5]]]))
    out["multigammaln"] = mod._multigammaln(4.25, d)
    out["psi"] = mod._psi(np.array([0.3, 1.0, 2.5, 7.0, 40.0]))
    out["cholesky_logdet"] = mod._cholesky_logdet(scale)
    out["process_size_int"] = mod._process_size(draws)
    out["process_size_tuple"] = mod._process_size((2, 6))
    out["process_size_bad"] = _try(lambda: mod._process_size(((1, 2), (3, 4))))

    # parameters and quantiles
    out["params_full"] = mod.w_process_parameters(df, scale)
    out["params_diag"] = mod.w_process_parameters(df, diag)
    out["params_scalar"] = mod.w_process_parameters(2.5, 2.0)
    out["params_defaults"] = mod.w_process_parameters(None, None)
    out["params_df_none"] = mod.w_process_parameters(None, scale)
    out["params_bad_df"] = _try(lambda: mod.w_process_parameters(1.5, scale))
    out["params_nonsquare"] = _try(lambda: mod.w_process_parameters(df, x[:, :2, 0]))
    out["params_3d"] = _try(lambda: mod.w_process_parameters(df, x))
    out["quantiles_3d"] = mod.w_process_quantiles(x, d)
    out["quantiles_2d"] = mod.w_process_quantiles(x[:, :, 0], d)
    out["quantiles_1d"] = mod.w_process_quantiles(diag, d)
    out["quantiles_0d"] = mod.w_process_quantiles(2.0, d)
    out["quantiles_1d_dim1"] = mod.w_process_quantiles(diag, 1)
    out["quantiles_bad"] = _try(lambda: mod.w_process_quantiles(x[:, :2, :], d))
    out["quantiles_points_first"] = _try(lambda: mod.w_process_quantiles(np.moveaxis(x, -1, 0), d))

    for p in ("w", "iw"):
        logpdf = getattr(mod, f"{p}_logpdf")
        out[f"{p}_logpdf"] = logpdf(x, df, scale)
        out[f"{p}_logpdf_one"] = logpdf(x[:, :, 1], df, scale)
        out[f"{p}_logpdf_diag"] = logpdf(x, df, diag)
        out[f"{p}_logpdf_diag_x"] = logpdf(diag, df, scale)
        out[f"{p}_logpdf_1x1"] = logpdf(np.array([[[0.5, 1.5, 2.5, 3.5, 0.2]]]), 2.5, 2.0)
        out[f"{p}_logpdf_bad"] = _try(lambda: logpdf(np.moveaxis(x, -1, 0), df, scale))
        for stat in ("mean", "mode", "var"):
            f = getattr(mod, f"{p}_{stat}")
            out[f"{p}_{stat}"] = f(df, scale)
            out[f"{p}_{stat}_low_df"] = f(3.5, scale)
            out[f"{p}_{stat}_1x1"] = f(7.5, 2.0)
        rvs = getattr(mod, f"{p}_rvs")
        out[f"{p}_rvs"] = rvs(df, scale, draws, RS(3))
        out[f"{p}_rvs_tuple"] = rvs(df, scale, (draws,), RS(4))
        out[f"{p}_rvs_two_axes"] = rvs(df, scale, (2, 6), RS(5))
        out[f"{p}_rvs_one"] = rvs(df, diag, 1, RS(6))
        out[f"{p}_rvs_1x1"] = rvs(2.5, 2.0, draws, RS(7))
        out[f"{p}_entropy"] = getattr(mod, f"{p}_entropy")(df, scale)
        out[f"{p}_entropy_1x1"] = getattr(mod, f"{p}_entropy")(2.5, 2.0)
    out["w_standard_rvs"] = mod.w_standard_rvs(draws, (draws,), d, df, RS(8))
    out["w_standard_rvs_two_axes"] = mod.w_standard_rvs(12, (2, 6), d, df, RS(9))
    out["iw_inv_standard_rvs"] = mod.iw_inv_standard_rvs(draws, (draws,), d, df, RS(10))
    out["iw_inv_standard_rvs_two_axes"] = mod.iw_inv_standard_rvs(12, (2, 6), d, df, RS(11))
    C = np.linalg.cholesky(scale)
    out["w_rvs_core"] = mod.w_rvs_core(draws, (draws,), d, df, C, RS(12))
    out["iw_rvs_core"] = mod.iw_rvs_core(draws, (draws,), d, df, C, RS(13))
    return out
