"""Runtime harness for the Gaussian emission extract.

Sizes never coincide: n_samples=37 (two sequences of 21 and 16),
n_components=4, n_features=3. A second model uses n_components=2,
n_features=5.
"""

from __future__ import annotations

import warnings

import numpy as np

TYPES = ("spherical", "diag", "tied", "full")


def _spd(rng: np.random.Generator, nf: int) -> np.ndarray:
    a = rng.normal(size=(nf, nf))
    return a @ a.T + nf * np.eye(nf)


def _covars(rng: np.random.Generator, ct: str, nc: int, nf: int) -> np.ndarray:
    if ct == "spherical":
        return rng.uniform(0.5, 2.0, size=nc)
    if ct == "diag":
        return rng.uniform(0.5, 2.0, size=(nc, nf))
    if ct == "tied":
        return _spd(rng, nf)
    return np.stack([_spd(rng, nf) for _ in range(nc)])


def _posteriors(rng: np.random.Generator, ns: int, nc: int) -> np.ndarray:
    return rng.dirichlet(np.ones(nc), size=ns)


def _errors(fn, *args) -> str:
    try:
        fn(*args)
    except (ValueError, KeyError) as e:
        return type(e).__name__ + ": " + str(e)
    return "ok"


def _densities(mod, rng, ns: int, nc: int, nf: int) -> dict:
    X = rng.normal(size=(ns, nf))
    means = rng.normal(size=(nc, nf))
    out = {}
    for ct in TYPES:
        cv = _covars(rng, ct, nc, nf)
        out[f"lmvnd_{ct}"] = mod.log_multivariate_normal_density(X, means, cv, ct)
    sph = rng.uniform(0.5, 2.0, size=nc)
    out["spherical_1d"] = mod._log_multivariate_normal_density_spherical(X, means, sph)
    out["spherical_col"] = mod._log_multivariate_normal_density_spherical(X, means, sph[:, None])
    out["spherical_2d"] = mod._log_multivariate_normal_density_spherical(X, means, np.tile(sph[:, None], (1, nf)))
    out["diag_default"] = mod.log_multivariate_normal_density(X, means, rng.uniform(0.5, 2.0, size=(nc, nf)))
    out["diag_zero_var"] = mod._log_multivariate_normal_density_diag(
        X, means, np.where(np.arange(nf) == 1, 0.0, 1.5) * np.ones((nc, nf))
    )
    out["tied"] = mod._log_multivariate_normal_density_tied(X, means, _spd(rng, nf))
    # A rank-deficient matrix: Cholesky fails, the min_covar retry runs.
    v = rng.normal(size=(nf, 1))
    singular = np.stack([_spd(rng, nf) for _ in range(nc)])
    singular[1] = v @ v.T
    out["full_retry"] = mod._log_multivariate_normal_density_full(X, means, singular, 1e-3)
    out["full_not_pd"] = _errors(mod._log_multivariate_normal_density_full, X, means, -singular)
    return out


def _utils(mod, rng, ns: int, nc: int, nf: int) -> dict:
    X = rng.normal(size=(ns, nf))
    out = {}
    full = np.stack([_spd(rng, nf) for _ in range(nc)])
    out["logdet"] = mod.logdet(full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flipped = full.copy()
        flipped[2, 0] *= -1
        out["logdet_negative"] = mod.logdet(flipped)
    lengths = np.array([21, ns - 21])
    out["split"] = [np.asarray(p) for p in mod.split_X_lengths(X, lengths)]
    out["split_none"] = [np.asarray(p) for p in mod.split_X_lengths(X, None)]
    out["split_bad"] = _errors(mod.split_X_lengths, X, np.array([21, 3]))
    template = _spd(rng, nf)
    for ct in TYPES:
        cv = _covars(rng, ct, nc, nf)
        out[f"validate_{ct}"] = _errors(mod._validate_covars, cv, ct, nc)
        out[f"validate_{ct}_negative"] = _errors(mod._validate_covars, -cv, ct, nc)
        out[f"distribute_{ct}"] = mod.distribute_covar_matrix_to_match_covariance_type(template, ct, nc)
        out[f"fill_{ct}"] = mod.fill_covars(cv, ct, nc, nf)
        out[f"init_covars_{ct}"] = mod.init_covars(X, ct, nc)
    out["validate_spherical_len"] = _errors(mod._validate_covars, np.ones(nc + 1), "spherical", nc)
    out["validate_tied_rect"] = _errors(mod._validate_covars, np.ones((nc, nf)), "tied", nc)
    out["validate_diag_rank"] = _errors(mod._validate_covars, np.ones(nc), "diag", nc)
    out["validate_full_rank"] = _errors(mod._validate_covars, np.ones((nc, nf)), "full", nc)
    out["validate_full_rect"] = _errors(mod._validate_covars, np.ones((nc, nf, nf + 1)), "full", nc)
    out["validate_full_asym"] = _errors(mod._validate_covars, full + np.triu(np.ones((nf, nf)), 1), "full", nc)
    out["validate_bad_type"] = _errors(mod._validate_covars, full, "bogus", nc)
    out["distribute_bad_type"] = _errors(mod.distribute_covar_matrix_to_match_covariance_type, template, "bogus", nc)
    out["fill_spherical_2d"] = mod.fill_covars(rng.uniform(0.5, 2.0, size=(nc, nf)), "spherical", nc, nf)
    out["fill_default"] = mod.fill_covars(full)
    return out


def _model(mod, rng, ct: str, ns: int, nc: int, nf: int, priors: bool, tag: str) -> dict:
    X = rng.normal(size=(ns, nf)) + rng.integers(0, 3, size=(ns, 1))
    means = rng.normal(size=(nc, nf))
    cv = _covars(rng, ct, nc, nf)
    kwargs = {}
    if priors:
        kwargs = dict(
            means_prior=rng.normal(size=nf),
            means_weight=0.7,
            covars_prior=0.3,
            covars_weight=float(nf + 2),
        )
    m = mod.GaussianHMM(means, cv, ct, **kwargs)
    out = {
        "covars": m.covars_,
        "loglik": m._compute_log_likelihood(X),
        "sample": m._generate_sample_from_state(nc - 1, np.random.RandomState(5)),
    }
    stats = m._initialize_sufficient_statistics()
    first = 21 if ns > 21 else ns // 2
    for part in (X[:first], X[first:]):
        m._accumulate_sufficient_statistics(stats, part, _posteriors(rng, len(part), nc))
    out["stats"] = [stats.nobs, stats.post, stats.obs, stats.obs2]
    if stats.obs_obsT is not None:
        out["stats_obs_obsT"] = stats.obs_obsT
    m._do_mstep(stats)
    out["mstep_means"] = m.means_
    out["mstep_covars_stored"] = m._covars_
    out["mstep_covars"] = m.covars_
    out["mstep_loglik"] = m._compute_log_likelihood(X)
    out["mstep_sample"] = m._generate_sample_from_state(1, np.random.RandomState(6))

    only_means = mod.GaussianHMM(means, cv, ct, params="m")
    s2 = only_means._initialize_sufficient_statistics()
    only_means._accumulate_sufficient_statistics(s2, X, _posteriors(rng, ns, nc))
    only_means._do_mstep(s2)
    out["only_means"] = [s2.obs2, only_means.means_, only_means._covars_]
    return {f"{tag}_{k}": v for k, v in out.items()}


def run(mod) -> dict:
    rng = np.random.default_rng(20241031)
    out = {}
    out.update(_densities(mod, rng, 37, 4, 3))
    out.update(_utils(mod, rng, 37, 4, 3))
    for ct in TYPES:
        out.update(_model(mod, rng, ct, 37, 4, 3, False, ct))
        out.update(_model(mod, rng, ct, 29, 2, 5, True, ct + "_priors"))
    # The message prints a frozenset, whose order changes between runs.
    out["bad_type"] = _errors(lambda: mod.GaussianHMM(np.zeros((4, 3)), np.ones((4, 3)), "bogus"))[:45]
    return out
