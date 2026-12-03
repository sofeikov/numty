"""Runtime harness for the GMMHMM extract.

Sizes never coincide: n_samples=37 (two sequences of 21 and 16),
n_components=4, n_mix=3, n_features=2. A second model uses n_samples=29,
n_components=2, n_mix=5, n_features=3.
"""

from __future__ import annotations

import numpy as np

TYPES = ("spherical", "diag", "tied", "full")


def _spd(rng: np.random.Generator, nf: int) -> np.ndarray:
    a = rng.normal(size=(nf, nf))
    return a @ a.T + nf * np.eye(nf)


def _covars(rng: np.random.Generator, ct: str, nc: int, nm: int, nf: int) -> np.ndarray:
    if ct == "spherical":
        return rng.uniform(0.5, 2.0, size=(nc, nm))
    if ct == "diag":
        return rng.uniform(0.5, 2.0, size=(nc, nm, nf))
    if ct == "tied":
        return np.stack([_spd(rng, nf) for _ in range(nc)])
    return np.stack([[_spd(rng, nf) for _ in range(nm)] for _ in range(nc)])


def _priors(rng: np.random.Generator, ct: str, nc: int, nm: int, nf: int, arrays: bool) -> dict:
    if not arrays:
        return dict(weights_prior=1.5, means_prior=0.25, means_weight=0.4, covars_prior=0.3, covars_weight=0.6)
    prior_shape = {"spherical": (nc, nm), "diag": (nc, nm, nf), "tied": (nc, nf, nf), "full": (nc, nm, nf, nf)}[ct]
    weight_shape = {"spherical": (nc, nm), "diag": (nc, nm, nf), "tied": (nc,), "full": (nc, nm)}[ct]
    return dict(
        weights_prior=rng.uniform(1.0, 2.0, size=(nc, nm)),
        means_prior=rng.normal(size=nf),
        means_weight=rng.uniform(0.1, 1.0, size=(nc, nm)),
        # For "tied" and "full": positive-definite plus an asymmetric part, so
        # that the transpose in the M-step shows and the result stays usable.
        covars_prior=(
            rng.uniform(0.1, 0.5, size=prior_shape)
            if ct in ("spherical", "diag")
            else 0.05 * _covars(rng, ct, nc, nm, nf) + np.triu(rng.uniform(0.0, 0.04, size=prior_shape), 1)
        ),
        covars_weight=rng.uniform(0.1, 1.0, size=weight_shape),
    )


def _errors(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except (ValueError, KeyError) as e:
        return type(e).__name__ + ": " + str(e)[:60]
    return "ok"


def _helpers(mod, rng) -> dict:
    a = rng.normal(size=(6, 4))
    a[2, 1] = -np.inf
    out = {"logsumexp_rows": mod.logsumexp_rows(a)}
    for axis in (None, 0, 1, -1):
        b = a.copy()
        out[f"logsumexp_keepdims_{axis}"] = mod.logsumexp_keepdims(b, axis)
        mod.log_normalize(b, axis)
        out[f"log_normalize_{axis}"] = b
    single = rng.normal(size=(6, 1))
    mod.log_normalize(single, axis=-1)
    out["log_normalize_single"] = single
    out["init_weights"] = mod.init_weights(4, 3)
    X = rng.normal(size=(37, 2))
    for ct in TYPES:
        out[f"init_covars_{ct}"] = mod.init_covars(X, ct, 4, 3)
    x = rng.normal(size=(4, 3, 2))
    out["outer_f"] = mod.outer_f(x)
    out["outer_f4"] = mod.outer_f4(rng.normal(size=(5, 4, 3, 2)))
    return out


def _model(mod, rng, ct: str, ns: int, nc: int, nm: int, nf: int, priors: str, tag: str) -> dict:
    X = rng.normal(size=(ns, nf)) + rng.integers(0, 3, size=(ns, 1))
    weights = rng.dirichlet(np.ones(nm), size=nc)
    means = rng.normal(size=(nc, nm, nf))
    cv = _covars(rng, ct, nc, nm, nf)
    kwargs = {}
    if priors != "default":
        kwargs = _priors(rng, ct, nc, nm, nf, priors == "arrays")
    m = mod.GMMHMM(weights, means, cv, ct, **kwargs)
    out = {
        "priors": [m.weights_prior, m.means_prior, m.means_weight, m.covars_prior, m.covars_weight],
        "densities": [m._compute_log_weighted_gaussian_densities(X, i) for i in range(nc)],
        "loglik": m._compute_log_likelihood(X),
        "sample": [m._generate_sample_from_state(s, np.random.RandomState(5 + s)) for s in range(nc)],
    }
    stats = m._initialize_sufficient_statistics()
    out["stats0"] = [stats.nobs, stats.post_mix_sum, stats.post_sum, stats.m_n, stats.c_n]
    first = 21 if ns > 21 else ns // 2
    for part in (X[:first], X[first:]):
        m._accumulate_sufficient_statistics(stats, part, rng.dirichlet(np.ones(nc), size=len(part)))
    out["stats"] = [stats.nobs, stats.post_mix_sum, stats.post_sum, stats.m_n, stats.c_n]
    m._do_mstep(stats)
    out["mstep"] = [m.weights_, m.means_, m.covars_]
    out["mstep_loglik"] = m._compute_log_likelihood(X)
    out["mstep_sample"] = m._generate_sample_from_state(1, np.random.RandomState(6))

    for params in ("w", "m", "c"):
        part_model = mod.GMMHMM(weights, means, cv, ct, params=params, **kwargs)
        s2 = part_model._initialize_sufficient_statistics()
        part_model._accumulate_sufficient_statistics(s2, X, rng.dirichlet(np.ones(nc), size=ns))
        part_model._do_mstep(s2)
        out[f"params_{params}"] = [part_model.weights_, part_model.means_, part_model.covars_]
    return {f"{tag}_{k}": v for k, v in out.items()}


def _checks(mod, rng) -> dict:
    nc, nm, nf = 4, 3, 2
    weights = rng.dirichlet(np.ones(nm), size=nc)
    means = rng.normal(size=(nc, nm, nf))
    out = {}
    out["weights_sum"] = _errors(mod.GMMHMM, weights * 2, means, _covars(rng, "diag", nc, nm, nf), "diag")
    out["weights_shape"] = _errors(mod.GMMHMM, weights[:, :2], means, _covars(rng, "diag", nc, nm, nf), "diag")
    out["bad_type"] = _errors(mod.GMMHMM, weights, means, _covars(rng, "diag", nc, nm, nf), "bogus")[:40]
    for ct in TYPES:
        cv = _covars(rng, ct, nc, nm, nf)
        out[f"negative_{ct}"] = _errors(mod.GMMHMM, weights, means, -cv, ct)
        other = TYPES[(TYPES.index(ct) + 1) % 4]
        out[f"shape_{ct}_as_{other}"] = _errors(mod.GMMHMM, weights, means, cv, other)
    tied = _covars(rng, "tied", nc, nm, nf)
    tied[2, 0, 1] += 1.0
    out["asymmetric_tied"] = _errors(mod.GMMHMM, weights, means, tied, "tied")
    full = _covars(rng, "full", nc, nm, nf)
    full[3, 1, 0, 1] += 1.0
    out["asymmetric_full"] = _errors(mod.GMMHMM, weights, means, full, "full")
    return out


def run(mod) -> dict:
    rng = np.random.default_rng(20241031)
    out = {}
    out.update(_helpers(mod, rng))
    out.update(_checks(mod, rng))
    for ct in TYPES:
        out.update(_model(mod, rng, ct, 37, 4, 3, 2, "default", ct))
        out.update(_model(mod, rng, ct, 29, 2, 5, 3, "scalars", ct + "_scalars"))
        out.update(_model(mod, rng, ct, 37, 4, 3, 2, "arrays", ct + "_arrays"))
    return out
