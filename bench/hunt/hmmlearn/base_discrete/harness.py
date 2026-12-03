"""Runtime harness for the base class and the discrete emission models.

Sizes never coincide: n_samples=41 in three sequences (17, 13, 11),
n_components=4, 5 categorical symbols, 6 multinomial features with 8
trials, 2 Poisson features, and 7 sampled observations.
"""

from __future__ import annotations

import numpy as np

NS, NC = 41, 4
LENGTHS = np.array([17, 13, 11])


def _errors(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except (ValueError, KeyError, ArithmeticError) as e:
        return type(e).__name__ + ": " + str(e)[:60]
    return "ok"


def _chain(rng: np.random.Generator, nc: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.dirichlet(np.ones(nc)), rng.dirichlet(np.ones(nc), size=nc)


def _categorical(mod, rng, **kwargs):
    startprob, transmat = _chain(rng, NC)
    return mod.CategoricalHMM(startprob, transmat, rng.dirichlet(np.ones(5), size=NC), **kwargs)


def _multinomial(mod, rng, **kwargs):
    startprob, transmat = _chain(rng, NC)
    return mod.MultinomialHMM(startprob, transmat, rng.dirichlet(np.ones(6), size=NC), n_trials=8, **kwargs)


def _poisson(mod, rng, **kwargs):
    startprob, transmat = _chain(rng, NC)
    return mod.PoissonHMM(startprob, transmat, rng.uniform(1.0, 6.0, size=(NC, 2)), **kwargs)


def _data(rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "categorical":
        return rng.integers(0, 5, size=(NS, 1))
    if kind == "multinomial":
        return rng.multinomial(8, rng.dirichlet(np.ones(6)), size=NS)
    return rng.poisson(3.0, size=(NS, 2))


def _emission(m) -> np.ndarray:
    return m.lambdas_ if hasattr(m, "lambdas_") else m.emissionprob_


def _model(mod, rng, kind: str, impl: str) -> dict:
    build = {"categorical": _categorical, "multinomial": _multinomial, "poisson": _poisson}[kind]
    X = _data(rng, kind)
    m = build(mod, rng, implementation=impl)
    out = {
        "loglik": m._compute_log_likelihood(X),
        "lik": m._compute_likelihood(X),
        "score": [m.score(X), m.score(X, LENGTHS)],
        "score_samples": list(m.score_samples(X, LENGTHS)),
        "viterbi": list(m.decode(X, LENGTHS)),
        "map": list(m.decode(X, LENGTHS, algorithm="map")),
        "predict": m.predict(X),
        "predict_proba": m.predict_proba(X, LENGTHS),
        "sample": list(m.sample(7, np.random.RandomState(3))),
        "sample_from": list(m.sample(7, np.random.RandomState(4), currstate=2)),
        "stationary": m.get_stationary_distribution(),
        "aic_bic": [m.aic(X, LENGTHS), m.bic(X, LENGTHS)],
        "n_fit_scalars": sorted(m._get_n_fit_scalars_per_param().items()),
    }
    stats, logprob = m._do_estep(X, LENGTHS)
    out["estep"] = [logprob, stats.nobs, stats.start, stats.trans, stats.post, stats.obs]
    m.fit(X, LENGTHS)
    out["fit"] = [m.startprob_, m.transmat_, _emission(m), np.array(m.monitor_.history)]

    priors = dict(startprob_prior=1.7, transmat_prior=rng.uniform(1.0, 2.0, size=(NC, NC)))
    if kind == "categorical":
        priors["emissionprob_prior"] = rng.uniform(1.0, 2.0, size=(NC, 5))
    if kind == "poisson":
        priors["lambdas_prior"] = 2.0
        priors["lambdas_weight"] = 0.5
    m2 = build(mod, rng, implementation=impl, n_iter=3, tol=-1.0, **priors)
    m2.fit(X)
    out["fit_priors"] = [m2.startprob_, m2.transmat_, _emission(m2), np.array(m2.monitor_.history)]

    m3 = build(mod, rng, implementation=impl, n_iter=2, params="t")
    m3.fit(X, LENGTHS)
    out["fit_only_t"] = [m3.startprob_, m3.transmat_, _emission(m3)]
    return {f"{kind}_{impl}_{k}": v for k, v in out.items()}


def _helpers(mod, rng) -> dict:
    out = {}
    v = rng.uniform(size=5)
    mod.normalize(v)
    out["normalize_1d"] = v
    for axis in (None, 0, 1):
        a = rng.uniform(size=(4, 6))
        a[2] = 0.0
        mod.normalize(a, axis)
        out[f"normalize_{axis}"] = a
        b = rng.normal(size=(4, 6))
        mod.log_normalize(b, axis)
        out[f"log_normalize_{axis}"] = b
    X = rng.integers(0, 9, size=(NS, 3))
    out["split"] = [np.asarray(p) for p in mod.split_X_lengths(X, LENGTHS)]
    out["split_none"] = [np.asarray(p) for p in mod.split_X_lengths(X, None)]
    out["split_bad"] = _errors(mod.split_X_lengths, X, np.array([17, 3]))
    out["init_startprob"] = mod.init_startprob(NC, np.random.RandomState(1))
    out["init_transmat"] = mod.init_transmat(NC, np.random.RandomState(1))
    out["init_emissionprob"] = mod.init_emissionprob(NC, 5, np.random.RandomState(1))
    out["init_lambdas"] = mod.init_lambdas(rng.poisson(3.0, size=(NS, 2)), NC, np.random.RandomState(1))
    out["log_factorial"] = mod.log_factorial(np.arange(12).reshape(3, 4))
    return out


def _checks(mod, rng) -> dict:
    out = {}
    startprob, transmat = _chain(rng, NC)
    e = rng.dirichlet(np.ones(5), size=NC)
    X = rng.integers(0, 5, size=(NS, 1))
    out["startprob_sum"] = _errors(lambda: mod.CategoricalHMM(startprob * 2, transmat, e).score(X))
    out["startprob_len"] = _errors(lambda: mod.CategoricalHMM(np.full(NC + 1, 1 / (NC + 1)), transmat, e).score(X))
    out["transmat_sum"] = _errors(lambda: mod.CategoricalHMM(startprob, transmat * 2, e).score(X))
    out["transmat_shape"] = _errors(lambda: mod.CategoricalHMM(startprob, transmat[:, :3], e).score(X))
    out["emission_sum"] = _errors(lambda: mod.CategoricalHMM(startprob, transmat, e * 2).score(X))
    out["decoder"] = _errors(lambda: mod.CategoricalHMM(startprob, transmat, e).decode(X, algorithm="bogus"))
    cat = mod.CategoricalHMM(startprob, transmat, e)
    out["symbols_large"] = _errors(cat._check_and_set_n_features, X + 3)
    out["symbols_negative"] = _errors(cat._check_and_set_n_features, X - 1)
    out["symbols_float"] = _errors(cat._check_and_set_n_features, X / 2)
    out["symbols_ok"] = _errors(cat._check_and_set_n_features, X)
    p = rng.dirichlet(np.ones(6), size=NC)
    counts = rng.multinomial(8, p[0], size=NS)
    out["no_trials"] = _errors(lambda: mod.MultinomialHMM(startprob, transmat, p).score(counts))
    multi = mod.MultinomialHMM(startprob, transmat, p, n_trials=8)
    out["trials_ok"] = _errors(multi._check_and_set_n_features, counts)
    out["trials_bad"] = _errors(multi._check_and_set_n_features, counts + 1)
    out["trials_features"] = _errors(multi._check_and_set_n_features, counts[:, :5])
    unset = mod.MultinomialHMM(startprob, transmat, p)
    unset._check_and_set_n_features(counts)
    out["trials_set"] = unset.n_trials
    out["lambdas_shape"] = _errors(
        lambda: mod.PoissonHMM(startprob, transmat[:3], rng.uniform(1.0, 6.0, size=(NC, 2))).score(counts[:, :2])
    )
    # A left-right chain keeps its zeros through the M-step.
    lr_start = np.array([1.0, 0.0, 0.0, 0.0])
    lr_trans = np.triu(rng.uniform(0.2, 1.0, size=(NC, NC)))
    lr_trans /= lr_trans.sum(axis=1, keepdims=True)
    for impl in ("log", "scaling"):
        lr = mod.CategoricalHMM(lr_start, lr_trans.copy(), e.copy(), implementation=impl, n_iter=2)
        lr.fit(X, LENGTHS)
        out[f"left_right_{impl}"] = [lr.startprob_, lr.transmat_, lr.emissionprob_]
    one = mod.CategoricalHMM(startprob, transmat, e)
    out["single_sample"] = list(one.score_samples(X[:1]))
    one.fit(X[:1])
    out["single_sample_fit"] = [one.startprob_, one.transmat_]
    return out


def run(mod) -> dict:
    rng = np.random.default_rng(20241031)
    out = {}
    out.update(_helpers(mod, rng))
    out.update(_checks(mod, rng))
    for kind in ("categorical", "multinomial", "poisson"):
        for impl in ("log", "scaling"):
            out.update(_model(mod, rng, kind, impl))
    return out
