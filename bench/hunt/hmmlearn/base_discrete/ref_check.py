"""Compare clean.py against the installed hmmlearn (0.3.3).

Prints PASS/FAIL per case, exits 1 on any failure. Without hmmlearn it
prints a message and exits 0. The forward and backward passes of
clean.py are numpy stand-ins for hmmlearn's C++ ones, so every score,
posterior, decoded path and fitted parameter below also checks them.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np

try:
    import hmmlearn
    from hmmlearn import _hmmc, hmm
    from hmmlearn import _utils as U
    from hmmlearn.utils import log_normalize, normalize
    from scipy import special, stats
except ImportError as e:  # pragma: no cover
    print(f"SKIP: hmmlearn is not installed ({e}); run `uv pip install hmmlearn`")
    sys.exit(0)

logging.getLogger("hmmlearn").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clean", HERE / "clean.py")
assert spec is not None and spec.loader is not None
C = importlib.util.module_from_spec(spec)
sys.modules["clean"] = C
spec.loader.exec_module(C)

FAILS: list[str] = []


def check(name: str, ours, ref, rtol: float = 1e-8, atol: float = 1e-10) -> None:
    try:
        if isinstance(ours, (list, tuple)):
            assert len(ours) == len(ref), f"length {len(ours)} vs {len(ref)}"
            for a, b in zip(ours, ref):
                a, b = np.asarray(a), np.asarray(b)
                assert a.shape == b.shape, f"shape {a.shape} vs {b.shape}"
                np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
        elif isinstance(ours, str):
            assert ours == ref, f"{ours!r} vs {ref!r}"
        else:
            a, b = np.asarray(ours), np.asarray(ref)
            assert a.shape == b.shape, f"shape {a.shape} vs {b.shape}"
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    except AssertionError as e:
        FAILS.append(name)
        print(f"FAIL {name}: {str(e).strip().splitlines()[0]}")
        return
    print(f"PASS {name}")


def errors(fn, *args, **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except (ValueError, KeyError) as e:
        return type(e).__name__ + ": " + str(e)
    return "ok"


def chain(rng, nc):
    return rng.dirichlet(np.ones(nc)), rng.dirichlet(np.ones(nc), size=nc)


def build(kind, rng, nc, nf, impl, n_iter=10, tol=1e-2, params=None, priors=False):
    """The same model twice: ours and upstream's."""
    startprob, transmat = chain(rng, nc)
    common = dict(n_iter=n_iter, tol=tol, implementation=impl)
    prior_kw = {}
    if priors:
        prior_kw = dict(startprob_prior=1.7, transmat_prior=rng.uniform(1.0, 2.0, size=(nc, nc)))
    if kind == "categorical":
        e = rng.dirichlet(np.ones(nf), size=nc)
        if priors:
            prior_kw["emissionprob_prior"] = rng.uniform(1.0, 2.0, size=(nc, nf))
        params = params or "ste"
        ours = C.CategoricalHMM(startprob.copy(), transmat.copy(), e.copy(), params=params, **common, **prior_kw)
        ref = hmm.CategoricalHMM(n_components=nc, n_features=nf, init_params="", params=params, **common, **prior_kw)
        ref.emissionprob_ = e.copy()
    elif kind == "multinomial":
        e = rng.dirichlet(np.ones(nf), size=nc)
        params = params or "ste"
        ours = C.MultinomialHMM(
            startprob.copy(), transmat.copy(), e.copy(), n_trials=8, params=params, **common, **prior_kw
        )
        ref = hmm.MultinomialHMM(n_components=nc, n_trials=8, init_params="", params=params, **common, **prior_kw)
        ref.emissionprob_ = e.copy()
    else:
        lam = rng.uniform(1.0, 6.0, size=(nc, nf))
        if priors:
            prior_kw["lambdas_prior"] = 2.0
            prior_kw["lambdas_weight"] = 0.5
        params = params or "stl"
        ours = C.PoissonHMM(startprob.copy(), transmat.copy(), lam.copy(), params=params, **common, **prior_kw)
        ref = hmm.PoissonHMM(n_components=nc, init_params="", params=params, **common, **prior_kw)
        ref.lambdas_ = lam.copy()
    ref.startprob_ = startprob.copy()
    ref.transmat_ = transmat.copy()
    ref._check()
    return ours, ref


def data(kind, rng, ns, nf):
    if kind == "categorical":
        return rng.integers(0, nf, size=(ns, 1))
    if kind == "multinomial":
        return rng.multinomial(8, rng.dirichlet(np.ones(nf)), size=ns)
    return rng.poisson(3.0, size=(ns, nf))


def emission(m):
    return m.lambdas_ if hasattr(m, "lambdas_") else m.emissionprob_


def model(tag, rng, kind, impl, ns, nc, nf, lengths):
    X = data(kind, rng, ns, nf)
    ours, ref = build(kind, rng, nc, nf, impl)
    check(f"{tag} log likelihood", ours._compute_log_likelihood(X), ref._compute_log_likelihood(X))
    check(f"{tag} likelihood", ours._compute_likelihood(X), ref._compute_likelihood(X))
    check(f"{tag} score", [ours.score(X), ours.score(X, lengths)], [ref.score(X), ref.score(X, lengths)])
    check(f"{tag} score_samples", ours.score_samples(X, lengths), ref.score_samples(X, lengths))
    check(f"{tag} decode viterbi", ours.decode(X, lengths), ref.decode(X, lengths))
    check(f"{tag} decode map", ours.decode(X, lengths, algorithm="map"), ref.decode(X, lengths, algorithm="map"))
    check(f"{tag} predict", ours.predict(X), ref.predict(X))
    check(f"{tag} predict_proba", ours.predict_proba(X, lengths), ref.predict_proba(X, lengths))
    check(
        f"{tag} sample",
        ours.sample(7, np.random.RandomState(3)),
        ref.sample(7, random_state=np.random.RandomState(3)),
    )
    check(
        f"{tag} sample from a state",
        ours.sample(7, np.random.RandomState(4), currstate=nc - 1),
        ref.sample(7, random_state=np.random.RandomState(4), currstate=nc - 1),
    )
    check(f"{tag} stationary distribution", ours.get_stationary_distribution(), ref.get_stationary_distribution())
    check(f"{tag} aic, bic", [ours.aic(X, lengths), ours.bic(X, lengths)], [ref.aic(X, lengths), ref.bic(X, lengths)])
    check(
        f"{tag} fit scalars",
        [v for _, v in sorted(ours._get_n_fit_scalars_per_param().items())],
        [v for _, v in sorted(ref._get_n_fit_scalars_per_param().items())],
    )
    ref._init(X, lengths)
    s_ours, lp_ours = ours._do_estep(X, lengths)
    s_ref, lp_ref = ref._do_estep(X, lengths)
    ours_stats = [lp_ours, s_ours.nobs, s_ours.start, s_ours.trans, s_ours.obs]
    ref_stats = [lp_ref, s_ref["nobs"], s_ref["start"], s_ref["trans"], s_ref["obs"]]
    if kind == "poisson":
        ours_stats.append(s_ours.post)
        ref_stats.append(s_ref["post"])
    check(f"{tag} E-step", ours_stats, ref_stats)
    ours.fit(X, lengths)
    ref.fit(X, lengths)
    check(
        f"{tag} fit",
        [ours.startprob_, ours.transmat_, emission(ours), np.array(ours.monitor_.history)],
        [ref.startprob_, ref.transmat_, emission(ref), np.array(ref.monitor_.history)],
        rtol=1e-6,
    )
    ours, ref = build(kind, rng, nc, nf, impl, n_iter=3, tol=-1.0, priors=True)
    ours.fit(X)
    ref.fit(X)
    check(
        f"{tag} fit with priors",
        [ours.startprob_, ours.transmat_, emission(ours), np.array(ours.monitor_.history)],
        [ref.startprob_, ref.transmat_, emission(ref), np.array(ref.monitor_.history)],
        rtol=1e-6,
    )
    ours, ref = build(kind, rng, nc, nf, impl, n_iter=2, params="t")
    ours.fit(X, lengths)
    ref.fit(X, lengths)
    check(
        f"{tag} fit params='t'",
        [ours.startprob_, ours.transmat_, emission(ours)],
        [ref.startprob_, ref.transmat_, emission(ref)],
        rtol=1e-6,
    )


def lattices(rng, ns, nc):
    startprob, transmat = chain(rng, nc)
    transmat[1, 2] = 0.0
    transmat[1] /= transmat[1].sum()
    log_frame = np.log(rng.uniform(0.05, 1.0, size=(ns, nc)))
    frame = np.exp(log_frame)
    lp, fwd = C.forward_log(startprob, transmat, log_frame)
    lp_ref, fwd_ref = _hmmc.forward_log(startprob, transmat, log_frame)
    check("forward_log", [lp, fwd], [lp_ref, fwd_ref])
    bwd = C.backward_log(startprob, transmat, log_frame)
    bwd_ref = _hmmc.backward_log(startprob, transmat, log_frame)
    check("backward_log", bwd, bwd_ref)
    check(
        "compute_log_xi_sum",
        np.exp(C.compute_log_xi_sum(fwd, transmat, bwd, log_frame)),
        np.exp(_hmmc.compute_log_xi_sum(fwd_ref, transmat, bwd_ref, log_frame)),
    )
    lp, fwd, scaling = C.forward_scaling(startprob, transmat, frame)
    lp_ref, fwd_ref, scaling_ref = _hmmc.forward_scaling(startprob, transmat, frame)
    check("forward_scaling", [lp, fwd, scaling], [lp_ref, fwd_ref, scaling_ref])
    bwd = C.backward_scaling(startprob, transmat, frame, scaling)
    bwd_ref = _hmmc.backward_scaling(startprob, transmat, frame, scaling_ref)
    check("backward_scaling", bwd, bwd_ref)
    check(
        "compute_scaling_xi_sum",
        C.compute_scaling_xi_sum(fwd, transmat, bwd, frame),
        _hmmc.compute_scaling_xi_sum(fwd_ref, transmat, bwd_ref, frame),
    )
    check("viterbi", C.viterbi(startprob, transmat, log_frame), _hmmc.viterbi(startprob, transmat, log_frame))


def helpers(rng, ns, nc):
    v = rng.uniform(size=5)
    ref = v.copy()
    C.normalize(v)
    normalize(ref)
    check("normalize 1-d", v, ref)
    for axis in (None, 0, 1):
        a = rng.uniform(size=(4, 6))
        a[2] = 0.0
        ref = a.copy()
        C.normalize(a, axis)
        normalize(ref, axis)
        check(f"normalize axis={axis}", a, ref)
        b = rng.normal(size=(4, 6))
        ref = b.copy()
        C.log_normalize(b, axis)
        log_normalize(ref, axis)
        check(f"log_normalize axis={axis}", b, ref)
    X = rng.integers(0, 9, size=(ns, 3))
    lengths = np.array([ns // 3, ns // 4, ns - ns // 3 - ns // 4])
    check("split_X_lengths", C.split_X_lengths(X, lengths), U.split_X_lengths(X, lengths))
    check("split_X_lengths None", C.split_X_lengths(X, None), U.split_X_lengths(X, None))
    bad = np.array([ns // 3, 3])
    check("split_X_lengths bad", errors(C.split_X_lengths, X, bad), errors(U.split_X_lengths, X, bad))
    k = np.arange(12).reshape(3, 4)
    check("log_factorial", C.log_factorial(k), special.gammaln(k + 1))
    counts = rng.poisson(3.0, size=(ns, 2))
    mu = rng.uniform(1.0, 6.0, size=2)
    check("poisson_logpmf", C.poisson_logpmf(counts, mu), stats.poisson.logpmf(counts, mu))
    p = rng.dirichlet(np.ones(6))
    p[4] = 0.0
    p /= p.sum()
    x = rng.multinomial(8, p, size=ns)
    n_trials = x.sum(axis=1)
    check("multinomial_logpmf", C.multinomial_logpmf(x, n_trials, p), stats.multinomial.logpmf(x, n=n_trials, p=p))

    # _init with a seeded RandomState draws start, transition and emission
    # parameters in this order.
    ref_cat = hmm.CategoricalHMM(n_components=nc, n_features=5, random_state=np.random.RandomState(1))
    Xc = rng.integers(0, 5, size=(ns, 1))
    ref_cat._init(Xc, None)
    rs = np.random.RandomState(1)
    check("init startprob", C.init_startprob(nc, rs), ref_cat.startprob_)
    check("init transmat", C.init_transmat(nc, rs), ref_cat.transmat_)
    check("init emissionprob", C.init_emissionprob(nc, 5, rs), ref_cat.emissionprob_)
    ref_pois = hmm.PoissonHMM(n_components=nc, random_state=np.random.RandomState(1), init_params="l")
    ref_pois.startprob_, ref_pois.transmat_ = chain(rng, nc)
    ref_pois._init(counts, None)
    check("init lambdas", C.init_lambdas(counts, nc, np.random.RandomState(1)), ref_pois.lambdas_)


def checks(rng, ns, nc):
    startprob, transmat = chain(rng, nc)
    e = rng.dirichlet(np.ones(5), size=nc)
    X = rng.integers(0, 5, size=(ns, 1))

    def upstream(sp, tm, em, **kwargs):
        ref = hmm.CategoricalHMM(n_components=nc, init_params="", **kwargs)
        ref.startprob_, ref.transmat_, ref.emissionprob_ = sp, tm, em
        return ref

    cases = {
        "startprob sum": (startprob * 2, transmat, e),
        "transmat sum": (startprob, transmat * 2, e),
        "transmat shape": (startprob, transmat[:, :3], e),
        "emissionprob sum": (startprob, transmat, e * 2),
    }
    for name, (sp, tm, em) in cases.items():
        check(
            f"check {name}",
            errors(lambda: C.CategoricalHMM(sp, tm, em).score(X)),
            errors(lambda: upstream(sp, tm, em).score(X)),
        )
    check(
        "check decoder",
        errors(lambda: C.CategoricalHMM(startprob, transmat, e).decode(X, algorithm="bogus")),
        errors(lambda: upstream(startprob, transmat, e).decode(X, algorithm="bogus")),
    )
    ours = C.CategoricalHMM(startprob, transmat, e)
    ref = upstream(startprob, transmat, e, n_features=5)
    for name, Xbad in (("large", X + 3), ("negative", X - 1), ("float", X / 2), ("ok", X)):
        check(
            f"check symbols {name}",
            errors(ours._check_and_set_n_features, Xbad),
            errors(ref._check_and_set_n_features, Xbad),
        )
    p = rng.dirichlet(np.ones(6), size=nc)
    counts = rng.multinomial(8, p[0], size=ns)

    def upstream_multi(n_trials):
        ref = hmm.MultinomialHMM(n_components=nc, n_trials=n_trials, init_params="")
        ref.startprob_, ref.transmat_, ref.emissionprob_ = startprob, transmat, p
        return ref

    check(
        "check n_trials unset",
        errors(lambda: C.MultinomialHMM(startprob, transmat, p).score(counts)),
        errors(lambda: upstream_multi(None).score(counts)),
    )
    ours_m = C.MultinomialHMM(startprob, transmat, p, n_trials=8)
    ref_m = upstream_multi(8)
    ref_m._check()
    check(
        "check trials ok", errors(ours_m._check_and_set_n_features, counts), errors(ref_m._check_and_set_n_features, counts)
    )
    check(
        "check trials bad",
        errors(ours_m._check_and_set_n_features, counts + 1),
        errors(ref_m._check_and_set_n_features, counts + 1),
    )
    check(
        "check trials, feature count",
        errors(ours_m._check_and_set_n_features, counts[:, :5]),
        errors(ref_m._check_and_set_n_features, counts[:, :5]),
    )
    ours_u = C.MultinomialHMM(startprob, transmat, p)
    ref_u = upstream_multi(None)
    ours_u._check_and_set_n_features(counts)
    ref_u._check_and_set_n_features(counts)
    check("check trials set from X", ours_u.n_trials, ref_u.n_trials)

    lr_start = np.zeros(nc)
    lr_start[0] = 1.0
    lr_trans = np.triu(rng.uniform(0.2, 1.0, size=(nc, nc)))
    lr_trans /= lr_trans.sum(axis=1, keepdims=True)
    lengths = np.array([ns // 3, ns - ns // 3])
    for impl in ("log", "scaling"):
        ours = C.CategoricalHMM(lr_start.copy(), lr_trans.copy(), e.copy(), implementation=impl, n_iter=2)
        ref = upstream(lr_start.copy(), lr_trans.copy(), e.copy(), implementation=impl, n_iter=2)
        ours.fit(X, lengths)
        ref.fit(X, lengths)
        check(
            f"left-right chain, {impl}",
            [ours.startprob_, ours.transmat_, ours.emissionprob_],
            [ref.startprob_, ref.transmat_, ref.emissionprob_],
        )
    ours = C.CategoricalHMM(startprob.copy(), transmat.copy(), e.copy())
    ref = upstream(startprob.copy(), transmat.copy(), e.copy(), n_features=5)
    check("one observation, score_samples", ours.score_samples(X[:1]), ref.score_samples(X[:1]))
    ours.fit(X[:1])
    ref.fit(X[:1])
    check("one observation, fit", [ours.startprob_, ours.transmat_], [ref.startprob_, ref.transmat_])


def main() -> None:
    print(f"hmmlearn {hmmlearn.__version__}, numpy {np.__version__}")
    rng = np.random.default_rng(7)
    lattices(rng, 23, 4)
    helpers(rng, 41, 4)
    checks(rng, 41, 4)
    sizes = {"categorical": 5, "multinomial": 6, "poisson": 2}
    for kind, nf in sizes.items():
        for impl in ("log", "scaling"):
            model(f"{kind} {impl} A", rng, kind, impl, 41, 4, nf, np.array([17, 13, 11]))
            model(f"{kind} {impl} B", rng, kind, impl, 30, 2, nf + 1, np.array([21, 9]))
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
