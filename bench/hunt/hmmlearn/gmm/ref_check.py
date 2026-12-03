"""Compare clean.py against the installed hmmlearn (0.3.3).

Prints PASS/FAIL per case, exits 1 on any failure. Without hmmlearn it
prints a message and exits 0.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

try:
    import hmmlearn
    from hmmlearn import hmm
    from hmmlearn.utils import log_normalize
    from scipy import special
except ImportError as e:  # pragma: no cover
    print(f"SKIP: hmmlearn is not installed ({e}); run `uv pip install hmmlearn`")
    sys.exit(0)

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="covariance is not symmetric positive-semidefinite")

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clean", HERE / "clean.py")
assert spec is not None and spec.loader is not None
C = importlib.util.module_from_spec(spec)
sys.modules["clean"] = C
spec.loader.exec_module(C)

FAILS: list[str] = []
TYPES = ("spherical", "diag", "tied", "full")


def check(name: str, ours, ref, rtol: float = 1e-9, atol: float = 1e-11) -> None:
    try:
        if isinstance(ours, (list, tuple)):
            assert len(ours) == len(ref), f"length {len(ours)} vs {len(ref)}"
            for a, b in zip(ours, ref):
                if a is None or b is None:
                    assert a is None and b is None, f"{a} vs {b}"
                    continue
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


def spd(rng, nf):
    a = rng.normal(size=(nf, nf))
    return a @ a.T + nf * np.eye(nf)


def covars(rng, ct, nc, nm, nf):
    if ct == "spherical":
        return rng.uniform(0.5, 2.0, size=(nc, nm))
    if ct == "diag":
        return rng.uniform(0.5, 2.0, size=(nc, nm, nf))
    if ct == "tied":
        return np.stack([spd(rng, nf) for _ in range(nc)])
    return np.stack([[spd(rng, nf) for _ in range(nm)] for _ in range(nc)])


def priors(rng, ct, nc, nm, nf, kind):
    if kind == "default":
        return {}
    if kind == "scalars":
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
            else 0.05 * covars(rng, ct, nc, nm, nf) + np.triu(rng.uniform(0.0, 0.04, size=prior_shape), 1)
        ),
        covars_weight=rng.uniform(0.1, 1.0, size=weight_shape),
    )


def upstream_model(ct, nc, nm, weights, means, cv, params, kwargs):
    m = hmm.GMMHMM(n_components=nc, n_mix=nm, covariance_type=ct, params=params, init_params="", **kwargs)
    m.startprob_ = np.full(nc, 1 / nc)
    m.transmat_ = np.full((nc, nc), 1 / nc)
    m.weights_ = weights.copy()
    m.means_ = means.copy()
    m.covars_ = cv.copy()
    m._check()
    return m


def upstream_error(ct, nc, nm, weights, means, cv):
    try:
        upstream_model(ct, nc, nm, weights, means, cv, "mcw", {})
    except (ValueError, KeyError) as e:
        return type(e).__name__ + ": " + str(e)
    return "ok"


def helpers(rng):
    a = rng.normal(size=(6, 4))
    a[2, 1] = -np.inf
    check("logsumexp_rows", C.logsumexp_rows(a), special.logsumexp(a, axis=1))
    for axis in (None, 0, 1, -1):
        check(
            f"logsumexp_keepdims axis={axis}",
            C.logsumexp_keepdims(a, axis),
            special.logsumexp(a, axis, keepdims=True),
        )
        ours, ref = a.copy(), a.copy()
        C.log_normalize(ours, axis)
        log_normalize(ref, axis)
        check(f"log_normalize axis={axis}", ours, ref)
    ours = rng.normal(size=(6, 1))
    ref = ours.copy()
    C.log_normalize(ours, axis=-1)
    log_normalize(ref, axis=-1)
    check("log_normalize single column", ours, ref)


def init(tag, rng, ns, nc, nm, nf):
    X = rng.normal(size=(ns, nf)) + 3 * rng.integers(0, nc, size=(ns, 1))
    for ct in TYPES:
        ref = hmm.GMMHMM(n_components=nc, n_mix=nm, covariance_type=ct, random_state=0)
        ref._init(X, None)
        check(f"{tag} init_covars {ct}", C.init_covars(X, ct, nc, nm), ref.covars_)
        check(f"{tag} init_weights {ct}", C.init_weights(nc, nm), ref.weights_)


def model(tag, rng, ct, ns, nc, nm, nf, kind):
    X = rng.normal(size=(ns, nf)) + rng.integers(0, 3, size=(ns, 1))
    weights = rng.dirichlet(np.ones(nm), size=nc)
    means = rng.normal(size=(nc, nm, nf))
    cv = covars(rng, ct, nc, nm, nf)
    kwargs = priors(rng, ct, nc, nm, nf, kind)
    ours = C.GMMHMM(weights.copy(), means.copy(), cv.copy(), ct, **kwargs)
    ref = upstream_model(ct, nc, nm, weights, means, cv, "mcw", kwargs)
    check(
        f"{tag} priors",
        [ours.weights_prior, ours.means_prior, ours.means_weight, ours.covars_prior, ours.covars_weight],
        [ref.weights_prior, ref.means_prior, ref.means_weight, ref.covars_prior, ref.covars_weight],
    )
    check(
        f"{tag} weighted densities",
        [ours._compute_log_weighted_gaussian_densities(X, i) for i in range(nc)],
        [ref._compute_log_weighted_gaussian_densities(X, i) for i in range(nc)],
    )
    check(f"{tag} log likelihood", ours._compute_log_likelihood(X), ref._compute_log_likelihood(X))
    check(
        f"{tag} sample",
        [ours._generate_sample_from_state(s, np.random.RandomState(5 + s)) for s in range(nc)],
        [ref._generate_sample_from_state(s, np.random.RandomState(5 + s)) for s in range(nc)],
    )
    s_ours = ours._initialize_sufficient_statistics()
    s_ref = ref._initialize_sufficient_statistics()
    first = ns // 2 + 3
    for part in (X[:first], X[first:]):
        post = rng.dirichlet(np.ones(nc), size=len(part))
        ours._accumulate_sufficient_statistics(s_ours, part, post)
        ref._accumulate_sufficient_statistics(s_ref, part, None, post, None, None)
    check(
        f"{tag} stats",
        [s_ours.nobs, s_ours.post_mix_sum, s_ours.post_sum, s_ours.m_n, s_ours.c_n],
        [s_ref["nobs"], s_ref["post_mix_sum"], s_ref["post_sum"], s_ref["m_n"], s_ref["c_n"]],
    )
    ours._do_mstep(s_ours)
    ref._do_mstep(s_ref)
    check(f"{tag} mstep", [ours.weights_, ours.means_, ours.covars_], [ref.weights_, ref.means_, ref.covars_])
    check(f"{tag} mstep log likelihood", ours._compute_log_likelihood(X), ref._compute_log_likelihood(X))
    check(
        f"{tag} mstep sample",
        ours._generate_sample_from_state(1, np.random.RandomState(6)),
        ref._generate_sample_from_state(1, np.random.RandomState(6)),
    )
    for params in ("w", "m", "c"):
        ours_p = C.GMMHMM(weights.copy(), means.copy(), cv.copy(), ct, params=params, **kwargs)
        ref_p = upstream_model(ct, nc, nm, weights, means, cv, params, kwargs)
        s_ours = ours_p._initialize_sufficient_statistics()
        s_ref = ref_p._initialize_sufficient_statistics()
        post = rng.dirichlet(np.ones(nc), size=ns)
        ours_p._accumulate_sufficient_statistics(s_ours, X, post)
        ref_p._accumulate_sufficient_statistics(s_ref, X, None, post, None, None)
        check(
            f"{tag} params={params!r} stats",
            [s_ours.post_mix_sum, s_ours.post_sum, s_ours.m_n, s_ours.c_n],
            [s_ref["post_mix_sum"], s_ref["post_sum"], s_ref.get("m_n"), s_ref.get("c_n")],
        )
        ours_p._do_mstep(s_ours)
        ref_p._do_mstep(s_ref)
        check(
            f"{tag} params={params!r} mstep",
            [ours_p.weights_, ours_p.means_, ours_p.covars_],
            [ref_p.weights_, ref_p.means_, ref_p.covars_],
        )


def checks(rng, nc, nm, nf):
    weights = rng.dirichlet(np.ones(nm), size=nc)
    means = rng.normal(size=(nc, nm, nf))
    diag = covars(rng, "diag", nc, nm, nf)
    check(
        "check weights sum",
        errors(C.GMMHMM, weights * 2, means, diag, "diag"),
        upstream_error("diag", nc, nm, weights * 2, means, diag),
    )
    check(
        "check weights shape",
        errors(C.GMMHMM, weights[:, :2], means, diag, "diag"),
        upstream_error("diag", nc, nm, weights[:, :2], means, diag),
    )
    for ct in TYPES:
        cv = covars(rng, ct, nc, nm, nf)
        check(
            f"check negative {ct}", errors(C.GMMHMM, weights, means, -cv, ct), upstream_error(ct, nc, nm, weights, means, -cv)
        )
        other = TYPES[(TYPES.index(ct) + 1) % 4]
        check(
            f"check {ct} covars given as {other}",
            errors(C.GMMHMM, weights, means, cv, other),
            upstream_error(other, nc, nm, weights, means, cv),
        )
    tied = covars(rng, "tied", nc, nm, nf)
    tied[2, 0, 1] += 1.0
    check(
        "check asymmetric tied",
        errors(C.GMMHMM, weights, means, tied, "tied"),
        upstream_error("tied", nc, nm, weights, means, tied),
    )
    full = covars(rng, "full", nc, nm, nf)
    full[3, 1, 0, 1] += 1.0
    check(
        "check asymmetric full",
        errors(C.GMMHMM, weights, means, full, "full"),
        upstream_error("full", nc, nm, weights, means, full),
    )


def main() -> None:
    print(f"hmmlearn {hmmlearn.__version__}, numpy {np.__version__}")
    rng = np.random.default_rng(7)
    helpers(rng)
    checks(rng, 4, 3, 2)
    for tag, (ns, nc, nm, nf) in {"A": (37, 4, 3, 2), "B": (29, 2, 5, 3), "C": (23, 3, 2, 1)}.items():
        init(tag, rng, 60, nc, nm, nf)
        for ct in TYPES:
            for kind in ("default", "scalars", "arrays"):
                model(f"{tag} {ct} {kind}", rng, ct, ns, nc, nm, nf, kind)
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
