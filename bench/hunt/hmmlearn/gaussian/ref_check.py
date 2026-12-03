"""Compare clean.py against the installed hmmlearn (0.3.3).

Prints PASS/FAIL per case, exits 1 on any failure. Without hmmlearn it
prints a message and exits 0.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np

try:
    import hmmlearn
    from hmmlearn import _utils as U
    from hmmlearn import hmm, stats
    from hmmlearn.utils import fill_covars
except ImportError as e:  # pragma: no cover
    print(f"SKIP: hmmlearn is not installed ({e}); run `uv pip install hmmlearn`")
    sys.exit(0)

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


def errors(fn, *args) -> str:
    try:
        fn(*args)
    except (ValueError, KeyError) as e:
        return type(e).__name__ + ": " + str(e)
    return "ok"


def spd(rng, nf):
    a = rng.normal(size=(nf, nf))
    return a @ a.T + nf * np.eye(nf)


def covars(rng, ct, nc, nf):
    if ct == "spherical":
        return rng.uniform(0.5, 2.0, size=nc)
    if ct == "diag":
        return rng.uniform(0.5, 2.0, size=(nc, nf))
    if ct == "tied":
        return spd(rng, nf)
    return np.stack([spd(rng, nf) for _ in range(nc)])


def densities(tag, rng, ns, nc, nf):
    X = rng.normal(size=(ns, nf))
    means = rng.normal(size=(nc, nf))
    for ct in TYPES:
        cv = covars(rng, ct, nc, nf)
        check(
            f"{tag} lmvnd {ct}",
            C.log_multivariate_normal_density(X, means, cv, ct),
            stats.log_multivariate_normal_density(X, means, cv, ct),
        )
    sph = rng.uniform(0.5, 2.0, size=nc)
    for name, cv in (("1d", sph), ("col", sph[:, None]), ("2d", np.tile(sph[:, None], (1, nf)))):
        check(
            f"{tag} spherical {name}",
            C._log_multivariate_normal_density_spherical(X, means, cv),
            stats._log_multivariate_normal_density_spherical(X, means, cv),
        )
    cv = rng.uniform(0.5, 2.0, size=(nc, nf))
    check(
        f"{tag} default type",
        C.log_multivariate_normal_density(X, means, cv),
        stats.log_multivariate_normal_density(X, means, cv),
    )
    zero = np.where(np.arange(nf) == nf - 1, 0.0, 1.5) * np.ones((nc, nf))
    check(
        f"{tag} diag zero variance",
        C._log_multivariate_normal_density_diag(X, means, zero),
        stats._log_multivariate_normal_density_diag(X, means, zero),
    )
    tied = spd(rng, nf)
    check(
        f"{tag} tied",
        C._log_multivariate_normal_density_tied(X, means, tied),
        stats._log_multivariate_normal_density_tied(X, means, tied),
    )
    v = rng.normal(size=(nf, 1))
    singular = np.stack([spd(rng, nf) for _ in range(nc)])
    singular[nc - 1] = v @ v.T
    check(
        f"{tag} full, min_covar retry",
        C._log_multivariate_normal_density_full(X, means, singular, 1e-3),
        stats._log_multivariate_normal_density_full(X, means, singular, 1e-3),
        rtol=1e-6,
    )
    check(
        f"{tag} full, not positive-definite",
        errors(C._log_multivariate_normal_density_full, X, means, -singular),
        errors(stats._log_multivariate_normal_density_full, X, means, -singular),
    )


def utils(tag, rng, ns, nc, nf):
    X = rng.normal(size=(ns, nf))
    full = np.stack([spd(rng, nf) for _ in range(nc)])
    check(f"{tag} logdet", C.logdet(full), U.logdet(full))
    flipped = full.copy()
    flipped[nc - 1, 0] *= -1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check(f"{tag} logdet negative", C.logdet(flipped), U.logdet(flipped))
    lengths = np.array([ns // 2 + 3, ns - ns // 2 - 3])
    check(f"{tag} split", C.split_X_lengths(X, lengths), U.split_X_lengths(X, lengths))
    check(f"{tag} split None", C.split_X_lengths(X, None), U.split_X_lengths(X, None))
    bad = np.array([ns // 2, 3])
    check(f"{tag} split bad lengths", errors(C.split_X_lengths, X, bad), errors(U.split_X_lengths, X, bad))
    template = spd(rng, nf)
    for ct in TYPES:
        cv = covars(rng, ct, nc, nf)
        check(f"{tag} validate {ct}", errors(C._validate_covars, cv, ct, nc), errors(U._validate_covars, cv, ct, nc))
        check(
            f"{tag} validate {ct} negative",
            errors(C._validate_covars, -cv, ct, nc),
            errors(U._validate_covars, -cv, ct, nc),
        )
        check(
            f"{tag} distribute {ct}",
            C.distribute_covar_matrix_to_match_covariance_type(template, ct, nc),
            U.distribute_covar_matrix_to_match_covariance_type(template, ct, nc),
        )
        check(f"{tag} fill_covars {ct}", C.fill_covars(cv, ct, nc, nf), fill_covars(cv, ct, nc, nf))
    cases = {
        "spherical length": (np.ones(nc + 1), "spherical"),
        "tied rectangular": (np.ones((nc, nf)), "tied"),
        "diag rank": (np.ones(nc), "diag"),
        "full rank": (np.ones((nc, nf)), "full"),
        "full rectangular": (np.ones((nc, nf, nf + 1)), "full"),
        "full asymmetric": (full + np.triu(np.ones((nf, nf)), 1), "full"),
        "bad type": (full, "bogus"),
    }
    for name, (cv, ct) in cases.items():
        check(
            f"{tag} validate, {name}", errors(C._validate_covars, cv, ct, nc), errors(U._validate_covars, cv, ct, nc)
        )
    check(
        f"{tag} distribute, bad type",
        errors(C.distribute_covar_matrix_to_match_covariance_type, template, "bogus", nc),
        errors(U.distribute_covar_matrix_to_match_covariance_type, template, "bogus", nc),
    )
    sph2 = rng.uniform(0.5, 2.0, size=(nc, nf))
    check(
        f"{tag} fill_covars spherical 2-d", C.fill_covars(sph2, "spherical", nc, nf), fill_covars(sph2, "spherical", nc, nf)
    )
    check(f"{tag} fill_covars default", C.fill_covars(full), fill_covars(full))


def upstream_model(ct, nc, means, cv, params, kwargs):
    m = hmm.GaussianHMM(n_components=nc, covariance_type=ct, params=params, init_params="", **kwargs)
    m.startprob_ = np.full(nc, 1 / nc)
    m.transmat_ = np.full((nc, nc), 1 / nc)
    m.means_ = means.copy()
    m.covars_ = cv
    m._check()
    return m


def model(tag, rng, ct, ns, nc, nf, priors):
    X = rng.normal(size=(ns, nf)) + rng.integers(0, 3, size=(ns, 1))
    means = rng.normal(size=(nc, nf))
    cv = covars(rng, ct, nc, nf)
    kwargs = {}
    if priors:
        kwargs = dict(
            means_prior=rng.normal(size=nf), means_weight=0.7, covars_prior=0.3, covars_weight=float(nf + 2)
        )
    ours = C.GaussianHMM(means.copy(), cv, ct, **kwargs)
    ref = upstream_model(ct, nc, means, cv, "mc", kwargs)
    check(f"{tag} covars_", ours.covars_, ref.covars_)
    check(f"{tag} log likelihood", ours._compute_log_likelihood(X), ref._compute_log_likelihood(X))
    check(
        f"{tag} sample",
        ours._generate_sample_from_state(nc - 1, np.random.RandomState(5)),
        ref._generate_sample_from_state(nc - 1, np.random.RandomState(5)),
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
        [s_ours.nobs, s_ours.post, s_ours.obs, s_ours.obs2],
        [s_ref["nobs"], s_ref["post"], s_ref["obs"], s_ref["obs**2"]],
    )
    if ct in ("tied", "full"):
        check(f"{tag} stats obs*obs.T", s_ours.obs_obsT, s_ref["obs*obs.T"])
    else:
        check(f"{tag} stats obs*obs.T absent", str(s_ours.obs_obsT), str(s_ref.get("obs*obs.T")))
    ours._do_mstep(s_ours)
    ref._do_mstep(s_ref)
    check(f"{tag} mstep means_", ours.means_, ref.means_)
    check(f"{tag} mstep _covars_", ours._covars_, ref._covars_)
    check(f"{tag} mstep covars_", ours.covars_, ref.covars_)
    check(f"{tag} mstep log likelihood", ours._compute_log_likelihood(X), ref._compute_log_likelihood(X))
    check(
        f"{tag} mstep sample",
        ours._generate_sample_from_state(1, np.random.RandomState(6)),
        ref._generate_sample_from_state(1, np.random.RandomState(6)),
    )

    ours_m = C.GaussianHMM(means.copy(), cv, ct, params="m")
    ref_m = upstream_model(ct, nc, means, cv, "m", {})
    s_ours = ours_m._initialize_sufficient_statistics()
    s_ref = ref_m._initialize_sufficient_statistics()
    post = rng.dirichlet(np.ones(nc), size=ns)
    ours_m._accumulate_sufficient_statistics(s_ours, X, post)
    ref_m._accumulate_sufficient_statistics(s_ref, X, None, post, None, None)
    ours_m._do_mstep(s_ours)
    ref_m._do_mstep(s_ref)
    check(
        f"{tag} params='m'",
        [s_ours.obs2, ours_m.means_, ours_m._covars_],
        [s_ref["obs**2"], ref_m.means_, ref_m._covars_],
    )


def init(tag, rng, ns, nc, nf):
    X = rng.normal(size=(ns, nf))
    for ct in TYPES:
        ref = hmm.GaussianHMM(n_components=nc, covariance_type=ct, init_params="c")
        ref.means_ = rng.normal(size=(nc, nf))
        ref._init(X, None)
        check(f"{tag} init_covars {ct}", C.init_covars(X, ct, nc), ref._covars_)


def main() -> None:
    print(f"hmmlearn {hmmlearn.__version__}, numpy {np.__version__}")
    rng = np.random.default_rng(7)
    for tag, (ns, nc, nf) in {"A": (37, 4, 3), "B": (29, 2, 5), "C": (11, 3, 1)}.items():
        densities(tag, rng, ns, nc, nf)
        utils(tag, rng, ns, nc, nf)
        init(tag, rng, ns, nc, nf)
        for ct in TYPES:
            model(f"{tag} {ct}", rng, ct, ns, nc, nf, False)
            model(f"{tag} {ct} priors", rng, ct, ns, nc, nf, True)
    print(f"{len(FAILS)} failed" if FAILS else "all passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
