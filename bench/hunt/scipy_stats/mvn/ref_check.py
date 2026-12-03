"""Compare clean.py against the installed scipy.stats (multivariate_normal, multivariate_t, Covariance).

Prints PASS or FAIL per case and exits non-zero on any failure.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats
from scipy.stats import _covariance
from scipy.stats import _multivariate as mv

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mvn_clean", HERE / "clean.py")
assert spec is not None and spec.loader is not None
clean: Any = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)

warnings.simplefilter("ignore")

FAILED: list[str] = []


def same(x: Any, y: Any, path: str = "") -> None:
    if isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
        if len(x) != len(y):
            raise AssertionError(f"{path}: length {len(x)} vs {len(y)}")
        for i, (a, b) in enumerate(zip(x, y)):
            same(a, b, f"{path}[{i}]")
        return
    xa, ya = np.asarray(x), np.asarray(y)
    if xa.shape != ya.shape:
        raise AssertionError(f"{path}: shape {xa.shape} vs {ya.shape}")
    if isinstance(x, np.ndarray) != isinstance(y, np.ndarray):
        raise AssertionError(f"{path}: type {type(x).__name__} vs {type(y).__name__}")
    if xa.dtype.kind in "fc" or ya.dtype.kind in "fc":
        if not np.allclose(xa, ya, rtol=1e-9, atol=1e-11, equal_nan=True):
            raise AssertionError(f"{path}: values differ\n{xa}\n{ya}")
    elif not np.array_equal(xa, ya):
        raise AssertionError(f"{path}: values differ\n{xa}\n{ya}")


def case(name: str, ours: Callable[[], Any], ref: Callable[[], Any],
         post: Callable[[Any], Any] = lambda v: v) -> None:
    try:
        try:
            r = ("ok", post(ref()))
        except Exception as e:  # noqa: BLE001
            r = ("raise", type(e).__name__)
        try:
            o = ("ok", post(ours()))
        except Exception as e:  # noqa: BLE001
            o = ("raise", type(e).__name__)
        if r[0] != o[0]:
            raise AssertionError(f"upstream {r}, clean {o}")
        if r[0] == "raise":
            if r[1] != o[1]:
                raise AssertionError(f"upstream raises {r[1]}, clean raises {o[1]}")
        else:
            same(o[1], r[1])
        print(f"PASS {name}" + (f" (both raise {r[1]})" if r[0] == "raise" else ""))
    except AssertionError as e:
        FAILED.append(name)
        print(f"FAIL {name}: {e}")


def spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def psd_view(p: Any) -> tuple[Any, ...]:
    """What does not depend on the sign or order of the eigenvectors."""
    return (p.U @ p.U.T, p.pinv, p.V @ p.V.T, p.V.shape, int(p.rank), float(p.log_pdet), float(p.eps))


RS = np.random.RandomState
rng = np.random.default_rng(8642)
d, n_pts, draws = 4, 6, 5
mean = rng.standard_normal(d)
cov = spd(rng, d)
diag = rng.uniform(0.5, 2.0, d)
x = rng.standard_normal((n_pts, d))
low = rng.standard_normal((d, 3))
sing = low @ low.T
xs = np.vstack([(low @ rng.standard_normal((3, n_pts - 1))).T, rng.standard_normal((1, d))])
keep = np.array([2, -4])
mvn, mvt = stats.multivariate_normal, stats.multivariate_t
Cov = stats.Covariance

# --- helpers
for label, v in (("2-D", x), ("one row", x[:1]), ("one column", x[:, :1]), ("one value", np.array([1.5]))):
    case(f"_squeeze_output {label}", lambda v=v: clean._squeeze_output(v), lambda v=v: mv._squeeze_output(v))
for label, dims in (("mixed signs", np.array([0, -1, 2])), ("duplicate", np.array([1, -3])),
                    ("out of range", np.array([1, 4])), ("empty", np.zeros(0, dtype=np.int64)),
                    ("float", np.array([1.0, 2.0]))):
    case(f"_validate_marginal_input {label}", lambda dims=dims: clean._validate_marginal_input(dims, d),
         lambda dims=dims: mv._validate_marginal_input(dims, d))
case("PSD full rank", lambda: clean.PSD(cov), lambda: mv._PSD(cov), psd_view)
case("PSD singular", lambda: clean.PSD(sing), lambda: mv._PSD(sing), psd_view)
case("PSD._support_mask", lambda: clean.PSD(sing)._support_mask(xs), lambda: mv._PSD(sing)._support_mask(xs))

# --- Covariance classes
w, v = np.linalg.eigh(cov)
chol = np.linalg.cholesky(cov)
diag0 = diag.copy()
diag0[1] = 0.0
w0 = w.copy()
w0[0] = 0.0
prec = np.linalg.inv(cov)
PAIRS: dict[str, tuple[Callable[[], Any], Callable[[], Any]]] = {
    "precision": (lambda: clean.CovViaPrecision(prec), lambda: Cov.from_precision(prec)),
    "precision+cov": (lambda: clean.CovViaPrecision(prec, cov), lambda: Cov.from_precision(prec, cov)),
    "diagonal": (lambda: clean.CovViaDiagonal(diag), lambda: Cov.from_diagonal(diag)),
    "diagonal with a zero": (lambda: clean.CovViaDiagonal(diag0), lambda: Cov.from_diagonal(diag0)),
    "cholesky": (lambda: clean.CovViaCholesky(chol), lambda: Cov.from_cholesky(chol)),
    "eigen": (lambda: clean.CovViaEigendecomposition((w, v)), lambda: Cov.from_eigendecomposition((w, v))),
    "eigen with a zero": (lambda: clean.CovViaEigendecomposition((w0, v)),
                          lambda: Cov.from_eigendecomposition((w0, v))),
}
for label, (ours, ref) in PAIRS.items():
    for xl, q in (("2-D", x), ("1-D", x[0])):
        case(f"Covariance {label}: whiten {xl}", lambda ours=ours, q=q: ours().whiten(q),
             lambda ref=ref, q=q: ref().whiten(q))
        case(f"Covariance {label}: colorize {xl}", lambda ours=ours, q=q: ours().colorize(q),
             lambda ref=ref, q=q: ref().colorize(q))
    case(f"Covariance {label}: log_pdet, rank, shape, covariance",
         lambda ours=ours: (ours().log_pdet, ours().rank, ours().shape, ours().covariance),
         lambda ref=ref: (ref().log_pdet, ref().rank, ref().shape, ref().covariance))
case("Covariance diagonal: _support_mask", lambda: clean.CovViaDiagonal(diag0)._support_mask(x * (diag0 > 0)),
     lambda: Cov.from_diagonal(diag0)._support_mask(x * (diag0 > 0)))
case("Covariance diagonal: _support_mask outside", lambda: clean.CovViaDiagonal(diag0)._support_mask(x),
     lambda: Cov.from_diagonal(diag0)._support_mask(x))
case("Covariance eigen: _support_mask", lambda: clean.CovViaEigendecomposition((w0, v))._support_mask(x),
     lambda: Cov.from_eigendecomposition((w0, v))._support_mask(x))
case("Covariance PSD: whiten norms", lambda: np.sum(clean.CovViaPSD(clean.PSD(cov)).whiten(x) ** 2, axis=-1),
     lambda: np.sum(_covariance.CovViaPSD(mv._PSD(cov)).whiten(x) ** 2, axis=-1))
case("Covariance precision: shape mismatch", lambda: clean.CovViaPrecision(prec, cov[:3, :3]),
     lambda: Cov.from_precision(prec, cov[:3, :3]))


# --- multivariate_normal
def view(t: Any) -> Any:
    dd, m, c = t
    return dd, m, c.covariance, c.rank, c.log_pdet


PARAMS: list[tuple[str, Any, Any]] = [
    ("full", mean, cov),
    ("diagonal", mean, diag),
    ("scalar", mean, 2.5),
    ("no mean", None, cov),
    ("defaults", None, 1.0),
    ("no mean, diagonal", None, diag),
    ("short mean", mean[:3], cov),
    ("non-square cov", mean, x),
    ("3-D cov", mean, np.zeros((d, d, d))),
]
for label, mu, c in PARAMS:
    case(f"mvn _process_parameters {label}", lambda mu=mu, c=c: clean.mvn_process_parameters(mu, c),
         lambda mu=mu, c=c: mvn._process_parameters(mu, c), view)
    case(f"mvn _process_parameters_psd {label}", lambda mu=mu, c=c: clean.mvn_process_parameters_psd(mu, c),
         lambda mu=mu, c=c: mvn._process_parameters_psd(None, mu, c))
case("mvn _process_parameters singular not allowed", lambda: clean.mvn_process_parameters(mean, sing, False),
     lambda: mvn._process_parameters(mean, sing, False), view)
for label, (ours, ref) in PAIRS.items():
    for ml, mu in (("mean", mean), ("no mean", None), ("short mean", mean[:3])):
        case(f"mvn _process_parameters Covariance {label}, {ml}",
             lambda ours=ours, mu=mu: clean.mvn_process_parameters(mu, ours()),
             lambda ref=ref, mu=mu: mvn._process_parameters(mu, ref()), view)
for label, q, dd in (("1-D", x[0], d), ("2-D", x, d), ("1-D, dim 1", x[:, 0], 1)):
    case(f"mvn _process_quantiles {label}", lambda q=q, dd=dd: clean.mvn_process_quantiles(q, dd),
         lambda q=q, dd=dd: mvn._process_quantiles(q, dd))
for label, mu, c in PARAMS[:4]:
    case(f"mvn logpdf {label}", lambda mu=mu, c=c: clean.mvn_logpdf(x, mu, c), lambda mu=mu, c=c: mvn.logpdf(x, mu, c))
    case(f"mvn logpdf one point, {label}", lambda mu=mu, c=c: clean.mvn_logpdf(x[0], mu, c),
         lambda mu=mu, c=c: mvn.logpdf(x[0], mu, c))
    case(f"mvn entropy {label}", lambda mu=mu, c=c: clean.mvn_entropy(mu, c), lambda mu=mu, c=c: mvn.entropy(mu, c))
    for size in (draws, 1):
        case(f"mvn rvs size={size}, {label}", lambda mu=mu, c=c, size=size: clean.mvn_rvs(mu, c, size, RS(3)),
             lambda mu=mu, c=c, size=size: mvn.rvs(mu, c, size, random_state=RS(3)))
case("mvn logpdf singular", lambda: clean.mvn_logpdf(xs, None, sing, True),
     lambda: mvn.logpdf(xs, None, sing, allow_singular=True))
case("mvn logpdf singular not allowed", lambda: clean.mvn_logpdf(xs, None, sing),
     lambda: mvn.logpdf(xs, None, sing))
case("mvn logpdf 3 columns", lambda: clean.mvn_logpdf(x[:, :3], mean, cov), lambda: mvn.logpdf(x[:, :3], mean, cov))
for label, (ours, ref) in PAIRS.items():
    case(f"mvn logpdf Covariance {label}", lambda ours=ours: clean.mvn_logpdf(x, mean, ours()),
         lambda ref=ref: mvn.logpdf(x, mean, ref()))
    case(f"mvn entropy Covariance {label}", lambda ours=ours: clean.mvn_entropy(None, ours()),
         lambda ref=ref: mvn.entropy(None, ref()))
    case(f"mvn rvs Covariance {label}", lambda ours=ours: clean.mvn_rvs(mean, ours(), draws, RS(4)),
         lambda ref=ref: mvn.rvs(mean, ref(), draws, random_state=RS(4)))
    case(f"mvn marginal Covariance {label}", lambda ours=ours: clean.mvn_marginal(keep, mean, ours()),
         lambda ref=ref: (lambda f: (f.mean, f.cov))(mvn.marginal(keep, mean, ref())))
for label, kw in (("free", {}), ("fix_mean", {"fix_mean": mean}), ("fix_cov", {"fix_cov": cov}),
                  ("short fix_mean", {"fix_mean": mean[:3]}), ("negative fix_cov", {"fix_cov": -cov}),
                  ("wrong fix_cov", {"fix_cov": cov[:3, :3]})):
    case(f"mvn fit {label}", lambda kw=kw: clean.mvn_fit(x, **kw), lambda kw=kw: mvn.fit(x, **kw))
case("mvn marginal", lambda: clean.mvn_marginal(keep, mean, cov),
     lambda: (lambda f: (f.mean, f.cov))(mvn.marginal(keep, mean, cov)))

# --- multivariate_t
TPARAMS: list[tuple[str, Any, Any, Any]] = [
    ("full", mean, cov, 3.5),
    ("diagonal, df None", mean, diag, None),
    ("scalar", mean, 2.5, 1.0),
    ("no loc", None, cov, 2.0),
    ("no shape", mean, None, 2.0),
    ("defaults", None, None, 2.0),
    ("df inf", mean, cov, np.inf),
    ("non-square shape", mean, x, 2.0),
    ("short loc", mean[:3], cov, 2.0),
    ("df 0", mean, cov, 0.0),
    ("df nan", mean, cov, np.nan),
]
for label, mu, c, df in TPARAMS:
    case(f"mvt _process_parameters {label}", lambda mu=mu, c=c, df=df: clean.mvt_process_parameters(mu, c, df),
         lambda mu=mu, c=c, df=df: mvt._process_parameters(mu, c, df))
for label, mu, c, df in (TPARAMS[0], TPARAMS[1], TPARAMS[2], TPARAMS[3], TPARAMS[6]):
    case(f"mvt logpdf {label}", lambda mu=mu, c=c, df=df: clean.mvt_logpdf(x, mu, c, df),
         lambda mu=mu, c=c, df=df: mvt.logpdf(x, mu, c, df))
    case(f"mvt logpdf one point, {label}", lambda mu=mu, c=c, df=df: clean.mvt_logpdf(x[0], mu, c, df),
         lambda mu=mu, c=c, df=df: mvt.logpdf(x[0], mu, c, df))
    for size in (draws, 1):
        case(f"mvt rvs size={size}, {label}", lambda mu=mu, c=c, df=df, size=size: clean.mvt_rvs(mu, c, df, size, RS(5)),
             lambda mu=mu, c=c, df=df, size=size: mvt.rvs(mu, c, df, size, random_state=RS(5)))
case("mvt logpdf singular", lambda: clean.mvt_logpdf(xs, mean, sing, 3.5), lambda: mvt.logpdf(xs, mean, sing, 3.5))
case("mvt marginal", lambda: clean.mvt_marginal(keep, mean, cov, 3.5),
     lambda: (lambda f: (f.loc, f.shape, f.df))(mvt.marginal(keep, mean, cov, 3.5)))

if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all cases PASS")
