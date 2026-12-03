"""Compare clean.py against the installed scipy.stats (matrix_normal, matrix_t).

Prints PASS or FAIL per case and exits non-zero on any failure.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import special, stats
from scipy.stats import _multivariate as mv

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("matrix_normal_clean", HERE / "clean.py")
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
rng = np.random.default_rng(4321)
m, n, b, b2, draws = 3, 5, 4, 2, 6
mean = rng.standard_normal((m, n))
rowcov, colcov = spd(rng, m), spd(rng, n)
rowdiag, coldiag = rng.uniform(0.5, 2.0, m), rng.uniform(0.5, 2.0, n)
X = rng.standard_normal((b, m, n))
X4 = rng.standard_normal((b, b2, m, n))
mean_t, row_t, col_t = rng.standard_normal((n, 2)), spd(rng, n), spd(rng, 2)
half = rng.standard_normal((n, 2))
sing = half @ half.T
mn, mt = stats.matrix_normal, stats.matrix_t

# --- helpers
for v in (np.array([1.0, 2.0, 3.0]), np.array([1.5])):
    case(f"_squeeze_output {v.shape}", lambda v=v: clean._squeeze_output(v), lambda v=v: mv._squeeze_output(v))
s = np.linalg.eigvalsh(rowcov)
case("_eigvalsh_to_eps", lambda: clean._eigvalsh_to_eps(s), lambda: mv._eigvalsh_to_eps(s))
case("_eigvalsh_to_eps rcond", lambda: clean._eigvalsh_to_eps(s, 1e-2, 1e-3), lambda: mv._eigvalsh_to_eps(s, 1e-2, 1e-3))
v4 = np.array([2.0, 1e-9, -4.0, 0.5])
case("_pinv_1d", lambda: clean._pinv_1d(v4, 1e-6), lambda: mv._pinv_1d(v4, 1e-6))
for a, d in ((4.25, 3), (2.0, 1), (7.5, 5)):
    case(f"_multigammaln({a}, {d})", lambda a=a, d=d: clean._multigammaln(a, d),
         lambda a=a, d=d: float(special.multigammaln(a, d)))

# --- PSD
case("PSD full rank", lambda: clean.PSD(rowcov), lambda: mv._PSD(rowcov), psd_view)
case("PSD singular", lambda: clean.PSD(sing), lambda: mv._PSD(sing), psd_view)
case("PSD cond", lambda: clean.PSD(colcov, cond=0.2), lambda: mv._PSD(colcov, cond=0.2), psd_view)
case("PSD singular not allowed", lambda: clean.PSD(sing, allow_singular=False),
     lambda: mv._PSD(sing, allow_singular=False), psd_view)
case("PSD negative", lambda: clean.PSD(-rowcov), lambda: mv._PSD(-rowcov), psd_view)
pts = np.vstack([(half @ rng.standard_normal((2, b))).T, rng.standard_normal((1, n))])
case("PSD._support_mask", lambda: clean.PSD(sing)._support_mask(pts), lambda: mv._PSD(sing)._support_mask(pts))

# --- matrix_normal
PARAMS: list[tuple[str, Any, Any, Any]] = [
    ("full", mean, rowcov, colcov),
    ("diagonal", mean, rowdiag, coldiag),
    ("scalar", mean, 2.0, 0.5),
    ("no mean", None, rowcov, coldiag),
    ("no mean, scalar rowcov", None, 2.0, colcov),
    ("rowcov of the column size", mean, colcov, colcov),
    ("colcov of the row size", mean, rowcov, rowcov),
    ("non-square rowcov", mean, mean, colcov),
    ("1-D mean", mean[0], rowcov, colcov),
]
for label, mu, rc, cc in PARAMS:
    case(f"mn _process_parameters {label}", lambda mu=mu, rc=rc, cc=cc: clean.mn_process_parameters(mu, rc, cc),
         lambda mu=mu, rc=rc, cc=cc: mn._process_parameters(mu, rc, cc))
for label, q in (("2-D", X[0]), ("3-D", X), ("transposed", X.transpose(0, 2, 1))):
    case(f"mn _process_quantiles {label}", lambda q=q: clean.mn_process_quantiles(q, (m, n)),
         lambda q=q: mn._process_quantiles(q, (m, n)))
pr, pc = mv._PSD(rowcov), mv._PSD(colcov)
case("mn _logpdf", lambda: clean.mn_logpdf_core((m, n), X, mean, pr.U, pr.log_pdet, pc.U, pc.log_pdet),
     lambda: mn._logpdf((m, n), X, mean, pr.U, pr.log_pdet, pc.U, pc.log_pdet))
for label, mu, rc, cc in PARAMS[:4]:
    case(f"mn logpdf {label}", lambda mu=mu, rc=rc, cc=cc: clean.mn_logpdf(X, mu, rc, cc),
         lambda mu=mu, rc=rc, cc=cc: mn.logpdf(X, mu, rc, cc))
    case(f"mn logpdf one point, {label}", lambda mu=mu, rc=rc, cc=cc: clean.mn_logpdf(X[1], mu, rc, cc),
         lambda mu=mu, rc=rc, cc=cc: mn.logpdf(X[1], mu, rc, cc))
    for size in (draws, 1):
        case(f"mn rvs size={size}, {label}",
             lambda mu=mu, rc=rc, cc=cc, size=size: clean.mn_rvs(mu, rc, cc, size, RS(5)),
             lambda mu=mu, rc=rc, cc=cc, size=size: mn.rvs(mu, rc, cc, size, random_state=RS(5)))
case("mn logpdf transposed X", lambda: clean.mn_logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov),
     lambda: mn.logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov))
case("mn logpdf singular rowcov", lambda: clean.mn_logpdf(X.transpose(0, 2, 1), None, sing, rowcov),
     lambda: mn.logpdf(X.transpose(0, 2, 1), None, sing, rowcov))
case("mn entropy", lambda: clean.mn_entropy(rowcov, colcov), lambda: mn.entropy(rowcov, colcov))

# --- matrix_t
for label, mu, rc, cc in PARAMS:
    for df in (4.5, None):
        case(f"mt _process_parameters {label}, df={df}",
             lambda mu=mu, rc=rc, cc=cc, df=df: clean.mt_process_parameters(mu, rc, cc, df),
             lambda mu=mu, rc=rc, cc=cc, df=df: mt._process_parameters(mu, rc, cc, df))
case("mt _process_parameters df <= 0", lambda: clean.mt_process_parameters(mean, rowcov, colcov, -1.0),
     lambda: mt._process_parameters(mean, rowcov, colcov, -1.0))
for label, q in (("2-D", X[0]), ("3-D", X), ("4-D", X4), ("transposed", X.transpose(0, 2, 1))):
    case(f"mt _process_quantiles {label}", lambda q=q: clean.mt_process_quantiles(q, (m, n)),
         lambda q=q: mt._process_quantiles(q, (m, n)))
for label, q in (("3-D", X), ("4-D", X4)):
    case(f"mt _logpdf {label}",
         lambda q=q: clean.mt_logpdf_core((m, n), q, mean, 4.5, pr.pinv, pc.pinv, pr.log_pdet, pc.log_pdet),
         lambda q=q: mt._logpdf((m, n), q, mean, 4.5, pr.pinv, pc.pinv, pr.log_pdet, pc.log_pdet))
for label, mu, rc, cc in PARAMS[:4]:
    case(f"mt logpdf {label}", lambda mu=mu, rc=rc, cc=cc: clean.mt_logpdf(X, mu, rc, cc, 4.5),
         lambda mu=mu, rc=rc, cc=cc: mt.logpdf(X, mu, rc, cc, 4.5))
    case(f"mt logpdf one point, {label}", lambda mu=mu, rc=rc, cc=cc: clean.mt_logpdf(X[2], mu, rc, cc, 2.0),
         lambda mu=mu, rc=rc, cc=cc: mt.logpdf(X[2], mu, rc, cc, 2.0))
    for size in (draws, 1):
        case(f"mt rvs size={size}, {label}",
             lambda mu=mu, rc=rc, cc=cc, size=size: clean.mt_rvs(mu, rc, cc, 4.5, size, RS(6)),
             lambda mu=mu, rc=rc, cc=cc, size=size: mt.rvs(mu, rc, cc, 4.5, size, random_state=RS(6)))
case("mt logpdf transposed X", lambda: clean.mt_logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov, 4.5),
     lambda: mt.logpdf(X.transpose(0, 2, 1), mean, rowcov, colcov, 4.5))
for size in (draws, 1):
    case(f"mt rvs tall (5 x 2) size={size}", lambda size=size: clean.mt_rvs(mean_t, row_t, col_t, 3.0, size, RS(7)),
         lambda size=size: mt.rvs(mean_t, row_t, col_t, 3.0, size, random_state=RS(7)))
    case(f"_cholesky_invwishart_rvs size={size}",
         lambda size=size: clean._cholesky_invwishart_rvs(4.5, colcov, size, RS(8)),
         lambda size=size: mv._cholesky_invwishart_rvs(4.5, colcov, size, RS(8)))
case("invwishart rvs", lambda: clean._invwishart_rvs(7.5, rowcov, draws, RS(9)),
     lambda: stats.invwishart.rvs(7.5, rowcov, draws, random_state=RS(9)))
case("invwishart rvs 1x1", lambda: clean._invwishart_rvs(3.5, np.array([[2.0]]), draws, RS(10)),
     lambda: stats.invwishart.rvs(3.5, np.array([[2.0]]), draws, random_state=RS(10)).reshape(draws, 1, 1))
case("invwishart _inv_standard_rvs", lambda: clean._inv_standard_rvs(draws, m, 7.5, RS(11)),
     lambda: stats.invwishart._inv_standard_rvs(draws, (draws,), m, 7.5, RS(11)))

if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all cases PASS")
