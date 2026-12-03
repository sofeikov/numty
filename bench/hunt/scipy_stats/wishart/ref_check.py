"""Compare clean.py against the installed scipy.stats (wishart, invwishart).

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
spec = importlib.util.spec_from_file_location("wishart_clean", HERE / "clean.py")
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


RS = np.random.RandomState
rng = np.random.default_rng(1357)
d, n_pts, draws = 3, 5, 4
scale = spd(rng, d)
diag = rng.uniform(0.5, 2.0, d)
x = np.stack([spd(rng, d) for _ in range(n_pts)], axis=-1)
x1 = np.array([[[0.5, 1.5, 2.5, 3.5, 0.2]]])
df = 6.5
W, IW = stats.wishart, stats.invwishart

# --- helpers
for label, v in (("3-D", x), ("one value", np.array([[[1.5]]])), ("(1, 3, 1)", x[:1, :, :1])):
    case(f"_squeeze_output {label}", lambda v=v: clean._squeeze_output(v), lambda v=v: mv._squeeze_output(v))
for a, dd in ((4.25, 3), (2.0, 1), (7.5, 5)):
    case(f"_multigammaln({a}, {dd})", lambda a=a, dd=dd: clean._multigammaln(a, dd),
         lambda a=a, dd=dd: float(special.multigammaln(a, dd)))
pts = np.array([0.05, 0.3, 1.0, 2.5, 7.0, 9.99, 10.0, 40.0, 1e4])
case("_psi", lambda: clean._psi(pts), lambda: special.psi(pts))
case("_cholesky_logdet", lambda: clean._cholesky_logdet(scale), lambda: W._cholesky_logdet(scale))
for size in (draws, (draws,), (2, 6), ((1, 2), (3, 4))):
    case(f"_process_size {size}", lambda size=size: clean._process_size(size), lambda size=size: W._process_size(size))

# --- parameters and quantiles
for label, a, s in (("full", df, scale), ("diagonal", df, diag), ("scalar", 2.5, 2.0), ("defaults", None, None),
                    ("df None", None, scale), ("df too small", 1.5, scale), ("non-square", df, x[:, :2, 0]),
                    ("3-D scale", df, x)):
    case(f"_process_parameters {label}", lambda a=a, s=s: clean.w_process_parameters(a, s),
         lambda a=a, s=s: W._process_parameters(a, s))
for label, q, dd in (("3-D", x, d), ("2-D", x[:, :, 0], d), ("1-D", diag, d), ("0-D", 2.0, d), ("1-D, dim 1", diag, 1),
                     ("non-square", x[:, :2, :], d), ("points first", np.moveaxis(x, -1, 0), d),
                     ("4-D", x[..., np.newaxis], d)):
    case(f"_process_quantiles {label}", lambda q=q, dd=dd: clean.w_process_quantiles(q, dd),
         lambda q=q, dd=dd: W._process_quantiles(q, dd))

# --- both distributions
C, logdet = W._cholesky_logdet(scale)
case("wishart _logpdf", lambda: clean.w_logpdf_core(x, d, df, scale, logdet, C),
     lambda: W._logpdf(x, d, df, scale, logdet, C))
case("invwishart _logpdf", lambda: clean.iw_logpdf_core(x, d, df, logdet, C),
     lambda: IW._logpdf(x, d, df, logdet, C))
for p, dist in (("w", W), ("iw", IW)):
    name = "wishart" if p == "w" else "invwishart"
    f: Callable[..., Any] = getattr(clean, f"{p}_logpdf")
    for label, q, a, s in (("3-D", x, df, scale), ("one matrix", x[:, :, 1], df, scale), ("diagonal scale", x, df, diag),
                           ("diagonal x", diag, df, scale), ("1 x 1", x1, 2.5, 2.0),
                           ("points first", np.moveaxis(x, -1, 0), df, scale)):
        case(f"{name} logpdf {label}", lambda f=f, q=q, a=a, s=s: f(q, a, s),
             lambda dist=dist, q=q, a=a, s=s: dist.logpdf(q, a, s))
    for stat in ("mean", "mode", "var", "entropy"):
        g: Callable[..., Any] = getattr(clean, f"{p}_{stat}")
        for label, a, s in (("full", df, scale), ("low df", 3.5, scale), ("1 x 1", 7.5, 2.0), ("diagonal", df, diag)):
            case(f"{name} {stat} {label}", lambda g=g, a=a, s=s: g(a, s),
                 lambda dist=dist, stat=stat, a=a, s=s: getattr(dist, stat)(a, s))
    r: Callable[..., Any] = getattr(clean, f"{p}_rvs")
    for label, a, s, size in (("size 4", df, scale, draws), ("size (4,)", df, scale, (draws,)),
                              ("size (2, 6)", df, scale, (2, 6)), ("size 1", df, diag, 1), ("1 x 1", 2.5, 2.0, draws)):
        case(f"{name} rvs {label}", lambda r=r, a=a, s=s, size=size: r(a, s, size, RS(3)),
             lambda dist=dist, a=a, s=s, size=size: dist.rvs(a, s, size, random_state=RS(3)))
    core: Callable[..., Any] = getattr(clean, f"{p}_rvs_core")
    for n, shape in ((draws, (draws,)), (12, (2, 6))):
        case(f"{name} _rvs shape {shape}", lambda core=core, n=n, shape=shape: core(n, shape, d, df, C, RS(4)),
             lambda dist=dist, n=n, shape=shape: dist._rvs(n, shape, d, df, C, RS(4)))
for n, shape in ((draws, (draws,)), (12, (2, 6))):
    case(f"wishart _standard_rvs shape {shape}", lambda n=n, shape=shape: clean.w_standard_rvs(n, shape, d, df, RS(5)),
         lambda n=n, shape=shape: W._standard_rvs(n, shape, d, df, RS(5)))
    case(f"invwishart _inv_standard_rvs shape {shape}",
         lambda n=n, shape=shape: clean.iw_inv_standard_rvs(n, shape, d, df, RS(6)),
         lambda n=n, shape=shape: IW._inv_standard_rvs(n, shape, d, df, RS(6)))

if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all cases PASS")
