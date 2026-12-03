"""Compare clean.py against the installed scipy.stats (multinomial, dirichlet_multinomial, dirichlet).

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
spec = importlib.util.spec_from_file_location("multinomial_clean", HERE / "clean.py")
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


RS = np.random.RandomState
rng = np.random.default_rng(2468)
k, b, n_pts, draws = 4, 3, 5, 6
MN, DM, DIR = stats.multinomial, stats.dirichlet_multinomial, stats.dirichlet

p1 = rng.dirichlet(np.ones(k))
pb = rng.dirichlet(np.ones(k), size=b)
pbb = rng.dirichlet(np.ones(k), size=(2, b))
nb = np.array([7, 5, 9])
nbb = np.array([[7, 5, 9], [4, 6, 8]])
n0 = np.asarray(7)
x1 = RS(1).multinomial(7, p1)
xb = np.stack([RS(2 + i).multinomial(nb[i], pb[i]) for i in range(b)])
xbb = np.stack([[RS(9 + 3 * i + j).multinomial(nbb[i, j], pbb[i, j]) for j in range(b)] for i in range(2)])
xb_bad = xb.copy()
xb_bad[1, 0] += 1
pb_bad = pb.copy()
pb_bad[2] = [0.5, 0.6, -0.1, 0.0]
p_zero = np.array([0.5, 0.0, 0.5, 0.0])

# --- helpers
grid = np.array([[0.05, 0.5, 1.0, 2.5], [7.0, 9.99, 11.5, 4e3]])
case("_gammaln", lambda: clean._gammaln(grid), lambda: special.gammaln(grid))
case("_gammaln int", lambda: clean._gammaln(np.array([1, 2, 5, 9])), lambda: special.gammaln(np.array([1, 2, 5, 9])))
case("_gammaln as loggamma", lambda: clean._gammaln(grid), lambda: special.loggamma(grid))
xi, yf = np.array([[0, 1, 2], [3, 0, 5]]), np.array([[0.0, 0.5, 2.0], [1.5, 0.0, 0.25]])
case("_xlogy", lambda: clean._xlogy(xi, yf), lambda: special.xlogy(xi, yf))
ev = np.array([[0.0, 0.25, 1.0], [0.5, -0.1, 2.0]])
case("_entr", lambda: clean._entr(ev), lambda: special.entr(ev))
case("_psi", lambda: clean._psi(grid), lambda: special.psi(grid))
bx, bn = np.array([[0, 1, 5], [9, 3, 6]]), np.array([[5, 5, 5], [8, 8, 6]])
bp = np.array([[0.2, 0.2, 0.2], [0.7, 0.0, 1.0]])
case("_binom_pmf", lambda: clean._binom_pmf(bx, bn, bp), lambda: stats.binom.pmf(bx, bn, bp))
for label, v in (("2-D", grid), ("one value", np.array([[2.5]])), ("one row", grid[:1])):
    case(f"_squeeze_output {label}", lambda v=v: clean._squeeze_output(v), lambda v=v: mv._squeeze_output(v))
for label, r, c, bad in (("mask", np.array([1.0, 2.0, 3.0]), np.array([False, True, False]), -np.inf),
                         ("0-d true", np.asarray(1.5), np.asarray(True), np.nan),
                         ("0-d false", np.asarray(1.5), np.asarray(False), np.nan)):
    case(f"multinomial _checkresult {label}", lambda r=r, c=c, bad=bad: clean._checkresult(r.copy(), c, bad),
         lambda r=r, c=c, bad=bad: MN._checkresult(r.copy(), c, bad))

# --- dirichlet
alpha = np.array([0.8, 2.0, 3.5, 1.2])
xd = rng.dirichlet(alpha, size=n_pts).T
xz = xd.copy()
xz[0, 1], xz[1, 1] = 0.0, xd[0, 1] + xd[1, 1]
case("_dirichlet_check_parameters", lambda: clean._dirichlet_check_parameters(alpha),
     lambda: mv._dirichlet_check_parameters(alpha))
case("_dirichlet_check_parameters negative", lambda: clean._dirichlet_check_parameters(-alpha),
     lambda: mv._dirichlet_check_parameters(-alpha))
case("_lnB", lambda: clean._lnB(alpha), lambda: float(mv._lnB(alpha)))
DIRX: list[tuple[str, Any]] = [
    ("(k, n)", xd), ("(k-1, n)", xd[:-1]), ("(k,)", xd[:, 2]), ("(k-1,)", xd[:-1, 2]), ("points first", xd.T),
    ("off the simplex", xd * 0.9), ("zero where alpha < 1", xz), ("negative", -xd), ("(k-2, n)", xd[:-2]),
]
for label, q in DIRX:
    case(f"_dirichlet_check_input {label}", lambda q=q: clean._dirichlet_check_input(alpha, q),
         lambda q=q: mv._dirichlet_check_input(alpha, q))
    case(f"dirichlet logpdf {label}", lambda q=q: clean.dir_logpdf(q, alpha), lambda q=q: DIR.logpdf(q, alpha))
case("dirichlet _logpdf", lambda: clean.dir_logpdf_core(xd, alpha), lambda: DIR._logpdf(xd, alpha))
for stat in ("mean", "var", "cov", "entropy"):
    for label, a in (("4", alpha), ("1", alpha[:1])):
        case(f"dirichlet {stat}, k={label}", lambda stat=stat, a=a: getattr(clean, f"dir_{stat}")(a),
             lambda stat=stat, a=a: getattr(DIR, stat)(a))
case("dirichlet rvs", lambda: clean.dir_rvs(alpha, draws, RS(3)), lambda: DIR.rvs(alpha, size=draws, random_state=RS(3)))

# --- multinomial
NP: list[tuple[str, Any, Any]] = [
    ("batch 3", nb, pb), ("no batch", n0, p1), ("batch 2 x 3", nbb, pbb), ("bad p", nb, pb_bad),
    ("negative n", np.array([7, -1, 9]), pb), ("zeros in p", n0, p_zero),
]
for label, n, p in NP:
    case(f"multinomial _process_parameters {label}", lambda n=n, p=p: clean.mnom_process_parameters(n, p),
         lambda n=n, p=p: MN._process_parameters(n, p))
    for stat in ("mean", "cov", "entropy"):
        case(f"multinomial {stat} {label}", lambda stat=stat, n=n, p=p: getattr(clean, f"mnom_{stat}")(n, p),
             lambda stat=stat, n=n, p=p: getattr(MN, stat)(n, p))
XNP: list[tuple[str, Any, Any, Any]] = [
    ("batch 3", xb, nb, pb), ("no batch", x1, n0, p1), ("batch 2 x 3", xbb, nbb, pbb), ("bad x", xb_bad, nb, pb),
    ("bad p", xb, nb, pb_bad), ("no batch, bad x", x1 + 1, n0, p1), ("3 categories", xb[:, :3], nb, pb),
    ("zeros in p", np.array([3, 0, 4, 0]), n0, p_zero),
]
for label, x, n, p in XNP:
    case(f"multinomial _process_quantiles {label}", lambda x=x, n=n, p=p: clean.mnom_process_quantiles(x, n, p),
         lambda x=x, n=n, p=p: MN._process_quantiles(x, n, p))
    case(f"multinomial logpmf {label}", lambda x=x, n=n, p=p: clean.mnom_logpmf(x, n, p),
         lambda x=x, n=n, p=p: MN.logpmf(x, n, p))
case("multinomial _logpmf", lambda: clean.mnom_logpmf_core(xb, nb, pb), lambda: MN._logpmf(xb, nb, pb))
case("multinomial rvs", lambda: clean.mnom_rvs(7, p1, draws, RS(4)), lambda: MN.rvs(7, p1, draws, random_state=RS(4)))
case("multinomial rvs bad p", lambda: clean.mnom_rvs(7, pb_bad[2], draws, RS(4)),
     lambda: MN.rvs(7, pb_bad[2], draws, random_state=RS(4)))

# --- dirichlet_multinomial
ab = rng.uniform(0.5, 3.0, (b, k))
abb = rng.uniform(0.5, 3.0, (2, b, k))
AN: list[tuple[str, Any, Any]] = [("batch 3", ab, nb), ("no batch", ab[0], n0), ("batch 2 x 3", abb, nbb)]
for label, a, n in AN:
    case(f"dirichlet_multinomial check {label}", lambda a=a, n=n: clean._dm_check_parameters(a, n)[:3],
         lambda a=a, n=n: mv._dirichlet_multinomial_check_parameters(a, n))
    for stat in ("mean", "var", "cov"):
        case(f"dirichlet_multinomial {stat} {label}", lambda stat=stat, a=a, n=n: getattr(clean, f"dm_{stat}")(a, n),
             lambda stat=stat, a=a, n=n: getattr(DM, stat)(a, n))
for label, x, a, n in (("batch 3", xb, ab, nb), ("no batch", x1, ab[0], n0), ("batch 2 x 3", xbb, abb, nbb),
                       ("bad x", xb_bad, ab, nb), ("negative x", -xb, ab, nb), ("negative alpha", xb, -ab, nb),
                       ("negative n", xb, ab, -nb), ("3 categories", xb[:, :3], ab, nb)):
    case(f"dirichlet_multinomial check with x, {label}", lambda x=x, a=a, n=n: clean._dm_check_parameters(a, n, x),
         lambda x=x, a=a, n=n: mv._dirichlet_multinomial_check_parameters(a, n, x))
    case(f"dirichlet_multinomial logpmf {label}", lambda x=x, a=a, n=n: clean.dm_logpmf(x, a, n),
         lambda x=x, a=a, n=n: DM.logpmf(x, a, n))

if FAILED:
    print(f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("all cases PASS")
