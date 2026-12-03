"""Compare clean.py against the installed python-control (0.10.2).

Runs every harness case through clean.py and through an adapter over
``control``, then a few extra randomized cases, and prints PASS / FAIL per
case. Exits non-zero on any failure.

``KNOWN_RELEASE_DIFFS`` lists the harness cases where the pinned upstream
commit (bfe9380, which clean.py follows) and the 0.10.2 release differ:

* ``acker``, ``acker_1d_B``: 0.10.2 returns ``K[-1, :]``, shape ``(n,)``;
  the pinned commit returns ``K[-1:, :]``, shape ``(1, n)``. The values
  are compared after reshaping.
* the ``refgain`` controller with integral action: 0.10.2 builds
  ``D = hstack([Kf, -K])`` with all ``n + ni`` columns of ``K`` and
  raises ``ControlDimension``; the pinned commit slices ``K[:, :n]``.
  These cases are printed as ``KNOWN`` and not compared.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import control
import numpy as np

HERE = Path(__file__).resolve().parent
KNOWN_RELEASE_DIFFS = {"acker", "acker_1d_B"}
RELEASE_BUG = "raises in 0.10.2"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clean = load(HERE / "clean.py", "statefbk_clean")
harness = load(HERE / "harness.py", "statefbk_harness")


def _lqr(A: Any, B: Any, Q: Any, R: Any, N: Any = None, *, integral_action: Any = None) -> Any:
    args = (A, B, Q, R) if N is None else (A, B, Q, R, N)
    kw = {} if integral_action is None else {"integral_action": integral_action}
    return control.lqr(*args, method="scipy", **kw)


def _dlqr(A: Any, B: Any, Q: Any, R: Any, N: Any = None, *, integral_action: Any = None) -> Any:
    args = (A, B, Q, R) if N is None else (A, B, Q, R, N)
    kw = {} if integral_action is None else {"integral_action": integral_action}
    return control.dlqr(*args, method="scipy", **kw)


def _plant(n: int, m: int) -> Any:
    return control.ss(-np.eye(n), np.ones((n, m)), np.eye(n), np.zeros((n, m)))


def _controller(K: Any, Ci: Any, n: int, m: int, pattern: str = "trajgen", Kf: Any = None,
                continuous: bool = True, kind: str = "linear") -> Any:
    plant = _plant(n, m)
    if not continuous:
        plant = control.ss(plant.A, plant.B, plant.C, plant.D, 1.0)
    kw: dict[str, Any] = {"controller_type": kind, "feedfwd_pattern": pattern}
    if Ci is not None:
        kw["integral_action"] = Ci
    if Kf is not None:
        kw["feedfwd_gain"] = Kf
    ctrl, _ = control.create_statefbk_iosystem(plant, K, **kw)
    return ctrl


def _linear_controller(K: Any, Ci: Any, n: int, m: int, pattern: str = "trajgen", Kf: Any = None,
                       continuous: bool = True) -> Any:
    try:
        ctrl = _controller(K, Ci, n, m, pattern, Kf, continuous)
    except control.exception.ControlDimension:
        if pattern == "refgain" and Ci is not None and np.shape(Kf) == (m, m):
            return RELEASE_BUG
        raise
    return ctrl.A, ctrl.B, ctrl.C, ctrl.D


def _control_update(Ci: Any, inputs: Any, n: int) -> Any:
    m = inputs.shape[0] - 2 * n
    K = np.zeros((m, n + Ci.shape[0]))
    ctrl = _controller(K, Ci, n, m, kind="nonlinear")
    return ctrl.dynamics(0.0, np.zeros(Ci.shape[0]), inputs)


def _control_output(K: Any, z: Any, inputs: Any, n: int, m: int) -> Any:
    ni = K.shape[1] - n
    Ci = np.ones((ni, n)) if ni else None
    ctrl = _controller(K, Ci, n, m, kind="nonlinear")
    return ctrl.output(0.0, z, inputs)


upstream = types.SimpleNamespace(
    ctrb=control.ctrb,
    obsv=control.obsv,
    place_acker=control.place_acker,
    lyap=lambda A, Q, C=None: control.lyap(A, Q, C, method="scipy"),
    dlyap=lambda A, Q: control.dlyap(A, Q, method="scipy"),
    care=lambda A, B, Q, R=None, S=None: control.care(A, B, Q, R, S, method="scipy"),
    dare=lambda A, B, Q, R, S=None: control.dare(A, B, Q, R, S, method="scipy"),
    lqr=_lqr,
    dlqr=_dlqr,
    control_update=_control_update,
    control_output=_control_output,
    linear_controller=_linear_controller,
)


def same(a: Any, b: Any, rtol: float = 1e-6, atol: float = 1e-8) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (list, tuple)):
        return (isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(same(x, y, rtol, atol) for x, y in zip(a, b)))
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.size == 0:
        return True
    return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def describe(a: Any) -> str:
    if isinstance(a, (list, tuple)):
        return "[" + ", ".join(describe(x) for x in a) + "]"
    if isinstance(a, str):
        return a
    return str(np.shape(a))


def extra(mod: Any) -> dict[str, object]:
    """Randomized cases with other size triples."""
    out: dict[str, object] = {}
    rng = np.random.default_rng(77)
    for n, m, p, ni in [(6, 3, 2, 2), (5, 1, 4, 1), (3, 2, 5, 1), (7, 4, 3, 2)]:
        tag = f"{n}_{m}_{p}_{ni}"
        A, B, C = harness._system(rng, n, m, p)
        Ad = 0.2 * A + np.eye(n)
        Q = harness._spd(rng, n)
        R = harness._spd(rng, m)
        Qa = harness._spd(rng, n + ni)
        N = 0.1 * rng.standard_normal((n, m))
        out[f"ctrb_{tag}"] = mod.ctrb(A, B)
        out[f"obsv_{tag}"] = mod.obsv(A, C, n - 1)
        out[f"lyap_{tag}"] = mod.lyap(A, Q)
        out[f"dlyap_{tag}"] = mod.dlyap(0.3 * A, Q)
        out[f"lqr_{tag}"] = harness._lqr(mod.lqr(A, B, Q, R, N))
        out[f"dlqr_{tag}"] = harness._lqr(mod.dlqr(Ad, B, Q, R, N))
        if ni <= m:
            Ci = C[:ni] if ni <= p else rng.standard_normal((ni, n))
            out[f"lqr_integral_{tag}"] = harness._lqr(mod.lqr(A, B, Qa, R, integral_action=Ci))
            out[f"dlqr_integral_{tag}"] = harness._lqr(mod.dlqr(Ad, B, Qa, R, integral_action=Ci))
            K = rng.standard_normal((m, n + ni))
            out[f"linear_{tag}"] = list(mod.linear_controller(K, Ci, n, m))
            out[f"refgain_{tag}"] = list(mod.linear_controller(K, Ci, n, m, "refgain", np.eye(m)))
            out[f"output_{tag}"] = mod.control_output(
                K, rng.standard_normal(ni), rng.standard_normal(2 * n + m), n, m)
    return out


def main() -> int:
    failures = 0
    total = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, fn in (("harness", harness.run), ("extra", extra)):
            ours = fn(clean)
            theirs = fn(upstream)
            for key in ours:
                total += 1
                a, b = ours[key], theirs[key]
                note = ""
                if key in KNOWN_RELEASE_DIFFS:
                    b = np.asarray(b).reshape(np.shape(a))
                    note = "  (0.10.2 shape differs, values compared)"
                if isinstance(b, list) and all(isinstance(c, str) for c in b) and "".join(b) == RELEASE_BUG:
                    print(f"KNOWN {label}:{key}  clean {describe(a)}  upstream {RELEASE_BUG}")
                    continue
                ok = same(a, b)
                if not ok:
                    failures += 1
                print(f"{'PASS' if ok else 'FAIL'} {label}:{key}  "
                      f"clean {describe(ours[key])}  upstream {describe(theirs[key])}{note}")
    print(f"{total - failures}/{total} PASS (control {control.__version__})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
