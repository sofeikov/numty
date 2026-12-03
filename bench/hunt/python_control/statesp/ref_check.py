"""Compare clean.py against the installed python-control (0.10.2).

Runs every harness case through clean.py and through an adapter over
``control``, then a few extra randomized MIMO cases, and prints
PASS / FAIL per case. Exits non-zero on any failure.

Harness cases that differ between the pinned upstream commit (bfe9380,
which clean.py follows) and the 0.10.2 release go in
``KNOWN_RELEASE_DIFFS``. The set is empty: none of the release
differences is in the extracted code paths.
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
KNOWN_RELEASE_DIFFS: set[str] = set()


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clean = load(HERE / "clean.py", "statesp_clean")
harness = load(HERE / "harness.py", "statesp_harness")


class _Sys:
    """Gives a control.StateSpace the few extra names clean.py has."""

    def __init__(self, sys: Any) -> None:
        self._sys = sys

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sys, name)

    @staticmethod
    def _unwrap(x: Any) -> Any:
        return x._sys if isinstance(x, _Sys) else x

    @staticmethod
    def _wrap(x: Any) -> Any:
        return _Sys(x) if isinstance(x, control.StateSpace) else x

    def __neg__(self) -> Any:
        return _Sys(-self._sys)

    def __add__(self, o: Any) -> Any:
        return self._wrap(self._sys + self._unwrap(o))

    def __radd__(self, o: Any) -> Any:
        return self._wrap(o + self._sys)

    def __sub__(self, o: Any) -> Any:
        return self._wrap(self._sys - self._unwrap(o))

    def __rsub__(self, o: Any) -> Any:
        return self._wrap(o - self._sys)

    def __mul__(self, o: Any) -> Any:
        return self._wrap(self._sys * self._unwrap(o))

    def __rmul__(self, o: Any) -> Any:
        return self._wrap(o * self._sys)

    __array_ufunc__ = None

    def __getitem__(self, key: Any) -> Any:
        return _Sys(self._sys[key])

    def __call__(self, x: Any, squeeze: Any = None) -> Any:
        return self._sys(x, squeeze=squeeze)

    def inverse(self) -> Any:
        return _Sys(self._sys ** -1)

    def horner(self, x: Any) -> Any:
        return self._sys.horner(x)

    def feedback(self, other: Any, sign: float = -1) -> Any:
        return _Sys(self._sys.feedback(self._unwrap(other), sign))

    def lft(self, other: Any, nu: int = -1, ny: int = -1) -> Any:
        return _Sys(self._sys.lft(self._unwrap(other), nu, ny))

    def append(self, other: Any) -> Any:
        return _Sys(self._sys.append(self._unwrap(other)))


def _upstream_ss(A: Any, B: Any, C: Any, D: Any, dt: Any = 0) -> Any:
    return _Sys(control.StateSpace(A, B, C, D, dt, remove_useless_states=False))


def _upstream_remove_useless(A: Any, B: Any, C: Any) -> Any:
    D = np.zeros((C.shape[0], B.shape[1]))
    s = control.StateSpace(A, B, C, D, remove_useless_states=True)
    return s.A, s.B, s.C


upstream = types.SimpleNamespace(ss=_upstream_ss, remove_useless_states=_upstream_remove_useless)


def same(a: Any, b: Any, rtol: float = 1e-7, atol: float = 1e-9) -> bool:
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
    """Randomized MIMO cases with other size triples."""
    out: dict[str, object] = {}
    rng = np.random.default_rng(99)
    for n, m, p in [(6, 3, 2), (5, 1, 4), (3, 4, 5), (1, 2, 3)]:
        tag = f"{n}_{m}_{p}"
        A, B, C, D = harness._system(rng, n, m, p)
        s = mod.ss(A, B, C, D)
        A2, B2, C2, D2 = harness._system(rng, n + 2, p, m)
        fb = mod.ss(A2, B2, C2, 0.2 * D2)
        x = 1j * np.linspace(0.2, 3.0, 7)
        out[f"horner_{tag}"] = s.horner(x)
        out[f"call_{tag}"] = s(x)
        out[f"dcgain_{tag}"] = s.dcgain()
        out[f"feedback_{tag}"] = harness._ss(s.feedback(fb))
        out[f"series_{tag}"] = harness._ss(s * fb)
        out[f"append_{tag}"] = harness._ss(s.append(fb))
        out[f"lft_{tag}"] = harness._ss(s.lft(fb))
        A3, B3, C3, D3 = harness._system(rng, n + 1, m, p)
        out[f"parallel_{tag}"] = harness._ss(s + mod.ss(A3, B3, C3, D3))
        out[f"getitem_{tag}"] = harness._ss(s[p - 1, :])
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
                ok = same(ours[key], theirs[key])
                if not ok and key in KNOWN_RELEASE_DIFFS:
                    print(f"KNOWN {label}:{key}")
                    continue
                if not ok:
                    failures += 1
                print(f"{'PASS' if ok else 'FAIL'} {label}:{key}  "
                      f"clean {describe(ours[key])}  upstream {describe(theirs[key])}")
    print(f"{total - failures}/{total} PASS (control {control.__version__})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
