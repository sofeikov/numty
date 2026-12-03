"""Compare clean.py against the installed python-control (0.10.2).

Runs every harness case through clean.py and through an adapter over
``control``, then a few extra randomized MIMO cases, and prints
PASS / FAIL per case. Exits non-zero on any failure.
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


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clean = load(HERE / "clean.py", "timeresp_clean")
harness = load(HERE / "harness.py", "timeresp_harness")


def _ss(A: Any, B: Any, C: Any, D: Any, dt: Any = 0) -> Any:
    return control.StateSpace(A, B, C, D, dt, remove_useless_states=False)


def _forced(sys: Any, T: Any = None, U: Any = 0.0, X0: Any = 0.0, transpose: bool = False,
            return_x: bool = False, squeeze: Any = None) -> Any:
    return control.forced_response(sys, T, U, X0, transpose=transpose, squeeze=squeeze)


def _step(sys: Any, T: Any, X0: Any = 0.0, input: Any = None, output: Any = None,
          transpose: bool = False, return_x: bool = False, squeeze: Any = None) -> Any:
    return control.step_response(sys, T, X0, input_indices=input, output_indices=output,
                                 transpose=transpose, squeeze=squeeze)


def _initial(sys: Any, T: Any, X0: Any = 0.0, output: Any = None, transpose: bool = False,
             return_x: bool = False, squeeze: Any = None) -> Any:
    return control.initial_response(sys, T, X0, output_indices=output, transpose=transpose,
                                    squeeze=squeeze)


def _impulse(sys: Any, T: Any, input: Any = None, output: Any = None, transpose: bool = False,
             return_x: bool = False, squeeze: Any = None) -> Any:
    return control.impulse_response(sys, T, input_indices=input, output_indices=output,
                                    transpose=transpose, squeeze=squeeze)


upstream = types.SimpleNamespace(
    StateSpace=_ss,
    forced_response=_forced,
    step_response=_step,
    initial_response=_initial,
    impulse_response=_impulse,
)


def same(a: Any, b: Any, rtol: float = 1e-6, atol: float = 1e-8) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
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
    rng = np.random.default_rng(55)
    for n, m, p, nt in [(6, 3, 2, 17), (5, 1, 4, 9), (3, 4, 5, 13), (1, 2, 3, 7)]:
        tag = f"{n}_{m}_{p}_{nt}"
        A, B, C, D = harness._system(rng, n, m, p)
        s = mod.StateSpace(A, B, C, D)
        d = mod.StateSpace(0.2 * A + np.eye(n), B, C, D, 0.5)
        T = np.linspace(0.0, 2.0, nt)
        Td = 0.5 * np.arange(nt)
        U = rng.standard_normal((m, nt))
        x0 = rng.standard_normal(n)
        out[f"forced_{tag}"] = harness._resp(mod.forced_response(s, T, U, x0))
        out[f"dforced_{tag}"] = harness._resp(mod.forced_response(d, Td, U, x0))
        out[f"ddecim_{tag}"] = harness._resp(mod.forced_response(d, 3 * Td, U, x0))
        out[f"step_{tag}"] = harness._resp(mod.step_response(s, T))
        out[f"dstep_{tag}"] = harness._resp(mod.step_response(d, Td))
        out[f"step_sq_{tag}"] = harness._resp(mod.step_response(s, T, squeeze=True))
        out[f"impulse_{tag}"] = harness._resp(mod.impulse_response(s, T))
        out[f"dimpulse_{tag}"] = harness._resp(mod.impulse_response(d, Td, input=m - 1))
        out[f"initial_{tag}"] = harness._resp(mod.initial_response(s, T, x0, output=p - 1))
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
                if not ok:
                    failures += 1
                print(f"{'PASS' if ok else 'FAIL'} {label}:{key}  "
                      f"clean {describe(ours[key])}  upstream {describe(theirs[key])}")
    print(f"{total - failures}/{total} PASS (control {control.__version__})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
