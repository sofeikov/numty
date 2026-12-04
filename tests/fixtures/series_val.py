"""numpy.polynomial's polyval, chebval and the rest: c.shape[1:] + x.shape."""
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.polynomial import chebyshev, laguerre, polynomial
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def evaluate(
    v: np.ndarray[tuple[N], F],
    a: np.ndarray[tuple[K, N], F],
    c: np.ndarray[tuple[Literal[3], K], F],
    s: np.ndarray[tuple[N], np.dtype[np.float32]],
    z: np.ndarray[tuple[N], np.dtype[np.complex128]],
) -> None:
    reveal_type(polynomial.polyval(v, [1.0, 2.0]))
    reveal_type(chebyshev.chebval(a, [1, 2, 3]))
    reveal_type(polynomial.polyval(v, c))
    reveal_type(laguerre.lagval(s, [1.0]))
    reveal_type(polynomial.polyval(s, np.ones(2, dtype=np.float32)))
    reveal_type(np.polynomial.hermite.hermval(z, [1.0]))
    reveal_type(polynomial.polyval(np.ones(()), [1.0, 2.0]))
    reveal_type(polynomial.polyval(v, c, tensor=False))
    reveal_type(polynomial.polyval(0.5, [1.0, 2.0]))
    bad = polynomial.polyval(np.ones(5), np.ones((3, 2))) + np.ones((5, 2))  # E: 5 vs 2


if __name__ == "__main__":
    v = np.linspace(0.0, 1.0, 4)
    a = np.ones((2, 4))
    c = np.ones((3, 2))
    r: list[np.ndarray[Any, Any]] = [
        polynomial.polyval(v, [1.0, 2.0]),
        chebyshev.chebval(a, [1, 2, 3]),
        polynomial.polyval(v, c),
        laguerre.lagval(v.astype(np.float32), [1.0]),
        polynomial.polyval(v.astype(np.float32), np.ones(2, dtype=np.float32)),
        np.polynomial.hermite.hermval(v + 0j, [1.0]),
    ]
    print(*(f"{x.shape} {x.dtype}" for x in r), type(polynomial.polyval(np.ones(()), [1.0, 2.0])).__name__)
