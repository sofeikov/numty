"""np.polyfit(..., cov=True): the coefficients and their covariance."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def fit(x: np.ndarray[tuple[N], F], y: np.ndarray[tuple[N], F], ys: np.ndarray[tuple[N, K], F]) -> None:
    reveal_type(np.polyfit(x, y, 2, cov=True))
    reveal_type(np.polyfit(x, ys, 2, cov=True))
    reveal_type(np.polyfit(x, y, 1, cov="unscaled"))
    p, V = np.polyfit(x, y, 1, cov=True)
    reveal_type(np.sqrt(np.diag(V)))
    wrong = np.diag(V) @ np.ones(3)  # E: 2 vs 3


if __name__ == "__main__":
    x = np.arange(6.0)
    ys = np.ones((6, 4)) + x[:, None] ** 2
    p, V = np.polyfit(x, x**2, 2, cov=True)
    ps, Vs = np.polyfit(x, ys, 2, cov=True)
    pu, Vu = np.polyfit(x, x**2, 1, cov="unscaled")
    print(p.shape, V.shape, ps.shape, Vs.shape, pu.shape, Vu.shape)
