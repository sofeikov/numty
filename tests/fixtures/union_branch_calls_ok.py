"""Two arrays changed in one branch: the members of the two unions pair place by place in a call."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def fit(X: F64[N, D], y: F64[N], skip: bool) -> F64[D]:
    if skip:
        X = X[1:]
        y = y[1:]
    np.append(X, y[:, None], axis=1)
    np.trapezoid(X, y, axis=0)
    X[y.argsort()]
    y.clip(X[:, 0], X[:, 1])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def solved(A: F64[N, N], b: F64[N], skip: bool) -> F64[int]:
    if skip:
        A = A[1:, 1:]
        b = b[1:]
    return np.linalg.solve(A, b)


def masked(X: F64[N, D], y: F64[N], m: "np.ndarray[tuple[N], np.dtype[np.bool_]] | None") -> F64[D]:
    if m is not None:
        X = X[m]
        y = y[m]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def corr(X: F64[N, D], bias: bool) -> F64[int, int]:
    if bias:
        X = np.column_stack([np.ones(len(X)), X])
    C = X.T @ X
    sd = np.sqrt(np.diag(C))
    return C / (sd[:, None] * sd[None, :])


rng = np.random.default_rng(0)
for size in ((9, 3), (8, 4)):
    for flag in (True, False):
        assert fit(rng.random(size), np.arange(float(size[0])), flag).shape == size[1:]
        assert corr(rng.random(size), flag).shape == (size[1] + flag,) * 2
        assert solved(rng.random((size[1], size[1])), np.ones(size[1]), flag).shape == (size[1] - flag,)
    assert masked(rng.random(size), np.ones(size[0]), np.arange(size[0]) > 0).shape == size[1:]
