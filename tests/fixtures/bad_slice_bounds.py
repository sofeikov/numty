"""Bounds past the end or counted from the end, with a size that does not fit what they give."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def step(x: F64[N]) -> F64["N-1"]:
    n = len(x)
    return x[: n + 1] - x[:-1]  # E: N against N-1


def valid(x: F64[N], w: F64[K]) -> F64["N-K+2"]:
    k = len(w)
    return np.convolve(x, w)[k - 1 : 1 - k]  # E: one element less


def lags(y: F64[N]) -> F64["N 3"]:
    n = len(y)
    return np.stack([y[-k - 1 : n - k - 1] for k in range(3)], axis=1)  # E: (0, 3)


def tail(x: F64[N], w: F64[K]) -> F64["K+1"]:
    return x[-len(w) :]  # E: one element less


def whole(x: F64[N], w: F64[K]) -> None:
    n = len(x)
    y = np.concatenate([w, x])[-n:]
    y - x[1:]  # E: N against N-1


if __name__ == "__main__":
    for run in (lambda: step(np.ones(5)), lambda: whole(np.ones(5), np.ones(3))):
        try:
            run()
        except ValueError:
            print("ValueError")
    print(valid(np.ones(8), np.ones(3)).shape, lags(np.ones(8)).shape, tail(np.ones(8), np.ones(3)).shape)
