"""np.zeros and its siblings read `max(len(x), 3)` as one size, not as a union of two."""

from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def at_least(x: F64[N]) -> F64["max(N,3)"]:
    return np.zeros(max(len(x), 3))


def at_most(x: F64[N]) -> F64["min(N,3)"]:
    return np.ones(min(x.shape[0], 3))


def rows(x: F64[N]) -> F64["max(N,1) 2"]:
    return np.empty((max(1, len(x)), 2))


def never_negative(k: K) -> None:
    reveal_type(np.zeros(max(k, -1)))
    reveal_type(np.zeros((max(k, -1), 2)))
    reveal_type(np.full(max(-1, k), 1.0))
    reveal_type(np.random.default_rng(0).normal(size=(max(k, -1), 2)))


def members(k: K, u: F64[N, N] | F64[0, 0]) -> None:
    # A union of sizes is still one array for each.
    reveal_type(np.zeros((u.shape[0], 3)))


def wrong(x: F64[N], k: K) -> F64[N]:
    np.zeros(min(k, -1))
    np.zeros((min(k, -1), 2))
    return np.zeros(max(len(x), 3))


if __name__ == "__main__":
    for n in (0, 1, 5):
        v = np.ones(n)
        print(at_least(v).shape, at_most(v).shape, rows(v).shape, np.zeros(max(n, -1)).shape)
    try:
        wrong(np.ones(3), 2)
    except ValueError:
        print("ValueError")
