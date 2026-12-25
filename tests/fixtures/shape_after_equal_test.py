"""`x.shape` keeps its sizes after a test that it is another array's shape."""

from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def mse(pred: F64["n d"], target: F64["m k"]) -> float:
    if pred.shape != target.shape:
        raise ValueError("shapes differ")
    n = pred.shape[0]
    return float(((pred - target) ** 2).sum()) / n


def weighted(x: F64["n d"], w: F64["m k"]) -> F64["n d"]:
    n, d = x.shape
    if w.shape != (n, d):
        raise ValueError("w must have the shape of x")
    rows, cols = w.shape
    return x * w / rows


def pair(x: F64[N], y: F64[M]) -> dict[str, F64[N]]:
    if x.shape[-1] != y.shape[-1]:
        raise ValueError
    w = np.zeros(x.shape[-1])
    return {"w": w}


def revealed(x: F64[N, K], y: F64[M, N], u: F64[N] | F64[K], v: F64[M]) -> None:
    assert x.shape == y.shape
    reveal_type(x.shape)
    reveal_type(np.zeros(y.shape))
    for _ in range(2):
        if u.shape != v.shape:
            continue
        reveal_type(u.shape)


def still_narrowed(z: F64[int, int], x: F64[N, 3]) -> None:
    # `==` says more than a plain `int` does.
    if z.shape == x.shape:
        reveal_type(z.shape)


def wrong(x: F64[N], y: F64[M]) -> dict[str, F64[N]]:
    if x.shape[0] == y.shape[0]:
        print(np.zeros(x.shape) + np.ones(x.shape[0] + 2))
    return {"w": np.zeros(y.shape)}


if __name__ == "__main__":
    for n in (2, 5):
        a = np.ones((n, 3))
        print(mse(a, a), weighted(a, a).shape, pair(a[:, 0], a[:, 1])["w"].shape)
