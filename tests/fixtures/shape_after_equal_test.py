"""`x.shape` keeps its sizes after a test that it is another array's shape."""

from dataclasses import dataclass
from typing import Generic, TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
D = TypeVar("D", bound=int)


@dataclass
class Both(Generic[N]):
    one: F64[N]
    other: F64[N]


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


def like_other(g: F64[M, K], w: F64["n d"]) -> tuple[F64["n d"], int]:
    if g.shape != w.shape:
        raise ValueError
    m = np.zeros(g.shape)
    return m, 1


def fitted(x: F64["n d"], y: F64[M]) -> tuple[F64["d"], F64[M]]:
    if x.shape[0] != y.shape[0]:
        raise ValueError
    w, r = np.zeros(x.shape[1]), np.zeros(x.shape[0])
    for _ in range(2):
        r = y - x @ w
    return w, r


def held(x: F64[N], y: F64[M], flag: bool) -> tuple[dict[str, F64[M]], list[F64[N]], Both[M], F64[M], M]:
    if x.shape[0] != y.shape[0]:
        raise ValueError
    r = y if flag else np.zeros(x.shape[0])
    of_x = np.zeros(x.shape[0])
    declared: F64[M] = r
    return {"w": np.ones(x.shape[0]), "r": r}, [of_x, x], Both(np.zeros(x.shape[0]), declared), r, x.shape[0]


def shape_of(x: F64[N, K], y: F64[M, D]) -> tuple[M, D]:
    assert x.shape == y.shape
    return x.shape


def untested(x: F64[N, K], y: F64[M]) -> tuple[F64[M], F64[M]]:
    if x.shape[0] != y.shape[0]:
        raise ValueError
    w = np.zeros(x.shape[1])
    return np.zeros(x.shape[0]), w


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
        print(like_other(a, a)[0].shape, fitted(a, a[:, 0])[1].shape, held(a[:, 0], a[:, 1], False)[4], shape_of(a, a))
