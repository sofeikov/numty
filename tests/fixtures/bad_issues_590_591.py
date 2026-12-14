"""Issues #590 and #591: errors that must still be caught."""
from typing import Generic, NamedTuple, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
J = TypeVar("J", bound=int)
L = TypeVar("L", bound=int)
P = TypeVar("P", bound=int)
Z = TypeVar("Z", bound=int)
M = TypeVar("M", bound=int)


def two(x: F64[N]) -> tuple[F64[K], F64[J]]:
    return x[x > 0], x[x < 0]


def bad_indexed_two(x: F64[N]) -> tuple[F64[K], F64[K]]:
    p = two(x)
    return p[0], p[1]


def degree(z: F64[Z], p: F64[P]) -> int:
    return p.shape[0] - z.shape[0]


def bad_pad_rank(z: F64[Z], p: F64[P]) -> F64[P, P]:
    d = degree(z, p)
    return np.concatenate((z, np.zeros(d)))


def bad_pad_mask(z: F64[Z], p: F64[P]) -> F64[P]:
    return np.concatenate((z, z[z > 0]))


class Res(NamedTuple, Generic[L]):
    a: F64["L+1"]
    b: F64[L]


def make_res(n: L) -> Res[L]:
    return Res(np.zeros(n + 1), np.zeros(n))


def bad_res_formula(m: P) -> F64[P]:
    r = make_res(m)
    return r.a


def take_col(z: F64[K, 1]) -> None:
    _ = z


def bad_union_rows(zs: F64[N, K] | F64[N, K, 1], ws: list[float]) -> None:
    for _, z1 in enumerate(zs):
        take_col(z1)
    for z2, _ in zip(zs, ws):
        take_col(z2)
    for z3 in iter(zs):
        take_col(z3)
    for z4 in list(zs):
        take_col(z4)


def bad_float_union_ops(r: F64[3] | float, d: float) -> None:
    out = np.zeros((4, 2))
    out[1, 0] = d * r
    e: F64[2] | float = r - r
    _ = e


def bad_linalg(
    a: F64[N, N],
    c: F64[N, N] | F64[1, 1],
    c_np: F64[N, N] | F64[P, P],
    k: int,
) -> None:
    x: F64[N, P] = np.linalg.inv(c)
    sq = np.zeros((k, k))
    y: F64[int] = np.linalg.inv(sq)
    _ = np.linalg.solve(c_np, a)
    _ = x, y


def bad_sliced_list(items: list[F64[N, K]]) -> F64[K]:
    return np.vstack(items[::-1])


def make_1d(n: M) -> F64[M]:
    return np.ones(n)


def bad_cumsum_int(i: int) -> None:
    k = make_1d(i)
    x: F64[int, int] = np.cumsum(k)
    _ = x


def bad_diff_runtime(x: F64[N], k: int) -> F64[N, N]:
    return np.diff(x, k)


def bad_list_zip_return(a: F64[N], b: F64[N]) -> F64[2, N]:
    return np.array(list(zip(a - 1.0, a + 1.0)))
