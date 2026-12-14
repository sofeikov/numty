"""Issues #590 and #591: free-name tuples, helper sizes, generic NamedTuples, local/sliced/family lists, union rows/ops/linalg/asarray, diff/cumsum/flip/list(zip)."""
from typing import Generic, NamedTuple, TypeVar, overload, reveal_type

import numpy as np

from numty import F64, I64, Floating, Integer

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
J = TypeVar("J", bound=int)
L = TypeVar("L", bound=int)
P = TypeVar("P", bound=int)
Z = TypeVar("Z", bound=int)
S = TypeVar("S", bound=int)
M = TypeVar("M", bound=int)


# --- #590.1: Free-name tuples under union returns, union items, and indexed locals ---
def pick(x: F64[N]) -> tuple[F64[K], F64[K]]:
    m = x[x > 0]
    return m, m


def tuple_plain(x: F64[N], dt: float) -> tuple[F64[K], F64[K], float]:
    return pick(x) + (dt,)


def tuple_union_return(x: F64[N], dt: float) -> tuple[F64[K], F64[K], float] | tuple[F64[N], float]:
    return pick(x) + (dt,)


def tuple_union_item(x: F64[N]) -> tuple[F64[K] | F64[N], F64[K]]:
    return pick(x)


def tuple_indexed(x: F64[N]) -> tuple[F64[K], F64[K]]:
    p = pick(x)
    return p[0], p[1]


def tuple_indexed_plus(x: F64[N], dt: float) -> tuple[F64[K], F64[K], float] | tuple[F64[N], float]:
    p = pick(x)
    return p + (dt,)


# --- #590.2: Helper size difference returned as int ---
def degree(z: F64[Z], p: F64[P]) -> int:
    d = p.shape[0] - z.shape[0]
    if d < 0:
        raise ValueError("more zeros than poles")
    return d


def pad_helper(z: F64[Z], p: F64[P]) -> F64[P]:
    d = degree(z, p)
    return np.concatenate((z, np.zeros(d)))


# --- #590.3: Generic NamedTuple with formula fields ---
class Res(NamedTuple, Generic[L]):
    a: F64["L+1"]
    b: F64[L]


def make_res(n: L) -> Res[L]:
    return Res(np.zeros(n + 1), np.zeros(n))


def drop_first(a: F64["P+1"]) -> F64[P]:
    return a[1:]


def use_res(m: P) -> F64[P]:
    r = make_res(m)
    reveal_type(r.a)
    reveal_type(r.b)
    return drop_first(r.a)


def use_res_int(n: int) -> None:
    reveal_type(make_res(n).a)
    reveal_type(make_res(n).b)


def use_res_annotated(r: Res[P], r_int: Res[int]) -> None:
    reveal_type(r.a)
    reveal_type(r_int.a)


# --- #590.4: Local mixed-rank lists ---
def local_mixed_lists(x: F64[N], k: int, order: int) -> None:
    parts = [np.ones((len(x), k)), x]
    reveal_type(np.column_stack(parts))
    reveal_type(np.column_stack(parts[::order]))
    parts_lit = [np.ones((len(x), 2)), x]
    reveal_type(np.column_stack(parts_lit))


# --- #590.5: Family dtypes in list item unions and join displays ---
def family_dtype_joins(n: S, ex: F64[S, K], t: I64[S], i: Integer[S], fl: Floating[S]) -> None:
    a: list[F64[S] | F64[S, K]] = [np.ones(n), ex]
    b: list[F64[S] | I64[S] | F64[S, K]] = [np.ones(n), t, ex]
    c: list[F64[S] | Integer[S] | F64[S, K]] = [np.ones(n), i, ex]
    d: list[F64[S] | Integer[S]] = [np.ones(n), i]
    e: list[F64[S] | Floating[S]] = [np.ones(n), fl]
    g: list[I64[S] | Integer[S]] = [t, i]
    reveal_type(np.column_stack(a))
    reveal_type(np.column_stack(b))
    reveal_type(np.column_stack(c))
    reveal_type(np.stack(d))
    reveal_type(np.hstack(d))
    reveal_type(np.vstack(e))
    reveal_type(np.stack(g))
    reveal_type(np.column_stack((np.ones(n), i, ex)))


# --- #591.1: list(), iter(), enumerate(), zip() over array unions ---
def union_rows(zs: F64[N, K] | F64[N, K, 1], ws: list[float]) -> None:
    for _, z1 in enumerate(zs):
        pass
    for z2, _ in zip(zs, ws):
        pass
    for z3 in iter(zs):
        pass
    for z4 in list(zs):
        pass
    reveal_type(z1)
    reveal_type(z2)
    reveal_type(z3)
    reveal_type(z4)


# --- #591.2: float left operand and self-ops on F64[N] | float ---
def union_float_ops(a: F64[N] | float, s: F64[N] | np.float64, d: float) -> None:
    reveal_type(d * a)
    reveal_type(a * a)
    reveal_type(a - a)
    reveal_type(d * s)
    reveal_type(s * s)


# --- #591.3: linalg of unions and int squares ---
def linalg_union_and_int(
    a: F64[N, N], b: F64[N, P] | F64[N, 1], c: F64[N, N] | F64[1, 1], k: int
) -> None:
    reveal_type(np.linalg.solve(a, b))
    reveal_type(np.linalg.inv(c))
    reveal_type(np.linalg.cholesky(c))
    reveal_type(np.linalg.pinv(c))
    reveal_type(np.linalg.solve(c, a))
    sq = np.zeros((k, k))
    reveal_type(np.linalg.inv(sq))
    reveal_type(np.linalg.cholesky(sq))
    reveal_type(np.linalg.eig(sq)[0])
    reveal_type(np.linalg.eigvalsh(sq))


# --- #591.4: np.asarray in an overload implementation ---
@overload
def asarray_impl(m: F64[N]) -> F64[N]: ...
@overload
def asarray_impl(m: float) -> F64[()]: ...
def asarray_impl(m: F64[N] | float) -> F64[N] | F64[()]:
    v = np.asarray(m)
    reveal_type(v)
    if v.ndim == 0:
        reveal_type(v)
        return v
    return v


# --- #591.5: Sliced lists in joins ---
def sliced_lists(items: list[F64[N, K]], order: int) -> None:
    reveal_type(np.column_stack(items[::order]))
    reveal_type(np.vstack(items[::-1]))
    reveal_type(np.stack(items[1:]))


# --- #591.6: cumsum, cumprod, flip after int-bound size ---
def make_1d(n: M) -> F64[M]:
    return np.ones(n)


def cumsum_after_int(i: int) -> None:
    k = make_1d(i)
    reveal_type(np.cumsum(k))
    reveal_type(np.cumprod(k))
    reveal_type(np.flip(k))


# --- #591.7: np.diff runtime n and symbolic n ---
def diff_orders(x: F64[N], k: int, m: K) -> None:
    reveal_type(np.diff(x, n=k))
    reveal_type(np.diff(x, k)[0])
    reveal_type(np.diff(x, m))


# --- #591.8: np.array(list(zip(a, b))) ---
def array_list_zip(a: F64[N], b: F64[N]) -> None:
    reveal_type(np.array([x for x in zip(a, b)]))
    reveal_type(np.array(list(zip(a, b))))
    lz = list(zip(a, b))
    reveal_type(np.array(lz))


if __name__ == "__main__":
    x = np.array([1.0, -2.0, 3.0, 4.0])
    print(tuple_union_return(x, 0.5)[0].shape, tuple_indexed(x)[1].shape)
    print(pad_helper(np.ones(2), np.ones(5)).shape)
    print(use_res(3).shape)
    local_mixed_lists(x, 2, 1)
    ex = np.ones((4, 3))
    ii = np.arange(4, dtype=np.int64)
    print(np.column_stack((np.ones(4), ii, ex)).shape)
    print(np.linalg.inv(np.eye(3)).shape, np.linalg.eigvalsh(np.eye(3)).shape)
    print(asarray_impl(2.0).shape, asarray_impl(x).shape)
    items = [np.ones((2, 3)), np.zeros((2, 3))]
    print(np.vstack(items[::-1]).shape, np.stack(items[1:]).shape)
    print(np.cumsum(make_1d(4)).shape, np.diff(x, 2).shape)
    print(np.array(list(zip(x, x))).shape, np.array(list(zip(x, x))).dtype)
