"""A lone size name in a local function that the outer function has in a string of several words."""
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar, overload

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
M = TypeVar("M", bound=int)


def outer(x: F64["N D"]) -> None:
    w = x[:, 0]

    def fwd(v: F64[D]) -> F64[N]:
        return x @ v

    def col() -> F64["N"]:
        return w

    def scaled(v: F64[N]) -> F64[N]:
        return w * v

    def ends(v: F64[D]) -> tuple[F64[N], F64["N-1"]]:
        return x @ v, np.diff(x @ v)

    def applied(f: Callable[[F64[D]], F64[N]]) -> F64[N]:
        return f(x[0])

    def rows() -> list[F64[N]]:
        return [w, col()]

    def total(v: F64[M]) -> F64[M]:
        return v / v.sum()

    @overload
    def both(v: F64[D]) -> F64[N]: ...
    @overload
    def both(v: F64[D, D]) -> F64[N, D]: ...
    def both(v: F64[D] | F64[D, D]) -> F64[N] | F64[N, D]:
        return x @ v

    reveal_type(fwd(x[0]) + col() + scaled(w) + rows()[0] + applied(fwd) + w)
    value, step = ends(x[0])
    reveal_type(step)
    value[1:] + step + w[1:]
    total(w) + w
    total(x[0]) + x[0]
    both(x[0]) + w


def given(f: Callable[[F64["D"]], F64["N"]], x: F64["N D"]) -> F64["N"]:
    return f(x[0])


def given_wrong(f: Callable[[F64["D"]], F64["N"]], x: F64["N D"]) -> F64["N"]:
    return f(x[:, 0])  # E: arg-type


def solved(rhs: Callable[[F64["D"]], F64["N"]], x: F64["N D"], n: int) -> F64["N"]:
    # A size that is not a name of the caller may be the one the callable takes.
    start = np.concatenate([x[0][:n], np.ones(x.shape[1] - n)])
    return rhs(start) + rhs(np.zeros(4)) - rhs(x.mean(axis=0))


def product(f: Callable[[F64["N D"]], F64["N M"]], x: F64["N D"], w: F64["M"]) -> F64["N"]:
    return f(x) @ w


def product_wrong(f: Callable[[F64["N D"]], F64["N M"]], x: F64["N D"]) -> F64["N"]:
    return f(x) @ x[0] if len(x) == 99 else x[:, 0]  # E: numty-names


def quadrature(f: Callable[[F64[N]], F64[N]], n: int) -> float:
    ends = f(np.array([0.0, 0.5, 1.0]))
    return float(f(np.linspace(0, 1, n)).mean() + f(np.linspace(0, 1, 101)).mean() + ends[0])


def table(f: Callable[[F64[N]], F64[N]], *grids: F64[int]) -> list[float]:
    return [float(f(g).sum()) for g in grids]


def both_ways(f: Callable[[F64[N]], F64[N]], norm: Callable[[F64["N"]], np.float64], x: F64["N D"]) -> F64["N"]:
    norm(x[:, 0]) + norm(x[0]) + f(x[1:, 0]).sum()
    f(x[0]) + x[:, 0] if len(x) == 99 else None  # E: numty-names
    return f(x[:, 0])


def maybe(f: Callable[[F64["D"]], F64["N"]] | None, x: F64["N M"]) -> F64["N"]:
    return x[:, 0] if f is None else f(x[0])  # no array here has a D


def folds(fit: Callable[[F64["N D"], F64["N"]], F64["D"]], x: F64["N D"], y: F64["N"]) -> F64["D"]:
    half = len(x) // 2
    return fit(x[:half], y[:half])


def own_size(x: F64["N D"]) -> None:
    def zeros(n: N) -> F64[N]:
        return np.zeros(n)

    def padded(v: F64[N], n: N) -> F64[N]:
        return v + np.zeros(n)

    reveal_type(zeros(3))
    padded(x[0], x.shape[1]) + x[0]
    zeros(3) + np.ones(4) if len(x) == 99 else None  # E: numty-broadcast


def wrong(x: F64["N D"]) -> None:
    def fwd(v: F64[D]) -> F64[N]:
        return v if len(x) == 99 else x @ v  # E: return-value

    def scaled(v: F64[N]) -> F64[N]:
        return v

    fwd(x[0]) + x[0] if len(x) == 99 else None  # E: numty-names
    scaled(x[0]) + x[0]
    print(fwd(x[0]).shape)


outer(np.ones((5, 4)))
given(np.ones((5, 4)).dot, np.ones((5, 4)))
solved(np.ones((5, 4)).dot, np.ones((5, 4)), 2)
product(np.negative, np.ones((5, 4)), np.ones(4))
product_wrong(np.negative, np.ones((5, 4)))
quadrature(np.sin, 200)
table(np.cos, np.ones(3), np.ones(4))
both_ways(np.sin, np.linalg.norm, np.ones((5, 4)))
maybe(np.ones((5, 4)).dot, np.ones((5, 4)))
folds(lambda x, y: y @ x, np.ones((5, 4)), np.ones(5))
own_size(np.ones((5, 4)))
wrong(np.ones((5, 4)))
