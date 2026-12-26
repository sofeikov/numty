"""Functions with a size that only a formula and the result name, under decorators typed with a ParamSpec."""
import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar, reveal_type

import numpy as np

from numty import F64, N

P = ParamSpec("P")
T = TypeVar("T")


def timed(f: Callable[P, T]) -> Callable[P, T]:
    @functools.wraps(f)
    def inner(*args: P.args, **kwargs: P.kwargs) -> T:
        return f(*args, **kwargs)

    return inner


def counted(f: Callable[P, T]) -> Callable[P, tuple[T, int]]:
    @functools.wraps(f)
    def inner(*args: P.args, **kwargs: P.kwargs) -> tuple[T, int]:
        return f(*args, **kwargs), 1

    return inner


def named(name: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    return timed


@timed
def widths(edges: F64["N+1"]) -> F64[N]:
    return np.diff(edges)


@counted
def middles(edges: F64["N+1"]) -> F64[N]:
    return edges[1:] - np.diff(edges) / 2


@named("tail")
def tail(x: F64["N+1"]) -> F64[N]:
    return x[1:]


class Grid:
    @timed
    def cells(self, edges: F64["N+1"]) -> F64[N]:
        return np.diff(edges)


def use(y: F64[N]) -> F64["N-1"]:
    w = widths(np.append(y, 0.0))
    print((w + y).shape)
    reveal_type(w)
    reveal_type(middles(y)[0])
    reveal_type(tail(y))
    reveal_type(Grid().cells(y))
    return widths(y)


again = timed(widths)
reveal_type(again(np.ones(4)))
print(use(np.arange(5.0)).shape, again(np.ones(4)).shape)
