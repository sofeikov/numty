"""A function whose sizes are words of a string, or formulas, used as a value: partial, a decorator."""
from collections.abc import Callable
from functools import partial
from typing import Generic, ParamSpec, TypeVar, reveal_type

import numpy as np

from numty import F64, N

P = ParamSpec("P")
R = TypeVar("R")
Q = TypeVar("Q", bound=int)


def words(w: F64["k n"], x: F64["m k"]) -> F64["m n"]:
    return x @ w


def half(w: F64["k n"], x: F64["m 2*k"]) -> F64["m n"]:
    return x[:, : w.shape[0]] @ w


def grow(x: F64[N], last: float) -> F64["N+1"]:
    return np.append(x, last)


def widths(edges: F64["N+1"]) -> F64[N]:
    return edges[1:] - edges[:-1]


class Layer:
    def forward(self, w: F64["k n"], x: F64["m k"]) -> F64["m n"]:
        return x @ w


class Steps(Generic[Q]):
    def __init__(self, first: F64["Q-1"]) -> None:
        self.first = first

    def add(self, x: F64["Q-1"], y: F64["m k"]) -> F64["Q-1"]:
        return x + self.first


def same(f: Callable[P, R]) -> Callable[P, R]:
    return f


def use(y: F64[N], steps: Steps[N]) -> F64["N+1"]:
    reveal_type(partial(steps.add, y[1:])(np.ones((3, 4))))
    return partial(grow, last=1.0)(y)


w, x = np.ones((3, 4)), np.ones((5, 3))
reveal_type(partial(words, w)(x))
reveal_type(partial(words, x=x)(w))
reveal_type(partial(Layer().forward, w)(x))
reveal_type(same(words)(w, x))
reveal_type(partial(half, w)(np.ones((5, 6))))
reveal_type(partial(grow, last=2.0)(np.ones(3)))
reveal_type(partial(widths)(np.ones(3)))
print(partial(words, w)(x).shape, partial(half, w)(np.ones((5, 6))).shape, use(np.ones(3), Steps(np.ones(2))).shape)
