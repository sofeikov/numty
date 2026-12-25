"""A function whose sizes are words of a string, or formulas, used as a value: partial, a decorator."""
from collections.abc import Callable
from functools import lru_cache, partial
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


class Task(Generic[P, R]):
    def __init__(self, f: Callable[P, R]) -> None:
        self.f = f

    def run(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.f(*args, **kwargs)


# No argument gives these sizes.
def load(path: str) -> F64["n d"]:
    return np.ones((len(path), 2))


@lru_cache
def basis(n: int) -> F64["k k"]:
    return np.eye(n)


@Task
def twice(x: F64["n d"]) -> F64["d n"]:
    return 2 * x.T


loaded = list(map(load, ["a", "bc"]))
eye = basis(3)
turned = twice.run(np.ones((2, 3)))
queued = Task(load).run("abc")
w, x = np.ones((3, 4)), np.ones((5, 3))
reveal_type(partial(words, w)(x))
reveal_type(partial(words, x=x)(w))
reveal_type(partial(Layer().forward, w)(x))
reveal_type(same(words)(w, x))
reveal_type(partial(half, w)(np.ones((5, 6))))
reveal_type(partial(grow, last=2.0)(np.ones(3)))
reveal_type(partial(widths)(np.ones(3)))
print(partial(words, w)(x).shape, partial(half, w)(np.ones((5, 6))).shape, use(np.ones(3), Steps(np.ones(2))).shape)
print(loaded[1].shape, eye.shape, turned.shape, queued.shape)
