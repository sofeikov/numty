"""The arguments of a generic class of arrays: a `*Ts`, a default, a ParamSpec, a formula and a size of the body only."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, NamedTuple, TypeVar

import numpy as np

from numty import F64

P = TypeVar("P", bound=int)
R = TypeVar("R", bound=int)


@dataclass
class Batch[N: int, *Ts]:
    x: F64[N, *Ts]


@dataclass
class Table[N: int, K: int = Literal[3]]:
    x: F64[N, K]


@dataclass
class Row[K: int = Literal[3]]:
    x: F64[K]


@dataclass
class Series[N: int, D: np.generic = np.float64]:
    x: np.ndarray[tuple[N], np.dtype[D]]


@dataclass
class Mapped[N: int, **Q]:
    x: F64[N]
    f: Callable[Q, float]


@dataclass
class Pair[N: int, M: int]:
    x: F64[N]
    y: F64[M]


@dataclass
class Linear(Generic[P]):
    w: F64[P]


@dataclass
class Named(Generic[P]):
    sizes: list[P]


class Point(NamedTuple, Generic[P]):
    x: F64[P]


def first[N: int, *Ts](b: Batch[N, *Ts]) -> F64[*Ts]:
    return b.x[0]


def turned[N: int, *Ts](b: Batch["N+1", N, *Ts]) -> F64[N, "N+1", *Ts]:
    return np.swapaxes(b.x, 0, 1)


def filled[N: int](t: Table[N], r: Row, s: Series[N]) -> F64[N, 3]:
    return t.x + r.x + s.x[:, None]


def mapped[N: int](m: Mapped[N, [float, int]], g: Mapped[N, ...]) -> F64[N]:
    m.f("a", 2)  # E: arg-type
    return m.x * m.f(1.0, 2) * g.f("a")


def counted[N: int](p: Pair[N], q: Pair[N, N, N], r: Pair[N, "N+1"]) -> F64[N]:  # E: type-arg
    r.x + r.y  # E: numty-broadcast
    return r.x


def nested[N: int](p: Pair[N, N], b: list[Batch]) -> None:  # E: numty-annotation
    pass


def fit(x: F64["R P"], y: F64["R"]) -> F64["R"]:
    m: Linear[P] = Linear(x.sum(axis=0))
    ms: list[Linear[P]] = [m]
    named: Named["P"] = Named([])
    p: Point[P] = Point(m.w * 2)
    named.sizes.clear()
    if x.shape[0] == x.shape[1]:
        other: Linear[P] = Linear(y)  # E: assignment
        print(other.w.shape)
    return x @ m.w + x @ ms[0].w + x @ p.x


b2, b3, b1 = Batch(np.ones((5, 2, 3))), Batch(np.ones((3, 2, 4))), Batch(np.ones(4))
print(first(b2).shape, first(b1).shape, turned(b3).shape)
turned(b2)  # E: numty-callsite
print(filled(Table(np.ones((5, 3))), Row(np.ones(3)), Series(np.ones(5))).shape)
filled(Table(np.ones((5, 1))), Row(np.ones(3)), Series(np.ones(5)))  # E: arg-type
print(fit(np.ones((4, 3)), np.ones(4)).shape)
