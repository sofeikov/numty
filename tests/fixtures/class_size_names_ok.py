"""Sizes of a generic class, a method and a caller that share a name."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
J = TypeVar("J", bound=int)


class Pair(Generic[N]):
    def __init__(self, x: F64[N], y: F64["N-1"]) -> None:
        self.x = x
        self.y = y

    @property
    def both(self) -> tuple[F64[N], F64["N-1"]]:
        return self.x, self.y

    def first(self) -> F64[N]:
        return self.x

    def rest(self) -> F64["N-1"]:
        return self.y

    def grid(self) -> F64[N, "N-1"]:
        return np.outer(self.x, self.y)

    def outer(self, w: F64[K]) -> F64[N, K]:
        return np.outer(self.x, w)

    def join(self, w: F64[K]) -> F64["N+K"]:
        return np.concatenate([self.x, w])

    def inner(self, w: F64[K]) -> F64["N-1", "K-1"]:
        return np.outer(self.x[1:], w[1:])


@dataclass
class Data(Generic[N]):
    x: F64[N]


class Row(NamedTuple, Generic[N]):
    x: F64[N]
    y: F64["N-1"]


class Longer(Pair["N+1"], Generic[N]):  # type: ignore[valid-type]
    pass


def formula_argument(x: F64[N]) -> F64["N-1"]:
    p = Pair(x[1:], x[2:])
    if TYPE_CHECKING:
        reveal_type(p)
    reveal_type(p.x)
    reveal_type(p.y)
    reveal_type(p.both[0])
    reveal_type(p.both[1])
    reveal_type(p.first())
    reveal_type(p.rest())
    reveal_type(p.grid())
    d = Data(np.concatenate([x, x]))
    reveal_type(d.x)
    r = Row(x[1:], x[2:])
    reveal_type(r.x)
    reveal_type(r.y)
    return Data(x[1:]).x


def name_of_the_method(p: Pair[K], w: F64[J]) -> None:
    # K of `Pair.outer` is not the K of this function.
    reveal_type(p.outer(w))
    reveal_type(p.join(w))
    reveal_type(p.inner(w))


def formula_over_it(p: Pair["K-1"], w: F64[J]) -> None:
    reveal_type(p.outer(w))
    reveal_type(p.join(w))
    reveal_type(p.inner(w))


def base_formula(m: Longer["N-1"], n: Longer[N]) -> None:
    reveal_type(m.x)
    reveal_type(m.y)
    reveal_type(n.grid())


def turned(x: F64[N, K], again: bool = True) -> F64[K, N]:
    if again:
        reveal_type(turned(x, False))
        reveal_type(turned(turned(x, False), False))
    return x.T


def shorter(x: F64["N+1"], again: bool = True) -> F64[N]:
    if again:
        reveal_type(shorter(x, False))
        reveal_type(shorter(np.concatenate([x, x]), False))
    return x[1:]


a = np.arange(1.0, 7.0)
formula_argument(a)
name_of_the_method(Pair(a, a[1:]), np.ones(3))
formula_over_it(Pair(a, a[1:]), np.ones(3))
longer: Any = Longer
base_formula(longer(a, a[1:]), longer(a, a[1:]))
turned(np.ones((2, 5)))
shorter(a)
