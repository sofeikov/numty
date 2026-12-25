"""A size of a class in a formula, read through each kind of member and of receiver."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
from typing_extensions import TypeVarTuple, Unpack

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


class Batch(Generic[N, Unpack[Ts]]):
    def __init__(self, d: F64["N-1", Unpack[Ts]]) -> None:
        self.d = d

    @property
    def held(self) -> F64["N-1", Unpack[Ts]]:
        return self.d

    def steps(self) -> F64["N-1", Unpack[Ts]]:
        return self.d


def names_in_another_order(b: Batch[K, N], x: F64[N], w: F64[K]) -> None:
    reveal_type(b.d)
    reveal_type(b.held)
    reveal_type(b.steps())
    b.d @ x + w[1:]


@dataclass
class Fit(Generic[N]):
    x: F64[N]
    y: F64["N+1"]
    f: Callable[[F64[N]], F64["N+1"]]


Held = TypeVar("Held", bound=Fit[Any])


def grown(x: F64[N]) -> F64["N+1"]:
    return np.append(x, 1.0)


def pattern(d: Fit[K], w: F64[K]) -> None:
    match d:
        case Fit(x=x, y=y):
            x + w
            y[1:] + w


def either(p: Fit[N], q: Fit[K], first: bool) -> None:
    r = p if first else q
    reveal_type(r.y)


def bounded(s: Held) -> None:
    reveal_type(s.y)


def callable_field(p: Fit[K]) -> None:
    reveal_type(p.f(p.x))


@dataclass
class Mat(Generic[N, K]):
    x: F64[N, K]

    def tail(self) -> "Mat['N-1', K]":
        return Mat(self.x[1:])

    def __mul__(self, w: F64[K]) -> F64["N+K"]:
        return np.concatenate([self.x @ w, w])

    def __getitem__(self, i: int) -> F64["K-1"]:
        return self.x[i, 1:]


def no_array_in_the_method(m: Mat[K, N], w: F64[N], v: F64[K]) -> None:
    t = m.tail()
    reveal_type(t.x)
    t.x[:, 0] + v[1:]
    reveal_type(m[0])
    m[0] + w[1:]
    reveal_type(m * w)


class Apply(Generic[N, K]):
    def __init__(self, a: F64[N, K]) -> None:
        self.a = a

    def __matmul__(self, w: F64[K]) -> F64[N]:
        return self.a @ w

    def __mul__(self, w: F64[N]) -> F64[K]:
        return w @ self.a


class Steps(Apply[N, "N-1"], Generic[N]):  # type: ignore[valid-type]
    pass


def operators_of_the_base(s: Steps[K], v: F64[K]) -> None:
    reveal_type(s @ v[1:])
    reveal_type(s * v)


class Pad(Generic[N]):
    def __init__(self, x: F64[N]) -> None:
        self.x = x

    def pad(self, w: F64["N-1"] | None = None) -> F64["N-1"]:
        return self.x[1:] if w is None else self.x[1:] + w


def argument_left_out(p: Pad[K], w: F64[K], unknown: F64[Any]) -> F64["K-1"]:
    reveal_type(p.pad())
    p.pad(w[1:])
    p.pad(unknown)
    return p.pad()


a, b = np.arange(3.0), np.arange(5.0)
batch: Any = Batch
fit: Any = Fit
names_in_another_order(batch(np.ones((4, 3))), a, b)
pattern(fit(b, grown(b), grown), b)
either(fit(a, grown(a), grown), fit(b, grown(b), grown), False)
bounded(fit(b, grown(b), grown))
callable_field(fit(b, grown(b), grown))
no_array_in_the_method(Mat(np.ones((5, 3))), a, b)
steps: Any = Steps
operators_of_the_base(steps(np.ones((5, 4))), b)
argument_left_out(Pad(b), b, b[1:])
