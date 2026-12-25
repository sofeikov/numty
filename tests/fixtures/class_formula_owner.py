"""A formula of a base class: read through `super()`, declared again by a subclass, with a class argument `M+1`, and in a function given."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
R = TypeVar("R")


class Diff(Generic[N]):
    def __init__(self, x: F64[N]) -> None:
        self.x = x

    @property
    def d(self) -> F64["N-1"]:
        return self.x[1:]

    def add(self, w: F64["N-1"]) -> F64["N-1"]:
        return self.x[1:] + w

    def through(self, f: Callable[[F64[N]], F64["N+1"]]) -> F64["N+1"]:
        return f(self.x)

    def back(self, f: Callable[[F64["N+1"]], F64[N]]) -> F64[N]:
        return f(np.append(self.x, 0.0))

    def rest(self, f: Callable[[F64["N-1"]], R]) -> R:
        return f(self.x[1:])

    def last(self, fs: Sequence[Callable[[F64[N]], F64["N+1"]]]) -> F64["N+1"]:
        return fs[-1](self.x)


class Steps(Generic[N]):
    def __init__(self, x: F64[N]) -> None:
        self.x = x
        self.fs: list[Callable[[F64[N]], F64["N+1"]]] = [longer]


class Second(Diff[N]):
    @property
    def d(self) -> F64["N-2"]:  # E: override
        return super().d[1:]

    def first(self) -> F64["N-1"]:
        return super().d


class Longer(Diff[N]):
    @property
    def d(self) -> F64["N+1"]:  # E: override
        return np.append(self.x, 0.0)


@dataclass
class Fit(Generic[N]):
    r: F64["N-1"]


@dataclass
class Wider(Fit[N]):
    r: F64["N+1"]  # E: assignment


def one_more(s: Diff["M+1"], w: F64[M]) -> F64[M]:
    return s.add(w)


def wrong(s: Diff["M+1"], w: F64[M]) -> F64[M]:
    return s.add(w[1:])  # E: arg-type


def longer(x: F64[N]) -> F64["N+1"]:
    return np.append(x, 0.0)


def shorter(x: F64[N]) -> F64["N-1"]:
    return x[1:]


def given_a_function(s: Diff[M]) -> F64["M+1"]:
    return s.through(longer)


def first(x: F64["N+1"]) -> F64[N]:
    return x[1:]


def same(x: F64[N]) -> F64[N]:
    return x * 2


def given_more(s: Diff[M], p: Steps[M], y: F64[3]) -> F64[M]:
    s.last([longer])
    s.add(s.rest(same))
    p.fs = [longer]
    p.fs.append(longer)
    Diff(y).last((longer, longer))
    Steps(y).fs = [longer]
    return s.back(first)


def given_a_wrong_function(s: Diff[M]) -> None:
    s.through(shorter)  # E: arg-type


if __name__ == "__main__":
    x = np.arange(5.0)
    print(Second(x).d.shape, Second(x).first().shape, Longer(x).d.shape)
    print(one_more(Diff(x), x[1:]).shape, given_a_function(Diff(x)).shape, given_more(Diff(x), Steps(x), x[:3]).shape)
