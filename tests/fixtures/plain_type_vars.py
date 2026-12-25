"""Type variables that are no sizes: a generic class and an attribute of any type, next to the same with a size."""
from collections.abc import Callable
from contextvars import ContextVar
from functools import partial
from typing import Generic, TypeVar

import numpy as np

from numty import F64

T = TypeVar("T")
S = TypeVar("S", bound=str)
N = TypeVar("N", bound=int)


class Cell(Generic[T]):
    def __init__(self, first: T) -> None:
        self.items = [first]
        self.v = first

    def push(self, x: T, *more: T) -> list[T]:
        self.items.extend([x, *more])
        return self.items


def one() -> Cell[int]:
    return Cell(1)


def box(x: T) -> list[T]:
    return [x]


cell = Cell(0)
cell.v = 1
cells = [Cell(0) for _ in range(3)]
cells[0].v = 3
level = ContextVar("level", default=0)
level.set(5)
boxed: list[int] = box(1)
print(cell.push(2), cells[0].v, partial(Cell(3).push, 4)(5), one().v, boxed)
Cell(1).push("a")  # E: arg-type


class Zeros(Generic[N]):
    def __init__(self, n: N) -> None:
        self.w = np.zeros(n)

    def add(self, x: F64[N]) -> F64[N]:
        return x + 1


def labeled(x: T, n: N) -> tuple[list[T], F64[N]]:
    return [x], np.zeros(n)


labeled(1, 3)[0].append(2)
print(Zeros(3).add(np.ones(3)).shape, labeled(1, 3)[1].shape)
Zeros(3).add(np.ones(4))  # E: arg-type
labeled(1, 3)[1] + np.ones(4) if len(cells) > 3 else None  # E: numty-broadcast


class Loop:
    def __init__(self, xs: list[T], name: S, f: Callable[[T], T], w: F64[N], n: N) -> None:
        self._it = iter(xs)
        self.by_name = {name: xs}
        self.name = name
        self.f = f
        self.w = w
        self.n = n

    def step(self) -> object:
        self.f
        self.by_name[self.name.lower()] if False else None
        return next(self._it)

    def scaled(self) -> object:
        return (self.w * 2).shape  # E: numty-annotation

    def size(self) -> object:
        return self.n  # E: numty-annotation

    @property
    def same(self) -> Callable[[T], T]:
        return lambda x: x


loop = Loop(["a"], "b", str.upper, np.ones(3), 3)
print(loop.step(), loop.scaled(), loop.size(), loop.same(1) + 1, loop.name)
