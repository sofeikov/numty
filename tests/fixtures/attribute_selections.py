"""Selections that `self` holds: an unknown size stays an unknown one."""
from typing import Generic, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


class Data(Generic[N, D]):
    def __init__(self, x: F64[N, D], y: F64[N]) -> None:
        self.keep = y > 0.0
        self.x = x[self.keep]
        self.y = y[self.keep]
        self.a = x[y > 0.0]
        self.b = y[y > 0.0]

    def xty(self) -> F64[D]:
        self.x[:, 0] * self.b
        self.a[1:].T @ self.b[1:]
        return self.x.T @ self.y + self.a.T @ self.b

    def rows(self) -> None:
        np.diff(self.b) + self.b  # E: numty-broadcast


def two(p: Data[N, D], q: Data[N, D]) -> None:
    p.x.T @ p.y
    p.y + p.y
    p.y + q.y  # E: numty-names
    p.y[1:] + q.y  # E: numty-names


for n, d in ((5, 2), (9, 3)):
    print(Data(np.ones((n, d)), np.arange(float(n))).xty().shape)
