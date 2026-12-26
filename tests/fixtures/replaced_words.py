"""`dataclasses.replace` on a class that is not generic takes the arrays that its constructor takes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


@dataclass(frozen=True)
class Batch:
    x: F64["n d"]
    y: F64["n"]
    edges: F64["n+1"] | None = None
    name: str = ""

    def head(self, k: int) -> Batch:
        return replace(self, x=self.x[:k], y=self.y[:k])


@dataclass(frozen=True)
class Data(Generic[N, D]):
    x: F64[N, D]
    y: F64[N]
    mask: F64["m"] | None = None


b = Batch(np.ones((3, 2)), np.ones(3))
b = Batch(b.x[1:], b.y[1:])
print(b.head(1).x.shape, replace(b, x=np.zeros((2, 2))).x.shape, replace(b, name="b").x.shape)
print(replace(b, x=np.zeros((5, 2)), y=np.zeros(5), edges=np.zeros(6)).x.shape)
d = Data(np.ones((4, 3)), np.ones(4))
print(replace(d, mask=np.ones(7)).x.shape, replace(d, x=np.ones((5, 3)), y=np.ones(5), mask=np.ones(2)).x.shape)
e = replace(d, x=np.ones((2, 3)), y=np.ones(2))


def refused(k: F64[Any, 3]) -> None:
    replace(b, x=np.zeros(2))  # E: arg-type
    replace(b, x=np.zeros((2, 2), dtype=np.int64))  # E: arg-type
    replace(b, edges=np.zeros((2, 2)))  # E: arg-type
    replace(d, x=np.ones((9, 3)), mask=np.ones(2))  # E: arg-type
    e.x @ np.ones(4)  # E: numty-shape
    np.matmul(k, np.ones(4))  # E: numty-shape
    np.linalg.matmul(k, np.ones((4, 2)))  # E: numty-shape
    np.ones((2, 4)) @ k
    e.x @ np.ones(3)
    k @ np.ones((3, 4))
