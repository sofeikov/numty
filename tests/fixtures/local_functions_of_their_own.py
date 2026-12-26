"""A local function that uses no array of the function around it takes a vector of any size."""
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def alone(x: F64["N D"], eps: float = 1e-9) -> None:
    half = 0.5

    def unit(v: F64[N]) -> F64[N]:
        return v / (np.sqrt(v @ v) + eps)

    def halved(v: F64[N]) -> F64[N]:
        return half * unit(v)

    def short(v: F64[N]) -> F64["N-1"]:
        return v[1:]

    def size(v: F64[N]) -> float:
        return float(np.sum([a * a for a in v]))

    class Scaler:
        def __init__(self, by: float) -> None:
            self.by = by

        def scale(self, v: F64[N]) -> F64[N]:
            return self.by * v

        def twice(self, v: F64[N]) -> F64[N]:
            return self.scale(v) * 2

    rows = [x[0], x[1]]
    key: Callable[[F64[D]], float] = size
    reveal_type(list(map(halved, rows))[0])
    reveal_type({"unit": unit}["unit"](x[0]))
    reveal_type(Scaler(2.0).twice(x[0]))
    print(list(map(short, rows))[0].shape, max(rows, key=size).shape, key(x[0]) > 0, unit(x[:, 0]).shape)
    list(map(unit, [x])) if len(x) == 99 else None  # E: arg-type


def around(x: F64["N D"]) -> None:
    w = x[:, 0]

    def weighted(v: F64[N]) -> F64[N]:
        return w * v

    def moved(v: F64[N]) -> F64[N]:
        return weighted(v) + 1

    class Weights:
        def __init__(self, w: F64[N]) -> None:
            self.w = w

        def put(self, v: F64[N]) -> F64[N]:
            return self.w * v

    print(len(list(map(moved, [w]))), Weights(w).put(w).shape)
    if len(x) == 99:
        list(map(moved, [x[0]]))  # E: arg-type
        Weights(w).put(x[0])  # E: arg-type


alone(np.ones((4, 3)))
around(np.ones((4, 3)))
