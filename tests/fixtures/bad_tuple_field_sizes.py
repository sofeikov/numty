"""A wrong size given to, or read from, a named tuple with a formula in the size of a field."""
from typing import Generic, Literal, NamedTuple, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


class Row(NamedTuple, Generic[N]):
    a: F64[N]
    b: F64["N-1"]


def take(r: Row[Literal[5]]) -> None: ...


def f(r: Row[K], s: Row[N]) -> F64[K]:
    take(Row(np.ones(5), np.ones(5)))  # E: numty-callsite
    take(Row(np.ones(4), np.ones(3)))  # E: arg-type
    take(s)  # E: arg-type
    a, b = r
    s[1] + s.a  # E: numty-broadcast
    a + r.b  # E: numty-broadcast
    return r.b  # E: return-value
