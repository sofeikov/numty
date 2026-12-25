"""A formula in an alias: a later alias over the same name, and an alias with another name as its argument."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64, Arr

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print([np.shape(a) for a in x])
        return x

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
Q = TypeVar("Q", bound=int)
T = TypeVar("T", bound=np.generic)

Csr = tuple[F64["N+1"], F64[N], F64[M]]  # type: ignore[valid-type]
Pair = tuple[F64[N], F64[N]]
Offsets = tuple[Arr[T, "N+1"], F64[N]]  # type: ignore[valid-type]
Two = tuple[F64[N], F64[M]]
type Edges[A: int] = tuple[F64[A], F64["A+1"]]  # type: ignore[valid-type]


def pair(x: F64[K]) -> Pair[K]:
    return x, x


def two(x: F64[K], y: F64[Q]) -> Two[K, Q]:
    return x, y


def edges(x: F64[K]) -> Edges[K]:
    return x, np.append(x, 1.0)


def csr(c: Csr[K, Q], o: Offsets[np.float32, K], x: F64[K]) -> F64[K]:
    ends, starts, values = c
    starts + x
    np.diff(ends) + x
    if len(x) < 9:
        print((values + x).shape)  # E: numty-names
    return np.diff(o[0]) + o[1]


def wrong(x: F64[K], y: F64[Q]) -> Pair[K]:
    return x, y  # E: return-value


a3, b3 = np.ones(3), np.ones(4)
reveal_type(pair(a3))
reveal_type(two(a3, b3))
reveal_type(edges(a3))
left, right = edges(a3)
left + a3
right + b3
left + right[1:]
left + np.ones(2) if len(left) == 2 else None  # E: numty-broadcast
print(csr((b3, a3, a3), (np.ones(4, dtype=np.float32), a3), a3).shape, len(wrong(a3, b3)))
