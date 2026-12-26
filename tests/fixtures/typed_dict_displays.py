"""A dict display given for a generic typed dict, and a formula over its size in the result."""
from typing import TYPE_CHECKING, Generic, TypedDict, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
L = TypeVar("L", bound=int)


class Pair(TypedDict, Generic[N, M]):
    a: F64[N]
    b: F64[M]


class Outer(TypedDict, Generic[N, M]):
    pair: Pair[N, M]
    name: str


def joined(p: Pair[N, M]) -> F64["N+M"]:
    return np.concatenate([p["a"], p["b"]])


def inner(p: Outer[N, M]) -> F64["N+M"]:
    return joined(p["pair"])


def maybe(p: Pair[N, M] | None) -> F64["N+M"] | None:
    return None if p is None else joined(p)


def use(x: F64[K], y: F64[L]) -> F64["K+L"]:
    maybe({"b": y, "a": x})
    joined({"a": x[1:], "b": y}) + joined({"a": x, "b": y[1:]})
    inner({"name": "n", "pair": {"a": x, "b": y}}) + joined(Pair(a=x, b=y))
    return joined({"a": x, "b": y})


def refused(x: F64[K], y: F64[L]) -> F64["K+L"]:
    joined({"a": x, "b": y}) + joined({"a": x[1:], "b": y}) if len(x) == 99 else None  # E: numty-broadcast
    return joined({"a": x, "b": x})  # E: return-value


reveal_type(use(np.ones(2), np.ones(3)))
reveal_type(joined({"a": np.ones(2), "b": np.ones(4)}))
print(refused(np.ones(2), np.ones(3)).shape)
