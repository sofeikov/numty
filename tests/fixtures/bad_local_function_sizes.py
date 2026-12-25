"""A real mismatch in and around a function in a function."""
from typing import TypeVar

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def bare(x: F64[N, D], b: F64[D]) -> F64[D]:
    def resid(b: F64[D]) -> F64[N]:
        return x @ b

    return resid(b)  # E: return-value


def words(x: F64["n d"], y: F64["k d"]) -> F64["k d"]:
    def flip(v: F64["n d"]) -> F64["d n"]:
        return v  # E: return-value

    def through(w: F64["d k"]) -> F64["n k"]:
        return x @ w.T  # E: numty-names

    flip(x) + y  # E: numty-names
    return y
