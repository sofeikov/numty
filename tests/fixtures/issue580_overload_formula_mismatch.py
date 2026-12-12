"""Issue 580: an implementation whose formula is not the item's is refused (mypy's own [misc])."""
from typing import TypeVar, overload

from numty import F64

N = TypeVar("N", bound=int)
L = TypeVar("L", bound=int)


@overload
def head(x: F64[N], k: None = ...) -> F64[N]: ...
@overload
def head(x: F64[N], k: L) -> F64["L+1"]: ...
def head(x: F64[N], k: L | None = None) -> F64[N] | F64["L+2"]:  # E: item 2
    if k is None:
        return x
    return x[: k + 2]
