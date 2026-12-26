"""The size a decorated function returns is the one its formula gives."""
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np

from numty import F64, N

P = ParamSpec("P")
T = TypeVar("T")


def timed(f: Callable[P, T]) -> Callable[P, T]:
    return f


@timed
def widths(edges: F64["N+1"], scale: F64[N]) -> F64[N]:
    return np.diff(edges) * scale


@timed
def tail(x: F64["N+1"]) -> F64[N]:
    return x[1:]


def use(y: F64[N]) -> F64[N]:
    return tail(y)  # E: return-value


widths(np.ones(5), np.ones(5))  # E: numty-callsite
