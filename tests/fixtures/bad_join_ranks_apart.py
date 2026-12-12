"""Concatenate of runs whose ranks differ, where a short run raises for the axis first."""
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def drawn(a: F64[*Ts], b: F64[K, *Ts]) -> None:
    # Axis 3 is out of range for (*Ts,) at a run of three. The ranks differ at every length.
    np.concatenate([a, b, a], axis=3)  # E: ranks differ


def beside(a: F64[*Ts, K], b: F64[*Ts]) -> None:
    np.concatenate([a, b], axis=5)  # E: ranks differ
