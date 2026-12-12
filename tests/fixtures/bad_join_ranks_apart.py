"""Concatenate of runs whose ranks differ, reported when the axis is out of range first."""
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def leading(a: F64[*Ts], b: F64[K, *Ts]) -> None:
    # *Ts may be empty, so one operand has no axes before the ranks are compared.
    np.concatenate([a, b], axis=0)  # E: ranks differ


def drawn(a: F64[*Ts], b: F64[K, *Ts]) -> None:
    # Axis 3 is out of range while *Ts has at most three axes. The ranks differ either way.
    np.concatenate([a, b, a], axis=3)  # E: ranks differ


def beside(a: F64[*Ts, K], b: F64[*Ts]) -> None:
    # Axis 5 is out of range while *Ts has at most four axes.
    np.concatenate([a, b], axis=5)  # E: ranks differ
