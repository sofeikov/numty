"""Issue 581: ranks are compared whatever a runtime axis is."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
C = TypeVar("C", bound=int)
M = TypeVar("M", bound=int)


def f(a: F64[C, M], b: F64[N], k: int) -> None:
    np.concatenate((b, a), axis=k)  # E: ranks differ
    np.concatenate((b, a), k)  # E: ranks differ
    np.stack((b, a), axis=k)  # E: ranks differ


def g(x: F64[N], y: F64[C, M]) -> None:
    z_shape = list(y.shape)
    z_shape[-1] = 4
    z = np.zeros(z_shape)
    np.concatenate((x, z), axis=-1)  # E: ranks differ
