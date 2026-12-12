"""Issues #586 and #587: bad assignments, scalar-target unions, union right operands, off-by-one convolve, shape rank."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
L = TypeVar("L", bound=int)
C = TypeVar("C", bound=int)
F = TypeVar("F", bound=int)
T = TypeVar("T", bound=int)


def bad_assign(y: F64[N, M], v_km: F64[K, M], v_14: F64[1, 4], i: int) -> None:
    y[i] = v_km
    y3 = np.zeros((4, 3))
    y3[3] = np.ones((2, 3))
    y3[0] = v_14
    y3[0, 0] = np.ones((1,))


def scalar_target_unions(
    x: F64[3] | float,
    y: F64[3] | F64[4],
    x_sym: F64[N] | float,
    out: F64[2, 3],
    out_sym: F64[5, 2],
) -> None:
    out[0, 0] = x
    out[0, 0] = y
    out_sym[0, 0] = x_sym


def slice_shape_rank(Z: F64[C, F, T], n: int) -> None:
    bad: F64[C] = np.zeros(list(Z.shape[:-2]) + [n])
    _ = bad


def union_right_lit(x: F64[3], u: F64[2] | F64[3]) -> None:
    x += u
    _ = x + u


def union_right_named(x: F64[N], u: F64[M] | F64[N]) -> None:
    _ = x + u
    x += u


def off_by_one_convolve(x: F64[N], w: F64[L]) -> None:
    out = np.zeros(x.shape[0] - w.shape[0] + 1)
    out[:] = np.convolve(x, np.r_[0, w], "valid")
