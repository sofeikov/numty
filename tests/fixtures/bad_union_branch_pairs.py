"""A mismatch in the pairs of one place is reported, in every member or in one."""
from typing import TypeVar

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
D = TypeVar("D", bound=int)


def every_member(x: F64[N, D], y: F64[N], z: F64[M], half: bool) -> None:
    if half:
        x = x[::2]
        y = y[::2]
        z = z[::2]
    y * z  # E: numty-names
    x * z[:, None]  # E: numty-names
    x * y  # E: numty-names
    x[:, 0] + y


def one_member(y: F64[N], z: F64[N], half: bool) -> None:
    if half:
        y = y[::2]
        z = z[::3]
    y * z  # E: numty-names


def one_side(y: F64[N], z: F64[M], half: bool) -> None:
    if half:
        y = y[::2]
    y * z  # E: numty-names


def declared(a: F64[N] | F64[M], b: F64[N] | F64[D]) -> None:
    a * b  # E: numty-names
