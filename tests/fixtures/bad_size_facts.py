"""Issue 596: what a size test proves wrong, and tests that say nothing."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)

SIZE = 3


def unequal_inner(x: F64[K, N], y: F64[M, D]) -> None:
    if x.shape[1] != y.shape[0]:
        x @ y  # E: shape


def other_branch(x: F64[K, N], y: F64[M, D]) -> None:
    if x.shape[1] == y.shape[0]:
        x @ y
    else:
        x @ y  # E: shape


def not_one(x: F64[N, K]) -> None:
    if x.shape[0] != 1:
        x.squeeze(0)  # E: shape


def two_or_more(x: F64[N, K]) -> None:
    assert x.shape[0] >= 2
    x.squeeze(0)  # E: shape


def too_large(x: F64[N], y: F64[3]) -> None:
    if x.shape[0] > 3:
        x + y  # E: broadcast
        np.broadcast_to(x, (3,))  # E: shape


def small(x: F64[N]) -> None:
    n = x.shape[0]
    if 0 < n < 4:
        x.reshape(2, 2)  # E: shape


def unequal_join(x: F64[N, K], y: F64[M, D]) -> None:
    if x.shape[1] != y.shape[1]:
        np.concatenate([x, y])  # E: shape
        np.stack([x, y])  # E: shape


def unequal_counts(x: F64[N], y: F64[M]) -> None:
    if x.shape[0] != y.shape[0]:
        x.reshape(y.shape[0])  # E: shape


def may_stretch(x: F64[N], y: F64[M]) -> None:
    # One of them can be 1, so this is the names report, not a proof.
    if x.shape[0] != y.shape[0]:
        x + y  # E: names


def rebound(x: F64[N], y: F64[M], z: F64[M]) -> None:
    n = x.shape[0]
    m = y.shape[0]
    assert n == m
    print(x + y)
    n = 5  # type: ignore[assignment]
    print(x + y)  # E: names (n is rebound)


def in_loop(x: F64[N], y: F64[M], other: F64[N]) -> None:
    assert x.shape == y.shape
    for _ in range(3):
        print(x + y)  # E: names (x is rebound in the loop)
        x = other


def from_global(x: F64[N], y: F64[M]) -> None:
    global SIZE
    SIZE = x.shape[0]
    if SIZE == y.shape[0]:
        x + y  # E: names (a global)


def from_nonlocal(x: F64[N], y: F64[M]) -> None:
    n = x.shape[0]

    def change() -> None:
        nonlocal n
        n = 4  # type: ignore[assignment]

    if n == y.shape[0]:
        change()
        x + y  # E: names (a nested function rebinds n)


def either(x: F64[N], y: F64[M], flag: bool) -> None:
    if x.shape[0] == y.shape[0] or flag:
        x + y  # E: names (one side of an `or`)


def ended(x: F64[N], y: F64[M]) -> None:
    if x.shape[0] == y.shape[0]:
        print(x)
    x + y  # E: names (the block has ended)


def plain(x: F64[N], y: F64[M], n: int) -> None:
    if n == y.shape[0]:
        x + y  # E: names (n is any int)


def skipped_elif(x: F64[N], y: F64[M], flag: bool) -> F64[N]:
    if flag:
        print(x)
    elif len(x) != len(y):
        return x
    return x + y  # E: names (the first branch goes on)


def open_elif(x: F64[N], y: F64[M], flag: bool) -> F64[N]:
    if flag:
        return x
    elif len(x) != len(y):
        print(x)
    return x + y  # E: names (the elif goes on)


def rebound_in_else(x: F64[N], y: F64[M], z: F64[K], flag: bool) -> None:
    if flag or len(x) != len(y):
        return
    else:
        y = z  # type: ignore[assignment]
    x + y  # E: names (y is another array)
