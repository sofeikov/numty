"""Issue 404: a test fixes a size at 1 only where it certainly holds."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
K = TypeVar("K", bound=int)


def unguarded(C: F64[P, N], B: F64[N, M], x: F64[K]) -> F64[P, M, K]:
    return C[:, :, np.newaxis] / x * B[:, :, np.newaxis]  # E: names (no test)


def other_branch(a: F64[N], b: F64[M]) -> F64[M]:
    if a.shape[0] == 1:
        return b
    else:
        return a + b  # E: names (the test failed here)


def after_block(a: F64[N], b: F64[M]) -> F64[M]:
    if a.shape[0] == 1:
        print("one")
    return a + b  # E: names (the block has ended)


def rebound(a: F64[N], b: F64[M], c: F64[N]) -> F64[M]:
    assert a.shape[0] == 1
    a = c
    return a + b  # E: names (a is rebound after the test)


def rebound_in_loop(a: F64[N], b: F64[M], cs: list[F64[N]]) -> None:
    assert a.shape[0] == 1
    for c in cs:
        print(a + b)  # E: names (a is rebound later in the loop)
        a = c


def not_exiting(a: F64[N], b: F64[M]) -> F64[M]:
    if a.shape[0] != 1:
        print("not one")
    return a + b  # E: names (the branch does not leave)


def other_value(a: F64[N], b: F64[M]) -> F64[M]:
    assert a.shape[0] == 2
    return a + b  # E: names (2 is not 1)


def either(a: F64[N], b: F64[M], c: F64[P]) -> F64[M]:
    if a.shape[0] == 1 or c.shape[0] == 1:
        return a + b  # E: names (only one of them holds)
    return b


def nested(a: F64[N], b: F64[M]) -> None:
    assert a.shape[0] == 1

    def inner() -> None:
        print(a + b)  # E: names (a nested function)

    inner()


def no_row(u: F64[K], B: F64[N, M]) -> F64[M, K]:
    return u.reshape(1, -1)  # E: return-value (no test)
