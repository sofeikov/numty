"""Issue 596: a size test in an `if` or an `assert` holds for the shapes behind it."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)


def added(x: F64[N], y: F64[M]) -> F64[N]:
    n, m = x.shape[0], y.shape[0]
    if n == m:
        reveal_type(x + y)
        return x + y
    raise ValueError


def other_name(x: F64[N], y: F64[M]) -> F64[M]:
    assert x.shape[0] == y.shape[0]
    return x * y


def early_exit(x: F64[K, N], y: F64[M, D]) -> F64[K, D]:
    if x.shape[1] != y.shape[0]:
        raise ValueError
    return x @ y


def whole_shape(x: F64[N, K], y: F64[M, D]) -> F64[N, K]:
    assert x.shape == y.shape
    return np.where(x > y, x, y)


def written_shape(x: F64[N, M], n: K) -> F64[K, 3]:
    assert x.shape == (n, 3)
    return x + np.zeros((n, 3))


def chained(x: F64[N], y: F64[M], z: F64[K]) -> F64[N]:
    assert len(x) == len(y) == len(z)
    return x + y + z


def joined(x: F64[N, K], y: F64[M, D]) -> None:
    if x.shape[1] == y.shape[1]:
        reveal_type(np.concatenate([x, y]))
    if x.shape[0] == y.shape[0] and x.shape[1] == y.shape[1]:
        reveal_type(np.stack([x, y]))


def quarters(x: F64[D]) -> None:
    d = x.shape[0]
    assert d % 4 == 0
    reveal_type(x.reshape(-1, 4))


def remainder_exit(x: F64[N, D]) -> None:
    if x.shape[1] % 4:
        raise ValueError
    reveal_type(x.reshape(x.shape[0], -1, 4))


def heads(x: F64[N, D], h: H, k: K) -> F64[N, H, K]:
    assert x.shape[1] == h * k
    reveal_type(x.reshape(x.shape[0], h, -1))
    return x.reshape(x.shape[0], h, k)


def literal(x: F64[N], y: F64[4]) -> F64[2, 2]:
    if x.shape[0] == 4:
        reveal_type(x + y)
        return x.reshape(2, 2)
    raise ValueError


def squeezed(x: F64[N, K]) -> F64[K]:
    if x.shape[0] == 1:
        reveal_type(x.squeeze())
        return x.squeeze(0)
    raise ValueError


def spread(x: F64[N], y: F64[M, K]) -> F64[M, K]:
    assert x.shape[0] == y.shape[1]
    return np.broadcast_to(x, y.shape)


def larger(x: F64["N+1"], y: F64[M]) -> F64[M]:
    if x.shape[0] == y.shape[0]:
        return x + y
    raise ValueError


def in_place(x: F64[N], y: F64[M]) -> None:
    if x.shape[0] == y.shape[0]:
        x += y


def names_kept(x: F64[N, K], y: F64[M, D]) -> None:
    # The operands' own names, not the one the rule picks for both.
    if x.shape[1] == y.shape[0] and y.shape[0] == x.shape[0]:
        reveal_type(x @ y)


def dead(x: F64[N], y: F64[M]) -> None:
    n = x.shape[0]
    assert n == y.shape[0]
    if n != y.shape[0]:
        reveal_type(x + y)


def empty(x: F64[N], y: F64[M]) -> None:
    if x.shape[0] == 0:
        x.reshape(y.shape[0])


def after_elif(x: F64[N], y: F64[M]) -> F64[N]:
    if len(x) < len(y):
        raise ValueError
    elif len(x) > len(y):
        raise ValueError
    return x + y


def after_guard(x: F64[N], y: F64[M], flag: bool) -> F64[N]:
    if not flag:
        return x
    elif len(x) == len(y):
        print(x)
    else:
        return x
    return x + y


def assert_in_else(x: F64[N], y: F64[M], flag: bool) -> F64[N]:
    if not flag:
        return x
    else:
        assert len(x) == len(y)
    return x + y
