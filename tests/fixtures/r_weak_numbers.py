"""np.r_ and np.c_ read a Python number as weak: the arrays beside it give the dtype."""

from typing import TypeVar, reveal_type

import numpy as np

from numty import F32, I8, I32, U8

N = TypeVar("N", bound=int)


def pad_zero(x: F32[N]) -> F32["N+1"]:
    return np.r_[0.0, x]


def starts(c: I32[N]) -> I32["N+1"]:
    return np.r_[0, c]


def kept(x: F32[N], c: I32[N], b: I8[N], u: U8[N], n: int, v: float) -> None:
    reveal_type(np.r_[x, 1])
    reveal_type(np.r_[0, 0, x, np.inf, v])
    reveal_type(np.r_[-1, c, len(c) + n])
    reveal_type(np.r_[b, len(b)])
    reveal_type(np.r_[True, u, 1])
    reveal_type(np.c_[x[:1], 1.0])


def wider(x: F32[N], c: I32[N]) -> None:
    # A float beside integers, a numpy scalar, a range, a list and numbers alone.
    reveal_type(np.r_[c, 1.5])
    reveal_type(np.r_[x, np.float64(1)])
    reveal_type(np.r_[0:3, c])
    reveal_type(np.r_[0.0, [1, 2], x])
    reveal_type(np.r_[0.0, 1])
    reveal_type(np.append(x, 0.0))


def wrong(c: I32[N]) -> I32["N+1"]:
    return np.r_[c, 0.5]


if __name__ == "__main__":
    f, i = np.ones(3, np.float32), np.ones(3, np.int32)
    b, u = np.ones(3, np.int8), np.ones(3, np.uint8)
    print(pad_zero(f).dtype, starts(i).dtype, np.r_[f, 1].dtype, np.r_[0, 0, f, np.inf, 2.0].dtype)
    print(np.r_[-1, i, len(i) + 2].dtype, np.r_[b, len(b)].dtype, np.r_[True, u, 1].dtype, np.c_[f[:1], 1.0].dtype)
    print(np.r_[i, 1.5].dtype, np.r_[f, np.float64(1)].dtype, np.r_[0:3, i].dtype, np.r_[0.0, [1, 2], f].dtype)
    print(np.r_[0.0, 1].dtype, np.append(f, 0.0).dtype, wrong(i).dtype)
