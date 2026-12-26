"""A size test in a conditional expression, an `and` or an `or` holds for what runs after it."""
import contextlib
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
M = TypeVar("M", bound=int)


def square(x: F64[N, D]) -> object:
    n, d = x.shape
    return x @ x if n == d else None


def scale(x: F64[N, D], v: F64[M]) -> F64[N, D]:
    return x * v if len(v) == x.shape[1] else x


def either_arm(a: F64[N], b: F64[M]) -> F64[N]:
    return a if len(a) != len(b) else a + b


def operands(a: F64[N], b: F64[M], flag: bool) -> None:
    print(len(a) == len(b) and (a + b).sum() > 0)
    print(flag and len(a) == len(b) and (a + b).sum() > 0)
    print((flag or len(a) != len(b)) or (a + b).sum() > 0)
    if a.shape == b.shape and (a + b).any():
        print(a + b)
    print([a + b for _ in range(2)] if len(a) == len(b) else a)
    for a in [a]:
        print(a + b if len(a) == len(b) else a)


def nested(a: F64[N], b: F64[M], c: F64[D]) -> object:
    return (a + b if len(a) == len(b) else a + c) if len(a) == len(c) else None


def whole_choice(v: F64[N], x: F64[N, D], w: F64[M]) -> None:
    # The product uses either arm, so the test does not hold for it.
    print((np.resize(v, 3) if len(v) != 3 else v) @ np.ones(3))
    print((np.zeros((3, 3)) if x.shape[1] != 3 else x) @ np.ones(3))
    print((v[: len(w)] if len(v) > len(w) else v) @ w[: len(v)])
    print((v + w) @ w if len(v) == len(w) else (w + w) @ w)


def untested_choice(a: F64[N], b: F64[M], c: F64[M]) -> None:
    print((b if len(a) == len(b) else c) @ a)  # E: names
    print((b if len(a) == len(b) else c) + a)  # E: names


def other_arm(a: F64[N], b: F64[M]) -> object:
    return a if len(a) == len(b) else a + b  # E: names


def other_operand(a: F64[N], b: F64[M], flag: bool) -> None:
    print(flag and len(a) == len(b) or (a + b).sum() > 0)  # E: names
    print((a + b).sum() > 0 and len(a) == len(b))  # E: names
    print([a + b if len(a) == len(b) else a, a + b])  # E: names


def runs_later(a: F64[N], b: F64[M]) -> None:
    print((lambda: a + b) if len(a) == len(b) else a)  # E: names


def rebound(a: F64[N], b: F64[M], c: F64[N]) -> None:
    print(a + b if len(a) == len(b) and (a := c) is not None else a)  # E: names


def proven(a: F64[N], b: F64[M]) -> object:
    return a @ b if len(a) != len(b) else None  # E: shape


if __name__ == "__main__":
    for n, m in ((5, 3), (5, 5), (4, 7)):
        square(np.ones((n, m)))
        scale(np.ones((n, m)), np.ones(m)), scale(np.ones((n, m)), np.ones(9))
        either_arm(np.ones(n), np.ones(m))
        nested(np.ones(n), np.ones(m), np.ones(n))
        with contextlib.redirect_stdout(None):
            whole_choice(np.ones(n), np.ones((4, n)), np.ones(m))
    print("ok")
