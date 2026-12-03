"""A -1 reshape whose literal sizes never divide, whatever the named sizes are."""
from typing import TypeVar

import numpy as np
from numty import F64, U8

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def never(a: U8[3], t: F64[3, 3, M], c: U8[12], e: U8[6, N], k: F64[K]) -> None:
    np.reshape(a, (*t.shape, -1))                     # E: 3 into 9*M rows
    a.reshape(2, t.shape[2], -1)                      # E: 3 into 2*M rows
    c.reshape(t.shape[2], 5, -1)                      # E: 12 into 5*M rows
    e.reshape(4, e.shape[1], k.shape[0], -1)          # E: 6*N into 4*N*K rows


def may_fit(a: U8[3], t: F64[3, 3, M], c: U8[12], e: U8[6, N], k: F64[K]) -> None:
    reveal_type(a.reshape(t.shape[2], -1))            # M of 1 or 3
    reveal_type(c.reshape(t.shape[2], 4, -1))         # M of 1 or 3
    reveal_type(e.reshape(4, k.shape[0], -1))         # N is not asked for: N of 2, K of 1
    reveal_type(e.reshape(3, e.shape[1], -1))


def run(m: int) -> list[str]:
    out = []
    for call in (
        lambda: np.reshape(np.zeros(3), (3, 3, m, -1)),
        lambda: np.zeros(3).reshape(2, m, -1),
        lambda: np.zeros(12).reshape(m, 5, -1),
        lambda: np.zeros((6, m)).reshape(4, m, m + 1, -1),
    ):
        try:
            call()
            out.append("ok")
        except ValueError:
            out.append("ValueError")
    return out


if __name__ == "__main__":
    for m in (0, 1, 2, 3, 4, 6, 12):
        print(m, *run(m))
    print(np.zeros(3).reshape(3, -1).shape, np.zeros(12).reshape(3, 4, -1).shape, np.zeros((6, 2)).reshape(4, 1, -1).shape)
