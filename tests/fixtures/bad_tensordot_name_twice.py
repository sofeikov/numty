"""tensordot: a name contracted against two different literals never fits."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(a: F64[N, 2, 3], b: F64[N, N], c: F64[2, 3], d: F64[N, M]) -> None:
    np.tensordot(a, b)  # E: N is 2 by one pair, then 3 vs N
    np.tensordot(b, c, axes=([0, 1], [0, 1]))  # E: N is 2 by one pair, then N vs 3
    np.linalg.tensordot(a, b, axes=2)  # E: N is 2 by one pair, then 3 vs N
    reveal_type(np.tensordot(c, d, axes=([0, 1], [0, 1])))  # N is 2, M is 3: open
    reveal_type(np.tensordot(b, b.T, axes=([0, 1], [0, 1])))


if __name__ == "__main__":
    for n in (2, 3):
        for x, y, axes in (
            (np.ones((n, 2, 3)), np.ones((n, n)), 2),
            (np.ones((n, n)), np.ones((2, 3)), ([0, 1], [0, 1])),
        ):
            try:
                np.tensordot(x, y, axes=axes)
            except ValueError:
                pass
            else:
                raise AssertionError((n, axes))
    print("raises")
