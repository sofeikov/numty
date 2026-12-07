"""One-element slices of a named axis are 1 (issue 406)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def ends(x: F64[N, K], y: F64[N]) -> None:
    reveal_type(x[:1])  # line 13: (1, K), as x[1:] is (N-1, K)
    reveal_type(x[0:1])  # (1, K)
    reveal_type(x[-1:])  # line 15: (1, K)
    reveal_type(x[-1:, :])  # (1, K)
    reveal_type(x[:, :1])  # line 17: (N, 1)
    reveal_type(x[..., -1:])  # (N, 1)
    reveal_type(x[..., 0:1])  # line 19: (N, 1)
    reveal_type(y[-1:])  # (1,)
    reveal_type(x[:3])  # line 21: an unknown, 3 only when N is at least 3
    reveal_type(x[:, -2:])  # an unknown, 2 only when K is at least 2
    reveal_type(y[1:2])  # line 23: an unknown, 1 only when N is at least 2
    reveal_type(y[y > 0][:1])  # an unknown: the mask may keep nothing


def last_row(x: F64[N, K]) -> F64[K, 1]:
    return x[-1:]  # E: (1, K), not (K, 1)


if __name__ == "__main__":
    for n in (1, 2, 5):
        x, y = np.zeros((n, 3)), np.zeros(n)
        assert x[:1].shape == x[0:1].shape == x[-1:].shape == x[-1:, :].shape == (1, 3)
        assert x[:, :1].shape == x[..., -1:].shape == x[..., 0:1].shape == (n, 1)
        assert y[-1:].shape == (1,)
    print("one element")
