"""A slice bound past the end of the axis, or counted from the end, over names."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def step(x: F64[N]) -> F64["N-1"]:
    n = len(x)
    return x[1 : n + 1] - x[:-1]


def valid(x: F64[N], w: F64[K]) -> F64["N-K+1"]:
    k = len(w)
    return np.convolve(x, w)[k - 1 : 1 - k]


def without_tail(x: F64[N], w: F64[K]) -> tuple[F64["N-K"], F64[K]]:
    k = len(w)
    return x[:-k], x[-k:]


def whole(x: F64[N], w: F64[K]) -> None:
    n = len(x)
    c = np.convolve(x, w, "valid")
    c - c[-n:]  # clipped to all of it
    s = x[x > 0]
    s - s[-n:]
    x[3:] - x[3:][-n:]


def from_the_end(x: F64[N], w: F64[K], d: F64["N-K+1"], j: int) -> None:
    n, k = len(x), len(w)
    if TYPE_CHECKING:
        reveal_type(x[-n:])
        reveal_type(d[-n:])  # before the start for every k
        reveal_type(x[3:][-n:])
        reveal_type(np.concatenate([x, w])[-k:])
        reveal_type(d[-k:])  # before the start for a large k
        reveal_type(x[x > 0][-n:])
        reveal_type(x[:j][:-k])
        reveal_type(np.ones(6)[-k:])
        reveal_type(x[-2 * k :])
        reveal_type(x[-k:k])  # empty for a small k
        reveal_type(x[-(n - k) :])  # from the front for k above n


def sizes(x: F64[N], y: F64[N, M], w: F64[K], v: F64[5], j: int) -> None:
    n, m, k = len(x), y.shape[1], len(w)
    if TYPE_CHECKING:
        reveal_type(x[: n + 1])  # past the end
        reveal_type(y[:, : 2 * m])
        reveal_type(x[n - 3 : n + 3])
        reveal_type(x[1:-1][:n])
        reveal_type(v[-7:j])  # before the start
        reveal_type(x[: 1 - k])  # from the end
        reveal_type(x[: 2 - k])  # from the front for k of 1, from the end for 3
        reveal_type(x[-j - 1 : n - j - 1])  # empty for a small j
        reveal_type(x[: n + j])  # j may be negative
        reveal_type(x[: n - k + 1])  # inside the axis
        reveal_type(x[:m])


if __name__ == "__main__":
    print(step(np.ones(5)).shape, step(np.ones(8)).shape)
    print(valid(np.ones(8), np.ones(3)).shape, valid(np.ones(9), np.ones(4)).shape)
    a, b = without_tail(np.ones(8), np.ones(3))
    print(a.shape, b.shape)
    whole(np.arange(9.0) - 1, np.ones(3))
    for n, k in ((8, 3), (9, 4)):
        x = np.ones(n)
        print(x[: n + 1].shape, x[n - 3 : n + 3].shape, x[1:-1][:n].shape, x[: 1 - k].shape, x[-2:-1].shape)
