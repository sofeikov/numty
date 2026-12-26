"""An axis that is only known at run time moves the sizes to places numty cannot tell."""

from typing import TypeVar, TypeVarTuple, Unpack, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def channels(img: F64[N, M, 3], ax: int) -> F64[3, N, M]:
    x = np.moveaxis(img, ax, 0)
    x[2, 0, 5]
    return x


def moved(z: F64[N, M], q: F64[N, N], w: F64[N, Unpack[Ts]], ax: int, perm: tuple[int, ...], listed: list[int]) -> None:
    reveal_type(np.moveaxis(z, ax, 0))
    reveal_type(np.rollaxis(z, ax))
    reveal_type(z.swapaxes(ax, 0))
    reveal_type(z.transpose(perm))
    reveal_type(z.transpose(*listed))
    reveal_type(z.transpose(ax, 0))
    reveal_type(q.transpose(perm))
    reveal_type(w.swapaxes(ax, 0))
    np.zeros((2, 3)).transpose(perm) @ np.zeros((2, 3))
    np.zeros((2, 3)).swapaxes(ax, 0) @ np.zeros((2, 3))
    np.moveaxis(np.zeros((2, 3)), ax, 0) @ np.zeros((2, 5))
    z = np.moveaxis(z, ax, 0)


def members(v: F64[K, M] | F64[N, M], s: F64[N, M, K] | F64[N, M]) -> None:
    # A union is solved once for each member. A member too short for the
    # axis cannot be the value there.
    reveal_type(np.moveaxis(v, 0, -1))
    reveal_type(np.rollaxis(v, 1))
    if s.ndim > 2:
        reveal_type(np.moveaxis(s, 2, 0))
        reveal_type(np.rollaxis(s, 2))


def wrong(z: F64[N, M], v: F64[K, M] | F64[N, M], ax: int) -> None:
    np.moveaxis(z, ax, 0)[0, 0, 0]
    np.moveaxis(np.zeros((2, 3)), 1, 0) @ np.zeros((5, 2))
    np.moveaxis(v, 3, 0)


if __name__ == "__main__":
    print(channels(np.ones((4, 6, 3)), 2).shape)
    members(np.ones((7, 2)), np.ones((7, 2, 5)))
    print(np.moveaxis(np.ones((7, 2, 5)), 2, 0).shape)
    try:
        wrong(np.ones((2, 3)), np.ones((2, 3)), 1)
    except (IndexError, ValueError) as error:
        print(type(error).__name__)
