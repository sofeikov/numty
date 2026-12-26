"""An array of unknown rank has a shape of unknown length, also for a builder that takes it."""

from typing import Any, TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def blur(img: F64[N, M], r: int) -> F64[int, int]:
    padded = np.pad(img, r, mode="edge")
    reveal_type(padded)
    out = np.zeros(padded.shape)
    out[r:-r, r:-r] = img
    noise = np.random.normal(size=padded.shape)
    noise[0, 0] = 0.0
    return out


def smoothed(img: F64[N, M], r: int) -> F64[N, M]:
    # The sizes of `np.pad(img, r)` are not known, and they fit a name.
    p = np.pad(img, r)
    middle: F64[N, M] = p[r:-r, r:-r]
    win = np.lib.stride_tricks.sliding_window_view(p, (2 * r + 1, 2 * r + 1))
    return win.mean(axis=(2, 3)) + middle


def alloc(shape: tuple[N, M]) -> F64[N, M]:
    return np.zeros(shape)


def filled(img: np.ndarray[Any, np.dtype[np.float64]]) -> F64[int, int]:
    out = alloc(img.shape)
    out[0, 0] = 1.0
    return out


def turned(img: F64[N, M], perm: tuple[int, ...], widths: list[int], rng: np.random.Generator) -> F64[int, int]:
    p = np.transpose(img, perm)
    reveal_type(p.shape)
    q = np.pad(img, widths)
    noise = rng.normal(size=q.shape)
    noise[0, 0] = 0.0
    out = np.ones(p.shape)
    out[1, 1] = 2.0
    np.full(p.shape, 1.0)[1, 1] = 2.0
    return out


def wrong(img: F64[N, M], v: F64[N], r: int) -> None:
    np.pad(v, r)[1, 1]
    np.pad(img, r)[1, 1, 1]


if __name__ == "__main__":
    a = np.ones((5, 6))
    print(blur(a, 2).shape, smoothed(a, 1).shape, filled(a).shape, turned(a, (1, 0), [1, 2], np.random.default_rng(0)).shape)
    try:
        wrong(a, np.ones(5), 1)
    except IndexError:
        print("IndexError")
