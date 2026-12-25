"""An array of unknown rank has a shape of unknown length, also for a builder that takes it."""

from typing import TypeVar, reveal_type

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
    np.zeros(np.pad(v, r).shape)[1, 1]
    np.pad(img, r)[1, 1, 1]


if __name__ == "__main__":
    a = np.ones((5, 6))
    print(blur(a, 2).shape, turned(a, (1, 0), [1, 2], np.random.default_rng(0)).shape)
    try:
        wrong(a, np.ones(5), 1)
    except IndexError:
        print("IndexError")
