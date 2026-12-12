"""Issue 581: a copied shape list keeps its length, and fft keeps its shape with a runtime n."""

from typing import TypeVar

import numpy as np

from numty import F64

B = TypeVar("B", bound=int)
N = TypeVar("N", bound=int)
C = TypeVar("C", bound=int)
M = TypeVar("M", bound=int)


def padded(y: F64[C, M], k: int) -> None:
    reveal_type(np.zeros(list(y.shape)))
    pad = list(y.shape)
    pad[-1] = 4
    reveal_type(np.zeros(pad))
    anywhere = list(y.shape)
    anywhere[k] = 1
    reveal_type(np.ones(anywhere))
    grown = list(y.shape)
    grown.append(3)
    reveal_type(np.zeros(grown))


def transforms(x: F64[B, N], b: F64[N], n: int, m: M) -> None:
    reveal_type(np.fft.fft(x, n))
    reveal_type(np.fft.fft(x, n=m))
    reveal_type(np.fft.fft(b, n=2 * len(b)))
    reveal_type(np.fft.rfft(b, n=n))
    reveal_type(np.fft.rfft(b, n=m))
    reveal_type(np.fft.ifft(x, n=n, axis=0))
    reveal_type(np.fft.irfft(np.fft.rfft(b), m))


def joined(a: F64[C, M], k: int | None, j: int) -> None:
    # Same rank: fine for any axis; `None` flattens.
    np.concatenate((a, a), axis=j)
    np.concatenate((a, a[0]), axis=k)
