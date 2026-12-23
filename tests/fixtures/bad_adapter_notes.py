"""mypy's own shape errors, each with the one view pipeline that gives the declared shape (issue 597)."""
from typing import Generic, Optional, TypeVar

import numpy as np

from numty import F32

B = TypeVar("B", bound=int)
T = TypeVar("T", bound=int)
H = TypeVar("H", bound=int)
D = TypeVar("D", bound=int)
N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def split(x: F32["B T H*D"], q: F32[H, D]) -> F32[B, H, T, D]:
    return x


def merge(x: F32[B, H, T, D]) -> F32["B T H*D"]:
    y = x * 2
    return y


def swap(x: F32[N, M], none: bool) -> Optional[F32[M, N]]:
    if none:
        return None
    return np.sqrt(x)


def local(x: F32["B T H*D"], h: H) -> F32[B, T, H, D]:
    y: F32[B, T, H, D] = x
    return y


def column(x: F32[N]) -> F32[N, 1]:
    return x


def attend(q: F32[B, H, T, D], w: F32[H]) -> F32[B, H, T, D]:
    return q


def call(x: F32["B T K*D"], w: F32[K], d: F32[D]) -> F32[B, K, T, D]:
    return attend(w=w, q=x)


class Layer(Generic[N, M]):
    def __init__(self, w: F32[N, M]) -> None:
        self.w: F32[N, M] = w

    def load(self, v: F32[M, N]) -> None:
        self.w = v


def channels_last(x: F32[B, 3, H, D]) -> F32[B, H, D, 3]:
    return x + 1


def literal(x: F32[4, 3]) -> F32[3, 4]:
    return x


if __name__ == "__main__":
    def ones(*shape: int):
        return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    print(split(ones(2, 5, 12), ones(3, 4)).shape)
    print(merge(ones(2, 3, 5, 4)).shape)
    turned = swap(ones(2, 5), False)
    assert turned is not None
    print(turned.shape)
    print(local(ones(2, 5, 12), 3).shape)
    print(column(ones(5)).shape)
    print(call(ones(2, 5, 12), ones(3), ones(4)).shape)
    layer = Layer(ones(2, 5))
    layer.load(ones(5, 2))
    print(layer.w.shape)
    print(channels_last(ones(2, 3, 5, 4)).shape)
    print(literal(ones(4, 3)).shape)
