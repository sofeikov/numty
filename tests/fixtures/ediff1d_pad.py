"""np.ediff1d with to_begin= and to_end=: each adds its flattened length."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def padded(
    v: np.ndarray[tuple[N], F],
    w: np.ndarray[tuple[K], F],
    i: np.ndarray[tuple[N], np.dtype[np.int64]],
    u: np.ndarray[tuple[N], np.dtype[np.uint8]],
) -> None:
    reveal_type(np.ediff1d(v, to_begin=0))
    reveal_type(np.ediff1d(v, to_begin=0.0, to_end=[1, 2]))
    reveal_type(np.ediff1d(v, to_end=w))
    reveal_type(np.ediff1d(np.ones((2, 3)), to_begin=np.zeros((2, 2)), to_end=np.float32(2)))
    reveal_type(np.ediff1d(i, to_begin=np.uint8(1)))
    reveal_type(np.ediff1d(u, to_begin=True))
    reveal_type(np.ediff1d(u, to_begin=0))
    reveal_type(np.ediff1d(i, to_end=0.5))
    bad = np.ediff1d(np.ones(5), to_begin=0.0) * np.ones(4)  # E: 5 vs 4


if __name__ == "__main__":
    v = np.arange(5.0)
    i = np.arange(5)
    u = np.arange(5, dtype=np.uint8)
    print(
        np.ediff1d(v, to_begin=0).shape,
        np.ediff1d(v, to_begin=0.0, to_end=[1, 2]).shape,
        np.ediff1d(v, to_end=np.ones(3)).shape,
        np.ediff1d(np.ones((2, 3)), to_begin=np.zeros((2, 2)), to_end=np.float32(2)).shape,
        np.ediff1d(i, to_begin=np.uint8(1)).dtype,
        np.ediff1d(u, to_begin=True).dtype,
    )
    for ary, kwargs in ((u, {"to_begin": 0}), (i, {"to_end": 0.5})):
        try:
            np.ediff1d(ary, **kwargs)
        except TypeError:
            print("TypeError")
