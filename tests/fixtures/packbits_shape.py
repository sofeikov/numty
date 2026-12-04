"""np.packbits and np.unpackbits: eight bits to a byte along an axis, as uint8."""

from typing import TypeVar

import numpy as np

from numty import I64, U8, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def bits(b: Bool[N, K], u: U8[N, K], i: I64[N, K], c: int) -> Bool[N, K]:
    reveal_type(np.packbits(b, axis=1))
    reveal_type(np.packbits(b, axis=-1) | b[:, ::8])
    reveal_type(np.packbits(i, 0))
    reveal_type(np.packbits(np.ones((3, 10), np.bool), axis=1))
    reveal_type(np.packbits(np.ones((3, 10), np.bool)))
    reveal_type(np.packbits(b, axis=2))
    reveal_type(np.unpackbits(u, axis=0))
    reveal_type(np.unpackbits(u, axis=1, count=5))
    reveal_type(np.unpackbits(u, axis=1, count=-3))
    reveal_type(np.unpackbits(u))
    reveal_type(np.unpackbits(np.ones((2, 3), np.uint8), count=-2))
    reveal_type(np.unpackbits(u, axis=1, count=c))
    packed = np.packbits(b, axis=1)
    return np.unpackbits(packed, axis=1, count=b.shape[1]).astype(bool)


if __name__ == "__main__":
    flags = np.ones((3, 10), np.bool)
    print(np.packbits(flags, axis=1).shape, np.packbits(flags).shape, np.unpackbits(np.ones((2, 3), np.uint8), count=-2).shape)
