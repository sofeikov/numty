"""np.lexsort has the shape of one key: a tuple of keys, or an array whose first axis counts them."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def order(v: F64[N], i: I64[N], m: F64[K, N], b: F32[N, K], w: F64[K]) -> I64[N]:
    reveal_type(np.lexsort((v, i)))
    reveal_type(np.lexsort((b, b)))
    reveal_type(np.lexsort(m))
    reveal_type(np.lexsort(np.ones((3, 2, 5))))
    reveal_type(np.lexsort((v, w)))
    reveal_type(np.lexsort(v))
    reveal_type(np.lexsort((v, i), axis=0))
    return np.lexsort((v, i))


if __name__ == "__main__":
    a = np.arange(5.0)
    print(np.lexsort((a, a)).shape, np.lexsort(np.ones((3, 2, 5))).shape, np.lexsort((a, a)).dtype)
