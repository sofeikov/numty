"""An einsum that contracts every label is a numpy scalar, as np.trace and np.dot of vectors are."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def contracted(v: F64[N], m: F64[N, N], a: F64[N, K], w: F32[N]) -> float:
    reveal_type(np.einsum("i,i->", v, v))
    reveal_type(np.einsum("i,i", v, v))
    reveal_type(np.einsum("ii", m))
    reveal_type(np.einsum("ij->", a))
    reveal_type(np.einsum("i,i->", w, w))
    reveal_type(np.einsum("ij->j", a))
    total: float = np.einsum("ij,ij->", a, a)
    return total


if __name__ == "__main__":
    v, w = np.ones(3), np.ones(3, np.float32)
    print(type(np.einsum("i,i->", v, v)).__name__, type(np.einsum("ii", np.eye(3))).__name__, type(np.einsum("i,i->", w, w)).__name__)
