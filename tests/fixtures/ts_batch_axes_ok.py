"""Issue 411: shapes over `*Ts` batch axes from builders, reshape, einsum and index arrays."""
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64, I64

K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def f(shape: tuple[*Ts], k: K, flat: F64[int], p: F64[*Ts, K], c: F64[*Ts, K, K], ii: I64[K]) -> F64[*Ts, K, K]:
    reveal_type(np.zeros(shape + (k, k)))
    reveal_type(np.ones(shape))
    reveal_type(np.empty((*shape, k)))
    reveal_type(flat.reshape(shape + (k,)))
    reveal_type(np.reshape(flat, shape + (k,)))
    reveal_type(np.zeros(p.shape[:-1] + (k,)))
    reveal_type(np.einsum("...j,...k->...jk", p, p))
    reveal_type(np.einsum("...jj->...j", c))
    reveal_type(c[..., ii, ii])
    reveal_type(c[..., ii, :])
    return np.zeros(shape + (k, k))
