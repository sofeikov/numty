"""einsum: a label that is the literal 1 on one operand and a size on another (issue 413)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
B = TypeVar("B", bound=int)


def f(X: F64[B, M, N], Xi: F64[int, M, N], row: F64[M, M]) -> None:
    Xt = X.transpose(0, 2, 1)
    lifted = row[np.newaxis, ...]
    reveal_type(np.einsum("nij,jk->nik", Xt, row))
    reveal_type(np.einsum("nij,njk->nik", Xt, lifted))
    reveal_type(np.einsum("njk,nij->nik", lifted, Xt))
    reveal_type(np.einsum("nij,njk->nik", X, lifted))
    reveal_type(np.einsum("nij,njk->nik", Xi, lifted))
    reveal_type(np.identity(X.shape[2]) + np.einsum("nij,njk->nik", Xt, lifted))
    reveal_type(np.einsum("nn->n", np.zeros((1, 3))))
