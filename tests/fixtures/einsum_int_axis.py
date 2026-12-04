"""einsum with an `int` axis on an operand (issue 413)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
B = TypeVar("B", bound=int)


def f(X: F64[B, M, N], Xi: F64[int, M, N], row: F64[M, M], sq: F64[N, N], v: F64[int]) -> None:
    reveal_type(np.einsum("nij,njk->nik", Xi, sq[np.newaxis, ...]))
    reveal_type(np.einsum("nij,jk->nik", Xi, sq))
    reveal_type(np.einsum("nij,nij->n", Xi, X))
    reveal_type(np.einsum("nij,nij->n", X, Xi))
    reveal_type(np.einsum("i,j->ij", v, np.ones(3)))
    reveal_type(np.einsum("i,i->i", v, np.ones(3)))
    reveal_type(np.einsum("nij,njk->nik", Xi, row[np.newaxis, ...]))  # E: j is N and M
