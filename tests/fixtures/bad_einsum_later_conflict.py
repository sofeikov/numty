"""einsum: what never fits is reported behind a label that cannot be decided."""
from typing import TypeVar

import numpy as np
from numty import F64

M = TypeVar("M", bound=int)


def f(a: F64[3, 2, 2], b: F64[2, M, M], c: F64[M, 4], d: F64[M, 5], e: F64[3, M, M]) -> None:
    np.einsum("...ij,...jk->...ik", a, b)  # E: j is 2 against M, the ellipsis is 3 against 2
    np.einsum("ij,ik,jk->", c, d, c)  # E: j is 4 against M, k is 5 against 4
    reveal_type(np.einsum("...ij,...jk->...ik", a, e))  # j is 2 against M: not decided
    reveal_type(np.einsum("...ij,...jk->...ik", a, a))
