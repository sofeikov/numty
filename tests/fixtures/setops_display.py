"""Set operations and np.unique with list displays: the arrays numpy makes of them."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64, I64

N = TypeVar("N", bound=int)


def sets(v: F64[N], i: I64[N]) -> None:
    reveal_type(np.setdiff1d(v, [1.0]))
    reveal_type(np.union1d(i, [1, 2]))
    reveal_type(np.intersect1d([1, 2, 3], i))
    reveal_type(np.setxor1d(v, (1.0, 2.0)))
    reveal_type(np.unique([3, 1, 1]))
    reveal_type(np.unique([[1.0, 2.0], [2.0, 3.0]], axis=0))


if __name__ == "__main__":
    v = np.ones(4)
    i = np.arange(4)
    print(
        np.setdiff1d(v, [1.0]).dtype,
        np.union1d(i, [1, 2]).dtype,
        np.intersect1d([1, 2, 3], i).dtype,
        np.setxor1d(v, (1.0, 2.0)).dtype,
        np.unique([3, 1, 1]).dtype,
        np.unique([[1.0, 2.0], [2.0, 3.0]], axis=0).shape,
    )
