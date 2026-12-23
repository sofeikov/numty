"""tensordot sums two axes by default: a 1-D operand never has them, whatever the sizes."""
from typing import TypeVar

from typing_extensions import TypeVarTuple, Unpack

import numpy as np

from numty import F64, FlexArray

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
Ts = TypeVarTuple("Ts")


def show(
    v: F64[N],
    m: F64[M, 4],
    i: F64[int],
    j: F64[int, int],
    t: FlexArray[tuple[Unpack[Ts], N], np.dtype[np.float64]],  # type: ignore[type-var]
) -> None:
    np.tensordot(v, m)  # line 22: the first operand is short
    np.tensordot(m, v)  # the second is, and M may be N or not
    np.linalg.tensordot(m, v)
    np.tensordot(m, v, axes=([0, 1], [0, 1]))  # line 25: the same axes as lists
    np.tensordot(j, i)  # sizes that are not followed, of a known rank
    np.tensordot(t, v)  # line 27: whatever *Ts is
    np.tensordot(m, m)  # 4 may be M
    np.tensordot(m, v, axes=0)
    np.tensordot(m, v, axes=([0], [0]))
    np.tensordot(j, i, axes=1)
    np.tensordot(t, t)  # line 32: *Ts may be long enough


if __name__ == "__main__":
    for a, b in (((4,), (4, 4)), ((3, 4), (3,)), ((3, 4), (5,)), ((2, 3, 4), (3,))):
        try:
            np.tensordot(np.ones(a), np.ones(b))
        except (ValueError, IndexError) as error:
            print(type(error).__name__)
