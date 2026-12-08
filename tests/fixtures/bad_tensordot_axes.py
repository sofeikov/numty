"""tensordot axes numpy refuses: which are refused is shaperules' `tensordot`."""
from typing import Literal

from typing_extensions import TypeVarTuple, Unpack

import numpy as np

from numty import F64, FlexArray

Ts = TypeVarTuple("Ts")


def show(
    x: F64[3, 4],
    y: FlexArray[tuple[Unpack[Ts], Literal[3], Literal[4]], np.dtype[np.float64]],  # type: ignore[type-var]
) -> None:
    np.tensordot(x, x, 3)  # line 17: more axes than either operand has
    np.tensordot(x, x, axes=([2], [0]))  # axis 2 of a 2-d array
    np.tensordot(x, x, axes=([0], [0, 1]))  # line 19: lists of different lengths
    np.tensordot(x, x, axes=([0, -2], [1, 1]))  # axis 0 twice
    np.tensordot(y, x, axes=([-2, -2], [1, 1]))  # line 21: the same over a `*Ts`
    np.tensordot(y, x, axes=([-1], [0, 1]))
    reveal_type(np.tensordot(x, x, -1))  # line 23: a count below 0 is the outer product


if __name__ == "__main__":
    a = np.zeros((3, 4))
    for axes in (3, ([2], [0]), ([0], [0, 1]), ([0, -2], [1, 1])):
        try:
            np.tensordot(a, a, axes)
        except (ValueError, IndexError) as error:
            print(type(error).__name__)
    print(np.tensordot(a, a, -1).shape)
