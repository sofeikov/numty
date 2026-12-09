"""Keys the index rule places (shaperules#92): arrays beside a *Ts, empty axes, a 0-d mask."""
from typing import TypeVarTuple

import numpy as np

from numty import F64, I64

Ts = TypeVarTuple("Ts")


def show(v: F64[5, *Ts, 7], ia: I64[2], z: F64[0, 3], x: F64[3, 4], b: np.ndarray[tuple[()], np.dtype[np.bool_]]) -> None:
    reveal_type(v[0, ..., ia])  # line 12: the block goes in front
    reveal_type(v[ia, ..., ia])
    reveal_type(x[b, ia])
    z[ia]  # line 15: positions on an axis of size 0


if __name__ == "__main__":
    v, ia = np.zeros((5, 6, 6, 7)), np.array([0, 1])
    print(v[0, ..., ia].shape, v[ia, ..., ia].shape, np.zeros((3, 4))[np.array(True), ia].shape)
    try:
        np.zeros((int("0"), 3))[ia]
    except IndexError as error:
        print(type(error).__name__)
