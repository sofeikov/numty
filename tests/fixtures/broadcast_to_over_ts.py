"""broadcast_to with a *Ts in the array or in the target (shaperules#99)."""
from typing import TypeVarTuple

import numpy as np

from numty import F64

Ts = TypeVarTuple("Ts")


def show(a: F64[*Ts, 3], b: F64[4], c: F64[3], d: F64[5, *Ts, 3], e: F64[4, *Ts, 3]) -> None:
    reveal_type(np.broadcast_to(c, a.shape))  # line 12
    reveal_type(np.broadcast_to(a, a.shape))
    np.broadcast_to(b, a.shape)  # line 14: 4 against 3 at every length of Ts
    np.broadcast_to(d, e.shape)  # line 15: 5 against 4 at every length of Ts


if __name__ == "__main__":
    a = np.zeros((2, 7, 3))
    print(np.broadcast_to(np.zeros(3), a.shape).shape, np.broadcast_to(a, a.shape).shape)
    five, four = int("5"), int("4")  # sizes mypy does not read: these calls are the ones numty reports above
    d, e = np.zeros((five, 7, 3)), np.zeros((four, 7, 3))
    for call in (lambda: np.broadcast_to(np.zeros(four), a.shape), lambda: np.broadcast_to(d, e.shape)):
        try:
            call()
        except ValueError as error:
            print(type(error).__name__)
