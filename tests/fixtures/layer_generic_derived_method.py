"""Generic class with derived-dim method signatures and per-instance ?U isolation (#560)."""
from typing import Generic, TypeVar

import numpy as np

from numty import F64, batch

I = TypeVar("I", bound=int)
O = TypeVar("O", bound=int)


class PadLayer(Generic[I, O]):
    def __init__(self, w: F64[I, O]) -> None:
        self.p = np.pad(w, 1)  # (I+2, O+2)
        self.sel = w[w > 0]    # (?U,)

    def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]:
        return x @ self.p


pl = PadLayer(np.zeros((3, 4)))
reveal_type(pl.p)
reveal_type(pl.forward(np.zeros((8, 5))))
pl.forward(np.zeros((8, 6)))  # 6 != 5 (I+2)

# Two instances must not share a single-site ?U as provably equal.
pl2 = PadLayer(np.zeros((3, 4)))
reveal_type(pl.sel + pl.sel)
reveal_type(pl.sel + pl2.sel)
