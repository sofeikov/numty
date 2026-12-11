"""Non-generic class storing method-scoped dims reports scope leak (#560, #28 audit A)."""
import numpy as np

from numty import F64, batch, inp, matmul, out


class BadLinear:
    def __init__(self, w: F64[inp, out]) -> None:
        self.w = w

    def __call__(self, x: F64[batch, inp]) -> F64[batch, out]:
        return matmul(x, self.w)
