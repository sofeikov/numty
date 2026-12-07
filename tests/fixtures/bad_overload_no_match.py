"""Issue 416: a call that matches no overload item is one error.

`x` is (D, P) and `colorize` takes (D,) or (P, D). mypy reports the
argument against the first item and gave the call that item's return
type, (D,), so the `+` and the return failed on it too. The call's
type is Any now: the [arg-type] error stands, with a note naming the
item of the argument's rank.
"""
from typing import Generic, TypeVar, overload

import numpy as np

from numty import F64

P = TypeVar("P", bound=int)
D = TypeVar("D", bound=int)


class Cov(Generic[D]):
    @overload
    def colorize(self, x: F64[D]) -> F64[D]: ...
    @overload
    def colorize(self, x: F64[P, D]) -> F64[P, D]: ...
    def colorize(self, x: F64[D] | F64[P, D]) -> F64[D] | F64[P, D]:
        return x


def rvs(mean: F64[D], cov: Cov[D], x: F64[D, P]) -> F64[P, D]:
    return mean + cov.colorize(x)  # E: arg-type, with a note


if __name__ == "__main__":
    print(np.zeros((3, 2)).shape)
