"""Issue 416: a call that matches an overload item keeps the item's type.

Only a call that matches no item is Any; these match the first or the
second item, and the `+` and the return check the item's return type.
"""
from typing import TYPE_CHECKING, Generic, Literal, TypeVar, overload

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


@overload
def color(x: F64[Literal[3]]) -> F64[Literal[3]]: ...
@overload
def color(x: F64[P, Literal[3]]) -> F64[P, Literal[3]]: ...
def color(x: F64[Literal[3]] | F64[P, Literal[3]]) -> F64[Literal[3]] | F64[P, Literal[3]]:
    return x


def rvs(mean: F64[D], cov: Cov[D], x: F64[P, D], w: F64[D]) -> F64[P, D]:
    if TYPE_CHECKING:
        reveal_type(cov.colorize(x))
        reveal_type(cov.colorize(w))
        reveal_type(color(np.zeros((2, 3))))
    return mean + cov.colorize(x)


if __name__ == "__main__":
    print(rvs(np.zeros(3), Cov(), np.ones((2, 3)), np.zeros(3)).shape)
