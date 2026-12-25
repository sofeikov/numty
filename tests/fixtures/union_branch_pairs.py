"""Two arrays changed in one branch: the members of the two unions pair place by place."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def masked(x: F64[N, D], y: F64[N]) -> F64[D]:
    ok = np.isfinite(y)
    if not ok.all():
        x = x[ok]
        y = y[ok]
    reveal_type(x * y[:, None])
    reveal_type(y[:, None] - x)
    reveal_type(x[:, 0] > y)
    return (x * y[:, None]).sum(axis=0)


def strided(x: F64[N, D], y: F64[N], half: bool) -> F64[D]:
    if half:
        x = x[::2]
        y = y[::2]
    reveal_type(x.T * y)
    y += x[:, 0]
    return (x.T * y).sum(axis=1)


def in_a_loop(x: F64[N, D], y: F64[N], w: F64[D]) -> F64[D]:
    for _ in range(2):
        ok = y - x @ w > 0
        x = x[ok]
        y = y[ok]
    return (x * y[:, None]).sum(axis=0) + x.T @ y


masked(np.ones((5, 2)), np.ones(5))
masked(np.ones((4, 3)), np.array([1.0, np.nan, 2.0, 3.0]))
strided(np.ones((5, 2)), np.ones(5), True)
in_a_loop(np.ones((5, 2)), np.arange(5.0), np.ones(2))
