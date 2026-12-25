"""A sum, a product or a fold of sizes is an int, not the size of one item."""
import math
import operator
from functools import reduce
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def folds(xs: list[F64[N]], q: F64[N, N], c: F64[3, 3]) -> None:
    n = len(xs[0])
    reveal_type(np.zeros(sum(len(a) for a in xs)))
    reveal_type(np.zeros(sum([n, n], n)))
    reveal_type(np.zeros(math.prod([n, n])))
    reveal_type(np.zeros(math.prod(q.shape)))
    reveal_type(np.zeros(reduce(operator.mul, (n, n))))
    reveal_type(np.zeros(reduce(operator.mul, c.shape)))
    reveal_type(np.zeros(list(accumulate([n, n]))[-1]))
    # These give one of the items.
    reveal_type(np.zeros(reduce(max, (n, n))))
    reveal_type(np.zeros(max(n, n)))
    # No size among the items.
    reveal_type(sum(xs))


def one_of_two(ns: list[Literal[1, 2]]) -> Literal[1, 2]:
    return reduce(lambda a, b: a if a > b else b, ns)


def larger(a: N, b: N) -> N:
    return max(a, b)


def largest(ns: list[N]) -> N:
    return reduce(larger, ns)


def running(ns: list[N]) -> list[N]:
    return list(accumulate(ns, larger))


def untyped(a, b):  # type: ignore[no-untyped-def]
    return a * b


def by_an_untyped_function(x: F64[N]) -> None:
    n = len(x)
    reveal_type(np.zeros(reduce(untyped, (n, n))))
    reveal_type(np.zeros(reduce(np.multiply, (n, n))))


def twice(x: F64[N]) -> F64["2*N"]:
    n = len(x)
    return np.zeros(sum([n, n])) + np.tile(x, 2)


folds([np.ones(4)] * 3, np.ones((4, 4)), np.ones((3, 3)))
twice(np.ones(4))
one_of_two([1, 2])
largest([4, 4])
running([4, 4])
by_an_untyped_function(np.ones(4))
