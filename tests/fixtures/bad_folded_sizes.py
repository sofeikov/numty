"""A product of sizes, or one of them, where another size is declared."""
import operator
from functools import reduce
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def product(ns: list[N]) -> N:
    return reduce(operator.mul, ns)  # E: return-value


def largest(ns: list[N]) -> F64["N+1"]:
    return np.zeros(reduce(lambda a, b: a if a > b else b, ns))  # E: return-value
