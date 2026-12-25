"""The positions of a call are followed to the place that uses them."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", np.float32, np.float64)


def certain(x: F64[3], a: F64[N], b: F64["N+1"], flag: bool) -> None:
    x[np.arange(5)]  # E
    i = np.arange(5)
    x[i]  # E
    x[np.arange(5)[::-1]]  # E: every position still
    x[np.arange(5).copy()]  # E
    x[np.arange(5).astype(np.int32)]  # E
    j, _ = np.arange(5), 0
    x[j]  # E
    k = np.arange(5) if flag else np.zeros(5, dtype=np.int64)
    x[k]  # E: one branch overruns
    a[b.argsort()]  # E
    m = np.arange(5)
    x[m]  # E: before the write
    m[:] = 0
    x[m]
    h = np.arange(5)
    copy, same = h.copy(), h
    x[same]  # E: nothing is written yet
    h[:] = 0
    x[copy]  # E: a copy is another array


def possible(a: F64[N], b: F64["N+1"]) -> None:
    a[np.nonzero(b)[0]]  # E (numty-names)
    (kept,) = np.nonzero(b)
    a[kept]  # E (numty-names)
    a[np.argsort(b)[:2]]  # E (numty-names): a selection holds some of the positions


def constrained(x: F64[3], a: D) -> D:
    i = np.arange(5)
    x[i]  # E: the body is checked once per constraint
    return a


rows = np.arange(5)
try:
    np.zeros(3)[rows]  # E
except IndexError:
    print("IndexError")


def inside(x: F64[3]) -> None:
    x[rows]  # E: a name of the module


if __name__ == "__main__":
    for run in (inside, lambda x: constrained(x, np.float64(1.0))):
        try:
            run(np.zeros(3))
        except IndexError:
            print("IndexError")
