"""Which axes the message names where no sizes fit all axes at once (issue 614)."""
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def stack(x: F64["N+M", "N-M"]) -> None:
    np.stack([x, np.ones((10, 3))])


def vecdot(x: F64[N, "N+2", 3]) -> None:
    np.vecdot(x, np.ones((2, 2, 3)))


def open_axis(x: F64[N, "N+2", K], y: F64[2, 2, M]) -> None:
    x + y  # K and M can be equal: they are not in the message


def no_test(x: F64["N+M", "N+2*M"]) -> None:
    np.tensordot(x, np.ones((7, 12)), axes=2)  # N = 2 and M = 5 fit


def under_a_test(x: F64["N+M", "N+2*M"], n: F64[N]) -> None:
    if n.shape[0] > 2:
        np.tensordot(x, np.ones((7, 12)), axes=2)


def too_short(x: F64["N+M", "N-M", "N-6"], y: F64[7, 3, "N-6"]) -> None:
    x + y  # N = 5 and M = 2 fit the first two axes, and N-6 is then no size


def inner_in_doubt(x: F64[N, "N+2", 2, 3], y: F64[2, 2, "K+1", "K+2"]) -> None:
    x @ y  # the stacks never fit, whatever K is


def inner_decides(x: F64[N, M, 2, "N+M"], y: F64[2, 2, 5, 4]) -> None:
    x @ y


def calls() -> Iterator[tuple[Callable[..., None], list[tuple[int, ...]]]]:
    for n in range(12):
        yield vecdot, [(n, n + 2, 3)]
        for m in range(12):
            yield open_axis, [(n, n + 2, m), (2, 2, m)]
            yield inner_in_doubt, [(n, n + 2, 2, 3), (2, 2, m + 1, m + 2)]
            yield inner_decides, [(n, m, 2, n + m), (2, 2, 5, 4)]
            if n > 2:
                yield under_a_test, [(n + m, n + 2 * m), (n,)]
            if n >= m:
                yield stack, [(n + m, n - m)]
            if n >= max(m, 6):
                yield too_short, [(n + m, n - m, n - 6), (7, 3, n - 6)]


if __name__ == "__main__":
    for call, shapes in calls():
        arrays: list[Any] = [np.ones(shape) for shape in shapes]
        try:
            call(*arrays)
        except ValueError:
            continue
        print(call.__name__, "ran with", shapes)
    no_test(np.ones((7, 12)))
    print("no_test runs")
