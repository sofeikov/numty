"""Products no sizes make run: over `*Ts`, and with the inner and the batch sizes taken together (issue 595)."""
from collections.abc import Callable, Iterator
from typing import Any, TypeVar, TypeVarTuple

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
J = TypeVar("J", bound=int)
Ts = TypeVarTuple("Ts")


def run_vector(x: F64[*Ts, 3], w: F64[4]) -> None:
    x @ w


def run_matrix(x: F64[*Ts, 3], w: F64[4, 2]) -> None:
    np.matmul(x, w)


def run_names(x: F64[*Ts, K], w: F64[J, M]) -> None:
    x @ w


def coupled(x: F64[N, 2, N], y: F64[3, 4, 5]) -> None:
    x @ y


def coupled_formula(x: F64[N, 2, "N+1"], y: F64[5, 4, 5]) -> None:
    x @ y


def coupled_vecdot(x: F64[N, N], y: F64[3, 4]) -> None:
    np.vecdot(x, y)


def coupled_run(x: F64[*Ts, N, N], y: F64[3, 4]) -> None:
    np.vecdot(x, y)


def coupled_matvec(x: F64[N, 2, N], y: F64[3, 4]) -> None:
    np.matvec(x, y)


def squares(x: F64["N*N"], y: F64["2*N+1"]) -> None:
    x @ y


def square_rows(x: F64["N*N", 2], y: F64["2*N+1", 2]) -> None:
    np.concatenate([x, y], axis=1)


def square_total(x: F64[N, N], y: F64["2*N+1"]) -> None:
    x.reshape(y.shape[0])


def calls() -> Iterator[tuple[Callable[..., Any], list[tuple[int, ...]]]]:
    for prefix in ((), (1,), (2,), (3, 2)):
        yield run_vector, [(*prefix, 3), (4,)]
        yield run_matrix, [(*prefix, 3), (4, 2)]
        for n in range(6):
            yield coupled_run, [(*prefix, n, n), (3, 4)]
    for n in range(8):
        yield coupled, [(n, 2, n), (3, 4, 5)]
        yield coupled_formula, [(n, 2, n + 1), (5, 4, 5)]
        yield coupled_vecdot, [(n, n), (3, 4)]
        yield coupled_matvec, [(n, 2, n), (3, 4)]
        yield squares, [(n * n,), (2 * n + 1,)]
        yield square_rows, [(n * n, 2), (2 * n + 1, 2)]
        yield square_total, [(n, n), (2 * n + 1,)]


if __name__ == "__main__":
    for call, shapes in calls():
        try:
            call(*(np.ones(shape) for shape in shapes))
        except ValueError:
            continue
        print(call.__name__, "ran with", shapes)
    print("done")
