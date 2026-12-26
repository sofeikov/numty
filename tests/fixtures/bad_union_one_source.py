"""A mismatch between the members of one place is reported."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
K = TypeVar("K", bound=int)


def outer(x: F64[N], skip: bool) -> None:
    y = x[1:] if skip else x
    (y[:, None] - y) + np.diag(y[1:])  # E: numty-broadcast
    y - y[1:]  # E: numty-broadcast
    y.clip(y[1:], None)  # E: numty-broadcast


def halves(x: F64[N]) -> None:
    y = x[:-1] if len(x) % 2 else x
    y[::2] - y[1::2]  # E: numty-names


def best(X: F64[N, D], by_col: bool) -> None:
    A = X.T if by_col else X
    A[np.arange(len(A)), A.argmax(axis=0)]  # E: numty-names
    A[A[0].argsort()]  # E: numty-names


def wide(X: F64[5, 3], by_col: bool) -> None:
    A = X.T if by_col else X
    np.dot(A, A)  # E: numty-shape
    A @ A  # E: numty-shape
    np.matmul(A, A)  # E: numty-shape
    A.dot(A)  # E: numty-shape
    np.trapezoid(A, A[:, 0], axis=1)  # E: numty-shape
    A[np.arange(5)]  # E: numty-axis


def center(y: F64[N, D] | F64[N, D, K]) -> None:
    y - y.mean(axis=1)  # E: numty-names


def solved(A: F64[N, N] | F64[K, K], b: F64[K] | F64[N], c: F64[N], v: F64[N, 3] | F64[N, 4]) -> None:
    np.linalg.solve(A, b)  # E: numty-names
    np.linalg.solve(A, c)  # E: numty-names
    np.linalg.lstsq(A, b)  # E: numty-names
    np.append(v, np.ones((1, 3)), axis=0)  # E: numty-shape
    np.append(v, v[:, :1], axis=0)  # E: numty-shape
