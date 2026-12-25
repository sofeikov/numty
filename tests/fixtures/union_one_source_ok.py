"""Operands made of one union variable: their members pair place by place, and other unions keep each pair."""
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
K = TypeVar("K", bound=int)


def outer(x: F64[N], skip: bool) -> F64[int, int]:
    y = x[1:] if skip else x
    reveal_type(y[:, None] - y)
    reveal_type(np.dot(y[:, None], y[None, :]))
    reveal_type(np.einsum("i,j->ij", y, y))
    y.clip(y, y)
    np.trapezoid(y, y)
    np.add.at(y, y.argsort(), y)
    return y[:, None] - y + np.diag(y)


def gram(X: F64[N, D], bias: bool) -> F64[int, int]:
    Z = X[:, 1:] if bias else X
    G = reveal_type(Z.T @ Z)
    sd = Z.std(axis=0)
    reveal_type(G / (sd[:, None] * sd[None, :]))
    return G + np.diag(Z.mean(axis=0))


def projected(X: F64[N, D], by_col: bool) -> None:
    A = X.T if by_col else X
    q, r = np.linalg.qr(A)
    reveal_type(A - q @ (q.T @ A))
    A - q @ r


def best(X: F64[N, D], by_col: bool) -> None:
    A = X.T if by_col else X
    top = A.argmax(axis=1)
    reveal_type(A[np.arange(len(A)), top])
    A[A.argmax(axis=0), np.arange(A.shape[1])] = 0.0
    A[A[:, 0].argsort()]
    for B in (X, X.T):
        B[np.arange(len(B)), B.argmax(axis=1)]


def center(y: F64[N] | F64[N, K]) -> None:
    reveal_type((y - y.mean(axis=0)) / y.std(axis=0))
    reveal_type(y.min(axis=0) < y)


def center_literal(y: F64[7, 2] | F64[7]) -> None:
    reveal_type(y / y.max(axis=0))


def number(r: F64[3] | float) -> None:
    reveal_type(r - r)
    reveal_type(2 * r > r)


def joined(y: F64[K, D], z: F64[N, D], first: bool) -> None:
    v = y if first else z
    reveal_type(np.append(v, v, axis=1))
    reveal_type(np.append(1 - v, v, axis=1))


def two_flags(x: F64[N], one: bool, two: bool) -> None:
    p = x[1:] if one else x
    q = x[1:] if two else x
    reveal_type(p[:, None] * q)
    reveal_type(p[:, None] * (p if two else p[::-1]))
    reveal_type(np.dot(p[:, None], q[None, :]))


def not_called(us: list[F64[N] | F64[3]], u: F64[N] | F64[3]) -> None:
    reveal_type(u[:, None] * (us[0] * u.sum()))


outer(np.ones(5), True)
outer(np.ones(4), False)
gram(np.arange(27.0).reshape(9, 3) ** 2, True)
gram(np.arange(32.0).reshape(8, 4) ** 2, False)
projected(np.ones((5, 3)), True)
projected(np.ones((4, 7)), False)
best(np.ones((5, 3)), True)
best(np.ones((4, 7)), False)
center(np.arange(5.0))
center(np.arange(15.0).reshape(5, 3))
center_literal(np.ones((7, 2)))
center_literal(np.ones(7))
number(np.ones(3))
number(1.5)
joined(np.ones((3, 5)), np.ones((7, 5)), True)
joined(np.ones((3, 5)), np.ones((7, 5)), False)
two_flags(np.ones(4), True, False)
