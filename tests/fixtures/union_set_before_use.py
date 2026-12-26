"""A local made of a union variable counts as that variable until the variable is bound again."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
K = TypeVar("K", bound=int)


def least_squares(X: F64[N, D], y: F64[N], intercept: bool) -> F64[int]:
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    G = X.T @ X
    b = X.T @ y
    np.linalg.solve(G + np.eye(len(G)), b)
    return np.linalg.solve(G, X.T @ y)


def projected(A: F64[N, D], by_col: bool) -> None:
    if by_col:
        A = A.T
    q, r = np.linalg.qr(A)
    A - q @ (q.T @ A)


def both_cut(X: F64[N, D], Z: F64[N, D], y: F64[N], skip: bool) -> None:
    if skip:
        X = X[3:]
        Z = Z[3:]
        y = y[3:]
    r = y - y.mean()
    np.linalg.lstsq(X, r)
    np.append(X - Z, X, axis=1)
    np.append(X - Z, X[1:], axis=1)  # E: numty-shape


def folds(X: F64[N, D], y: F64[N], intercept: bool) -> None:
    for _ in range(2):
        Z = X[1:]
        if intercept:
            Z = np.column_stack([np.ones(len(Z)), Z])
        G = Z.T @ Z
        np.linalg.solve(G, Z.T @ y[1:])


def centered(y: F64[N] | F64[N, K]) -> None:
    mu = y.mean(axis=0)
    y -= mu
    sd = y.std(axis=0)
    y /= sd
    for _ in range(2):
        low = y.min(axis=0)
        y = y - low


def centered_literal(y: F64[6] | F64[6, 2]) -> None:
    mu = y.mean(axis=0)
    y = y - mu


def set_after(y: F64[6] | F64[6, 2], z: F64[6] | F64[6, 2]) -> None:
    mu = y.mean(axis=0)
    y = z
    y - mu  # E: numty-broadcast


def set_in_the_loop(y: F64[6] | F64[6, 2], z: F64[6] | F64[6, 2]) -> None:
    mu = y.mean(axis=0)
    for _ in range(2):
        y - mu  # E: numty-broadcast
        y = z


def two_flags(X: F64[N, D], y: F64[N], one: bool, two: bool) -> None:
    if one:
        X = X[1:]
    if two:
        y = y[1:]
    r = y - y.mean()
    np.linalg.lstsq(X, r)  # E: numty-shape


def last_axis(y: F64[N] | F64[N, K]) -> None:
    mu = y.mean(axis=-1)
    y -= mu  # E: numty-names


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for flag in (True, False):
        X, y = rng.random((12, 3)), rng.random(12)
        least_squares(X, y, flag)
        projected(X, flag)
        folds(X, y, flag)
        try:
            both_cut(X, X, y, flag)
        except ValueError:
            print("ValueError")
    for v in (rng.random(6), rng.random((6, 2))):
        centered(v.copy())
        centered_literal(v)
