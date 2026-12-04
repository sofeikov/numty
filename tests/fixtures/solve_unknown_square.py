"""linalg.solve of a matrix of unknown sizes keeps b's shape (issue 405)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def lft(C: F64["p n"], ny: int, nu: int, a: F64[N, M], b: F64[N]) -> None:
    F = np.vstack([np.hstack([np.eye(ny), np.zeros((ny, nu))]), np.hstack([np.zeros((nu, ny)), np.eye(nu)])])
    rhs = np.vstack([C[:ny, :], np.zeros((nu, C.shape[1]))])
    reveal_type(np.linalg.solve(F, rhs))
    reveal_type(np.linalg.solve(F, rhs[:, 0]))
    reveal_type(np.linalg.solve(a, b))


def qr_solve(X: F64[N, M], y: F64[N]) -> None:
    Q, R = np.linalg.qr(X)
    reveal_type(np.linalg.solve(R, Q.T @ y))


def block_solve(C: F64["p n"], ny: int, nu: int) -> None:
    F = np.block([[np.eye(ny), np.zeros((ny, nu))], [np.zeros((nu, ny)), np.eye(nu)]])
    rhs = np.block([[C[:ny, :]], [np.zeros((nu, C.shape[1]))]])
    reveal_type(F)
    reveal_type(np.linalg.solve(F, rhs))
