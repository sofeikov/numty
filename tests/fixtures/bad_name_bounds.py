"""Blocks split or placed at the wrong size are reported (issue 407)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
S = TypeVar("S", bound=int)


def feedback(E: F64[M, "P+S"], D1: F64[P, M]) -> F64[P, P]:
    m = D1.shape[1]
    return np.eye(D1.shape[0]) + D1 @ E[:, :m]  # E: (P, P) + (P, M)


def swapped(B1: F64[N, M], B2: F64[S, P]) -> None:
    n, m = B1.shape[0], B1.shape[1]
    B = np.zeros((n + B2.shape[0], m + B2.shape[1]))
    B[m:, n:] = B2  # E: offsets swapped


def corner(B1: F64[N, M], B2: F64[S, P]) -> None:
    n, m = B1.shape[0], B1.shape[1]
    B = np.zeros((n + B2.shape[0], m + B2.shape[1]))
    B[:m, :n] = B1  # E: (N, M) into (M, N)


if __name__ == "__main__":
    for f, args in (
        (feedback, (np.ones((3, 5)), np.ones((2, 3)))),
        (swapped, (np.ones((2, 3)), np.ones((4, 5)))),
        (corner, (np.ones((2, 3)), np.ones((4, 5)))),
    ):
        try:
            f(*args)
        except ValueError:
            print("ValueError")
