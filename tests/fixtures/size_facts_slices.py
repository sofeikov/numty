"""Tests on sizes that stop at 0 (issue 596): `x[2:]` is typed N-2 and has max(N-2, 0) entries."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def both_empty(x: F64[N], y: F64[M]) -> None:
    if len(y) == 0:
        np.diff(x) + np.diff(y)  # E: names (runs at N = 1)
        np.ones((3, 0)) @ np.diff(y)


def head_empty(x: F64[N, K]) -> None:
    # N is 0, 1 or 2.
    head = x[:-2]
    if head.shape[0] == 0:
        x.T @ np.ones(1)
        x.squeeze(0)
        x.T @ np.ones(3)  # E: shape


def short(x: F64[N], y: F64[M]) -> None:
    if x.shape[0] < 2:
        x[2:] + y  # E: names (runs at M = 1)
        np.stack([x[2:], y])  # E: names (runs at M = 0)
    if x.shape[0] == 0:
        np.diff(x) + np.zeros(0)


def rest_empty(x: F64[N], y: F64[M]) -> None:
    # N <= M, not N == M.
    rest = x[y.shape[0]:]
    if rest.shape[0] == 0:
        x @ y  # E: names


def not_empty(x: F64[N], y: F64[M]) -> None:
    rest = x[2:]
    if rest.shape[0] == 3:
        x + np.ones(5)
        x + np.ones(4)  # E: broadcast
    if rest.shape[0] != 0:
        x @ np.ones(2)  # E: shape
    if rest.shape == y.shape and len(y) > 0:
        rest + y


def written_out(x: F64[N]) -> None:
    # `n - 1` is a number and does not stop at 0.
    if x.shape[0] - 1 == 0:
        x + np.ones(3)
        x @ np.ones(3)  # E: shape


class Model:
    """The N of `__init__` is not the N of `use`."""

    def __init__(self, a: F64[N, K]) -> None:
        self.a = a

    def use(self, x: F64[N], y: F64[5]) -> None:
        if self.n == 2:
            x + y

    @property
    def n(self) -> int:
        return self.a.shape[0]  # E: annotation
