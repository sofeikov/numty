"""A shape report where the result has a declared shape: the note names the edit of the operands that gives it."""
from typing import Literal, TypeVar

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def transposed(x: F64[N, K], w: F64[M, K]) -> F64[N, M]:
    return x @ w  # E: K and M; note: w.swapaxes(-2, -1) in place of w


def exchanged(x: F64[K, N], w: F64[M, K]) -> F64[M, N]:
    return x @ w  # E: N and M; note: w @ x


def stacked(a: F64[N], b: F64[N, Literal[1]]) -> F64[Literal[2], N]:
    return np.stack([a, b])  # E: ranks differ; note: b.squeeze(-1) in place of b


def scaled(a: F64[N, K], s: F64[N]) -> None:
    out: F64[N, K] = a * s  # E: K and N; note: s[..., None] in place of s
    out2: F64[N, K] = a * s  # type: ignore[numty-names]


def literal(a: F64[Literal[3], Literal[4]], s: F64[Literal[3]]) -> F64[Literal[3], Literal[4]]:
    return a + s  # E: 4 vs 3; note: s[..., None] in place of s


def reflected(a: F64[N, K], s: F64[N]) -> F64[N, K]:
    return s - a  # E: N and K; note: s[..., None] in place of s


def no_declared_shape(a: F64[N, K], s: F64[N]) -> None:
    a > s  # E: K and N, no note


def not_a_name(a: F64[N, K], s: F64[N]) -> F64[N, K]:
    return a + 2 * s  # E: K and N, no note: 2 * s is not a name


def under_a_test(a: F64[N, K], s: F64[M]) -> F64[N, K]:
    assert s.shape[0] == a.shape[0]
    return a * s  # E: K and M; note: s[..., None] in place of s


def no_test(a: F64[N, K], s: F64[M]) -> F64[N, K]:
    return a * s  # E: K and M, no note: M is not N


def no_repair(a: F64[N, K], b: F64[K, N]) -> F64[N, K]:
    return np.concatenate([a, b], axis=0)  # E: K and N, no note (none of the edits gives (N, K))
