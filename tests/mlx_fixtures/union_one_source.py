"""The members of operands made of one union variable pair place by place."""
from typing import TypeVar

import mlx.core as mx

from numty.mlx import F32

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def outer(x: F32[N], X: F32[N, D], skip: bool) -> None:
    y = x[1:] if skip else x
    Z = X[:, 1:] if skip else X
    y[:, None] - y + mx.diag(y)
    mx.matmul(Z.T, Z) + mx.eye(3)
    reveal_type(mx.matmul(Z.T, Z))
    mx.matmul(Z.T, Z) + mx.diag(Z.mean(0))
    mx.matmul(Z.T, Z[1:])
