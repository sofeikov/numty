"""The members of operands made of one union variable pair place by place."""
from typing import TypeVar

import torch

from numty.torch import F32

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def outer(x: F32[N], X: F32[N, D], skip: bool) -> None:
    y = x[1:] if skip else x
    Z = X[:, 1:] if skip else X
    y[:, None] - y + torch.diag(y)
    torch.matmul(Z.T, Z) + torch.eye(3)
    reveal_type(torch.matmul(y[:, None], y[None, :]))
    torch.matmul(Z.T, Z) + torch.diag(Z.mean(0))
    y.clamp(y, y)
    y.clamp(y[1:], y[1:])
