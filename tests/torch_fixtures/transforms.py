"""`torch.vmap` of a function written for one row."""
import torch
from numty.torch import F32

from numty import N


def total(v: F32[N]) -> F32[()]:
    return torch.sum(v)


@torch.vmap
def double(v: F32[N]) -> F32[N]:
    return v * 2


x = torch.ones(5, 3)
reveal_type(torch.vmap(total)(x))
reveal_type(torch.func.vmap(total, in_dims=1)(x))
reveal_type(double(x)[1, 2])
torch.vmap(total)(x, x)
