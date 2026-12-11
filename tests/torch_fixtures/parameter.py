"""`nn.Parameter` carrier preserves shape and dtype in custom `nn.Module` layers (#560)."""
from typing import Generic, TypeVar

import torch
from torch import nn

from numty.torch import F32, batch

I = TypeVar("I", bound=int)
O = TypeVar("O", bound=int)


class CustomLinear(nn.Module, Generic[I, O]):
    def __init__(self, in_f: I, out_f: O) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(in_f, out_f))
        self.b = nn.Parameter(torch.zeros(out_f))

    def forward(self, x: F32[batch, I]) -> F32[batch, O]:
        return x @ self.w + self.b


cl = CustomLinear(4, 3)
reveal_type(cl.w)
reveal_type(cl.b)
reveal_type(cl(torch.zeros(8, 4)))
cl(torch.zeros(8, 5))

p64 = nn.Parameter(torch.zeros(2, 5, dtype=torch.float64))
reveal_type(p64)
reveal_type(p64.T)
