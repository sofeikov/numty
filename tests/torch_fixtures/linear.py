"""Stateful `nn.Linear` carrier: construction, call, weights, bias, and modules (#558)."""

from typing import Generic, TypeVar

import torch
from torch import nn

from numty.torch import F32, batch

D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)


# Monomorphic nn.Module: no Generic[...] needed; Linear carries the sizes.
class BadClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(64, 10)  # bug: 64 != 128

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 10"]:
        flat = images.flatten(1)
        h = torch.relu(self.hidden(flat))
        reveal_type(h)
        return self.out(h)


class WrongReturn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 20"]:
        return self.out(torch.relu(self.hidden(images.flatten(1))))


# Polymorphic nn.Module with symbolic constructor dims.
class ResidualBlock(nn.Module, Generic[D, H]):
    def __init__(self, d: D, h: H) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x: F32[batch, D]) -> F32[batch, D]:
        return x + self.fc2(torch.relu(self.fc1(x)))


blk = ResidualBlock(128, 512)
reveal_type(blk(torch.zeros(32, 128)))
blk(torch.zeros(32, 64))

# Direct Linear calls: 1-D, 2-D, 3-D, forward(), .weight, .bias, bias=False, dtype=.
fc = nn.Linear(4, 3)
reveal_type(fc(torch.zeros(4)))
reveal_type(fc(torch.zeros(2, 4)))
reveal_type(fc(torch.zeros(2, 5, 4)))
reveal_type(fc.forward(torch.zeros(2, 4)))
reveal_type(fc.weight)
reveal_type(fc.bias)

fc_nobias = nn.Linear(4, 3, bias=False)
reveal_type(fc_nobias.bias)

fc_f64 = nn.Linear(4, 3, dtype=torch.float64)
reveal_type(fc_f64(torch.zeros(2, 4, dtype=torch.float64)))
reveal_type(fc_f64.weight)
# Mismatched float width bails quietly (no wrong claim; safe after .half()/.double()).
reveal_type(fc_f64(torch.zeros(2, 4)))

# Dynamic constructor args stay silent on unknown dims.
def dynamic_linear(n: int, m: int, x: F32["batch 4"]) -> None:
    dyn = nn.Linear(n, m)
    reveal_type(dyn(x))

# Rank-polymorphic (*Ts) input preserves leading axes.
def variadic_linear[*Ts](x: F32[*Ts, 4]) -> F32[*Ts, 3]:
    return fc(x)

# Errors: 0-D input, mismatched trailing dim, negative constructor dim.
fc(torch.zeros(()))
fc(torch.zeros(2, 5))
nn.Linear(-1, 3)
nn.Linear(4, -2)
