"""torch's own functions and an `nn.Module`'s parameters, given where `torch.Tensor` is declared."""
import functools
from collections.abc import Callable
from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from numty.torch import F32, I64

N = TypeVar("N", bound=int)


class FF(nn.Module):
    def __init__(self, act: Callable[[Tensor], Tensor] = torch.tanh, mean: bool = True) -> None:
        super().__init__()
        self.act = act
        self.red = torch.mean if mean else torch.sum
        self.w = nn.Parameter(torch.zeros(3))

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x)

    def loss(self, x: Tensor) -> Tensor:
        return self.red(x)


def apply(f: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    return f(x)


def same(f: Callable[[F32[N]], F32[N]], x: F32[N]) -> F32[N]:
    return f(x)


def count(x: F32[N]) -> I64[N]:
    return x.long()


def either(x: F32[2, 3], whole: bool) -> None:
    red = torch.mean if whole else torch.sum
    reveal_type(red(x))
    reveal_type(red(x) if whole else x)
    declared: Tensor = {"a": torch.tanh}["a"](x)


def rows(xs: list[Tensor]) -> list[Tensor]:
    return list(map(torch.relu, xs))


def first(m: nn.Module) -> Tensor:
    return next(m.parameters())


m = FF(F.relu)
w: Tensor = torch.zeros(3)
for p in m.parameters():
    w = p
    p.data = torch.zeros(3)
reveal_type(m.parameters())
named: dict[str, Tensor] = {name: p for name, p in m.named_parameters()}
torch.optim.SGD(m.parameters(), lr=0.1)
table: dict[str, Callable[[Tensor], Tensor]] = {"relu": F.relu, "tanh": torch.tanh}
unit: Tensor = functools.partial(F.normalize, dim=-1)(w)
apply(torch.sigmoid, w), apply(nn.ReLU(), w), apply(lambda t: t + 1, w)
print(FF(torch.sigmoid).loss(m(w)).shape, rows([w])[0].shape, first(m).shape, table["relu"](unit).shape, len(named))
reveal_type(same(torch.tanh, torch.zeros(3)))
same(count, torch.zeros(3))
wrong: F32[4] = nn.Parameter(torch.zeros(3))
