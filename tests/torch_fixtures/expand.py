"""`expand` with -1, `roll` with no axis, and a dtype read from another tensor."""
from typing import TypeVar

import torch
import torch.nn.functional as F

from numty.torch import F16, F32

B = TypeVar("B", bound=int)
N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def token(t: F32["1 int D"], x: F32[B, N, D], k: int) -> None:
    reveal_type(t.expand(x.shape[0], -1, -1))
    reveal_type(t.expand(4, -1, -1))
    reveal_type(t.expand(k, -1, -1))
    reveal_type(t.expand(-1, 7, -1))


def sequence(x: F32["B int"], y: torch.Tensor) -> None:
    x.unsqueeze(1).expand(-1, 3, -1)
    reveal_type(torch.broadcast_to(x, (3, -1, -1)))
    y.expand(-1, 3)


def squares(x: F32["int int"]) -> torch.Tensor:
    m, m = x.shape
    x.expand(-1, m)
    return x.expand(4, m, m)


def halves(s: F32[N, D], h: F16[N, D], t: torch.Tensor) -> None:
    reveal_type(F.softmax(s, dim=-1, dtype=s.dtype))
    reveal_type(s.to(h.dtype))
    reveal_type(s.sum(0, dtype=h.dtype))
    reveal_type(torch.zeros(3, dtype=h.dtype))
    reveal_type(F.softmax(s, dim=-1, dtype=t.dtype))


a = torch.ones(2, 3)
reveal_type(a.expand([-1, 3]))
reveal_type(a.expand(5, -1, 3))
reveal_type(torch.roll(a, 1, ()))
reveal_type(a.roll((1,), dims=()))
torch.roll(a, (1, 2), ())
a.expand(4, 4)
