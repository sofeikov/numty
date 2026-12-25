"""Calls that torch answers otherwise than the NumPy function they are read by."""
from typing import TypeVar

import torch
import torch.nn.functional as F

from numty.torch import F32, F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)

a = torch.ones(4, 3)
v = torch.ones(3)
none = torch.empty(0)

# `cat` and `hstack` leave out a tensor of shape (0,).
reveal_type(torch.cat([none, a]))
reveal_type(torch.cat([a, none], dim=1))
reveal_type(torch.hstack([none, a]))
reveal_type(torch.cat([none, none]))
# The result of `masked_fill` has the shape of the two broadcast.
reveal_type(v.masked_fill(a > 0, 0))
reveal_type(torch.masked_fill(a, v > 0, 0))
reveal_type(a.masked_fill_(v > 0, 0))
reveal_type(v.masked_fill_(a > 0, 0))  # torch refuses it: (3,) cannot hold (4, 3)
# `dtype=` is the dtype of the result.
reveal_type(F.softmax(a, 0, dtype=torch.float64))
reveal_type(a.log_softmax(1, dtype=torch.float64))
reveal_type(torch.softmax(a, dim=0))
reveal_type(F.softmax(a, 5, dtype=torch.float64))  # no axis 5
# These read the shape of the other tensor.
reveal_type(v.expand_as(a))
reveal_type(a.view_as(torch.ones(2, 6)))
reveal_type(a.reshape_as(torch.ones(12)))
reveal_type(torch.roll(a, (1, 2), (0, 1)))


def add(x: F64[N, M, K], y: F64[N, K]) -> F64[N, M, K]:
    return torch.add(x, y)


def unknown_mask(x: F32[N, M], mask: torch.Tensor) -> None:
    reveal_type(x.masked_fill(mask, 0))


torch.cat([none, torch.ones(4, 5), a])
torch.hstack([a, v])
a.masked_fill(torch.ones(4) > 0, 0)
a.expand_as(v)
a.view_as(torch.ones(2, 5))
a.reshape_as(torch.ones(5))
torch.roll(a, (1, 2))
torch.roll(a, 1, (0, 1))
torch.roll(a, (1, 2), 0)
