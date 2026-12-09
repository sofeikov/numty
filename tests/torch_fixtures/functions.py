"""Functions and modules with declared shapes: the heads of numty.torch."""
from typing import TypeVar

import numpy as np
import torch
from torch import nn
from numty import batch, features
from numty.torch import F32, F64, I64, Arr, Bool, Floating, Tensor

D = TypeVar("D", bound=np.generic)


def normalise(x: F32[batch, features]) -> F32[batch, features]:
    return (x - x.mean(dim=0)) / x.std(dim=0)


def gram(x: F32["n d"]) -> F32["n n"]:
    return x @ x.T


def flatten(images: F32["batch chan height width"]) -> F32[batch, int]:
    flat = images.reshape(images.shape[0], -1)
    reveal_type(flat)
    return flat


def pick(scores: F32["batch classes"]) -> I64[batch]:
    return scores.argmax(dim=1)


def first_row(x: Arr[D, batch, features]) -> Arr[D, features]:
    return x[0]


def plain(x: torch.Tensor) -> torch.Tensor:
    return x * 2


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(784, 64)

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 64"]:
        return torch.tanh(self.proj(images.flatten(1)))

    def pooled(self, images: F32["batch 28 28"]) -> F32["batch 28"]:
        return images.mean(dim=2)


x = torch.ones(8, 5)
images = torch.ones(16, 3, 4, 4)
encoder = Encoder()

reveal_type(normalise(x))
reveal_type(gram(x))
reveal_type(flatten(images))
reveal_type(pick(x))
reveal_type(first_row(x.long()))
reveal_type(plain(x))
reveal_type(normalise(plain(x)))
reveal_type(encoder(torch.ones(16, 28, 28)))
reveal_type(encoder.forward(torch.ones(4, 28, 28)))
reveal_type(encoder.pooled(torch.ones(4, 28, 28)))


def wrong_return(x: F32["n d"]) -> F32["n n"]:
    return x.T @ x


def off_by_one(x: F32["batch time"]) -> F32["batch time-1"]:
    reveal_type(torch.cat([x, x], dim=1))
    reveal_type(x[:, 1:])
    x[:, 1:] - x
    return x[:, 1:] - x[:, :-1]


def checks(m: Bool[batch], f: Floating[batch], t: Tensor) -> None:
    reveal_type(m)
    reveal_type(f)
    reveal_type(t)
    reveal_type(f[m])


normalise(images)
normalise(x.double())
pick(x.long())
encoder(images)
gram(torch.ones(3, 4, 5))
d: F64[2, 2] = torch.zeros(2, 2)
e: F32[2, 3] = torch.zeros(3, 2)
