"""`half`, `double` and `to` change the parameters of the layer they are called on."""
import torch
from torch import nn

from numty.torch import F16, F32, F64


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(6, 2)
        self.emb.double()

    def forward(self, i: torch.Tensor) -> F64[4, 2]:
        return self.emb(torch.arange(4))


emb = nn.Embedding(6, 2)
emb.half()
short: F16[4, 2] = emb(torch.arange(4))
lin = nn.Linear(6, 2)
lin.to(torch.float64).eval()
weight: F64[2, 6] = lin.weight
print(short.dtype, weight.dtype, Net()(torch.arange(4)).dtype)


def refused() -> None:
    moved = nn.Linear(6, 2)
    moved.to("cpu")
    lin(torch.zeros(3, 5))
    wrong: F64[6, 2] = lin.weight
    moved(torch.zeros(3, 5))
    other: F64[2, 6] = moved.weight
    plain: F32[2, 6] = moved.weight
    print(wrong, other, plain)
