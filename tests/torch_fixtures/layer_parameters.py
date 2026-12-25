"""The parameters of a layer after a cast, and of a norm layer built without them."""
import torch
from torch import nn

from numty.torch import F16

positions = torch.zeros(3, dtype=torch.long)
small: F16[3, 4] = nn.Embedding(10, 4).half()(positions)
both = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 3)).double()
print(small.dtype, both(positions).dtype, nn.Linear(8, 4).to(torch.float64).weight.dtype)
print(nn.LayerNorm(8, elementwise_affine=False).weight, nn.LayerNorm(8, bias=False).bias)
print(nn.BatchNorm2d(6, affine=False).weight, nn.GroupNorm(2, 6, affine=False).bias)


def types(flag: bool) -> None:
    reveal_type(both(positions))
    reveal_type(nn.Conv2d(3, 4, 1).double().weight)
    reveal_type(nn.Linear(8, 4).to("cpu").weight)
    reveal_type(nn.Linear(8, 4).to("cpu", torch.float64).weight)
    reveal_type(nn.LayerNorm(8, elementwise_affine=False).weight)
    reveal_type(nn.LayerNorm(8, elementwise_affine=False).bias)
    reveal_type(nn.LayerNorm(8, bias=False).weight)
    reveal_type(nn.LayerNorm(8, bias=False).bias)
    reveal_type(nn.LayerNorm(8, elementwise_affine=flag).weight)
    reveal_type(nn.BatchNorm2d(6, affine=False).weight)
    reveal_type(nn.BatchNorm1d(6).bias)
    reveal_type(nn.GroupNorm(2, 6, affine=False).bias)


def refused() -> None:
    nn.LayerNorm(8, elementwise_affine=False)(torch.zeros(2, 7))
    nn.Linear(8, 4).to(torch.float64)(torch.zeros(3, 5, dtype=torch.float64))
