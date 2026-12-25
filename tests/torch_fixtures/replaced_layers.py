"""Layers that are replaced, a `Sequential` that changes, and a loop over two layers."""
import torch
from torch import nn

from numty.torch import F32


class Block(nn.Module):
    def __init__(self, width: int, out: int, big: bool) -> None:
        super().__init__()
        self.short = nn.Sequential()
        if width != out:
            self.short = nn.Sequential(nn.Conv2d(width, out, 1), nn.BatchNorm2d(out))
        if big:
            self.body = nn.Linear(8, 4)
            self.scale = nn.Parameter(torch.ones(4))
        else:
            self.body = nn.Linear(8, 4, bias=False)
            self.scale = nn.Parameter(torch.ones(1))
        self.fc = nn.Linear(4, 10)
        self.kept = nn.Linear(4, 4)
        self.net = nn.Sequential(nn.Linear(4, 6))
        self.net.append(nn.Linear(6, 4))
        self.fixed = nn.Sequential(nn.Linear(4, 6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(self.kept(self.body(x) * self.scale)))

    def width(self, y: F32["b 4"]) -> F32["b 4"]:
        return self.net(y)


class TwoLayers(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x: F32["batch 4"]) -> torch.Tensor:
        for fc in (self.fc1, self.fc2):
            x = torch.relu(fc(x))
        return x


model = Block(3, 3, big=False)
model.fc = nn.Linear(4, 2)
print(model(torch.zeros(3, 8)).shape, TwoLayers()(torch.zeros(2, 4)).shape)

net = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 10))
net[-1] = nn.Linear(4, 2)
print((net(torch.zeros(3, 8)) - torch.zeros(3, 2)).shape)
empty = nn.Sequential()
empty.add_module("fc", nn.Linear(8, 5))
print((empty(torch.zeros(3, 8)) - torch.zeros(3, 5)).shape)


def stack(sizes: list[int]) -> nn.Sequential:
    layers = []
    layers.append(nn.Linear(2, 3))
    for a, b in zip(sizes, sizes[1:]):
        layers.append(nn.Linear(a, b))
    cut = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    del cut[1]
    print((cut(torch.zeros(1, 2)) - torch.zeros(1, 3)).shape)
    print((nn.Sequential(nn.Linear(2, 3)).append(nn.Linear(3, 6))(torch.zeros(1, 2)) - torch.zeros(1, 6)).shape)
    return nn.Sequential(*layers)


print(stack([3, 5, 7])(torch.zeros(1, 2)).shape)


class Wider(TwoLayers):
    def __init__(self) -> None:
        super().__init__()
        self.fc2 = nn.Linear(16, 5)


print(Wider()(torch.zeros(2, 4)).shape)


def refused(first: bool, block: Block, both: TwoLayers, x: F32["b 5"]) -> None:
    block.kept(x)
    block.fixed(x)
    for fc in (block.kept, both.fc1):
        fc(x)
    layer = nn.Linear(4, 5) if first else nn.Linear(16, 5)
    layer(torch.zeros(3, 7) if first else torch.zeros(3, 8))
    rows = []
    for _ in range(3):
        rows.append(nn.Linear(4, 2))
    rows[0](x)
    head = nn.Sequential(nn.Linear(2, 3))
    head(x)
