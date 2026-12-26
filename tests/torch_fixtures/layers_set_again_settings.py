"""A layer that gets the same sizes in several places, on another device or with another rate."""
import torch; from numty.torch import F32
from torch import nn


class Block(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.n


class Net(nn.Module):
    def __init__(self, device: torch.device, k: int | tuple[int, int]) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 8, device=device)
        self.net = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.1), nn.Linear(8, 2))
        self.act = nn.Sequential(nn.Linear(4, 8), Block(3), nn.ReLU())
        self.norm = nn.LayerNorm(4, eps=1e-3)
        self.bn = nn.BatchNorm1d(4, 1e-3)
        self.wider = nn.Linear(4, 8)
        self.exact = nn.Linear(4, 8)
        self.free = nn.Linear(4, 8)
        if isinstance(k, int):
            self.conv = nn.Conv2d(3, 4, k)
        else:
            self.conv = nn.Conv2d(3, 4, k)

    def reset(self, device: torch.device | None = None) -> None:
        self.fc = nn.Linear(4, 8, device=device)
        self.net = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2))
        self.act = nn.Sequential(nn.Linear(4, 8), Block(4), nn.ReLU(inplace=True))
        self.norm = nn.LayerNorm(4)
        self.bn = nn.BatchNorm1d(4, momentum=0.2)
        self.wider = nn.Linear(4, 9)
        self.exact = nn.Linear(4, 8, dtype=torch.float64)
        self.free = nn.Linear(4, 8, bias=False)


net = Net(torch.device("cpu"), 3)
net.reset()
y = torch.zeros(3, 4)
print(net.fc(y).shape, net.wider(y).shape, net.exact(y.double()).dtype, net.free.bias is None)


def refused(net: Net, first: bool) -> None:
    x = torch.zeros(3, 5)
    net.wider(x)
    net.exact(x)
    net.free(x)
    net.conv(x)
    net.fc(x)
    net.net(x)
    net.act(x)
    net.norm(x)
    net.bn(x)
    if first:
        fc = nn.Linear(4, 8)
    else:
        fc = nn.Linear(4, 8, bias=True)
    fc(x)


class Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(6, 12)
        self.head = nn.Linear(12, 3)

    def forward(self, x: F32["b 6"]) -> F32["b 3"]:
        self.head(x) if len(x) == 99 else None
        return self.head(self.enc(x))


class Bigger(Base):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(12, 3, bias=False)

    def zero(self) -> None:
        if self.head.bias is not None:
            self.head.bias.data.zero_()
        nn.init.zeros_(self.enc.bias)


Bigger().zero()
print(Bigger()(torch.zeros(2, 6)).shape)
