"""A name or an attribute that gets the same layer, or a parameter of the same sizes, in several places."""
import torch
from torch import nn

device = torch.device("cpu")
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
model = model.to(device)
wide = nn.Linear(4, 2)
wide = wide.double().eval()
fc = nn.Linear(4, 2)
fc.weight = nn.Parameter(torch.eye(4)[:2])
out = nn.Linear(4, 2)
out.weight = nn.Parameter(torch.zeros(2, 4))


class Scaled(nn.Module):
    def __init__(self, n: int, big: bool) -> None:
        super().__init__()
        self.lin = nn.Linear(4, n) if big else nn.Linear(4, 4)
        self.lin.weight = nn.Parameter(torch.eye(4))
        if big:
            self.head = nn.Linear(4, n)
        else:
            self.head = nn.Linear(4, n)
        self.last = None
        self.last = nn.Linear(4, 2)
        self.scale = nn.Parameter(torch.ones(4))
        self.grown = nn.Parameter(torch.ones(4))
        self.reset()

    def reset(self) -> None:
        self.lin.weight = nn.Parameter(torch.eye(4))
        self.scale = nn.Parameter(torch.randn(4))
        self.grown = nn.Parameter(torch.ones(5))
        self.head = self.head.to(self.scale.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.scale * self.lin(x)) + (self.grown * torch.ones(3, 5)).sum()


def hidden(sizes: list[int]) -> nn.Sequential:
    model: list[nn.Module] = []
    for a, b in zip(sizes, sizes[1:]):
        model.append(nn.Linear(a, b))
    return nn.Sequential(*model)


print(model(torch.zeros(3, 4)).shape, wide(torch.zeros(3, 4, dtype=torch.float64)).dtype)
print(fc.weight.shape, out.weight.shape, Scaled(4, False)(torch.zeros(3, 4)).shape, hidden([4, 3])(torch.zeros(4)).shape)


def refused(scaled: Scaled) -> None:
    x = torch.zeros(3, 5)
    model(x)
    wide(x)
    scaled.head(x)
    scaled.scale + x
    scaled.last(x)
    fc.weight = nn.Parameter(torch.zeros(3, 3))
    local = nn.Linear(4, 2)
    local = local.cpu()
    local(x)
