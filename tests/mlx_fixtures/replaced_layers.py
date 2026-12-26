"""MLX layers that are replaced, a `Sequential` that changes, and a loop over two layers."""
import mlx.core as mx
import mlx.nn as nn

from numty.mlx import F32


class Net(nn.Module):
    def __init__(self, big: bool) -> None:
        super().__init__()
        if big:
            self.body = nn.Linear(8, 4)
        else:
            self.body = nn.Linear(8, 4, bias=False)
        self.fc = nn.Linear(4, 10)
        self.net = nn.Sequential(nn.Linear(4, 6))
        self.net.layers.append(nn.Linear(6, 4))
        self.fixed = nn.Sequential(nn.Linear(4, 6))
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc(self.net(self.body(x)))

    def width(self, y: F32["b 4"]) -> F32["b 4"]:
        return self.net(y)

    def both(self, x: F32["batch 4"]) -> mx.array:
        for fc in (self.fc1, self.fc2):
            x = nn.relu(fc(x))
        return x


model = Net(big=False)
model.fc = nn.Linear(4, 2)
print(model(mx.zeros((3, 8))).shape, model.both(mx.zeros((2, 4))).shape, model.width(mx.zeros((2, 4))).shape)


def refused(net: Net, x: F32["b 5"]) -> None:
    net.fixed(x)
    for fc in (net.fc1, net.fc2):
        fc(x)


class Other(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 10)
        self.net = nn.Sequential(nn.Linear(4, 6))

    def __call__(self, x: F32["b 5"]) -> mx.array:
        self.net(x)
        return self.fc(x)


model.net.layers[0] = nn.Linear(4, 6)
