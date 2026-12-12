import mlx.core as mx
import mlx.nn as nn


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(64, 10)  # should be nn.Linear(128, 10)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out(nn.relu(self.hidden(x)))


layer = nn.Linear(784, 128)
hidden = layer(mx.zeros((32, 784)))  # (32, 128)
layer(mx.zeros((32, 100)))
model = MLP()
logits = model.out(model.hidden(mx.zeros((8, 784))))
