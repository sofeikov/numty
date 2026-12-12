import mlx.core as mx
import mlx.nn as nn

from numty.mlx import F32


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16 * 14 * 14, 10)

    def __call__(self, x: F32["batch 28 28 1"]) -> F32["batch 10"]:
        h = self.norm(self.features(x))  # (batch, 14, 14, 16)
        return self.head(h.reshape(x.shape[0], -1))


images = mx.zeros((8, 28, 28, 1))
logits = CNN()(images)
CNN().features(mx.zeros((8, 1, 28, 28)))  # channels first
nn.MultiHeadAttention(64, 6)
