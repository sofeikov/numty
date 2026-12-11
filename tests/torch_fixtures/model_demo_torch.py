"""End-to-end PyTorch model demo: CNN + Transformer-style block (#563, #28)."""
from typing import Generic, TypeVar

import torch
from torch import nn

from numty.torch import F32, I64, batch, seq

D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(256, 10),
        )

    def forward(self, images: F32["batch 3 8 8"]) -> F32["batch 10"]:
        return self.features(images)


class TransformerFFN(nn.Module, Generic[D, H]):
    def __init__(self, d_model: D, d_ff: H) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: F32[batch, seq, D]) -> F32[batch, seq, D]:
        return x + self.net(self.norm(x))


cnn = TinyCNN()
reveal_type(cnn(torch.zeros(4, 3, 8, 8)))
cnn(torch.zeros(4, 1, 8, 8))  # wrong channel count

ffn = TransformerFFN(64, 256)
emb = nn.Embedding(1000, 64)
tokens: I64[8, 12] = torch.zeros(8, 12, dtype=torch.long)
reveal_type(ffn(emb(tokens)))
ffn(torch.zeros(8, 12, 32))  # wrong model dim
