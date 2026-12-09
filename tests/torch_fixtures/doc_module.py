import torch
from torch import nn
from numty.torch import F32


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 10"]:
        flat = images.flatten(1)                # (batch, 784)
        return self.out(torch.relu(self.hidden(flat)))


model = Classifier()
logits = model(torch.ones(64, 28, 28))          # (64, 10), float32
labels = logits.argmax(dim=1)                   # (64,), int64
correct = labels == torch.zeros(32, dtype=torch.long)   # targets of another batch
model(torch.ones(64, 3, 28, 28))                # a channel axis the model does not take
