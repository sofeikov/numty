import torch
import torch.nn.functional as F
from numty.torch import F32


def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return F.softmax(x @ w + b, dim=-1)


w = torch.randn(784, 10)                        # (784, 10), float32
b = torch.zeros(1, 10)
images = torch.ones(32, 28, 28)

probs = predict(w, b, images.view(32, -1))      # (32, 10), float32
predict(w.T, b, images.view(32, -1))            # transposed weights
probs / probs.sum(dim=1)                        # forgot keepdim=True
