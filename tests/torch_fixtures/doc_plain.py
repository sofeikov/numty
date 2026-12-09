import torch

images = torch.randn(64, 28, 28)
weights = torch.zeros(10, 784)  # transposed: should be (784, 10)
bias = torch.zeros(10)

flat = images.view(64, -1)
logits = flat @ weights + bias

scores = torch.zeros(64, 10)
exp = scores.exp()
probs = exp / exp.sum(dim=1)  # forgot keepdim=True
both = torch.cat([scores, torch.zeros(64, 12)])  # joined along the wrong axis
