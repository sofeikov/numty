import torch

x = torch.zeros(32, 784)
w = torch.zeros(10, 784)  # transposed: should be (784, 10)
logits = x @ w
