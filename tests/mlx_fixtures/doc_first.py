import mlx.core as mx

x = mx.zeros((32, 784))
w = mx.zeros((10, 784))  # transposed: should be (784, 10)
logits = x @ w
