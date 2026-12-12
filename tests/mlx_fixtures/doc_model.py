import mlx.core as mx
from numty.mlx import F32


def predict(w1: F32["784 128"], w2: F32["128 10"], x: F32["batch 784"]) -> F32["batch 10"]:
    return mx.softmax((x @ w1) @ w2, axis=-1)


w1 = mx.random.normal((784, 128))
w2 = mx.random.normal((64, 10))  # should be (128, 10)
images = mx.zeros((64, 784))
hidden = images @ w1 @ w2
logits = predict(w1, mx.zeros((128, 10)), images)

steps = mx.arange(64)
labels = mx.argmax(logits, axis=1)
counts = steps @ steps  # MLX multiplies floats only
picked = logits[logits > 0]  # MLX has no boolean index
