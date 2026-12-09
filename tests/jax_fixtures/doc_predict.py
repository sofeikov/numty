import jax
import jax.numpy as jnp
from numty.jax import F32, I32


@jax.jit
def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return jax.nn.softmax(x @ w + b)


def accuracy(probs: F32["batch classes"], labels: I32["batch 1"]) -> F32[()]:
    hits = jnp.argmax(probs, axis=1, keepdims=True) == labels
    return jnp.mean(hits)


w = jnp.zeros((784, 10))
b = jnp.zeros((1, 10))
x = jnp.ones((32, 784))

probs = predict(w, b, x)                                 # (32, 10) float32
predict(w, jnp.zeros((1, 12)), x)
accuracy(probs, jnp.zeros((16, 1), dtype=jnp.int32))
