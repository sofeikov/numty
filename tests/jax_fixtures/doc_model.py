import jax
import jax.numpy as jnp
from numty.jax import F32


@jax.jit
def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return jax.nn.softmax(x @ w + b)


key = jax.random.key(0)
w = jax.random.normal(key, (784, 10))           # (784, 10), float32
b = jnp.zeros((1, 10))
images = jnp.ones((32, 28, 28))

probs = predict(w, b, images.reshape(32, -1))   # (32, 10), float32
predict(w.T, b, images.reshape(32, -1))         # transposed weights
probs / probs.sum(axis=1)                       # forgot keepdims=True
