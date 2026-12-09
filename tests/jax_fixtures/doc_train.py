import jax
import jax.numpy as jnp

key = jax.random.key(0)
images = jax.random.normal(key, (64, 28, 28))
weights = jnp.zeros((10, 784))  # transposed: should be (784, 10)
bias = jnp.zeros(10)

flat = images.reshape(64, -1)
logits = flat @ weights + bias

scores = jnp.zeros((64, 10))
exp = jnp.exp(scores)
probs = exp / exp.sum(axis=1)  # forgot keepdims=True
