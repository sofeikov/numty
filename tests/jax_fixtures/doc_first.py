import jax.numpy as jnp

x = jnp.zeros((32, 784))
w = jnp.zeros((10, 784))  # transposed: should be (784, 10)
logits = x @ w
