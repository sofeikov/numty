"""jax.numpy calls: the shapes and dtypes numty gives them, and the errors it reports."""
import jax
import jax.numpy as jnp
import numpy as np

x = jnp.zeros((2, 3))
w = jnp.ones((3, 4), dtype=jnp.float32)
n = jnp.arange(6)

reveal_type(x)
reveal_type(n)
reveal_type(x @ w)
reveal_type(x + 1.0)
reveal_type(n + 1.5)
reveal_type(x.T)
reveal_type(x.sum(axis=0))
reveal_type(jnp.sum(x))
reveal_type(n.reshape(2, 3))
reveal_type(x.reshape(-1))
reveal_type(x[0])
reveal_type(x[:, 1:])
reveal_type(x.shape)
reveal_type(jnp.exp(x))
reveal_type(jnp.add(x, x))
reveal_type(jnp.concatenate([x, x], axis=0))
reveal_type(jnp.stack([x, x]))
reveal_type(x.astype(jnp.int32))
reveal_type(-x)
reveal_type(x > 0)
reveal_type(jnp.where(x > 0, x, 0.0))
reveal_type(x.at[0].set(1.0))
reveal_type(jnp.mean(n.reshape(2, 3), axis=1))
reveal_type(jnp.einsum("ij,jk->ik", x, w))
reveal_type(jnp.linalg.norm(x, axis=1))
reveal_type(jnp.linalg.inv(jnp.eye(3)))
reveal_type(jax.random.normal(jax.random.key(0), (5, 2)))
reveal_type(jax.nn.relu(x))
reveal_type(jax.nn.softmax(x @ w, axis=-1))
reveal_type(jnp.asarray(np.ones((2, 2))))
reveal_type(x + np.ones((2, 3)))
reveal_type(jnp.zeros((2, 3), dtype=jnp.float64))
reveal_type(len(x))
reveal_type(x[0, 5])  # JAX clamps an index past the end
reveal_type(jnp.unique(x))  # no solver: an array of which nothing is known


def takes_jax(a: jax.Array) -> jax.Array:
    return a


reveal_type(takes_jax(x))

x @ x
x + jnp.zeros((4,))
x.reshape(4, 2)
jnp.concatenate([x, w], axis=0)
x.sum(axis=2)
x[[0, 1]]
jnp.linalg.solve(jnp.eye(3), jnp.ones((4,)))
jnp.linalg.inv(x)
jnp.einsum("ij,jk->ik", x, x)
