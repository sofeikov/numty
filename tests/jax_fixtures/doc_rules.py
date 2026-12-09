import jax.numpy as jnp
import numpy as np

x = jnp.zeros((2, 3))
reveal_type(x)
reveal_type(x.T)
reveal_type(x.sum())
reveal_type(jnp.arange(6))
reveal_type(jnp.zeros((2, 3), dtype=jnp.float64))
reveal_type(jnp.ones((3,), jnp.int32) + jnp.ones((3,), jnp.uint32))
reveal_type(jnp.ones((3,), jnp.float16) + jnp.ones((3,), jnp.int32))
reveal_type(x[0, 7])
x[[0, 1]]

a = np.zeros((2, 3))
reveal_type(a)
reveal_type(a.sum())
reveal_type(np.ones((3,), np.int32) + np.ones((3,), np.uint32))
reveal_type(np.ones((3,), np.float16) + np.ones((3,), np.int32))
a[0, 7]
