"""NumPy and JAX in one file: each keeps its own rules."""
import jax.numpy as jnp
import numpy as np
from numty import F64, batch, features
from numty.jax import F32

a = np.zeros((2, 3))
j = jnp.zeros((2, 3))

reveal_type(a)
reveal_type(j)
reveal_type(np.ones((4,), dtype=np.int64))
reveal_type(jnp.ones((4,), dtype=jnp.int64))
reveal_type(a.sum())
reveal_type(j.sum())
reveal_type(np.ones((3,), dtype=np.int32) + 1.5)
reveal_type(jnp.ones((3,), dtype=jnp.int32) + 1.5)
reveal_type(a @ np.ones((3, 5)))
reveal_type(j @ jnp.ones((3, 5)))
reveal_type(jnp.asarray(a))
reveal_type(np.asarray(j))


def numpy_side(x: F64[batch, features]) -> F64[batch]:
    return x.mean(axis=1)


def jax_side(x: F32[batch, features]) -> F32[batch]:
    return x.mean(axis=1)


reveal_type(numpy_side(a))
reveal_type(jax_side(j))
a @ a
j @ j
