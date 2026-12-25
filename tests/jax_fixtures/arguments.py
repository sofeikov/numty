"""Keywords and answers that JAX has and NumPy does not, or has otherwise."""
import jax.numpy as jnp

x = jnp.ones((4, 3))
half = jnp.ones((4, 3), dtype=jnp.float16)
i = jnp.ones((4, 3), dtype=jnp.int32)
small = jnp.ones((4, 3), dtype=jnp.int8)
byte = jnp.ones((4, 3), dtype=jnp.uint8)

# The dtype asked for by a keyword only JAX has.
reveal_type(jnp.matmul(i, i.T, preferred_element_type=jnp.float32))
reveal_type(jnp.einsum("ij,jk->ik", half, half.T, preferred_element_type=jnp.float32))
reveal_type(jnp.sum(byte, promote_integers=False))
reveal_type(byte.sum(axis=0, promote_integers=False))
reveal_type(jnp.argsort(i, dtype=jnp.int16))
reveal_type(jnp.sum(byte))
# `total_repeat_length` is the length of the repeated axis.
reveal_type(jnp.repeat(x, 2, axis=0, total_repeat_length=5))
reveal_type(jnp.repeat(x, 2, total_repeat_length=9))
# `start` by keyword is the start.
reveal_type(jnp.arange(start=1, stop=5))
reveal_type(jnp.arange(stop=5, start=1, step=2))
# `cumulative_sum` widens as `sum` does, and an int gives JAX's float.
reveal_type(jnp.cumulative_sum(small, axis=0))
reveal_type(jnp.cumulative_sum(byte, axis=0))
reveal_type(jnp.sinc(i))
reveal_type(jnp.trapezoid(i))
reveal_type(jnp.interp(i, i[0], i[0]))
# JAX splits an array of one axis with vsplit.
reveal_type(jnp.vsplit(jnp.ones(3), 3))

jnp.vsplit(jnp.ones(3), 2)
jnp.vsplit(jnp.ones(()), 1)
jnp.matmul(i, i, preferred_element_type=jnp.float32)
jnp.sum(byte, axis=2, promote_integers=False)
jnp.repeat(x, 2, axis=2, total_repeat_length=5)
