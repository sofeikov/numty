"""JAX calls given a size or a dtype read from another array."""
from typing import TypeVar

import jax.numpy as jnp

from numty.jax import F16, F32

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def repeated(x: F32[N, M], y: F32[N, M], k: int) -> None:
    n, m = x.shape
    twice = jnp.repeat(x, 2, axis=0, total_repeat_length=2 * n)
    reveal_type(twice)
    reveal_type(x.repeat(2, axis=1, total_repeat_length=m + 1))
    reveal_type(jnp.repeat(x, 2, total_repeat_length=n * m // 2))
    reveal_type(jnp.repeat(x, 2, axis=0, total_repeat_length=k))
    twice.reshape(n, m)


def halves(h: F16[N, M], s: F32[N, M]) -> None:
    n, m = h.shape
    reveal_type(jnp.tensordot(h, h.T, 1, preferred_element_type=h.dtype))
    reveal_type(s.astype(h.dtype))
    reveal_type(jnp.eye(N=n, M=m))


# An axis of size 0 has no entry to repeat.
none = jnp.zeros((0, 3))
reveal_type(jnp.repeat(none, 2, axis=0, total_repeat_length=5))
reveal_type(jnp.repeat(none, 2, axis=1, total_repeat_length=5))
reveal_type(none.repeat(2, total_repeat_length=5))
reveal_type(jnp.tri(N=3, M=4))
