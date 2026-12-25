"""JAX's own functions, given where a `Callable` of `jax.Array` is declared."""
from collections.abc import Callable
from typing import TypeVar

import jax
import jax.numpy as jnp

from numty.jax import F32, I32

N = TypeVar("N", bound=int)


def apply(f: Callable[[jax.Array], jax.Array], x: jax.Array) -> jax.Array:
    return f(x)


def squash(x: F32[N], smooth: bool) -> F32[N]:
    f = jax.nn.sigmoid if smooth else jax.nn.silu
    reveal_type(f(x))
    return f(x)


def same(f: Callable[[F32[N]], F32[N]], x: F32[N]) -> F32[N]:
    return f(x)


def count(x: F32[N]) -> I32[N]:
    return x.astype(jnp.int32)


table: dict[str, Callable[[jax.Array], jax.Array]] = {"tanh": jnp.tanh, "relu": jax.nn.relu}
apply(jnp.tanh, jnp.ones(3)), apply(table["relu"], squash(jnp.ones(3), True))
same(count, jnp.ones(3))
