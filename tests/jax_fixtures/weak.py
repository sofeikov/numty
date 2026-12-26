"""Arrays JAX types weakly: the dtype comes from a Python number, and gives way to the dtype of another array."""
from typing import TYPE_CHECKING, TypeVar

import jax.numpy as jnp
from numty.jax import F16, F32, U8, Bool

n = TypeVar("n", bound=int)


def masked(h: F16[n], q: Bool[n]) -> F16[n]:
    return h * jnp.where(q, 1.0, 0.0)


def scaled(h: F16[n]) -> F16[n]:
    return h / jnp.sqrt(2.0)


def counted(u: U8[n], q: Bool[n]) -> U8[n]:
    return u + jnp.where(q, 1, 0)


def as_floats(q: Bool[n]) -> F32[n]:
    return jnp.where(q, 1.0, 0.0)


def wrong_alone(q: Bool[n]) -> F16[n]:
    return jnp.where(q, 1.0, 0.0)


def wrong_of_a_list(h: F16[2]) -> F16[2]:
    return h * jnp.array([1.0, 2.0])


def wrong_of_a_division(h: F16[n], u: U8[n]) -> F16[n]:
    return h * (u / 2)


def wrong_shape(h: F16[3]) -> None:
    h * jnp.full((4,), 0.5)


if TYPE_CHECKING:
    half, three, whole = jnp.full((3,), 0.5), jnp.ones((3,), dtype=jnp.float16), jnp.ones(3)
    reveal_type(half)
    reveal_type(half * three)
    reveal_type(half + whole)
    reveal_type((half + whole) * three)
    reveal_type(half > three)

if __name__ == "__main__":
    h, q, u = jnp.ones(2, jnp.float16), jnp.ones(2, bool), jnp.ones(2, jnp.uint8)
    print(masked(h, q).dtype, scaled(h).dtype, counted(u, q).dtype, as_floats(q).dtype)
    print(wrong_alone(q).dtype, wrong_of_a_list(h).dtype, wrong_of_a_division(h, u).dtype)
