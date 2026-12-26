"""A weakly typed array beside one of another dtype: the result has no dtype, and keeps its shape in later calls."""
from typing import TYPE_CHECKING, Literal, TypeVar

import jax
import jax.numpy as jnp
from numty.jax import F16, F32, I32, U8, Bool

n = TypeVar("n", bound=int)
m = TypeVar("m", bound=int)


def centred(h: F16[n, m], q: Bool[n, m]) -> F16[n, m]:
    y = h * jnp.where(q, 1.0, 0.0)
    return y - jnp.mean(y, axis=1, keepdims=True)


def of_one_item(h: F16[n], q: Bool[n]) -> F16[n]:
    return h * jnp.where(q, 1.0, 0.0)[0]


def of_the_last_item(u: U8[n], q: Bool[n]) -> U8[n]:
    return u * jnp.where(q, 1, 0)[-1]


def of_a_product(h: F16[n], q: Bool[n]) -> F16[n]:
    w = jnp.where(q, 1.0, 0.0)
    return h * (w @ w)


def bins(h: F16[n], q: Bool[n]) -> I32[n]:
    return jnp.searchsorted(jnp.where(q, 1.0, 0.0), h)


def picked(h: F16[n], q: Bool[n]) -> F16[n]:
    return jnp.where(jnp.where(q, 1.0, 0.0), h, h)


def wrong_axis(h: F16[n, m], q: Bool[n, m]) -> F16[n, m]:
    y = h * jnp.where(q, 1.0, 0.0)
    return y - jnp.mean(y, axis=1)


def wrong_total(h: F16[n, m], q: Bool[n, m]) -> F16[m, Literal[1]]:
    return jnp.sum(h * jnp.where(q, 1.0, 0.0), axis=1, keepdims=True)


def wrong_positions(h: F16[n], q: Bool[n]) -> F32[n]:
    return jnp.digitize(h, jnp.where(q, 1.0, 0.0))


def wrong_of_a_strong_item(h: F16[n], x: F32[n]) -> F16[n]:
    return h * x[0]


if TYPE_CHECKING:
    half, three, wide = jnp.full((3,), 0.5), jnp.ones((3,), dtype=jnp.float16), jnp.ones((2, 3), dtype=jnp.float16)
    y = wide * half
    reveal_type(jnp.sum(y, axis=0))
    reveal_type(y.max())
    reveal_type(jnp.stack([y, y]).std(axis=2))
    reveal_type(jnp.einsum("ij->j", y))
    reveal_type(jnp.linalg.norm(y, axis=1))
    reveal_type(jax.nn.relu(y.T))
    reveal_type(y ** 2)
    reveal_type(jnp.argmax(y, axis=0))
    reveal_type(jnp.sum(y, axis=0, dtype=jnp.float32))
    reveal_type(jnp.meshgrid(half, three))


if __name__ == "__main__":
    h, q, u = jnp.ones((2, 3), jnp.float16), jnp.ones((2, 3), bool), jnp.ones(3, jnp.uint8)
    print(centred(h, q).dtype, of_one_item(h[0], q[0]).dtype, of_the_last_item(u, q[0]).dtype)
    print(of_a_product(h[0], q[0]).dtype, bins(h[0], q[0]).dtype, picked(h[0], q[0]).dtype)
    print(wrong_total(h, q).shape, wrong_positions(h[0], q[0]).dtype)
    print(wrong_of_a_strong_item(h[0], jnp.ones(3)).dtype)
    try:
        wrong_axis(h, q)
    except ValueError:
        print("ValueError")
