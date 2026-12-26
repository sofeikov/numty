"""Functions that JAX maps over rows, scans over a stack, or jits under another decorator."""
import functools; import operator
from collections.abc import Callable
from typing import Generic, NamedTuple, ParamSpec, TypeVar

import jax
import jax.numpy as jnp
from numty.jax import F32

from numty import N

P = ParamSpec("P")
R = TypeVar("R"); Q = TypeVar("Q")


def timed(f: Callable[P, R]) -> Callable[P, tuple[R, float]]:
    @functools.wraps(f)
    def inner(*args: P.args, **kwargs: P.kwargs) -> tuple[R, float]:
        return f(*args, **kwargs), 0.0

    return inner


def total(v: F32[N]) -> F32[()]:
    return jnp.sum(v)


def lin(w: F32[N], x: F32[N]) -> tuple[F32[N], F32[()]]:
    return w * x, w @ x


@functools.partial(jax.vmap, in_axes=(None, 0))
def predict(w: F32[N], x: F32[N]) -> F32[()]:
    return w @ x


@jax.jit
@jax.vmap
def norms(v: F32[N]) -> F32[()]:
    return jnp.sum(v)


@functools.partial(jax.jit, static_argnames="scale")
@jax.vmap
def scaled(v: F32[N], scale: float) -> F32[()]:
    return jnp.sum(v) * scale


@jax.jit
@jax.grad
def slope(v: F32[N]) -> F32[()]:
    return jnp.sum(v ** 2)


@jax.jit
@timed
def double(v: F32[N]) -> F32[N]:
    return v * 2


@jax.jit
@jax.checkpoint
def product(a: F32[N], b: F32[N]) -> F32[N]:
    return a * b


def mapped(f: Callable[P, R]) -> Callable[P, R]:
    return jax.vmap(f)


def step(c: F32[N], r: F32[N]) -> tuple[F32[N], F32[N]]:
    return c + r, c * r


x = jnp.ones((5, 3))
reveal_type(jax.vmap(total)(x))
reveal_type(jax.vmap(lin, in_axes=(None, 0))(x[0], x))
reveal_type(predict(jnp.ones(3), x))
reveal_type(norms(x)[2])
reveal_type(slope(jnp.ones(6))[1])
reveal_type(double(jnp.ones(6)))
reveal_type(product(jnp.ones(6), jnp.ones(6)))
product(jnp.ones(6), jnp.ones(5))
jax.vmap(total)(x, x)

carry, rows = jax.lax.scan(step, jnp.zeros(3), x)
reveal_type(carry)
reveal_type(rows)
reveal_type(jax.lax.scan(lambda s, r: (s + r, s), x[0], x))
reveal_type(functools.partial(jax.lax.scan, step)(jnp.zeros(3), x))
jax.lax.scan(lambda s, r: (jnp.zeros(4), s), jnp.zeros(3), x)


class Pair(NamedTuple, Generic[R]):
    a: R
    b: R


def first(p: Pair[R]) -> R:
    return p.a


def same(v: R) -> R:
    return v


def other_way(v: R, p: Pair[Q]) -> tuple[Q, R]:
    return p.b, v


nearest = jax.vmap(operator.getitem)(x, jnp.argmin(x, axis=1))
left = jax.vmap(first)(Pair(x, x))
reveal_type(jax.vmap(other_way)(x, Pair(x, x)))
reveal_type(jax.vmap(same)(x))
jax.vmap(first)(Pair(x, x), x)

again = functools.partial(lin, w=jnp.ones(3))
again = jax.vmap(again)
