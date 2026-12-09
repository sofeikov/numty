"""Functions annotated with the heads of numty.jax, under jax.jit and without it."""
from typing import TypeVarTuple

import jax
import jax.numpy as jnp
import numpy as np
from numty.jax import F32, Arr, Bool, Floating, I32, batch, classes, features

Ts = TypeVarTuple("Ts")


@jax.jit
def predict(w: F32[features, classes], b: F32[classes], x: F32[batch, features]) -> F32[batch, classes]:
    return x @ w + b


def loss(w: F32["features classes"], b: F32["classes"], x: F32["batch features"], y: I32["batch"]) -> F32[()]:
    logits = predict(w, b, x)
    reveal_type(logits)
    picked = jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1)
    reveal_type(picked)
    return -jnp.mean(picked)


def wrong_axis(x: F32["batch features"]) -> F32["batch"]:
    return jnp.sum(x, axis=0)


def normalize(x: Floating[*Ts, features]) -> Floating[*Ts, features]:
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def mask(x: F32["n d"]) -> Bool["n d"]:
    return x > 0


def typed(x: Arr[np.float32, 3, 4]) -> None:
    reveal_type(x)
    reveal_type(x.T)


w = jnp.zeros((4, 3))
b = jnp.zeros((3,))
x = jnp.ones((8, 4))
y = jnp.zeros((8,), dtype=jnp.int32)

reveal_type(predict(w, b, x))
reveal_type(loss(w, b, x, y))
reveal_type(normalize(jnp.ones((2, 5, 4))))
reveal_type(mask(x))

predict(w, b, jnp.ones((8, 5)))
predict(x, b, w)
loss(w, b, x, jnp.zeros((7,), dtype=jnp.int32))
loss(w, b, x, jnp.zeros((8,)))


def plain(a: jax.Array) -> jax.Array:
    return jnp.tanh(a)


def unsolved(x: F32[batch, features]) -> F32[features]:
    return jnp.nanpercentile(x, 50.0, axis=0)


reveal_type(plain(x))
reveal_type(mask(plain(x)))
