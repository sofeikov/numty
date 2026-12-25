"""The members of operands made of one union variable pair place by place."""
from typing import TypeVar

import jax.numpy as jnp

from numty.jax import F32

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def outer(x: F32[N], X: F32[N, D], skip: bool) -> None:
    y = x[1:] if skip else x
    Z = X[:, 1:] if skip else X
    y[:, None] - y + jnp.diag(y)
    jnp.matmul(Z.T, Z) + jnp.eye(3)
    reveal_type(jnp.matmul(Z.T, Z))
    jnp.matmul(Z.T, Z) + jnp.diag(Z.mean(0))
    y.clip(y, y)
    y.clip(y[1:], y[1:])
