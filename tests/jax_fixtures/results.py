"""What JAX returns where NumPy returns something else: a list from `gradient`, a float from `.at[].divide`."""
from typing import TYPE_CHECKING, TypeVar

import jax.numpy as jnp
from numty.jax import F32, I32

n = TypeVar("n", bound=int)

slopes = jnp.gradient(jnp.ones((5, 7)))
slopes.append(jnp.ones((5, 7)))
rows, cols = jnp.gradient(jnp.ones((5, 7)), axis=(0, 1))


def halve_first(counts: I32[n]) -> F32[n]:
    return counts.at[0].divide(2)


if TYPE_CHECKING:
    reveal_type(slopes)
    reveal_type(rows)
    reveal_type(jnp.gradient(jnp.ones((5, 7)), axis=1))
    reveal_type(jnp.ones((3,), dtype=jnp.int8).at[0].divide(2))
    reveal_type(jnp.ones((3,), dtype=jnp.int8).at[0].add(2))
    reveal_type(jnp.ones((3,), dtype=jnp.float16).at[0].divide(2))


def wrong_size() -> None:
    slopes.append(jnp.ones((5, 6)))


def wrong_dtype(counts: I32[n]) -> I32[n]:
    return counts.at[0].divide(2)


if __name__ == "__main__":
    print(type(slopes).__name__, len(slopes), halve_first(jnp.arange(3)).dtype, wrong_dtype(jnp.arange(3)).dtype)
