"""`jnp.gradient` along several axes returns a list, and numty knows how many arrays are in it."""
from typing import TYPE_CHECKING, Literal, TypeVar

import jax.numpy as jnp
from numty.jax import F32

n = TypeVar("n", bound=int)
m = TypeVar("m", bound=int)


def energy(g: F32[Literal[2], n, m]) -> F32[n, m]:
    return g[0] ** 2 + g[1] ** 2


def both(img: F32[n, m], w: F32[n, m]) -> F32[n, m]:
    return energy(jnp.stack(jnp.gradient(img))) + energy(jnp.stack(jnp.gradient(w)))


def doubled(img: F32[n, m]) -> F32[Literal[2], n, m]:
    return jnp.stack([2 * part for part in jnp.gradient(img)])


def read_twice(img: F32[n, m]) -> F32[Literal[2], n, m]:
    parts = jnp.gradient(img)
    rows, cols = parts
    parts[1] = rows + cols + parts[-1]
    return jnp.stack(parts)


def wrong_channels(img: F32[n, m], c: F32[n, m, Literal[3]]) -> F32[n, m, Literal[3]]:
    return jnp.stack(jnp.gradient(img), axis=-1) + c


def wrong_names(img: F32[n, m]) -> None:
    a, b, c = jnp.gradient(img)


def wrong_index(img: F32[n, m]) -> None:
    jnp.gradient(img)[2]


whole = jnp.gradient(jnp.ones((3, 4)))
longer = jnp.gradient(jnp.ones((3, 4)))
longer.append(jnp.ones((3, 4)))
shared = jnp.gradient(jnp.ones((3, 4)))
another_name = shared
another_name.append(jnp.ones((3, 4)))
grown = jnp.gradient(jnp.ones((3, 4)))


def grow() -> None:
    grown.append(jnp.ones((3, 4)))


if TYPE_CHECKING:
    reveal_type(jnp.stack(whole))
    reveal_type(jnp.array(whole))
    reveal_type(jnp.dstack(whole))
    reveal_type(jnp.concatenate(whole, axis=1))
    reveal_type(jnp.asarray(jnp.gradient(jnp.ones((3, 4)))))
    reveal_type(jnp.stack(longer))
    reveal_type(jnp.stack(shared))
    reveal_type(jnp.stack(grown))


if __name__ == "__main__":
    image = jnp.ones((4, 5))
    print(both(image, image).shape, doubled(image).shape, read_twice(image).shape)
    grow()
    print(len(longer), len(shared), len(grown))
    print(jnp.dstack(whole).shape, jnp.concatenate(whole, axis=1).shape)
    for call in (lambda: wrong_channels(image, jnp.ones((4, 5, 3))), lambda: wrong_names(image),
                 lambda: wrong_index(image)):
        try:
            call()
        except Exception as error:
            print(type(error).__name__)
