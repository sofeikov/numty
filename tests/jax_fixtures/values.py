"""Python numbers JAX refuses for their value (`numty-value`), in its 32-bit mode."""
import jax.numpy as jnp

x = jnp.zeros(3, dtype=jnp.int8)
i = jnp.zeros(3, dtype=jnp.int32)
b = jnp.zeros(3, dtype=bool)


def wraps() -> object:
    return x + 1000  # JAX wraps an int that fits int32


def overflow() -> object:
    return x + 2**40  # E: OverflowError, past int32


def negative_power() -> object:
    return i ** -1  # E: TypeError


def function() -> object:
    return jnp.add(x, 2**40)  # E: OverflowError


def squared() -> object:
    reveal_type(b ** 2)  # int32, JAX's default integer
    reveal_type(b ** 3)
    return None


if __name__ == "__main__":
    outcomes = []
    for call in (wraps, overflow, negative_power, function):
        try:
            call()
        except Exception as exc:
            outcomes.append(type(exc).__name__)
        else:
            outcomes.append("ok")
    print(" ".join(outcomes))
    print((b ** 2).dtype, (b ** 3).dtype)
