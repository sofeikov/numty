"""np.arange with a float literal bound: float64, and numpy's length when every bound is a number."""
import numpy as np
from typing_extensions import reveal_type


def axis(n: int, x: float) -> None:
    t = np.arange(0.0, 1.0, 0.01)
    reveal_type(t)
    reveal_type(np.arange(0, 1, 0.25))
    reveal_type(np.arange(1, 1.3, 0.1))
    reveal_type(np.arange(-1.5, 1.5, 0.5))
    reveal_type(np.arange(0.0, n))
    reveal_type(np.arange(0, x))
    reveal_type(np.sin(2 * np.pi * t))
    np.arange(0, 1, 0.0)  # E: zero step
    wrong = np.sin(2 * np.pi * t) + np.zeros(99)  # E: 100 vs 99


if __name__ == "__main__":
    t = np.arange(0.0, 1.0, 0.01)
    print(
        t.shape,
        t.dtype,
        np.arange(0, 1, 0.25).shape,
        np.arange(1, 1.3, 0.1).shape,
        np.arange(-1.5, 1.5, 0.5).shape,
        np.arange(0.0, 4).dtype,
        np.sin(2 * np.pi * t).dtype,
    )
