"""np.reshape of an operand numty does not track: -1 is an unknown size, not Literal[-1]."""
import numpy as np
from typing_extensions import reveal_type


def flat(values: list[float], n: int) -> None:
    reveal_type(np.reshape(values, (-1, 3)))
    reveal_type(np.reshape([1.0, 2.0, 3.0, 4.0], (2, -1)))
    reveal_type(np.reshape(values, (n, -1)))
    reveal_type(np.reshape(values, (2, 3)))
    pairs = np.reshape(values, (-1, 2))
    reveal_type(pairs.T)
    grid = np.reshape(values, (-1, 1)) * np.zeros((1, 6))
    reveal_type(grid)
    reveal_type(grid.reshape(-1, 4))
    reveal_type(grid.ravel())


if __name__ == "__main__":
    values = [float(k) for k in range(12)]
    grid = np.reshape(values, (-1, 1)) * np.zeros((1, 6))
    print(
        np.reshape(values, (-1, 3)).shape,
        np.reshape([1.0, 2.0, 3.0, 4.0], (2, -1)).shape,
        np.reshape(values, (4, -1)).shape,
        np.reshape(values[:6], (2, 3)).shape,
        np.reshape(values, (-1, 2)).T.shape,
        grid.shape,
        grid.reshape(-1, 4).shape,
        grid.ravel().shape,
    )
