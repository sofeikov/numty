"""np.tri gives an empty axis for a negative literal size, as numpy does."""
from typing import Any

import numpy as np


def lower() -> None:
    reveal_type(np.tri(-1))
    reveal_type(np.tri(2, -1))
    reveal_type(np.tri(-2, 3))
    reveal_type(np.tri(3, -2, k=-1))


if __name__ == "__main__":
    shapes: list[Any] = [np.tri(-1).shape, np.tri(2, -1).shape, np.tri(-2, 3).shape, np.tri(3, -2, k=-1).shape]
    print(*shapes)
