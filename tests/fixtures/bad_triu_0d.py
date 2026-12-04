"""np.triu and np.tril report a 0-d input, for which numpy has no triangle."""
from typing import Any

import numpy as np


def triangles() -> None:
    np.triu(np.ones(()))  # E: 0-d
    np.tril(np.ones(()), 1)  # E: 0-d, any k
    np.triu(np.ones(3))
    np.tril(np.ones((2, 3)))


if __name__ == "__main__":
    shape: Any = ()
    for call in (np.triu, np.tril):
        try:
            call(np.ones(shape))
        except TypeError as e:
            print(type(e).__name__)
    print(np.triu(np.ones(3)).shape, np.tril(np.ones((2, 3))).shape)
