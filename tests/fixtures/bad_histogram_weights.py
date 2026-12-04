"""np.histogram and np.histogram_bin_edges report weights of another shape than a."""
from typing import Any

import numpy as np


def weights(n: int) -> None:
    v = np.ones(3)
    np.histogram(v, weights=np.ones(4))  # E: another length
    np.histogram(v, weights=np.ones((3, 1)))  # E: another rank
    np.histogram_bin_edges(np.ones((2, 3)), weights=np.ones((3, 2)))  # E: the same size, another shape
    np.histogram(np.ones(n), weights=np.ones((n, 1)))  # E: unknown sides too
    np.histogram(v, weights=np.ones(3))
    np.histogram(np.ones(n), weights=np.ones(n))
    np.histogram(v, weights=None)


if __name__ == "__main__":
    shapes: Any = [((3,), (4,)), ((3,), (3, 1)), ((2, 3), (3, 2)), ((4,), (4, 1))]
    for i, (sa, sw) in enumerate(shapes):
        call: Any = np.histogram_bin_edges if i == 2 else np.histogram
        try:
            call(np.ones(sa), weights=np.ones(sw))
        except ValueError as e:
            print(type(e).__name__)
    print(np.histogram(np.ones(3), weights=np.ones(3))[0].sum())
