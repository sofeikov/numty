"""np.histogram reports bins numpy refuses; no edges give no counts."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def counts(x: F64[N], table: F64[N, 3]) -> None:
    np.histogram(x, bins=table)  # E: 2-D edges
    np.histogram(x, bins=[[0.0, 1.0]])  # E: a nested display
    np.histogram(x, bins=0)  # E: no bins
    np.histogram_bin_edges(x, bins=table)  # E: 2-D edges
    reveal_type(np.histogram(x, bins=np.ones(0)))
    reveal_type(np.histogram(x, bins=np.ones(1)))


if __name__ == "__main__":
    t: Any = np.ones((5, 3))
    for f, bins in ((np.histogram, t), (np.histogram, [[0.0, 1.0]]), (np.histogram, 0), (np.histogram_bin_edges, t)):
        try:
            f(np.ones(5), bins=bins)
        except ValueError:
            print("ValueError")
    h, e = np.histogram(np.ones(5), bins=np.ones(0))
    h1, e1 = np.histogram(np.ones(5), bins=np.ones(1))
    print(h.shape, e.shape, h1.shape, e1.shape)
