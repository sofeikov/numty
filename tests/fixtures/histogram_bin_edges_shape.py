"""np.histogram_bin_edges is np.histogram's edges: one more than the count of bins."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def edges(v: F64[N], w: F32[N], i: I64[N], e: F64[B], k: B) -> F64[B]:
    reveal_type(np.histogram_bin_edges(v))
    reveal_type(np.histogram_bin_edges(w, bins=16))
    reveal_type(np.histogram_bin_edges(i, bins=5))
    reveal_type(np.histogram_bin_edges(v, bins=e))
    reveal_type(np.histogram_bin_edges(v, bins=k))
    reveal_type(np.histogram_bin_edges(v, bins="auto"))
    return np.histogram_bin_edges(v, bins=e)


if __name__ == "__main__":
    v = np.arange(5.0)
    print(np.histogram_bin_edges(v).shape, np.histogram_bin_edges(np.arange(5), bins=5).dtype)
