"""np.cumulative_sum and np.cumulative_prod keep the shape; include_initial adds one along the axis."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def running(v: F64[N], x: F64[N, K], w: F32[N], i: I32[N]) -> F64[N, K]:
    reveal_type(np.cumulative_sum(v))
    reveal_type(np.cumulative_sum(w, include_initial=True))
    reveal_type(np.cumulative_sum(x, axis=1))
    reveal_type(np.cumulative_sum(x, axis=0, include_initial=True))
    reveal_type(np.cumulative_prod(i))
    reveal_type(np.cumulative_prod(np.ones((2, 3)), axis=-1, include_initial=True))
    reveal_type(np.cumulative_sum(x))
    np.cumulative_sum(x, axis=2)
    return np.cumulative_sum(x, axis=1)


if __name__ == "__main__":
    a = np.ones((2, 3))
    print(np.cumulative_prod(a, axis=-1, include_initial=True).shape, np.cumulative_prod(np.ones(3, np.int32)).dtype)
