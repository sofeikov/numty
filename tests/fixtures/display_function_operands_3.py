"""np.clip, np.average, np.meshgrid and np.polyfit with list displays: the arrays numpy makes of them."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)


def fit(a: F64[N, 3], v: F64[N]) -> None:
    reveal_type(np.clip(a, [0.0, 0.0, 0.0], 1.0))
    reveal_type(np.clip([1, 5, 9], 2, 6))
    reveal_type(np.average(a, axis=1, weights=[1.0, 2.0, 3.0]))
    reveal_type(np.average([1.0, 2.0, 3.0]))
    reveal_type(np.meshgrid([1.0, 2.0], [1.0, 2.0, 3.0])[0])
    reveal_type(np.polyfit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1))
    bad = np.clip(a, [0.0, 0.0], 1.0)  # E: 3 vs 2
    worse = np.average(a, axis=1, weights=[1.0, 2.0])  # E: weights length 2


if __name__ == "__main__":
    a = np.ones((4, 3))
    print(
        np.clip(a, [0.0, 0.0, 0.0], 1.0).shape,
        np.clip([1, 5, 9], 2, 6).dtype,
        np.average(a, axis=1, weights=[1.0, 2.0, 3.0]).shape,
        type(np.average([1.0, 2.0, 3.0])).__name__,
        np.meshgrid([1.0, 2.0], [1.0, 2.0, 3.0])[0].shape,
        np.polyfit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1).shape,
    )
