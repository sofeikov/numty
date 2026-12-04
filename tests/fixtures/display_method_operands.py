"""a.dot and a.clip with a list display argument: the array numpy makes of it."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)


def project(a: F64[N, 3], m: F64[3, 3]) -> None:
    reveal_type(m.dot([1.0, 2.0, 3.0]))
    reveal_type(a.dot([1.0, 2.0, 3.0]))
    reveal_type(a.clip([0.0, 0.0, 0.0], 1.0))
    reveal_type(a.clip(max=[1.0, 1.0, 1.0]))
    bad = m.dot([1.0, 2.0])  # E: 3 vs 2
    worse = a.clip([0.0, 0.0], 1.0)  # E: 3 vs 2


if __name__ == "__main__":
    a = np.ones((4, 3))
    m = np.eye(3)
    print(
        m.dot([1.0, 2.0, 3.0]).shape,
        a.dot([1.0, 2.0, 3.0]).shape,
        a.clip([0.0, 0.0, 0.0], 1.0).shape,
        a.clip(max=[1.0, 1.0, 1.0]).shape,
    )
