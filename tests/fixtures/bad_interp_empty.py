"""np.interp reports empty sample points for an x that holds a value."""
from typing import Any

import numpy as np


def samples(n: int) -> None:
    e = np.ones(0)
    np.interp(1.0, e, e)  # E: a scalar x
    np.interp(np.ones(3), e, e)  # E: a nonempty x
    np.interp(np.ones((2, 3)), np.ones((0,)), np.ones((0,)))  # E: a 2-D x
    np.interp(np.ones(0), e, e)
    np.interp(np.ones(n), e, e)
    np.interp(np.ones((2, 0)), e, e)


if __name__ == "__main__":
    xs: Any = [1.0, np.ones(3), np.ones((2, 3))]
    for x in xs:
        try:
            np.interp(x, np.ones(0), np.ones(0))
        except ValueError as e:
            print(type(e).__name__)
    print(np.interp(np.ones(0), np.ones(0), np.ones(0)).shape, np.interp(np.ones((2, 0)), np.ones(0), np.ones(0)).shape)
