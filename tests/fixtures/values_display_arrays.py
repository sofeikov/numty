"""A display of arrays as np.insert's or np.searchsorted's values adds the arrays' axes."""

import numpy as np

from numty import F64


def displays(g: F64[2, 3], r: F64[3], v: F64[5]) -> None:
    reveal_type(np.insert(g, 1, [r, r], axis=0))
    reveal_type(np.searchsorted(v, [r, r]))
    reveal_type(v.searchsorted((r, r)))
    reveal_type(np.searchsorted(v, [1.0, 2.0]))
    reveal_type(np.searchsorted(v, [[1.0], [2.0]]))


if __name__ == "__main__":
    g, r, v = np.ones((2, 3)), np.ones(3), np.arange(5.0)
    print(np.insert(g, 1, [r, r], axis=0).shape, np.searchsorted(v, [r, r]).shape, v.searchsorted((r, r)).shape)
    print(np.searchsorted(v, [1.0, 2.0]).shape, np.searchsorted(v, [[1.0], [2.0]]).shape)
