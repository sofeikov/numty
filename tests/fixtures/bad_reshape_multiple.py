"""A reshape whose other sizes are a multiple of the element count."""
import numpy as np
from numty import I64, N


def f(a: I64[N]) -> None:
    np.reshape(a, (2 * a.shape[0], -1))  # line 7: half an element a row, for every N
    a.reshape(3 * a.shape[0], -1)  # line 8
    reveal_type(a.reshape(a.shape[0], -1))  # line 9: (N, 1)


if __name__ == "__main__":
    for n in (0, 1, 2, 5):
        a = np.zeros(n, np.int64)
        for rows in (2 * n, 3 * n):
            try:
                np.reshape(a, (rows, -1))
            except ValueError:
                print("ValueError")
