"""A reshape of a shape with an unknown size is not a change of total."""
import numpy as np
from numty import U8, M, N


def back(x: U8[M, N]) -> None:
    halves = x.reshape(2, -1)  # (2, ?U): M*N is not known to be even
    reveal_type(halves)  # line 8
    reveal_type(halves.reshape(x.shape))  # line 9: (M, N), valid whenever the first reshape is
    reveal_type(x.reshape(2, -1).reshape(-1))  # line 10


if __name__ == "__main__":
    x = np.zeros((4, 3), np.uint8)
    print(x.reshape(2, -1).reshape(x.shape).shape)
