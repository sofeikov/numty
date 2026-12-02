"""A requested shape written as a starred display is read like one written plainly."""
import numpy as np
from numty import I64, U8, M, N


def f(a: I64[N, M, M], b: U8[M, N]) -> None:
    a.reshape(*(2, a.shape[0] * a.shape[1] * a.shape[2]))  # line 7: twice the elements
    a.reshape(2, a.shape[0] * a.shape[1] * a.shape[2])  # line 8: the same, without the star
    reveal_type(b.reshape(*(b.shape[1], b.shape[0])))  # line 9: (N, M)


if __name__ == "__main__":
    a = np.zeros((2, 3, 3), np.int64)
    reshape = getattr(a, "reshape")  # by name, so that mypy reads the calls once, above
    for requested in ((2, 18), (2, 18)):
        try:
            reshape(*requested)
        except ValueError:
            print("ValueError")
    print(np.zeros((3, 2), np.uint8).reshape(*(2, 3)).shape)
