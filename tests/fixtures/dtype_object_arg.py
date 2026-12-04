"""dtype= given a dtype object of a sized scalar keeps the builder's shape."""
import numpy as np

from numty import F32, I32


def f(x: F32[3, 4], k: I32[2]) -> None:
    reveal_type(np.empty(5, dtype=k.dtype))
    reveal_type(np.zeros((3, 4), dtype=x.dtype))
    reveal_type(np.full(4, 1.0, dtype=x.dtype))
    reveal_type(np.arange(4, dtype=x.dtype))
    reveal_type(np.zeros(3, dtype=np.dtype(np.float32)))
    reveal_type(np.zeros(3, dtype=np.dtype("int32")))
    wrong: F32[4] = np.empty(5, dtype=x.dtype)  # E: (5,)


x = np.ones((3, 4), dtype=np.float32)
k = np.ones(2, dtype=np.int32)
print(
    np.empty(5, dtype=k.dtype).dtype,
    np.full(4, 1.0, dtype=x.dtype).dtype,
    np.arange(4, dtype=x.dtype).shape,
    np.zeros(3, dtype=np.dtype("int32")).dtype,
)
