"""np.fromiter and np.frombuffer with count=k are (k,)."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]


def read(v: V[N], data: bytes) -> None:
    reveal_type(np.fromiter(range(5), dtype=np.float64, count=3))
    reveal_type(np.fromiter((x * 2 for x in v), np.float32, len(v)))
    reveal_type(np.fromiter(range(5), dtype=np.int64))
    reveal_type(np.frombuffer(data, dtype=np.uint8, count=4))
    reveal_type(np.frombuffer(data, np.uint16, count=2, offset=1))
    reveal_type(np.frombuffer(data))
    wrong: np.ndarray[tuple[N], np.dtype[np.float32]] = np.fromiter(range(5), np.float32, count=3)  # E: (3,)


if __name__ == "__main__":
    v = np.ones(4)
    a = np.fromiter(range(5), dtype=np.float64, count=3)
    b = np.fromiter((x * 2 for x in v), np.float32, len(v))
    c = np.frombuffer(b"abcdefgh", dtype=np.uint8, count=4)
    d = np.frombuffer(b"abcdefgh", np.uint16, count=2, offset=1)
    print(a.shape, b.shape, b.dtype, c.shape, d.shape, d.dtype)
