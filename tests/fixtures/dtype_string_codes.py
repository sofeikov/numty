"""dtype= strings numpy accepts besides the names: type codes and Python names."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]


def codes(v: V[N]) -> None:
    reveal_type(v.astype("f4"))
    reveal_type(v.astype("<i8"))
    reveal_type(v.astype("float"))
    reveal_type(np.zeros((2, 3), dtype="u1"))
    reveal_type(np.zeros((2, 3), "c16"))
    reveal_type(np.asarray([1, 2], dtype="?"))
    reveal_type(np.full(3, 1, dtype="int"))
    reveal_type(np.arange(4, dtype="i4"))
    reveal_type(np.empty_like(v, dtype="=f2"))
    wrong: np.ndarray[tuple[N], np.dtype[np.float64]] = v.astype("f4")  # E: float32


if __name__ == "__main__":
    v = np.ones(3)
    print(
        v.astype("f4").dtype,
        v.astype("<i8").dtype,
        v.astype("float").dtype,
        np.zeros((2, 3), dtype="u1").dtype,
        np.zeros((2, 3), "c16").dtype,
        np.asarray([1, 2], dtype="?").dtype,
        np.full(3, 1, dtype="int").dtype,
        np.arange(4, dtype="i4").dtype,
        np.empty_like(v, dtype="=f2").dtype,
    )
