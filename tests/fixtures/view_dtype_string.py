"""ndarray.view reads a dtype string as it reads a dtype type."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]
A = np.ndarray[tuple[N, K], np.dtype[np.float32]]
Z = np.ndarray[tuple[()], np.dtype[np.float64]]


def views(v: V[N], a: A[N, K], z: Z) -> None:
    reveal_type(v.view("i8"))
    reveal_type(a.view("f8"))
    reveal_type(a.view("u1"))
    reveal_type(z.view("int64"))
    wrong: np.ndarray[tuple[N], np.dtype[np.float64]] = v.view("i8")  # E: int64


if __name__ == "__main__":
    v = np.ones(3)
    a = np.ones((2, 4), np.float32)
    z = np.array(1.0)
    print(v.view("i8").dtype, a.view("f8").shape, a.view("u1").shape, z.view("int64").shape, z.view("int64").dtype)
