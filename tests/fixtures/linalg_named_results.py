"""eig, eigh and slogdet keep numpy's named results: the fields read, unpacking keeps the shapes."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def named(s: F64[N, N], m: F64[3, 3]) -> None:
    reveal_type(np.linalg.slogdet(m).logabsdet)
    reveal_type(np.linalg.eigh(s).eigenvalues)
    reveal_type(np.linalg.eig(s).eigenvectors)
    sign, logabs = np.linalg.slogdet(m)
    reveal_type(logabs)
    w, v = np.linalg.eigh(s)
    reveal_type(w)
    reveal_type(v)


if __name__ == "__main__":
    m = np.eye(3)
    print(np.linalg.slogdet(m).logabsdet, np.linalg.eigh(m).eigenvalues.shape, np.linalg.eig(m).eigenvectors.shape)
