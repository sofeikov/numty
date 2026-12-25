"""A function in a function sees the sizes of the one around it."""
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
K = TypeVar("K", bound=int)


def gradient(x: F64[N, D], y: F64[N], b: F64[D]) -> F64[D]:
    def resid(b: F64[D]) -> F64[N]:
        return x @ b - y

    def padded(w: F64[K]) -> F64["N-1", "N+K"]:
        return np.outer(y[1:], np.concatenate([y, w]))

    def positive(w: F64[N]) -> F64[K]:
        return w[w > 0]

    reveal_type(resid(b))
    reveal_type(padded(b))
    if TYPE_CHECKING:
        reveal_type(positive(y))
    return x.T @ resid(b)


def words(x: F64["n d"], y: F64["n k"], w0: F64["d k"]) -> F64["d k"]:
    def fwd(w: F64["d k"]) -> F64["n k"]:
        return x @ w

    def grad(w: F64["d k"]) -> F64["d k"]:
        r: F64["n k"] = fwd(w) - y
        return x.T @ r

    def cut(w: F64["n-1 d"]) -> F64["n-1 d"]:
        return x[1:] + w

    def scale(v: F64["n m"]) -> F64["n m"]:
        return v * 2.0

    reveal_type(fwd(w0))
    reveal_type(cut(x[1:]))
    reveal_type(scale(y))
    return w0 - grad(w0)


def declared_words(x: F64["N D"], w0: F64["N D"]) -> F64["N N"]:
    def gram(w: F64["N D"]) -> F64["N N"]:
        local: F64[N, D] = w
        return x @ local.T

    reveal_type(gram(w0))
    return gram(w0)


class Model(Generic[N]):
    def __init__(self, y: F64[N]) -> None:
        self.y = y

    def twice(self) -> F64[N]:
        def scaled(s: float) -> F64[N]:
            return self.y * s

        def cut(s: float) -> F64["N-1"]:
            return self.y[1:] * s

        reveal_type(scaled(2.0))
        reveal_type(cut(2.0))
        return scaled(2.0) + self.y


def any_size(x: F64[N, D], n: int) -> None:
    def apply(b: F64[D], k: N) -> F64[N]:
        return x @ b

    if TYPE_CHECKING:
        # What is not known of an argument is no error.
        apply(np.zeros(n), n)


gradient(np.ones((5, 2)), np.ones(5), np.ones(2))
words(np.ones((4, 2)), np.ones((4, 3)), np.ones((2, 3)))
declared_words(np.ones((2, 3)), np.ones((2, 3)))
Model(np.ones(4)).twice()
