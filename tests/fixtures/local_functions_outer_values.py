"""A local function that uses a number or an object of the function around it takes a vector of any size."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


@dataclass
class Config:
    eps: float


class Model:
    count = 3

    def __init__(self) -> None:
        self.eps = 0.5

    def closure(self, x: F64["N D"]) -> None:
        def f(v: F64[N]) -> F64[N]:
            return v / self.eps * self.count

        print(list(map(f, [x[0]]))[0].shape)


def noisy(x: F64["N D"], rng: np.random.Generator, config: Config, names: list[str], eps=1e-9) -> None:
    n, d = x.shape
    total = x.sum()
    first = x[:, 0][0]
    norm = np.linalg.norm(x)

    def jitter(v: F64[N]) -> F64[N]:
        return v + rng.normal(size=v.shape) / config.eps + eps + len(names)

    def share(v: F64[N]) -> F64[N]:
        print(x.shape, v.shape)
        return v / n * total - first / norm + d

    def inside(v: F64[N]) -> F64[N]:
        return v / len(x) + x.mean() - float(np.max(x)) + x[0, 0] + np.linalg.norm(x)

    def twice(f: Callable[[F64[N]], F64[N]], v: F64[N]) -> F64[N]:
        return f(f(v))

    class Drop:
        def __call__(self, v: F64[N]) -> F64[N]:
            return v * rng.random()

    same = jitter
    print(list(map(jitter, [x[0], x[1]]))[0].shape, {"share": share}["share"](x[0]).shape, Drop()(x[0]).shape)
    print(list(map(inside, [x[0]]))[0].shape, twice(jitter, x[0]).shape, same(x[0]).shape)


def weighted(x: F64["N D"], rng: np.random.Generator) -> None:
    y = x[:, 0]
    w = np.ones(len(x)) / len(x)
    n, _ = x.shape
    noise = rng.normal(size=n)
    columns = [x[:, j] for j in range(3)]

    def by_weight(v: F64[N]) -> F64[N]:
        return w * v

    def moved(v: F64[N]) -> F64[N]:
        return noise + v - x.mean(axis=1)

    def copied(v: F64[N]) -> F64[N]:
        z = y
        return z + v

    def chosen(v: F64[N]) -> F64[N]:
        return np.where(v > 0, y, v) + columns[0]

    def product(v: F64[N]) -> float:
        return float(np.dot(y, v))

    def item(v: F64[N], i: int) -> F64[N]:
        return v * y[i]

    print(by_weight(y).shape, moved(y).shape, copied(y).shape, chosen(y).shape, product(y), item(x[0], 1).shape)
    if len(x) == 99:
        list(map(by_weight, [x[0]]))  # E: arg-type
        list(map(moved, [x[0]]))  # E: arg-type
        list(map(copied, [x[0]]))  # E: arg-type
        list(map(chosen, [x[0]]))  # E: arg-type
        list(map(product, [x[0]]))  # E: arg-type


noisy(np.ones((4, 3)), np.random.default_rng(0), Config(2.0), ["a"])
weighted(np.ones((4, 3)), np.random.default_rng(0))
Model().closure(np.ones((4, 3)))
