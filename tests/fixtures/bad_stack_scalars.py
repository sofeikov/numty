"""Scalars have no axis to join along, and one to stack along."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def show(x: F64[N, M]) -> F64[M]:
    np.concatenate([np.sum(r) for r in x])
    np.stack([np.sum(r) for r in x], axis=1)
    return np.stack([np.sum(r) for r in x])


def run():  # not annotated, so not checked
    items = [np.sum(r) for r in np.ones((3, 2))]
    for join in (lambda: np.concatenate(items), lambda: np.stack(items, axis=1)):
        try:
            join()
        except ValueError:
            print("raises")


if __name__ == "__main__":
    run()
