"""A join of NumPy scalars built at runtime: each item has shape ()."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F32, F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def totals(x: F64[N, M]) -> F64[N]:
    return np.stack([np.sum(r) for r in np.unstack(x)])


def show(x: F64[N, M], y: F32[N, M], scalars: list[np.float64]) -> None:
    reveal_type(np.stack([r.max() for r in y]))
    reveal_type(np.stack([np.sum(r) > 0 for r in x], axis=-1))
    reveal_type(np.stack([np.sum(r) for r in x if r[0] > 0]))
    reveal_type(np.stack(scalars))
    reveal_type(np.hstack([np.sum(r) for r in x]))
    reveal_type(np.vstack([np.sum(r) for r in x]))
    reveal_type(np.column_stack([np.sum(r) for r in x]))
    reveal_type(np.concatenate([np.sum(r) for r in x], axis=None))


if __name__ == "__main__":
    a = np.ones((3, 2))
    print(totals(a).shape, np.stack([np.sum(r) > 0 for r in a], axis=-1).shape)
    items = [np.sum(r) for r in a]
    print(np.hstack(items).shape, np.vstack(items).shape, np.column_stack(items).shape)
    print(np.concatenate(items, axis=None).shape)
