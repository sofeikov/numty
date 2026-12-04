"""A reduction of a list or tuple display of arrays of one shape: numpy stacks them first."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]


def stacked(v: V[N], i: np.ndarray[tuple[N], np.dtype[np.int64]]) -> None:
    reveal_type(np.mean([v, 2 * v], axis=0))
    reveal_type(np.max((v, v), axis=0))
    reveal_type(np.any([v > 0, v < 1], axis=0))
    reveal_type(np.median([v, v], axis=1))
    reveal_type(np.sum([i, i], axis=0))
    reveal_type(np.argmax([v, v], axis=0))
    reveal_type(np.cumsum([v, v], axis=1))
    reveal_type(np.percentile([v, v], 50, axis=0))
    reveal_type(np.mean([v, i], axis=0))
    reveal_type(np.average([v, v], axis=1, weights=v))
    wrong: np.ndarray[tuple[N, N], np.dtype[np.float64]] = np.mean([v, v], axis=0)  # E: (N,)


if __name__ == "__main__":
    v = np.linspace(-1.0, 2.0, 4)
    i = np.arange(4)
    print(
        np.mean([v, 2 * v], axis=0).shape,
        np.max((v, v), axis=0).dtype,
        np.any([v > 0, v < 1], axis=0).dtype,
        np.median([v, v], axis=1).shape,
        np.sum([i, i], axis=0).dtype,
        np.argmax([v, v], axis=0).shape,
        np.cumsum([v, v], axis=1).shape,
        np.percentile([v, v], 50, axis=0).shape,
        np.mean([v, i], axis=0).dtype,
        np.average([v, v], axis=1, weights=v).shape,
    )
