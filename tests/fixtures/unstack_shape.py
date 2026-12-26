"""np.unstack gives one array per entry of its axis, each without that axis."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def pieces(x: F64[N, K], w: F32[N]) -> None:
    reveal_type(np.unstack(x))
    reveal_type(np.unstack(x, axis=-1))
    reveal_type(np.unstack(w))
    reveal_type(np.unstack(np.ones((2, 3))))
    first, second = np.unstack(np.ones((2, 3)), axis=0)
    reveal_type(first)
    for row in np.unstack(x):
        reveal_type(row)
    a, b = np.unstack(np.ones((3, 4)))
    reveal_type(np.unstack(x, axis=2))


def objects(o: np.ndarray[tuple[N], np.dtype[np.object_]]) -> list[object]:
    # An entry of an object array is the object, not an `np.object_`.
    return [entry * 2 for entry in np.unstack(o)]


if __name__ == "__main__":
    parts = np.unstack(np.ones((2, 3)), axis=-1)
    print(len(parts), parts[0].shape)
    entries = np.unstack(np.arange(1, 4, dtype=np.float32))
    print(type(entries[1]).__name__, entries[1])
    print(objects(np.array([1, "a"], dtype=object)))
