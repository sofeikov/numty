"""An array read from a list, a dict or an object keeps its known sizes next to an `int` one."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

T = TypeVar("T")


@dataclass
class Box(Generic[T]):
    item: T


def rows(n: int) -> F64[int, 3]:
    return np.ones((n, 3))


xs = [rows(2), rows(4)]
sets = {"train": rows(8), "test": rows(2)}
box = Box(rows(5))
for name, x in sets.items():
    reveal_type(x)
    print(name, (x @ np.ones(3)).shape)
    x @ np.ones(4) if len(x) == 99 else None  # E: numty-shape
for i, y in enumerate(xs):
    y @ np.ones(4) if len(y) == 99 else None  # E: numty-shape
for a, b in zip(xs, sets.values()):
    a @ b.T
    a + np.ones(4) if len(a) == 99 else None  # E: numty-broadcast
reveal_type(xs[0])
reveal_type(sets["test"])
reveal_type(sets.get("train", xs[1]))
reveal_type(list(reversed(xs))[0])
reveal_type(next(iter(xs)))
reveal_type(max(xs, key=len))
reveal_type(box.item)
wide: F64[int, 4] = xs[0]  # E: assignment
last = xs.pop()
last @ np.ones(4) if len(last) == 99 else None  # E: numty-shape
# An array itself, not a container: an axis goes away.
reveal_type(next(iter(rows(6))))
