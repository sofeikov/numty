"""An attribute whose first value has an unknown size or no rows, set again by another method."""
from typing import TYPE_CHECKING

import numpy as np

from numty import F64, N, M

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x


class Particles:
    def __init__(self, x: F64[N]) -> None:
        self.x = x[x > 0]
        self.count = len(x[x > 0])
        self.levels, self.counts = np.unique(x, return_counts=True)
        self.rows = np.zeros((0, 3))
        self.columns = np.zeros((0, 3)).T
        self.trace = np.zeros(0)
        self.fixed = np.zeros(3)
        self.once = x[x > 0]
        self.scaled = x[x > 0]

    def step(self, row: F64[1, 3], z: F64[M]) -> None:
        self.x = self.x[self.x > 1]
        self.count = 0
        self.levels, self.counts = np.unique(z, return_counts=True)
        self.rows = np.vstack([self.rows, row])
        self.columns = np.hstack([self.columns, row.T])
        self.trace = np.append(self.trace, z)
        self.trace = np.concatenate([self.trace, z])
        self.scaled *= 2

    def reset(self) -> None:
        self.fixed = np.zeros(4)  # E: assignment
        self.rows = np.zeros((0, 4))  # E: assignment


history = np.zeros((0, 3))


def record(row: F64[1, 3]) -> None:
    global history
    history = np.vstack([history, row])


p, q = Particles(np.array([1.0, 2.0, 3.0])), Particles(np.array([1.0, 2.0, -3.0]))
p.step(np.ones((1, 3)), np.ones(4))
record(np.ones((1, 3)))
print(p.x.shape, p.levels.shape, p.rows.shape, p.columns.shape, p.trace.shape, history.shape)
reveal_type(p.x)
reveal_type(p.rows)
p.rows @ np.ones(4) if len(p.rows) == 99 else None  # E: numty-shape
p.once + q.once if len(p.once) == 99 else None  # E: numty-names
p.scaled + q.scaled if len(p.once) == 99 else None  # E: numty-names
