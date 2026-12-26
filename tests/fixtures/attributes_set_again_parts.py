"""An attribute that two methods set to an item of a tuple, or to one of several values in a row."""
import numpy as np

from numty import F64, I64, N


class Events:
    def __init__(self, x: F64[N]) -> None:
        self.hits = np.where(x > 0)[0]
        self.rows = np.nonzero(x)[0]
        self.up, self.down = x[x > 0], x[x < 0]
        self.once = np.where(x > 0)[0]
        self.kept: I64[3] = np.arange(3)

    def step(self, z: F64[N]) -> None:
        self.hits = np.where(z > 0)[0]
        self.rows = self.rows[1:]
        self.up, self.down = z[z > 0], z[z < 0]

    def refused(self) -> None:
        self.hits = np.ones((3, 3), dtype=np.int64)  # E: assignment
        self.up, self.down = np.ones(3), np.ones((3, 3))  # E: assignment


p, q = Events(np.array([1.0, 2.0, -3.0])), Events(np.array([1.0, -2.0, -3.0]))
p.step(np.array([1.0, 2.0, 3.0, 4.0]))
print(p.hits.shape, p.rows.shape, p.up.shape, p.down.shape)
p.once + q.once if len(p.once) == 99 else None  # E: numty-names
