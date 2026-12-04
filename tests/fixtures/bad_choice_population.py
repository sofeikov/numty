"""Generator.choice and RandomState.choice report a population numpy refuses."""
from typing import Any

import numpy as np


def populations(n: int) -> None:
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    g.choice(3, 5, replace=False)  # E: more samples than the population
    g.choice(3, (2, 2), replace=False)  # E: a size of 4 samples
    g.choice(np.ones((2, 3)), 4, replace=False, axis=1)  # E: along axis 1
    g.choice([1, 2, 3], 4, replace=False)  # E: a display
    np.random.choice(3, 5, replace=False)  # E: RandomState too
    g.choice(0)  # E: an int a below 1
    g.choice(np.ones((2, 0)), 1, axis=1)  # E: an empty axis
    r.choice([], 2)  # E: an empty display
    g.choice(3, 3, replace=False)
    g.choice(3, 5)
    g.choice(0, 0)
    g.choice(np.ones((2, 0)), 0, axis=1)
    g.choice(n, 5, replace=False)


if __name__ == "__main__":
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    no: Any = False
    hollow: Any = (2, 0)
    empty: Any = []
    calls = (
        lambda: g.choice(3, 5, replace=no),
        lambda: g.choice(3, (2, 2), replace=no),
        lambda: g.choice(np.ones((2, 3)), 4, replace=no, axis=1),
        lambda: g.choice([1, 2, 3], 4, replace=no),
        lambda: np.random.choice(3, 5, replace=no),
        lambda: g.choice(int(no)),
        lambda: g.choice(np.ones(hollow), 1, axis=1),
        lambda: r.choice(empty, 2),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
    print(g.choice(3, 3, replace=no).shape, g.choice(0, 0).shape, g.choice(np.ones((2, 0)), 0, axis=1).shape)
