"""shuffle reports a 0-d array and an axis out of range."""
from typing import Any

import numpy as np


def shuffles() -> None:
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    g.shuffle(np.ones(()))  # E: 0-d
    r.shuffle(np.ones(()))  # E: RandomState too
    np.random.shuffle(np.ones(()))  # E: the module function too
    g.shuffle(np.ones((2, 3)), axis=2)  # E: axis out of range
    g.shuffle(np.ones((2, 3)), axis=1)
    g.shuffle(np.ones(0))
    r.shuffle(np.ones((2, 3)))


if __name__ == "__main__":
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    shape: Any = ()
    for call in (g.shuffle, r.shuffle, np.random.shuffle):
        try:
            call(np.ones(shape))
        except TypeError as e:
            print(type(e).__name__)
    axis: Any = 2
    try:
        g.shuffle(np.ones((2, 3)), axis=axis)
    except np.exceptions.AxisError as e:
        print(type(e).__name__)
