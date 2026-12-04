"""np.histogram2d and np.histogramdd report samples of a rank numpy refuses."""
from typing import Any

import numpy as np


def ranks(n: int) -> None:
    v = np.ones(3)
    np.histogram2d(np.ones((2, 3)), np.ones((2, 3)))  # E: 2-D x
    np.histogram2d(np.ones(()), np.ones(()))  # E: 0-d x
    np.histogram2d(v, np.ones((3, 1)))  # E: 2-D y
    np.histogram2d(np.ones((n, 3)), v)  # E: unknown first axis too
    np.histogramdd(np.ones((2, 3, 4)))  # E: a 3-D sample
    np.histogramdd([v, np.ones((1, 3))])  # E: a 2-D array in a display
    np.histogramdd(np.ones((5, 2)))
    np.histogramdd(np.ones(()))
    np.histogramdd([np.ones(()), np.ones(())])
    np.histogramdd((v, v))


if __name__ == "__main__":
    shapes: Any = [((2, 3), (2, 3)), ((), ()), ((3,), (3, 1)), ((4, 3), (3,))]
    for sx, sy in shapes:
        try:
            np.histogram2d(np.ones(sx), np.ones(sy))
        except (TypeError, ValueError) as e:
            print(type(e).__name__)
    samples: Any = [np.ones((2, 3, 4)), [np.ones(3), np.ones((1, 3))]]
    for sample in samples:
        try:
            np.histogramdd(sample)
        except ValueError as e:
            print(type(e).__name__)
    passes: Any = [np.ones((5, 2)), np.ones(()), [np.ones(()), np.ones(())], (np.ones(3), np.ones(3))]
    print([np.histogramdd(sample)[0].shape for sample in passes])
