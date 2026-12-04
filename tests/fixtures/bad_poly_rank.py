"""np.polyder and np.polyint report a p of a rank other than 1 that numpy refuses."""
from typing import Any

import numpy as np


def ranks(n: int) -> None:
    np.polyint(np.ones((2, 3)))  # E: 2-D p
    np.polyint(np.ones(()), 2)  # E: 0-d p
    np.polyint(np.ones((n, 3)))  # E: any 2-D p, unknown first axis too
    np.polyder(np.ones((2, 3)))  # E: the powers do not broadcast at m=1
    np.polyder(np.ones(()), 0)  # E: 0-d p, any m
    np.polyder(np.ones((3, 3)), 0)  # E: the powers do not broadcast at m=0
    np.polyint(np.ones((2, 3)), 0)
    np.polyder(np.ones((2, 3)), 0)
    np.polyder(np.ones((1, 1)), 2)
    np.polyder(np.ones((n, 3)))
    np.polyint(np.ones((2, 3)), k=np.zeros((1, 3)))


if __name__ == "__main__":
    shapes: Any = [(2, 3), (), (4, 3), (2, 3), (), (3, 3)]
    orders: Any = [1, 2, 1, 1, 0, 0]
    calls = [np.polyint] * 3 + [np.polyder] * 3
    for call, shape, order in zip(calls, shapes, orders):
        try:
            call(np.ones(shape), order)
        except (TypeError, ValueError) as e:
            print(type(e).__name__)
    passes: Any = [(np.polyint, (2, 3), 0), (np.polyder, (2, 3), 0), (np.polyder, (1, 1), 2)]
    print([np.shape(call(np.ones(shape), order)) for call, shape, order in passes])
