"""a.clip: each bound once in the message, and a None bound means no clipping on that side."""
from typing import Any, TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)


def bounded(a: F64[N, 3]) -> None:
    a.clip(np.zeros(2), 1.0)  # E: (shapes (N, 3) vs (2,))
    a.clip(np.zeros(2), np.ones(()))  # E: (shapes (N, 3), (2,), ())
    a.clip(None, np.zeros(2))  # E: (shapes (N, 3) vs (2,))
    reveal_type(a.clip(None, 1.0))


if __name__ == "__main__":
    a: Any = np.ones((4, 3))
    raised = 0
    try:
        a.clip(np.zeros(2), 1.0)
    except ValueError:
        raised += 1
    try:
        a.clip(np.zeros(2), np.ones(()))
    except ValueError:
        raised += 1
    try:
        a.clip(None, np.zeros(2))
    except ValueError:
        raised += 1
    print(raised, a.clip(None, 1.0).shape)
