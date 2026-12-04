"""np.sort_complex reports a 0-d input."""
from typing import Any

import numpy as np


def sorted_values() -> None:
    np.sort_complex(np.ones(()))  # E: 0-d
    np.sort_complex(np.ones((), np.int8))  # E: 0-d
    np.sort_complex(np.ones((), complex))  # E: 0-d
    np.sort_complex(np.ones(3))


if __name__ == "__main__":
    for dtype in (float, np.int8, complex):
        point: Any = np.ones((), dtype)
        try:
            np.sort_complex(point)
        except ValueError as e:
            print(type(e).__name__)
