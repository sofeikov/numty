"""np.select reports displays of two lengths, and no conditions."""
from typing import Any

import numpy as np


def selects() -> None:
    v = np.ones(3)
    np.select([v > 0], [v, v])  # E: 1 condition, 2 choices
    np.select([v > 0, v < 0], [v])  # E: 2 conditions, 1 choice
    np.select([], [])  # E: no conditions
    np.select((v > 0,), [v])


if __name__ == "__main__":
    line = np.ones(3)
    one: Any = [line > 0]
    two: Any = [line > 0, line < 0]
    none: Any = []
    for conds, choices in ((one, [line, line]), (two, [line]), (none, none)):
        try:
            np.select(conds, choices)
        except ValueError as e:
            print(type(e).__name__)
