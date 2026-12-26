"""The sizes of a call are checked next to a lambda that names the variable the call sets."""
from collections.abc import Callable

import numpy as np

from numty import F64, N


class Button:
    def __init__(self, press: Callable[[], object]) -> None:
        self.press = press


def pair(x: F64[N], y: F64[N], done: Callable[[], object]) -> F64[N]:
    return x + y


def use() -> None:
    b = Button(lambda: b.press)
    z = pair(np.ones(3), np.ones(4), lambda: z)  # E: numty-callsite
    pair(np.ones(3), np.ones(4), b.press)  # E: numty-callsite
