"""A lambda that names the variable the call sets: mypy alone accepts each of these."""
import threading
from collections.abc import Callable

import numpy as np

from numty import F64, N


class Button:
    def __init__(self, press: Callable[[], object]) -> None:
        self.press = press

    def off(self) -> str:
        return "off"


class Menu:
    def __init__(self, items: list[tuple[str, Button]]) -> None:
        self.items = items


def keep(x: F64[N], done: Callable[[], object]) -> F64[N]:
    done()
    return x


def timer() -> threading.Timer:
    t = threading.Timer(0.0, lambda: t.cancel())
    return t


def button() -> str:
    b = Button(lambda: b.off())
    return str(b.press())


def menu() -> str:
    m = Menu([("x", Button(press=lambda: len(m.items)))])
    return str(m.items[0][1].press())


def array() -> F64[4]:
    late: list[object] = []
    y = keep(np.ones(4), lambda: late.append(lambda: y))
    return y


print(type(timer()).__name__, button(), menu(), array().shape)
