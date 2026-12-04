"""np.packbits and np.unpackbits report an axis out of range and a count past every bit."""
from typing import Any

import numpy as np


def bits() -> None:
    b, u = np.ones((2, 3), dtype=np.bool_), np.ones((2, 3), dtype=np.uint8)
    np.packbits(b, axis=2)  # E: axis out of range
    np.packbits(b, axis=-3)  # E: axis out of range
    np.unpackbits(u, axis=2)  # E: axis out of range
    np.unpackbits(u, axis=1, count=-25)  # E: 24 bits along axis 1
    np.unpackbits(u, axis=1, count=-24)  # every bit dropped: (2, 0)


if __name__ == "__main__":
    b: Any = np.ones((2, 3), dtype=np.bool_)
    u: Any = np.ones((2, 3), dtype=np.uint8)
    calls = (
        lambda: np.packbits(b, axis=2),
        lambda: np.packbits(b, axis=-3),
        lambda: np.unpackbits(u, axis=2),
        lambda: np.unpackbits(u, axis=1, count=-25),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
    print(np.unpackbits(u, axis=1, count=-24).shape)
