"""np.angle of integer and bool arrays: arctan2(0, z), numpy's own dtypes."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import I8, Bool, U16

N = TypeVar("N", bound=int)


def phases(
    u: np.ndarray[tuple[N], np.dtype[np.uint8]],
    i: I8[N],
    b: Bool[N],
    w: U16[N, 3],
    z: np.ndarray[tuple[N], np.dtype[np.complex64]],
) -> None:
    reveal_type(np.angle(u))
    reveal_type(np.angle(i))
    reveal_type(np.angle(b))
    reveal_type(np.angle(w))
    reveal_type(np.angle(np.arange(3)))
    reveal_type(np.angle(z))


if __name__ == "__main__":
    print(
        np.angle(np.ones(3, dtype=np.uint8)).dtype,
        np.angle(np.ones(3, dtype=np.int8)).dtype,
        np.angle(np.ones(3, dtype=bool)).dtype,
        np.angle(np.ones((3, 3), dtype=np.uint16)).dtype,
        np.angle(np.arange(3)).dtype,
        np.angle(np.ones(3, dtype=np.complex64)).dtype,
    )
