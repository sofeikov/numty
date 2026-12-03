"""np.linspace: `retstep=True` returns (samples, step); a complex endpoint gives complex128."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        return x

N = TypeVar("N", bound=int)


def steps(x: F64[N]) -> None:
    samples, step = np.linspace(0, 1, 4, retstep=True)
    reveal_type(samples)
    reveal_type(step)
    reveal_type(np.linspace(0, 1, len(x), retstep=True))
    reveal_type(np.linspace(0, 1, 4, retstep=True, dtype=np.float32))
    reveal_type(np.linspace(0, 1, 4, retstep=False))


def endpoints(z: complex, c: np.complex128) -> None:
    reveal_type(np.linspace(0, 1j, 4))
    reveal_type(np.linspace(1 + 2j, 3, 4))
    reveal_type(np.linspace(0, c, 4))
    reveal_type(np.linspace(0, 1j, 4, retstep=True))
    reveal_type(np.linspace(0.0, 1, 4))
    # A `complex` variable may hold a float: the dtype is not claimed.
    reveal_type(np.linspace(0, z, 4))


if __name__ == "__main__":
    s, st = np.linspace(0, 1, 4, retstep=True)
    print(s.shape, type(st).__name__)
    print(np.linspace(0, 1j, 4).dtype, np.linspace(1 + 2j, 3, 4).dtype, np.linspace(0, np.complex128(1), 4).dtype)
    print(np.linspace(0, 1j, 4, retstep=True)[0].dtype, np.linspace(0, complex(1.0), 4).dtype)
