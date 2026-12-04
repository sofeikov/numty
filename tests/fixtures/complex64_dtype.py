"""dtype=np.complex64 is read like dtype=np.float32: the builder keeps its shape."""
import numpy as np
from typing_extensions import reveal_type

from numty import F32


def spectra(x: F32[3]) -> None:
    reveal_type(np.ones(3, dtype=np.complex64))
    reveal_type(np.zeros((3, 2), np.complex64))
    reveal_type(np.empty(4, dtype=np.complex64))
    reveal_type(np.asarray(x, dtype=np.complex64))
    reveal_type(x * np.complex64(1j))
    reveal_type(np.angle(np.ones(3, dtype=np.complex64)))


if __name__ == "__main__":
    x = np.ones(3, dtype=np.float32)
    print(
        np.ones(3, dtype=np.complex64).shape,
        np.zeros((3, 2), np.complex64).shape,
        np.empty(4, dtype=np.complex64).shape,
        np.asarray(x, dtype=np.complex64).dtype,
        (x * np.complex64(1j)).dtype,
        np.angle(np.ones(3, dtype=np.complex64)).dtype,
    )
