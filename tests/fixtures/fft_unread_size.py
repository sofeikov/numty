"""An fft whose resize the hook cannot read loses the stubs' shape; one with no resize keeps it."""

from typing import TypeVar

import numpy as np

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
Z = np.ndarray[tuple[N, K], np.dtype[np.complex128]]
R = np.ndarray[tuple[N, K], np.dtype[np.float64]]


def unread(z: Z[N, K], x: R[N, K], k: int, ax: int, sk: tuple[int, int]) -> None:
    reveal_type(np.fft.fft(z, n=k))
    reveal_type(np.fft.ifft(z, k))
    reveal_type(np.fft.fft(z, n=4, axis=ax))
    reveal_type(np.fft.rfft(x, axis=ax))
    reveal_type(np.fft.fftn(z, s=(k, 3)))
    reveal_type(np.fft.ifftn(z, s=sk))
    reveal_type(np.fft.fftn(z, s=(4,), axes=(ax,)))
    reveal_type(np.fft.fft2(z, s=(k, 3)))
    reveal_type(np.fft.rfftn(x, axes=(ax,)))
    reveal_type(np.fft.rfft2(x, axes=(ax, 0)))
    reveal_type(np.fft.fftn(z, s=(4, 5), axes=(0, 0)))


def kept(z: Z[N, K], ax: int) -> None:
    reveal_type(np.fft.fft(z, axis=ax))
    reveal_type(np.fft.fftn(z, axes=(ax,)))
    reveal_type(np.fft.ifft2(z, axes=(ax, 0)))


if __name__ == "__main__":
    z = np.ones((3, 5), complex)
    print(np.fft.fft(z, n=7).shape, np.fft.fftn(z, s=(7, 3)).shape, np.fft.fft(z, axis=0).shape)
    print(np.fft.rfft(np.ones((3, 5)), axis=0).shape, np.fft.fftn(z, s=(4, 5), axes=(0, 0)).shape)
