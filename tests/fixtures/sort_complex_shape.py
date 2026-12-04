"""np.sort_complex keeps the shape and gives complex64 or complex128 by the input's dtype."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I8, I64, U16, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def ordered(
    x: F64[N, K],
    w: F32[N],
    i8: I8[N],
    u: U16[N, K],
    j: I64[N],
    b: Bool[N],
    c: np.ndarray[tuple[N], np.dtype[np.complex64]],
) -> np.ndarray[tuple[N, K], np.dtype[np.complex128]]:
    reveal_type(np.sort_complex(x))
    reveal_type(np.sort_complex(w))
    reveal_type(np.sort_complex(i8))
    reveal_type(np.sort_complex(u))
    reveal_type(np.sort_complex(j))
    reveal_type(np.sort_complex(b))
    reveal_type(np.sort_complex(c))
    reveal_type(np.sort_complex(np.ones((2, 3), np.float32)))
    return np.sort_complex(x)


if __name__ == "__main__":
    a = np.ones((2, 3), np.int16)
    print(np.sort_complex(a).shape, np.sort_complex(a).dtype, np.sort_complex(np.ones(3, np.float32)).dtype)
