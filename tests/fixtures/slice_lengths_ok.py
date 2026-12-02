"""Slices with literal bounds over an axis that is a name: lengths from shaperules."""
import numpy as np
from numty import F64, N


def cut(x: F64[N], y: F64["N+2"]) -> None:
    reveal_type(x[::2])  # line 7: (N+1)//2, for every N
    reveal_type(x[::3])  # (N+2)//3
    reveal_type(x[::-1])  # line 9: N
    reveal_type(x[::-2])  # (N+1)//2
    reveal_type(y[1:])  # line 11: N+1
    reveal_type(y[1:-1])  # N
    reveal_type(y[-2:])  # line 13: 2, since the axis has at least 2
    reveal_type(y[::2])  # (N+1)//2+1
    reveal_type(x[1:-1])  # line 15: N-2, the reading a person means
    reveal_type(x[:3])  # an unknown: 3 only when N is at least 3
    reveal_type(x[-2:])  # line 17: an unknown: 2 only when N is at least 2


if __name__ == "__main__":
    # The lengths numpy gives, for several N, as the formulas above say.
    for n in (0, 1, 2, 5, 8):
        x, y = np.zeros(n), np.zeros(n + 2)
        assert x[::2].shape == ((n + 1) // 2,) and x[::3].shape == ((n + 2) // 3,)
        assert x[::-1].shape == (n,) and x[::-2].shape == ((n + 1) // 2,)
        assert y[1:].shape == (n + 1,) and y[1:-1].shape == (n,)
        assert y[-2:].shape == (2,) and y[::2].shape == ((n + 1) // 2 + 1,)
    print("lengths hold")
