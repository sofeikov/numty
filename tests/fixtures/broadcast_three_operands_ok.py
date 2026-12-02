"""Three operands: a literal size met on the way is not forgotten."""
import numpy as np
from numty import F32, F64, Bool, M, N


def pick(c: Bool[M, 2], x: F64["N+1"], y: F32["N+1"]) -> None:
    reveal_type(np.where(c, x, y))  # line 7: (M, ?U), not (M, N+1): numpy gives (M, 2)
    reveal_type(np.where(c, 0.0, y))  # line 8: two operands, as before
    reveal_type(x + y)  # line 9: the name against itself is the name


if __name__ == "__main__":
    # N is 1 or 0 when the call is valid, and the last axis is 2 both times.
    for n in (1, 0):
        c, x, y = np.ones((5, 2), np.bool), np.ones(n + 1), np.ones(n + 1, np.float32)
        print(np.where(c, x, y).shape)
