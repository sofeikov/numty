"""Joined items whose sizes never agree, where neither is the first item's."""
import numpy as np
from numty import F64, N


def join(a: F64[N, 2], b: F64[3, 2], c: F64[4, 2]) -> None:
    np.concatenate([a, b, c], axis=1)  # line 7: 3 and 4 on axis 0, whatever N is
    np.stack([a, b, c])  # line 8
    np.hstack([a, b, c])  # line 9
    reveal_type(np.concatenate([a, b], axis=1))  # line 10: N against 3 is not an error


if __name__ == "__main__":
    # The same calls by name, so that mypy reads them once, above.
    for n in (3, 4, 5):
        items = [np.ones((n, 2)), np.ones((3, 2)), np.ones((4, 2))]
        for name, keywords in (("concatenate", {"axis": 1}), ("stack", {}), ("hstack", {})):
            try:
                getattr(np, name)(items, **keywords)
            except ValueError:
                print("ValueError")
            else:
                print("no error")
