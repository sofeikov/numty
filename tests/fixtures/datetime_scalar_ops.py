"""datetime64 and timedelta64 scalars with arrays, operators and ufuncs."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
DT = np.ndarray[tuple[N], np.dtype[np.datetime64]]
TD = np.ndarray[tuple[N], np.dtype[np.timedelta64]]


def ops(d: DT[N], t: TD[N], d0: np.datetime64, t0: np.timedelta64) -> None:
    reveal_type(d - d[0])
    reveal_type(d - d0)
    reveal_type(d0 - d)
    reveal_type(d0 - t)
    reveal_type(t + d0)
    reveal_type(t / t0)
    reveal_type(t // t0)
    reveal_type(t % t0)
    reveal_type(np.subtract(d, d0))
    reveal_type(np.subtract(d, d))
    reveal_type(np.add(t0, d))
    reveal_type(np.floor_divide(t, t0))
    reveal_type(np.maximum(d, d0))
    wrong: TD[N] = d0 - t  # E: datetime64, not timedelta64


if __name__ == "__main__":
    d = np.array(["2024-01-01", "2024-01-03"], dtype="datetime64[D]")
    t = np.array([1, 2], dtype="timedelta64[s]")
    d0 = np.datetime64("2024-01-01")
    t0 = np.timedelta64(1, "s")
    assert (d - d[0]).dtype.kind == "m"
    assert (d - d0).dtype.kind == "m"
    assert (d0 - d).dtype.kind == "m"
    assert (d0 - t).dtype.kind == "M"
    assert (t + d0).dtype.kind == "M"
    assert (t / t0).dtype == np.float64
    assert (t // t0).dtype == np.int64
    assert (t % t0).dtype.kind == "m"
    assert np.subtract(d, d0).dtype.kind == "m"
    assert np.subtract(d, d).dtype.kind == "m"
    assert np.add(t0, d).dtype.kind == "M"
    assert np.floor_divide(t, t0).dtype == np.int64
    assert np.maximum(d, d0).dtype.kind == "M"
    print("ok")
