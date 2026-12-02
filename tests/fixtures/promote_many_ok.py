"""Three or more arrays promote together, as numpy does it, not pair by pair."""
import numpy as np
from numty import F16, I8, I64, U8, U64


def show(a: I8[3], b: U8[3], c: F16[3], d: I64[3], e: U64[3]) -> None:
    reveal_type(np.stack([a, b, c]))  # line 7: float16, where a fold gives float32
    reveal_type(np.stack([c, a, b]))  # float16, whatever the order
    reveal_type(np.concatenate([a, b, c]))  # float16
    reveal_type(np.stack([a, b]))  # line 10: int16
    reveal_type(np.stack([d, e, c]))  # float64
    reveal_type(np.clip(a, b, c))  # line 12: float16, a ufunc of three arrays


if __name__ == "__main__":
    i8, u8, f16 = np.zeros(3, np.int8), np.zeros(3, np.uint8), np.zeros(3, np.float16)
    i64, u64 = np.zeros(3, np.int64), np.zeros(3, np.uint64)
    print(np.stack([i8, u8, f16]).dtype)
    print(np.stack([f16, i8, u8]).dtype)
    print(np.concatenate([i8, u8, f16]).dtype)
    print(np.stack([i8, u8]).dtype)
    print(np.stack([i64, u64, f16]).dtype)
    print(np.clip(i8, u8, f16).dtype)
