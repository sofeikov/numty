"""What a ufunc returns is read from numpy's own tables (shaperules)."""
import numpy as np
from typing import Literal

from numty import F32, F64, I8, I16, I64, U8, Bool

C128 = np.ndarray[tuple[Literal[3]], np.dtype[np.complex128]]


def show(a: I8[3], b: U8[3], f: F32[3], d: F64[3], c: C128, m: Bool[3], h: I16[3], q: I64[3]) -> None:
    reveal_type(np.arcsinh(a))  # line 7: float16
    reveal_type(np.deg2rad(h))  # float32
    reveal_type(np.fabs(q))  # float64
    reveal_type(np.spacing(f))  # line 10: float32
    reveal_type(np.bitwise_count(q))  # uint8
    reveal_type(np.bitwise_and(a, h))  # int16
    reveal_type(np.gcd(a, b))  # line 13: int16
    reveal_type(np.left_shift(m, m))  # int8
    reveal_type(np.copysign(a, b))  # float16
    reveal_type(np.float_power(a, f))  # line 16: float64
    reveal_type(np.heaviside(a, f))  # float32
    reveal_type(np.mod(a, f))  # float32
    reveal_type(np.sqrt(True))  # line 19: float16
    reveal_type(np.absolute(np.complex128(1j)))  # float64
    reveal_type(np.square(m))  # int8
    reveal_type(np.absolute(c))  # line 22: float64
    reveal_type(np.hypot(a, b))  # float16
    reveal_type(np.power(m, m))  # int8
    reveal_type(np.less(a, d))  # line 25: bool
    reveal_type(np.isnan(c))  # bool


if __name__ == "__main__":
    i8, u8, f32, f64 = np.zeros(3, np.int8), np.ones(3, np.uint8), np.ones(3, np.float32), np.ones(3)
    c128, mask, i16, i64 = np.ones(3, np.complex128), np.ones(3, np.bool), np.ones(3, np.int16), np.ones(3, np.int64)
    for value in (
        np.arcsinh(i8), np.deg2rad(i16), np.fabs(i64), np.spacing(f32), np.bitwise_count(i64),
        np.bitwise_and(i8, i16), np.gcd(i8, u8), np.left_shift(mask, mask), np.copysign(i8, u8),
        np.float_power(i8, f32), np.heaviside(i8, f32), np.mod(i8, f32), np.sqrt(True),
        np.absolute(np.complex128(1j)), np.square(mask), np.absolute(c128), np.hypot(i8, u8),
        np.power(mask, mask), np.less(i8, f64), np.isnan(c128),
    ):
        print(value.dtype)
