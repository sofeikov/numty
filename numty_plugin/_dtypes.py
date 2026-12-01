"""Dtype promotion, and the names numpy's stubs give the element types.

What NumPy promotes two element types to is `shaperules.dtypes`: the same
rules, with no mypy in them, that other clients use, each checked against
NumPy itself. This module speaks the plugin's language on top of them:
mypy fullnames (`numpy.float64`, `builtins.int`) in and out. The tables
further down are about numpy's stubs (bit-width tags, generic scalar
classes) and about which ufuncs the plugin groups together; those are
numty's own.

No mypy import, no package imports.
"""
from __future__ import annotations

from shaperules import dtypes as _rules

_NUMPY = "numpy."

_DTYPE_INFO: dict[str, tuple[str, int]] = {_NUMPY + name: info for name, info in _rules.DTYPE_INFO.items()}


_NAME_OF_KIND_SIZE = {v: k for k, v in _DTYPE_INFO.items()}


# Generic scalar classes whose width is a bit-width tag argument
# (floating[_32Bit] is float32), by the kind they stand for.
_GENERIC_KIND = {
    "numpy.floating": "f",
    "numpy.complexfloating": "c",
    "numpy.signedinteger": "i",
    "numpy.unsignedinteger": "u",
}


def _nbit_tag_bits(fullname: str) -> int | None:
    """Bits of a bit-width tag class (numpy._typing._nbit_base._32Bit -> 32)."""
    tail = fullname.rsplit(".", 1)[-1]
    digits = tail[1:-3]
    if not (tail.startswith("_") and tail.endswith("Bit") and digits.isdecimal()):
        return None
    return int(digits)


def _kind_bits_name(kind: str, bits: int) -> str | None:
    """Canonical dtype fullname for a kind and a width in bits, else None.

    The width counts the whole item: ("c", 64) is complex64.
    """
    name = _rules.kind_bits_name(kind, bits)
    return None if name is None else _NUMPY + name


_DATETIME_FULLNAMES = frozenset({"numpy.datetime64", "numpy.timedelta64"})


def _datetime_string_kind(value: str) -> str | None:
    """'M'/'m' for datetime64/timedelta64 strings with any unit, else None."""
    text = value.strip()
    if text in ("datetime64", "timedelta64"):
        return "M" if text == "datetime64" else "m"
    for base, kind in (("datetime64", "M"), ("timedelta64", "m")):
        if text.startswith(base + "[") and text.endswith("]"):
            return kind
    return None


# The Python number behind each builtins fullname: shaperules writes a
# Python operand as its type.
_WEAK_TYPES: dict[str, type] = {
    "builtins.bool": bool,
    "builtins.int": int,
    "builtins.float": float,
    "builtins.complex": complex,
}


_WEAK_SCALARS = frozenset(_WEAK_TYPES)


def _rule_name(fullname: str) -> str | None:
    """The shaperules name of a numpy dtype fullname, else None."""
    if fullname in _DTYPE_INFO:
        return fullname[len(_NUMPY):]
    return None


def _promote_strong(a: str, b: str) -> str | None:
    """numpy.result_type for two array dtypes, else None to bail."""
    if a == b:
        return a
    name_a, name_b = _rule_name(a), _rule_name(b)
    if name_a is None or name_b is None:
        return None
    promoted = _rules.promote(name_a, name_b)
    return None if promoted is None else _NUMPY + promoted


def _promote_many(names: list[str]) -> str | None:
    """numpy.result_type for several array dtypes at once, else None to bail.

    Not a fold of `_promote_strong` over the list: numpy promotes all the
    operands together, and for some mixes the fold is wider than numpy's
    answer. `int8` with `uint8` is `int16`, and `int16` with `float16` is
    `float32`, but `np.stack` of the three is `float16`.
    """
    if not names:
        return None
    if all(name == names[0] for name in names):
        return names[0]
    rule_names = [_rule_name(name) for name in names]
    if any(name is None for name in rule_names):
        return None
    promoted = _rules.promote_all([name for name in rule_names if name is not None])
    return None if promoted is None else _NUMPY + promoted


def _promote_weak(scalar: str, strong: str) -> str | None:
    """numpy.result_type for a Python scalar and an array dtype."""
    name = _rule_name(strong)
    number = _WEAK_TYPES.get(scalar)
    if name is None or number is None:
        return None
    promoted = _rules.promote_weak(number, name)
    return None if promoted is None else _NUMPY + promoted


_DTYPE_BASE = {
    "numpy.float16": "numpy.floating",
    "numpy.float32": "numpy.floating",
    "numpy.complex64": "numpy.complexfloating",
    "numpy.int8": "numpy.signedinteger",
    "numpy.int16": "numpy.signedinteger",
    "numpy.int32": "numpy.signedinteger",
    "numpy.int64": "numpy.signedinteger",
    "numpy.uint8": "numpy.unsignedinteger",
    "numpy.uint16": "numpy.unsignedinteger",
    "numpy.uint32": "numpy.unsignedinteger",
    "numpy.uint64": "numpy.unsignedinteger",
}


_NBIT_TAG_BY_BYTES = {
    1: "_8Bit",
    2: "_16Bit",
    4: "_32Bit",
    8: "_64Bit",
    16: "_128Bit",
}


_NBIT_MODULES = ("numpy._typing._nbit_base", "numpy._typing._nbit")


_UFUNC_KEEP = frozenset(
    {
        "square",
        "reciprocal",
        "floor",
        "ceil",
        "trunc",
        "sign",
        "conjugate",
        "conj",
        "positive",
        "negative",
        "invert",
        "bitwise_not",
    }
)


_UFUNC_ABS = frozenset({"absolute", "abs"})
# Ufuncs with no complex loop (numpy raises TypeError for complex input).


_UFUNC_NO_COMPLEX = frozenset(
    {
        "cbrt", "floor", "ceil", "trunc", "fabs", "arctan2", "hypot", "fmod",
        "copysign", "floor_divide", "remainder", "mod", "logaddexp",
        "logaddexp2", "signbit", "deg2rad", "rad2deg", "degrees", "radians",
        "nextafter", "spacing", "heaviside",
    }
)


_UFUNC_FLOAT = frozenset(
    {
        "sqrt",
        "cbrt",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "rint",
        "sinc",
    }
)


_UFUNC_REAL = frozenset({"real", "imag"})


_UFUNC_BOOL = frozenset(
    {
        "isfinite",
        "isinf",
        "isnan",
        "isneginf",
        "isposinf",
        "signbit",
        "logical_not",
    }
)


_WEAK_DEFAULT = {fullname: _NUMPY + _rules.WEAK_DEFAULT[number] for fullname, number in _WEAK_TYPES.items()}


_UFUNC_BINARY_PROMOTE = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "power",
        "floor_divide",
        "remainder",
        "fmod",
        "minimum",
        "maximum",
        "fmin",
        "fmax",
    }
)


_UFUNC_BINARY_FLOAT = frozenset({"hypot", "arctan2", "logaddexp", "logaddexp2"})


_UFUNC_BINARY_BOOL = frozenset(
    {
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
    }
)
