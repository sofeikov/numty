"""The element type that an operation gives, for the libraries `numty_infer` reads.

Types are numty heads such as ``F32``. ``UNKNOWN_DTYPE`` stands for a type
that is not known, and None for one that ``--default-dtype`` decides.
`tests/test_infer_dtypes.py` compares these rules with the libraries.
"""
from __future__ import annotations

import shaperules as sr

from ._ir import MLX_DTYPE_TO_HEAD, UNKNOWN_DTYPE

_BITS = {
    "F16": 16, "F32": 32, "F64": 64, "I8": 8, "I16": 16, "I32": 32, "I64": 64, "Intp": 64,
    "U8": 8, "U16": 16, "U32": 32, "U64": 64, "Bool": 8,
}
_FLOATS = frozenset({"F16", "F32", "F64", "Floating"})
_UNSIGNED = frozenset({"U8", "U16", "U32", "U64"})
_COMPLEX = frozenset({"C64", "C128"})
_WIDE = frozenset({"F64", "I64", "U64", "Intp", "C128"})
_NARROW = {"F64": "F32", "I64": "I32", "U64": "U32"}

# The names of the element types in shaperules, where bool has no underscore.
_MLX_NAME = {"bool": "bool_"}
_MLX_DTYPE = {head: name.rstrip("_") for name, head in MLX_DTYPE_TO_HEAD.items()}

# Types of a Python number. "number" is one of these, and it is not known which.
# `jnp.sqrt(2.0)`: in JAX it does not widen a float type, as a Python float does not.
JAX_FLOAT = "jax float"
PYTHON_NUMBERS = frozenset({"bool", "int", "float", "complex", "number"})

_TO_FLOAT = frozenset({
    "exp", "exp2", "expm1", "log", "log10", "log1p", "log2", "sqrt", "rsqrt", "cbrt", "sin", "cos", "tan", "sinh",
    "cosh", "tanh", "arcsin", "arccos", "arctan", "arcsinh", "arccosh", "arctanh", "asin", "acos", "atan", "asinh",
    "acosh", "atanh", "deg2rad", "rad2deg", "degrees", "radians", "fabs", "sigmoid", "erf", "erfc", "erfinv",
    "hypot", "arctan2", "atan2", "copysign", "logaddexp", "logsumexp", "float_power",
})
_SAME = frozenset({
    "abs", "absolute", "ceil", "floor", "trunc", "round", "sign", "square", "negative", "neg", "positive", "conj",
    "conjugate", "real", "imag", "nan_to_num", "clip", "clamp",
})
# These also keep the type of a bool array.
_SAME_FOR_BOOL = frozenset({"sort", "copy", "clone", "contiguous", "detach", "flip", "stop_gradient"})
_SUMS = frozenset({"sum", "prod", "nansum", "nanprod", "cumsum", "cumprod", "nancumsum", "nancumprod"})
_AVERAGES = frozenset({
    "mean", "std", "var", "average", "median", "quantile", "percentile", "nanmean", "nanstd", "nanvar", "nanmedian",
    "nanquantile", "nanpercentile",
})


def promote(a: str | None, b: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of ``x + y`` for arrays of types ``a`` and ``b``."""
    if a == b or a is None or b is None:
        return a if b is None or a == b else b
    if UNKNOWN_DTYPE in (a, b):
        return UNKNOWN_DTYPE
    if a in _COMPLEX or b in _COMPLEX:
        if "C128" in (a, b):
            return "C128"
        return UNKNOWN_DTYPE if {"F64", "Floating"} & {a, b} else "C64"
    if a in _FLOATS and b in _FLOATS:
        if "F64" in (a, b):
            return "F64"
        return "Floating" if "Floating" in (a, b) else "F32"
    if a in _FLOATS or b in _FLOATS:
        return _float_and_integer(*((a, b) if a in _FLOATS else (b, a)), library)
    return _integers(a, b, library, x64=x64 or a in _WIDE or b in _WIDE)


def product(name: str, a: str | None, b: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of the product ``name``, such as ``vecdot``, of arrays of types ``a`` and ``b``."""
    head = promote(a, b, library, x64=x64)
    if library != "mlx" or head is None or a not in _MLX_DTYPE or b not in _MLX_DTYPE:
        return head
    # MLX adds up small integers in 32 bits.
    known = sr.library("mlx").product_dtype(name, _MLX_DTYPE[a], _MLX_DTYPE[b])
    return MLX_DTYPE_TO_HEAD.get(_MLX_NAME.get(known.value, known.value), head) if isinstance(known, sr.Known) else head


def with_zero_axes(head: str | None, other: str | None) -> str | None:
    """The type of ``x + t`` in PyTorch for a tensor ``x`` of type ``head`` and a tensor ``t`` with no axes.

    ``t`` changes the type only when it is of a higher kind, as a float is above an integer.
    """
    if head is None or other is None or UNKNOWN_DTYPE in (head, other):
        return head if other is None else other if head is None else UNKNOWN_DTYPE
    return other if _kind(other) > _kind(head) else head


def _kind(head: str) -> int:
    return 3 if head in _COMPLEX else 2 if head in _FLOATS else 0 if head == "Bool" else 1


def filled(kind: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of ``full(shape, s)`` for a number of the given kind."""
    if kind == "bool":
        return "Bool"
    if kind == "int" and library in ("numpy", "jax", "mlx"):
        return "I64" if library == "numpy" or (library == "jax" and x64) else "I32"
    if kind == "float" and library in ("numpy", "jax", "mlx"):
        return "F64" if library == "numpy" or (library == "jax" and x64) else "F32"
    return kind if kind in _BITS and library == "numpy" else UNKNOWN_DTYPE


def _float_and_integer(float_: str, integer: str, library: str) -> str:
    if library == "array-api-strict":
        return UNKNOWN_DTYPE
    if library != "numpy" or float_ == "F64":
        return float_
    # NumPy takes a float type that holds the integers.
    needed = as_float(integer, "numpy") or UNKNOWN_DTYPE
    if "Floating" in (float_, needed):
        return "F64" if needed == "F64" else "Floating"
    return max(float_, needed, key=lambda head: _BITS.get(head, 64))


def _integers(a: str, b: str, library: str, *, x64: bool) -> str:
    if library == "array-api-strict" and "Bool" in (a, b):
        return UNKNOWN_DTYPE
    if a == "Bool" or b == "Bool":
        return b if a == "Bool" else a
    if "Integer" in (a, b) or a not in _BITS or b not in _BITS:
        return "Integer" if library != "torch" else UNKNOWN_DTYPE
    if library == "torch" and (_UNSIGNED - {"U8"}) & {a, b}:
        return UNKNOWN_DTYPE
    bits = max(_BITS[a], _BITS[b])
    if (a in _UNSIGNED) == (b in _UNSIGNED):
        return f"{'U' if a in _UNSIGNED else 'I'}{bits}"
    unsigned, signed = (a, b) if a in _UNSIGNED else (b, a)
    if _BITS[signed] > _BITS[unsigned]:
        return f"I{_BITS[signed]}"
    if unsigned == "U64":
        return {"numpy": "F64", "jax": "F64", "mlx": "F32"}.get(library, UNKNOWN_DTYPE)
    head = f"I{2 * _BITS[unsigned]}"
    return "I32" if library == "jax" and not x64 and head == "I64" else head


def as_float(head: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of ``exp(x)`` for an array of type ``head``."""
    if head is None or head in _FLOATS or head in _COMPLEX or head == UNKNOWN_DTYPE:
        return head
    if library in ("torch", "mlx"):
        return "F32"
    if library == "jax":
        if head == "Integer":
            return "Floating" if x64 else "F32"
        return "F64" if head in _WIDE else "F32"
    if library != "numpy":
        return UNKNOWN_DTYPE
    if head == "Integer":
        return "Floating"
    return {8: "F16", 16: "F32"}.get(_BITS[head], "F64")


def divided(a: str | None, b: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of ``x / y`` for arrays of types ``a`` and ``b``."""
    head = promote(a, b, library, x64=x64)
    if library == "numpy" and head is not None and (head in _BITS or head == "Integer") and head not in _FLOATS:
        return "F64"
    return as_float(head, library, x64=x64)


def with_number(
    head: str | None, number: str, library: str, *, x64: bool = False, divide: bool = False
) -> str | None:
    """The type of ``x + s``, or of ``x / s``, for an array of type ``head`` and a number.

    ``number`` is one of ``PYTHON_NUMBERS``, or the head of a NumPy number such as ``np.sqrt(2)``.
    """
    if head is None or head == UNKNOWN_DTYPE:
        return head
    if "|" in number:
        found = {with_number(head, part, library, x64=x64, divide=divide) for part in number.split("|")}
        return found.pop() if len(found) == 1 else UNKNOWN_DTYPE
    if number == JAX_FLOAT:
        if library != "jax":
            return UNKNOWN_DTYPE
        number = "float"
    if number == "F64" and library in ("torch", "mlx"):
        number = "float"  # `np.float64` is a subclass of `float`
    if number not in PYTHON_NUMBERS:
        if library not in ("numpy", "jax"):
            return UNKNOWN_DTYPE
        if library == "jax" and not x64 and head not in _WIDE:
            number = _NARROW.get(number, number)
        return (divided if divide else promote)(head, number, library, x64=x64)
    if head in _COMPLEX:
        return head
    if number == "complex":
        if library not in ("torch", "mlx") or head == "Floating":
            return UNKNOWN_DTYPE
        return "C128" if head == "F64" else "C64"
    if head in _FLOATS:
        return UNKNOWN_DTYPE if library == "array-api-strict" and number == "bool" else head
    if library == "array-api-strict":
        return head if number == "int" and head != "Bool" and not divide else UNKNOWN_DTYPE
    wide = library == "numpy" or (library == "jax" and (x64 or head in _WIDE))
    if number == "float":
        return "F64" if wide else "F32"
    if number == "number":
        if not divide or (library == "jax" and wide):
            return UNKNOWN_DTYPE
        return "F64" if wide else "F32"
    if head == "Bool" and number == "int":
        head = "I64" if wide or library == "torch" else "I32"
    return divided(head, head, library, x64=x64) if divide else head


def elementwise(name: str, head: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of the function ``name`` of an array of type ``head``."""
    if head is None or head in _FLOATS or head in _COMPLEX or head == UNKNOWN_DTYPE or name in _SAME_FOR_BOOL:
        return head
    if name == "reciprocal":
        name = "square" if library == "numpy" else "exp"
    if name == "rint":
        if library == "jax" and (x64 or head in _WIDE):
            return "F64"
        name = "exp"
    if name in _TO_FLOAT:
        return as_float(head, library, x64=x64)
    return head if name in _SAME and head != "Bool" else UNKNOWN_DTYPE


def elementwise_of_two(
    name: str, a: str | None, b: str | None, library: str, *, x64: bool = False
) -> str | None:
    """The type of the function ``name`` of arrays of types ``a`` and ``b``."""
    if name in ("div", "divide", "true_divide"):
        return divided(a, b, library, x64=x64)
    head = promote(a, b, library, x64=x64)
    if name == "float_power" and library in ("numpy", "torch"):
        return head if head in (None, UNKNOWN_DTYPE) else "F64"
    if name in _TO_FLOAT and library == "numpy":
        return promote(as_float(a, library), as_float(b, library), library)
    if name in _TO_FLOAT:
        return as_float(head, library, x64=x64)
    keeps_bool = ("add", "multiply", "mul", "maximum", "minimum", "fmax", "fmin", "bitwise_and", "bitwise_or",
                  "bitwise_xor")
    return UNKNOWN_DTYPE if head == "Bool" and name not in keeps_bool else head


def reduced(name: str, head: str | None, library: str, *, x64: bool = False) -> str | None:
    """The type of the reduction or cumulative function ``name`` of an array of type ``head``."""
    if name in ("any", "all"):
        return "U8" if library == "torch" and head == "U8" else "Bool"
    if name == "count_nonzero":
        return {"numpy": "Intp", "torch": "I64", "jax": "I64" if x64 else "I32"}.get(library, UNKNOWN_DTYPE)
    if head is None or head in _FLOATS or head in _COMPLEX or head == UNKNOWN_DTYPE:
        return head
    if name == "logsumexp":
        return as_float(head, library, x64=x64)
    if name in _AVERAGES:
        if library == "numpy":
            return "F64"
        return UNKNOWN_DTYPE if library == "torch" else as_float(head, library, x64=x64)
    if name not in _SUMS:
        return head
    if library == "torch":
        return "I64"
    if library == "array-api-strict":
        if head == "Bool":
            return UNKNOWN_DTYPE
        return head if head in ("I64", "U64") else "Integer"  # the library's default integer
    if name.removeprefix("nan").startswith("cum") and library != "numpy":
        return head if head != "Bool" else UNKNOWN_DTYPE
    if head == "Integer":
        return head
    kind = "U" if head in _UNSIGNED else "I"
    if library == "numpy" or head in _WIDE or (library == "jax" and x64):
        return f"{kind}64"
    return f"{kind}32"
