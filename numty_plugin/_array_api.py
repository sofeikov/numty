"""_array_api.py — code written against the Array API standard, through the solvers written for NumPy.

A function that takes its namespace as an argument (`def f(xp: Namespace,
x: F64["n k"])`) runs on every library that follows the standard, so it
may use only what the standard has. `numty.array_api` gives `xp` and its
arrays types with the standard's names and signatures; mypy itself
reports a function or an argument they do not have (`xp.dot`,
`zeros_like(x, shape=...)`).

The calls themselves are solved by the hook of the NumPy function of the
same meaning, run in strict mode (`_library`): the rules and the element
types are `shaperules.library("array-api-strict")`'s. Three things are
done here:

- the names: `xp.concat` is NumPy's `concatenate` and `xp.pow` its
  `power`, and the standard's positional-only arguments get the names
  the NumPy solvers look for (`_FUNCTIONS`);
- the element types: `int64 + float32`, `mean` of integers and `sum` of
  bools run on NumPy and are refused by the standard. Each is asked of
  the rules before the solver runs. For the functions shaperules has no
  element-type rule for, `_TAKES` holds what array-api-strict takes, and
  tests/test_array_api.py checks it against array-api-strict;
- the answers the standard leaves to the library: with no `dtype=`, a
  float array is float64 on NumPy and float32 on torch, and positions
  are int64 or int32. The type leaves those open (`_opened`).

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from functools import partial
from itertools import product
from typing import Any, NamedTuple, cast

from mypy.nodes import (
    Expression, Import, ImportAll, ImportBase, ImportFrom, IntExpr, ListExpr, MemberExpr, TupleExpr,
    UnaryExpr,
)
from mypy.plugin import AnalyzeTypeContext, AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, UnionType, UnpackType, get_proper_type,
)

from shaperules import Refused

from ._broadcast import _ufunc_types
from ._dtypes import _NUMPY, _WEAK_TYPES
from ._errors import NUMTY_ANNOTATION, NUMTY_AXIS, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._indexing import _index_pairs
from ._jax import ARRAY_API, ARRAY_API_BUILTINS, ARRAY_API_MODULE, JAX_ATTRIBUTES, as_jax, flavored_hook
from ._library import LIB, NAMESPACE_FULLNAME, NDARRAY_FULLNAME, STRICT_ARRAY_FULLNAME, canonical
from ._linalg import _dtype_family
from ._matmul import _product_solution, _solve_vec_gufunc
from ._memo import expression_type
from ._reshape import (
    _dtype_fullname, _fold_flag, _formal_pair, _is_none_type, _known_rank_parts, _parse_axis_arg,
)
from ._returns import _return_any_for_dynamic
from ._types import DTYPE_FULLNAME, _dims_str, _ndarray_type, _parts_or_unpack, _union_members

# A method is named after the class of the receiver, an attribute after
# the class that declares it.
ARRAY_API_PREFIXES = (ARRAY_API_MODULE + ".", "numty._array_api.")
_ARRAY_METHOD = STRICT_ARRAY_FULLNAME + "."
_NAMESPACES = {
    NAMESPACE_FULLNAME + ".": "", "numty._array_api.LinalgAPI.": "linalg.", "numty._array_api.FftAPI.": "fft.",
}
ARRAY_API_NAMESPACES = tuple(_NAMESPACES)

# The heads of numty.array_api, by the numpy scalar that names their dtype.
ARRAY_API_HEAD_DTYPES = {
    "numty.array_api.F64": "numpy.float64",
    "numty.array_api.F32": "numpy.float32",
    "numty.array_api.I64": "numpy.int64",
    "numty.array_api.I32": "numpy.int32",
    "numty.array_api.I16": "numpy.int16",
    "numty.array_api.I8": "numpy.int8",
    "numty.array_api.U8": "numpy.uint8",
    "numty.array_api.U16": "numpy.uint16",
    "numty.array_api.U32": "numpy.uint32",
    "numty.array_api.U64": "numpy.uint64",
    "numty.array_api.Bool": "numpy.bool",
    "numty.array_api.C64": "numpy.complex64",
    "numty.array_api.C128": "numpy.complex128",
    "numty.array_api.Floating": "numpy.floating",
    "numty.array_api.Integer": "numpy.integer",
}

# The standard's element types, and the kinds a set of them is told by.
STRICT_DTYPES = (
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32", "float64",
    "complex64", "complex128",
)
_KIND_WORDS = {
    "biufc": "arrays of any type", "iufc": "numeric arrays", "iuf": "real numeric arrays",
    "fc": "floating-point arrays", "f": "real floating-point arrays", "c": "complex arrays",
    "iu": "integer arrays", "biu": "integer or boolean arrays", "b": "boolean arrays",
}
_FAMILY_NAMES = {
    "b": "bool", "i": "a signed integer type", "u": "an unsigned integer type", "f": "a floating-point type",
    "c": "a complex type",
}


def _kind(name: str) -> str:
    """b/i/u/f/c of an element type of the standard by its name."""
    return name[0]


class _Twin(NamedTuple):
    """The NumPy function that means what a function of the standard does.

    Attributes:
        numpy: Its public NumPy name, without the `numpy.`.
        formals: NumPy's names for the standard's positional-only
            arguments, in order.
        renames: NumPy's names for the other arguments, where they differ.
    """

    numpy: str
    formals: tuple[str, ...]
    renames: dict[str, str] = {}


def _twins(names: str, formals: tuple[str, ...], prefix: str = "") -> dict[str, _Twin]:
    return {prefix + name: _Twin(prefix + name, formals) for name in names.split()}


# The functions solved by the hook of a NumPy function that is no ufunc.
_FUNCTIONS: dict[str, _Twin] = {
    # Creation.
    **_twins("asarray", ("a",)),
    **_twins("empty ones zeros full", ()),
    "empty_like": _Twin("empty_like", ("prototype",)),
    **_twins("ones_like zeros_like full_like", ("a",)),
    "eye": _Twin("eye", ("N", "M")),
    "linspace": _Twin("linspace", ("start", "stop")),
    "meshgrid": _Twin("meshgrid", ()),
    **_twins("tril triu", ("m",)),
    # Shape manipulation.
    **_twins("broadcast_arrays broadcast_shapes", ()),
    "broadcast_to": _Twin("broadcast_to", ("array",)),
    "concat": _Twin("concatenate", ("arrays",)),
    "stack": _Twin("stack", ("arrays",)),
    **_twins("unstack matrix_transpose", ("x",)),
    **_twins("expand_dims reshape roll squeeze", ("a",)),
    "flip": _Twin("flip", ("m",)),
    "moveaxis": _Twin("moveaxis", ("a", "source", "destination")),
    "permute_dims": _Twin("transpose", ("a",)),
    "repeat": _Twin("repeat", ("a", "repeats")),
    "tile": _Twin("tile", ("A", "reps")),
    # Products.
    "tensordot": _Twin("tensordot", ("a", "b")),
    # Reductions and running totals.
    **_twins("sum prod mean std var max min all any argmax argmin count_nonzero argsort sort diff", ("a",)),
    **_twins("cumulative_sum cumulative_prod", ("x",)),
    # Elementwise functions that are not ufuncs.
    "where": _Twin("where", ("condition", "x", "y")),
    "clip": _Twin("clip", ("a",), {"min": "a_min", "max": "a_max"}),
    "round": _Twin("round", ("a",)),
    **_twins("real imag", ("val",)),
    # Indexing, searching and sets.
    "take": _Twin("take", ("a", "indices")),
    "take_along_axis": _Twin("take_along_axis", ("arr", "indices")),
    "nonzero": _Twin("nonzero", ("a",)),
    "searchsorted": _Twin("searchsorted", ("a", "v")),
    "isin": _Twin("isin", ("element", "test_elements")),
    "unique_values": _Twin("unique_values", ("x",)),
    # The linear algebra extension.
    **_twins("cholesky det eig eigh eigvals eigvalsh inv pinv qr slogdet svd", ("a",), "linalg."),
    **_twins("diagonal matrix_norm svdvals trace vector_norm", ("x",), "linalg."),
    **_twins("cross outer", ("x1", "x2"), "linalg."),
    **_twins("matrix_power", ("a", "n"), "linalg."),
    **_twins("matrix_rank", ("A",), "linalg."),
    **_twins("solve", ("a", "b"), "linalg."),
    "linalg.matrix_transpose": _Twin("matrix_transpose", ("x",)),
    "linalg.tensordot": _Twin("tensordot", ("a", "b")),
    # The Fourier transform extension.
    **_twins("fft ifft rfft irfft hfft ihfft fftn ifftn rfftn irfftn", ("a",), "fft."),
    **_twins("fftfreq rfftfreq", ("n",), "fft."),
    **_twins("fftshift ifftshift", ("x",), "fft."),
}
# `xp.arange(stop)`: NumPy's solver tells one bound from two by the names.
_FUNCTIONS["arange"] = _Twin("arange", ())

# The functions that are a NumPy ufunc, by its name where it is another.
_UFUNC_RENAMES = {
    "abs": "absolute", "acos": "arccos", "acosh": "arccosh", "asin": "arcsin", "asinh": "arcsinh", "atan": "arctan",
    "atan2": "arctan2", "atanh": "arctanh", "bitwise_invert": "invert", "bitwise_left_shift": "left_shift",
    "bitwise_right_shift": "right_shift", "conj": "conjugate", "divide": "true_divide", "pow": "power",
    "linalg.matmul": "matmul",
}
_UFUNCS = frozenset({
    *_UFUNC_RENAMES, "ceil", "cos", "cosh", "exp", "expm1", "floor", "isfinite", "isinf", "isnan", "log", "log10",
    "log1p", "log2", "logical_not", "negative", "positive", "reciprocal", "sign", "signbit", "sin", "sinh", "sqrt",
    "square", "tan", "tanh", "trunc", "add", "bitwise_and", "bitwise_or", "bitwise_xor", "copysign", "equal",
    "floor_divide", "greater", "greater_equal", "hypot", "less", "less_equal", "logaddexp", "logical_and",
    "logical_or", "logical_xor", "maximum", "minimum", "multiply", "nextafter", "not_equal", "remainder", "subtract",
    "matmul",
})

# The functions with a rule of shaperules for the element types they
# reduce, by NumPy's name.
_REDUCTIONS = {
    "sum": "sum", "prod": "prod", "mean": "mean", "std": "std", "var": "var", "max": "max", "min": "min",
    "argmax": "argmax", "argmin": "argmin", "cumulative_sum": "cumsum", "cumulative_prod": "cumprod",
    "linalg.trace": "sum",
}
# The products: any two numeric arrays, whatever their types.
_PRODUCTS = {
    "matmul": "matmul", "linalg.matmul": "matmul", "tensordot": "tensordot", "linalg.tensordot": "tensordot",
    "vecdot": "vecdot", "linalg.vecdot": "vecdot", "linalg.outer": "outer", "linalg.cross": "outer",
}
# What array-api-strict takes where shaperules has no rule: the kinds of
# each positional argument, in order.
_TAKES: dict[str, tuple[str, ...]] = {
    **{name: ("iuf",) for name in ("sort", "argsort")},
    **{name: ("iufc",) for name in ("real", "round", "diff")},
    "imag": ("c",),
    "clip": ("iuf",),
    "searchsorted": ("iuf", "iuf"),
    "isin": ("iu", "iu"),
    "take": ("biufc", "iu"),
    "repeat": ("biufc", "iu"),
    "take_along_axis": ("biufc", "iu"),
    "where": ("b",),
    **{"linalg." + name: ("fc", "fc") for name in (
        "cholesky", "det", "eig", "eigh", "eigvals", "eigvalsh", "inv", "matrix_norm", "matrix_power", "pinv", "qr",
        "slogdet", "solve", "svd", "svdvals", "vector_norm",
    )},
    **{"fft." + name: ("c",) for name in ("fft", "ifft", "irfft", "hfft", "fftn", "ifftn", "irfftn")},
    **{"fft." + name: ("f",) for name in ("rfft", "ihfft", "rfftn")},
    **{"fft." + name: ("fc",) for name in ("fftshift", "ifftshift")},
}
# The axes an array must have at least, where NumPy's function takes fewer.
_NEEDS_AXES = {"nonzero": 1, "sort": 1, "cumulative_prod": 1, "tril": 2, "triu": 2, "linalg.matrix_rank": 2}
# The functions whose result has the common type of these arguments.
_PROMOTES = {"where": (1, 2), "isin": (0, 1), "linalg.solve": (0, 1)}

# Without `dtype=`, the element type is the library's default float or integer.
_CREATION = frozenset({
    "asarray", "arange", "empty", "ones", "zeros", "full", "eye", "linspace", "fft.fftfreq", "fft.rfftfreq",
})
# Those of one axis, whose size may not be known (`xp.arange(count)`).
_ONE_AXIS = frozenset({"arange", "linspace", "fft.fftfreq", "fft.rfftfreq"})
# The results that are positions or counts: the library's default integer.
_POSITIONS = frozenset({
    "argmax", "argmin", "argsort", "count_nonzero", "nonzero", "searchsorted", "linalg.matrix_rank",
})
# The totals that widen an integer narrower than the library's default one.
_TOTALS = frozenset({"sum", "prod", "cumulative_sum", "cumulative_prod", "linalg.trace"})

# The ufunc each binary operator of an array is.
_OPERATORS = {
    "add": "add", "sub": "subtract", "mul": "multiply", "truediv": "true_divide", "floordiv": "floor_divide",
    "mod": "remainder", "pow": "power", "and": "bitwise_and", "or": "bitwise_or", "xor": "bitwise_xor",
    "lshift": "left_shift", "rshift": "right_shift", "matmul": "matmul",
}
_COMPARISONS = {
    "__eq__": "equal", "__ne__": "not_equal", "__lt__": "less", "__le__": "less_equal", "__gt__": "greater",
    "__ge__": "greater_equal",
}
_BINARY = {
    **{f"__{name}__": ufunc for name, ufunc in _OPERATORS.items()},
    **{f"__r{name}__": ufunc for name, ufunc in _OPERATORS.items()},
    **_COMPARISONS,
}
_INPLACE = {f"__i{name}__": ufunc for name, ufunc in _OPERATORS.items()}
_UNARY = {"__neg__": "negative", "__pos__": "positive", "__abs__": "absolute", "__invert__": "invert"}
# The names the standard has for the ufuncs it calls otherwise, for the messages.
_STANDARD_NAMES = {numpy: name for name, numpy in _UFUNC_RENAMES.items() if "." not in name and numpy != "matmul"}

_OTHER_DTYPES = ("numty.array_api._TorchDtype", "numty.array_api._MlxDtype")
# The kinds of element type `xp.isdtype` knows by a name.
_DTYPE_KINDS = (
    "bool", "signed integer", "unsigned integer", "integral", "real floating", "complex floating", "numeric",
)

_ATTRIBUTES = {name: JAX_ATTRIBUTES[name] for name in ("shape", "size", "ndim", "T", "mT")}


def imports_array_api(node: ImportBase) -> bool:
    """Whether an import statement names array-api-strict."""
    if isinstance(node, Import):
        return any(name.partition(".")[0] == "array_api_strict" for name, _ in node.ids)
    if isinstance(node, (ImportFrom, ImportAll)):
        return node.relative == 0 and node.id.partition(".")[0] == "array_api_strict"
    return False


def _default(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    return ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type


# --- Element types -----------------------------------------------------------

# An element type the operand may have: a name of the standard's, or the
# Python type of a number.
_Held = str | type


def _candidates(tp: Type) -> tuple[_Held, ...] | None:
    """Every element type an operand may have, None when it cannot be told.

    `F64[n]` has one, `Floating[n]` the standard's two real floats, a
    dtype what an array of it has, and
    an array of no known type any of the thirteen. A union has those of
    its members. A type that is no array and no Python number (`Any`, a
    NumPy scalar) is None: nothing is said about it.
    """
    members = _union_members(tp)
    if members is None:
        proper = get_proper_type(tp)
        members = list(proper.items) if isinstance(proper, UnionType) else None
    if members is not None:
        found: list[_Held] = []
        for member in members:
            held = _candidates(member)
            if held is None:
                return None
            found.extend(name for name in held if name not in found)
        return tuple(found)
    parts = _parts_or_unpack(tp) or _known_rank_parts(tp)
    proper = get_proper_type(tp)
    if parts is not None:
        dtype = parts[1]
    elif isinstance(proper, Instance) and proper.type.fullname == STRICT_ARRAY_FULLNAME and len(proper.args) == 2:
        dtype = proper.args[1]
    elif isinstance(proper, Instance) and proper.type.fullname == DTYPE_FULLNAME:
        dtype = proper
    else:
        if isinstance(proper, LiteralType):
            proper = proper.fallback
        number = _WEAK_TYPES.get(proper.type.fullname) if isinstance(proper, Instance) else None
        return None if number is None else (number,)
    name = _dtype_fullname(dtype)
    if name is not None:
        rule = canonical(name.removeprefix(_NUMPY)) if name.startswith(_NUMPY) else None
        return None if rule is None else (rule,)
    family = _dtype_family(dtype)
    if family is not None:
        return tuple(name for name in STRICT_DTYPES if _kind(name) == family)
    if "numpy.integer" in _dtype_bases(dtype):
        return tuple(name for name in STRICT_DTYPES if _kind(name) in "iu")
    return STRICT_DTYPES if _is_open(dtype) else None


def _dtype_bases(dtype: Type) -> list[str]:
    """The classes the scalar of a `np.dtype[...]` derives from, a TypeVar read by its bound."""
    proper = get_proper_type(dtype)
    if not isinstance(proper, Instance) or proper.type.fullname != DTYPE_FULLNAME or not proper.args:
        return []
    element = get_proper_type(proper.args[0])
    element = get_proper_type(getattr(element, "upper_bound", element))
    return [base.fullname for base in element.type.mro] if isinstance(element, Instance) else []


def _is_open(dtype: Type) -> bool:
    """Whether a dtype says nothing: `Any`, `np.dtype[Any]`, or a TypeVar bounded by `np.generic`."""
    proper = get_proper_type(dtype)
    if isinstance(proper, AnyType):
        return True
    if not isinstance(proper, Instance) or proper.type.fullname != DTYPE_FULLNAME or not proper.args:
        return False
    element = get_proper_type(proper.args[0])
    bound = get_proper_type(getattr(element, "upper_bound", element))
    return isinstance(bound, AnyType) or (
        isinstance(bound, Instance) and bound.type.fullname in ("numpy.generic", "numpy.number", "numpy.inexact")
    )


def _named(held: Sequence[_Held]) -> str:
    """An operand's element type in a message: its name, or the word for a family of them."""
    if len(held) == 1:
        return held[0] if isinstance(held[0], str) else f"a Python {held[0].__name__}"
    kinds = {_kind(name) if isinstance(name, str) else name.__name__ for name in held}
    if len(kinds) == 1:
        return _FAMILY_NAMES.get(kinds.pop(), "that type")
    return "an integer type" if kinds == {"i", "u"} else "one of " + ", ".join(
        name if isinstance(name, str) else f"a Python {name.__name__}" for name in held
    )


def _kinds_of(names: Iterable[str]) -> str:
    kinds = {_kind(name) for name in names}
    return "".join(letter for letter in "biufc" if letter in kinds)


def _refused(answer: object) -> bool:
    return isinstance(answer, Refused)


def _report(ctx: FunctionContext | MethodContext, message: str) -> None:
    ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)


def _takes_only(ctx: FunctionContext | MethodContext, op: str, kinds: str, held: Sequence[_Held]) -> bool:
    """Report an operand no type of which the function takes; whether it was reported."""
    if not held or any(not isinstance(name, str) or _kind(name) in kinds for name in held):
        return False
    words = _KIND_WORDS.get(kinds, "other arrays")
    _report(ctx, f"the Array API's {op} takes {words}, got {_named(held)}: convert it with xp.astype")
    return True


def _report_pair(ctx: FunctionContext | MethodContext, op: str, a: Sequence[_Held], b: Sequence[_Held]) -> None:
    if {bool} in ({*a}, {*b}) and not any(isinstance(name, type) for name in (*a, *b) if name is not bool):
        hint = ""
    elif all(isinstance(name, str) for name in (*a, *b)):
        hint = ": convert one with xp.astype"
    else:
        hint = ": convert the array with xp.astype, or write the number in the array's kind"
    _report(ctx, f"the Array API promotes no {_named(a)} with {_named(b)} in {op}{hint}")


def _pair_refused(rule: Callable[[_Held, _Held], object], a: Sequence[_Held], b: Sequence[_Held]) -> bool:
    """Whether every mix of the two operands' types is refused."""
    return bool(a) and bool(b) and all(_refused(rule(x, y)) for x, y in product(a, b))


def _check_ufunc(ctx: FunctionContext | MethodContext, name: str, operands: Sequence[Type]) -> bool:
    """Report operands the standard has no `name` for; whether it was reported.

    NumPy converts where the standard refuses: `sqrt` of integers,
    `int64 + float32`, `bool + bool`. A type the function takes beside
    no other type is reported by itself, and two types it does not
    promote as a pair.
    """
    held = [_candidates(tp) for tp in operands]
    op = _STANDARD_NAMES.get(name, name)
    rule = LIB.facade().ufunc_dtype
    if name == "matmul":
        return _check_product(ctx, "matmul", operands) or _check_promotion(ctx, "matmul", operands)
    if len(held) == 1:
        if held[0] is None or not all(isinstance(t, str) for t in held[0]):
            return False
        if not all(_refused(rule(name, t)) for t in held[0]):
            return False
        return _takes_only(ctx, op, _kinds_of(t for t in STRICT_DTYPES if not _refused(rule(name, t))), held[0])
    a, b = held if len(held) == 2 else (None, None)
    if a is None or b is None:
        return False
    if all(isinstance(t, type) for t in (*a, *b)):
        _report(ctx, f"the Array API's {op} takes an array: neither operand is one")
        return True
    if not _pair_refused(lambda x, y: rule(name, x, y), a, b):
        return False
    for mine in (a, b):
        takes = _kinds_of(t for t in STRICT_DTYPES if not _refused(rule(name, t, t)))
        if _takes_only(ctx, op, takes, mine):
            return True
    _report_pair(ctx, op, a, b)
    return True


def _check_promotion(ctx: FunctionContext | MethodContext, op: str, operands: Sequence[Type]) -> bool:
    """Report arrays with no common type (`concat`, `where`, `@`); whether it was reported."""
    held = [_candidates(tp) for tp in operands]
    rule = LIB.facade().result_type
    for i, a in enumerate(held):
        for b in held[i + 1:]:
            if a is None or b is None or not _pair_refused(rule, a, b):
                continue
            _report_pair(ctx, op, a, b)
            return True
    return False


def _check_product(ctx: FunctionContext | MethodContext, op: str, operands: Sequence[Type]) -> bool:
    """Report an operand a product does not take (a bool array); whether it was reported."""
    rule = LIB.facade().product_dtype
    takes = _kinds_of(t for t in STRICT_DTYPES if not _refused(rule(_PRODUCTS.get(op, op), t, t)))
    short = op.removeprefix("linalg.")
    return any(_takes_only(ctx, short, takes, _candidates(tp) or ()) for tp in operands)


def _check_types(ctx: FunctionContext, op: str) -> bool:
    """Report the element types a function of the standard does not take; whether one was reported."""
    short = op.rpartition(".")[2]
    operands = [group[0] for group in ctx.arg_types if group]
    if not operands:
        return False
    if op in _REDUCTIONS:
        rule = LIB.facade().reduce_dtype
        takes = _kinds_of(t for t in STRICT_DTYPES if not _refused(rule(_REDUCTIONS[op], t)))
        return _takes_only(ctx, short, takes, _candidates(operands[0]) or ())
    if op in _PRODUCTS:
        return _check_product(ctx, op, operands[:2])
    for kinds, tp in zip(_TAKES.get(op, ()), operands):
        if _takes_only(ctx, short, kinds, _candidates(tp) or ()):
            return True
    if op in _PROMOTES and len(operands) > max(_PROMOTES[op]):
        pair = [operands[i] for i in _PROMOTES[op]]
        if op == "where" and all(_numbers_only(tp) for tp in pair):
            _report(ctx, "the Array API's where takes an array: neither x1 nor x2 is one")
            return True
        return _check_promotion(ctx, short, pair)
    if op in ("concat", "stack"):
        return _check_promotion(ctx, op, _sequence_items(ctx))
    if op == "astype":
        return _check_astype(ctx, operands)
    return _check_clip(ctx, operands) if op == "clip" else False


def _numbers_only(tp: Type) -> bool:
    held = _candidates(tp)
    return held is not None and all(isinstance(name, type) for name in held)


def _sequence_items(ctx: FunctionContext) -> list[Type]:
    """The type of each array in the display `concat` or `stack` is given."""
    group = ctx.args[0] if ctx.args else []
    expr = group[0] if group else None
    if isinstance(expr, (ListExpr, TupleExpr)):
        try:
            return [expression_type(ctx.api, item) for item in expr.items]
        except Exception:
            _swallowed(ctx, "_sequence_items")
            return []
    proper = get_proper_type(ctx.arg_types[0][0])
    return list(proper.items) if isinstance(proper, TupleType) else []


def _check_astype(ctx: FunctionContext, operands: Sequence[Type]) -> bool:
    """`xp.astype(z, xp.float64)` of a complex array: NumPy drops the imaginary part, the standard refuses."""
    source = _candidates(operands[0]) or ()
    if len(operands) < 2 or not source or any(not isinstance(t, str) or _kind(t) != "c" for t in source):
        return False
    name = _dtype_fullname(operands[1])
    if name is None or not name.startswith(_NUMPY) or _kind(name.removeprefix(_NUMPY)) == "c":
        return False
    _report(
        ctx,
        f"the Array API casts no {_named(source)} array to {name.removeprefix(_NUMPY)}: "
        "take xp.real(x) or xp.imag(x) first",
    )
    return True


def _check_clip(ctx: FunctionContext, operands: Sequence[Type]) -> bool:
    """`xp.clip(x, lo, hi)`: bounds of the array's kind, integers for integers and floats for floats."""
    held = _candidates(operands[0]) or ()
    if not held or any(not isinstance(t, str) for t in held):
        return False
    integers = {_kind(cast(str, t)) in "iu" for t in held}
    if len(integers) != 1:
        return False
    whole = integers.pop()
    for tp in operands[1:]:
        if _is_none_type(tp):
            continue
        bound = _candidates(tp) or ()
        wrong = bool(bound) and all(
            (t is not int if isinstance(t, type) else _kind(t) not in "iu") if whole
            else (t not in (int, float) if isinstance(t, type) else _kind(t) != "f")
            for t in bound
        )
        if wrong:
            _report(ctx, f"the Array API's clip takes bounds of the array's kind: {_named(held)} with {_named(bound)}")
            return True
    return False


# --- Results the standard leaves to the library -------------------------------


def _any_dtype() -> Type:
    return AnyType(TypeOfAny.special_form)


def _of_family(ctx: Any, scalar: str) -> Type:
    """`np.dtype[np.signedinteger[Any]]`: a signed integer of a width the library picks."""
    return ctx.api.named_generic_type(DTYPE_FULLNAME, [ctx.api.named_generic_type(scalar, [_any_dtype()])])


def _is_object(tp: Type) -> bool:
    """Whether a `dtype=` is typed `object`, mypy's join of two element types (`_portable.dtype_signature`)."""
    proper = get_proper_type(tp)
    return isinstance(proper, Instance) and proper.type.fullname == "builtins.object"


def _with_dtype(tp: Type, change: Callable[[Type], Type]) -> Type:
    """`tp` with the dtype of each array in it changed; tuples are read through."""
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.type.fullname in (STRICT_ARRAY_FULLNAME, NDARRAY_FULLNAME):
        if len(proper.args) != 2:
            return tp
        return proper.copy_modified(args=[proper.args[0], change(proper.args[1])])
    if isinstance(proper, Instance) and proper.args and proper.type.fullname == "builtins.tuple":
        return proper.copy_modified(args=[_with_dtype(arg, change) for arg in proper.args])
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=[_with_dtype(item, change) for item in proper.items])
    if isinstance(proper, UnionType):
        return UnionType.make_union([_with_dtype(item, change) for item in proper.items])
    return tp


def _opened(ctx: FunctionContext, op: str, result: Type) -> Type:
    """`result` with the element types the standard leaves to the library left open.

    `xp.zeros(n)` is float64 on NumPy and float32 on torch, and
    `xp.argmax(x)` int64 or int32. A type that named NumPy's would be
    wrong on the others, so the float is `Any` and the integer a signed
    integer of no width. `xp.sum` of int32 likewise widens to the default
    integer; int64 and uint64 stay as they are.
    """
    pair = _formal_pair(ctx, "dtype")
    if pair is not None and not _is_none_type(pair[0]):
        return result

    def total(dtype: Type) -> Type:
        source = _candidates(ctx.arg_types[0][0]) if ctx.arg_types and ctx.arg_types[0] else None
        if source is not None and all(isinstance(t, str) and _kind(t) == "i" for t in source):
            return dtype if source == ("int64",) else _of_family(ctx, "numpy.signedinteger")
        if source is not None and all(isinstance(t, str) and _kind(t) == "u" for t in source):
            return dtype if source == ("uint64",) else _of_family(ctx, "numpy.unsignedinteger")
        return dtype

    if op in _POSITIONS:
        return _with_dtype(result, lambda dtype: _of_family(ctx, "numpy.signedinteger"))
    if op in _TOTALS:
        return _with_dtype(result, total)
    if op in _CREATION:
        if op == "asarray" and _candidates_known(ctx.arg_types[0][0] if ctx.arg_types[0] else None):
            return result
        return _with_dtype(
            result, lambda dtype: dtype if _dtype_fullname(dtype) == "numpy.bool" else _any_dtype()
        )
    return result


def _candidates_known(tp: Type | None) -> bool:
    """Whether `xp.asarray` is given an array: it keeps the element type."""
    if tp is None:
        return False
    return (_parts_or_unpack(tp) or _known_rank_parts(tp)) is not None


# --- Calls --------------------------------------------------------------------


def _as_function(ctx: FunctionContext | MethodContext, twin: _Twin) -> FunctionContext:
    """The call `xp.sum(x, axis=0)`, a method of `xp` to mypy, as the call of NumPy's function.

    The standard's positional-only arguments have no names in the
    context. NumPy's solvers find an argument by its name, so those get
    NumPy's.
    """
    names: list[str | None] = []
    unnamed = iter(twin.formals)
    for name in ctx.callee_arg_names:
        names.append(next(unnamed, None) if name is None else twin.renames.get(name, name))
    return FunctionContext(
        arg_types=ctx.arg_types,
        arg_kinds=ctx.arg_kinds,
        callee_arg_names=names,
        arg_names=[[None if n is None else twin.renames.get(n, n) for n in group] for group in ctx.arg_names],
        default_return_type=ctx.default_return_type,
        args=ctx.args,
        context=ctx.context,
        api=ctx.api,
    )


def _without(ctx: FunctionContext, dropped: Iterable[str]) -> FunctionContext:
    """The call with the arguments the NumPy solvers have no use for left out (`copy=`, `device=`)."""
    keep = [i for i, name in enumerate(ctx.callee_arg_names) if name not in dropped]
    if len(keep) == len(ctx.callee_arg_names):
        return ctx
    return ctx._replace(
        arg_types=[ctx.arg_types[i] for i in keep],
        arg_kinds=[ctx.arg_kinds[i] for i in keep],
        arg_names=[ctx.arg_names[i] for i in keep],
        args=[ctx.args[i] for i in keep],
        callee_arg_names=[ctx.callee_arg_names[i] for i in keep],
    )


# Arguments of the standard that change neither shape nor element type.
_NEUTRAL = frozenset({"device", "copy", "correction", "stable", "descending", "norm", "rtol", "upper", "d"})


def _checked(ctx: FunctionContext | MethodContext) -> Type:
    """The answer of a call that was reported: an array of which nothing is said."""
    return ctx.default_return_type


def _refusal_message(ctx: FunctionContext | MethodContext, answer: object, code: Any) -> bool:
    if not isinstance(answer, Refused):
        return False
    ctx.api.fail(answer.refusal.message, ctx.context, code=code)
    return True


def _array_dims(tp: Type) -> list[int | Type] | None:
    parts = _parts_or_unpack(tp) or _known_rank_parts(tp)
    return None if parts is None else list(parts[0])


def _rank(tp: Type) -> int | None:
    """The number of axes of an array, None when it is not known (a `*Ts` among them)."""
    dims = _array_dims(tp)
    return None if dims is None or any(isinstance(d, UnpackType) for d in dims) else len(dims)


def _literal_int(expr: Expression | None) -> int | None:
    """An int written as a literal, negated or not."""
    if isinstance(expr, UnaryExpr) and expr.op == "-" and isinstance(expr.expr, IntExpr):
        return -expr.expr.value
    return expr.value if isinstance(expr, IntExpr) else None


def _check_call(ctx: FunctionContext, op: str) -> bool:
    """Report a call NumPy takes and the standard does not, for its arguments; whether it was reported."""
    rules = LIB.facade()
    first = ctx.arg_types[0][0] if ctx.arg_types and ctx.arg_types[0] else None
    if first is None:
        return False
    axis = _formal_pair(ctx, "axis")
    if op == "squeeze" and (axis is None or _is_none_type(axis[0])):
        return _refusal_message(ctx, rules.squeeze(("n",)), NUMTY_AXIS)
    if op in ("vecdot", "linalg.vecdot") and axis is not None:
        value = _literal_int(axis[1])
        # Only the axis is asked about: every array has the axis -1.
        return value is not None and value >= 0 and _refusal_message(
            ctx, rules.vecdot(("n",), ("n",), value), NUMTY_AXIS
        )
    if op == "linalg.outer" and len(ctx.arg_types) > 1 and ctx.arg_types[1]:
        ranks = [_rank(tp) for tp in (first, ctx.arg_types[1][0])]
        shapes = [("n",) if rank is None else tuple(f"a{i}" for i in range(rank)) for rank in ranks]
        return _refusal_message(ctx, rules.outer(*shapes), NUMTY_SHAPE)
    if op == "linalg.cross" and axis is not None and (value := _literal_int(axis[1])) is not None and value >= 0:
        ctx.api.fail(
            f"the Array API's cross takes a negative axis, got {value}: count it from the last one",
            ctx.context, code=NUMTY_AXIS,
        )
        return True
    if op == "take" and len(ctx.arg_types) > 1 and ctx.arg_types[1] and _rank(ctx.arg_types[1][0]) not in (1, None):
        ctx.api.fail(
            f"the Array API's take takes indices of one axis, got shape {_shape_text(ctx.arg_types[1][0])}",
            ctx.context, code=NUMTY_AXIS,
        )
        return True
    if op == "take" and (axis is None or _is_none_type(axis[0])) and _rank(first) not in (1, None):
        ctx.api.fail(
            f"the Array API's take needs axis= for an array of other than one axis (shape {_shape_text(first)})",
            ctx.context, code=NUMTY_AXIS,
        )
        return True
    needs, rank = _NEEDS_AXES.get(op, 0), _rank(first)
    if rank is not None and rank < needs:
        ctx.api.fail(
            f"the Array API's {op.rpartition('.')[2]} takes an array of at least "
            f"{'two axes' if needs == 2 else 'one axis'}, got shape {_shape_text(first)}",
            ctx.context, code=NUMTY_AXIS,
        )
        return True
    if op == "asarray" and any(_array_dims(tp) is not None for tp in _sequence_items(ctx)):
        _report(ctx, "the Array API's asarray takes no list of arrays: use xp.stack")
        return True
    if op in ("fft.fftfreq", "fft.rfftfreq") and (dtype := _formal_pair(ctx, "dtype")) is not None:
        held = _candidates(dtype[0]) or ()
        if not held or any(not isinstance(name, str) or _kind(name) == "f" for name in held):
            return False
        _report(ctx, f"the Array API's {op.removeprefix('fft.')} makes a real floating-point array, not {_named(held)}")
        return True
    if op == "meshgrid":
        return _check_meshgrid(ctx)
    return False


def _check_meshgrid(ctx: FunctionContext) -> bool:
    """`xp.meshgrid` of arrays of two element types: NumPy grids them, the standard refuses."""
    held = [_candidates(tp) for tp in ctx.arg_types[0]]
    for i, a in enumerate(held):
        for b in held[i + 1:]:
            if a and b and not set(a) & set(b):
                _report(ctx, f"the Array API's meshgrid takes arrays of one element type: {_named(a)} with {_named(b)}")
                return True
    return False


def _shape_text(tp: Type) -> str:
    return _dims_str(_array_dims(tp) or [])


def _vecdot(ctx: FunctionContext) -> Type:
    """`xp.vecdot(x1, x2, axis=k)`: NumPy's solver reads the last axis, so the summed one is moved there."""
    groups = [group for group in ctx.arg_types[:2] if group]
    axis = _formal_pair(ctx, "axis")
    value = -1 if axis is None else _literal_int(axis[1])
    parts = [_parts_or_unpack(group[0]) for group in groups]
    if value is None or len(parts) != 2 or parts[0] is None or parts[1] is None:
        return ctx.default_return_type
    ranks = [_rank(group[0]) for group in groups]
    if value == -1 and (0 not in ranks or ranks == [0, 0]):
        return _solve_vec_gufunc(ctx, "vecdot", groups[0][0], groups[1][0])
    if any(rank is None or rank < -value for rank in ranks):
        # A `*Ts` shape, or an axis one of them does not have (array-api-strict
        # broadcasts an array of no axes against the other): the rule's own answer.
        return _product_solution(
            ctx, "vecdot", (list(parts[0][0]), parts[0][1]), (list(parts[1][0]), parts[1][1]), value
        )
    moved = [
        _ndarray_type(ctx, [*dims[:value], *dims[len(dims) + value + 1:], dims[value]], dtype)
        for dims, dtype in ((list(part[0]), part[1]) for part in parts if part is not None)
    ]
    return _solve_vec_gufunc(ctx, "vecdot", moved[0], moved[1])


def _clip_result(ctx: FunctionContext, result: Type) -> Type:
    """`xp.clip` keeps the element type of its array, whatever the bounds' (NumPy promotes them)."""
    parts = _parts_or_unpack(ctx.arg_types[0][0]) or _known_rank_parts(ctx.arg_types[0][0])
    return result if parts is None else _with_dtype(result, lambda dtype: parts[1])


def _in_own_tuple(ctx: FunctionContext, result: Type) -> Type:
    """NumPy's `EighResult` as the standard's: the names are the same, the arrays the solver's."""
    default, made = get_proper_type(ctx.default_return_type), get_proper_type(result)
    if isinstance(default, TupleType) and isinstance(made, TupleType) and len(default.items) == len(made.items):
        return default.copy_modified(items=list(made.items))
    return result


def _unsized(ctx: FunctionContext, op: str) -> Type:
    """What is known where the solver leaves the call to NumPy's stubs, whose answers `xp`'s do not have.

    `xp.arange(count)` has one axis, whose size fits a declared one as
    that of `np.arange(count)` does, and `xp.count_nonzero(x)` has none.
    """
    if op in _ONE_AXIS:
        made = _ndarray_type(ctx, [ctx.api.named_generic_type("builtins.int", [])], _any_dtype())
        return _return_any_for_dynamic(ctx, made)
    if op != "count_nonzero" or not ctx.arg_types[0]:
        return ctx.default_return_type
    rank = _rank(ctx.arg_types[0][0])
    pair, keep = _formal_pair(ctx, "axis"), _formal_pair(ctx, "keepdims")
    axis = _parse_axis_arg(pair)
    everything = pair is None or _is_none_type(pair[0]) or (
        rank is not None and isinstance(axis, list) and sorted(a % rank for a in axis if rank) == list(range(rank))
    )
    kept = keep is not None and _fold_flag(keep)
    if not everything or kept is None or kept and rank is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, [1] * (rank or 0) if kept else [], _any_dtype())


def inspection_hook(op: str) -> Callable[..., Type]:
    """The hook of a function about element types: it reports a name or a type the standard has no answer for."""

    def checked(ctx: FunctionContext | MethodContext) -> Type:
        given = [tp for group in ctx.arg_types for tp in group]
        if op == "result_type":
            _check_promotion(ctx, op, given)
        elif op == "isdtype":
            kinds = get_proper_type(given[1]) if len(given) > 1 else None
            for tp in kinds.items if isinstance(kinds, TupleType) else [kinds]:
                name = _literal_str(tp)
                if name is not None and name not in _DTYPE_KINDS:
                    _report(ctx, f"the Array API has no kind '{name}': its kinds are {', '.join(_DTYPE_KINDS)}")
        elif given:
            held, kinds_taken = _candidates(given[0]) or (), "fc" if op == "finfo" else "iu"
            if held and all(isinstance(t, str) and _kind(t) not in kinds_taken for t in held):
                what = "a floating-point" if op == "finfo" else "an integer"
                _report(ctx, f"the Array API's {op} takes {what} type, got {_named(held)}")
        return ctx.default_return_type

    return _strict_hook(checked)


def _literal_str(tp: Type | None) -> str | None:
    """The value of a string written as a literal."""
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        proper = proper.last_known_value
    return proper.value if isinstance(proper, LiteralType) and isinstance(proper.value, str) else None


def function_hook(op: str, twin: _Twin, solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """The hook of a function of the standard: its own refusals, then NumPy's solver by the standard's rules."""

    def checked(ctx: FunctionContext | MethodContext) -> Type:
        call = _as_function(ctx, twin)
        if _check_types(call, op) or _check_call(call, op):
            return _checked(ctx)
        if solve is None:
            return ctx.default_return_type
        call = _without(call, _NEUTRAL)
        dtype = _formal_pair(call, "dtype")
        joined = dtype is not None and _is_object(dtype[0])
        result = solve(_without(call, ("dtype",)) if joined else call)
        if result is ctx.default_return_type:
            result = _unsized(call, op)
            if result is ctx.default_return_type:
                return result
        # `xp.sum(x)` is a NumPy scalar to the solver.
        result = as_jax(ctx, result, ARRAY_API)
        if op in _ONE_AXIS and dtype is not None and _dtype_bases(dtype[0]):
            result = _with_dtype(result, lambda _: dtype[0])
        if joined:
            result = _with_dtype(result, lambda _: _any_dtype())
        if op == "clip":
            result = _clip_result(call, result)
        return _in_own_tuple(call, _opened(call, op, result))

    return _strict_hook(checked)


def _strict_hook(solve: Callable[..., Type]) -> Callable[..., Type]:
    return flavored_hook(solve, ARRAY_API, guard=None, bail=_default)


def _ufunc_hook(name: str, solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """`xp.add(a, b)`: the ufunc's answer once the standard has it for these types."""

    def checked(ctx: FunctionContext | MethodContext) -> Type:
        operands = [group[0] for group in ctx.arg_types if group]
        refused = _check_product(ctx, name, operands) if name == "matmul" else _check_ufunc(ctx, name, operands)
        if refused or solve is None:
            return _checked(ctx)
        return solve(_as_function(ctx, _Twin(name, ("x1", "x2"))))

    return _strict_hook(checked)


def _operator_hook(name: str, solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """`a + b`, `b < a`: the operator's answer once the standard has it for these types."""

    def checked(ctx: MethodContext) -> Type:
        other = ctx.arg_types[0][0] if ctx.arg_types and ctx.arg_types[0] else None
        if other is None or solve is None:
            return ctx.default_return_type
        operands = [other, ctx.type] if _reflected(name) else [ctx.type, other]
        # A report in `x == 1.0` would make mypy try `float.__eq__`, which
        # takes any object, and drop the report.
        with _past_overload_trial(ctx) if name in _COMPARISONS else nullcontext():
            if _check_ufunc(ctx, _BINARY[name], operands):
                return _checked(ctx)
        return solve(ctx)

    return _strict_hook(checked)


def _reflected(name: str) -> bool:
    return name.startswith("__r") and name not in ("__rshift__",) and name[3:-2] in _OPERATORS


def _inplace_hook(name: str, solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """`x += y`: the operator's checks, and `x` keeps its element type.

    NumPy casts `f32 += f64` within a kind; the standard refuses an
    operand that would widen `x`.
    """

    def checked(ctx: MethodContext) -> Type:
        other = ctx.arg_types[0][0] if ctx.arg_types and ctx.arg_types[0] else None
        if other is None:
            return ctx.default_return_type
        if _check_ufunc(ctx, _INPLACE[name], [ctx.type, other]) or _check_stored(ctx, ctx.type, other, "in place"):
            return _checked(ctx)
        return ctx.default_return_type if solve is None else solve(ctx)

    return _strict_hook(checked)


def _check_stored(ctx: MethodContext, target: Type, value: Type, where: str) -> bool:
    """Report a value whose type would widen the array it is written into; whether it was reported."""
    held, given = _candidates(target), _candidates(value)
    if held is None or given is None or not held or not given:
        return False
    rule = LIB.facade().result_type

    def widens(mine: _Held, new: _Held) -> bool:
        answer = rule(mine, new)
        if _refused(answer):
            return True
        # A Python number takes the array's type, except a complex one beside a real float.
        found = getattr(answer, "value", None)
        return isinstance(found, str) and found != mine

    if not all(widens(mine, new) for mine, new in product(held, given)):
        return False
    _report(ctx, f"the Array API writes no {_named(given)} into an array of {_named(held)} {where}: use xp.astype")
    return True


def _unary_hook(name: str) -> Callable[..., Type]:
    ufunc = _UNARY[name]

    def checked(ctx: MethodContext) -> Type:
        return _checked(ctx) if _check_ufunc(ctx, ufunc, [ctx.type]) else _ufunc_types(ctx, ufunc, ctx.type)

    return _strict_hook(checked)


def _check_key(ctx: MethodContext, *, stored: bool = False) -> bool:
    """Report a key item the standard takes no index by: a list, a tuple, a range, a bool, a float or a str.

    The solver reads `x[[0, 2]]` as an index array and leaves `x[True]`
    to the stubs, as NumPy has them, so they are asked of the rule before
    it. The rest of the standard's refusals are the rule's answer to the
    whole key (`_indexing._index_refusal`).

    A key written through (`stored`) takes no index array and no None:
    `x[idx] = v` runs on NumPy, and JAX has no such write at all.
    """
    if not ctx.arg_types or not ctx.arg_types[0]:
        return False
    pair = (ctx.arg_types[0][0], ctx.args[0][0] if ctx.args and ctx.args[0] else None)
    for tp, expr in _index_pairs(ctx, pair) or []:
        proper = get_proper_type(tp)
        if isinstance(proper, LiteralType):
            proper = proper.fallback
        name = proper.type.fullname if isinstance(proper, Instance) else None
        item: object = None
        if isinstance(expr, ListExpr) or name in ("builtins.list", "builtins.range"):
            item = [0]
        elif isinstance(proper, TupleType) or name == "builtins.tuple":
            item = [0] if isinstance(get_proper_type(ctx.arg_types[0][0]), TupleType) else None
        elif name == "builtins.bool":
            item = True
        elif name in ("builtins.float", "builtins.str"):
            ctx.api.fail(
                f"the Array API takes no {name.removeprefix('builtins.')} as an index", ctx.context, code=NUMTY_AXIS
            )
            return True
        if item is not None and _refusal_message(ctx, LIB.facade().index((1,), (item,)), NUMTY_AXIS):
            return True
        if stored and (_is_none_type(tp) or _is_index_array(tp)):
            what = "None" if _is_none_type(tp) else "index array"
            ctx.api.fail(
                f"the Array API writes to an array by no {what}: write by a slice or a mask, or select with xp.where",
                ctx.context, code=NUMTY_AXIS,
            )
            return True
    return False


def _is_index_array(tp: Type) -> bool:
    held = _candidates(tp) if _array_dims(tp) is not None else None
    return bool(held) and held is not None and all(isinstance(name, str) and _kind(name) in "iu" for name in held)


def _getitem_hook(solve: Callable[..., Type] | None) -> Callable[..., Type]:
    def checked(ctx: MethodContext) -> Type:
        with _past_overload_trial(ctx):
            if _check_key(ctx):
                return _checked(ctx)
        return ctx.default_return_type if solve is None else solve(ctx)

    return _strict_hook(checked)


def _setitem_hook(solve: Callable[..., Type] | None) -> Callable[..., Type]:
    def checked(ctx: MethodContext) -> Type:
        value = ctx.arg_types[1][0] if len(ctx.arg_types) > 1 and ctx.arg_types[1] else None
        if _check_key(ctx, stored=True) or value is not None and _check_stored(ctx, ctx.type, value, "by an index"):
            return ctx.default_return_type
        return ctx.default_return_type if solve is None else solve(ctx)

    return _strict_hook(checked)


def _check_rows(ctx: FunctionContext | MethodContext, tp: Type) -> bool:
    """Report an array iterated over by its rows; whether it was reported."""
    rank = _rank(tp)
    if rank is None or rank == 1:
        return False
    _report(ctx, "the Array API iterates over no array of no axes" if rank == 0 else (
        f"the Array API iterates over no array of more than one axis (shape {_shape_text(tp)}): use xp.unstack(x)"
    ))
    return True


def _iter_hook(solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """`for v in x`: the standard has no iteration, and array-api-strict takes that of one axis only."""

    def checked(ctx: MethodContext) -> Type:
        if _check_rows(ctx, ctx.type):
            return ctx.default_return_type
        parts, default = _parts_or_unpack(ctx.type), get_proper_type(ctx.default_return_type)
        if parts is not None and _rank(ctx.type) == 1 and isinstance(default, Instance) and len(default.args) == 1:
            if solve is not None:
                solve(ctx)  # `a, b = x` of three elements is reported there
            return default.copy_modified(args=[_ndarray_type(ctx, [], parts[1])])
        return ctx.default_return_type if solve is None else solve(ctx)

    return _strict_hook(checked)


def _t_hook(solve: Callable[..., Type] | None) -> Callable[..., Type]:
    """`x.T`: a matrix only. NumPy reverses the axes of any array."""

    def checked(ctx: AttributeContext) -> Type:
        rank = _rank(ctx.type)
        if rank is not None and rank != 2:
            ctx.api.fail(
                f"the Array API's x.T takes a matrix (shape {_shape_text(ctx.type)}): "
                "use x.mT for a stack of matrices, or xp.permute_dims",
                ctx.context, code=NUMTY_AXIS,
            )
            return ctx.default_attr_type
        return ctx.default_attr_type if solve is None else solve(ctx)

    return _strict_hook(checked)


def named_item(tp: Type, name: str) -> Type | None:
    """The item of a named tuple that `name` is, None for no field of one."""
    result = get_proper_type(tp)
    if not isinstance(result, TupleType):
        return None
    fields: list[str] = list(result.partial_fallback.type.metadata.get("namedtuple", {}).get("fields", []))
    if name not in fields or len(fields) != len(result.items):
        return None
    return result.items[fields.index(name)]


def _result_field(name: str, ctx: AttributeContext) -> Type:
    """`xp.linalg.svd(x).S`: the solved item. mypy answers what the class of the result declares."""
    item = named_item(ctx.type, name)
    return ctx.default_attr_type if item is None else item


def _shape_attribute(solve: Callable[..., Type]) -> Callable[[AttributeContext], Type]:
    """`x.shape`, and the declared shape when mypy asks for the member to compare an array with it.

    The solver makes a literal size an `int`, which any size fits.
    """
    return lambda ctx: solve(ctx) if isinstance(ctx.context, MemberExpr) else ctx.default_attr_type


def _dtype_attribute(ctx: AttributeContext) -> Type:
    """`x.dtype` as the `np.dtype` the array holds.

    torch's and MLX's are in the declaration so that their arrays fit
    it. mypy asks for the member then too, with no expression.
    """
    default = get_proper_type(ctx.default_attr_type)
    if not isinstance(default, UnionType) or not isinstance(ctx.context, MemberExpr):
        return ctx.default_attr_type
    return UnionType.make_union([
        item for item in default.items
        if not (isinstance(proper := get_proper_type(item), Instance) and proper.type.fullname in _OTHER_DTYPES)
    ])


def _astype_hook(method: Callable[..., Type] | None) -> Callable[..., Type]:
    """`xp.astype(x, dtype)`: `x.astype(dtype)`, the method NumPy's solver reads."""

    def checked(ctx: FunctionContext | MethodContext) -> Type:
        call = _as_function(ctx, _Twin("astype", ("x", "dtype")))
        if _check_types(call, "astype"):
            return _checked(ctx)
        if method is None or not ctx.arg_types[0] or len(ctx.arg_types) < 2:
            return ctx.default_return_type
        return method(MethodContext(
            type=get_proper_type(ctx.arg_types[0][0]), arg_types=[ctx.arg_types[1]], arg_kinds=[ctx.arg_kinds[1]],
            callee_arg_names=["dtype"], arg_names=[ctx.arg_names[1]], default_return_type=ctx.default_return_type,
            args=[ctx.args[1]], context=ctx.context, api=ctx.api,
        ))

    return _strict_hook(checked)


def abs_hook(ctx: FunctionContext) -> Type:
    """`abs(x)`: what `x.__abs__()` answers, with the standard's check of the type."""
    if not ctx.arg_types or len(ctx.arg_types[0]) != 1:
        return ctx.default_return_type
    tp = ctx.arg_types[0][0]
    return _checked(ctx) if _check_ufunc(ctx, "absolute", [tp]) else _ufunc_types(ctx, "absolute", tp)


def _rows_hook(solve: Callable[..., Type]) -> Callable[..., Type]:
    """`list(x)`, `zip(x, y)`: the iteration of `for`."""

    def checked(ctx: FunctionContext) -> Type:
        if any([_check_rows(ctx, tp) for group in ctx.arg_types for tp in group]):
            return _checked(ctx)
        return solve(ctx)

    return checked


def _whole_hook(solve: Callable[..., Type]) -> Callable[..., Type]:
    """`sum(x)`, `max(x)`: the iteration of `for` over the one array given. `max(a, b)` compares two."""

    def checked(ctx: FunctionContext) -> Type:
        first = ctx.arg_types[0] if ctx.arg_types else []
        alone = len(first) == 1 and not any(name is None for group in ctx.arg_names[1:] for name in group)
        with _past_overload_trial(ctx):
            if alone and _check_rows(ctx, first[0]):
                return _checked(ctx)
        return solve(ctx)

    return checked


ARRAY_API_BUILTINS["abs"] = lambda solve: abs_hook
ARRAY_API_BUILTINS.update({name: _rows_hook for name in ("list", "iter", "enumerate", "zip")})
ARRAY_API_BUILTINS.update({name: _whole_hook for name in ("sum", "max", "min", "sorted", "any", "all", "tuple")})


class ArrayApiRouter:
    """Which solver answers each name of the standard.

    _hooks owns dispatch, and its lookups come in here as arguments:
    this layer is below it. The arguments are JaxRouter's.
    """

    def __init__(
        self,
        *,
        numpy_fullname: Callable[[str], str | None],
        function_hook: Callable[[str], Callable[..., Type] | None],
        method_hook: Callable[[str], Callable[..., Type] | None],
        attribute_hook: Callable[[str], Callable[..., Type] | None],
        ufunc_hook: Callable[[str], Callable[..., Type] | None],
    ) -> None:
        self._numpy_fullname = numpy_fullname
        self._function_hook = function_hook
        self._method_hook = method_hook
        self._attribute_hook = attribute_hook
        self._ufunc_hook = ufunc_hook

    def function(self, op: str) -> Callable[..., Type] | None:
        """The hook of `xp.<op>` (`op` is `linalg.inv` for one of an extension)."""
        if op in _UFUNCS:
            ufunc = _UFUNC_RENAMES.get(op, op)
            return _ufunc_hook(ufunc, self._ufunc_hook(ufunc))
        if op == "astype":
            return _astype_hook(self._method_hook("numpy.ndarray.astype"))
        if op in ("isdtype", "finfo", "iinfo", "result_type"):
            return inspection_hook(op)
        if op in ("vecdot", "linalg.vecdot"):
            return function_hook(op, _Twin("vecdot", ("x1", "x2")), _vecdot)
        twin = _FUNCTIONS.get(op)
        if twin is None:
            return None
        canonical_name = self._numpy_fullname(_NUMPY + twin.numpy)
        if canonical_name is not None and op in ("max", "min"):
            # NumPy's `max` is its `amax`, a name the standard and its rules do not have.
            canonical_name = canonical_name.removesuffix(".a" + op).removesuffix("." + op) + "." + op
        return function_hook(op, twin, None if canonical_name is None else self._function_hook(canonical_name))

    def method(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a function of `xp`, `xp.linalg` or `xp.fft`, or of an operator of an array."""
        for prefix, inside in _NAMESPACES.items():
            if fullname.startswith(prefix):
                return self.function(inside + fullname[len(prefix):])
        if not fullname.startswith(_ARRAY_METHOD):
            return None
        short = fullname[len(_ARRAY_METHOD):]
        if short in _UNARY:
            return _unary_hook(short)
        solve = self._method_hook("numpy.ndarray." + short)
        if short in _BINARY:
            return _operator_hook(short, solve)
        if short in _INPLACE:
            return _inplace_hook(short, solve)
        own = {"__getitem__": _getitem_hook, "__setitem__": _setitem_hook, "__iter__": _iter_hook}.get(short)
        return None if own is None else own(solve)

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an attribute of an array."""
        owner, _, short = fullname.rpartition(".")
        if owner.endswith("Result"):
            return partial(_result_field, short)
        if fullname == _ARRAY_METHOD + "dtype":
            return _dtype_attribute
        if short not in _ATTRIBUTES or fullname.partition(".Array")[2] == "":
            return None
        solve = self._attribute_hook(_ATTRIBUTES[short])
        if short == "shape" and solve is not None:
            return _shape_attribute(_strict_hook(solve))
        if short == "T":
            return _t_hook(solve)
        return None if solve is None else _strict_hook(solve)


# --- Annotations --------------------------------------------------------------


def strict_head(ctx: AnalyzeTypeContext, made: Type) -> Type:
    """A head of `numty.array_api`, with the element types the standard does not have reported.

    `Arr[np.float16, N]` names one: there is no head for it.
    """
    proper = get_proper_type(made)
    name = _dtype_fullname(proper.args[1]) if isinstance(proper, Instance) and len(proper.args) == 2 else None
    if name is not None and name.startswith(_NUMPY) and canonical(name.removeprefix(_NUMPY)) is None:
        ctx.api.fail(
            f"the Array API has no {name.removeprefix(_NUMPY)}: its types are {', '.join(STRICT_DTYPES)}",
            ctx.context, code=NUMTY_ANNOTATION,
        )
    return made
