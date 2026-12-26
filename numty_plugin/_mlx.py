"""_mlx.py — MLX calls through the solvers written for NumPy.

`mlx.core` keeps most of NumPy's names and arguments (`axis=`,
`keepdims=`), and shaperules answers for MLX under NumPy's rule names
(`shaperules.library("mlx")`). So an MLX call is solved by the hook of
the NumPy function it means, run in MLX mode (`_library`): the rules and
the element types are MLX's, and `numty.mlx.Array` reads as an array.

A few names differ: `mx.max` is NumPy's `amax`, `mx.radians` its
`deg2rad`, `mx.abs` its `absolute`. MLX's default float is float32 and
its default int is int32, where NumPy's solvers answer float64 and int64
for a constructor given no dtype: `constructor_hook` makes those MLX's.

`mlx.nn` stateful layer carriers live in `_mlx_layers.py` (just as
`torch.nn` carriers live in `_torch_layers.py`).

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, cast

from mypy.nodes import Import, ImportAll, ImportBase, ImportFrom, IntExpr, ListExpr, StrExpr, TupleExpr, UnaryExpr
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeAliasType, TypeOfAny, UnionType, UnpackType,
    get_proper_type,
)

from shaperules import Known, Refused

from ._broadcast import _ufunc_types
from ._dtypes import _promote_strong
from ._errors import NUMTY_SHAPE
from ._jax import (
    JAX_ATTRIBUTES, JAX_UFUNC_FUNCTIONS, MAPS, MLX, _carrier, activation_hook, flavored_hook, mapped_function_hook,
    random_hook, unknown_array, widened,
)
from ._jax import MLX_MODULE as MLX_MODULE
from ._library import LIB, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, NDARRAY_FULLNAME, file_imports, mlx_mode
from ._reshape import _construct_dtype, _dtype_fullname, _is_none_type
from ._torch_layers import _dim_to_type, _named_arg
from ._types import _dim_value, _dims_str, _parts_or_unpack

MLX_CARRIER_PREFIX = MLX_MODULE + "."
MLX_CORE = "mlx.core."
MLX_RANDOM = "mlx.core.random."
# Attributes are named after the class that declares them, methods after
# the class of the receiver.
MLX_METHOD = MLX_BASE_FULLNAME + "."
MLX_CARRIER_METHOD = MLX_ARRAY_FULLNAME + "."

# The heads of numty.mlx, by the numpy scalar that names their dtype.
MLX_HEAD_DTYPES = {
    "numty.mlx.F64": "numpy.float64",
    "numty.mlx.F32": "numpy.float32",
    "numty.mlx.F16": "numpy.float16",
    "numty.mlx.I64": "numpy.int64",
    "numty.mlx.I32": "numpy.int32",
    "numty.mlx.I16": "numpy.int16",
    "numty.mlx.I8": "numpy.int8",
    "numty.mlx.U8": "numpy.uint8",
    "numty.mlx.U16": "numpy.uint16",
    "numty.mlx.U32": "numpy.uint32",
    "numty.mlx.U64": "numpy.uint64",
    "numty.mlx.Bool": "numpy.bool",
    "numty.mlx.C64": "numpy.complex64",
    "numty.mlx.Floating": "numpy.floating",
    "numty.mlx.Integer": "numpy.integer",
}

# The `mlx.core` functions solved by the hook of the NumPy function of the
# same name. Each is held against MLX itself by tests/test_mlx.py.
MLX_FUNCTIONS = frozenset({
    # Constructors.
    "zeros", "ones", "full", "zeros_like", "ones_like", "full_like", "eye", "identity", "arange", "linspace",
    "array", "asarray", "tri",
    # Shape manipulation.
    "reshape", "transpose", "permute_dims", "matrix_transpose", "swapaxes", "moveaxis", "squeeze", "expand_dims",
    "broadcast_to", "broadcast_arrays", "flip", "roll", "tile", "repeat", "pad", "atleast_1d", "atleast_2d",
    "atleast_3d",
    # Joins and splits.
    "concatenate", "concat", "stack", "unstack", "split",
    # Products.
    "inner", "outer", "tensordot", "einsum", "kron", "vecdot",
    # Reductions and running totals.
    "sum", "prod", "mean", "std", "var", "all", "any", "argmax", "argmin", "argsort", "sort", "cumsum", "cumprod",
    "median", "count_nonzero", "diff", "trace",
    # Elementwise functions that are not ufuncs.
    "where", "clip", "round", "real", "imag", "isclose", "nan_to_num", "isneginf", "isposinf",
    # Indexing and searching.
    "take", "take_along_axis", "diag", "diagonal", "tril", "triu",
})
# `mlx.core` functions named otherwise than NumPy's function of the same meaning.
MLX_RENAMES = {"max": "amax", "min": "amin"}
# `mlx.core` ufuncs named otherwise than NumPy's.
MLX_UFUNC_RENAMES = {"abs": "absolute", "radians": "deg2rad", "degrees": "rad2deg", "bitwise_invert": "invert"}
# Elementwise functions NumPy has no ufunc for: a float array comes back
# with its shape and dtype.
MLX_FLOAT_KEEPS = frozenset({"sigmoid", "erf", "erfinv", "rsqrt", "stop_gradient", "softmax"})
# mx.random: the samplers that take `shape` and `dtype` and return floats
# of that shape. Solved as `zeros(shape, dtype)`.
MLX_SAMPLERS = frozenset({"normal", "uniform", "truncated_normal", "gumbel", "laplace"})
# Constructors whose result NumPy's solvers type by NumPy's defaults when
# no dtype is named: MLX makes float32 and int32 there. `broadcast_to`
# makes an array of a Python number too.
_CONSTRUCTORS = frozenset({
    "zeros", "ones", "full", "eye", "identity", "arange", "linspace", "array", "asarray", "tri", "broadcast_to",
})
_NARROW = {"numpy.float64": "numpy.float32", "numpy.int64": "numpy.int32", "numpy.complex128": "numpy.complex64"}
# MLX downcasts foreign (NumPy) float64/complex128 arrays to 32-bit, while keeping int64.
_NARROW_FOREIGN = {"numpy.float64": "numpy.float32", "numpy.complex128": "numpy.complex64"}
# MLX formal argument names that differ from NumPy's.
_ARG_RENAMES: dict[str, dict[str, str]] = {
    "full": {"vals": "fill_value"},
    "repeat": {"array": "a"},
    "eye": {"n": "N", "m": "M"},
    "tri": {"n": "N", "m": "M"},
}

# Methods of `mlx.core.array` solved by the `numpy.ndarray` method of the same name.
MLX_METHODS = frozenset({
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
    "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__",
    "__matmul__", "__and__", "__or__", "__xor__", "__lshift__", "__rshift__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__getitem__", "__iter__",
    "reshape", "transpose", "swapaxes", "squeeze", "astype", "sum", "prod", "mean", "std", "var", "max", "min",
    "all", "any", "argmax", "argmin", "cumsum", "cumprod", "round", "diagonal",
})
# Methods of `mlx.core.array` that are a NumPy ufunc of the receiver.
MLX_METHOD_UFUNCS = {
    "abs": "absolute", "exp": "exp", "log": "log", "log1p": "log1p", "log2": "log2", "log10": "log10",
    "sqrt": "sqrt", "square": "square", "reciprocal": "reciprocal", "sin": "sin", "cos": "cos",
    "conj": "conjugate", "__neg__": "negative", "__pos__": "positive", "__abs__": "absolute",
    "__invert__": "invert",
}
# Attributes of `mlx.core.array`, by the numpy attribute whose hook reads them.
MLX_ATTRIBUTES = {name: JAX_ATTRIBUTES[name] for name in ("shape", "size", "ndim", "T")}


def imports_mlx(node: ImportBase) -> bool:
    """Whether an import statement names MLX."""
    if isinstance(node, Import):
        return any(name == "mlx" or name.startswith("mlx.") for name, _ in node.ids)
    if isinstance(node, (ImportFrom, ImportAll)):
        return node.relative == 0 and (node.id == "mlx" or node.id.startswith("mlx."))
    return False


def widen_hook(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    """The hook of an MLX name no solver answers: the stubs' type, with `mlx.core.array` made to fit a head."""
    default = ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type
    return widened(ctx.api, default, flavor=MLX)


def erase_hook(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    """The same, and a `numty.mlx.Array` the stubs answer loses what it says."""
    default = ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type
    return widened(ctx.api, default, erase=True, flavor=MLX)


def _strip_stream(ctx: Any) -> Any:
    """Drop MLX's `stream=` formal so NumPy hooks see only the array and shape arguments."""
    if not isinstance(ctx, (FunctionContext, MethodContext)) or "stream" not in ctx.callee_arg_names:
        return ctx
    names = ctx.callee_arg_names
    keep = [i for i, name in enumerate(names) if name != "stream"]
    return ctx._replace(
        arg_types=[ctx.arg_types[i] for i in keep],
        arg_kinds=[ctx.arg_kinds[i] for i in keep],
        arg_names=[ctx.arg_names[i] for i in keep],
        args=[ctx.args[i] for i in keep],
        callee_arg_names=[names[i] for i in keep],
    )


def mlx_hook(hook: Callable[..., Type] | None, bail: Callable[..., Type] = widen_hook) -> Callable[..., Type]:
    """A NumPy hook, answering for MLX: run in MLX mode, its answer made MLX's."""
    if hook is None:
        return bail

    def stripped(ctx: Any) -> Type:
        return hook(_strip_stream(ctx))

    return flavored_hook(stripped, MLX, guard=None, bail=bail)


def _rename_args(hook: Callable[..., Type], renames: dict[str, str]) -> Callable[..., Type]:
    """Map MLX's formal argument names to NumPy's before running a NumPy hook."""

    def solved(ctx: FunctionContext) -> Type:
        names = [renames.get(name, name) if name is not None else None for name in ctx.callee_arg_names]
        return hook(ctx._replace(callee_arg_names=names))

    return solved


def _mlx_array(ctx: Any, dims: list[int | Type], dtype: Type) -> Type | None:
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return _carrier(ctx.api, TupleType([_dim_to_type(ctx, d) for d in dims], fallback=fallback), dtype, MLX)


def _literal_ints(tp: Type | None, n: int, default: int | None) -> list[int] | None:
    """An int or a tuple of `n` ints written as literals, as `n` ints; the default where not given."""
    if tp is None:
        return None if default is None else [default] * n
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.last_known_value is not None:
        proper = proper.last_known_value
    if isinstance(proper, LiteralType) and isinstance(proper.value, int) and not isinstance(proper.value, bool):
        return [proper.value] * n
    if isinstance(proper, TupleType) and len(proper.items) == n:
        found = [_literal_ints(item, 1, None) for item in proper.items]
        return None if any(f is None for f in found) else [f[0] for f in found if f is not None]
    return None


def _dtype_named(ctx: Any, fullname: str) -> Type | None:
    return _construct_dtype(cast("FunctionContext", ctx), fullname)


def _solved(ctx: Any, made: Type | None) -> Type:
    return erase_hook(ctx) if made is None else made


def _names_dtype(ctx: FunctionContext | MethodContext) -> bool:
    """Whether the call names a dtype other than None."""
    for name, types in zip(ctx.callee_arg_names, ctx.arg_types):
        if name == "dtype" and types:
            return not isinstance(get_proper_type(types[0]), NoneType)
    return False


def _array_source(ctx: FunctionContext | MethodContext) -> str | None:
    """`'mlx'` when an argument is an MLX array, `'foreign'` for another array (e.g. NumPy), else None."""
    foreign = False
    for types in ctx.arg_types:
        for tp in types:
            proper = get_proper_type(tp)
            if isinstance(proper, Instance) and (
                proper.type.fullname == MLX_ARRAY_FULLNAME or proper.type.has_base(MLX_BASE_FULLNAME)
            ):
                return "mlx"
            if _parts_or_unpack(tp) is not None:
                foreign = True
    return "foreign" if foreign else None


def _narrowed(ctx: Any, tp: Type, table: dict[str, str] = _NARROW) -> Type:
    """`tp` with 64-bit types replaced by MLX's 32-bit defaults per `table`."""
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if proper.type.fullname in (MLX_ARRAY_FULLNAME, NDARRAY_FULLNAME) and len(proper.args) == 2:
            name = _dtype_fullname(proper.args[1])
            made = table.get(name) if name is not None else None
            dtype = None if made is None else _construct_dtype(ctx, made)
            return tp if dtype is None else proper.copy_modified(args=[proper.args[0], dtype])
        return tp
    if isinstance(proper, (TupleType, UnionType)):
        items = [_narrowed(ctx, item, table) for item in proper.items]
        if isinstance(proper, TupleType):
            return proper.copy_modified(items=items)
        return UnionType.make_union(items, proper.line, proper.column)
    return tp


def constructor_hook(hook: Callable[..., Type], *, keeps_dtype: bool = True) -> Callable[..., Type]:
    """A constructor: NumPy's answer, with MLX's default float and int where no dtype is named.

    Args:
        hook: NumPy's solver.
        keeps_dtype: Whether an array argument gives the result its
            dtype. False for the samplers of `mx.random`, which take
            arrays as bounds and as the key and still return float32.
    """

    def solved(ctx: FunctionContext) -> Type:
        result = hook(ctx)
        if result is ctx.default_return_type or _names_dtype(ctx):
            return result
        source = _array_source(ctx) if keeps_dtype else None
        if source == "mlx":
            return result
        return _narrowed(ctx, result, _NARROW_FOREIGN if source == "foreign" else _NARROW)

    return solved


def _method_ufunc_hook(ufunc: str) -> Callable[..., Type]:
    """`x.exp()`, `-x`: the ufunc's answer for the receiver."""

    def solve(ctx: MethodContext) -> Type:
        return _ufunc_types(ctx, ufunc, ctx.type)

    return mlx_hook(solve, bail=erase_hook)


def _flatten_hook(numpy: Callable[..., Type] | None) -> Callable[..., Type]:
    """`x.flatten()`: NumPy's; with `start_axis` or `end_axis`, MLX's own (`flatten_hook`)."""
    solved = mlx_hook(numpy, bail=erase_hook)

    def hook(ctx: MethodContext) -> Type:
        if any(types for types in ctx.arg_types):
            return flatten_hook(ctx)
        return solved(ctx)

    return hook


def _scalar_dtype_name(tp: Type) -> str | None:
    """MLX's default dtype for a Python scalar `tp` (bool, int, float, complex), else None."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    if not isinstance(proper, Instance):
        return None
    return {
        "builtins.bool": "numpy.bool",
        "builtins.int": "numpy.int32",
        "builtins.float": "numpy.float32",
        "builtins.complex": "numpy.complex64",
    }.get(proper.type.fullname)


def _round_hook(numpy: Callable[..., Type]) -> Callable[..., Type]:
    """`mx.round(x)`, `x.round()`: a bool array comes back as it is, where NumPy answers float16."""

    def solved(ctx: FunctionContext | MethodContext) -> Type:
        types = [ctx.type] if isinstance(ctx, MethodContext) else [tp for group in ctx.arg_types for tp in group]
        given = types[0] if types else None
        parts = None if given is None else _parts_or_unpack(given)
        if given is not None and parts is not None and _dtype_fullname(parts[1]) in ("numpy.bool", "numpy.bool_"):
            return given
        return numpy(ctx)

    return solved


def _full_hook(numpy: Callable[..., Type]) -> Callable[..., Type]:
    """`mx.full(shape, vals)`: map `vals` -> `fill_value` and supply MLX's scalar dtype when stubs omit it."""
    renamed = _rename_args(numpy, _ARG_RENAMES["full"])

    def solved(ctx: FunctionContext) -> Type:
        result = renamed(ctx)
        proper = get_proper_type(result)
        if _names_dtype(ctx) or not isinstance(proper, Instance) or len(proper.args) != 2:
            return result
        if _dtype_fullname(proper.args[1]) is not None:
            return result
        vals = next(
            (types[0] for name, types in zip(ctx.callee_arg_names, ctx.arg_types) if name == "vals" and types),
            None,
        )
        made = None if vals is None else _scalar_dtype_name(vals)
        dtype = None if made is None else _construct_dtype(ctx, made)
        return result if dtype is None else proper.copy_modified(args=[proper.args[0], dtype])

    return solved


def _arange_hook(numpy: Callable[..., Type]) -> Callable[..., Type]:
    """`mx.arange(stop)`: MLX's overload of one bound names it `stop`, where NumPy's leaves it unnamed.

    NumPy's solver reads a named `stop` as the second bound, so the lone
    bound is passed to it unnamed. `mx.arange(stop, step=k)` of ints is
    `ceil(stop / k)` int32s.
    """

    def solved(ctx: FunctionContext) -> Type:
        names = list(ctx.callee_arg_names)
        if names and names[0] == "stop":
            step_idx = names.index("step") if "step" in names else -1
            if step_idx >= 0 and ctx.arg_types[step_idx]:
                if _is_none_type(ctx.arg_types[step_idx][0]):
                    ctx = ctx._replace(
                        arg_types=[[] if i == step_idx else g for i, g in enumerate(ctx.arg_types)],
                        arg_kinds=[[] if i == step_idx else g for i, g in enumerate(ctx.arg_kinds)],
                        arg_names=[[] if i == step_idx else g for i, g in enumerate(ctx.arg_names)],
                        args=[[] if i == step_idx else g for i, g in enumerate(ctx.args)],
                    )
                else:
                    stop = _int_arg(ctx, "stop", 0, _UNREAD)
                    step = _int_arg(ctx, "step", step_idx, _UNREAD)
                    if isinstance(step, int) and step == 0:
                        ctx.api.fail("mx.arange step must be nonzero", ctx.context, code=NUMTY_SHAPE)
                        return AnyType(TypeOfAny.from_error)
                    dtype = None if _names_dtype(ctx) else _dtype_named(ctx, "numpy.int32")
                    if not isinstance(stop, int) or not isinstance(step, int) or dtype is None:
                        return ctx.default_return_type
                    with mlx_mode():
                        made = _mlx_array(ctx, [len(range(0, stop, step))], dtype)
                    return ctx.default_return_type if made is None else made
            ctx = ctx._replace(callee_arg_names=[None, *names[1:]])
        result = numpy(ctx)
        proper = get_proper_type(result)
        if _names_dtype(ctx) or not isinstance(proper, Instance) or len(proper.args) != 2:
            return result
        if _dtype_fullname(proper.args[1]) is not None:
            return result
        # MLX's stubs type the result `array`, so NumPy's solver finds no
        # dtype: Python ints give int32, a Python float float32.
        kinds = set()
        for types in ctx.arg_types:
            for tp in types:
                bound = get_proper_type(tp)
                if isinstance(bound, NoneType):
                    continue
                if isinstance(bound, LiteralType):
                    bound = bound.fallback
                kinds.add(bound.type.fullname if isinstance(bound, Instance) else None)
        made = {frozenset({"builtins.int"}): "numpy.int32", frozenset({"builtins.float"}): "numpy.float32"}.get(
            frozenset(kinds)
        )
        if made is None and kinds == {"builtins.int", "builtins.float"}:
            made = "numpy.float32"
        dtype = None if made is None else _construct_dtype(ctx, made)
        return result if dtype is None else proper.copy_modified(args=[proper.args[0], dtype])

    return solved


# The products whose element types MLX has its own rule for: all but
# `vecdot` take floats only, and `vecdot` adds small integers in 32 bits.
_PRODUCTS = {
    "matmul": "matmul", "__matmul__": "matmul", "inner": "inner", "tensordot": "tensordot", "vecdot": "vecdot",
}


def _in_dtype(ctx: Any, tp: Type, name: str | None) -> Type:
    """An array type with another dtype, by its numpy name (`int32`), None for not known.

    Another type is returned as it is.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != MLX_ARRAY_FULLNAME or len(proper.args) != 2:
        return tp
    if name is None:
        return proper.copy_modified(args=[proper.args[0], AnyType(TypeOfAny.special_form)])
    if _dtype_fullname(proper.args[1]) == "numpy." + name:
        return tp
    dtype = _dtype_named(ctx, "numpy." + name)
    return tp if dtype is None else proper.copy_modified(args=[proper.args[0], dtype])


def _product_guard(op: str, hook: Callable[..., Type]) -> Callable[..., Type]:
    """A product of two arrays: in the dtype MLX gives, and reported where MLX has no loop for the element types."""

    def solved(ctx: FunctionContext | MethodContext) -> Type:
        operands: list[Type] = [ctx.type] if isinstance(ctx, MethodContext) else []
        operands += [tp for types in ctx.arg_types[:2] for tp in types[:1]]
        names = []
        with mlx_mode():  # `numty.mlx.Array` reads as an array inside
            for tp in operands[:2]:
                parts = _parts_or_unpack(tp)
                name = None if parts is None else _dtype_fullname(parts[1])
                if name is None or not name.startswith("numpy."):
                    return hook(ctx)
                names.append(name[len("numpy."):])
            answer = LIB.facade().product_dtype(op, *names) if len(names) == 2 else None
        if answer is not None and isinstance(answer, Refused):
            ctx.api.fail(f"MLX's {op} takes floats only: {names[0]} and {names[1]}", ctx.context, code=NUMTY_SHAPE)
            return AnyType(TypeOfAny.from_error)
        result = hook(ctx)
        return _in_dtype(ctx, result, answer.value) if isinstance(answer, Known) else result

    return solved


def _einsum_summed(subscripts: str) -> dict[str, int]:
    """The letters an einsum subscript sums over, each with the number of operands it is in."""
    lhs, sep, rhs = subscripts.replace(" ", "").partition("->")
    inputs = lhs.split(",")
    seen_in: dict[str, int] = {}
    for term in inputs:
        for ch in {c for c in term if c.isalpha()}:
            seen_in[ch] = seen_in.get(ch, 0) + 1
    if sep:
        out = {c for c in rhs if c.isalpha()}
    else:
        total: dict[str, int] = {}
        for term in inputs:
            for c in term:
                if c.isalpha():
                    total[c] = total.get(c, 0) + 1
        out = {c for c, count in total.items() if count == 1}
    return {ch: count for ch, count in seen_in.items() if ch not in out}


def _einsum_contracts(subscripts: str) -> bool:
    """Whether an einsum subscript contracts an index across multiple operands."""
    return any(count >= 2 for count in _einsum_summed(subscripts).values())


def _summed_dtype(ctx: FunctionContext, result: Type, subscripts: str, operands: list[Type]) -> Type:
    """An einsum that sums over a letter, in the dtype MLX's `sum` gives: int8 is added up in int32.

    MLX adds up an operand's own letters before the product or after it,
    in an order of its choice: int8 and uint8 give int64 one way and
    int32 the other. The dtype is claimed where both ways give one.
    """
    with mlx_mode():
        held = [_parts_or_unpack(tp) for tp in operands]
        names = [None if parts is None else _dtype_fullname(parts[1]) for parts in held]
    given = [name for name in names if name is not None]
    if len(given) < len(names):
        return _in_dtype(ctx, result, None)
    if any(name.startswith(("numpy.float", "numpy.complex")) for name in given):
        return result
    letters = _einsum_summed(subscripts).keys()
    summed = [bool(letters & set(term)) for term in subscripts.partition("->")[0].split(",")]
    return _in_dtype(ctx, result, _sum_of_product(given, summed))


def _sum_of_product(names: list[str], summed: list[bool]) -> str | None:
    """The dtype of a product of integer arrays summed over letters of the `summed` ones, None where it is not known."""
    with mlx_mode():
        def total(name: str | None) -> str | None:
            answer = None if name is None else LIB.facade().reduce_dtype("sum", name[len("numpy."):])
            return "numpy." + answer.value if isinstance(answer, Known) else None

        if len(set(names)) == 1:
            found = {total(names[0])}
        elif len(names) == 2:
            first = [total(name) if own else name for name, own in zip(names, summed)]
            later: list[tuple[str | None, str | None]] = [(names[0], names[1])]
            if all(summed):
                later += [(first[0], names[1]), (names[0], first[1])]
            found = {_promoted(first[0], first[1]), *(total(_promoted(*pair)) for pair in later)}
        else:
            found = {None}
    name = found.pop()
    return None if found or name is None else name[len("numpy."):]


def _promoted(a: str | None, b: str | None) -> str | None:
    return None if a is None or b is None else _promote_strong(a, b)


def _einsum_guard(hook: Callable[..., Type]) -> Callable[..., Type]:
    """MLX implements multi-operand einsum contractions with matmul, which takes floats/complex only."""

    def solved(ctx: FunctionContext) -> Type:
        sub_expr = ctx.args[0][0] if ctx.args and ctx.args[0] else None
        operands = ctx.arg_types[1] if len(ctx.arg_types) >= 2 else []
        if isinstance(sub_expr, StrExpr) and not _einsum_contracts(sub_expr.value) and _einsum_summed(sub_expr.value):
            return _summed_dtype(ctx, hook(ctx), sub_expr.value, operands)
        if not isinstance(sub_expr, StrExpr) or len(operands) < 2 or not _einsum_contracts(sub_expr.value):
            return hook(ctx)
        names: list[str] = []
        with mlx_mode():
            for tp in operands:
                parts = _parts_or_unpack(tp)
                name = None if parts is None else _dtype_fullname(parts[1])
                if name is None or not name.startswith("numpy."):
                    return hook(ctx)
                names.append(name[len("numpy."):])
        if all(not name.startswith(("float", "complex")) for name in names):
            ctx.api.fail(
                f"MLX's einsum takes floats only when contracting: {', '.join(names)}", ctx.context, code=NUMTY_SHAPE
            )
            return AnyType(TypeOfAny.from_error)
        return hook(ctx)

    return solved


# --- Calls NumPy's solvers answer differently or not at all, solved here by MLX's rules. ---

_UNREAD = object()


def _int_arg(ctx: Any, label: str, index: int, default: Any) -> Any:
    """A literal int argument; `default` when not given, `_UNREAD` when not a literal."""
    given = _named_arg(ctx, label, index)
    if given is None or _is_none_type(given[0]):
        return default
    found = _literal_ints(given[0], 1, None)
    return _UNREAD if found is None else found[0]


def _operand(ctx: Any, index: int = 0) -> tuple[list[int | Type], Type] | None:
    """The axes and dtype of the array a call reads: a method's receiver, else its argument at `index`."""
    if isinstance(ctx, MethodContext):
        tp: Type | None = ctx.type
    else:
        given = None if index >= len(ctx.arg_types) or not ctx.arg_types[index] else ctx.arg_types[index][0]
        tp = given
    if tp is None:
        return None
    parts = _parts_or_unpack(tp)
    if parts is None or any(isinstance(d, UnpackType) for d in parts[0]):
        return None
    return list(parts[0]), parts[1]


def _axis(axis: Any, rank: int) -> int | None:
    if not isinstance(axis, int) or not -rank <= axis < rank:
        return None
    return axis % rank


def searchsorted_hook(ctx: FunctionContext) -> Type:
    """`mx.searchsorted(sorted, values)`: positions shaped as `values`, uint32; `sorted` must be 1-D."""
    with mlx_mode():
        sorted_seq = _operand(ctx, 0)
        if sorted_seq is not None and len(sorted_seq[0]) != 1:
            ctx.api.fail(
                f"mx.searchsorted sorted sequence must be 1-D, got shape {_dims_str(sorted_seq[0])}",
                ctx.context, code=NUMTY_SHAPE,
            )
            return AnyType(TypeOfAny.from_error)
        values = _operand(ctx, 1)
        dtype = _dtype_named(ctx, "numpy.uint32")
        if values is None or dtype is None:
            return erase_hook(ctx)
        return _solved(ctx, _mlx_array(ctx, values[0], dtype))


def flatten_hook(ctx: Any) -> Type:
    """`mx.flatten(a, start_axis, end_axis)` and `a.flatten(...)`: the axes from start to end, inclusive, as one."""
    shift = 0 if isinstance(ctx, MethodContext) else 1
    with mlx_mode():
        parts = _operand(ctx)
        if parts is None:
            return erase_hook(ctx)
        dims, dtype = parts
        if not dims:
            return _solved(ctx, _mlx_array(ctx, [1], dtype))
        start = _axis(_int_arg(ctx, "start_axis", shift, 0), len(dims))
        end = _axis(_int_arg(ctx, "end_axis", shift + 1, -1), len(dims))
        if start is None or end is None or start > end:
            return erase_hook(ctx)
        merged = dims[start:end + 1]
        if len(merged) == 1:
            size: int | Type = merged[0]
        elif all(isinstance(d, int) for d in merged):
            size = math.prod(cast("list[int]", merged))
        else:
            return erase_hook(ctx)
        return _solved(ctx, _mlx_array(ctx, [*dims[:start], size, *dims[end + 1:]], dtype))


def topk_hook(ctx: FunctionContext) -> Type:
    """`mx.topk(a, k, axis=-1)`: the axis is `k` long; `axis=None` flattens first."""
    with mlx_mode():
        parts = _operand(ctx)
        k = _int_arg(ctx, "k", 1, _UNREAD)
        given_axis = _named_arg(ctx, "axis", 2)
        if parts is None or not isinstance(k, int):
            return erase_hook(ctx)
        dims, dtype = parts
        if k < 0:
            ctx.api.fail(f"mx.topk k must be non-negative, got {k}", ctx.context, code=NUMTY_SHAPE)
            return AnyType(TypeOfAny.from_error)
        if given_axis is not None and _is_none_type(given_axis[0]):
            if all(isinstance(d, int) for d in dims):
                total = math.prod(cast("list[int]", dims))
                if k > total:
                    ctx.api.fail(
                        f"mx.topk k={k} exceeds array size {total} (shape {_dims_str(dims)})",
                        ctx.context, code=NUMTY_SHAPE,
                    )
                    return AnyType(TypeOfAny.from_error)
            return _solved(ctx, _mlx_array(ctx, [k], dtype))
        axis = _axis(_int_arg(ctx, "axis", 2, -1), len(dims))
        if axis is None:
            return erase_hook(ctx)
        size = _dim_value(_dim_to_type(ctx, dims[axis])) if not isinstance(dims[axis], int) else dims[axis]
        if isinstance(size, int) and k > size:
            ctx.api.fail(
                f"mx.topk k={k} exceeds axis {axis} size {size} (shape {_dims_str(dims)})",
                ctx.context, code=NUMTY_SHAPE,
            )
            return AnyType(TypeOfAny.from_error)
        return _solved(ctx, _mlx_array(ctx, [*dims[:axis], k, *dims[axis + 1:]], dtype))


def _int_list(expr: Any) -> list[int] | None:
    """The ints of a list or tuple written as literals, as `[1, 3]`."""
    if not isinstance(expr, (ListExpr, TupleExpr)):
        return None
    found = []
    for item in expr.items:
        if isinstance(item, IntExpr):
            found.append(item.value)
        elif isinstance(item, UnaryExpr) and item.op == "-" and isinstance(item.expr, IntExpr):
            found.append(-item.expr.value)
        else:
            return None
    return found


def split_hook(numpy: Callable[..., Type] | None) -> Callable[[FunctionContext], Type]:
    """`mx.split(a, [1, 3], axis)`: a list of the pieces between the indices, where they are all one shape.

    A count of pieces is NumPy's. Pieces of different shapes leave the list unknown.
    """
    solved = mlx_hook(numpy, bail=erase_hook)

    def hook(ctx: FunctionContext) -> Type:
        given = _named_arg(ctx, "indices_or_sections", 1)
        indices = None if given is None else _int_list(given[1])
        if indices is None:
            return solved(ctx)
        with mlx_mode():
            parts = _operand(ctx)
            if parts is None:
                return erase_hook(ctx)
            dims, dtype = parts
            axis = _axis(_int_arg(ctx, "axis", 2, 0), len(dims))
            if axis is None or not isinstance(dims[axis], int):
                return erase_hook(ctx)
            length = cast(int, dims[axis])
            pieces = []
            bounds = [0, *indices, length]
            for lo, hi in zip(bounds, bounds[1:], strict=False):
                size = len(range(length)[slice(lo, hi)])
                made = _mlx_array(ctx, [*dims[:axis], size, *dims[axis + 1:]], dtype)
                if made is None:
                    return erase_hook(ctx)
                pieces.append(made)
            if len({str(piece) for piece in pieces}) != 1:
                return erase_hook(ctx)
            return ctx.api.named_generic_type("builtins.list", [pieces[0]])

    return hook


def _float_parts(ctx: Any) -> tuple[list[int | Type], Type] | None:
    parts = _operand(ctx)
    if parts is None or _dtype_fullname(parts[1]) not in ("numpy.float32", "numpy.float16", "numpy.float64"):
        return None
    return parts


def linalg_hook(name: str) -> Callable[[FunctionContext], Type]:
    """`mx.linalg.inv`, `cholesky` (shape kept) and `pinv` (last two axes swapped), of float32/float64.

    MLX restricts these decompositions to float32/float64 and requires square matrices for `inv` and `cholesky`.
    """

    def hook(ctx: FunctionContext) -> Type:
        with mlx_mode():
            parts = _operand(ctx)
            if parts is None:
                return erase_hook(ctx)
            dims, dtype = parts
            dt_name = _dtype_fullname(dtype)
            if dt_name is None:
                return erase_hook(ctx)
            if dt_name not in ("numpy.float32", "numpy.float64"):
                ctx.api.fail(
                    f"mx.linalg.{name} takes float32 or float64, got {dt_name.removeprefix('numpy.')}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if len(dims) < 2:
                ctx.api.fail(
                    f"mx.linalg.{name} takes matrices of at least 2 axes, got shape {_dims_str(dims)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            rows, cols = dims[-2], dims[-1]
            if name == "pinv":
                return _solved(ctx, _mlx_array(ctx, [*dims[:-2], cols, rows], dtype))
            if isinstance(rows, int) and isinstance(cols, int) and rows != cols:
                ctx.api.fail(
                    f"mx.linalg.{name} takes square matrices: got shape {_dims_str(dims)}", ctx.context,
                    code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            return _solved(ctx, _mlx_array(ctx, dims, dtype))

    return hook


def norm_hook(ctx: FunctionContext) -> Type:
    """`mx.linalg.norm(a)` with no `ord`, `axis` or `keepdims`: a 0-d array of `a`'s float dtype."""
    if any(_named_arg(ctx, label, index) is not None for index, label in ((1, "ord"), (2, "axis"), (3, "keepdims"))):
        return erase_hook(ctx)
    with mlx_mode():
        parts = _float_parts(ctx)
        return erase_hook(ctx) if parts is None else _solved(ctx, _mlx_array(ctx, [], parts[1]))


def fft_hook(name: str) -> Callable[[FunctionContext], Type]:
    """`mx.fft.fft`/`ifft` (complex64), `rfft` (axis `n // 2 + 1`), `irfft` (`n` if given else `2 * (axis - 1)`)."""

    def hook(ctx: FunctionContext) -> Type:
        with mlx_mode():
            parts = _operand(ctx)
            if parts is None or not parts[0]:
                return erase_hook(ctx)
            dims, kind = parts
            source = _dtype_fullname(kind) or ""
            if name == "rfft" and not source.startswith(("numpy.float", "numpy.int", "numpy.uint", "numpy.bool")):
                return erase_hook(ctx)
            axis = _axis(_int_arg(ctx, "axis", 2, -1), len(dims))
            n = _int_arg(ctx, "n", 1, None)
            if axis is None or n is _UNREAD:
                return erase_hook(ctx)
            if name == "rfft":
                base = dims[axis] if n is None else n
                if not isinstance(base, int):
                    return erase_hook(ctx)
                if base <= 0:
                    ctx.api.fail(f"mx.fft.rfft input size must be positive, got {base}", ctx.context, code=NUMTY_SHAPE)
                    return AnyType(TypeOfAny.from_error)
                size: int | Type = base // 2 + 1
            elif name == "irfft":
                if n is not None:
                    size = n
                else:
                    if not isinstance(dims[axis], int):
                        return erase_hook(ctx)
                    size = 2 * (cast(int, dims[axis]) - 1)
                if isinstance(size, int) and size <= 0:
                    ctx.api.fail(
                        f"mx.fft.irfft output size must be positive, got {size}", ctx.context, code=NUMTY_SHAPE
                    )
                    return AnyType(TypeOfAny.from_error)
            else:
                size = dims[axis] if n is None else n
                if isinstance(size, int) and size <= 0:
                    ctx.api.fail(
                        f"mx.fft.{name} output size must be positive, got {size}", ctx.context, code=NUMTY_SHAPE
                    )
                    return AnyType(TypeOfAny.from_error)
            dtype = _dtype_named(ctx, "numpy.float32" if name == "irfft" else "numpy.complex64")
            if dtype is None:
                return erase_hook(ctx)
            return _solved(ctx, _mlx_array(ctx, [*dims[:axis], size, *dims[axis + 1:]], dtype))

    return hook


_MLX_OWN_FUNCTIONS: dict[str, Callable[[FunctionContext], Type]] = {
    "mlx.core.searchsorted": searchsorted_hook,
    "mlx.core.flatten": flatten_hook,
    "mlx.core.topk": topk_hook,
    "mlx.core.linalg.norm": norm_hook,
    **{f"mlx.core.linalg.{name}": linalg_hook(name) for name in ("inv", "cholesky", "pinv")},
    **{f"mlx.core.fft.{name}": fft_hook(name) for name in ("fft", "ifft", "rfft", "irfft")},
}


class MlxRouter:
    """Which solver answers each `mlx.core` name.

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

    def _numpy(self, numpy_name: str) -> Callable[..., Type] | None:
        canonical = self._numpy_fullname("numpy." + numpy_name)
        return None if canonical is None else self._function_hook(canonical)

    def _solver(self, fullname: str) -> Callable[..., Type] | None:
        if fullname.startswith(MLX_RANDOM):
            if fullname[len(MLX_RANDOM):] not in MLX_SAMPLERS:
                return None
            zeros = self._numpy("zeros")
            sampler = random_hook(zeros)
            return None if sampler is None else mlx_hook(constructor_hook(sampler, keeps_dtype=False))
        if not fullname.startswith(MLX_CORE) or fullname.count(".") != 2:
            return None
        short = fullname[len(MLX_CORE):]
        ufunc = MLX_UFUNC_RENAMES.get(short, short)
        if ufunc in JAX_UFUNC_FUNCTIONS:
            solved = mlx_hook(self._ufunc_hook(ufunc))
            return _product_guard(_PRODUCTS[short], solved) if short in _PRODUCTS else solved
        if short in MLX_FLOAT_KEEPS:
            return mlx_hook(activation_hook)
        numpy_name = MLX_RENAMES.get(short, short if short in MLX_FUNCTIONS else None)
        if numpy_name is None:
            return None
        hook = self._numpy(numpy_name)
        if hook is None:
            return None
        if short == "arange":
            hook = _arange_hook(hook)
        elif short == "full":
            hook = _full_hook(hook)
        elif short in _ARG_RENAMES:
            hook = _rename_args(hook, _ARG_RENAMES[short])
        elif short == "round":
            hook = _round_hook(hook)
        solved = mlx_hook(constructor_hook(hook) if short in _CONSTRUCTORS else hook)
        if short == "einsum":
            return _einsum_guard(solved)
        return _product_guard(_PRODUCTS[short], solved) if short in _PRODUCTS else solved

    def function(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an `mlx.core` function: a solver's, else the stubs' type made to fit a head."""
        if fullname in _MLX_OWN_FUNCTIONS:
            return _MLX_OWN_FUNCTIONS[fullname]
        if fullname in MAPS:
            return partial(mapped_function_hook, flavor=MLX)
        if fullname == MLX_CORE + "split":
            return split_hook(self._numpy("split"))
        return self._solver(fullname) or widen_hook

    def method(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a method of an MLX array."""
        for prefix in (MLX_CARRIER_METHOD, MLX_METHOD):
            if fullname.startswith(prefix):
                short = fullname[len(prefix):]
                break
        else:
            return widen_hook
        ufunc = MLX_METHOD_UFUNCS.get(short)
        if ufunc is not None:
            return _method_ufunc_hook(ufunc)
        if short == "flatten":
            return _flatten_hook(self._method_hook("numpy.ndarray.flatten"))
        if short in MLX_METHODS:
            hook = self._method_hook("numpy.ndarray." + short)
            solved = mlx_hook(_round_hook(hook) if hook is not None and short == "round" else hook, bail=erase_hook)
            return _product_guard(_PRODUCTS[short], solved) if short in _PRODUCTS else solved
        return erase_hook

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an attribute `mlx.core.array` declares."""
        if not fullname.startswith(MLX_METHOD):
            return widen_hook
        twin = MLX_ATTRIBUTES.get(fullname[len(MLX_METHOD):])
        if twin is not None:
            return mlx_hook(self._attribute_hook(twin), bail=erase_hook)
        return widen_hook


# The names a user writes the MLX array type by.
MLX_ARRAY_NAMES = frozenset({MLX_BASE_FULLNAME})


def mlx_annotation_hook(ctx: Any) -> Type:
    """`mx.array` written in an annotation: `numty.mlx.Array[Any, Any]`.

    A function declared `-> mx.array` returns an array of which nothing
    is known. Read as the plain class, mypy refuses its result where a
    head is declared. Only in a file that imports MLX (the file then
    depends on `numty.mlx`, `get_additional_deps`), and not in MLX's own
    modules, where `array` is the class itself.
    """
    analyzer = ctx.api
    semanal = getattr(analyzer, "api", None)
    plain = analyzer.named_type(MLX_BASE_FULLNAME, [], ctx.context.line, ctx.context.column)
    if ctx.type.args or not file_imports(semanal, imports_mlx):
        return plain
    made = unknown_array(semanal, MLX)
    return plain if made is None else made
