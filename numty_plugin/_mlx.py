"""_mlx.py — MLX calls through the solvers written for NumPy.

`mlx.core` keeps most of NumPy's names and arguments (`axis=`,
`keepdims=`), and shaperules answers for MLX under NumPy's rule names
(`shaperules.library("mlx")`). So an MLX call is solved by the hook of
the NumPy function it means, run in MLX mode (`_library`): the rules and
the element types are MLX's, and `numty.mlx.Array` reads as an array.

A few names differ: `mx.max` is NumPy's `amax`, `mx.radians` its
`deg2rad`, `mx.abs` its `absolute`. MLX's default float is float32 and
its default int is int32, where NumPy's solvers answer float64 and int64
for a constructor given no dtype: `as_mlx` makes those MLX's.

Only the names listed here are solved. Every other `mlx.core` function
keeps the type of MLX's stubs, `mlx.core.array`, which says nothing and
so reports nothing.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mypy.nodes import Import, ImportAll, ImportBase, ImportFrom, StrExpr
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeAliasType, TypeOfAny, UnionType, get_proper_type,
)

from shaperules import Refused

from ._broadcast import _ufunc_types
from ._errors import NUMTY_SHAPE
from ._jax import (
    JAX_ATTRIBUTES, JAX_UFUNC_FUNCTIONS, MLX, activation_hook, flavored_hook, random_hook, unknown_array, widened,
)
from ._jax import MLX_MODULE as MLX_MODULE
from ._library import LIB, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, NDARRAY_FULLNAME, mlx_mode
from ._reshape import _construct_dtype, _dtype_fullname
from ._types import _parts_or_unpack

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
# no dtype is named: MLX makes float32 and int32 there.
_CONSTRUCTORS = frozenset({"zeros", "ones", "full", "eye", "identity", "arange", "linspace", "array", "asarray", "tri"})
_NARROW = {"numpy.float64": "numpy.float32", "numpy.int64": "numpy.int32", "numpy.complex128": "numpy.complex64"}
# MLX downcasts foreign (NumPy) float64/complex128 arrays to 32-bit, while keeping int64.
_NARROW_FOREIGN = {"numpy.float64": "numpy.float32", "numpy.complex128": "numpy.complex64"}
# MLX formal argument names that differ from NumPy's.
_ARG_RENAMES: dict[str, dict[str, str]] = {
    "full": {"vals": "fill_value"},
    "repeat": {"array": "a"},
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


def constructor_hook(hook: Callable[..., Type]) -> Callable[..., Type]:
    """A constructor: NumPy's answer, with MLX's default float and int where no dtype is named."""

    def solved(ctx: FunctionContext) -> Type:
        result = hook(ctx)
        if result is ctx.default_return_type or _names_dtype(ctx):
            return result
        source = _array_source(ctx)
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
    """`x.flatten()`: NumPy's; with `start_axis` or `end_axis`, not solved."""
    solved = mlx_hook(numpy, bail=erase_hook)

    def hook(ctx: MethodContext) -> Type:
        if any(types for types in ctx.arg_types):
            return erase_hook(ctx)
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
    bound is passed to it unnamed. `mx.arange(stop, step)` is not solved.
    """

    def solved(ctx: FunctionContext) -> Type:
        names = list(ctx.callee_arg_names)
        if names and names[0] == "stop":
            if "step" in names and ctx.arg_types[names.index("step")]:
                return ctx.default_return_type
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


# The products MLX takes for floats only: an integer or bool operand is refused.
_PRODUCTS = {"matmul": "matmul", "__matmul__": "matmul", "inner": "inner", "tensordot": "tensordot"}


def _product_guard(op: str, hook: Callable[..., Type]) -> Callable[..., Type]:
    """A product of two arrays whose element types MLX has no loop for: reported, as MLX raises."""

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
        if answer is not None:
            if isinstance(answer, Refused):
                ctx.api.fail(f"MLX's {op} takes floats only: {names[0]} and {names[1]}", ctx.context, code=NUMTY_SHAPE)
                return AnyType(TypeOfAny.from_error)
        return hook(ctx)

    return solved


def _einsum_contracts(subscripts: str) -> bool:
    """Whether an einsum subscript contracts an index across multiple operands."""
    lhs, sep, rhs = subscripts.replace(" ", "").partition("->")
    inputs = lhs.split(",")
    if len(inputs) < 2:
        return False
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
    return any(count >= 2 and ch not in out for ch, count in seen_in.items())


def _einsum_guard(hook: Callable[..., Type]) -> Callable[..., Type]:
    """MLX implements multi-operand einsum contractions with matmul, which takes floats/complex only."""

    def solved(ctx: FunctionContext) -> Type:
        sub_expr = ctx.args[0][0] if ctx.args and ctx.args[0] else None
        operands = ctx.arg_types[1] if len(ctx.arg_types) >= 2 else []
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


class MlxRouter:
    """Which solver answers each MLX name.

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
            return None if sampler is None else mlx_hook(constructor_hook(sampler))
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
        solved = mlx_hook(constructor_hook(hook) if short in _CONSTRUCTORS else hook)
        if short == "einsum":
            return _einsum_guard(solved)
        return _product_guard(_PRODUCTS[short], solved) if short in _PRODUCTS else solved

    def function(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an MLX function: a solver's, else the stubs' type made to fit a head."""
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
            solved = mlx_hook(self._method_hook("numpy.ndarray." + short), bail=erase_hook)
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
    module = getattr(semanal, "cur_mod_id", "")
    if ctx.type.args or module not in LIB.mlx_files:
        return plain
    made = unknown_array(semanal, MLX)
    return plain if made is None else made
