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
from typing import Any, cast

from mypy.nodes import (
    ARG_POS,
    Import,
    ImportAll,
    ImportBase,
    ImportFrom,
    IntExpr,
    ListExpr,
    StrExpr,
    TupleExpr,
    TypeInfo,
    UnaryExpr,
)
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeAliasType, TypeOfAny, UnionType, UnpackType,
    get_proper_type,
)

from shaperules import Refused

from ._broadcast import _ufunc_types
from ._errors import NUMTY_SHAPE
from ._spatial import spatial_out_dim
from ._jax import (
    JAX_ATTRIBUTES, JAX_UFUNC_FUNCTIONS, MLX, _carrier, activation_hook, flavored_hook, random_hook, unknown_array,
    widened,
)
from ._jax import MLX_MODULE as MLX_MODULE
from ._torch_layers import _axis_of, _carrier_args, _check_axis_dim, _dim_to_type, _dim_type_arg, _named_arg
from ._library import LIB, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, NDARRAY_FULLNAME, mlx_mode
from ._reshape import _construct_dtype, _dtype_fullname, _is_none_type
from ._types import _dim_value, _dims_str, _parts_or_unpack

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
            if "step" in names and ctx.arg_types[names.index("step")]:
                stop, step = _int_arg(ctx, "stop", 0, _UNREAD), _int_arg(ctx, "step", names.index("step"), _UNREAD)
                dtype = None if _names_dtype(ctx) else _dtype_named(ctx, "numpy.int32")
                if not isinstance(stop, int) or not isinstance(step, int) or step == 0 or dtype is None:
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


# ---------------------------------------------------------------------------
# mlx.nn layers
# ---------------------------------------------------------------------------

MLX_LINEAR_FULLNAME = MLX_MODULE + ".Linear"
_MLX_NN_LINEAR = "mlx.nn.layers.linear.Linear"
_MLX_ACTIVATIONS = "mlx.nn.layers.activations."
# `nn.relu(x)` and the rest: a float array comes back with its shape and dtype.
MLX_NN_FUNCTIONS = frozenset({
    "sigmoid", "relu", "relu2", "relu6", "leaky_relu", "log_softmax", "elu", "softmax", "softplus", "softsign",
    "softshrink", "celu", "silu", "log_sigmoid", "gelu", "gelu_approx", "gelu_fast_approx", "selu", "mish",
    "hardswish", "hard_tanh", "hard_shrink", "tanh",
})
# The layers `nn.ReLU()` and the rest, whose call is the function's.
MLX_NN_ACTIVATIONS = frozenset({
    "Sigmoid", "ReLU", "ReLU2", "ReLU6", "LeakyReLU", "LogSoftmax", "ELU", "Softmax", "Softplus", "Softsign",
    "Softshrink", "CELU", "SiLU", "LogSigmoid", "GELU", "SELU", "Mish", "Hardswish", "HardTanh", "HardShrink", "Tanh",
})


def _mlx_layer(api: Any, name: str, args: list[Type]) -> Instance | None:
    """`numty.mlx.<name>[*args]`, or None when `numty.mlx` is not in the build."""
    modules = getattr(api, "modules", None)
    module = modules.get(MLX_MODULE) if modules is not None else None
    sym = module.names.get(name) if module is not None else None
    info = sym.node if sym is not None else None
    return Instance(info, args) if isinstance(info, TypeInfo) else None


def linear_init_hook(ctx: FunctionContext) -> Type:
    """`nn.Linear(input_dims, output_dims)`: `numty.mlx.Linear[input_dims, output_dims]`."""
    in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "input_dims", 0), layer="Linear", label="input_dims", index=0)
    out_tp, ok_out = _dim_type_arg(
        ctx, _named_arg(ctx, "output_dims", 1), layer="Linear", label="output_dims", index=1
    )
    made = _mlx_layer(ctx.api, "Linear", [in_tp, out_tp]) if ok_in and ok_out else None
    return ctx.default_return_type if made is None else made


def linear_call_hook(ctx: MethodContext) -> Type:
    """`layer(x)`: the last axis of `x` must be the layer's input size, and becomes its output size."""
    args = _carrier_args(ctx.type, MLX_LINEAR_FULLNAME, 2)
    given = _named_arg(ctx, "x", 0)
    if args is None or given is None:
        return erase_hook(ctx)
    in_tp, out_tp = args
    with mlx_mode():
        parts = _parts_or_unpack(given[0])
        if parts is None or not parts[0] or isinstance(parts[0][-1], UnpackType):
            return erase_hook(ctx)
        dims, dtype = parts
        if not _check_axis_dim(ctx, dims[-1], in_tp, layer="Linear", axis_desc="last dimension", dims=dims):
            return AnyType(TypeOfAny.from_error)
        items = [_dim_to_type(ctx, dim) for dim in [*dims[:-1], _axis_of(out_tp)]]
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        shape = TupleType(items, fallback=fallback)
        made = _carrier(ctx.api, shape, dtype, MLX)
    return erase_hook(ctx) if made is None else made


_MLX_NN_EMBEDDING = "mlx.nn.layers.embedding.Embedding"
# The norms whose one size is the last axis they normalize, by their class.
_MLX_NN_NORMS = {
    "mlx.nn.layers.normalization.LayerNorm": "LayerNorm",
    "mlx.nn.layers.normalization.RMSNorm": "RMSNorm",
    "mlx.nn.layers.normalization.GroupNorm": "GroupNorm",
    "mlx.nn.layers.normalization.BatchNorm": "BatchNorm",
}
# Each norm's constructor arguments that are sizes. The last is the size of the last axis.
_NORM_SIZES = {
    "LayerNorm": ("dims",), "RMSNorm": ("dims",), "GroupNorm": ("num_groups", "dims"), "BatchNorm": ("num_features",),
}
# Layers whose call keeps a float array's shape and dtype, as the activations do.
_MLX_SAME_SHAPE_CALLS = frozenset({
    "mlx.nn.layers.dropout.Dropout.__call__",
    "mlx.nn.layers.dropout.Dropout2d.__call__",
    "mlx.nn.layers.dropout.Dropout3d.__call__",
})


def _sizes_init(name: str, labels: tuple[str, ...]) -> Callable[[FunctionContext], Type]:
    """`nn.<name>(size, ...)`: `numty.mlx.<name>[size, ...]`, its sizes read from the arguments `labels`."""

    def hook(ctx: FunctionContext) -> Type:
        sizes = []
        for index, label in enumerate(labels):
            tp, ok = _dim_type_arg(ctx, _named_arg(ctx, label, index), layer=name, label=label, index=index)
            if not ok:
                return ctx.default_return_type
            sizes.append(tp)
        made = _mlx_layer(ctx.api, name, sizes)
        return ctx.default_return_type if made is None else made

    return hook


def _mlx_array(ctx: Any, dims: list[int | Type], dtype: Type) -> Type | None:
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return _carrier(ctx.api, TupleType([_dim_to_type(ctx, d) for d in dims], fallback=fallback), dtype, MLX)


def embedding_call_hook(ctx: MethodContext) -> Type:
    """`embed(x)` of integer positions: `x`'s shape and `dims`, float32."""
    args = _carrier_args(ctx.type, MLX_MODULE + ".Embedding", 2)
    given = _named_arg(ctx, "x", 0)
    dtype = _construct_dtype(ctx, "numpy.float32")
    if args is None or given is None or dtype is None:
        return erase_hook(ctx)
    with mlx_mode():
        parts = _parts_or_unpack(given[0])
        kind = None if parts is None else _dtype_fullname(parts[1])
        if parts is None or kind is None or not kind.startswith(("numpy.int", "numpy.uint")):
            return erase_hook(ctx)
        made = _mlx_array(ctx, [*parts[0], _axis_of(args[1])], dtype)
    return erase_hook(ctx) if made is None else made


def norm_call_hook(name: str) -> Callable[[MethodContext], Type]:
    """`norm(x)` of a float32 array: its last axis must be the norm's size, and the shape is kept."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, len(_NORM_SIZES[name]))
        given = _named_arg(ctx, "x", 0)
        if args is None or given is None:
            return erase_hook(ctx)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if parts is None or not parts[0] or isinstance(parts[0][-1], UnpackType):
                return erase_hook(ctx)
            dims, dtype = parts
            if not _check_axis_dim(ctx, dims[-1], args[-1], layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            made = _mlx_array(ctx, list(dims), dtype)
        return erase_hook(ctx) if made is None else made

    return hook


_MLX_NN_CONVS = {f"mlx.nn.layers.convolution.Conv{n}d": n for n in (1, 2, 3)}
_CONV_OPTIONS = (("kernel_size", 2, None), ("stride", 3, 1), ("padding", 4, 0), ("dilation", 5, 1))
_CONV_GROUPS = ("groups", 6, 1)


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


def _conv_init(name: str, n: int) -> Callable[[FunctionContext], Type]:
    """`nn.Conv2d(in, out, kernel_size, stride, padding, dilation)`: `numty.mlx.Conv2d[in, out, spec]`.

    The spec is a tuple of literal ints: the kernel, the stride, the padding
    and the dilation of each axis, then the groups. A size or option not written as a
    literal leaves the layer unread.
    """

    def hook(ctx: FunctionContext) -> Type:
        in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "in_channels", 0), layer=name, label="in_channels", index=0)
        out_tp, ok_out = _dim_type_arg(
            ctx, _named_arg(ctx, "out_channels", 1), layer=name, label="out_channels", index=1
        )
        spec: list[int] = []
        for label, position, default in _CONV_OPTIONS:
            given = _named_arg(ctx, label, position)
            values = _literal_ints(None if given is None else given[0], n, default)
            if values is None:
                return ctx.default_return_type
            spec += values
        label, position, default = _CONV_GROUPS
        given = _named_arg(ctx, label, position)
        groups = _literal_ints(None if given is None else given[0], 1, default)
        if groups is None:
            return ctx.default_return_type
        spec += groups
        if not ok_in or not ok_out:
            return ctx.default_return_type
        int_type = ctx.api.named_generic_type("builtins.int", [])
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec_tp = TupleType([LiteralType(v, fallback=int_type) for v in spec], fallback=fallback)
        made = _mlx_layer(ctx.api, name, [in_tp, out_tp, spec_tp])
        return ctx.default_return_type if made is None else made

    return hook


def conv_call_hook(name: str, n: int) -> Callable[[MethodContext], Type]:
    """`conv(x)` of `(batch, *spatial, in_channels)` float32: `(batch, *spatial', out_channels)`."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 3)
        given = _named_arg(ctx, "x", 0)
        spec_tp = None if args is None else get_proper_type(args[2])
        if args is None or given is None or not isinstance(spec_tp, TupleType):
            return erase_hook(ctx)
        spec = _literal_ints(spec_tp, 4 * n + 1, None)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if spec is None or parts is None or any(isinstance(d, UnpackType) for d in parts[0]):
                return erase_hook(ctx)
            dims, dtype = parts
            if len(dims) != n + 2:
                ctx.api.fail(
                    f"{name} takes an array of {n + 2} axes, (batch, {'spatial, ' * n}channels); "
                    f"got shape {_dims_str(dims)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if not _check_axis_dim(ctx, dims[-1], args[0], layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            spatial: list[int | Type] = []
            for i in range(n):
                kernel, stride, padding, dilation = (spec[k * n + i] for k in range(4))
                size, error = spatial_out_dim(ctx, dims[1 + i], kernel, stride, padding, dilation, axis_index=i)
                if error is not None:
                    ctx.api.fail(f"{name}: {error} (shape {_dims_str(dims)})", ctx.context, code=NUMTY_SHAPE)
                    return AnyType(TypeOfAny.from_error)
                if size is None:
                    return erase_hook(ctx)
                spatial.append(size)
            made = _mlx_array(ctx, [dims[0], *spatial, _axis_of(args[1])], dtype)
        return erase_hook(ctx) if made is None else made

    return hook


_MLX_NN_POOLS = {f"mlx.nn.layers.pooling.{kind}Pool{n}d": n for kind in ("Max", "Avg") for n in (1, 2, 3)}


def _pool_init(name: str, n: int) -> Callable[[FunctionContext], Type]:
    """`nn.MaxPool2d(kernel_size, stride, padding)`: `numty.mlx.MaxPool2d[spec]`; no stride is the kernel's."""

    def hook(ctx: FunctionContext) -> Type:
        kernel_arg = _named_arg(ctx, "kernel_size", 0)
        kernel = _literal_ints(None if kernel_arg is None else kernel_arg[0], n, None)
        stride_arg = _named_arg(ctx, "stride", 1)
        if stride_arg is None or _is_none_type(stride_arg[0]):
            stride = kernel
        else:
            stride = _literal_ints(stride_arg[0], n, None)
        padding_arg = _named_arg(ctx, "padding", 2)
        padding = _literal_ints(None if padding_arg is None else padding_arg[0], n, 0)
        if kernel is None or stride is None or padding is None:
            return ctx.default_return_type
        int_type = ctx.api.named_generic_type("builtins.int", [])
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec = TupleType([LiteralType(v, fallback=int_type) for v in [*kernel, *stride, *padding]], fallback=fallback)
        made = _mlx_layer(ctx.api, name, [spec])
        return ctx.default_return_type if made is None else made

    return hook


def pool_call_hook(name: str, n: int) -> Callable[[MethodContext], Type]:
    """`pool(x)` of `(batch, *spatial, channels)` float32: each spatial size pooled, the channels kept."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 1)
        given = _named_arg(ctx, "x", 0)
        spec = None if args is None else _literal_ints(args[0], 3 * n, None)
        if spec is None or given is None:
            return erase_hook(ctx)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if parts is None or len(parts[0]) != n + 2 or any(isinstance(d, UnpackType) for d in parts[0]):
                return erase_hook(ctx)
            dims, dtype = parts
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            spatial: list[int | Type] = []
            for i in range(n):
                kernel, stride, padding = (spec[k * n + i] for k in range(3))
                size, error = spatial_out_dim(ctx, dims[1 + i], kernel, stride, padding, 1, axis_index=i)
                if error is not None:
                    ctx.api.fail(f"{name}: {error} (shape {_dims_str(dims)})", ctx.context, code=NUMTY_SHAPE)
                    return AnyType(TypeOfAny.from_error)
                if size is None:
                    return erase_hook(ctx)
                spatial.append(size)
            made = _mlx_array(ctx, [dims[0], *spatial, dims[-1]], dtype)
        return erase_hook(ctx) if made is None else made

    return hook


_Dims = list[int | Type]
_ParamShape = Callable[[list[int | Type], list[int]], "_Dims | None"]


def _conv_weight(n: int) -> _ParamShape:
    """A conv's weight: `(out_channels, *kernel, in_channels // groups)`, MLX's channels-last layout."""

    def dims(sizes: list[int | Type], spec: list[int]) -> _Dims | None:
        in_size, out_size, groups = sizes[0], sizes[1], spec[-1]
        if groups == 1:
            return [out_size, *spec[:n], in_size]
        if isinstance(in_size, int) and groups > 0 and in_size % groups == 0:
            return [out_size, *spec[:n], in_size // groups]
        return None

    return dims


def _stacked(gates: int, second: int | None) -> _ParamShape:
    """A recurrent weight `(gates * hidden_size, sizes[second])`, or the bias `(gates * hidden_size,)`."""

    def dims(sizes: list[int | Type], _: list[int]) -> _Dims | None:
        hidden = sizes[1]
        if gates == 1:
            rows: int | Type = hidden
        elif isinstance(hidden, int):
            rows = gates * hidden
        else:
            return None
        return [rows] if second is None else [rows, sizes[second]]

    return dims


def _axes(*picks: int) -> _ParamShape:
    """A parameter whose axes are the layer's sizes at `picks`, in that order."""

    def dims(sizes: list[int | Type], _: list[int]) -> _Dims | None:
        return [sizes[k] for k in picks]

    return dims


_LAST = _axes(-1)
# Each layer's parameters: the carrier, the number of its sizes, and each parameter's axes from the
# sizes and the literal spec (a conv's kernel, ..., groups). Shapes are MLX's own.
_MLX_PARAMS: dict[str, tuple[str, int, dict[str, _ParamShape]]] = {
    _MLX_NN_LINEAR: ("Linear", 2, {"weight": _axes(1, 0), "bias": _axes(1)}),
    "mlx.nn.layers.embedding.Embedding": ("Embedding", 2, {"weight": _axes(0, 1)}),
    **{
        f"mlx.nn.layers.convolution.Conv{n}d": (f"Conv{n}d", 2, {"weight": _conv_weight(n), "bias": _axes(1)})
        for n in (1, 2, 3)
    },
    "mlx.nn.layers.normalization.LayerNorm": ("LayerNorm", 1, {"weight": _LAST, "bias": _LAST}),
    "mlx.nn.layers.normalization.RMSNorm": ("RMSNorm", 1, {"weight": _LAST}),
    "mlx.nn.layers.normalization.GroupNorm": ("GroupNorm", 2, {"weight": _LAST, "bias": _LAST}),
    "mlx.nn.layers.normalization.BatchNorm": (
        "BatchNorm", 1, {"weight": _LAST, "bias": _LAST, "running_mean": _LAST, "running_var": _LAST}
    ),
    "mlx.nn.layers.recurrent.RNN": ("RNN", 2, {"Wxh": _stacked(1, 0), "Whh": _stacked(1, 1), "bias": _LAST}),
    "mlx.nn.layers.recurrent.GRU": (
        "GRU", 2, {"Wx": _stacked(3, 0), "Wh": _stacked(3, 1), "b": _stacked(3, None), "bhn": _LAST}
    ),
    "mlx.nn.layers.recurrent.LSTM": (
        "LSTM", 2, {"Wx": _stacked(4, 0), "Wh": _stacked(4, 1), "bias": _stacked(4, None)}
    ),
}


def layer_param_hook(declaring: str, param: str) -> Callable[[AttributeContext], Type]:
    """`layer.weight` and the other parameters of a layer numty reads: float32 arrays shaped as MLX makes them."""
    carrier, count, params = _MLX_PARAMS[declaring]
    shape_of = params[param]
    has_spec = carrier.startswith("Conv")

    def hook(ctx: AttributeContext) -> Type:
        args = _carrier_args(ctx.type, f"{MLX_MODULE}.{carrier}", count + has_spec)
        # Only the context's `api` is read, which an attribute's context has too.
        dtype = _construct_dtype(cast("FunctionContext", ctx), "numpy.float32")
        if args is None or dtype is None:
            return widen_hook(ctx)
        spec_tp = get_proper_type(args[count]) if has_spec else None
        spec: list[int] | None = []
        if isinstance(spec_tp, TupleType):
            spec = _literal_ints(spec_tp, len(spec_tp.items), None)
        elif has_spec:
            spec = None
        dims = None if spec is None else shape_of([_axis_of(arg) for arg in args[:count]], spec)
        made = None if dims is None else _mlx_array(ctx, dims, dtype)
        return widen_hook(ctx) if made is None else made

    return hook


def layer_call_hook(fullname: str) -> Callable[[MethodContext], Type] | None:
    """The hook of `layer(x)` for an `mlx.nn` layer numty reads, by the call's name; else None."""
    if fullname == MLX_LINEAR_FULLNAME + ".__call__":
        return linear_call_hook
    if fullname == MLX_MODULE + ".Sequential.__call__":
        return sequential_call_hook
    if fullname == MLX_MODULE + ".MultiHeadAttention.__call__":
        return attention_call_hook
    for name in _MLX_NN_RECURRENT.values():
        if fullname == f"{MLX_MODULE}.{name}.__call__":
            return recurrent_call_hook(name)
    for pool, n in _MLX_NN_POOLS.items():
        if fullname == f"{MLX_MODULE}.{pool.rpartition('.')[2]}.__call__":
            return pool_call_hook(pool.rpartition(".")[2], n)
    for conv, n in _MLX_NN_CONVS.items():
        if fullname == f"{MLX_MODULE}.{conv.rpartition('.')[2]}.__call__":
            return conv_call_hook(conv.rpartition(".")[2], n)
    if fullname == MLX_MODULE + ".Embedding.__call__":
        return embedding_call_hook
    for norm in _MLX_NN_NORMS.values():
        if fullname == f"{MLX_MODULE}.{norm}.__call__":
            return norm_call_hook(norm)
    if fullname in _MLX_SAME_SHAPE_CALLS:
        return mlx_hook(activation_hook)
    if fullname.startswith(_MLX_ACTIVATIONS) and fullname.endswith(".__call__"):
        layer = fullname[len(_MLX_ACTIVATIONS):-len(".__call__")]
        return mlx_hook(activation_hook) if layer in MLX_NN_ACTIVATIONS else None
    return None


_MLX_NN_SEQUENTIAL = "mlx.nn.layers.containers.Sequential"
_MLX_NN_RECURRENT = {f"mlx.nn.layers.recurrent.{name}": name for name in ("RNN", "GRU", "LSTM")}
_MLX_NN_ATTENTION = "mlx.nn.layers.transformer.MultiHeadAttention"
# MultiHeadAttention's optional sizes: a layer that names one is not read.
_ATTENTION_OPTIONAL = ("query_input_dims", "key_input_dims", "value_input_dims", "value_dims", "value_output_dims")


def _float32_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """An MLX array's axes and dtype, where it is float32 and no axis is a run."""
    parts = _parts_or_unpack(tp)
    if parts is None or not parts[0] or any(isinstance(d, UnpackType) for d in parts[0]):
        return None
    return (list(parts[0]), parts[1]) if _dtype_fullname(parts[1]) == "numpy.float32" else None


def recurrent_call_hook(name: str) -> Callable[[MethodContext], Type]:
    """`rnn(x)` of `(..., length, input_size)` float32: `(..., length, hidden_size)`; LSTM's is a pair of them."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 2)
        given = _named_arg(ctx, "x", 0)
        if args is None or given is None:
            return erase_hook(ctx)
        with mlx_mode():
            parts = _float32_parts(given[0])
            if parts is None:
                return erase_hook(ctx)
            dims, dtype = parts
            if not _check_axis_dim(ctx, dims[-1], args[0], layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            made = _mlx_array(ctx, [*dims[:-1], _axis_of(args[1])], dtype)
        if made is None:
            return erase_hook(ctx)
        if name != "LSTM":
            return made
        return TupleType([made, made], fallback=ctx.api.named_generic_type("builtins.tuple", [made]))

    return hook


def attention_init_hook(ctx: FunctionContext) -> Type:
    """`nn.MultiHeadAttention(dims, num_heads)`: `numty.mlx.MultiHeadAttention[dims]`.

    `dims` not a multiple of `num_heads` is reported, as MLX raises.
    """
    if any(_named_arg(ctx, label) is not None for label in _ATTENTION_OPTIONAL):
        return ctx.default_return_type
    dims_tp, ok = _dim_type_arg(ctx, _named_arg(ctx, "dims", 0), layer="MultiHeadAttention", label="dims", index=0)
    heads = _named_arg(ctx, "num_heads", 1)
    dims = _dim_value(dims_tp)
    count = None if heads is None else _literal_ints(heads[0], 1, None)
    if isinstance(dims, int) and count is not None and count[0] > 0 and dims % count[0]:
        ctx.api.fail(
            f"MultiHeadAttention dims {dims} is not a multiple of num_heads {count[0]}", ctx.context, code=NUMTY_SHAPE
        )
        return AnyType(TypeOfAny.from_error)
    made = _mlx_layer(ctx.api, "MultiHeadAttention", [dims_tp]) if ok else None
    return ctx.default_return_type if made is None else made


def attention_call_hook(ctx: MethodContext) -> Type:
    """`attention(queries, keys, values)`: each last axis must be `dims`; the answer is shaped as `queries`."""
    args = _carrier_args(ctx.type, MLX_MODULE + ".MultiHeadAttention", 1)
    if args is None:
        return erase_hook(ctx)
    found = []
    with mlx_mode():
        for index, label in enumerate(("queries", "keys", "values")):
            given = _named_arg(ctx, label, index)
            parts = None if given is None else _float32_parts(given[0])
            if parts is None:
                return erase_hook(ctx)
            if not _check_axis_dim(
                ctx, parts[0][-1], args[0], layer="MultiHeadAttention", axis_desc=f"last dimension of {label}",
                dims=parts[0],
            ):
                return AnyType(TypeOfAny.from_error)
            found.append(parts)
        made = _mlx_array(ctx, found[0][0], found[0][1])
    return erase_hook(ctx) if made is None else made


def sequential_init_hook(ctx: FunctionContext) -> Type:
    """`nn.Sequential(l1, l2, ...)`: `numty.mlx.Sequential[L1, L2, ...]`, the layers' own types in order."""
    layers = [get_proper_type(tp) for group in ctx.arg_types for tp in group]
    if any(not isinstance(layer, Instance) for layer in layers):
        return ctx.default_return_type
    made = _mlx_layer(ctx.api, "Sequential", list(layers))
    return ctx.default_return_type if made is None else made


def sequential_call_hook(ctx: MethodContext) -> Type:
    """`seq(x)`: each layer's call in turn, the answer of one the argument of the next.

    A layer numty does not read, or an answer it cannot give, leaves the
    result unknown; a layer that refuses its input is reported.
    """
    receiver = get_proper_type(ctx.type)
    given = _named_arg(ctx, "x", 0)
    if not isinstance(receiver, Instance) or receiver.type.fullname != MLX_MODULE + ".Sequential" or given is None:
        return erase_hook(ctx)
    current = given[0]
    for layer in receiver.args:
        proper = get_proper_type(layer)
        if isinstance(proper, UnpackType):
            return erase_hook(ctx)
        hook = layer_call_hook(proper.type.fullname + ".__call__") if isinstance(proper, Instance) else None
        if hook is None:
            return erase_hook(ctx)
        unknown = AnyType(TypeOfAny.special_form)
        step = ctx._replace(
            type=proper, arg_types=[[current]], arg_kinds=[[ARG_POS]], arg_names=[[None]], args=[[]],
            callee_arg_names=["x"], default_return_type=unknown,
        )
        current = hook(step)
        result = get_proper_type(current)
        if isinstance(result, AnyType):
            return current if result.type_of_any == TypeOfAny.from_error else erase_hook(ctx)
    return current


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


def _dtype_named(ctx: Any, fullname: str) -> Type | None:
    return _construct_dtype(cast("FunctionContext", ctx), fullname)


def _solved(ctx: Any, made: Type | None) -> Type:
    return erase_hook(ctx) if made is None else made


def searchsorted_hook(ctx: FunctionContext) -> Type:
    """`mx.searchsorted(sorted, values)`: positions shaped as `values`, uint32."""
    with mlx_mode():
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
            size = 1
            for d in merged:
                size *= cast(int, d)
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
        if given_axis is not None and _is_none_type(given_axis[0]):
            return _solved(ctx, _mlx_array(ctx, [k], dtype))
        axis = _axis(_int_arg(ctx, "axis", 2, -1), len(dims))
        if axis is None:
            return erase_hook(ctx)
        size = _dim_value(_dim_to_type(ctx, dims[axis])) if not isinstance(dims[axis], int) else dims[axis]
        if isinstance(size, int) and not 0 <= k <= size:
            return erase_hook(ctx)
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
    """`mx.linalg.inv`, `cholesky` (shape kept) and `pinv` (last two axes swapped), of a float array.

    `inv` and `cholesky` take square matrices: other last two axes are
    reported, as MLX raises.
    """

    def hook(ctx: FunctionContext) -> Type:
        with mlx_mode():
            parts = _float_parts(ctx)
            if parts is None or len(parts[0]) < 2:
                return erase_hook(ctx)
            dims, dtype = parts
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
    """`mx.fft.fft`/`ifft` (complex64, shape kept), `rfft` (last axis `n // 2 + 1`), `irfft` (`2 * (n - 1)`, float32).

    The length `n` and the axis are read where given as literals.
    """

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
            size = dims[axis] if n is None else n
            if name in ("rfft", "irfft"):
                if not isinstance(size, int):
                    return erase_hook(ctx)
                size = size // 2 + 1 if name == "rfft" else 2 * (size - 1)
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
        if fullname == _MLX_NN_LINEAR:
            return linear_init_hook
        if fullname == _MLX_NN_SEQUENTIAL:
            return sequential_init_hook
        if fullname in _MLX_NN_RECURRENT:
            return _sizes_init(_MLX_NN_RECURRENT[fullname], ("input_size", "hidden_size"))
        if fullname == _MLX_NN_ATTENTION:
            return attention_init_hook
        if fullname in _MLX_NN_POOLS:
            return _pool_init(fullname.rpartition(".")[2], _MLX_NN_POOLS[fullname])
        if fullname in _MLX_NN_CONVS:
            return _conv_init(fullname.rpartition(".")[2], _MLX_NN_CONVS[fullname])
        if fullname == _MLX_NN_EMBEDDING:
            return _sizes_init("Embedding", ("num_embeddings", "dims"))
        if fullname in _MLX_NN_NORMS:
            return _sizes_init(_MLX_NN_NORMS[fullname], _NORM_SIZES[_MLX_NN_NORMS[fullname]])
        if fullname.startswith(_MLX_ACTIVATIONS) and fullname[len(_MLX_ACTIVATIONS):] in MLX_NN_FUNCTIONS:
            return mlx_hook(activation_hook)
        if fullname in _MLX_OWN_FUNCTIONS:
            return _MLX_OWN_FUNCTIONS[fullname]
        if fullname == MLX_CORE + "split":
            return split_hook(self._solver(fullname))
        return self._solver(fullname) or widen_hook

    def method(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a method of an MLX array, or of a layer's call."""
        layer = layer_call_hook(fullname)
        if layer is not None:
            return layer
        if fullname.startswith(_MLX_ACTIVATIONS) and fullname.endswith(".__call__"):
            return None
        if fullname.startswith(MLX_MODULE + ".") and not fullname.startswith(MLX_CARRIER_METHOD):
            return None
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
        """The hook of an attribute `mlx.core.array` or a layer declares."""
        declaring, _, param = fullname.rpartition(".")
        if declaring in _MLX_PARAMS and param in _MLX_PARAMS[declaring][2]:
            return layer_param_hook(declaring, param)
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
