"""_torch.py — torch calls through the solvers written for NumPy.

shaperules answers for torch under NumPy's rule names
(`shaperules.library("torch")`), and leaves torch's own spelling to its
caller: `cat` for `concatenate`, `dim=` for `axis=`, `x.permute(0, 2, 1)`
for `transpose(x, (0, 2, 1))`. This module is that caller. A torch call
is rewritten as the NumPy call it means (`TWINS`), and the hook of that
NumPy function solves it in torch mode (`_library`): the rules and the
element types are torch's, and `numty.torch.Tensor` reads as an array.

What a solver returns is written for NumPy: `numpy.ndarray`, or a numpy
scalar where every axis is reduced. It is turned into what torch
returns: `numty.torch.Tensor`, of no axes for the scalar. NumPy's
default float is float64 and torch's is float32, so a 64-bit float no
argument asked for is made the 32-bit one (`_narrowed`).

Only the names listed here are solved. Every other torch function keeps
the type of torch's stubs, `torch.Tensor`, which says nothing and so
reports nothing.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, NamedTuple

from mypy.checker import TypeChecker
from mypy.checkmember import analyze_member_access
from mypy.nodes import (
    ARG_NAMED, ARG_POS, CallExpr, Expression, Import, ImportAll, ImportBase, ImportFrom, IndexExpr, IntExpr,
    ListExpr, MemberExpr, OpExpr, RefExpr, TupleExpr, TypeInfo,
)
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.subtypes import is_same_type
from mypy.types import (
    AnyType, Instance, LiteralType, TupleType, Type, TypeAliasType, TypeOfAny, TypeVarType, UnionType, UnpackType,
    get_proper_type,
)

from ._errors import NUMTY_SHAPE, _swallowed
from ._forms import _is_unknown_fullname
from ._library import (
    DTYPES, NDARRAY_FULLNAME, TORCH_BASE_FULLNAME, TORCH_BASE_PARAMETER_FULLNAME, TORCH_DTYPE_NAMES,
    TORCH_PARAMETER_FULLNAME, TORCH_TENSOR_FULLNAME, file_imports,
)
from ._library import torch_mode
from ._types import (
    INT_FULLNAME, _dim_eq, _dim_value, _dims_str, _dtype_of_array, _int_value, _mul_dims, _ndarray_type,
    _parts_or_unpack, _shape_from_arg, shape_attribute_hook,
)
from ._broadcast import _broadcast_shapes
from ._indexing import _unpack_target_count
from ._repairs import _message_count, _report_lists
from ._reshape import (
    _construct_dtype, _dtype_fullname, _dtype_kind_size, _is_none_type, _is_numpy_scalar, _is_plain_int, _movable_parts,
)
from ._sequences import ndim_attribute_hook, size_attribute_hook
from ._jax import MAPS, TORCH, TORCH_MODULE, _carrier, as_jax, mapped_function_hook, unknown_array
from ._jax import unknown_parameter, widened

__all__ = [
    "TORCH_CARRIER_METHOD", "TORCH_HEAD_DTYPES", "TORCH_MODULE", "TORCH_TENSOR_NAMES", "TorchRouter",
    "imports_torch", "torch_annotation_hook",
]

# Where torch defines what a program calls as `torch.<name>`.
TORCH_FUNCTIONS = ("torch._C._VariableFunctions.", "torch.functional.", "torch._C._nn.")
TORCH_NN_FUNCTIONAL = "torch.nn.functional."
# Attributes are named after the class that declares them, methods after
# the class of the receiver.
TORCH_METHOD = TORCH_BASE_FULLNAME + "."
TORCH_CARRIER_METHOD = TORCH_TENSOR_FULLNAME + "."
TORCH_PARAMETER_METHOD = TORCH_PARAMETER_FULLNAME + "."
TORCH_ATTRIBUTE = "torch._C.TensorBase."
TORCH_MODULE_CLASS = "torch.nn.modules.module.Module"
TORCH_SIZE = "torch._C.Size"
TORCH_RETURN_TYPES = "torch.return_types."

# The heads of numty.torch, by the numpy scalar that names their dtype.
TORCH_HEAD_DTYPES = {
    "numty.torch.F64": "numpy.float64",
    "numty.torch.F32": "numpy.float32",
    "numty.torch.F16": "numpy.float16",
    "numty.torch.I64": "numpy.int64",
    "numty.torch.I32": "numpy.int32",
    "numty.torch.I16": "numpy.int16",
    "numty.torch.I8": "numpy.int8",
    "numty.torch.U8": "numpy.uint8",
    "numty.torch.Bool": "numpy.bool",
    "numty.torch.C64": "numpy.complex64",
    "numty.torch.C128": "numpy.complex128",
    "numty.torch.Floating": "numpy.floating",
    "numty.torch.Integer": "numpy.integer",
}

# NumPy's formals, in NumPy's order, for each function a torch call is
# rewritten as. A solver reads its arguments by these names, and by
# position where every argument is positional.
_FORMALS: dict[str, tuple[str, ...]] = {
    "zeros": ("shape", "dtype"),
    "full": ("shape", "fill_value", "dtype"),
    "zeros_like": ("a", "dtype"),
    "full_like": ("a", "fill_value", "dtype"),
    "eye": ("N", "M", "k", "dtype"),
    "arange": ("", "stop", "step", "dtype"),  # the first is positional only: it has no name
    "linspace": ("start", "stop", "num", "endpoint", "retstep", "dtype"),
    "array": ("object", "dtype"),
    "asarray": ("a", "dtype"),
    "reshape": ("a", "shape"),
    "ravel": ("a",),
    "transpose": ("a", "axes"),
    "swapaxes": ("a", "axis1", "axis2"),
    "moveaxis": ("a", "source", "destination"),
    "squeeze": ("a", "axis"),
    "expand_dims": ("a", "axis"),
    "broadcast_to": ("array", "shape"),
    "tile": ("A", "reps"),
    "repeat": ("a", "repeats", "axis"),
    "flip": ("m", "axis"),
    "fliplr": ("m",),
    "flipud": ("m",),
    "roll": ("a", "shift", "axis"),
    "rot90": ("m", "k", "axes"),
    "concatenate": ("arrays", "axis"),
    "stack": ("arrays", "axis"),
    "vstack": ("tup",),
    "hstack": ("tup",),
    "dstack": ("tup",),
    "column_stack": ("tup",),
    "unstack": ("x", "axis"),
    "tril": ("m", "k"),
    "triu": ("m", "k"),
    "diag": ("v", "k"),
    "diagonal": ("a", "offset", "axis1", "axis2"),
    "trace": ("a", "offset", "axis1", "axis2"),
    "where": ("condition", "x", "y"),
    "clip": ("a", "min", "max"),
    "dot": ("a", "b"),
    "inner": ("a", "b"),
    "outer": ("a", "b"),
    "kron": ("a", "b"),
    "vdot": ("a", "b"),
    "tensordot": ("a", "b", "axes"),
    "einsum": ("subscripts", "operands"),
    "sum": ("a", "axis", "dtype", "out", "keepdims"),
    "prod": ("a", "axis", "dtype", "out", "keepdims"),
    "mean": ("a", "axis", "dtype", "out", "keepdims"),
    "std": ("a", "axis", "dtype", "out", "ddof", "keepdims"),
    "var": ("a", "axis", "dtype", "out", "ddof", "keepdims"),
    "amax": ("a", "axis", "out", "keepdims"),
    "amin": ("a", "axis", "out", "keepdims"),
    "all": ("a", "axis", "out", "keepdims"),
    "any": ("a", "axis", "out", "keepdims"),
    "argmax": ("a", "axis", "out", "keepdims"),
    "argmin": ("a", "axis", "out", "keepdims"),
    "cumsum": ("a", "axis", "dtype"),
    "cumprod": ("a", "axis", "dtype"),
    "count_nonzero": ("a", "axis", "keepdims"),
    "nansum": ("a", "axis", "dtype", "out", "keepdims"),
    "nanmean": ("a", "axis", "dtype", "out", "keepdims"),
    "argsort": ("a", "axis"),
    "sort": ("a", "axis"),
    "take_along_axis": ("arr", "indices", "axis"),
    "argwhere": ("a",),
    "diff": ("a", "n", "axis"),
}


class Twin(NamedTuple):
    """The NumPy call a torch call means.

    Attributes:
        numpy: The NumPy function (`sum`), or a ufunc (`ufunc:add`).
        rename: torch's formals by NumPy's, beyond the ones every twin
            reads: `input` is NumPy's first formal, `dim` is `axis`,
            `keepdim` is `keepdims` and `dtype` is `dtype`.
        pack: The torch formal that takes a shape as one sequence or as
            several ints: `x.reshape(2, 3)` is `reshape(x, (2, 3))`.
        guard: True for a call torch takes otherwise than NumPy and no
            rule of shaperules decides: the solver is not run.
        needs: torch formals the call must bind for this twin to be the
            one it means.
        default: The dtype made where none is asked for and NumPy's
            default is not torch's (`randint`: int64).
        fixed: NumPy arguments the torch call always means (`sort`
            returns values sorted along the last axis: `axis=-1`).
    """

    numpy: str
    rename: tuple[tuple[str, str], ...] = ()
    pack: str = ""
    guard: Callable[[FunctionContext], bool] | None = None
    needs: tuple[str, ...] = ()
    default: str = ""
    fixed: tuple[tuple[str, int], ...] = ()


# torch arguments that change neither a shape nor a dtype.
_IGNORED = frozenset({
    "device", "requires_grad", "pin_memory", "layout", "memory_format", "generator", "non_blocking", "stable",
    "descending", "inplace", "training", "p", "eps", "_stacklevel", "approximate", "negative_slope", "alpha_",
    "implicit", "sorted", "largest",
})


def _ranks(ctx: FunctionContext) -> list[int | None]:
    """The number of axes of each positional tensor argument, None where it is not known."""
    ranks: list[int | None] = []
    for types, kinds in zip(ctx.arg_types, ctx.arg_kinds):
        for tp, kind in zip(types, kinds):
            if kind != ARG_POS:
                continue
            parts = _parts_or_unpack(tp)
            ranks.append(None if parts is None or not all(_fixed(dim) for dim in parts[0]) else len(parts[0]))
    return ranks


def _fixed(dim: int | Type) -> bool:
    return not isinstance(dim, UnpackType)


def _guard_ranks(*wanted: int) -> Callable[[FunctionContext], bool]:
    """`mm`, `bmm`, `mv`: torch takes these numbers of axes only, where `matmul` takes any."""

    def guard(ctx: FunctionContext) -> bool:
        return _ranks(ctx)[: len(wanted)] != list(wanted)

    return guard


def _guard_matrix(ctx: FunctionContext) -> bool:
    """`tril`, `triu`: torch wants two axes or more, where NumPy makes a vector a matrix."""
    ranks = _ranks(ctx)
    return not ranks or ranks[0] is None or ranks[0] < 2


def _guard_vector_or_matrix(ctx: FunctionContext) -> bool:
    """`diag`: one axis or two."""
    ranks = _ranks(ctx)
    return not ranks or ranks[0] not in (1, 2)


def _guard_no_axes(ctx: FunctionContext) -> bool:
    """A tensor of no axes, where torch and NumPy part ways (`flip`, `roll`, `t`)."""
    ranks = _ranks(ctx)
    return not ranks or not ranks[0]


def _guard_up_to_two(ctx: FunctionContext) -> bool:
    """`t`: two axes at most."""
    ranks = _ranks(ctx)
    return not ranks or ranks[0] is None or ranks[0] > 2


def _guard_repeat(ctx: FunctionContext) -> bool:
    """`x.repeat(2)`: torch wants a count for every axis of `x`, where `np.tile` fills in ones."""
    ranks = _ranks(ctx)
    counts = get_proper_type(ctx.arg_types[1][0]) if len(ctx.arg_types) > 1 and ctx.arg_types[1] else None
    given = len(counts.items) if isinstance(counts, TupleType) else 1
    return not ranks or ranks[0] is None or given < ranks[0]


def _kinds(ctx: FunctionContext) -> list[str | None]:
    """The dtype name of each tensor among the arguments, None where it is not known."""
    found: list[str | None] = []
    for types in ctx.arg_types:
        for tp in types:
            _dtypes_of(tp, found)
    return found


def _guard_kinds(letters: str) -> Callable[[FunctionContext], bool]:
    """`argmax` of bool or complex, `argsort` of complex: torch has no such call."""

    def guard(ctx: FunctionContext) -> bool:
        return any(name is not None and _KIND.get(name.rpartition(".")[2], "?")[0] in letters for name in _kinds(ctx))

    return guard


def _guard_sorted(ctx: FunctionContext) -> bool:
    """`sort`, `argsort`: torch sorts no complex tensor, and takes `dim` 0 of a tensor of no axes, as NumPy does not."""
    return _guard_kinds("c")(ctx) or 0 in _ranks(ctx)[:1]


def _guard_one_dtype(ctx: FunctionContext) -> bool:
    """`matmul` and its kin, `einsum`: torch multiplies tensors of one dtype only."""
    return len(set(_kinds(ctx))) > 1


def _guard_products(*wanted: int) -> Callable[[FunctionContext], bool]:
    ranks = _guard_ranks(*wanted)
    return lambda ctx: _guard_one_dtype(ctx) or (bool(wanted) and ranks(ctx))


def _guard_bmm(ctx: FunctionContext) -> bool:
    """`bmm`: one matrix per batch entry, so the batch sizes are equal, where `matmul` broadcasts them."""
    if _guard_products(3, 3)(ctx):
        return True
    x, y = (parts[0] for group in ctx.arg_types for tp in group if (parts := _parts_or_unpack(tp)))
    if x[0] == y[0] or 1 not in (x[0], y[0]):
        return False
    if isinstance(x[0], int) and isinstance(y[0], int):
        ctx.api.fail(
            f"bmm batch sizes disagree: {x[0]} vs {y[0]} (shapes {_dims_str(x)} vs {_dims_str(y)})",
            ctx.context, code=NUMTY_SHAPE,
        )
    return True


def _one_batch(ctx: FunctionContext, made: Type) -> Type:
    """The result of `bmm` with a known batch size, where `matmul` of two names gives an unknown one.

    torch refuses two sizes that are not equal, so the result has both: a
    literal before a name, and the first operand's before the second's.
    """
    parts = _parts_or_unpack(made)
    if parts is None or _known_size(parts[0][0]):
        return made
    batches = [found[0][0] for group in ctx.arg_types for tp in group if (found := _parts_or_unpack(tp))]
    known = sorted(filter(_known_size, batches), key=lambda dim: not isinstance(dim, int))
    return _tensor(ctx, [known[0], *parts[0][1:]], parts[1]) if known else made


def _known_size(dim: int | Type) -> bool:
    return isinstance(dim, int) or (isinstance(dim, TypeVarType) and not _is_unknown_fullname(dim.fullname))


# torch's categories of element type: an operand of a lower one never widens the result.
_KIND = {
    "bool": "b0", "uint8": "i1", "int8": "i1", "int16": "i1", "int32": "i1", "int64": "i1", "float16": "f2",
    "float32": "f2", "float64": "f2", "complex64": "c3", "complex128": "c3",
}
_COMPLEX_OF = {"float32": "complex64", "float64": "complex128"}


def _guard_clamp(ctx: FunctionContext) -> bool:
    """`clamp`: no complex tensor, and one bound at least."""
    return _guard_kinds("c")(ctx) or not any(ctx.arg_types[1:])


def _unary(name: str) -> Twin:
    return Twin("ufunc:" + name)


def _binary(name: str) -> Twin:
    return Twin("ufunc:" + name, rename=(("other", "x2"), ("exponent", "x2")))


def _reduction(name: str) -> Twin:
    return Twin(name)


# torch functions, and the Tensor methods of the same name, by what they
# mean in NumPy. Each is held against torch itself by tests/test_torch.py.
TWINS: dict[str, Twin] = {
    # Constructors.
    "zeros": Twin("zeros", rename=(("size", "shape"),), pack="size"),
    "ones": Twin("zeros", rename=(("size", "shape"),), pack="size"),
    "empty": Twin("zeros", rename=(("size", "shape"),), pack="size"),
    "rand": Twin("zeros", rename=(("size", "shape"),), pack="size"),
    "randn": Twin("zeros", rename=(("size", "shape"),), pack="size"),
    "full": Twin("full", rename=(("size", "shape"), ("fill_value", "fill_value"))),
    "zeros_like": Twin("zeros_like"),
    "ones_like": Twin("zeros_like"),
    "empty_like": Twin("zeros_like"),
    "rand_like": Twin("zeros_like"),
    "randn_like": Twin("zeros_like"),
    "full_like": Twin("full_like", rename=(("fill_value", "fill_value"),)),
    "eye": Twin("eye", rename=(("n", "N"), ("m", "M"))),
    "linspace": Twin("linspace", rename=(("start", "start"), ("end", "stop"), ("steps", "num")), needs=("steps",)),
    "arange": Twin("arange", rename=(("start", ""), ("end", "stop"), ("step", "step"))),
    "tensor": Twin("array", rename=(("data", "object"),)),
    "as_tensor": Twin("asarray", rename=(("data", "a"),)),
    # Shape manipulation.
    "reshape": Twin("reshape", rename=(("shape", "shape"),), pack="shape"),
    "view": Twin("reshape", rename=(("size", "shape"),), pack="size", needs=("size",)),
    "ravel": Twin("ravel"),
    "permute": Twin("transpose", rename=(("dims", "axes"),), pack="dims", needs=("dims",)),
    "transpose": Twin("swapaxes", rename=(("dim0", "axis1"), ("dim1", "axis2"))),
    "swapaxes": Twin("swapaxes", rename=(("axis0", "axis1"), ("axis1", "axis2"))),
    "swapdims": Twin("swapaxes", rename=(("dim0", "axis1"), ("dim1", "axis2"))),
    "t": Twin("transpose", guard=_guard_up_to_two),
    "movedim": Twin("moveaxis", rename=(("source", "source"), ("destination", "destination"))),
    "moveaxis": Twin("moveaxis", rename=(("source", "source"), ("destination", "destination"))),
    "squeeze": Twin("squeeze", pack="dim"),
    "unsqueeze": Twin("expand_dims", needs=("dim",)),
    "expand": Twin("broadcast_to", rename=(("size", "shape"),), pack="size"),
    "broadcast_to": Twin("broadcast_to", rename=(("size", "shape"),)),
    "tile": Twin("tile", rename=(("dims", "reps"),), pack="dims"),
    "repeat": Twin("tile", rename=(("repeats", "reps"),), pack="repeats", guard=_guard_repeat),
    "flip": Twin("flip", rename=(("dims", "axis"),), pack="dims", needs=("dims",), guard=_guard_no_axes),
    "roll": Twin("roll", rename=(("shifts", "shift"), ("dims", "axis")), guard=_guard_no_axes),
    "cat": Twin("concatenate", rename=(("tensors", "arrays"),)),
    "concat": Twin("concatenate", rename=(("tensors", "arrays"),)),
    "concatenate": Twin("concatenate", rename=(("tensors", "arrays"),)),
    "stack": Twin("stack", rename=(("tensors", "arrays"),)),
    "vstack": Twin("vstack", rename=(("tensors", "tup"),)),
    "hstack": Twin("hstack", rename=(("tensors", "tup"),)),
    "dstack": Twin("dstack", rename=(("tensors", "tup"),)),
    "column_stack": Twin("column_stack", rename=(("tensors", "tup"),)),
    "tril": Twin("tril", rename=(("diagonal", "k"),), guard=_guard_matrix),
    "triu": Twin("triu", rename=(("diagonal", "k"),), guard=_guard_matrix),
    "diag": Twin("diag", rename=(("diagonal", "k"),), guard=_guard_vector_or_matrix),
    "diagonal": Twin("diagonal", rename=(("offset", "offset"), ("dim1", "axis1"), ("dim2", "axis2"))),
    "where": Twin("where", rename=(("condition", "condition"), ("input", "x"), ("other", "y")), needs=("other",)),
    # Products.
    "matmul": Twin("ufunc:matmul", rename=(("other", "x2"),), guard=_guard_products()),
    "mm": Twin("ufunc:matmul", rename=(("mat2", "x2"),), guard=_guard_products(2, 2)),
    "bmm": Twin("ufunc:matmul", rename=(("mat2", "x2"),), guard=_guard_bmm),
    "mv": Twin("ufunc:matmul", rename=(("vec", "x2"),), guard=_guard_products(2, 1)),
    "dot": Twin("dot", rename=(("tensor", "b"), ("other", "b")), guard=_guard_products(1, 1)),
    "inner": Twin("inner", rename=(("other", "b"),), guard=_guard_products()),
    "outer": Twin("outer", rename=(("vec2", "b"),), guard=_guard_ranks(1, 1)),
    "ger": Twin("outer", rename=(("vec2", "b"),), guard=_guard_ranks(1, 1)),
    "kron": Twin("kron", rename=(("other", "b"),)),
    "einsum": Twin(
        "einsum", rename=(("equation", "subscripts"), ("operands", "operands")), needs=("args",),
        guard=_guard_one_dtype,
    ),
    # Reductions and running totals.
    "sum": _reduction("sum"),
    "prod": _reduction("prod"),
    "mean": _reduction("mean"),
    "std": _reduction("std"),
    "var": _reduction("var"),
    "amax": _reduction("amax"),
    "amin": _reduction("amin"),
    "all": _reduction("all"),
    "any": _reduction("any"),
    "argmax": Twin("argmax", guard=_guard_kinds("bc")),
    "argmin": Twin("argmin", guard=_guard_kinds("bc")),
    "nansum": _reduction("nansum"),
    "nanmean": _reduction("nanmean"),
    "cumsum": Twin("cumsum", needs=("dim",)),
    "cumprod": Twin("cumprod", needs=("dim",)),
    "count_nonzero": Twin("count_nonzero"),
    "argsort": Twin("argsort", fixed=(("axis", -1),), guard=_guard_sorted),
    "clamp": Twin("clip", rename=(("min", "min"), ("max", "max")), guard=_guard_clamp),
    "clip": Twin("clip", rename=(("min", "min"), ("max", "max")), guard=_guard_clamp),
    "argwhere": Twin("argwhere"),
    "nonzero": Twin("argwhere"),
    "diff": Twin("diff", rename=(("n", "n"),)),
    "rot90": Twin("rot90", rename=(("k", "k"), ("dims", "axes"))),
    "fliplr": Twin("fliplr"),
    "flipud": Twin("flipud"),
    "take_along_dim": Twin(
        "take_along_axis", rename=(("indices", "indices"),), needs=("dim",),
        guard=lambda call: not call.arg_types[2],  # `dim=None` flattens both, as NumPy does not
    ),
    "repeat_interleave": Twin("repeat", rename=(("repeats", "repeats"),), needs=("repeats",)),
    "tensordot": Twin("tensordot", rename=(("a", "a"), ("b", "b"), ("dims", "axes")), guard=_guard_one_dtype),
    "sort": Twin("sort", fixed=(("axis", -1),), guard=_guard_sorted),
    # Elementwise, one operand.
    **{name: _unary(name) for name in (
        "absolute", "negative", "positive", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sqrt",
        "square", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "arcsinh", "arccosh",
        "arctanh", "floor", "ceil", "trunc", "sign", "reciprocal", "isnan", "isinf", "isfinite", "logical_not",
        "signbit", "deg2rad", "rad2deg",
    )},
    "abs": _unary("absolute"),
    "neg": _unary("negative"),
    "asin": _unary("arcsin"),
    "acos": _unary("arccos"),
    "atan": _unary("arctan"),
    "asinh": _unary("arcsinh"),
    "acosh": _unary("arccosh"),
    "atanh": _unary("arctanh"),
    "bitwise_not": _unary("invert"),
    # Elementwise, two operands.
    **{name: _binary(name) for name in (
        "add", "subtract", "multiply", "true_divide", "floor_divide", "remainder", "fmod", "maximum", "minimum",
        "fmax", "fmin", "arctan2", "hypot", "copysign", "logaddexp", "logaddexp2", "greater", "greater_equal",
        "less", "less_equal", "not_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or",
        "bitwise_xor",
    )},
    "sub": _binary("subtract"),
    "mul": _binary("multiply"),
    "div": _binary("true_divide"),
    "divide": _binary("true_divide"),
    "pow": _binary("power"),
    "atan2": _binary("arctan2"),
    "eq": _binary("equal"),
    "ne": _binary("not_equal"),
    "lt": _binary("less"),
    "le": _binary("less_equal"),
    "gt": _binary("greater"),
    "ge": _binary("greater_equal"),
}

# Tensor methods solved by the `numpy.ndarray` method of the same name:
# the operators and the index. Their arguments are NumPy's as written.
TORCH_OPERATORS = frozenset({
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
    "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__",
    "__matmul__", "__rmatmul__", "__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__getitem__", "__iter__",
})
# The ufunc each unary operator of a tensor is.
TORCH_UNARY_OPERATORS = {"__neg__": "negative", "__pos__": "positive", "__abs__": "absolute", "__invert__": "invert"}
# `x += y` and its kin write into `x`: the result is `x`, with its shape and dtype.
TORCH_INPLACE_OPERATORS = frozenset({
    "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__", "__ipow__", "__iand__",
    "__ior__", "__ixor__", "__ilshift__", "__irshift__",
})

# Methods that return a tensor of the receiver's shape and dtype.
_KEEPS = frozenset({
    "clone", "detach", "contiguous", "cpu", "cuda", "pin_memory", "nan_to_num", "conj", "resolve_conj", "resolve_neg",
})
# Methods that change what is not in the type, and return the receiver.
_KEEPS_ITSELF = frozenset({"requires_grad_", "share_memory_", "detach_"})
# In-place methods (`x.add_(y)`) return `x` as it was, except these, which
# change its shape where it stands. The type of `x` cannot follow that.
_INPLACE_RESHAPES = frozenset({
    "squeeze_", "unsqueeze_", "transpose_", "t_", "swapaxes_", "swapdims_", "resize_", "resize_as_", "as_strided_",
    "set_", "rename_", "unflatten_", "flatten_", "movedim_", "moveaxis_",
})

# Methods that make the receiver another dtype, same shape.
_CASTS = {
    "float": "numpy.float32", "double": "numpy.float64", "half": "numpy.float16", "long": "numpy.int64",
    "int": "numpy.int32", "short": "numpy.int16", "char": "numpy.int8", "byte": "numpy.uint8", "bool": "numpy.bool",
    "cfloat": "numpy.complex64", "cdouble": "numpy.complex128",
}

# Functions that return a float tensor as they got it, same shape and
# same dtype: activations, dropout, normalisations. An integer or bool
# tensor some refuse and some make float, so only a float tensor is
# answered for.
_ACTIVATIONS = frozenset({
    "relu", "relu6", "elu", "selu", "celu", "gelu", "silu", "mish", "leaky_relu", "hardtanh", "hardswish",
    "hardsigmoid", "softplus", "softsign", "logsigmoid", "sigmoid", "softmax", "log_softmax", "softmin", "dropout",
    "alpha_dropout", "erf", "erfc", "rsqrt", "logit", "frac",
    "tanhshrink", "softshrink", "hardshrink", "threshold", "rrelu",
})

# torch.nn layers whose output has the shape and dtype of a float input.
# `nn.Softmax(dim)` is not among them: its `dim` was given where the layer
# was made, which the type of the layer does not keep, and a `dim` the
# input has not is an error.
_SAME_SHAPE_MODULES = frozenset({
    "torch.nn.modules.activation." + name for name in (
        "ReLU", "ReLU6", "ELU", "SELU", "CELU", "GELU", "SiLU", "Mish", "LeakyReLU", "Hardtanh", "Hardswish",
        "Hardsigmoid", "Softplus", "Softsign", "LogSigmoid", "Sigmoid", "Tanh",
        "Tanhshrink", "Softshrink", "Hardshrink", "Threshold", "RReLU",
    )
} | {
    "torch.nn.modules.dropout." + name for name in ("Dropout", "AlphaDropout")
} | {"torch.nn.modules.linear.Identity"})


def imports_torch(node: ImportBase) -> bool:
    """Whether an import statement names torch."""
    if isinstance(node, Import):
        return any(name == "torch" or name.startswith("torch.") for name, _ in node.ids)
    if isinstance(node, (ImportFrom, ImportAll)):
        return node.relative == 0 and (node.id == "torch" or node.id.startswith("torch."))
    return False


def _own(ctx: Any) -> bool:
    """Whether the file being checked is torch's own: its calls are left as its stubs type them."""
    name = getattr(getattr(ctx.api, "tree", None), "fullname", "")
    return name.startswith(("torch.", "functorch.", "torchgen.")) or name == "torch"


def _default(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    return ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type


def torch_widen_hook(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    """The hook of a torch name no solver answers: the stubs' type, with `torch.Tensor` made to fit a head."""
    return _default(ctx) if _own(ctx) else widened(ctx.api, _default(ctx), flavor=TORCH)


def _tensor(ctx: Any, dims: Sequence[int | Type], dtype: Type) -> Type:
    """`numty.torch.Tensor` of these dims and this dtype."""
    built = _ndarray_type(ctx, dims, dtype)
    made = _carrier(ctx.api, built.args[0], built.args[1], TORCH)
    return _default(ctx) if made is None else made


def _is_tensor(tp: Type) -> bool:
    proper = get_proper_type(tp)
    return isinstance(proper, Instance) and proper.type.fullname in (TORCH_TENSOR_FULLNAME, TORCH_PARAMETER_FULLNAME)


def _is_int(tp: Type) -> bool:
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        return isinstance(proper.value, int)
    return isinstance(proper, Instance) and proper.type.fullname in (INT_FULLNAME, "torch.SymInt")


def dtype_argument(ctx: Any, expr: Expression | None) -> str | None:
    """The numpy name of a dtype written as torch writes it (`torch.float32`, `float`, `x.dtype`), else None."""
    held = _dtype_of_array(ctx, expr)
    if held is not None:
        return _dtype_fullname(held)
    fullname = getattr(expr, "fullname", None) if isinstance(expr, RefExpr) else None
    if not fullname:
        return None
    if fullname in ("builtins.float", "builtins.int", "builtins.bool", "builtins.complex"):
        return {"float": "numpy.float64", "int": "numpy.int64", "bool": "numpy.bool",
                "complex": "numpy.complex128"}[fullname.rpartition(".")[2]]
    module, _, name = fullname.rpartition(".")
    return TORCH_DTYPE_NAMES.get(name) if module in ("torch", "torch._C") else None


# ---------------------------------------------------------------------------
# A torch call as the NumPy call it means.
# ---------------------------------------------------------------------------

_Actual = tuple[Type, Expression | None]


def _actuals(ctx: FunctionContext | MethodContext) -> dict[str, list[_Actual]] | None:
    """The arguments by torch's formal, None for a call with `*args` or `**kwargs`.

    The receiver of a method is the formal `input`, as the function of
    the same name calls it. mypy leaves out a keyword the stubs do not
    name (`axis=1`, which torch reads as `dim=1`): None for that call
    too, or the solver would take the default.
    """
    bound: dict[str, list[_Actual]] = {}
    written = ctx.context.arg_names if isinstance(ctx.context, CallExpr) else []
    given = {name for names in ctx.arg_names for name in names}
    if any(name is not None and name not in given for name in written):
        return None
    if isinstance(ctx, MethodContext):
        call = ctx.context
        callee = call.callee if isinstance(call, CallExpr) else None
        bound["input"] = [(ctx.type, callee.expr if isinstance(callee, MemberExpr) else None)]
    for name, types, kinds, exprs in zip(ctx.callee_arg_names, ctx.arg_types, ctx.arg_kinds, ctx.args):
        if not types:
            continue
        if name is None or any(kind not in (ARG_POS, ARG_NAMED) for kind in kinds):
            return None
        bound.setdefault("input" if name == "self" else name, []).extend(zip(types, exprs))
    return bound


def _packed(ctx: FunctionContext | MethodContext, actuals: list[_Actual]) -> list[_Actual]:
    """Several ints as one shape: `(2, 3)` for the `2, 3` of `x.reshape(2, 3)`."""
    if len(actuals) == 1 and not _is_int(actuals[0][0]):
        return actuals
    fallback = ctx.api.named_generic_type("builtins.tuple", [ctx.api.named_generic_type(INT_FULLNAME, [])])
    items = [expr for _, expr in actuals]
    made = TupleExpr([expr for expr in items if expr is not None])
    made.set_line(ctx.context)
    return [(TupleType([tp for tp, _ in actuals], fallback), made if len(made.items) == len(items) else None)]


def _numpy_call(ctx: FunctionContext | MethodContext, formals: tuple[str, ...], bound: dict[str, list[_Actual]],
                ) -> FunctionContext:
    """The call NumPy would have been given: its formals in its order.

    The leading arguments are positional, as far as they go without a
    gap, and the rest are named.
    """
    types: list[list[Type]] = []
    kinds: list[list[Any]] = []
    names: list[list[str | None]] = []
    exprs: list[list[Expression]] = []
    here: Any = ctx.context  # for a receiver that is no expression of its own
    positional = True
    for formal in formals:
        actuals = bound.get(formal, [])
        positional = positional and bool(actuals)
        types.append([tp for tp, _ in actuals])
        kinds.append([ARG_POS if positional else ARG_NAMED] * len(actuals))
        names.append([None if positional else formal] * len(actuals))
        exprs.append([expr if expr is not None else here for _, expr in actuals])
    return FunctionContext(
        arg_types=types, arg_kinds=kinds, callee_arg_names=[formal or None for formal in formals], arg_names=names,
        default_return_type=ctx.default_return_type, args=exprs, context=ctx.context, api=ctx.api,
    )


def _int_actual(ctx: FunctionContext | MethodContext, value: int) -> _Actual:
    expr = IntExpr(value)
    expr.set_line(ctx.context)
    int_type = ctx.api.named_generic_type(INT_FULLNAME, [])
    return LiteralType(value, int_type), expr


def rewritten(ctx: FunctionContext | MethodContext, twin: Twin) -> FunctionContext | None:
    """`ctx` as a call of the twin's NumPy function, None where the call means something else."""
    bound = _actuals(ctx)
    if bound is None or any(need not in bound for need in twin.needs):
        return None
    ufunc = twin.numpy.startswith("ufunc:")
    formals: tuple[str, ...] = ("x1", "x2") if ufunc else _FORMALS[twin.numpy]
    rename = dict(twin.rename)
    if twin.numpy == "arange" and "start" not in bound:
        rename["end"] = ""  # `arange(5)`: the one number is where it stops, and NumPy's first
    if twin.numpy == "einsum":
        operands = bound.pop("args", [])
        bound["equation"], bound["operands"] = operands[:1], operands[1:]
    if "input" not in rename:
        rename["input"] = formals[0]
    for torch_name, numpy_name in (("dim", "axis"), ("keepdim", "keepdims"), ("dtype", "dtype")):
        if numpy_name in formals:
            rename.setdefault(torch_name, numpy_name)
    moved: dict[str, list[_Actual]] = {}
    for name, actuals in bound.items():
        if name in _IGNORED or all(_is_none_type(tp) for tp, _ in actuals):
            continue
        target = rename.get(name)
        if target is None or target in moved:
            return None  # `out=`, `alpha=`, `rounding_mode=`: an argument this twin has no reading of
        moved[target] = _packed(ctx, actuals) if name == twin.pack else actuals
    for name, value in twin.fixed:
        moved.setdefault(name, [_int_actual(ctx, value)])
    call = _numpy_call(ctx, formals, moved)
    if ufunc and (not call.arg_types[0] or len(call.arg_types[0]) != 1 or len(call.arg_types[1]) > 1):
        return None
    return call


def _foreign(types: Sequence[Type]) -> bool:
    """Whether a NumPy array or scalar is among the arguments: torch takes neither as an operand."""
    for tp in types:
        proper = get_proper_type(tp)
        if isinstance(proper, Instance) and (proper.type.fullname == NDARRAY_FULLNAME or _is_numpy_scalar(proper)):
            return True
    return False


# ---------------------------------------------------------------------------
# A solver's answer as torch returns it.
# ---------------------------------------------------------------------------

_WIDE = {"numpy.float64": "numpy.float32", "numpy.complex128": "numpy.complex64"}


def _dtypes_of(tp: Type, found: list[str | None]) -> None:
    """The dtype name of each array in `tp`, None for one that is not known."""
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        found.append(None)
        return
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if (
            proper.type.fullname in (TORCH_TENSOR_FULLNAME, TORCH_PARAMETER_FULLNAME, NDARRAY_FULLNAME)
            and len(proper.args) == 2
        ):
            found.append(_dtype_fullname(proper.args[1]))
        elif proper.type.has_base(TORCH_BASE_FULLNAME) or proper.type.fullname == NDARRAY_FULLNAME:
            found.append(None)
        elif proper.type.fullname in ("builtins.list", "builtins.tuple", "typing.Sequence"):
            for arg in proper.args:
                _dtypes_of(arg, found)
    elif isinstance(proper, (TupleType, UnionType)):
        for item in proper.items:
            _dtypes_of(item, found)


def _leaves(ctx: Any, expr: Expression | None, found: list[str | None]) -> None:
    """The same for what a display holds: `[a, b]` is typed `list[Any]` where `Any` is asked for."""
    if not isinstance(expr, (ListExpr, TupleExpr)):
        return
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    for item in expr.items:
        if isinstance(item, (ListExpr, TupleExpr)):
            _leaves(ctx, item, found)
        elif lookup is not None:
            tp = lookup(item)
            proper = None if tp is None else get_proper_type(tp)
            if isinstance(proper, Instance) and proper.type.fullname.startswith("builtins."):
                continue  # a Python number: torch's default of its kind
            if isinstance(proper, TypeVarType):
                bound = get_proper_type(proper.upper_bound)
                if isinstance(bound, Instance) and bound.type.fullname == INT_FULLNAME:
                    continue  # a dim TypeVar bounded by int: Python int size, not a float64 tensor
            found.append(None)
            if tp is not None:
                _dtypes_of(tp, found)


def _narrowed(ctx: Any, tp: Type, wide: bool | None, erase: bool) -> Type:
    """`tp` with each 64-bit float no argument asked for made torch's default.

    NumPy's solvers answer float64 where NumPy defaults to it: `zeros`,
    true division of ints, `mean` of ints. torch's default is float32,
    and it makes a float64 only from a float64: so a float64 in the
    answer with none among the arguments is float32, and with an
    argument whose dtype is not known it is not known either (`wide` is
    None). With `erase` the call names a dtype that could not be read,
    and no dtype is claimed.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if proper.type.fullname == TORCH_TENSOR_FULLNAME and len(proper.args) == 2:
            name = _dtype_fullname(proper.args[1])
            dtype: Type | None = None
            if erase or (name in _WIDE and wide is None):
                dtype = AnyType(TypeOfAny.special_form)
            elif name in _WIDE and wide is False:
                dtype = _construct_dtype(ctx, _WIDE[name]) if name is not None else None
            return tp if dtype is None else proper.copy_modified(args=[proper.args[0], dtype])
        if proper.args:
            args = [_narrowed(ctx, arg, wide, erase) for arg in proper.args]
            if any(new is not old for new, old in zip(args, proper.args)):
                return proper.copy_modified(args=args)
        return tp
    if isinstance(proper, TupleType):
        items = [_narrowed(ctx, item, wide, erase) for item in proper.items]
        if any(new is not old for new, old in zip(items, proper.items)):
            return proper.copy_modified(items=items)
    return tp


def _wide_among(ctx: Any, actuals: Sequence[_Actual], dtype: _Actual | None) -> tuple[bool | None, bool]:
    """Whether a 64-bit float is among the arguments (None: not known), and whether to claim no dtype."""
    found: list[str | None] = []
    for tp, expr in actuals:
        _dtypes_of(tp, found)
        _leaves(ctx, expr, found)
    named = None
    if dtype is not None and not _is_none_type(dtype[0]):
        named = dtype_argument(ctx, dtype[1])
        if named is None:
            return None, True
    if named in _WIDE or any(name in _WIDE for name in found):
        return True, False
    return (None if any(name is None for name in found) else False), False


def as_torch(ctx: Any, result: Type, call: FunctionContext | MethodContext | None = None) -> Type:
    """A solver's answer as torch returns it. Call it in torch mode.

    Args:
        ctx: The context of the torch call.
        result: The answer, in NumPy's types.
        call: The call the solver was given, whose arguments decide
            which floats torch made. Default: `ctx`.
    """
    given = ctx if call is None else call
    actuals: list[_Actual] = []
    dtype = None
    if not isinstance(given, AttributeContext):
        for name, types, exprs in zip(given.callee_arg_names, given.arg_types, given.args):
            pairs = list(zip(types, exprs))
            if name == "dtype" and pairs:
                dtype = pairs[0]
            actuals.extend(pairs)
    if not isinstance(given, FunctionContext):
        actuals.append((given.type, None))
    wide, erase = _wide_among(ctx, actuals, dtype)
    made = as_jax(ctx, result, TORCH)
    return widened(ctx.api, _narrowed(ctx, made, wide, erase), flavor=TORCH)


def _short(name: str | None) -> str | None:
    return None if name is None else name.rpartition(".")[2]


def _joined(dims: str | None, zero: str | None) -> str | None:
    """The dtype of tensors with axes (`dims`) met by tensors of none (`zero`). None: no NumPy name for it."""
    if dims is None or zero is None:
        return dims or zero
    if dims not in _KIND or zero not in _KIND:
        return None
    if _KIND[zero][1] <= _KIND[dims][1]:
        return dims
    return _COMPLEX_OF.get(dims) if _KIND[dims] == "f2" and _KIND[zero] == "c3" else zero


def settled(ctx: Any, result: Type, operands: Sequence[Type]) -> Type:
    """`result` with the dtype torch gives where a tensor of no axes is among `operands`.

    A tensor of no axes widens the result only into a higher category:
    a float32 matrix plus a float64 tensor of no axes is float32, where
    NumPy's table, which the solver read, says float64. Where the
    number of axes of an operand is not known, the dtype is claimed
    only if both readings agree.
    """
    made = get_proper_type(result)
    if not isinstance(made, Instance) or made.type.fullname != TORCH_TENSOR_FULLNAME or len(made.args) != 2:
        return result
    tensors: list[tuple[int | None, str]] = []
    for tp in operands:
        parts = _parts_or_unpack(tp) if _is_tensor(tp) else None
        if parts is None:
            if _is_tensor(tp) or isinstance(get_proper_type(tp), AnyType):
                tensors.append((None, ""))
            continue
        rank = None if any(isinstance(dim, UnpackType) for dim in parts[0]) else len(parts[0])
        tensors.append((rank, _short(_dtype_fullname(parts[1])) or ""))
    names = {name for _, name in tensors}
    if len(tensors) < 2 or len(names) < 2 or all(rank == 0 for rank, _ in tensors) or all(rank for rank, _ in tensors):
        return result
    full = DTYPES.promote_all(sorted(names)) if "" not in names else None
    if full is None or _short(_dtype_fullname(made.args[1])) != full:
        # The answer is not the operands' common dtype (a comparison, a division of ints): it stands.
        return result if "" not in names else made.copy_modified(args=[made.args[0], AnyType(TypeOfAny.special_form)])
    readings: set[str | None] = set()
    unknown = [at for at, (rank, _) in enumerate(tensors) if rank is None]
    for bits in range(1 << len(unknown)):
        flat = {at: bool(bits >> n & 1) for n, at in enumerate(unknown)}
        zero = [name for at, (rank, name) in enumerate(tensors) if flat.get(at, rank == 0)]
        dims = [name for at, (rank, name) in enumerate(tensors) if not flat.get(at, rank == 0)]
        if not zero or not dims:
            readings.add(full)
        else:
            readings.add(_joined(DTYPES.promote_all(dims), DTYPES.promote_all(zero)))
    if readings == {full}:
        return result
    name = next(iter(readings)) if len(readings) == 1 else None
    dtype = None if name is None else _construct_dtype(ctx, "numpy." + name)
    return made.copy_modified(args=[made.args[0], AnyType(TypeOfAny.special_form) if dtype is None else dtype])


def unknown_hook(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    """A tensor of which nothing is known, where the stubs say `Tensor`: it fits every head."""
    return _default(ctx) if _own(ctx) else widened(ctx.api, _default(ctx), erase=True, flavor=TORCH)


def _in_torch_words(ctx: FunctionContext | MethodContext, before: tuple[int, ...], numpy: str, torch: str) -> None:
    """A message that opens with NumPy's name of the operation opens with torch's.

    The solver of `np.concatenate` reports `concatenate dimension 1
    differs`. For `torch.cat` the call on that line is `cat`.
    """
    lists = _report_lists(ctx)
    if numpy == torch or len(lists) != len(before):
        return
    for found, was in zip(lists, before):
        for info in found[was:]:
            if info.message.startswith(numpy + " "):
                info.message = torch + info.message[len(numpy):]


def _of_tensors(ctx: Any) -> Any:
    """The call or attribute with each `nn.Parameter` it is given read as a tensor of its shape and dtype."""

    def tensor(tp: Type) -> Type:
        given = get_proper_type(tp)
        if not isinstance(given, Instance) or given.type.fullname != TORCH_PARAMETER_FULLNAME:
            return tp
        return _carrier(ctx.api, given.args[0], given.args[1], TORCH) or tp

    if not isinstance(ctx, AttributeContext):
        ctx = ctx._replace(arg_types=[[tensor(tp) for tp in group] for group in ctx.arg_types])
    return ctx if isinstance(ctx, FunctionContext) else ctx._replace(type=tensor(ctx.type))


def solved(
    solve: Callable[[Any], Type | None],
    *,
    bail: Callable[..., Type] = unknown_hook,
    in_place: bool = False,
) -> Callable[..., Type]:
    """A hook of a torch name: `solve` run in torch mode, outside torch's own files.

    `solve` returns the type torch returns, or None where it has no
    answer. torch makes a tensor of an `nn.Parameter`, so `solve` reads
    one as a tensor, except for a method that works `in_place` and
    returns the parameter itself.
    """

    def hook(ctx: Any) -> Type:
        if _own(ctx):
            return _default(ctx)
        with torch_mode():
            try:
                result = solve(ctx if in_place else _of_tensors(ctx))
            except Exception:
                _swallowed(ctx, "torch_hook")
                result = None
        return bail(ctx) if result is None else result

    return hook


def _receiver(ctx: MethodContext) -> tuple[list[int | Type], Type] | None:
    """The dims and dtype of the tensor a method is called on."""
    return _parts_or_unpack(ctx.type) if _is_tensor(ctx.type) else None


def _alike(made: Type, kept: Type) -> bool:
    """Whether two tensor types name one shape and one dtype."""
    one, other = _parts_or_unpack(made), _parts_or_unpack(kept)
    if one is None or other is None or len(one[0]) != len(other[0]):
        return False
    if _dtype_fullname(one[1]) != _dtype_fullname(other[1]):
        return False
    return all(a == b if isinstance(a, int) or isinstance(b, int) else is_same_type(a, b)
               for a, b in zip(one[0], other[0]))


def _float_only(tp: Type) -> Type:
    """`tp` with its dtype claimed only where it is a float or complex one.

    `einsum` of integers sums some of them into int64 and multiplies
    others in their own width: which, the subscripts decide.
    """
    made = get_proper_type(tp)
    parts = _parts_or_unpack(tp) if isinstance(made, Instance) and len(made.args) == 2 else None
    kind = None if parts is None else _KIND.get(_short(_dtype_fullname(parts[1])) or "")
    if not isinstance(made, Instance) or parts is None or kind in ("f2", "c3"):
        return tp
    return made.copy_modified(args=[made.args[0], AnyType(TypeOfAny.special_form)])


def _asked_size(tp: Type) -> int | Type | None:
    """One size given to `expand`: an int, a name or a plain `int`, else None."""
    size = _int_value(tp)
    if size is not None:
        return size
    named, plain = _dim_value(tp), get_proper_type(tp)
    return plain if named is None and _is_plain_int(plain) else named


def _expand(twin: Callable[..., Type | None]) -> Callable[..., Type | None]:
    """`x.expand(2, -1)`: `-1` keeps the axis as it is, which `np.broadcast_to` has no word for."""

    def solve(ctx: FunctionContext | MethodContext) -> Type | None:
        bound = _actuals(ctx)
        sizes = None if bound is None else bound.get("size")
        if bound is None or not bound.get("input") or not sizes:
            return twin(ctx)
        first = get_proper_type(sizes[0][0])
        types = list(first.items) if len(sizes) == 1 and isinstance(first, TupleType) else [tp for tp, _ in sizes]
        wanted = [_asked_size(tp) for tp in types]
        if len(sizes) == 1 and isinstance(sizes[0][1], ListExpr):
            wanted = list(_shape_from_arg(*sizes[0]) or wanted)
        if -1 not in wanted:
            return twin(ctx)
        given = bound["input"][0][0]
        parts = _parts_or_unpack(given) or _movable_parts(given)
        if parts is None:
            return None
        dims, lead = parts[0], len(wanted) - len(parts[0])
        if lead < 0 or any(isinstance(dim, UnpackType) for dim in dims):
            return None
        out: list[int | Type] = []
        for at, size in enumerate(wanted):
            have = dims[at - lead] if at >= lead else None
            if size == -1 and have is not None:
                out.append(have)
            elif size is None or isinstance(size, int) and size < 0:
                return None
            elif have is None or have == 1 or _is_plain_int(have) or _dim_eq(have, size):
                out.append(size)
            else:
                return None
        return _tensor(ctx, out, parts[1])

    return solve


def _unknown_receiver(ctx: MethodContext) -> Type:
    """The answer of a method that returns its receiver and that no solver answers: `p *= 2` is a parameter still."""
    receiver = get_proper_type(ctx.type)
    parameter = isinstance(receiver, Instance) and receiver.type.fullname == TORCH_PARAMETER_FULLNAME
    return (unknown_parameter(ctx.api) if parameter else None) or unknown_hook(ctx)


def _keep(ctx: MethodContext | AttributeContext) -> Type | None:
    """`x.clone()`, `x.data`: a tensor of the receiver's shape and dtype."""
    return ctx.type if _is_tensor(ctx.type) else None


def _cast(name: str) -> Callable[[MethodContext], Type | None]:
    """`x.float()`, `x.long()`: the receiver's shape, the dtype of the name."""

    def solve(ctx: MethodContext) -> Type | None:
        parts = _receiver(ctx)
        dtype = _construct_dtype(ctx, name)
        return None if parts is None or dtype is None else _tensor(ctx, parts[0], dtype)

    return solve


def _to(ctx: MethodContext) -> Type | None:
    """`x.to(...)`: the dtype named, the dtype of the tensor given, or the receiver's own."""
    parts = _receiver(ctx)
    bound = _actuals(ctx)
    if parts is None or bound is None:
        return None
    dtype: Type | None = parts[1]
    if "dtype" in bound and not _is_none_type(bound["dtype"][0][0]):
        name = dtype_argument(ctx, bound["dtype"][0][1])
        dtype = None if name is None else _construct_dtype(ctx, name)
    elif "other" in bound:
        other = _parts_or_unpack(bound["other"][0][0]) if _is_tensor(bound["other"][0][0]) else None
        dtype = None if other is None else other[1]
    return _tensor(ctx, parts[0], AnyType(TypeOfAny.special_form) if dtype is None else dtype)


def _as_attribute(ctx: MethodContext) -> AttributeContext:
    return AttributeContext(
        type=get_proper_type(ctx.type), default_attr_type=ctx.default_return_type, is_lvalue=False,
        context=ctx.context, api=ctx.api,
    )


def _size(ctx: MethodContext | AttributeContext) -> Type | None:
    """`x.shape`, `x.size()`: a `torch.Size` that holds each axis. `x.size(1)`: that axis."""
    if not _is_tensor(ctx.type):
        return None
    attribute = _as_attribute(ctx) if isinstance(ctx, MethodContext) else ctx
    shape = get_proper_type(shape_attribute_hook(attribute))
    if not isinstance(shape, TupleType):
        return None
    fallback = getattr(ctx.api, "named_generic_type")(TORCH_SIZE, [])
    whole = shape.copy_modified(fallback=fallback)
    if isinstance(ctx, AttributeContext) or not any(ctx.arg_types):
        return whole
    at = _int_value(ctx.arg_types[0][0]) if len(ctx.arg_types[0]) == 1 else None
    if at is None or not -len(shape.items) <= at < len(shape.items):
        return None
    return shape.items[at]


def _count(hook: Callable[[AttributeContext], Type]) -> Callable[[MethodContext], Type | None]:
    """`x.dim()`, `x.numel()`: what NumPy has as the attributes `ndim` and `size`."""

    def solve(ctx: MethodContext) -> Type | None:
        if not _is_tensor(ctx.type):
            return None
        result = hook(_as_attribute(ctx))
        return None if result is ctx.default_return_type else result

    return solve


def _flatten(ctx: FunctionContext | MethodContext) -> Type | None:
    """`flatten(x, start_dim, end_dim)`: the axes from one to the other made one."""
    bound = _actuals(ctx)
    if bound is None or "input" not in bound or set(bound) - {"input", "start_dim", "end_dim"}:
        return None
    parts = _parts_or_unpack(bound["input"][0][0]) if _is_tensor(bound["input"][0][0]) else None
    if parts is None or not all(_fixed(dim) for dim in parts[0]):
        return None
    dims, dtype = parts
    ends = []
    for name, default in (("start_dim", 0), ("end_dim", -1)):
        value = _int_value(bound[name][0][0]) if name in bound else default
        if value is None:
            return None
        ends.append(value)
    rank = len(dims)
    if rank == 0:
        return _tensor(ctx, [1], dtype) if all(end in (0, -1) for end in ends) else None
    if not all(-rank <= end < rank for end in ends):
        ctx.api.fail(
            f"flatten dims {ends[0]} to {ends[1]} are out of range for {rank} dimensions", ctx.context,
            code=NUMTY_SHAPE,
        )
        return _default(ctx)
    start, end = (end % rank for end in ends)
    if start > end:
        ctx.api.fail("flatten start_dim comes after end_dim", ctx.context, code=NUMTY_SHAPE)
        return _default(ctx)
    if start == end:
        return _tensor(ctx, dims, dtype)
    merged = _mul_dims(ctx, "flatten", 0, list(dims[start:end + 1]))
    return _tensor(ctx, [*dims[:start], merged, *dims[end + 1:]], dtype)


def _axis(ctx: Any, bound: dict[str, list[_Actual]], rank: int, default: int | None = None) -> int | None:
    """The axis `dim` names, counted from the front. None: not given with no default, not read, or not there."""
    if "dim" not in bound:
        return default if default is None else default % max(rank, 1)
    at = _int_value(bound["dim"][0][0]) if len(bound["dim"]) == 1 else None
    if at is None or not -max(rank, 1) <= at < max(rank, 1):
        return None
    return at % max(rank, 1)


def _activation(ctx: FunctionContext | MethodContext) -> Type | None:
    """`relu(x)`, `x.softmax(dim)`: a float tensor comes back as it was.

    `softmax`, `log_softmax` and `softmin` take a `dtype`: the tensor is
    cast to it first, so the result has it whatever the input's is.
    """
    bound = _actuals(ctx)
    if bound is None or "input" not in bound:
        return None
    given = bound["input"][0][0]
    cast = "dtype" in bound and not _is_none_type(bound["dtype"][0][0])
    named = dtype_argument(ctx, bound["dtype"][0][1]) if cast else None
    if named is None or not named.startswith("numpy.float"):
        if _float_kept(given) is None or named is not None:
            return None
    parts = _parts_or_unpack(given) if _is_tensor(given) else None
    if "dim" in bound:
        known = parts is not None and all(_fixed(dim) for dim in parts[0])
        if parts is None or not known or _axis(ctx, bound, len(parts[0])) is None:
            return None
    if not cast:
        return given
    dtype = None if named is None else _construct_dtype(ctx, named)
    return None if parts is None else _tensor(
        ctx, parts[0], AnyType(TypeOfAny.special_form) if dtype is None else dtype
    )


def _float_kept(tp: Type) -> Type | None:
    """`tp` where it is a float tensor, else None."""
    parts = _parts_or_unpack(tp) if _is_tensor(tp) else None
    kind = None if parts is None else _dtype_kind_size(parts[1])
    return tp if parts is not None and kind is not None and kind[0] == "f" else None


def _input(bound: dict[str, list[_Actual]] | None) -> tuple[list[int | Type], Type] | None:
    """The dims and dtype of the tensor a call is of, None where its axes are not all known."""
    tp = bound["input"][0][0] if bound and bound.get("input") else None
    parts = _parts_or_unpack(tp) if tp is not None and _is_tensor(tp) else None
    return parts if parts is not None and all(_fixed(dim) for dim in parts[0]) else None


def _positions(ctx: Any) -> Type | None:
    return _construct_dtype(ctx, "numpy.int64")


def _pair(ctx: FunctionContext | MethodContext, values: Type | None, positions: Type | None) -> Type | None:
    """`(values, indices)` as the stubs' named tuple of the call."""
    default = get_proper_type(ctx.default_return_type)
    if values is None or positions is None or not isinstance(default, TupleType) or len(default.items) != 2:
        return None
    return default.copy_modified(items=[values, positions])


def _topk(ctx: FunctionContext | MethodContext) -> Type | None:
    """`x.topk(k, dim)`: the axis becomes `k` long, in the values and in their positions."""
    bound = _actuals(ctx)
    parts = _input(bound)
    extra = set(bound or {}) - {"input", "k", "dim"} - _IGNORED
    if bound is None or parts is None or not parts[0] or "k" not in bound or extra:
        return None
    dims, dtype = parts
    at, k = _axis(ctx, bound, len(dims), -1), _int_value(bound["k"][0][0])
    kind, int64 = _dtype_kind_size(dtype), _positions(ctx)
    if at is None or k is None or k < 0 or kind is None or kind[0] == "c" or int64 is None:
        return None
    size = dims[at]
    if not isinstance(size, int) or k > size:
        return None
    out = [*dims[:at], k, *dims[at + 1:]]
    return _pair(ctx, _tensor(ctx, out, dtype), _tensor(ctx, out, int64))


def _unbind(ctx: FunctionContext | MethodContext) -> Type | None:
    """`x.unbind(dim)`: one tensor for each index of the axis, without it."""
    bound = _actuals(ctx)
    parts = _input(bound)
    if bound is None or parts is None or not parts[0] or set(bound) - {"input", "dim"}:
        return None
    dims, dtype = parts
    at = _axis(ctx, bound, len(dims), 0)
    if at is None:
        return None
    item = _tensor(ctx, [*dims[:at], *dims[at + 1:]], dtype)
    size = dims[at]
    fallback = ctx.api.named_generic_type("builtins.tuple", [item])
    if isinstance(size, int) and size <= 64:
        return TupleType([item] * size, fallback)
    return fallback


def _sizes(ctx: Any, actuals: list[_Actual]) -> list[int | Type] | None:
    """The shape a call names, as one sequence or as several ints. None where a size is not an int."""
    first = get_proper_type(actuals[0][0]) if len(actuals) == 1 else None
    types = list(first.items) if isinstance(first, TupleType) else [tp for tp, _ in actuals]
    if len(actuals) == 1 and isinstance(actuals[0][1], (ListExpr, TupleExpr)) and not isinstance(first, TupleType):
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        types = [lookup(item) for item in actuals[0][1].items] if lookup is not None else [None]
    dims: list[int | Type] = []
    for tp in types:
        value = None if tp is None else _int_value(tp)
        if value is not None and value >= 0:
            dims.append(value)
        elif tp is not None and value is None and _is_int(tp):
            dims.append(tp)
        else:
            return None
    return dims


def _new(ctx: MethodContext) -> Type | None:
    """`x.new_zeros(2, 3)`: a tensor of the shape named and the dtype of `x`."""
    bound = _actuals(ctx)
    parts = _receiver(ctx)
    extra = set(bound or {}) - {"input", "size", "fill_value"} - _IGNORED
    if bound is None or parts is None or not bound.get("size") or extra:
        return None
    dims = _sizes(ctx, bound["size"])
    return None if dims is None else _tensor(ctx, dims, parts[1])


def _random_ints(ctx: FunctionContext) -> Type | None:
    """`torch.randint(low, high, size)`, `torch.randperm(n)`: int64 of the shape named."""
    bound = _actuals(ctx)
    wanted = "size" if "size" in (bound or {}) else "n"
    if bound is None or wanted not in bound or set(bound) - {"low", "high", "size", "n"} - _IGNORED:
        return None
    dims, int64 = _sizes(ctx, bound[wanted]), _positions(ctx)
    return None if dims is None or int64 is None else _tensor(ctx, dims, int64)


def _one_hot(ctx: FunctionContext) -> Type | None:
    """`F.one_hot(x, n)`: a new last axis of `n`, int64. Without `n` torch counts the classes in the values."""
    bound = _actuals(ctx)
    given = None if bound is None else bound.get("tensor") or bound.get("input")
    tp = given[0][0] if given else None
    parts = _parts_or_unpack(tp) if tp is not None and _is_tensor(tp) else None
    classes = _int_value(bound["num_classes"][0][0]) if bound and "num_classes" in bound else None
    if parts is None or classes is None or classes < 1 or _short(_dtype_fullname(parts[1])) != "int64":
        return None
    return _tensor(ctx, [*parts[0], classes], parts[1])


def _iterated(ctx: MethodContext) -> Type | None:
    """`for row in x`, `a, b = x`: tensors with the first axis removed.

    torch's `__iter__` is not annotated, so the stubs give `Any`. A
    tensor of one axis gives tensors of none, where NumPy gives scalars.
    """
    parts = _parts_or_unpack(ctx.type) if _is_tensor(ctx.type) else None
    if parts is None or not parts[0] or isinstance(parts[0][0], UnpackType):
        return None
    dims, dtype = parts
    names = _unpack_target_count(ctx) if isinstance(dims[0], int) else None
    if names is not None and names != dims[0]:
        ctx.api.fail(
            f"cannot unpack a tensor of shape {_dims_str(dims)} into {names} names: axis 0 has size {dims[0]}",
            ctx.context, code=NUMTY_SHAPE,
        )
        return None
    return ctx.api.named_generic_type("typing.Iterator", [_tensor(ctx, dims[1:], dtype)])


def _rounded(ctx: FunctionContext | MethodContext) -> Type | None:
    """`x.round()`: an int or float tensor as it was, where `np.round` of ints goes through float."""
    bound = _actuals(ctx)
    tp = bound["input"][0][0] if bound and bound.get("input") else None
    parts = _parts_or_unpack(tp) if tp is not None and _is_tensor(tp) else None
    kind = None if parts is None else _dtype_kind_size(parts[1])
    return tp if kind is not None and kind[0] in "iuf" and not set(bound or {}) - {"input", "decimals"} else None


def _whole_count(twin: Callable[..., Type | None]) -> Callable[..., Type | None]:
    """`x.count_nonzero()`: a tensor of no axes, where NumPy returns an int."""

    def solve(ctx: FunctionContext | MethodContext) -> Type | None:
        bound = _actuals(ctx)
        int64 = _positions(ctx)
        if bound is not None and set(bound) == {"input"} and _input(bound) is not None and int64 is not None:
            return _tensor(ctx, [], int64)
        return twin(ctx)

    return solve


def _from_array(twin: Callable[..., Type | None]) -> Callable[..., Type | None]:
    """`torch.tensor(a)`, `torch.as_tensor(a)` of a NumPy array: its shape and dtype."""

    def solve(ctx: FunctionContext) -> Type | None:
        bound = _actuals(ctx)
        if bound is not None and set(bound) == {"data"} and len(bound["data"]) == 1:
            made = _from_numpy(ctx)
            if made is not None:
                return made
        return twin(ctx)

    return solve


def _field(index: int) -> Callable[[AttributeContext], Type | None]:
    """`x.max(dim=1).values`, `.indices`: that item of the pair."""

    def solve(ctx: AttributeContext) -> Type | None:
        pair = get_proper_type(ctx.type)
        return pair.items[index] if isinstance(pair, TupleType) and len(pair.items) == 2 else None

    return solve


def _as_other(hook: Callable[..., Type], numpy: str, short: str) -> Callable[..., Type | None]:
    """`x.view_as(y)`, `x.expand_as(y)`: `x.view(y.shape)`, `x.expand(y.shape)`, so checked as that call.

    Args:
        hook: The hook of the NumPy function that takes the shape.
        numpy: The name of that function.
        short: The torch method.
    """

    def solve(ctx: MethodContext) -> Type | None:
        bound = _actuals(ctx)
        if bound is None or set(bound) != {"input", "other"} or not _is_tensor(ctx.type):
            return None
        tp = bound["other"][0][0]
        other = _parts_or_unpack(tp) if _is_tensor(tp) else None
        if other is None or _parts_or_unpack(ctx.type) is None:
            return None
        shape = _ndarray_type(ctx, other[0], other[1]).args[0]
        formals = _FORMALS[numpy]
        call = _numpy_call(ctx, formals, {formals[0]: bound["input"], "shape": [(shape, None)]})
        before = _message_count(ctx)
        result = hook(call)
        _in_torch_words(ctx, before, numpy, short)
        return None if result is call.default_return_type else as_torch(ctx, result, call)

    return solve


def _masked_fill(ctx: FunctionContext | MethodContext) -> Type | None:
    """`x.masked_fill(mask, value)`: `x` broadcast with the mask, in the dtype of `x`."""
    bound = _actuals(ctx)
    if bound is None or "input" not in bound or "mask" not in bound:
        return None
    given, mask = bound["input"][0][0], bound["mask"][0][0]
    mine = _parts_or_unpack(given) if _is_tensor(given) else None
    other = _parts_or_unpack(mask) if _is_tensor(mask) else None
    if mine is None:
        return None
    if other is None:
        return _carrier(ctx.api, AnyType(TypeOfAny.special_form), mine[1], TORCH)
    dims = _broadcast_shapes(ctx, [list(mine[0]), list(other[0])], "masked_fill")
    return None if dims is None else _tensor(ctx, dims, mine[1])


def _from_numpy(ctx: FunctionContext) -> Type | None:
    """`torch.from_numpy(a)`: the array's shape and dtype."""
    proper = get_proper_type(ctx.arg_types[0][0]) if ctx.arg_types and len(ctx.arg_types[0]) == 1 else None
    if not isinstance(proper, Instance) or proper.type.fullname != NDARRAY_FULLNAME or len(proper.args) != 2:
        return None
    if _dtype_fullname(proper.args[1]) is None:
        return _carrier(ctx.api, proper.args[0], AnyType(TypeOfAny.special_form), TORCH)
    return _carrier(ctx.api, proper.args[0], proper.args[1], TORCH)


def _to_numpy(ctx: MethodContext) -> Type | None:
    """`x.numpy()`: a `numpy.ndarray` of the tensor's shape and dtype."""
    parts = _receiver(ctx)
    return None if parts is None or any(ctx.arg_types) else _ndarray_type(ctx, parts[0], parts[1])


class TorchRouter:
    """Which solver answers each torch name.

    _hooks owns dispatch, and its lookups come in here as arguments:
    this layer is below it.

    Args:
        numpy_fullname: The name mypy reports for a public numpy name.
        function_hook: The hook of a numpy function, by that name.
        method_hook: The hook of an ndarray method.
        attribute_hook: The hook of an ndarray attribute.
        ufunc_hook: The hook of the ufunc of a short name (`add`).
        lookup: The plugin's `lookup_fully_qualified`.
    """

    def __init__(
        self,
        *,
        numpy_fullname: Callable[[str], str | None],
        function_hook: Callable[[str], Callable[..., Type] | None],
        method_hook: Callable[[str], Callable[..., Type] | None],
        attribute_hook: Callable[[str], Callable[..., Type] | None],
        ufunc_hook: Callable[[str], Callable[..., Type] | None],
        lookup: Callable[[str], Any],
    ) -> None:
        self._numpy_fullname = numpy_fullname
        self._function_hook = function_hook
        self._method_hook = method_hook
        self._attribute_hook = attribute_hook
        self._ufunc_hook = ufunc_hook
        self._lookup = lookup
        self._twins: dict[str, Callable[..., Type | None] | None] = {}

    # -- the twins ----------------------------------------------------------

    def _numpy_hook(self, name: str) -> Callable[..., Type] | None:
        if name.startswith("ufunc:"):
            return self._ufunc_hook(name[len("ufunc:"):])
        canonical = self._numpy_fullname("numpy." + name)
        return None if canonical is None else self._function_hook(canonical)

    def _twin(self, short: str) -> Callable[..., Type | None] | None:
        """What solves the torch function or method `short` through its NumPy twin."""
        if short not in self._twins:
            twin = TWINS.get(short)
            hook = None if twin is None else self._numpy_hook(twin.numpy)
            self._twins[short] = None if twin is None or hook is None else self._through(twin, hook, short)
        return self._twins[short]

    @staticmethod
    def _through(twin: Twin, hook: Callable[..., Type], short: str) -> Callable[..., Type | None]:
        def solve(ctx: FunctionContext | MethodContext) -> Type | None:
            if isinstance(ctx, MethodContext) and not _is_tensor(ctx.type):
                return None
            call = rewritten(ctx, twin)
            if call is None or _foreign([tp for group in call.arg_types for tp in group]):
                return None
            if twin.guard is not None and twin.guard(call):
                return None
            before = _message_count(ctx)
            result = hook(call)
            _in_torch_words(ctx, before, twin.numpy, short)
            if result is call.default_return_type:
                return None
            made = as_torch(ctx, result, call)
            if short == "bmm":
                return _one_batch(call, made)
            if twin.numpy == "einsum":
                return _float_only(made)
            if twin.numpy.startswith("ufunc:") or twin.numpy in ("where", "clip"):
                operands = [tp for name, types in zip(call.callee_arg_names, call.arg_types)
                            if name != "condition" for tp in types]
                return settled(ctx, made, operands)
            return made

        return solve

    def _named(self, short: str) -> Callable[..., Type | None] | None:
        """The solver of a name torch has as a function and as a method alike."""
        if short in _ACTIVATIONS:
            return _activation
        if short in ("max", "min"):
            return self._extreme(short)
        if short == "sort":
            values, where = self._twin("sort"), self._twin("argsort")
            if values is None or where is None:
                return None
            return lambda ctx: _pair(ctx, values(ctx), where(ctx))
        if short in _OWN:
            return _OWN[short]
        if short in _AS_OTHER:
            numpy = _AS_OTHER[short]
            hook = self._numpy_hook(numpy)
            return None if hook is None else _as_other(hook, numpy, short)
        if short in ("median", "nanmedian", "cummax", "cummin", "kthvalue", "mode"):
            return None  # a pair of tensors: left to the stubs
        twin = self._twin(short)
        if twin is not None and short in _WRAPPED:
            return _WRAPPED[short](twin)
        return twin

    def _extreme(self, short: str) -> Callable[..., Type | None]:
        """`max`, `min`: every element, one axis with its positions, or the larger of two tensors."""
        whole, where, pair = (self._twin(name) for name in ("a" + short, "arg" + short, short + "imum"))

        def solve(ctx: FunctionContext | MethodContext) -> Type | None:
            bound = _actuals(ctx)
            if bound is None or whole is None or where is None or pair is None:
                return None
            if "other" in bound:
                return pair(ctx)
            if "dim" not in bound:
                return whole(ctx) if set(bound) == {"input"} else None
            return _pair(ctx, whole(ctx), where(ctx))

        return solve

    # -- dispatch -----------------------------------------------------------

    def function(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a torch function: a solver's, else the stubs' type made to fit a head."""
        if fullname in MAPS:
            return partial(mapped_function_hook, flavor=TORCH)
        for prefix in TORCH_FUNCTIONS:
            if fullname.startswith(prefix):
                short = fullname[len(prefix):]
                break
        else:
            if not fullname.startswith(TORCH_NN_FUNCTIONAL):
                return torch_widen_hook
            short = fullname[len(TORCH_NN_FUNCTIONAL):]
            return solved(_activation) if short in _ACTIVATIONS else torch_widen_hook
        if short == "from_numpy":
            return solved(_from_numpy)
        solve = self._named(short)
        return torch_widen_hook if solve is None else solved(solve)

    def method(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a method of a torch class."""
        if fullname.endswith(".__call__"):
            return self.module_call(fullname) or torch_widen_hook
        if fullname.startswith(TORCH_CARRIER_METHOD):
            short = fullname[len(TORCH_CARRIER_METHOD):]
        elif fullname.startswith(TORCH_PARAMETER_METHOD):
            short = fullname[len(TORCH_PARAMETER_METHOD):]
        else:
            return torch_widen_hook
        if short == "__iter__":
            return solved(_iterated)
        if short in TORCH_OPERATORS:
            hook = self._method_hook("numpy.ndarray." + short)
            # `__radd__` is `__add__` read backwards: solved as written, left operand first.
            forward = self._method_hook("numpy.ndarray.__" + short[3:]) if short.startswith("__r") else None
            return torch_widen_hook if hook is None else solved(self._operator(hook, forward))
        if short in TORCH_UNARY_OPERATORS:
            ufunc = self._ufunc_hook(TORCH_UNARY_OPERATORS[short])
            return torch_widen_hook if ufunc is None else solved(self._unary_operator(ufunc))
        if short in _KEEPS or short in _KEEPS_ITSELF:
            return solved(_keep, in_place=short in _KEEPS_ITSELF)
        if short in TORCH_INPLACE_OPERATORS or (short.endswith("_") and not short.endswith("__")):
            if short in _INPLACE_RESHAPES:
                return _unknown_receiver
            return solved(self._inplace(short), bail=_unknown_receiver, in_place=True)
        if short in _CASTS:
            return solved(_cast(_CASTS[short]))
        own = _METHODS.get(short)
        if own is not None:
            return solved(own)
        solve = self._named(short)
        return unknown_hook if solve is None else solved(solve)

    @staticmethod
    def _operator(
        hook: Callable[..., Type], forward: Callable[..., Type] | None = None,
    ) -> Callable[[MethodContext], Type | None]:
        """`x + y`, `x @ y`, `x[i]`: the `numpy.ndarray` operator's answer, as torch makes it.

        mypy asks the right operand's reflected method after the left
        operand's own reported an error. With `forward`, the hook of
        that method, the question is answered in the order written, so
        the one message names the operands left to right.
        """

        def solve(ctx: MethodContext, hook: Callable[..., Type] = hook) -> Type | None:
            given = [tp for group in ctx.arg_types for tp in group]
            if _foreign(given):
                return None
            expr = ctx.context
            if forward is not None and isinstance(expr, OpExpr) and len(given) == 1 and _is_tensor(given[0]):
                ctx = ctx._replace(type=get_proper_type(given[0]), arg_types=[[ctx.type]], args=[[expr.right]])
                given, hook = [ctx.arg_types[0][0]], forward
            if isinstance(ctx.context, OpExpr) and ctx.context.op == "@":
                found: list[str | None] = []
                for tp in (ctx.type, *given):
                    _dtypes_of(tp, found)
                if len(set(found)) > 1:
                    return None  # torch multiplies tensors of one dtype only
            result = hook(ctx)
            if result is ctx.default_return_type:
                return None
            made = as_torch(ctx, result)
            return made if isinstance(ctx.context, IndexExpr) else settled(ctx, made, [ctx.type, *given])

        return solve

    def _inplace(self, short: str) -> Callable[[MethodContext], Type | None]:
        """`x += y`, `x.add_(y)`: `x` itself, where the result fits it.

        torch writes the result into `x`, and refuses one of another
        shape or of a dtype `x` cannot hold: so the answer is the type
        of `x` where the plain operation's answer is that type, and no
        claim where it is another.
        """
        if short.startswith("__i"):
            hook = self._method_hook("numpy.ndarray.__" + short[3:])
            plain = None if hook is None else self._operator(hook)
        else:
            plain = self._named(short[:-1])

        def solve(ctx: MethodContext) -> Type | None:
            if not _is_tensor(ctx.type):
                return None
            if plain is None:
                bare = not any(ctx.arg_types) or _float_kept(ctx.type) is not None
                return ctx.type if bare else None
            made = plain(_of_tensors(ctx))
            if made is None or _parts_or_unpack(made) is None:
                # The plain operation is not solved: an int or bool `x` may not hold its result.
                return ctx.type if _float_kept(ctx.type) is not None else None
            return ctx.type if _alike(made, ctx.type) else None

        return solve

    @staticmethod
    def _unary_operator(ufunc: Callable[..., Type]) -> Callable[[MethodContext], Type | None]:
        """`-x`, `abs(x)`, `~x`: the ufunc's answer for the receiver."""

        def solve(ctx: MethodContext) -> Type | None:
            bound = _actuals(ctx)
            if bound is None or set(bound) != {"input"} or not _is_tensor(ctx.type):
                return None
            call = _numpy_call(ctx, ("x1",), {"x1": bound["input"]})
            result = ufunc(call)
            return None if result is call.default_return_type else as_torch(ctx, result, call)

        return solve

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an attribute `torch.Tensor` declares."""
        if fullname.startswith(TORCH_RETURN_TYPES) and fullname.rpartition(".")[2] in ("values", "indices"):
            return solved(_field(fullname.endswith(".indices")), bail=unknown_hook)
        if not fullname.startswith(TORCH_ATTRIBUTE):
            return torch_widen_hook
        short = fullname[len(TORCH_ATTRIBUTE):]
        if short == "shape":
            return solved(_size, bail=_default)
        twin = _ATTRIBUTES.get(short)
        hook = None if twin is None else self._attribute_hook(twin)
        if hook is None:
            return solved(_keep, bail=unknown_hook) if short == "data" else unknown_hook

        def solve(ctx: AttributeContext) -> Type | None:
            if not _is_tensor(ctx.type):
                return None
            parts = _parts_or_unpack(ctx.type)
            if short == "mT" and parts is not None and not parts[0]:
                return ctx.type  # torch takes a tensor of no axes, and returns it
            result = hook(ctx)
            return None if result is ctx.default_attr_type else as_torch(ctx, result)

        return solved(solve, bail=_default if short == "ndim" else unknown_hook)

    # -- torch.nn -------------------------------------------------------------

    def module_call(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of `layer(x)` where `layer` is a `torch.nn.Module`, None for any other class."""
        try:
            symbol = self._lookup(fullname[: -len(".__call__")])
        except Exception:
            _swallowed(None, "_torch.lookup")
            return None
        info = None if symbol is None else symbol.node
        if not isinstance(info, TypeInfo) or not info.has_base(TORCH_MODULE_CLASS):
            return None
        same = info.fullname in _SAME_SHAPE_MODULES

        def solve(ctx: MethodContext) -> Type | None:
            if same:
                given = [tp for group in ctx.arg_types for tp in group]
                return _float_kept(given[0]) if len(given) == 1 else None
            call = ctx.context
            checker = getattr(ctx.api, "expr_checker", None)
            if not isinstance(call, CallExpr) or checker is None:
                return None
            # `layer(x)` runs `layer.forward(x)`: checked as that call, hooks included. mypy's
            # `check_method_call_by_name` does this too, but takes no names of keyword arguments.
            layer = get_proper_type(ctx.type)
            bound = analyze_member_access(
                "forward", layer, call, is_lvalue=False, is_super=False, is_operator=True,
                original_type=layer, chk=checker.chk,
            )
            name = checker.method_fullname(layer, "forward")
            method = checker.transform_callee_type(
                name, bound, call.args, call.arg_kinds, call, call.arg_names,
                object_type=None if name is None else layer,
            )
            result = checker.check_call(
                method, call.args, call.arg_kinds, call, call.arg_names, callable_name=name, object_type=layer
            )[0]
            return widened(ctx.api, result, flavor=TORCH)

        return solved(solve, bail=_default)


# Attributes of `torch.Tensor`, by the numpy attribute whose hook reads them.
_ATTRIBUTES = {
    "ndim": "numpy.ndarray.ndim",
    "T": "numpy._ArrayOrScalarCommon.T",
    "mT": "numpy.ndarray.mT",
}

# Methods torch has under names NumPy does not, or with another meaning.
_METHODS: dict[str, Callable[[MethodContext], Type | None]] = {
    "size": _size,
    "dim": _count(ndim_attribute_hook),
    "ndimension": _count(ndim_attribute_hook),
    "numel": _count(size_attribute_hook),
    "nelement": _count(size_attribute_hook),
    "to": _to,
    "type_as": _to,
    "numpy": _to_numpy,
    "new_zeros": _new,
    "new_ones": _new,
    "new_empty": _new,
    "new_full": _new,
}

# Names torch has as a function and as a method alike, solved here.
_OWN: dict[str, Callable[..., Type | None]] = {
    "flatten": _flatten,
    "topk": _topk,
    "unbind": _unbind,
    "randint": _random_ints,
    "randperm": _random_ints,
    "round": _rounded,
    "one_hot": _one_hot,
    "masked_fill": _masked_fill,
}
# Methods that take a shape from another tensor, by the NumPy function
# that takes it as an argument.
_AS_OTHER = {"view_as": "reshape", "reshape_as": "reshape", "expand_as": "broadcast_to"}
# Twins whose answer torch makes otherwise for some calls.
_WRAPPED: dict[str, Callable[[Callable[..., Type | None]], Callable[..., Type | None]]] = {
    "expand": _expand,
    "broadcast_to": _expand,
    "count_nonzero": _whole_count,
    "tensor": _from_array,
    "as_tensor": _from_array,
}

# The names a user writes the tensor type by.
TORCH_TENSOR_NAMES = frozenset({TORCH_BASE_FULLNAME, "torch.Tensor"})
TORCH_PARAMETER_NAMES = frozenset({TORCH_BASE_PARAMETER_FULLNAME, "torch.nn.Parameter"})


def torch_annotation_hook(ctx: Any) -> Type:
    """`torch.Tensor` written in an annotation: `numty.torch.Tensor[Any, Any]`.

    A function declared `-> torch.Tensor` returns a tensor of which
    nothing is known. Read as the plain class, mypy refuses its result
    where a head is declared, so code that already says `torch.Tensor`
    could not call code that says `F32[N]`. Only in a file that imports
    torch (the file then depends on `numty.torch`,
    `get_additional_deps`), and not in torch's own modules, where
    `Tensor` is the class itself.
    """
    analyzer = ctx.api
    semanal = getattr(analyzer, "api", None)
    plain = analyzer.named_type(TORCH_BASE_FULLNAME, [], ctx.context.line, ctx.context.column)
    if ctx.type.args or not file_imports(semanal, imports_torch):
        return plain
    made = unknown_array(semanal, TORCH)
    return plain if made is None else made


def parameter_annotation_hook(ctx: Any) -> Type:
    """`torch.nn.Parameter` written in an annotation: `numty.torch.Parameter[Any, Any]`, as `torch.Tensor` is read."""
    analyzer = ctx.api
    semanal = getattr(analyzer, "api", None)
    plain = analyzer.named_type(TORCH_BASE_PARAMETER_FULLNAME, [], ctx.context.line, ctx.context.column)
    if ctx.type.args or not file_imports(semanal, imports_torch):
        return plain
    return unknown_parameter(semanal) or plain


def tested_parameter_hook(ctx: FunctionContext) -> Type:
    """`isinstance(w, nn.Parameter)`: a tensor that passes the test goes where `nn.Parameter` is declared.

    mypy narrows `w` to a class of its own, a subclass of numty's `Tensor`
    and of torch's `Parameter`. The annotation is numty's `Parameter`,
    which that class does not have as a base. It is told to fit, with the
    shape and the dtype that `w` has.
    """
    tested = ctx.args[1][0] if len(ctx.args) == 2 and ctx.args[1] else None
    checker = ctx.api
    if not isinstance(checker, TypeChecker) or not any(_is_parameter_class(expr) for expr in _tested(tested)):
        return ctx.default_return_type
    value = get_proper_type(ctx.arg_types[0][0])
    plain = checker.named_type(TORCH_BASE_PARAMETER_FULLNAME)
    for member in value.items if isinstance(value, UnionType) else [value]:
        tensor = get_proper_type(member)
        if not isinstance(tensor, Instance) or tensor.type.fullname != TORCH_TENSOR_FULLNAME:
            continue
        both = checker.intersect_instances((tensor, plain), [])
        made = _carrier(checker, *tensor.args, flavor=TORCH._replace(array=TORCH_PARAMETER_FULLNAME))
        if both is not None and made is not None and both.type.is_intersection:
            both.type._promote = [made]
    return ctx.default_return_type


def _tested(expr: Expression | None) -> list[Expression]:
    """The classes that the second argument of `isinstance` writes: `A`, `(A, B)` or `A | B`."""
    if isinstance(expr, TupleExpr):
        return [one for item in expr.items for one in _tested(item)]
    if isinstance(expr, OpExpr) and expr.op == "|":
        return _tested(expr.left) + _tested(expr.right)
    return [expr] if expr is not None else []


def _is_parameter_class(expr: Expression) -> bool:
    return isinstance(expr, RefExpr) and getattr(expr.node, "fullname", None) == TORCH_BASE_PARAMETER_FULLNAME
