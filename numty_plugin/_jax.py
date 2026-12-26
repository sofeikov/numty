"""_jax.py — JAX calls through the solvers written for NumPy.

`jax.numpy` keeps NumPy's names and arguments, and shaperules answers for
JAX under NumPy's rule names (`shaperules.library("jax")`). So a JAX call
is solved by the hook of the NumPy function of the same name, run in JAX
mode (`_library`): the rules and the element types are JAX's, and
`numty.jax.Array` reads as an array.

What a solver returns is written for NumPy: `numpy.ndarray`, or a numpy
scalar where every axis is reduced. `as_jax` turns that into what JAX
returns: `numty.jax.Array`, of no axes for the scalar, with each 64-bit
element type made as JAX makes it.

Only the names listed here are solved. Every other `jax.numpy` function
keeps the type of JAX's stubs, `jax.Array`, which says nothing and so
reports nothing.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, NamedTuple, cast

from mypy.erasetype import erase_typevars
from mypy.expandtype import expand_type
from mypy.nodes import (
    ARG_POS, ARG_STAR, ARG_STAR2, CallExpr, Decorator, DictExpr, Expression, Import, ImportAll, ImportBase, ImportFrom,
    IndexExpr, IntExpr, ListComprehension, ListExpr, MemberExpr, MypyFile, NameExpr, OpExpr, RefExpr, StrExpr,
    TupleExpr, TypeInfo, UnaryExpr,
)
from mypy.maptype import map_instance_to_supertype
from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.subtypes import is_same_type, is_subtype
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, NoneType, Overloaded, TupleType, Type, TypeAliasType,
    TypeOfAny, TypeVarLikeType, UnionType, UnpackType, get_proper_type,
)
from mypy.typeops import get_all_type_vars
from mypy.typevars import has_no_typevars

from ._dtypes import _UFUNC_NAMES, _integers_as_float, _library_fullname, _promote_many, _result_type
from ._broadcast import _ufunc_types
from ._builders import _explicit_dtype, _named_dtype, _scalar_spec
from ._unknowns import fallback_any
from ._errors import NUMTY_SHAPE, _quiet_type, _swallowed
from ._export import export_jitted_call
from ._library import (
    CARRIER_MODULES, JAX_ARRAY_FULLNAME, JAX_BASE_FULLNAME, LIB, LIBRARY_PACKAGES, MLX_ARRAY_FULLNAME,
    MLX_BASE_FULLNAME, NDARRAY_FULLNAME, STRICT_ARRAY_FULLNAME, STRICT_BASE_FULLNAME, TORCH_BASE_FULLNAME,
    TORCH_BASE_PARAMETER_FULLNAME, TORCH_PARAMETER_FULLNAME, TORCH_TENSOR_FULLNAME, _CARRIERS, _JOINED_SCALARS,
    both_arrays_mode, carriers_in_build, file_imports, jax_mode, jax_x64, mlx_mode, numpy_mode, strict_mode,
    torch_mode,
)
from ._reshape import (
    _construct_dtype, _dtype_fullname, _dtype_kind_size, _fold_flag, _formal_pair, _is_none_type, _is_numpy_scalar,
)
from ._sequences import listed_count, with_count
from ._indexing import _unpack_target_count
from ._types import DTYPE_FULLNAME, TUPLE_FULLNAME, _fold_int, _ndarray_type, _parts_or_unpack

JAX_NUMPY = "jax.numpy."
JAX_MODULE = "numty.jax"
TORCH_MODULE = "numty.torch"
MLX_MODULE = "numty.mlx"
ARRAY_API_MODULE = "numty.array_api"


class Flavor(NamedTuple):
    """A library whose arrays numty gives a type of its own.

    Attributes:
        module: The numty module that defines the type.
        array: The type that carries a shape and a dtype.
        base: The library's own array class, which `array` derives from.
        mode: The context in which the solvers answer for the library.
    """

    module: str
    array: str
    base: str
    mode: Callable[[], Any]


JAX = Flavor(JAX_MODULE, JAX_ARRAY_FULLNAME, JAX_BASE_FULLNAME, jax_mode)
TORCH = Flavor(TORCH_MODULE, TORCH_TENSOR_FULLNAME, TORCH_BASE_FULLNAME, torch_mode)
MLX = Flavor(MLX_MODULE, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, mlx_mode)
ARRAY_API = Flavor(ARRAY_API_MODULE, STRICT_ARRAY_FULLNAME, STRICT_BASE_FULLNAME, strict_mode)
# What the Array API standard adds to the hook of a builtin (`abs` of a
# bool array, `list` of a matrix), which it refuses; _array_api, a later
# layer, fills it.
ARRAY_API_BUILTINS: dict[str, Callable[[Callable[..., Type]], Callable[..., Type]]] = {}
# Attributes are named after the class that declares them, methods after
# the class of the receiver.
JAX_METHOD = JAX_BASE_FULLNAME + "."
JAX_CARRIER_METHOD = JAX_ARRAY_FULLNAME + "."
JAX_AT_DIVIDE = "numty.jax._AtRef.divide"

# The heads of numty.jax, by the numpy scalar that names their dtype.
JAX_HEAD_DTYPES = {
    "numty.jax.F64": "numpy.float64",
    "numty.jax.F32": "numpy.float32",
    "numty.jax.F16": "numpy.float16",
    "numty.jax.I64": "numpy.int64",
    "numty.jax.I32": "numpy.int32",
    "numty.jax.I16": "numpy.int16",
    "numty.jax.I8": "numpy.int8",
    "numty.jax.U8": "numpy.uint8",
    "numty.jax.U16": "numpy.uint16",
    "numty.jax.U32": "numpy.uint32",
    "numty.jax.U64": "numpy.uint64",
    "numty.jax.Bool": "numpy.bool",
    "numty.jax.Floating": "numpy.floating",
    "numty.jax.Integer": "numpy.integer",
}

# The ufuncs `jax.numpy` has, as functions or as ufunc objects. The ones
# with two results (`divmod`, `frexp`, `modf`) keep the stubs' tuple.
JAX_UFUNC_FUNCTIONS = frozenset(
    (_UFUNC_NAMES | {"matmul", "vecdot", "matvec", "vecmat"}) - {"divmod", "frexp", "modf", "isnat"}
)
# `jnp.add`, `jnp.multiply` and the other ufunc objects of JAX's stubs.
JAX_UFUNC_CALLS = frozenset({"jax.numpy.BinaryUfunc.__call__", "jax.numpy.ufunc.__call__"})
# The `jax.numpy` functions solved by the hook of the NumPy function of
# the same name. Each is held against JAX itself by tests/test_jax.py.
JAX_FUNCTIONS = frozenset({
    # Constructors.
    "zeros", "ones", "empty", "full", "zeros_like", "ones_like", "empty_like", "full_like",
    "eye", "identity", "arange", "linspace", "logspace", "geomspace", "asarray", "array", "tri", "copy",
    "vander", "diagflat", "indices", "meshgrid",
    # Shape manipulation.
    "reshape", "ravel", "transpose", "swapaxes", "moveaxis", "rollaxis", "squeeze", "expand_dims",
    "broadcast_to", "broadcast_arrays", "flip", "fliplr", "flipud", "roll", "rot90", "tile", "repeat", "pad",
    "atleast_1d", "atleast_2d", "atleast_3d", "matrix_transpose", "permute_dims",
    # Joins and splits.
    "concatenate", "concat", "stack", "vstack", "hstack", "dstack", "column_stack", "block", "unstack",
    "split", "array_split", "hsplit", "vsplit", "dsplit", "delete",
    # Products.
    "dot", "inner", "outer", "tensordot", "einsum", "kron", "vdot", "cross", "convolve", "correlate",
    # Reductions and running totals.
    "sum", "prod", "mean", "std", "var", "max", "min", "amax", "amin", "ptp", "all", "any",
    "argmax", "argmin", "argsort", "sort", "cumsum", "cumprod", "cumulative_sum", "cumulative_prod",
    "average", "median",
    "nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nanmax", "nanmin", "nanargmax", "nanargmin",
    "nancumsum", "nancumprod", "nanmedian",
    "count_nonzero", "diff", "ediff1d", "trace", "gradient", "trapezoid", "cov", "corrcoef",
    # Elementwise functions that are not ufuncs.
    "where", "clip", "round", "around", "real", "imag", "angle", "isclose", "sinc", "i0", "nan_to_num",
    "isneginf", "isposinf", "unwrap",
    # Indexing and searching.
    "take", "take_along_axis", "diag", "diagonal", "tril", "triu", "searchsorted", "nonzero", "argwhere",
    "flatnonzero", "isin", "digitize", "bincount", "unique", "lexsort", "ravel_multi_index", "unravel_index",
    "diag_indices", "tril_indices", "triu_indices", "interp", "select", "extract", "compress", "choose",
})

# jnp.linalg and jnp.fft, by the numpy function of the same name.
JAX_LINALG = frozenset({
    "cholesky", "cond", "cross", "det", "diagonal", "eig", "eigh", "eigvals", "eigvalsh", "inv", "lstsq",
    "matmul", "matrix_norm", "matrix_power", "matrix_rank", "multi_dot", "norm", "outer", "pinv", "qr",
    "slogdet", "solve", "svd", "svdvals", "tensordot", "tensorinv", "tensorsolve", "trace", "vector_norm",
})
JAX_FFT = frozenset({
    "fft", "fft2", "fftn", "ifft", "ifft2", "ifftn", "irfft", "irfft2", "irfftn", "rfft", "rfft2", "rfftn",
    "fftfreq", "rfftfreq", "fftshift", "ifftshift",
})
# jax.random: the samplers that take `(key, shape, dtype)` and return
# floats of that shape. Solved as `zeros(shape, dtype)`.
JAX_RANDOM_MODULE = "jax._src.random.core."
JAX_RANDOM = frozenset({"normal", "uniform", "cauchy", "exponential", "gumbel", "laplace", "logistic"})
# jax.nn: the activations that return a float array as they got it, same
# shape and same dtype. An integer or bool array some refuse and some
# make float, so only a float array is answered for.
JAX_NN_MODULE = "jax.nn."
JAX_NN = frozenset({
    "relu", "relu6", "sigmoid", "softplus", "silu", "swish", "mish", "log_sigmoid", "selu", "gelu", "elu", "celu",
    "leaky_relu", "soft_sign", "hard_sigmoid", "hard_silu", "hard_swish", "hard_tanh", "sparse_plus", "softmax",
    "log_softmax", "squareplus",
})
# The module JAX defines each in, the names it may hold, and numpy's module.
JAX_SUBMODULES = (
    ("jax._src.numpy.linalg.", JAX_LINALG, "numpy.linalg."),
    ("jax._src.numpy.fft.", JAX_FFT, "numpy.fft."),
)

# Methods of `jax.Array` solved by the `numpy.ndarray` method of the same name.
JAX_METHODS = frozenset({
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
    "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__",
    "__matmul__", "__rmatmul__", "__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__",
    "__lshift__", "__rlshift__", "__rshift__", "__rrshift__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__getitem__", "__iter__", "__divmod__", "__rdivmod__",
    "reshape", "ravel", "flatten", "transpose", "swapaxes", "squeeze", "astype", "repeat",
    "sum", "prod", "mean", "std", "var", "max", "min", "all", "any", "argmax", "argmin",
    "argsort", "sort", "cumsum", "cumprod", "dot", "clip", "round", "take", "diagonal", "trace",
    "searchsorted", "nonzero", "compress", "choose",
})

# The ufunc each unary operator of an array is.
JAX_UNARY_OPERATORS = {"__neg__": "negative", "__pos__": "positive", "__abs__": "absolute", "__invert__": "invert"}

# Attributes of `jax.Array`, by the numpy attribute whose hook reads them.
JAX_ATTRIBUTES = {
    "shape": "numpy.ndarray.shape",
    "size": "numpy.ndarray.size",
    "ndim": "numpy.ndarray.ndim",
    "T": "numpy._ArrayOrScalarCommon.T",
    "mT": "numpy.ndarray.mT",
}

# Methods and attributes JAX's stubs type as `Self` whose result does
# have the receiver's shape and dtype.
_SELF_KEEPS = frozenset({"conj", "conjugate", "copy", "block_until_ready", "to_device", "addressable_data"})
# `Self` in the stubs, and the receiver's shape and dtype unless its
# dtype is of this kind: `z.real` and `z.imag` of complex64 are float32,
# and JAX refuses to round a bool array.
_SELF_KEEPS_UNLESS = {"real": "c", "imag": "c", "round": "b"}
_SELF_KEEPS_REAL = frozenset({"real", "imag"})


def imports_jax(node: ImportBase) -> bool:
    """Whether an import statement names JAX."""
    if isinstance(node, Import):
        return any(name == "jax" or name.startswith("jax.") for name, _ in node.ids)
    if isinstance(node, (ImportFrom, ImportAll)):
        return node.relative == 0 and (node.id == "jax" or node.id.startswith("jax."))
    return False


def _carrier(api: Any, shape: Type, dtype: Type, flavor: Flavor = JAX) -> Instance | None:
    """`numty.jax.Array[shape, dtype]`, None when the module is not in the build.

    Read from the module table: `numty` does not import its `jax`
    submodule, so the checker's lookup by dotted name does not find it.
    """
    modules = getattr(api, "modules", None)
    module = modules.get(flavor.module) if modules is not None else None
    sym = module.names.get(flavor.array.rpartition(".")[2]) if module is not None else None
    info = sym.node if sym is not None else None
    if not isinstance(info, TypeInfo):
        return None
    return Instance(info, [shape, dtype])


# The class of a library's own stubs, and numty's subclass of it that holds a shape.
_SUBCLASSES = (
    (JAX_BASE_FULLNAME, JAX_ARRAY_FULLNAME), (TORCH_BASE_FULLNAME, TORCH_TENSOR_FULLNAME),
    (TORCH_BASE_PARAMETER_FULLNAME, TORCH_PARAMETER_FULLNAME), (MLX_BASE_FULLNAME, MLX_ARRAY_FULLNAME),
)


def let_plain_arrays_fit(modules: dict[str, MypyFile]) -> None:
    """Let an array of a library's own class go where numty's subclass of it is declared.

    The hooks give the result of a call numty's class. A function of the
    library that is a value (`act: Callable[[Tensor], Tensor] =
    torch.tanh`) keeps the stubs' own, and no hook sees it compared. An
    array of which nothing is known fits every head, so mypy is told
    that the plain class does, with the field that lets its native
    integers go where `int` is declared. It holds for the class itself
    and not for its subclasses, so two heads are still compared. The
    field must not be in the cache, where mypy reads it back both ways:
    the library's modules are in it before numty's are read.
    """
    for base, array in _SUBCLASSES:
        plain, made = (_class_in(modules, name) for name in (base, array))
        if plain is not None and made is not None and made.type_vars and plain.alt_promote is None:
            unknown: list[Type] = [AnyType(TypeOfAny.special_form) for _ in made.type_vars]
            plain.alt_promote = Instance(made, unknown)


def _class_in(modules: dict[str, MypyFile], fullname: str) -> TypeInfo | None:
    module, _, name = fullname.rpartition(".")
    found = modules.get(module)
    sym = found.names.get(name) if found is not None else None
    return sym.node if sym is not None and isinstance(sym.node, TypeInfo) else None


def unknown_array(api: Any, flavor: Flavor = JAX) -> Instance | None:
    """`numty.jax.Array[Any, Any]`: a JAX array of which nothing is known."""
    return _carrier(api, AnyType(TypeOfAny.special_form), AnyType(TypeOfAny.special_form), flavor)


def unknown_parameter(api: Any) -> Instance | None:
    """`numty.torch.Parameter[Any, Any]`: what `model.parameters()` gives."""
    return unknown_array(api, TORCH._replace(array=TORCH_PARAMETER_FULLNAME))


def widened(api: Any, tp: Type, *, erase: bool = False, flavor: Flavor = JAX) -> Type:
    """`tp` with each plain `jax.Array` made `numty.jax.Array[Any, Any]`.

    JAX's stubs return `jax.Array`. `numty.jax.Array` is a subclass, so
    mypy refuses the plain array where a head is declared: `return
    jnp.unique(x)` in a function declared `-> F32[N]`. An array nothing
    is known of must fit every head, as `ndarray[Any, Any]` fits every
    ndarray. With `erase`, a `numty.jax.Array` loses what it says too.
    The same for `torch.Tensor` and `numty.torch.Tensor` under `TORCH`.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp  # `Nested = int | tuple[Nested, ...]` has no end to read through
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        fullname = proper.type.fullname
        if fullname == flavor.base or (erase and fullname == flavor.array):
            made = unknown_array(api, flavor)
            return tp if made is None else made
        if fullname == TORCH_BASE_PARAMETER_FULLNAME and flavor is TORCH:
            return unknown_parameter(api) or tp
        if proper.args and fullname != flavor.array:
            args = [widened(api, arg, erase=erase, flavor=flavor) for arg in proper.args]
            if any(new is not old for new, old in zip(args, proper.args)):
                return proper.copy_modified(args=args)
        return tp
    if isinstance(proper, TupleType):
        items = [widened(api, item, erase=erase, flavor=flavor) for item in proper.items]
        if any(new is not old for new, old in zip(items, proper.items)):
            return proper.copy_modified(items=items)
        return tp
    if isinstance(proper, UnionType):
        items = [widened(api, item, erase=erase, flavor=flavor) for item in proper.items]
        if any(new is not old for new, old in zip(items, proper.items)):
            return UnionType.make_union(items, proper.line, proper.column)
    return tp


# How an item comes out of a list or dict (`list`, `iter`, `enumerate` and `zip` have a hook: see `builtin_hook`).
CONTAINER_READS = frozenset({
    "builtins.dict.__getitem__", "builtins.dict.get", "builtins.dict.pop", "builtins.dict.values",
    "builtins.dict.items", "builtins.list.__getitem__", "builtins.list.__iter__", "builtins.list.pop",
    # Calls that make another container of the items.
    "collections.OrderedDict", "collections.defaultdict", "collections.deque",
})
# How an item goes into one.
CONTAINER_WRITES = frozenset({
    "builtins.dict.__setitem__", "builtins.dict.setdefault", "builtins.dict.update", "builtins.dict.__ior__",
    "builtins.list.__setitem__", "builtins.list.append", "builtins.list.insert", "builtins.list.extend",
    "builtins.list.__iadd__",
})


def container_read_hook(ctx: FunctionContext | MethodContext) -> Type:
    """An array read from a list or dict of arrays of several dtypes or ranks.

    mypy joins `{"x": F32[2, 5], "y": I64[2]}` to a dict of
    `Tensor[tuple[Literal[2, 5], ...], object]`. No head takes that type,
    so what the arrays do not share is made Any where one is read. A new
    container of them (`deque(items)`) takes any array.
    """
    if not carriers_in_build(ctx.api):
        return ctx.default_return_type
    where = ctx.context
    if isinstance(ctx, MethodContext) and isinstance(where, IndexExpr):
        count = listed_count(ctx, ctx.type, where.base)
        index = None if count is None else _fold_int(where.index)
        if count is not None and index is not None and not -count <= index < count:
            ctx.api.fail(f"index {index} is out of range: gradient returned {count} arrays", where, code=NUMTY_SHAPE)
    return _unjoined(ctx.default_return_type, put=isinstance(ctx, FunctionContext))


def container_write_hook(ctx: MethodSigContext) -> FunctionLike:
    """An array put in a list or dict of arrays of several dtypes or ranks.

    The joined item type is the type of no item, so what the items do
    not share is not asked of another one. A dict of several dtypes
    takes an array of any shape: `batch["mask"] = torch.ones(2)`.
    """
    sig = ctx.default_signature
    if not carriers_in_build(ctx.api):
        return sig
    items = [item.copy_modified(arg_types=[_unjoined(tp, put=True) for tp in item.arg_types]) for item in sig.items]
    return Overloaded(items) if isinstance(sig, Overloaded) else items[0]


def _unjoined(tp: Type, *, put: bool = False) -> Type:
    """`tp` with the shapes and dtypes that joined arrays do not share unknown, `put` for the type of a new item."""
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        items = [_unjoined(item, put=put) for item in proper.items]
        return tp if all(map(operator.is_, items, proper.items)) else UnionType.make_union(items)
    if isinstance(proper, TupleType):
        items = [_unjoined(item, put=put) for item in proper.items]
        return tp if all(map(operator.is_, items, proper.items)) else proper.copy_modified(items=items)
    if not isinstance(proper, Instance) or not proper.args:
        return tp
    if proper.type.fullname not in _CARRIERS:
        if proper.type.fullname in ("builtins.list", "builtins.dict"):
            return tp  # invariant, and its own read comes here
        args = [_unjoined(arg, put=put) for arg in proper.args]
        return tp if all(map(operator.is_, args, proper.args)) else proper.copy_modified(args=args)
    shape, dtype = proper.args
    sizes, kind = get_proper_type(shape), get_proper_type(dtype)
    scalar = get_proper_type(kind.args[0]) if isinstance(kind, Instance) and kind.args else None
    unknown = AnyType(TypeOfAny.special_form)
    if isinstance(sizes, Instance) and sizes.type.fullname == TUPLE_FULLNAME:
        shape = unknown
    if isinstance(kind, Instance) and kind.type.fullname == "builtins.object":
        dtype = unknown
        shape = unknown if put else shape
    elif isinstance(scalar, Instance) and scalar.type.fullname in _JOINED_SCALARS:
        dtype = unknown
    return tp if shape is proper.args[0] and dtype is proper.args[1] else proper.copy_modified(args=[shape, dtype])


def widen_hook(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    """The hook of a JAX name no solver answers: the stubs' type, with `jax.Array` made to fit a head."""
    return widened(ctx.api, _default(ctx))


# Functions that run another one on parts of its arguments: on one row, or
# on the share of one device. The stubs give the result the type of the
# function itself.
MAPS = {
    "jax._src.api.vmap": JAX, "jax._src.shard_map.shard_map": JAX, "jax._src.shard_map.smap": JAX,
    "torch._functorch.apis.vmap": TORCH, "torch._functorch.apis.chunk_vmap": TORCH, "mlx.core.vmap": MLX,
}
JAX_JIT = "jax._src.api.jit"
JAX_SCAN = "jax._src.lax.control_flow.loops.scan"


def _without_sizes(api: Any, tp: Type, flavor: Flavor) -> Type:
    """The type of a stack of `tp`, or of a part of one: an array of unknown shape, and `Any` for the rest.

    A container keeps its arrays and its names apart. A number, or an
    object of a class of the user's, is something else as a stack.
    """
    any_type = AnyType(TypeOfAny.special_form)
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return any_type
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if proper.type.has_base(flavor.base):
            if all(isinstance(get_proper_type(arg), AnyType) for arg in proper.args):
                return tp
            return unknown_array(api, flavor) or any_type
        if proper.args and proper.type.fullname.startswith(("builtins.", "typing.", "collections.")):
            return proper.copy_modified(args=[_without_sizes(api, arg, flavor) for arg in proper.args])
        return tp if proper.type.fullname == "builtins.str" else any_type
    if isinstance(proper, TupleType):
        if proper.partial_fallback.type.fullname != TUPLE_FULLNAME:
            return any_type
        return proper.copy_modified(items=[_without_sizes(api, item, flavor) for item in proper.items])
    if isinstance(proper, UnionType):
        return UnionType.make_union([_without_sizes(api, item, flavor) for item in proper.items])
    return tp if isinstance(proper, (AnyType, NoneType, TypeVarLikeType)) else any_type


def mapped_function(api: Any, tp: Type, flavor: Flavor) -> Type:
    """The type of `jax.vmap(f)`, for `f` of type `tp`: its parameters, and no size.

    `f` is written for one row, and the mapped function takes and
    returns a stack of them, along axes that `in_axes` and `out_axes`
    choose. So a parameter whose type says more than "an array" takes
    anything, and an array of the result has an unknown shape. A type
    variable that no parameter has any more can be anything too.
    """
    proper = get_proper_type(tp)
    if isinstance(proper, Overloaded):
        items = [mapped_function(api, item, flavor) for item in proper.items]
        return Overloaded([item for item in items if isinstance(item, CallableType)])
    if isinstance(proper, (AnyType, TypeVarLikeType)):
        return tp
    any_type = AnyType(TypeOfAny.special_form)
    function = api.named_generic_type("builtins.function", [])
    if not isinstance(proper, CallableType) or proper.is_type_obj():
        return CallableType([any_type, any_type], [ARG_STAR, ARG_STAR2], [None, None], any_type, function)
    formals = [
        formal if _without_sizes(api, formal, flavor) == formal else any_type for formal in proper.arg_types
    ]
    ret = widened(api, _without_sizes(api, proper.ret_type, flavor), flavor=flavor)
    left = {tv.id for formal in formals for tv in get_all_type_vars(formal)}
    ret = erase_typevars(ret, {tv.id for tv in proper.variables} - left)
    free = all(has_no_typevars(part) for part in (*formals, ret))
    variables = [] if free else [tv for tv in proper.variables if tv.id in left]
    return proper.copy_modified(
        arg_types=formals, ret_type=ret, variables=variables, type_guard=None, type_is=None
    )


def mapped_function_hook(ctx: FunctionContext, flavor: Flavor) -> Type:
    """`jax.vmap(f)`, `torch.vmap(f)`, `mx.vmap(f)`, `jax.shard_map(f, ...)`."""
    if ctx.arg_types and ctx.arg_types[0]:
        return mapped_function(ctx.api, ctx.default_return_type, flavor)
    # `@jax.shard_map(mesh=mesh, ...)`: the function comes with the next call.
    any_type = AnyType(TypeOfAny.special_form)
    function = ctx.api.named_generic_type("builtins.function", [])
    return CallableType([any_type], [ARG_POS], [None], any_type, function)


def scan_signature(sig: FunctionLike) -> FunctionLike:
    """`jax.lax.scan` with the row its step takes, and the stack of what it returns, not known.

    The stubs write one `X` for the row and for the stack of rows `xs`,
    and one `Y` for what a step returns and for the stack of those. True
    of the plain `jax.Array`, false of an array with a shape. The carry
    is one type everywhere, and stays checked.
    """
    if not isinstance(sig, CallableType) or len(sig.variables) != 3:
        return sig
    ret = get_proper_type(sig.ret_type)
    if not isinstance(ret, TupleType) or len(ret.items) != 2:
        return sig
    any_type = AnyType(TypeOfAny.special_form)
    row = sig.variables[1]
    return expand_type(sig, {row.id: any_type}).copy_modified(
        ret_type=ret.copy_modified(items=[ret.items[0], any_type]),
        variables=[v for v in sig.variables if v.id != row.id],
    )


def scan_signature_hook(ctx: FunctionSigContext) -> FunctionLike:
    return scan_signature(ctx.default_signature)


def scan_hook(ctx: FunctionContext) -> Type:
    """`jax.lax.scan(step, init, xs)`: the last carry, and a stack of each array a step returns."""
    ret = get_proper_type(ctx.default_return_type)
    step = get_proper_type(ctx.arg_types[0][0]) if ctx.arg_types and ctx.arg_types[0] else None
    made = get_proper_type(step.ret_type) if isinstance(step, CallableType) else None
    if isinstance(ret, TupleType) and isinstance(made, TupleType) and len(ret.items) == len(made.items) == 2:
        rows = _without_sizes(ctx.api, made.items[1], JAX)
        if has_no_typevars(rows):
            ret = ret.copy_modified(items=[ret.items[0], rows])
    return widened(ctx.api, ctx.default_return_type if ret is None else ret)


def container_signature_hook(
    ctx: FunctionSigContext | MethodSigContext, sig: FunctionLike | None = None
) -> FunctionLike:
    """A formal `list[torch.Tensor]` that takes a variable of type `list[numty.torch.Tensor[...]]`.

    `numty.torch.Tensor` is a subclass and `list` is invariant, so mypy
    refuses `rows = [torch.zeros(3)]; torch.stack(rows)`, which it takes
    without the plugin. The formal gets the item type of the actual.
    `dict[str, torch.Tensor]`, `list[nn.Linear]` and the formals of JAX
    and MLX the same.
    """
    if sig is None:
        sig = ctx.default_signature
    try:
        root = getattr(getattr(ctx.api, "tree", None), "fullname", "").partition(".")[0]
        if not isinstance(sig, CallableType) or root in LIBRARY_PACKAGES:
            return sig
        formals = list(sig.arg_types)
        for i, exprs in enumerate(ctx.args[: len(formals)]):
            if len(exprs) == 1 and not isinstance(exprs[0], _IN_CONTEXT) and invariant_formals(formals[i]):
                formals[i] = _with_actual(formals[i], _quiet_type(ctx, exprs[0]))
        return sig if formals == list(sig.arg_types) else sig.copy_modified(arg_types=formals)
    except Exception:
        _swallowed(ctx, "container_signature_hook")
        return sig


# What mypy types by the formal, so it fits: a list display is a `list[torch.Tensor]` where one is asked for.
_IN_CONTEXT = (ListExpr, TupleExpr, DictExpr, ListComprehension)
_ARRAY_BASES = (JAX_BASE_FULLNAME, TORCH_BASE_FULLNAME, MLX_BASE_FULLNAME)
_LAYER_MODULES = ("torch.nn.", "mlx.nn.")


def invariant_formals(formal: Type) -> list[Instance]:
    """The `list[A]` and `dict[K, A]` of a formal, in a union too, `A` a class (or `None`) numty has a subclass of."""
    proper = get_proper_type(formal)
    if isinstance(proper, UnionType):
        return [found for item in proper.items for found in invariant_formals(item)]
    if not isinstance(proper, Instance) or proper.type.fullname not in ("builtins.list", "builtins.dict"):
        return []
    item = get_proper_type(proper.args[-1])
    for held in map(get_proper_type, item.items if isinstance(item, UnionType) else [item]):
        if isinstance(held, Instance) and held.type.fullname.startswith((*_ARRAY_BASES, *_LAYER_MODULES)):
            return [proper]
    return []


def _stands_for(tp: Type, wanted: Type) -> bool:
    """Whether `tp` is numty's subclass of an array class, or of the layer class `wanted` itself."""
    proper, plain = get_proper_type(tp), get_proper_type(wanted)
    if not isinstance(proper, Instance) or proper.type.module_name not in CARRIER_MODULES:
        return isinstance(proper, NoneType)
    if not isinstance(plain, Instance) or not plain.type.fullname.startswith(_LAYER_MODULES):
        return True
    return any(base.type is plain.type for base in proper.type.bases)


def _with_actual(formal: Type, actual: Type) -> Type:
    """`formal`, taking each list or dict of `actual` too whose items are of numty's subclass."""
    formals = invariant_formals(formal)
    proper = get_proper_type(actual)
    more: list[Type] = []
    for given in proper.items if isinstance(proper, UnionType) else [proper]:
        have = get_proper_type(given)
        for wanted in formals:
            if not isinstance(have, Instance) or not have.type.has_base(wanted.type.fullname):
                continue
            made = map_instance_to_supertype(have, wanted.type)
            item = get_proper_type(made.args[-1])
            held = [get_proper_type(tp) for tp in (item.items if isinstance(item, UnionType) else [item])]
            if (
                all(_stands_for(tp, wanted.args[-1]) for tp in held)
                and is_subtype(item, wanted.args[-1])
                and all(map(is_same_type, made.args[:-1], wanted.args))
            ):
                more.append(made)
    if not more:
        return formal
    whole = get_proper_type(formal)
    rest = whole.items if isinstance(whole, UnionType) else [whole]
    return UnionType.make_union([*more, *(item for item in rest if get_proper_type(item) not in formals)])


def _jax_dtype(ctx: FunctionContext | MethodContext | AttributeContext, dtype: Type) -> Type:
    """A dtype as JAX makes it: `dtype[float64]` is `dtype[float32]` in the 32-bit mode."""
    name = _dtype_fullname(dtype)
    if name is None:
        return dtype
    made = _library_fullname(name)
    if made == name:
        return dtype
    # Only the context's `api` is read, which an attribute's context has too.
    built = _construct_dtype(cast("FunctionContext", ctx), made)
    if built is None:
        return dtype
    return _marked_weak(built) if _maybe_weak(dtype) else built


# JAX types an array weakly when its dtype comes from a Python number alone
# (`jnp.where(q, 1.0, 0.0)`, `counts + 0.5`): it is float32 on its own, and
# gives way to float16 as a Python number does. The dtype of such an array
# holds this mark. It says "maybe": a variable keeps the mark when a strong
# array is assigned to it. So where the two answers differ, the dtype is
# unknown.
_WEAK = "__numty_weak"
# The calls whose result JAX types weakly when no array of its kind goes in.
_MAKES_WEAK = JAX_UFUNC_FUNCTIONS | frozenset({
    "where", "full", "asarray", "array", "select", "clip", "broadcast_to", "atleast_1d", "atleast_2d", "atleast_3d",
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
    "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__", *JAX_UNARY_OPERATORS,
    "__matmul__", "__rmatmul__", "dot", "inner", "vdot", "tensordot", "einsum", "interp", "det", "cond",
})
# The arguments that have no part in the dtype of the result.
_NO_DTYPE = frozenset({"condition", "condlist", "shape", "axis", "decimals"})
# The calls whose result has the dtype of the first array, whatever the others are.
_FIRST_DTYPE = frozenset({
    "__getitem__", "take", "take_along_axis", "compress", "repeat", "roll", "pad", "delete", "full_like",
})
# The calls whose result has a dtype of its own (a position is int32), or an array in the dtype of each argument.
_OWN_DTYPE = frozenset({"searchsorted", "digitize", "meshgrid", "broadcast_arrays"})
# An array of an unknown dtype holds the dtype it would have if no operand
# were weak. A reduction has no answer for an unknown dtype, so it is
# solved with this one, for the shape (`_with_shape`).
_IF_STRONG = "__numty_if_strong"
_KIND_RANKS = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}
_KIND_NUMBERS = {"i": "builtins.int", "u": "builtins.int", "f": "builtins.float", "c": "builtins.complex"}
_NUMBER_RANKS = {"builtins.bool": 0, "builtins.int": 1, "builtins.float": 2, "builtins.complex": 3}


def _maybe_weak(dtype: Type) -> bool:
    proper = get_proper_type(dtype)
    return isinstance(proper, Instance) and proper.extra_attrs is not None and _WEAK in proper.extra_attrs.attrs


def _marked_weak(dtype: Type) -> Type:
    proper = get_proper_type(dtype)
    return proper.copy_with_extra_attr(_WEAK, NoneType()) if isinstance(proper, Instance) else dtype


class _DtypeOperands(NamedTuple):
    """What decides the dtype of a result.

    Attributes:
        arrays: The dtype of each array and numpy scalar.
        numbers: The place of each Python number in bool, int, float, complex.
    """

    arrays: list[Type]
    numbers: list[int]


def _dtype_operands(ctx: FunctionContext | MethodContext, name: str) -> _DtypeOperands:
    found = _DtypeOperands([], [])
    # `jnp.array(2.0)` is weak, and `jnp.array([2.0])` is not.
    bare = name in ("array", "asarray")

    def read(tp: Type, expr: Expression | None) -> None:
        if bare and _is_sequence(tp):
            return
        if isinstance(expr, (ListExpr, TupleExpr)):
            for item in expr.items:
                read(_quiet_type(ctx, item), item)
            return
        proper = get_proper_type(tp)
        if isinstance(proper, (UnionType, TupleType)):
            for item in proper.items:
                read(item, None)
            return
        parts = _parts_or_unpack(proper)
        if parts is not None:
            found.arrays.append(parts[1])
            return
        spec = _scalar_spec(proper)
        if spec is not None and spec[0] == "weak":
            found.numbers.append(_NUMBER_RANKS.get(spec[1], 0))
        elif _is_numpy_scalar(proper) and isinstance(proper, Instance):
            found.arrays.append(_scalar_dtype(ctx, proper))
        elif isinstance(proper, Instance) and proper.type.fullname == "builtins.list" and proper.args:
            read(proper.args[0], None)

    if isinstance(ctx, MethodContext):
        read(ctx.type, None)
    for i, (formal, types, exprs) in enumerate(zip(ctx.callee_arg_names, ctx.arg_types, ctx.args)):
        # The condition of `where` has no name for mypy: it is positional only.
        if formal not in _NO_DTYPE and (i or name != "where"):
            for tp, expr in zip(types, exprs):
                read(tp, expr)
    return found


def _is_sequence(tp: Type) -> bool:
    proper = get_proper_type(tp)
    return isinstance(proper, TupleType) or (isinstance(proper, Instance) and proper.type.has_base("typing.Sequence"))


def _promotes_otherwise(weak: Type, strong: Type) -> bool:
    """Whether an array marked weak gives another dtype with one of `strong` than a strong array of its dtype."""
    name, other, kind = _dtype_fullname(weak), _dtype_fullname(strong), _dtype_kind_size(weak)
    number = None if kind is None else _KIND_NUMBERS.get(kind[0])
    if name is None or other is None or number is None:
        return False
    return _result_type([("strong", name), ("strong", other)]) != _result_type([("weak", number), ("strong", other)])


def _unsure_array(array: Instance, if_strong: Type) -> Instance:
    """An array with an unknown dtype, which holds the one a solver gives it (`_IF_STRONG`)."""
    unknown = array.copy_modified(args=[array.args[0], AnyType(TypeOfAny.special_form)])
    return unknown.copy_with_extra_attr(_IF_STRONG, if_strong)


def _if_strong(tp: Type | None) -> Type | None:
    """The dtype an array of an unknown dtype holds, else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != JAX_ARRAY_FULLNAME or proper.extra_attrs is None:
        return None
    return proper.extra_attrs.attrs.get(_IF_STRONG) if isinstance(get_proper_type(proper.args[1]), AnyType) else None


def _as_strong(tp: Type) -> Type:
    dtype, proper = _if_strong(tp), get_proper_type(tp)
    if dtype is None or not isinstance(proper, Instance):
        return tp
    plain = proper.copy_modified(args=[proper.args[0], dtype])
    plain.extra_attrs = None
    return plain


def _with_shape(ctx: Any, name: str, solve: Callable[..., Type]) -> Type:
    """What `solve` answers, with the shape too where an operand has an unknown dtype and holds a likely one."""
    result = solve(ctx)
    held = [] if isinstance(ctx, AttributeContext) else [
        dtype
        for group in ctx.args for expr in group
        for item in (expr.items if isinstance(expr, (ListExpr, TupleExpr)) else [expr])
        if (dtype := _if_strong(ctx.api.lookup_type_or_none(item))) is not None
    ]
    swapped = ctx
    if not isinstance(ctx, FunctionContext):
        swapped = swapped._replace(type=_as_strong(ctx.type))
        held += [dtype for dtype in [_if_strong(ctx.type)] if dtype is not None]
    if not isinstance(ctx, AttributeContext):
        swapped = swapped._replace(arg_types=[[_as_strong(tp) for tp in group] for group in ctx.arg_types])
        held += [dtype for group in ctx.arg_types for tp in group if (dtype := _if_strong(tp)) is not None]
    if not held:
        return result
    exact = not isinstance(ctx, AttributeContext) and (
        _explicit_dtype(ctx) or (name in _FIRST_DTYPE and _if_strong(_receiver_and_args(ctx)[0]) is None)
    )
    return _merged(result, solve(swapped), held[0], exact)


def _padded(items: Sequence[Type], count: int) -> Sequence[Type | None]:
    return items if len(items) == count else [None] * count


def _merged(honest: Type | None, likely: Type, dtype: Type, exact: bool) -> Type:
    """The dtype of `honest` where it has one, with the shape of `likely`, solved with a dtype that is not sure.

    `dtype` is what the result holds when `likely` has none, and with
    `exact` the call names its own.
    """
    first, second = get_proper_type(honest), get_proper_type(likely)
    if isinstance(second, (TupleType, UnionType)):
        known = first.items if isinstance(first, (TupleType, UnionType)) and type(first) is type(second) else []
        items = [
            _merged(old, new, dtype, exact) for old, new in zip(_padded(known, len(second.items)), second.items)
        ]
        return second.copy_modified(items=items) if isinstance(second, TupleType) else UnionType.make_union(items)
    if not isinstance(second, Instance):
        return likely if honest is None else honest
    if second.type.fullname != JAX_ARRAY_FULLNAME:
        known = first.args if isinstance(first, Instance) and first.type is second.type else []
        return second.copy_modified(args=[
            _merged(old, new, dtype, exact) for old, new in zip(_padded(known, len(second.args)), second.args)
        ])
    if isinstance(first, Instance) and first.type is second.type:
        if _dtype_kind_size(first.args[1]) is not None:
            return first
        if not isinstance(get_proper_type(first.args[0]), AnyType):
            second = second.copy_modified(args=[first.args[0], second.args[1]])
    kind = _dtype_kind_size(second.args[1])
    if kind is not None and (exact or kind[0] == "b"):
        return second
    return _unsure_array(second, dtype if kind is None else second.args[1])


def _with_weak_types(ctx: FunctionContext | MethodContext, name: str, result: Type) -> Type:
    """The answer of the call `name`, by JAX's weak types (`_WEAK`): marked, or with an unknown dtype."""
    proper = get_proper_type(result)
    if isinstance(proper, (UnionType, TupleType)):
        items = [_with_weak_types(ctx, name, item) for item in proper.items]
        if all(map(operator.is_, items, proper.items)):
            return result
        return UnionType.make_union(items) if isinstance(proper, UnionType) else proper.copy_modified(items=items)
    if not isinstance(proper, Instance) or proper.type.fullname != JAX_ARRAY_FULLNAME or len(proper.args) != 2:
        return result
    shape, dtype = proper.args
    kind = _dtype_kind_size(dtype)
    if kind is None or kind[0] == "b" or name in _OWN_DTYPE or _explicit_dtype(ctx):
        return result
    arrays, numbers = _dtype_operands(ctx, name)
    marked = [tp for tp in arrays if _maybe_weak(tp)]
    if name in _FIRST_DTYPE:
        # An item of a weak array (`w[0]`) is weak too.
        same = any(_dtype_fullname(tp) == _dtype_fullname(dtype) for tp in marked)
        return proper.copy_modified(args=[shape, _marked_weak(dtype)]) if same else result
    strong = [tp for tp in arrays if not _maybe_weak(tp)]
    if any(_promotes_otherwise(one, other) for one in marked for other in strong):
        return _unsure_array(proper, dtype)
    if name not in _MAKES_WEAK:
        return result
    rank = _KIND_RANKS[kind[0]]
    ranks = [_KIND_RANKS.get(found[0], 0) if (found := _dtype_kind_size(tp)) else rank for tp in strong]
    given = numbers + [_KIND_RANKS.get(found[0], 0) for tp in marked if (found := _dtype_kind_size(tp))]
    # `sin(2)` is float32 of an int, and weak. `sin(counts)` and `counts / 2` are float32 too, and strong.
    weak = rank in given and rank not in ranks if strong else bool(given)
    if weak is _maybe_weak(dtype):
        return result
    if weak:
        return proper.copy_modified(args=[shape, _marked_weak(dtype)])
    plain = get_proper_type(dtype)
    assert isinstance(plain, Instance)
    plain = plain.copy_modified()
    plain.extra_attrs = None
    return proper.copy_modified(args=[shape, plain])


def as_jax(ctx: FunctionContext | MethodContext | AttributeContext, tp: Type, flavor: Flavor = JAX) -> Type:
    """A solver's answer as JAX returns it.

    `numpy.ndarray[S, D]` is `numty.jax.Array[S, D]`, a numpy scalar is
    an array of no axes (JAX has no scalar types), and each element type
    is the one JAX makes. Tuples, unions and the arguments of a generic
    (`list[ndarray]` from a split) are read through. Call it in JAX
    mode. Under `TORCH` the same, for `numty.torch.Tensor`, in torch
    mode.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        fullname = proper.type.fullname
        if fullname in (NDARRAY_FULLNAME, flavor.array) and len(proper.args) == 2:
            dtype = _jax_dtype(ctx, proper.args[1])
            if fullname == flavor.array and dtype is proper.args[1]:
                return tp
            made = _carrier(ctx.api, proper.args[0], dtype, flavor)
            return tp if made is None else made
        if _is_numpy_scalar(proper):
            if _dtype_kind_size(_scalar_dtype(ctx, proper)) is None:
                # A scalar of no one element type (`np.floating[Any]`): an
                # array of no axes whose dtype is not known.
                dtype = AnyType(TypeOfAny.special_form)
            else:
                dtype = _jax_dtype(ctx, _scalar_dtype(ctx, proper))
            empty = TupleType([], ctx.api.named_generic_type(TUPLE_FULLNAME, [fallback_any()]))
            made = _carrier(ctx.api, empty, dtype, flavor)
            return tp if made is None else made
        if proper.args and fullname != flavor.base:
            args = [as_jax(ctx, arg, flavor) for arg in proper.args]
            if any(new is not old for new, old in zip(args, proper.args)):
                return proper.copy_modified(args=args)
        return tp
    if isinstance(proper, TupleType):
        items = [as_jax(ctx, item, flavor) for item in proper.items]
        if any(new is not old for new, old in zip(items, proper.items)):
            return proper.copy_modified(items=items)
        return tp
    if isinstance(proper, UnionType):
        items = [as_jax(ctx, item, flavor) for item in proper.items]
        if any(new is not old for new, old in zip(items, proper.items)):
            return UnionType.make_union(items, proper.line, proper.column)
        return tp
    return tp


def _scalar_dtype(ctx: FunctionContext | MethodContext | AttributeContext, scalar: Instance) -> Type:
    return ctx.api.named_generic_type(DTYPE_FULLNAME, [scalar])


def _default(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
    return ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type


def _with_counts(ctx: FunctionContext | MethodContext | AttributeContext) -> Any:
    """The context with a list of a known number of arrays (`jnp.gradient(x)`) as a tuple of them."""
    if not isinstance(ctx, FunctionContext):
        return ctx
    types = [
        [_counted(ctx, tp, expr) for tp, expr in zip(group, exprs)] for group, exprs in zip(ctx.arg_types, ctx.args)
    ]
    same = all(new is old for news, olds in zip(types, ctx.arg_types) for new, old in zip(news, olds))
    return ctx if same else ctx._replace(arg_types=types)


def _counted(ctx: FunctionContext, tp: Type, expr: Expression) -> Type:
    count = listed_count(ctx, tp, expr)
    proper = get_proper_type(tp)
    if count is None or not isinstance(proper, Instance):
        return tp
    return TupleType([proper.args[0]] * count, ctx.api.named_generic_type(TUPLE_FULLNAME, [proper.args[0]]))


def jax_hook(
    hook: Callable[..., Type] | None,
    *,
    name: str = "",
    bail: Callable[..., Type] | None = None,
) -> Callable[..., Type] | None:
    """A NumPy hook, answering for JAX: run in JAX mode, its answer made JAX's.

    Args:
        hook: The NumPy hook.
        name: The JAX function or method, for the calls JAX takes
            otherwise than NumPy (`_JAX_GUARDS`).
        bail: What answers where the hook has no answer, in place of the
            stubs' type: a member the stubs type as `Self` must not keep
            the receiver's shape when the solver could not say.
    """
    if bail is None:
        bail = widen_hook
    if hook is None:
        return bail
    own = _JAX_DTYPES.get(name)
    solve = flavored_hook(hook if own is None else own(hook), JAX, guard=_JAX_GUARDS.get(name), bail=bail)

    def solved(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
        try:
            return _with_shape(_with_counts(ctx), name, answer)
        except Exception:
            _swallowed(ctx, "jax_hook")
            return bail(ctx)

    def answer(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
        result = solve(ctx)
        if isinstance(ctx, AttributeContext) or not name:
            return result
        with jax_mode():
            try:
                return _with_weak_types(ctx, name, result)
            except Exception:
                _swallowed(ctx, "jax_hook")
                return result

    return solved


def flavored_hook(
    hook: Callable[..., Type],
    flavor: Flavor,
    *,
    guard: Callable[[Any], bool] | None,
    bail: Callable[..., Type],
) -> Callable[..., Type]:
    """A NumPy hook answering for a library: run in its mode, its answer made the library's.

    Args:
        hook: The NumPy hook.
        flavor: The library.
        guard: True for a call the library takes otherwise than NumPy:
            the hook is not run.
        bail: What answers where the hook has no answer.
    """

    def solved(ctx: FunctionContext | MethodContext | AttributeContext) -> Type:
        default = _default(ctx)
        with flavor.mode():
            try:
                if guard is not None and not isinstance(ctx, AttributeContext) and guard(ctx):
                    result = default
                else:
                    result = hook(ctx)
                if result is default:
                    return bail(ctx)
                return widened(ctx.api, as_jax(ctx, result, flavor), flavor=flavor)
            except Exception:
                _swallowed(ctx, "jax_hook")
                return bail(ctx)

    return solved


def _receiver_and_args(ctx: FunctionContext | MethodContext) -> list[Type]:
    types = [tp for group in ctx.arg_types for tp in group]
    return [ctx.type, *types] if isinstance(ctx, MethodContext) else types


def _first_array(ctx: FunctionContext | MethodContext) -> tuple[list[int | Type], Type] | None:
    types = _receiver_and_args(ctx)
    return _parts_or_unpack(types[0]) if types else None


def _guard_round(ctx: FunctionContext | MethodContext) -> bool:
    """JAX refuses to round a bool array, where NumPy answers float16."""
    parts = _first_array(ctx)
    kind = None if parts is None else _dtype_kind_size(parts[1])
    return kind is None or kind[0] == "b"


def _guard_no_axes(ctx: FunctionContext | MethodContext) -> bool:
    """JAX refuses an axis of an array with no axes, where NumPy takes axis 0 and -1."""
    parts = _first_array(ctx)
    return parts is not None and not parts[0] and _formal_pair(ctx, "axis") is not None


def _guard_getitem(ctx: FunctionContext | MethodContext) -> bool:
    """`x[[0, 2]]`: JAX refuses a list as the whole key, where NumPy reads an array of positions."""
    exprs = [expr for group in ctx.args for expr in group]
    if len(exprs) == 1 and isinstance(exprs[0], ListExpr):
        ctx.api.fail(
            "JAX does not take a list as an index: write a tuple or an array (x[jnp.array([0, 2])])",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return True
    return False


def _guard_complex(ctx: FunctionContext | MethodContext) -> bool:
    """`clip` and `divmod`: JAX refuses a complex operand of either."""
    for tp in _receiver_and_args(ctx):
        parts = _parts_or_unpack(tp)
        kind = _dtype_kind_size(parts[1]) if parts is not None else None
        proper = get_proper_type(tp)
        if kind is not None and kind[0] == "c":
            return True
        if isinstance(proper, Instance) and proper.type.fullname == "builtins.complex":
            return True
    return False


def _positional_ranks(ctx: FunctionContext | MethodContext) -> list[int | None]:
    """The number of axes of each positional argument, None where it is not known."""
    ranks: list[int | None] = []
    for types, kinds in zip(ctx.arg_types, ctx.arg_kinds):
        for tp, kind in zip(types, kinds):
            if kind != ARG_POS:
                continue
            parts = _parts_or_unpack(tp)
            variadic = parts is None or any(isinstance(dim, UnpackType) for dim in parts[0])
            ranks.append(None if parts is None or variadic else len(parts[0]))
    return ranks


def _guard_matrix(ctx: FunctionContext | MethodContext) -> bool:
    """`tril`, `triu`: JAX wants two axes or more, where NumPy makes a vector a matrix."""
    ranks = _positional_ranks(ctx)
    return not ranks or ranks[0] is None or ranks[0] < 2


def _guard_vectors(ctx: FunctionContext | MethodContext) -> bool:
    """`meshgrid`, `convolve`, `correlate`: JAX wants each array to have one axis."""
    return any(rank != 1 for rank in _positional_ranks(ctx))


def _array_kinds(ctx: FunctionContext | MethodContext) -> list[tuple[str, int] | None]:
    """The dtype kind and size of each array among the receiver and the arguments."""
    found = [_parts_or_unpack(tp) for tp in _receiver_and_args(ctx)]
    return [_dtype_kind_size(parts[1]) for parts in found if parts is not None]


def _guard_convolve(ctx: FunctionContext | MethodContext) -> bool:
    """`convolve`, `correlate`: one axis each, and JAX makes integer arrays its default float."""
    if _guard_vectors(ctx):
        return True
    return not any(kind is not None and kind[0] in "fc" for kind in _array_kinds(ctx))


def _guard_cross(ctx: FunctionContext | MethodContext) -> bool:
    """`cross` of bool arrays: JAX refuses the subtraction in it."""
    kinds = _array_kinds(ctx)
    return bool(kinds) and all(kind is None or kind[0] == "b" for kind in kinds)


def _guard_fft(ctx: FunctionContext | MethodContext) -> bool:
    """JAX transforms an array of no axes as it is, and refuses float16.

    With 64-bit types on, it makes an integer array complex64 where
    NumPy makes it complex128.
    """
    parts = _first_array(ctx)
    if parts is None or not parts[0]:
        return True
    kind = _dtype_kind_size(parts[1])
    return kind is None or kind == ("f", 2) or (jax_x64() and kind[0] not in "fc")


def _guard_float_result(ctx: FunctionContext | MethodContext) -> bool:
    """`linalg.norm`, `inv`, `det`: the element types JAX answers otherwise than NumPy.

    With 64-bit types on, JAX makes an integer array float32 or float64
    by its width, where NumPy makes it float64.
    """
    kinds = _array_kinds(ctx)
    if any(kind is None or kind == ("f", 2) for kind in kinds):
        # float16: JAX takes it in `det` and refuses it in `svd`, NumPy refuses it in both.
        return True
    return jax_x64() and any(kind is not None and kind[0] not in "fc" for kind in kinds)


def _guard_wide_integers(ctx: FunctionContext | MethodContext) -> bool:
    """`angle`, `gradient` of an integer array with 64-bit types on.

    JAX makes `angle` of any integer float64 and `gradient` of one below
    64 bits float32; NumPy goes by the integer's width in the first and
    answers float64 in the second.
    """
    return jax_x64() and any(kind is None or kind[0] not in "fc" for kind in _array_kinds(ctx))


def _guard_arange(ctx: FunctionContext | MethodContext) -> bool:
    """`arange(n, dtype=bool)`: JAX refuses it, NumPy counts in bools."""
    pair = _formal_pair(ctx, "dtype")
    expr = None if pair is None else pair[1]
    return isinstance(expr, RefExpr) and expr.fullname in (
        "builtins.bool", "numpy.bool", "numpy.bool_", "jax.numpy.bool_", "jax.numpy.bool",
    )


def _guard_covariance(ctx: FunctionContext | MethodContext) -> bool:
    """`cov`, `corrcoef`: JAX keeps float16, and float32 with 64-bit types on, where NumPy widens both."""
    kinds = _array_kinds(ctx)
    if jax_x64():
        return any(kind != ("f", 8) for kind in kinds)
    return any(kind is None or kind == ("f", 2) for kind in kinds)


def _guard_positions(ctx: FunctionContext | MethodContext) -> bool:
    """`searchsorted`, `digitize`: JAX answers int32 positions with 64-bit types on too."""
    return jax_x64()


def _guard_scalar(ctx: FunctionContext | MethodContext) -> bool:
    """`sort`, `argsort`: JAX refuses an array of no axes, where NumPy sorts its one element."""
    parts = _first_array(ctx)
    return parts is None or not parts[0]


def _guard_inverse_real(ctx: FunctionContext | MethodContext) -> bool:
    """`irfft` of one point along an axis: JAX returns no points, NumPy refuses."""
    parts = _first_array(ctx)
    return _guard_fft(ctx) or parts is None or any(dim == 1 for dim in parts[0])


def _guard_power(ctx: FunctionContext | MethodContext) -> bool:
    """A bool array in a power: JAX answers its default integer, NumPy int8.

    `b ** k` for a Python int `k` written as a literal is answered by
    the rule for JAX's operator (`_broadcast._bool_power`).
    """
    kinds = _array_kinds(ctx)
    if (
        isinstance(ctx, MethodContext)
        and isinstance(ctx.context, OpExpr)
        and ctx.context.op == "**"
        and kinds == [("b", 1)]
        and _literal_int(ctx.context.right)
    ):
        return False
    return any(kind is None or kind[0] == "b" for kind in kinds)


def _literal_int(expr: Expression) -> bool:
    """Whether an expression is a Python int literal, negated or not."""
    if isinstance(expr, UnaryExpr) and expr.op == "-":
        expr = expr.expr
    return isinstance(expr, IntExpr)


def _guard_einsum(ctx: FunctionContext | MethodContext) -> bool:
    """A label repeated in one operand (`'ii'`): JAX broadcasts the two axes, NumPy wants them equal."""
    exprs = [expr for group in ctx.args for expr in group]
    if not exprs or not isinstance(exprs[0], StrExpr):
        return True
    operands = exprs[0].value.partition("->")[0].split(",")
    return any(len(set(letters)) != len(letters) for letters in (
        [ch for ch in operand if ch.isalpha()] for operand in operands
    ))


# Calls JAX takes otherwise than NumPy and no rule of shaperules decides:
# True keeps the solver's answer for NumPy out. Each runs before the
# solver, so it reports nothing either.
_JAX_GUARDS: dict[str, Callable[[Any], bool]] = {
    "round": _guard_round,
    "around": _guard_round,
    "take": _guard_no_axes,
    "cumsum": _guard_no_axes,
    "cumprod": _guard_no_axes,
    "nancumsum": _guard_no_axes,
    "nancumprod": _guard_no_axes,
    "__getitem__": _guard_getitem,
    "clip": _guard_complex,
    "divmod": _guard_complex,
    "__divmod__": _guard_complex,
    "__rdivmod__": _guard_complex,
    "tril": _guard_matrix,
    "triu": _guard_matrix,
    "meshgrid": _guard_vectors,
    "convolve": _guard_convolve,
    "correlate": _guard_convolve,
    "cross": _guard_cross,
    "angle": _guard_wide_integers,
    "gradient": _guard_wide_integers,
    "einsum": _guard_einsum,
    "argmax": _guard_complex,
    "argmin": _guard_complex,
    "nanargmax": _guard_complex,
    "nanargmin": _guard_complex,
    "sort": _guard_scalar,
    "argsort": _guard_scalar,
    "arange": _guard_arange,
    "searchsorted": _guard_positions,
    "digitize": _guard_positions,
    "cov": _guard_covariance,
    "corrcoef": _guard_covariance,
    "power": _guard_power,
    "pow": _guard_power,
    "float_power": _guard_power,
    "__pow__": _guard_power,
    "__rpow__": _guard_power,
    **{name: _guard_fft for name in JAX_FFT - {"fftfreq", "rfftfreq"}},
    **{name: _guard_inverse_real for name in ("irfft", "irfft2", "irfftn")},
    **{name: _guard_float_result for name in JAX_LINALG - {
        "cross", "diagonal", "matmul", "matrix_power", "multi_dot", "outer", "tensordot", "trace",
    }},
}


def _redone(ctx: FunctionContext | MethodContext, result: Type, dtype: Type | None) -> Type:
    """A solver's answer with another dtype, an unknown one for None. What is no array keeps no claim."""
    if dtype is None:
        dtype = AnyType(TypeOfAny.special_form)
    proper = get_proper_type(result)
    if _is_numpy_scalar(proper):
        return _ndarray_type(ctx, [], dtype)
    if not isinstance(proper, Instance) or len(proper.args) != 2 or _parts_or_unpack(proper) is None:
        return _default(ctx)
    return proper.copy_modified(args=[proper.args[0], dtype])


def _in_named_dtype(formal: str, *, wider: bool = False) -> Callable[[Callable[..., Type]], Callable[..., Type]]:
    """A call NumPy has no `formal` for (`preferred_element_type`, `argsort`'s `dtype`): the result has that dtype.

    With `wider` JAX refuses a dtype that cannot hold the arrays' own,
    and there is no claim for one.
    """

    def wrap(hook: Callable[..., Type]) -> Callable[..., Type]:
        def solved(ctx: FunctionContext | MethodContext) -> Type:
            result = hook(ctx)
            pair = _formal_pair(ctx, formal)
            if result is _default(ctx) or pair is None or _is_none_type(pair[0]):
                return result
            names = ["dtype" if name == formal else name for name in ctx.callee_arg_names]
            dtype = _named_dtype(ctx._replace(callee_arg_names=names))
            parts = _parts_or_unpack(result)
            if wider and parts is not None and dtype is not None and not _holds(dtype, parts[1]):
                return _default(ctx)
            return _redone(ctx, result, dtype)

        return solved

    return wrap


def _holds(wide: Type, narrow: Type) -> bool:
    """Whether `convolve` and `correlate` of arrays in `narrow` take `wide` as the dtype of the result."""
    to, of = _dtype_kind_size(wide), _dtype_kind_size(narrow)
    if to is None or of is None or of[0] == "b":
        return True
    return to[1] >= of[1] and to[0] in {"i": "if", "u": "uif", "f": "f", "c": "c"}.get(of[0], "")


def _unpromoted(hook: Callable[..., Type]) -> Callable[..., Type]:
    """`jnp.sum(x, promote_integers=False)`: an integer array keeps its dtype, and a bool one is counted in int32."""

    def solved(ctx: FunctionContext | MethodContext) -> Type:
        result = hook(ctx)
        pair = _formal_pair(ctx, "promote_integers")
        if result is _default(ctx) or pair is None or _explicit_dtype(ctx) or _fold_flag(pair) is True:
            return result
        parts = _first_array(ctx)
        kind = None if parts is None else _dtype_kind_size(parts[1])
        if parts is None or kind is None:
            return _redone(ctx, result, None)
        if kind[0] in "fc":
            return result
        if _fold_flag(pair) is None:
            return _redone(ctx, result, None)
        return _redone(ctx, result, _construct_dtype(ctx, "numpy.int32") if kind[0] == "b" else parts[1])

    return solved


def _listed(hook: Callable[..., Type]) -> Callable[..., Type]:
    """`jnp.gradient` along two axes or more: a list of arrays of one type, where NumPy returns a tuple.

    The type of the list holds the number of arrays (`listed_count`).
    """

    def solved(ctx: FunctionContext | MethodContext) -> Type:
        result = hook(ctx)
        proper = get_proper_type(result)
        if not isinstance(proper, TupleType) or not proper.items:
            return result
        count = len(proper.items)
        names = _unpack_target_count(ctx)
        if names is not None and names != count:
            ctx.api.fail(
                f"cannot unpack the {count} arrays of gradient into {names} names", ctx.context, code=NUMTY_SHAPE
            )
        plain_int = ctx.api.named_generic_type("builtins.int", [])
        return with_count(ctx.api.named_generic_type("builtins.list", [proper.items[0]]), count, plain_int)

    return solved


def at_divide_hook(ctx: MethodContext) -> Type:
    """`x.at[i].divide(y)`: a true division, so an integer or bool `x` comes back float."""
    result = get_proper_type(ctx.default_return_type)
    if not isinstance(result, Instance) or len(result.args) != 2:
        return ctx.default_return_type
    kind = _dtype_kind_size(result.args[1])
    if kind is None or kind[0] in "fc":
        return ctx.default_return_type
    with jax_mode():
        name = _integers_as_float(_dtype_fullname(result.args[1]))
        made = None if name is None else _construct_dtype(cast("FunctionContext", ctx), name)
        return _redone(ctx, result, None if made is None else _jax_dtype(ctx, made))


def _interpolated(hook: Callable[..., Type]) -> Callable[..., Type]:
    """`jnp.interp(x, xp, fp)`: the float type of its arguments together, where NumPy always answers float64.

    The points `x` and `xp` are made one float type, `fp` one of its
    own, and the result is their promotion.
    """

    def solved(ctx: FunctionContext | MethodContext) -> Type:
        result = hook(ctx)
        if result is _default(ctx):
            return result
        kinds = _array_kinds(ctx)
        if not jax_x64() and all(kind is not None and kind != ("f", 2) for kind in kinds):
            return result  # one float type is left: float32
        names: list[str] = []
        for formal in ("x", "xp", "fp"):
            pair = _formal_pair(ctx, formal)
            parts = None if pair is None else _parts_or_unpack(pair[0])
            name = None if parts is None else _dtype_fullname(parts[1])
            if name is None:
                return _redone(ctx, result, None)
            names.append(name)
        points = _float_name(_promote_many(names[:2]))
        values = _float_name(names[2])
        made = None if points is None or values is None else _promote_many([points, values])
        return _redone(ctx, result, None if made is None else _construct_dtype(ctx, made))

    return solved


def _float_name(name: str | None) -> str | None:
    """A dtype as JAX makes it float: an integer or a bool one by its width, a float one itself."""
    if name is None or name.startswith(("numpy.float", "numpy.complex")):
        return name
    return _integers_as_float(name)


# JAX's own arguments and rules for the dtype of a result: each takes
# the NumPy hook, whose shape stands, and answers with JAX's dtype.
_JAX_DTYPES: dict[str, Callable[[Callable[..., Type]], Callable[..., Type]]] = {
    **{name: _in_named_dtype("preferred_element_type") for name in (
        "matmul", "dot", "inner", "vdot", "vecdot", "tensordot", "einsum",
    )},
    "convolve": _in_named_dtype("preferred_element_type", wider=True),
    "correlate": _in_named_dtype("preferred_element_type", wider=True),
    "argsort": _in_named_dtype("dtype"),
    "sum": _unpromoted,
    "prod": _unpromoted,
    "interp": _interpolated,
    "gradient": _listed,
}


def unary_operator_hook(name: str) -> Callable[..., Type]:
    """`-x`, `+x`, `abs(x)`, `~x`: the ufunc's answer for the receiver.

    JAX's stubs type them as `Self`, which is the wrong dtype for
    `abs` of a complex array and no error for `~` of a float one.
    """
    ufunc = JAX_UNARY_OPERATORS[name]

    def solve(ctx: MethodContext) -> Type:
        return _ufunc_types(ctx, ufunc, ctx.type)

    hook = jax_hook(solve, name=name, bail=self_typed_hook("view"))
    assert hook is not None
    return hook


def numpy_hook(hook: Callable[..., Type] | None) -> Callable[..., Type] | None:
    """A NumPy hook, kept NumPy's when a JAX hook is checking one of its arguments."""
    if hook is None:
        return None

    def solved(ctx: Any) -> Any:
        if not (LIB.jax or LIB.carriers):
            return hook(ctx)
        with numpy_mode():
            return hook(ctx)

    return solved


def user_hook(hook: Callable[..., Any] | None) -> Callable[..., Any] | None:
    """A hook for a user's own function: `numty.jax.Array` binds sizes as `ndarray` does."""
    if hook is None:
        return None

    def solved(ctx: Any) -> Any:
        if not carriers_in_build(ctx.api):
            return hook(ctx)
        with both_arrays_mode():
            return hook(ctx)

    return solved


def library_value_hook(ctx: Any, *, hook: Callable[..., Type] | None) -> Type:
    """A call of a name of the user's that holds what a library defines.

    `red = torch.mean if whole else torch.sum`, and `parameters()` of
    the user's own `nn.Module`: the name is not the library's, so its
    router is not asked, and the stubs' plain class is made to fit a
    head here.
    """
    made = ctx.default_return_type if hook is None else hook(ctx)
    for flavor in (JAX, TORCH, MLX):
        made = widened(ctx.api, made, flavor=flavor)
    return made


def _mentions_carrier(tp: Type, flavor: Flavor = JAX) -> bool:
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        return proper.type.fullname == flavor.array or proper.type.has_base(flavor.base)
    if isinstance(proper, UnionType):
        return any(_mentions_carrier(item, flavor) for item in proper.items)
    return False


def _abs_hook(ctx: FunctionContext) -> Type:
    """`abs(x)`: what `jnp.absolute` answers, float32 for a complex64 array."""
    if not ctx.arg_types or len(ctx.arg_types[0]) != 1:
        return ctx.default_return_type
    return _ufunc_types(ctx, "absolute", ctx.arg_types[0][0])


def builtin_hook(hook: Callable[..., Type] | None, name: str = "") -> Callable[..., Type] | None:
    """A hook of `len`, `list`, `iter`: JAX's when an argument is a JAX array.

    `abs` has no hook for NumPy, whose stubs answer it. For a JAX array
    the stubs answer the array's own type, so it is solved here. The
    others in ARRAY_API_BUILTINS (`sum`, `sorted`) are read for the
    Array API only.
    """
    numpy = hook
    if hook is None:
        if name not in ARRAY_API_BUILTINS:
            return None
        hook = _abs_hook if name == "abs" else _default
    as_jax_hook = jax_hook(hook, name=name, bail=lambda ctx: widened(ctx.api, ctx.default_return_type, erase=True))
    assert as_jax_hook is not None
    as_torch_hook = flavored_hook(
        hook, TORCH, guard=None,
        bail=lambda ctx: widened(ctx.api, ctx.default_return_type, erase=True, flavor=TORCH),
    )
    own = ARRAY_API_BUILTINS.get(name)
    as_strict_hook = flavored_hook(
        hook if own is None else own(hook), ARRAY_API, guard=None, bail=lambda ctx: ctx.default_return_type
    )
    as_mlx_hook = flavored_hook(
        hook, MLX, guard=None,
        bail=lambda ctx: widened(ctx.api, ctx.default_return_type, erase=True, flavor=MLX),
    )

    def solved(ctx: FunctionContext) -> Type:
        if carriers_in_build(ctx.api):
            types = [tp for group in ctx.arg_types for tp in group]
            if any(_mentions_carrier(tp) for tp in types):
                return as_jax_hook(ctx)
            if any(_mentions_carrier(tp, TORCH) for tp in types):
                return as_torch_hook(ctx)
            if any(_mentions_carrier(tp, MLX) for tp in types):
                return as_mlx_hook(ctx)
            if any(_mentions_carrier(tp, ARRAY_API) for tp in types):
                return as_strict_hook(ctx)
            made = ctx.default_return_type if numpy is None else numpy(ctx)
            return _unjoined(made, put=name in ("dict", "list", "set"))
        return ctx.default_return_type if numpy is None else numpy(ctx)

    return solved


def self_typed_hook(name: str) -> Callable[..., Type] | None:
    """The hook for a member of `jax.Array` no solver reads.

    JAX's stubs type many members as `Self`. On `numty.jax.Array` that
    says the result has the receiver's shape and dtype, which is true of
    `-x` and `x.copy()` and false of `x.view(...)` or a member a later
    JAX adds. So a member not known to keep both gets
    `numty.jax.Array[Any, Any]` in place of `Self`.
    """
    if name in _SELF_KEEPS:
        return None

    def erase(ctx: MethodContext | AttributeContext) -> Type:
        default = _default(ctx)
        refused = _SELF_KEEPS_UNLESS.get(name)
        if refused is not None:
            receiver = get_proper_type(_as_strong(ctx.type))
            if isinstance(receiver, Instance) and len(receiver.args) == 2:
                kind = _dtype_kind_size(receiver.args[1])
                if kind is not None and kind[0] != refused:
                    return default
        return widened(ctx.api, default, erase=True)

    return erase


def callee_name(ctx: MethodContext) -> str | None:
    """The name a ufunc object was called by: `add` for `jnp.add(a, b)`."""
    call = ctx.context
    if not isinstance(call, CallExpr):
        return None
    callee = call.callee
    name = callee.name if isinstance(callee, (MemberExpr, NameExpr)) else None
    fullname = getattr(callee, "fullname", None)
    if fullname and fullname.startswith(JAX_NUMPY):
        name = fullname[len(JAX_NUMPY):]
    return name if name in JAX_UFUNC_FUNCTIONS else None


# What a function `jax.jit` wrapped is: a call of it goes to `__call__`
# of one of these, typed `(*args, **kwargs) -> Any`.
JAX_JIT_CALLS = frozenset({"jax._src.pjit.JitWrapped.__call__", "jax._src.stages.Wrapped.__call__"})


def random_hook(zeros: Callable[..., Type] | None) -> Callable[..., Type] | None:
    """`jax.random.normal(key, shape, dtype)`: an array of `shape`, as `zeros(shape, dtype)` builds."""
    if zeros is None:
        return None

    def solve(ctx: FunctionContext) -> Type:
        names = list(ctx.callee_arg_names)
        keep = [names.index(name) for name in ("shape", "dtype") if name in names]
        if not keep or names[keep[0]] != "shape" or not ctx.arg_types[keep[0]]:
            return ctx.default_return_type
        built = zeros(ctx._replace(
            arg_types=[ctx.arg_types[i] for i in keep],
            arg_kinds=[ctx.arg_kinds[i] for i in keep],
            arg_names=[ctx.arg_names[i] for i in keep],
            args=[ctx.args[i] for i in keep],
            callee_arg_names=[names[i] for i in keep],
        ))
        parts = _parts_or_unpack(built)
        kind = None if parts is None else _dtype_kind_size(parts[1])
        # A sampler refuses a dtype that is not a float.
        return built if kind is not None and kind[0] == "f" else ctx.default_return_type

    return solve


def activation_hook(ctx: FunctionContext) -> Type:
    """`jax.nn.relu(x)`: a float array of one axis or more comes back with its shape and dtype."""
    if not ctx.arg_types or len(ctx.arg_types[0]) != 1:
        return ctx.default_return_type
    parts = _parts_or_unpack(ctx.arg_types[0][0])
    kind = None if parts is None else _dtype_kind_size(parts[1])
    if parts is None or not parts[0] or kind is None or kind[0] != "f":
        return ctx.default_return_type
    return ctx.arg_types[0][0]


# Where the type of a function under `@jax.jit` is kept, when another
# decorator made it something else than the signature as written.
_JITTED = "__numty_jitted"
_KEEPS_SIGNATURE = frozenset({JAX_JIT, "jax._src.ad_checkpoint.checkpoint"})


def _keeps_signature(decorator: Expression) -> bool:
    """Whether a decorator is one of `_KEEPS_SIGNATURE`, plain or with settings (`@partial(jax.jit, ...)`)."""
    if isinstance(decorator, CallExpr):
        named = [decorator.callee, *decorator.args[:1]]
        return any(isinstance(expr, RefExpr) and expr.fullname in _KEEPS_SIGNATURE for expr in named)
    return isinstance(decorator, RefExpr) and decorator.fullname in _KEEPS_SIGNATURE


def jitted_function(ctx: FunctionContext | MethodContext, made: Type) -> Type:
    """The type `made` of `jax.jit(f)`, which holds the type of `f` where `jit` is a decorator.

    `@jax.jit` over `@jax.grad` or a decorator of the user's jits what
    that one returns. The type of the variable is what mypy keeps in its
    cache, so the type of `f` is kept there and not read from the
    decorators.
    """
    node = ctx.context
    if not isinstance(node, Decorator) or not isinstance(made, Instance) or not ctx.arg_types:
        return made
    if len(ctx.arg_types[0]) != 1 or all(_keeps_signature(expr) for expr in node.original_decorators):
        return made
    given = ctx.arg_types[0][0]
    return made if get_proper_type(given) == node.func.type else made.copy_with_extra_attr(_JITTED, given)


def jit_hook(ctx: FunctionContext) -> Type:
    """`jax.jit(f)`: the stubs' type (see `jitted_function`)."""
    return jitted_function(ctx, get_proper_type(widen_hook(ctx)))


def _jitted(ctx: MethodContext) -> tuple[CallExpr, str, CallableType] | None:
    """The call, name and signature of the jitted function `ctx` calls."""
    call = ctx.context
    if not isinstance(call, CallExpr) or not isinstance(call.callee, RefExpr):
        return None
    node = call.callee.node
    if not isinstance(node, Decorator) or node.func.info:
        return None
    held = ctx.type.extra_attrs if isinstance(ctx.type, Instance) else None
    signature = get_proper_type(held.attrs[_JITTED] if held and _JITTED in held.attrs else node.func.type)
    if not isinstance(signature, CallableType) or not node.func.fullname:
        return None
    return call, node.func.fullname, signature


def jit_call_hook(ctx: MethodContext) -> Type:
    """A call of a function under `@jax.jit`: checked as a call of the function itself.

    `jit` returns an object whose call takes anything and returns `Any`,
    so the arguments go unchecked and the shape is lost: of the user's
    own functions, and of JAX's (`jnp.linalg.solve`, `inv`, `norm`).
    `jit` changes neither what a function takes nor what it returns, so
    the call is checked against the signature it was given, hooks included.
    """
    found = _jitted(ctx)
    checker = getattr(ctx.api, "expr_checker", None)
    if found is None or checker is None:
        call = ctx.context
        if isinstance(call, CallExpr) and isinstance(call.callee, RefExpr):
            node = call.callee.node
            if isinstance(node, Decorator) and not node.func.info:
                export_jitted_call(ctx, node.func)
        return widen_hook(ctx)
    call, fullname, signature = found
    try:
        callee = checker.transform_callee_type(fullname, signature, call.args, call.arg_kinds, call, call.arg_names)
        return checker.check_call(
            callee, call.args, call.arg_kinds, call, call.arg_names, callable_name=fullname
        )[0]
    except Exception:
        _swallowed(ctx, "jit_call_hook")
        return ctx.default_return_type


class JaxRouter:
    """Which solver answers each JAX name.

    _hooks owns dispatch, and its lookups come in here as arguments:
    this layer is below it.

    Args:
        numpy_fullname: The name mypy reports for a public numpy name.
        function_hook: The hook of a numpy function, by that name.
        method_hook: The hook of an ndarray method.
        attribute_hook: The hook of an ndarray attribute.
        ufunc_hook: The hook of the ufunc of a short name (`add`).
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

    def _named(self, numpy_name: str, short: str) -> Callable[..., Type] | None:
        canonical = self._numpy_fullname(numpy_name)
        return None if canonical is None else jax_hook(self._function_hook(canonical), name=short)

    def _solver(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of the NumPy function a JAX function is named after."""
        for prefix, names, numpy_prefix in JAX_SUBMODULES:
            if fullname.startswith(prefix):
                short = fullname[len(prefix):]
                return self._named(numpy_prefix + short, short) if short in names else None
        if fullname.startswith(JAX_RANDOM_MODULE):
            if fullname[len(JAX_RANDOM_MODULE):] not in JAX_RANDOM:
                return None
            canonical = self._numpy_fullname("numpy.zeros")
            return None if canonical is None else jax_hook(random_hook(self._function_hook(canonical)))
        if fullname.startswith(JAX_NN_MODULE):
            return jax_hook(activation_hook) if fullname[len(JAX_NN_MODULE):] in JAX_NN else None
        if not fullname.startswith(JAX_NUMPY):
            return None
        short = fullname[len(JAX_NUMPY):]
        if short in JAX_UFUNC_FUNCTIONS:
            return jax_hook(self._ufunc_hook(short), name=short)
        return self._named("numpy." + short, short) if short in JAX_FUNCTIONS else None

    def function(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a JAX function: a solver's, else the stubs' type made to fit a head."""
        if fullname in MAPS:
            return partial(mapped_function_hook, flavor=JAX)
        if fullname == JAX_SCAN:
            return scan_hook
        if fullname == JAX_JIT:
            return jit_hook
        return self._solver(fullname) or widen_hook

    def method(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of a method of a JAX class."""
        if fullname in JAX_JIT_CALLS:
            return jit_call_hook
        if fullname in JAX_UFUNC_CALLS:
            return self._ufunc_call
        if fullname == JAX_AT_DIVIDE:
            return at_divide_hook
        if not fullname.startswith(JAX_CARRIER_METHOD):
            return widen_hook
        short = fullname[len(JAX_CARRIER_METHOD):]
        if short in JAX_UNARY_OPERATORS:
            return unary_operator_hook(short)
        if short in JAX_METHODS:
            return jax_hook(self._method_hook("numpy.ndarray." + short), name=short, bail=self_typed_hook(short))
        return self_typed_hook(short)

    def _ufunc_call(self, ctx: MethodContext) -> Type:
        """`jnp.add(a, b)`: a call of one of JAX's ufunc objects, named by the callee."""
        name = callee_name(ctx)
        hook = None if name is None else jax_hook(self._ufunc_hook(name), name=name)
        return widen_hook(ctx) if hook is None else hook(ctx)

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        """The hook of an attribute `jax.Array` declares."""
        if not fullname.startswith(JAX_METHOD):
            return widen_hook
        short = fullname[len(JAX_METHOD):]
        twin = JAX_ATTRIBUTES.get(short)
        if twin is not None:
            return jax_hook(self._attribute_hook(twin), bail=self_typed_hook(short))
        return self_typed_hook(short) if short in _SELF_KEEPS_REAL else widen_hook


# The names a user writes the JAX array type by.
JAX_ARRAY_NAMES = frozenset({JAX_BASE_FULLNAME, "jax.Array", "jax.numpy.ndarray"})


def array_annotation_hook(ctx: Any) -> Type:
    """`jax.Array` written in an annotation: `numty.jax.Array[Any, Any]`.

    A function declared `-> jax.Array` returns an array of which nothing
    is known. Read as the plain class, mypy refuses its result where a
    head is declared, so code that already says `jax.Array` could not
    call code that says `F32[N]`. Only in a file that imports JAX (the
    file then depends on `numty.jax`, `get_additional_deps`), and not in
    JAX's own modules, where `Array` is the class itself.
    """
    analyzer = ctx.api
    semanal = getattr(analyzer, "api", None)
    plain = analyzer.named_type(JAX_BASE_FULLNAME, [], ctx.context.line, ctx.context.column)
    if ctx.type.args or not file_imports(semanal, imports_jax):
        return plain
    made = unknown_array(semanal)
    return plain if made is None else made
