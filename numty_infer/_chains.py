"""AST -> shaperules.chains.Chain lowering and single-file rank/dtype cues.

Pure stdlib ``ast`` + ``shaperules`` — no mypy imports, no source edits.
Extracts:
1. Same-file constructor shapes/dtypes and call-site observations
   (``f(np.zeros((32, 784)), ...)``).
2. Body rank and axis-name cues (``b, d = x.shape``, ``assert x.ndim == 3``,
   ``x.transpose((0, 2, 1))``, ``np.einsum("ij,jk->ik", x, w)``, equal-rank
   propagation across ``concatenate`` / ``stack``).
3. Straight-line body operations lowered into ``shaperules.chains.Chain``
   steps, plus ``assert`` facts for ``shaperules.Facts``.
"""
from __future__ import annotations

import ast
import builtins
import itertools
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import reduce
from typing import Any, TypeAlias, TypeGuard

import shaperules as sr
from shaperules.chains import Chain, Ref, Step
from shaperules.outcome import UnsupportedArgument

from ._bindings import (
    assigned,
    bindings,
    bound_names,
    child_blocks,
    comprehension_names,
    default_values,
    evaluated_parts,
    hides_arguments,
    in_scope,
    is_generator,
    literal_items,
    module_functions,
    nonlocal_names,
    refuses,
    returns_inside,
    returns_to_caller,
    run_by_all,
    unpack,
    walrus_names,
)
from ._dialects import (
    ARRAY_API,
    JAX_NN_SHAPE_PRESERVING,
    MLX_NN_SHAPE_PRESERVING,
    MLX_SHAPE_PRESERVING,
    TORCH_BINARY_BROADCAST_FUNCS,
    TORCH_CAST_METHODS,
    TORCH_REDUCTION_NAMES,
    TORCH_SHAPE_OF_OTHER,
    TORCH_SHAPE_PRESERVING_FUNCS,
    TORCH_SHAPE_PRESERVING_METHODS,
    LibAliases,
    adds_ends,
    adds_initial,
    argument,
    array_api_function,
    attr_of_dotted,
    average_weights,
    bool_masks,
    detect_function_library,
    dtype_argument,
    dtype_from_expr,
    function_aliases,
    is_dotted_attr,
    jax_x64_enabled,
    keepdims_argument,
    out_argument,
    random_shape,
    reduction_arguments,
    rounds,
    sort_rule,
    stated_head,
    states_total,
    torch_cast_head,
    torch_gives_pair,
    with_positional,
)
from ._dtypes import (
    PYTHON_NUMBERS,
    elementwise,
    elementwise_of_two,
    filled,
    product,
    promote,
    reduced,
    with_number,
    with_zero_axes,
)
from ._ir import UNKNOWN_DTYPE, VALID_DTYPES, join_dtype_heads
from ._limits import (
    MAX_CHAIN_STEPS,
    MAX_FACTS,
    MAX_FUNC_STMTS,
    MAX_HARVEST_CALLS_PER_FUNC,
    MAX_INLINE_DEPTH,
    MAX_INLINED_STEPS,
    MAX_PARAMS,
    MAX_RANK,
    exceeds_func_stmts,
    facts_count,
)
from ._layers import (
    ChannelNormLayer,
    ConvSameSpatialLayer,
    EmbeddingLayer,
    FlattenLayer,
    LayerNormLayer,
    LayerSpec,
    LinearLayer,
    SameShapeLayer,
    SequentialLayer,
    SoftmaxLayer,
)
from ._numbers import Numbers, annotated_numbers, number_kind
from ._together import OPERATIONS, Together, arrays_in, running, used_together, values_given, values_of_names

# Unary elementwise ufuncs/methods that preserve shape (and dtype for floats).
_SHAPE_PRESERVING_NP_FUNCS = frozenset({
    "abs", "absolute", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh",
    "ceil", "clip", "conj", "conjugate", "copy", "cos", "cosh", "deg2rad", "degrees",
    "exp", "exp2", "expm1", "fabs", "floor", "imag", "isfinite", "isinf", "isnan",
    "log", "log10", "log1p", "log2", "logical_not", "nan_to_num", "negative",
    "positive", "rad2deg", "radians", "real", "reciprocal", "rint", "round", "sign",
    "sin", "sinh", "sort", "sqrt", "square", "tan", "tanh", "trunc",
})

_SHAPE_PRESERVING_METHODS = frozenset({
    "astype", "clip", "conj", "conjugate", "copy", "round",
})

_SAME_TYPE_METHODS = frozenset({"clone", "contiguous", "cpu", "cuda", "detach", "to", "type"})

# Binary elementwise ufuncs that broadcast two operands.
_BINARY_BROADCAST_NP_FUNCS = frozenset({
    "add", "arctan2", "bitwise_and", "bitwise_or", "bitwise_xor", "copysign",
    "divide", "equal", "float_power", "floor_divide", "fmax", "fmin", "fmod",
    "greater", "greater_equal", "hypot", "less", "less_equal", "logical_and",
    "logical_or", "logical_xor", "maximum", "minimum", "mod", "multiply",
    "not_equal", "power", "remainder", "subtract", "true_divide",
})

# Reductions understood by shaperules.reduce_shape (excluding arg-reductions which return integer indices).
_REDUCTION_NAMES = (
    frozenset(sr.reduce_shape_names())
    | frozenset({
        "sum", "mean", "std", "var", "min", "max", "prod", "any", "all",
        "amin", "amax", "nansum", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax", "nanprod",
    })
) - frozenset({"argmax", "argmin", "nanargmax", "nanargmin"})

_COMPARISONS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_OPERATORS: dict[type[ast.operator], str] = {
    ast.Add: "add", ast.Mult: "multiply", ast.Div: "divide", ast.BitAnd: "bitwise_and", ast.BitOr: "bitwise_or",
    ast.BitXor: "bitwise_xor",
}
# Functions whose result is a bool array, whatever `dtype=` says.
_BOOL_RESULTS = frozenset({
    "isfinite", "isinf", "isnan", "logical_not", "logical_and", "logical_or", "logical_xor", "equal", "not_equal",
    "less", "less_equal", "greater", "greater_equal", "any", "all", "eq", "ne", "lt", "le", "gt", "ge",
})
# Functions of one or two arrays whose result is a bool array with all their axes.
_MASKS = (_BOOL_RESULTS - {"any", "all"}) | {"isclose", "isin", "signbit"}
_REAL_PART = {"C64": "F32", "C128": "F64"}
# Functions that give real numbers for complex ones.
_REAL_RESULTS = frozenset({"abs", "absolute", "std", "var", "nanstd", "nanvar", "real", "imag"})

# Constructors that produce a shape directly from their first argument.
# Options of a torch function that makes an array. None of them changes the shape.
_ARRAY_OPTIONS = frozenset({"dtype", "device", "layout", "requires_grad", "pin_memory"})
_SHAPE_CONSTRUCTORS = frozenset({"zeros", "ones", "empty", "full"})
# Functions that give one array and nothing else, whatever they get.
_GIVES_ARRAY = _SHAPE_PRESERVING_NP_FUNCS | _BINARY_BROADCAST_NP_FUNCS | _REDUCTION_NAMES | _SHAPE_CONSTRUCTORS | {
    "arange", "array", "asarray", "as_tensor", "tensor", "from_numpy", "eye", "linspace", "dot", "matmul", "einsum",
    "outer", "concatenate", "concat", "cat", "stack", "vstack", "hstack", "transpose", "reshape", "cumsum", "relu",
    "softmax",
}
# Functions that give an array for a number and for a list too.
_MAKES_ARRAY = _SHAPE_CONSTRUCTORS | {
    "arange", "array", "asarray", "as_tensor", "tensor", "from_numpy", "eye", "linspace", "matmul", "outer",
    "concatenate", "concat", "cat", "stack", "vstack", "hstack",
}


@dataclass(slots=True)
class ObservedArray:
    """Rank and optional dtype observed for an expression or call-site arg.

    The rank is None for an array whose number of axes is not known: ``np.isnan(y)``.
    """

    rank: int | None
    dtype: str | None = None
    shape: tuple[int | None, ...] | None = None
    library: str = "numpy"
    # One of NOT_ARRAYS for a call that gives no array, and "library" where only the library is known.
    # "computed" for what a function computes from its own arrays, as `x @ w`, where nothing more is known.
    # `dtype` of a number is its kind, see `_numbers`.
    kind: str = "array"
    # The shapes of all arrays of the same call, by parameter.
    beside: tuple[tuple[str, tuple[int | None, ...]], ...] = ()


def of_one_call(given: Mapping[str, ObservedArray]) -> dict[str, ObservedArray]:
    """What one call gives to each parameter, where each array knows the shapes of the others."""
    beside = tuple((name, obs.shape) for name, obs in given.items() if obs.kind == "array" and obs.shape is not None)
    return {name: replace(obs, beside=beside) for name, obs in given.items()}


# What number an expression is, see `number_kind`.
_NumberOf: TypeAlias = Callable[["ast.expr | None"], "str | None"]
# What the names of a block hold, and the names that a function binds, with the kind of a number.
_Env: TypeAlias = Mapping[str, ObservedArray]
_Local: TypeAlias = Mapping[str, "str | None"]

# What a call can give in place of an array. A "scalar" is a NumPy number.
NOT_ARRAYS = frozenset({"number", "scalar", "none", "other"})
_DISPLAYS = (
    ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.JoinedStr,
)
_CONTAINERS = frozenset({"list", "tuple", "set", "dict", "range", "str", "sorted"})


@dataclass(slots=True)
class FunctionChain:
    """A lowered function ready for ``shaperules.requires``."""

    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualname: str
    library: str
    array_params: list[str]
    param_ranks: dict[str, int]
    param_dtypes: dict[str, str | None]
    preferred_names: dict[str, str]  # internal axis name (e.g. "x__0") -> preferred name ("batch")
    param_axis_names: dict[str, tuple[str, ...]]  # param -> ("x__0", "x__1")
    chain: Chain | None
    facts: sr.Facts
    has_return_array: bool
    return_dtype: str | None
    return_is_non_array: bool = False
    incomplete_reasons: list[str] = field(default_factory=list)
    # The `like` steps that give an array for an array and a number for a number: `x.copy()`.
    same_kind: frozenset[int] = frozenset()
    # The axes that `broadcast_to` and `expand` can repeat when their size is 1.
    repeated: frozenset[str] = frozenset()
    # For each call of the function: internal axis name -> the size that it gives, where it is known.
    seen_calls: tuple[Mapping[str, int], ...] = ()
    # The parameters that a part which is not followed uses together: `p[rows, y]`. It can need equal sizes.
    together: tuple[Together, ...] = ()


# ---------------------------------------------------------------------------
# AST literal/expression helpers
# ---------------------------------------------------------------------------

def _int_literal(node: ast.AST) -> int | None:
    """Evaluate a constant integer literal (including unary +/-)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _int_literal(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _int_literal(node.operand)
    return None


def _bool_literal(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _is_scalar_expr(node: ast.AST, array_vars: set[str]) -> bool:
    """Conservative check that an expression is a Python numeric/bool scalar."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex, bool)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
        return _is_scalar_expr(node.operand, array_vars)
    if isinstance(node, ast.BinOp):
        return _is_scalar_expr(node.left, array_vars) and _is_scalar_expr(node.right, array_vars)
    if isinstance(node, ast.Name) and node.id not in array_vars:
        return False  # unknown variable: don't assume scalar
    return False


def _is_np_attr(node: ast.AST, np_name: str | None) -> str | None:
    """Return ``func`` if ``node`` is ``<np_name>.<func>``, else None."""
    if (
        np_name is not None
        and isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == np_name
    ):
        return node.attr
    return None


def _is_newaxis(node: ast.AST, aliases: LibAliases) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    return attr_of_dotted(node, aliases.np) == "newaxis" or attr_of_dotted(node, aliases.jnp) == "newaxis"


def _dtype_from_expr(node: ast.AST | None, aliases: LibAliases) -> str | None:
    return dtype_from_expr(node, aliases)


def _kwarg(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _parse_int_or_tuple(node: ast.AST) -> int | tuple[int, ...] | None:
    v = _int_literal(node)
    if v is not None:
        return v
    if isinstance(node, (ast.Tuple, ast.List)):
        items: list[int] = []
        for elt in node.elts:
            item = _int_literal(elt)
            if item is None:
                return None
            items.append(item)
        return tuple(items)
    return None


def _parse_constructor_shape(node: ast.AST) -> tuple[int | None, ...] | None:
    """Extract rank (and any literal dims) from a constructor's shape arg."""
    v = _int_literal(node)
    if v is not None and v >= 0:
        return (v,)
    if isinstance(node, (ast.Tuple, ast.List)):
        dims: list[int | None] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                return None
            val = _int_literal(elt)
            dims.append(val if (val is not None and val >= 0) else None)
        return tuple(dims)
    return None


def _parse_torch_varargs_shape(args: list[ast.expr]) -> tuple[int | None, ...] | None:
    """Parse ``torch.zeros(64, 28, 28)`` or ``torch.zeros((64, 28, 28))``."""
    if not args:
        return None
    if len(args) == 1:
        return _parse_constructor_shape(args[0])
    if any(isinstance(a, ast.Starred) for a in args):
        return None
    dims: list[int | None] = []
    for a in args:
        v = _int_literal(a)
        dims.append(v if (v is not None and v >= 0) else None)
    return tuple(dims)


def _head_of_number(kind: str | None, library: str) -> str | None:
    """The type of ``full(shape, s)`` for a number of the given kind, None when it is not known."""
    if library == "torch":
        return {"bool": "Bool", "int": "I64", "float": "F32"}.get(kind or "")
    head = None if kind is None else filled(kind, library, x64=library == "jax" and jax_x64_enabled())
    return None if head == UNKNOWN_DTYPE else head


def _head_of_arange(call: ast.Call, library: str, number: _NumberOf) -> str | None:
    """The type of ``arange(start, stop, step)``, None when an argument can make it a float.

    A start or a stop that is not known is a count, as in ``np.arange(n)``.
    """
    nodes = [*call.args[:3], *(kw.value for kw in call.keywords if kw.arg in ("start", "stop", "end", "step"))]
    kinds = [number(node) for node in nodes]
    if any(kind not in ("bool", "int", "float", None) for kind in kinds):
        return None
    if "float" in kinds:
        return _head_of_number("float", library)
    unknown = [node for node, kind in zip(nodes, kinds) if kind is None]
    if argument(call, 2, "step") in unknown or any(_has_float(node) for node in unknown):
        return None
    return _head_of_number("int", library)


def _has_float(node: ast.expr) -> bool:
    """Whether a part of ``node`` can be a float: ``n * 0.5``, ``t / dt``."""
    return any(
        isinstance(sub, ast.Div) or (isinstance(sub, ast.Constant) and isinstance(sub.value, float))
        for sub in ast.walk(node)
    )


def _observed_head(node: ast.expr | None, aliases: LibAliases, default: str | None, *, jax: bool = False) -> str | None:
    """`stated_head`, and C128 for complex numbers too, for which `numty` and `numty.jax` have no head."""
    head = stated_head(node, aliases, default, jax=jax)
    if head != UNKNOWN_DTYPE or node is None:
        return head
    names = [part for sub in ast.walk(node) for part in (
        getattr(sub, "attr", None), getattr(sub, "id", None), getattr(sub, "value", None)
    ) if isinstance(part, str)]
    return "C128" if any("complex" in name or name in ("cdouble", "c8", "c16") for name in names) else head


def _constructor_observed(call: ast.Call, aliases: LibAliases, number: _NumberOf) -> ObservedArray | None:
    """Recognize NumPy, JAX, and PyTorch constructors for call-site harvesting.

    ``number`` says what number an argument is, None when it can be something else.
    """
    stated = dtype_argument(call, aliases)

    def head(default: str | None, *, jax: bool = False) -> str | None:
        if stated is None and hides_arguments(call):
            return UNKNOWN_DTYPE
        return _observed_head(stated, aliases, default, jax=jax)

    # --- PyTorch constructors ---
    t_fn = attr_of_dotted(call.func, aliases.torch)
    if t_fn is not None:
        if t_fn in ("zeros", "ones", "empty", "randn", "rand"):
            shape_kw = _kwarg(call, "size")
            shape = (
                _parse_constructor_shape(shape_kw)
                if shape_kw is not None
                else _parse_torch_varargs_shape(list(call.args))
            )
            if shape is not None:
                return ObservedArray(rank=len(shape), dtype=head("F32"), shape=shape, library="torch")
        elif t_fn == "full" and call.args:
            shape = _parse_constructor_shape(call.args[0])
            if shape is not None:
                default_dt = _head_of_number(number(argument(call, 1, "fill_value")), "torch")
                return ObservedArray(rank=len(shape), dtype=head(default_dt), shape=shape, library="torch")
        elif t_fn == "arange":
            return ObservedArray(rank=1, dtype=head(_head_of_arange(call, "torch", number)), library="torch")
        elif t_fn == "linspace":
            return ObservedArray(rank=1, dtype=head("F32"), library="torch")
        elif t_fn == "eye":
            return ObservedArray(rank=2, dtype=head("F32"), library="torch")
        elif t_fn == "tensor" and call.args:
            rank, dt = _array_literal_info(call.args[0])
            if rank is not None:
                dt_torch = "F32" if dt == "F64" else dt
                return ObservedArray(rank=rank, dtype=head(dt_torch), library="torch")
        return None

    # --- JAX random samplers: `jax.random.normal(key, (784, 10))` ---
    if (
        aliases.jax is not None
        and isinstance(call.func, ast.Attribute)
        and is_dotted_attr(call.func.value, aliases.jax, "random")
        and call.func.attr in ("normal", "uniform", "truncated_normal", "bernoulli")
    ):
        shape_node = random_shape(call)
        if shape_node is not None:
            shape = _parse_constructor_shape(shape_node)
            if shape is not None:
                default_f = "F64" if jax_x64_enabled() else "F32"
                default_dt = "Bool" if call.func.attr == "bernoulli" else default_f
                return ObservedArray(rank=len(shape), dtype=head(default_dt, jax=True), shape=shape, library="jax")
        return None

    # --- JAX (`jnp.*`) constructors ---
    j_fn = attr_of_dotted(call.func, aliases.jnp)
    if j_fn is not None:
        default_f = "F64" if jax_x64_enabled() else "F32"
        default_i = "I64" if jax_x64_enabled() else "I32"
        if j_fn in _SHAPE_CONSTRUCTORS:
            shape_node = call.args[0] if call.args else _kwarg(call, "shape")
            if shape_node is not None:
                shape = _parse_constructor_shape(shape_node)
                if shape is not None:
                    fill = _head_of_number(number(argument(call, 1, "fill_value")), "jax")
                    default_dt = fill if j_fn == "full" else default_f
                    return ObservedArray(
                        rank=len(shape), dtype=head(default_dt, jax=True), shape=shape, library="jax"
                    )
        elif j_fn == "arange":
            return ObservedArray(rank=1, dtype=head(_head_of_arange(call, "jax", number), jax=True), library="jax")
        elif j_fn in ("linspace", "logspace", "geomspace"):
            return ObservedArray(rank=1, dtype=head(default_f, jax=True), library="jax")
        elif j_fn in ("eye", "identity"):
            return ObservedArray(rank=2, dtype=head(default_f, jax=True), library="jax")
        elif j_fn == "array" and call.args:
            rank, dt = _array_literal_info(call.args[0])
            if rank is not None:
                dt_jax = default_f if dt == "F64" else (default_i if dt == "I64" else dt)
                return ObservedArray(rank=rank, dtype=head(dt_jax, jax=True), library="jax")
        return None

    # --- MLX (`mx.*`) constructors: float32 and int32 defaults, the shape first ---
    _mlx_random_pos = {"normal": 0, "uniform": 2, "truncated_normal": 2, "gumbel": 0, "laplace": 0}
    if (
        aliases.mx is not None
        and isinstance(call.func, ast.Attribute)
        and attr_of_dotted(call.func.value, aliases.mx) == "random"
        and call.func.attr in _mlx_random_pos
    ):
        shape_node = _kwarg(call, "shape")
        position = _mlx_random_pos[call.func.attr]
        if shape_node is None and len(call.args) > position:
            shape_node = call.args[position]
        shape = _parse_constructor_shape(shape_node) if shape_node is not None else None
        if shape is not None:
            return ObservedArray(rank=len(shape), dtype=head("F32"), shape=shape, library="mlx")
        return None
    m_fn = attr_of_dotted(call.func, aliases.mx)
    if m_fn is not None:
        if m_fn in ("zeros", "ones", "full"):
            shape_node = call.args[0] if call.args else _kwarg(call, "shape")
            shape = _parse_constructor_shape(shape_node) if shape_node is not None else None
            if shape is not None:
                fill = _head_of_number(number(argument(call, 1, "vals")), "mlx")
                default_dt = fill if m_fn == "full" else "F32"
                return ObservedArray(rank=len(shape), dtype=head(default_dt), shape=shape, library="mlx")
        elif m_fn == "arange":
            return ObservedArray(rank=1, dtype=head(_head_of_arange(call, "mlx", number)), library="mlx")
        elif m_fn == "linspace":
            return ObservedArray(rank=1, dtype=head("F32"), library="mlx")
        elif m_fn in ("eye", "identity"):
            return ObservedArray(rank=2, dtype=head("F32"), library="mlx")
        elif m_fn == "array" and call.args:
            rank, dt = _array_literal_info(call.args[0])
            if rank is not None:
                dt_mlx = "F32" if dt == "F64" else ("I32" if dt == "I64" else dt)
                return ObservedArray(rank=rank, dtype=head(dt_mlx), library="mlx")
        return None

    # --- NumPy (`np.*`) constructors ---
    np_name = aliases.np
    fn = _is_np_attr(call.func, np_name)
    if fn is None:
        if (
            np_name is not None
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Attribute)
            and call.func.value.attr == "random"
            and isinstance(call.func.value.value, ast.Name)
            and call.func.value.value.id == np_name
        ):
            rfn = call.func.attr
            if rfn in ("randn", "rand") and call.args and not any(isinstance(a, ast.Starred) for a in call.args):
                dims = tuple(_int_literal(a) for a in call.args)
                return ObservedArray(rank=len(dims), dtype="F64", shape=dims, library="numpy")
            if rfn in ("normal", "uniform", "standard_normal"):
                size_node = _kwarg(call, "size")
                if size_node is None and rfn == "standard_normal" and call.args:
                    size_node = call.args[0]
                elif size_node is None and len(call.args) >= 3:
                    size_node = call.args[2]
                if size_node is not None:
                    shape = _parse_constructor_shape(size_node)
                    if shape is not None:
                        return ObservedArray(rank=len(shape), dtype="F64", shape=shape, library="numpy")
        return None

    if fn in _SHAPE_CONSTRUCTORS:
        shape_node = call.args[0] if call.args else _kwarg(call, "shape")
        if shape_node is None:
            return None
        shape = _parse_constructor_shape(shape_node)
        if shape is None:
            return None
        default_dt = "F64"
        if fn == "full":
            default_dt = _head_of_number(number(argument(call, 1, "fill_value")), "numpy")
        return ObservedArray(rank=len(shape), dtype=head(default_dt), shape=shape, library="numpy")

    if fn == "arange":
        return ObservedArray(rank=1, dtype=head(_head_of_arange(call, "numpy", number)), library="numpy")
    if fn in ("linspace", "logspace", "geomspace"):
        return ObservedArray(rank=1, dtype=head("F64"), library="numpy")
    if fn in ("eye", "identity"):
        return ObservedArray(rank=2, dtype=head("F64"), library="numpy")
    if fn == "array" and call.args:
        rank, dt = _array_literal_info(call.args[0])
        if rank is not None:
            return ObservedArray(rank=rank, dtype=head(dt), library="numpy")
    return None


def _array_literal_info(node: ast.AST) -> tuple[int | None, str | None]:
    """Infer (rank, dtype) of a nested numeric list/tuple literal."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return 0, "Bool"
        if isinstance(node.value, int):
            return 0, "I64"
        if isinstance(node.value, float):
            return 0, "F64"
        return None, None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _array_literal_info(node.operand)
    if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
        ranks: set[int] = set()
        dtypes: set[str] = set()
        for elt in node.elts:
            r, d = _array_literal_info(elt)
            if r is None:
                return None, None
            ranks.add(r)
            if d is not None:
                dtypes.add(d)
        if len(ranks) != 1:
            return None, None
        dt = "F64" if "F64" in dtypes else ("I64" if "I64" in dtypes else ("Bool" if "Bool" in dtypes else None))
        return next(iter(ranks)) + 1, dt
    return None, None


# ---------------------------------------------------------------------------
# Same-file call-site harvesting (single-file MVP)
# ---------------------------------------------------------------------------

def collect_same_file_callsites(
    tree: ast.Module, aliases: LibAliases
) -> dict[str, dict[str, list[ObservedArray]]]:
    """Harvest ``qualname -> param_name -> [ObservedArray, ...]`` from calls in ``tree``.

    Tracks local variable bindings from NumPy, JAX, and PyTorch constructors,
    simple reshapes/transposes, and ``model = MyModule()`` instantiations
    calling ``model(x)`` (mapped to ``MyModule.forward``).
    """
    top_defs = module_functions(tree)
    # Map class name -> forward FunctionDef (for `model = Classifier(); model(x)`).
    forward_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "forward":
                    forward_defs[stmt.name] = member
                elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "__call__":
                    # An `mlx.nn.Module` is called through its own `__call__`.
                    forward_defs.setdefault(stmt.name, member)
    observed: dict[str, dict[str, list[ObservedArray]]] = {}
    modules = {
        "numpy": (aliases.np,), "jax": (aliases.jnp, aliases.jax), "torch": (aliases.torch, aliases.torch_f),
        "mlx": (aliases.mx, aliases.mlx_nn),
    }

    def array_obs(expr: ast.AST | None, env: _Env, local: _Local) -> ObservedArray | None:
        if isinstance(expr, ast.Name):
            obs = env.get(expr.id)
            return obs if obs is not None and obs.kind == "array" else None
        if isinstance(expr, ast.Attribute) and expr.attr == "T":
            base = array_obs(expr.value, env, local)
            if base is not None:
                rev = tuple(reversed(base.shape)) if base.shape is not None else None
                return ObservedArray(rank=base.rank, dtype=base.dtype, shape=rev, library=base.library)
        if isinstance(expr, ast.Subscript):
            return indexed(expr, env, local)
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], _COMPARISONS):
            return mask_of([expr.left, *expr.comparators], env, local)
        if isinstance(expr, ast.UnaryOp) and not isinstance(expr.op, ast.Not):
            return array_obs(expr.operand, env, local)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            sides = [array_obs(side, env, local) for side in (expr.left, expr.right)]
            is_mask = all(side is not None and side.dtype == "Bool" for side in sides)
            return mask_of([expr.left, expr.right], env, local) if is_mask else None
        if isinstance(expr, ast.Call):
            ctor = _constructor_observed(expr, aliases, lambda node: number_of(node, env, local))
            if ctor is not None or hides_arguments(expr):
                return ctor
            if isinstance(expr.func, ast.Attribute):
                base = array_obs(expr.func.value, env, local)
                if base is not None:
                    m = expr.func.attr
                    if m in ("reshape", "view"):
                        first = expr.args[0] if len(expr.args) == 1 else None
                        raw = first if isinstance(first, (ast.Tuple, ast.List)) else None
                        if raw is not None:
                            return ObservedArray(rank=len(raw.elts), dtype=base.dtype, library=base.library)
                        if expr.args and not any(isinstance(a, ast.Starred) for a in expr.args):
                            return ObservedArray(rank=len(expr.args), dtype=base.dtype, library=base.library)
                    elif m == "astype" or (m in ("to", "type", "type_as") and base.library == "torch"):
                        if m == "astype":
                            stated = dtype_argument(expr, aliases, method_of=base.library)
                            dt = _observed_head(stated, aliases, base.dtype, jax=base.library == "jax")
                        else:
                            dt = torch_cast_head(
                                expr, aliases, lambda node: stated_head(node, aliases, None), base.dtype
                            )
                        return ObservedArray(
                            rank=base.rank, dtype=dt, shape=base.shape, library=base.library
                        )
                    elif m in TORCH_CAST_METHODS:
                        return ObservedArray(
                            rank=base.rank,
                            dtype=TORCH_CAST_METHODS[m],
                            shape=base.shape,
                            library=base.library,
                        )
                    elif m in _SAME_TYPE_METHODS:
                        return base
                    elif m in _SHAPE_PRESERVING_METHODS or m in TORCH_SHAPE_PRESERVING_METHODS:
                        return after_function(m, base)
                    elif m in ("any", "all"):
                        return reduced_mask(m, base, expr.args, expr.keywords)
                    elif m in _BOOL_RESULTS and base.library == "torch":
                        return mask_of([expr.func.value, *expr.args], env, local)
            fn_np = (
                attr_of_dotted(expr.func, aliases.np)
                or attr_of_dotted(expr.func, aliases.jnp)
                or attr_of_dotted(expr.func, aliases.mx)
            )
            fn_t = attr_of_dotted(expr.func, aliases.torch) or attr_of_dotted(expr.func, aliases.torch_f)
            if (fn_np or fn_t) in _MASKS and expr.args:
                return mask_of(expr.args[: 1 if (fn_np or fn_t) == "isin" else 2], env, local, library_of(expr.func))
            if fn_np in ("any", "all") and expr.args:
                base = array_obs(expr.args[0], env, local)
                return None if base is None else reduced_mask(fn_np, base, expr.args[1:], expr.keywords)
            if fn_np in _SHAPE_PRESERVING_NP_FUNCS and expr.args and (fn_np != "sort" or sort_rule(expr) == "like"):
                return after_function(fn_np, array_obs(expr.args[0], env, local))
            if attr_of_dotted(expr.func, aliases.mx) in MLX_SHAPE_PRESERVING and expr.args:
                return array_obs(expr.args[0], env, local)
            if fn_t in TORCH_SHAPE_PRESERVING_FUNCS and expr.args:
                return after_function(fn_t, array_obs(expr.args[0], env, local))
        return None

    def mask_of(
        nodes: Sequence[ast.expr], env: _Env, local: _Local, library: str | None = None
    ) -> ObservedArray | None:
        """The bool array that a comparison of ``nodes`` gives, None when it can be one bool.

        ``library`` is the one of a function that gives an array for ``nodes`` that are not known.
        """
        parts = [
            mask_of([node.left, node.right], env, local)  # `x % 2 == 0`
            if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult) else array_obs(node, env, local)
            for node in nodes
        ]
        others = [node for node, part in zip(nodes, parts) if part is None and number_of(node, env, local) is None]
        arrays = [part for part in parts if part is not None]
        libraries = {part.library for part in arrays} or ({library} if others else set())
        if len(libraries) != 1 or (found := libraries.pop()) is None:
            return None
        ranks = [part.rank for part in arrays if part.rank is not None]
        if others or len(ranks) != len(arrays):
            return ObservedArray(rank=None, dtype="Bool", library=found)
        shape = arrays[0].shape if len(arrays) == 1 else None
        return ObservedArray(rank=max(ranks), dtype="Bool", shape=shape, library=found) if max(ranks) else None

    def reduced_mask(
        name: str, base: ObservedArray, args: Sequence[ast.expr], keywords: Sequence[ast.keyword]
    ) -> ObservedArray | None:
        """``x.any(axis=1)``, None when it gives one bool."""
        given = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        axis = _parse_int_or_tuple(args[0] if args else given.get("axis") or given.get("dim") or ast.Constant(None))
        keepdims = keepdims_argument(name, args, given, base.library)
        kept = False if keepdims is None else _bool_literal(keepdims)
        if axis is None or kept is None:
            return None
        fewer = 0 if kept else 1 if isinstance(axis, int) else len(axis)
        rank = None if base.rank is None else base.rank - fewer
        head = reduced(name, base.dtype, base.library)
        return ObservedArray(rank=rank, dtype=head, library=base.library) if rank is None or rank > 0 else None

    def indexed(expr: ast.Subscript, env: _Env, local: _Local) -> ObservedArray | None:
        """``x[:, 0]`` and ``x[mask]``, None when it can be one number."""

        def sizes(array: ObservedArray, rank: int) -> tuple[Any, ...]:
            return tuple(sr.ANY if size is None else size for size in array.shape or [None] * rank)

        def item_of(node: ast.expr) -> Any:
            if _is_newaxis(node, aliases):
                return None
            if isinstance(node, ast.Constant) and node.value is Ellipsis:
                return Ellipsis
            if isinstance(node, ast.Slice):
                bounds = (node.lower, node.upper, node.step)
                return slice(*(part and (_int_literal(part) or sr.ANY) for part in bounds))
            index = array_obs(node, env, local)
            if index is None and isinstance(node, ast.List):
                rank, head = _array_literal_info(node)
                index = ObservedArray(rank, head)
            if index is not None:
                if index.rank is None or index.dtype in (None, UNKNOWN_DTYPE):
                    return _UNRESOLVED
                return (sr.Mask if index.dtype == "Bool" else sr.IntArray)(sizes(index, index.rank))
            if (at := _int_literal(node)) is not None:
                return at
            return _UNRESOLVED if number_of(node, env, local) in (None, "bool", "float") else 0

        base = array_obs(expr.value, env, local)
        if base is None:
            return None
        items = [item_of(node) for node in (expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice])]
        if base.rank is None or _UNRESOLVED in items:
            sure = any(isinstance(item, (slice, sr.Mask, sr.IntArray)) for item in items)
            return replace(base, rank=None, shape=None) if sure else None
        found: Any = sr.index(sizes(base, base.rank), tuple(items))
        shape = getattr(getattr(found, "likely", None) or found, "value", ())
        return replace(
            base, rank=len(shape), shape=tuple(size if isinstance(size, int) else None for size in shape)
        ) if shape else None

    def after_function(name: str, base: ObservedArray | None) -> ObservedArray | None:
        if base is None:
            return None
        head = "Bool" if name in _BOOL_RESULTS else elementwise(name, base.dtype, base.library, x64=aliases.jax_x64)
        if name in _REAL_RESULTS:
            head = _REAL_PART.get(head or "", head)
        return replace(base, dtype=head)

    def number_of(expr: ast.AST | None, env: _Env, local: _Local) -> str | None:
        """What number ``expr`` is, None when it can be something else."""
        not_known: list[str] = []

        def name_kind(name: str) -> str | None:
            if name in env:
                return env[name].dtype if env[name].kind in ("number", "scalar") else None
            return local[name] if name in local else aliases.numbers.get(name)

        def reduced_kind(name: str, array: ast.expr) -> str:
            base = array_obs(array, env, local)
            if base is None or base.library != "numpy":
                not_known.append(name)  # `x.sum()` of a tensor is a tensor
            return UNKNOWN_DTYPE

        kind = number_kind(expr, name_kind, aliases, reduced_kind)
        return None if not_known else kind

    def library_of(node: ast.expr) -> str | None:
        """The library that the function or module ``node`` is in: ``jnp.tanh``, ``jax.lax.scan``."""
        while isinstance(node, ast.Attribute):
            node = node.value
            for library, names in modules.items():
                if any(name is not None and ast.unparse(node) == name for name in names):
                    return library
        return None

    def eval_obs(expr: ast.AST, env: _Env, local: _Local) -> ObservedArray | None:
        """The array that ``expr`` gives, or that it is surely none. ``local`` are the names of a function."""
        found = array_obs(expr, env, local)
        if found is not None:
            return found
        if isinstance(expr, ast.Name) and expr.id in env:
            return env[expr.id]
        kind = number_of(expr, env, local)
        if kind is not None:
            return ObservedArray(rank=0, dtype=kind, kind="number" if kind in PYTHON_NUMBERS else "scalar")
        if isinstance(expr, ast.Constant):
            return ObservedArray(rank=0, kind="none" if expr.value is None else "other")
        makes = expr.func.id if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) else None
        if isinstance(expr, _DISPLAYS) or (makes in _CONTAINERS and makes not in top_defs and makes not in local):
            return ObservedArray(rank=0, kind="other")
        library = made_by(expr, env, local)
        return None if library is None else ObservedArray(rank=0, library=library, kind="library")

    def made_by(expr: ast.AST, env: _Env, local: _Local) -> str | None:
        """The library of an array whose axes are not known: ``jnp.tanh(xs)``, ``2 * jnp.tanh(xs)``."""
        if isinstance(expr, ast.BinOp):
            sides = [eval_obs(side, env, local) for side in (expr.left, expr.right)]
            found = {side.library for side in sides if side is not None and side.kind in ("array", "library")}
            return found.pop() if len(found) == 1 else None
        if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)):
            return None
        library = library_of(expr.func)
        in_jax = aliases.jax is not None and any(
            is_dotted_attr(expr.func.value, aliases.jax, part) for part in ("nn", "random")
        )
        return library if in_jax or expr.func.attr in _GIVES_ARRAY else None

    def record_call(
        qualname: str,
        fn_def: ast.FunctionDef | ast.AsyncFunctionDef,
        sub: ast.Call,
        env: _Env,
        local: _Local,
        *,
        skip_self: bool = False,
    ) -> None:
        given: dict[str, ObservedArray] = {}
        for name, arg in arguments_of(sub, fn_def, skip_self=skip_self):
            obs = eval_obs(arg, env, local)
            if obs is not None:
                given[name] = obs
        for name, obs in of_one_call(given).items():
            observed.setdefault(qualname, {}).setdefault(name, []).append(obs)

    def scan_block(
        stmts: list[ast.stmt],
        outer_env: dict[str, ObservedArray],
        outer_instances: dict[str, str],
        hidden: _Local,
    ) -> None:
        """Record the calls in ``stmts``. ``hidden`` are the names that a function binds itself."""
        env = dict(outer_env)
        instances = dict(outer_instances)

        def forget(names: Iterable[str]) -> None:
            for name in names:
                env.pop(name, None)
                instances.pop(name, None)

        for stmt in stmts:
            blocks = child_blocks(stmt)
            inner = {id(sub) for block in blocks for sub in block}
            own = list(_own_expressions(stmt, inner))
            in_comprehension = comprehension_names(own)
            for sub in own:
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if id(sub) in in_comprehension:
                        names = in_comprehension[id(sub)]
                        seen = {name: obs for name, obs in env.items() if name not in names}
                    else:
                        names, seen = frozenset[str](), env
                    if sub.func.id in names:
                        continue
                    inside = {**hidden, **dict.fromkeys(names)}
                    if sub.func.id in top_defs and sub.func.id not in hidden:
                        record_call(sub.func.id, top_defs[sub.func.id], sub, seen, inside)
                    elif sub.func.id in instances:
                        cls_name = instances[sub.func.id]
                        forward = forward_defs[cls_name]
                        record_call(f"{cls_name}.forward", forward, sub, seen, inside, skip_self=True)
                elif isinstance(sub, ast.Call) and (library := library_of(sub.func)) is not None:
                    # `jax.lax.scan(cell, ...)` calls `cell` with JAX arrays.
                    for arg in sub.args:
                        if isinstance(arg, ast.Name) and arg.id in top_defs and arg.id not in hidden:
                            seen_by = observed.setdefault(arg.id, {})
                            for param in top_defs[arg.id].args.args:
                                found_library = ObservedArray(rank=0, library=library, kind="library")
                                seen_by.setdefault(param.arg, []).append(found_library)
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                found = [
                    (name, value, None if value is None else eval_obs(value, env, hidden))
                    for target in targets
                    for name, value in assigned(target, stmt.value)
                ]
                forget(bound_names(stmt))
                for name, value, obs in found:
                    forget([name])
                    if obs is not None:
                        env[name] = obs
                    elif (
                        isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name)
                        and value.func.id in forward_defs
                    ):
                        instances[name] = value.func.id
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = stmt.args
                local: dict[str, str | None] = dict(annotated_numbers(stmt, aliases))
                local |= {a.arg: None for a in (args.vararg, args.kwarg) if a is not None}
                local |= {name: None for sub in stmt.body for name in bound_names(sub)}
                scan_block(
                    list(stmt.body),
                    {name: obs for name, obs in env.items() if name not in local},
                    {name: cls for name, cls in instances.items() if name not in local},
                    {**hidden, **local},
                )
                forget(bound_names(stmt))
                continue
            if isinstance(stmt, ast.ClassDef):
                forget(bound_names(stmt))
                continue
            if isinstance(stmt, ast.If):
                forget(walrus_names(stmt.test))
            else:
                # A loop reads what its last round left, a handler what the failed block did.
                forget(bound_names(stmt))
            for block in blocks:
                scan_block(block, env, instances, hidden)
            forget(bound_names(stmt))

    scan_block(list(tree.body), {}, {}, {})
    return observed


def arguments_of(
    call: ast.Call, fn: ast.FunctionDef | ast.AsyncFunctionDef, *, skip_self: bool = False
) -> list[tuple[str, ast.expr]]:
    """What ``call`` gives to the parameters of ``fn``, up to a ``*args``."""
    names = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    if skip_self and names and names[0] in ("self", "cls"):
        names = names[1:]
    plain = list(itertools.takewhile(lambda arg: not isinstance(arg, ast.Starred), call.args))
    return [*zip(names, plain), *((kw.arg, kw.value) for kw in call.keywords if kw.arg is not None)]


@dataclass(frozen=True, slots=True)
class PassedOn:
    """A call in the body of a function that each run makes, of another function of the repository."""

    callee: Any  # the key of its observations
    # The parameter that gets it, the caller's one that it comes from, whether it is that array as the caller got it,
    # and the rank that the caller needs it to have.
    arguments: tuple[tuple[str, str, bool, int | None], ...]
    # The parameters that get something else, which is an array when one of these of the caller's is one: `x * w`.
    # With none of them it is one for sure: `x @ w`.
    computed: tuple[tuple[str, frozenset[str]], ...] = ()


def calls_passed_on(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    aliases: LibAliases,
    callees: Mapping[str, tuple[Any, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> list[PassedOn]:
    """The calls of ``callees`` in ``fn`` that get its parameters: ``normalize(x)`` and ``self.scale(x * 2)``."""
    params = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    assigned_names = set[str]().union(*map(bound_names, fn.body))
    local = params | assigned_names
    calls: list[tuple[ast.Call, tuple[Any, ast.FunctionDef | ast.AsyncFunctionDef]]] = []
    for node, given in run_by_all(fn.body):
        if given is None and isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else f"{ast.unparse(func.value)}.{func.attr}"
            if name in callees and name not in local:
                calls.append((node, callees[name]))
    if not calls:
        return []
    numbers = {name: kind for name, kind in annotated_numbers(fn, aliases) if kind and name not in assigned_names}

    def is_number(node: ast.expr) -> bool:
        def kind(name: str) -> str | None:
            return numbers.get(name) if name in local else aliases.numbers.get(name)

        return number_kind(node, kind, aliases) is not None

    until = _parameter_until(fn, params, lambda value, name: _keeps_axes(value, name, aliases, is_number))
    bound = _parameter_until(fn, params, lambda value, name: False)  # `x = x / 255` can give another type
    made_of = values_of_names(fn, params)
    arrays = params - set(numbers)
    ranks = _extract_body_cues(fn, params, aliases, {})[0]
    once = _given_once(fn)

    def source_of(value: ast.expr, at: tuple[int, int]) -> tuple[str, bool] | None:
        """The parameter whose axes ``value`` has at ``at``, and whether it is that array as the caller got it."""
        itself = True
        while True:
            name = next((n for n in sorted(arrays_in(value)) if _keeps_axes(value, n, aliases, is_number)), None)
            itself = itself and isinstance(value, ast.Name)
            if name is None:
                return None
            if name in arrays and at < until.get(name, _NEVER):
                return name, itself and at < bound.get(name, _NEVER)
            if name not in once or _start(once[name]) >= at:
                return None
            at, value = _start(once[name]), once[name].value

    found: list[PassedOn] = []
    for call, (key, callee) in calls:
        arguments: list[tuple[str, str, bool, int | None]] = []
        computed: list[tuple[str, frozenset[str]]] = []
        for formal, value in arguments_of(call, callee, skip_self=isinstance(call.func, ast.Attribute)):
            source = source_of(value, _start(call))
            if source is not None:
                arguments.append((formal, *source, ranks.get(source[0])))
            if _is_surely_array(value, aliases, once) or (source is not None and ranks.get(source[0])):
                computed.append((formal, frozenset()))
            elif source is None and not is_number(value):
                made_by = frozenset(param for name in arrays_in(value) for param in made_of.get(name, ())) & arrays
                if made_by:
                    computed.append((formal, made_by))
        if arguments or computed:
            found.append(PassedOn(key, tuple(arguments), tuple(computed)))
    return found


def _given_once(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.Assign]:
    """The assignment of each name that gets one value in ``fn``, and the same one in each call."""
    params = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
    times = Counter(name for stmt in fn.body for name, _ in bindings(stmt))
    return {
        stmt.targets[0].id: stmt for stmt, given in run_by_all(fn.body)
        if given is None and isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
        and times[stmt.targets[0].id] == 1 and stmt.targets[0].id not in params
    }


def _is_surely_array(node: ast.expr, aliases: LibAliases, once: Mapping[str, ast.Assign]) -> bool:
    """Whether ``node`` gives an array, or one item of it, whatever is in it: ``x @ w``, ``x[:, None]``."""
    if isinstance(node, ast.Name) and node.id in once:
        value = once[node.id].value
        return _is_surely_array(value, aliases, {name: stmt for name, stmt in once.items() if name != node.id})
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.MatMult) or any(
            _is_surely_array(side, aliases, once) for side in (node.left, node.right)
        )
    if isinstance(node, ast.UnaryOp):
        return not isinstance(node.op, ast.Not) and _is_surely_array(node.operand, aliases, once)
    if isinstance(node, ast.Subscript):
        index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        return any(isinstance(part, ast.Slice) or _is_newaxis(part, aliases) for part in index)
    if isinstance(node, ast.Attribute):
        return node.attr == "T"
    name = _function_name(node.func, aliases) if isinstance(node, ast.Call) else None
    if name is None or not isinstance(node, ast.Call):
        return False
    return name in _MAKES_ARRAY or (name in _GIVES_ARRAY - _REDUCTION_NAMES and any(
        _is_surely_array(arg, aliases, once) for arg in node.args
    ))


def pass_on(observed: dict[Any, dict[str, list[ObservedArray]]], passed: Mapping[Any, list[PassedOn]]) -> None:
    """Add to ``observed`` what the calls of each function give to the functions that it calls in turn."""
    left = list(passed)
    while left:
        caller = left.pop()
        given = observed.get(caller, {})
        for call in passed.get(caller, ()):
            bucket = observed.setdefault(call.callee, {})

            def add(formal: str, obs: ObservedArray, bucket: dict[str, list[ObservedArray]] = bucket) -> None:
                known = bucket.setdefault(formal, [])
                if obs not in known:
                    known.append(obs)
                    left.append(call.callee)

            for formal, param, itself, rank in call.arguments:
                for obs in tuple(given.get(param, ())):
                    if obs.kind == "computed":
                        add(formal, obs)
                        continue
                    if (obs.kind != "array" and not itself) or (rank is not None and obs.rank != rank):
                        continue
                    shapes = dict(obs.beside)
                    beside = tuple((to, shapes[of]) for to, of, whole, _ in call.arguments if whole and of in shapes)
                    add(formal, replace(obs, beside=beside) if itself else replace(
                        obs, dtype=None, shape=None, beside=()
                    ))
            for formal, params in call.computed:
                kinds = {obs.kind for name in params for obs in given.get(name, ())}
                if not params or kinds & {"array", "computed"}:
                    add(formal, ObservedArray(rank=None, kind="computed"))


def _own_expressions(stmt: ast.stmt, inner: set[int]) -> Iterator[ast.AST]:
    """All of ``stmt`` that runs in its scope, without the statements in its blocks, whose ids are in ``inner``."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    for child in ast.iter_child_nodes(stmt):
        if isinstance(child, (ast.ExceptHandler, ast.match_case)) or id(child) in inner:
            continue
        yield from in_scope(child)


def _walk_without_nested_defs(node: ast.AST) -> list[ast.AST]:
    """Walk AST children without descending into nested function/class bodies."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        if cur is not node and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return out


# ---------------------------------------------------------------------------
# Existing annotation inspection (read rank/dtype from partial annotations)
# ---------------------------------------------------------------------------

_INTEGER_HEADS = frozenset({"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64"})
_BARE_ARRAY_NAMES = frozenset({"ndarray", "NDArray", "LooseArray", "Array", "Tensor"})


def is_refinable_array_annotation(ann: ast.expr | None, aliases: LibAliases) -> tuple[bool, str | None]:
    """Whether ``ann`` is a bare/unshaped array annotation eligible for ``--refine``.

    Recognizes ``np.ndarray``, ``np.ndarray[Any, Any]``, ``npt.NDArray``,
    ``npt.NDArray[np.float64]``, ``LooseArray``, ``jax.Array``,
    ``torch.Tensor``, ``mx.array`` and ``Array[Any, Any]``. Never matches an already-shaped numty head (``F64[...]``)
    or fixed-rank ``ndarray[tuple[int, int], ...]``.
    Returns ``(is_refinable, optional_dtype_head)``.
    """
    if ann is None:
        return False, None
    if isinstance(ann, ast.Name):
        return ann.id in _BARE_ARRAY_NAMES, None
    if isinstance(ann, ast.Attribute):
        if ann.attr in _BARE_ARRAY_NAMES:
            return True, None
        # `mx.array`, MLX's array type.
        return attr_of_dotted(ann, aliases.mx) == "array", None
    if isinstance(ann, ast.Subscript):
        base = ann.value
        base_name = base.attr if isinstance(base, ast.Attribute) else (base.id if isinstance(base, ast.Name) else None)
        if base_name == "Array" and ast.unparse(ann.slice) == "(Any, Any)":
            return True, None  # `Array[Any, Any]` of numty.array_api, numty.jax or numty.mlx
        if base_name == "NDArray":
            dt = _dtype_from_expr(ann.slice, aliases)
            return True, dt
        if base_name == "ndarray" and isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2:
            shape_arg, dtype_arg = ann.slice.elts
            unshaped = (
                (isinstance(shape_arg, ast.Name) and shape_arg.id == "Any")
                or (
                    isinstance(shape_arg, ast.Subscript)
                    and isinstance(shape_arg.value, ast.Name)
                    and shape_arg.value.id == "tuple"
                    and isinstance(shape_arg.slice, ast.Tuple)
                    and len(shape_arg.slice.elts) == 2
                    and isinstance(shape_arg.slice.elts[1], ast.Constant)
                    and shape_arg.slice.elts[1].value is Ellipsis
                )
            )
            if unshaped:
                dt = None
                if (
                    isinstance(dtype_arg, ast.Subscript)
                    and (
                        (isinstance(dtype_arg.value, ast.Attribute) and dtype_arg.value.attr == "dtype")
                        or (isinstance(dtype_arg.value, ast.Name) and dtype_arg.value.id == "dtype")
                    )
                ):
                    dt = _dtype_from_expr(dtype_arg.slice, aliases)
                return True, dt
    return False, None


def _existing_annotation_info(
    ann: ast.expr | None,
) -> tuple[int | None, str | None, tuple[str | None, ...] | None]:
    """If a param already has a numty annotation like ``F64["a b"]``, extract ``(rank, head, dim_names)``."""
    if ann is None:
        return None, None, None
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name) and ann.value.id in VALID_DTYPES:
        head = ann.value.id
        sl = ann.slice
        if isinstance(sl, ast.Tuple):
            if not sl.elts:
                return 0, head, ()
            if any(isinstance(e, ast.Starred) for e in sl.elts):
                return None, head, None
            names = tuple(e.id if isinstance(e, ast.Name) and e.id != "int" else None for e in sl.elts)
            return len(sl.elts), head, names
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            words = sl.value.split()
            if any(w.startswith("*") or w == "..." for w in words):
                return None, head, None
            names = tuple(w if w.isidentifier() and w != "int" else None for w in words)
            return len(words), head, names
        if isinstance(sl, ast.Name) and sl.id != "int":
            return 1, head, (sl.id,)
        return 1, head, (None,)
    return None, None, None


# ---------------------------------------------------------------------------
# Per-function rank/name cue extraction & AST -> Chain lowering
# ---------------------------------------------------------------------------

_NEVER = (sys.maxsize, 0)


def _start(node: ast.AST) -> tuple[int, int]:
    return getattr(node, "lineno", 0), getattr(node, "col_offset", 0)


# What gives a name a new value.
_Value: TypeAlias = ast.expr | ast.AugAssign


def _parameter_until(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, param_names: set[str], keeps: Callable[[_Value, str], bool]
) -> dict[str, tuple[int, int]]:
    """The place in the source after which a parameter's name can hold a value that ``keeps`` does not accept."""
    until: dict[str, tuple[int, int]] = {}

    def end(name: str, node: ast.AST) -> None:
        if name in param_names:
            at = (getattr(node, "end_lineno", None) or 0, getattr(node, "end_col_offset", None) or 0)
            until[name] = min(at, until.get(name, _NEVER))

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name, value in assigned(target, node.value):
                    if value is None or not keeps(value, name):
                        end(name, node)
            visit(node.value)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and not keeps(node, node.target.id):
                end(node.target.id, node)
            visit(node.value)
        elif isinstance(node, (ast.Name, *_NESTED, ast.ExceptHandler, ast.Attribute, ast.pattern)):
            own = node if isinstance(node, _NESTED) else None
            for name, _ in bindings(node):
                # What a nested function binds can change from its `def` on.
                if own is None or name in param_names:
                    end(name, node)
            if own is None:
                for child in ast.iter_child_nodes(node):
                    visit(child)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child)

    for stmt in fn.body:
        visit(stmt)
    return until


_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_AS_ARRAY = frozenset({"asarray", "asanyarray", "ascontiguousarray", "asfortranarray", "array", "as_tensor", "copy"})


def _keeps_axes(
    value: _Value, name: str, aliases: LibAliases, is_number: Callable[[ast.expr], bool] | None = None
) -> bool:
    """Whether ``value`` has the axes of the array ``name``: ``np.asarray(x)``, ``x * 2``, ``x.copy()``.

    ``x * w`` has more of them when ``w`` has. With ``is_number`` it counts only when ``w`` has no more axes for sure.
    """

    def keeps(node: ast.expr) -> bool:
        return _keeps_axes(node, name, aliases, is_number)

    def no_more_axes(node: ast.expr) -> bool:
        """Whether ``node`` is a number, or a reduction of the array: ``x.mean(axis=0)``, ``np.max(x)``."""
        if is_number is None or is_number(node) or isinstance(node, ast.Constant):
            return True
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            return False
        options = [*node.args, *(kw.value for kw in node.keywords)]
        reduced_array = node.func.value if keeps(node.func.value) else options.pop(0) if node.args else None
        return (
            node.func.attr in _REDUCTION_NAMES | {"norm", "median"}
            and reduced_array is not None and keeps(reduced_array)
            and not any(isinstance(sub, ast.Name) for option in options for sub in ast.walk(option))
        )

    if isinstance(value, ast.AugAssign):
        # In place in NumPy and PyTorch. JAX makes a new array.
        return is_number is None or keeps(ast.BinOp(value.target, value.op, value.value))
    if isinstance(value, ast.Name):
        return value.id == name
    if isinstance(value, ast.UnaryOp):
        return keeps(value.operand)
    if isinstance(value, ast.BinOp):
        if isinstance(value.op, ast.MatMult):
            return False
        sides = [(side, keeps(side)) for side in (value.left, value.right)]
        return any(kept for _, kept in sides) and all(kept or no_more_axes(side) for side, kept in sides)
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)):
        return False
    np_like = next(
        (fn for mod in (aliases.np, aliases.jnp, aliases.mx) if (fn := attr_of_dotted(value.func, mod)) is not None),
        None,
    )
    of_torch = attr_of_dotted(value.func, aliases.torch) or attr_of_dotted(value.func, aliases.torch_f)
    fn = np_like or of_torch or value.func.attr
    limits = [*value.args, *(kw.value for kw in value.keywords)] if fn in ("clip", "clamp", "clamp_") else []
    if np_like is not None or of_torch is not None or array_api_function(value.func, aliases) is not None:
        same = fn in _AS_ARRAY or fn in _SHAPE_PRESERVING_NP_FUNCS or fn in TORCH_SHAPE_PRESERVING_FUNCS
        return (
            same and bool(value.args) and _kwarg(value, "ndmin") is None
            and keeps(value.args[0]) and all(map(no_more_axes, limits[1:]))
        )
    return (
        value.func.attr in _SHAPE_PRESERVING_METHODS
        or value.func.attr in TORCH_SHAPE_PRESERVING_METHODS
        or value.func.attr in TORCH_CAST_METHODS
    ) and keeps(value.func.value) and all(map(no_more_axes, limits))


def _function_name(node: ast.AST, aliases: LibAliases) -> str | None:
    """The function of an array library that ``node`` is: ``stack`` for ``np.stack``."""
    return (
        attr_of_dotted(node, aliases.np)
        or attr_of_dotted(node, aliases.jnp)
        or attr_of_dotted(node, aliases.torch)
        or attr_of_dotted(node, aliases.mx)
        or array_api_function(node, aliases)
    )


def _is_einsum(node: ast.AST, aliases: LibAliases) -> bool:
    return _function_name(node, aliases) == "einsum"


def _einsum_labels(call: ast.Call) -> tuple[list[str], str] | None:
    """The labels of each operand of ``einsum("ij,jk->ik", a, b)``, and those of the result: ``ij``, ``jk``, ``ik``."""
    spec = call.args[0] if call.args else None
    if not isinstance(spec, ast.Constant) or not isinstance(spec.value, str):
        return None
    left, stated, result = spec.value.replace(" ", "").partition("->")
    terms = left.split(",")
    if len(terms) != len(call.args) - 1 or not all(map(str.isalpha, terms)):
        return None
    if not stated:
        result = "".join(sorted(label for label in set(left) - {","} if left.count(label) == 1))
    return (terms, result) if set(result) <= set(left) - {","} and len(set(result)) == len(result) else None


def _broadcast_with(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, called_with: Mapping[str, Set[int]]
) -> dict[str, list[tuple[tuple[int, int], float]]]:
    """For ``x = x - c``: ``x`` with the place from which it can have the axes of ``c`` too, and their number.

    The number is not known, and so infinite, for ``x - c[None]`` and for an array that the body makes.
    """
    made_of = values_of_names(fn, called_with)
    made = set[str]().union(*map(bound_names, fn.body))
    found: dict[str, list[tuple[tuple[int, int], float]]] = {}
    for node in ast.walk(fn):
        for targets, value in [] if isinstance(node, ast.AugAssign) else values_given(node):
            names = {target.id for target in targets if isinstance(target, ast.Name)} & set(called_with)
            if names and any(isinstance(sub, ast.BinOp) for sub in ast.walk(value)):
                read = arrays_in(value)
                plain = read <= set(called_with) and not any(
                    isinstance(sub, (ast.Subscript, ast.Call)) for sub in ast.walk(value)
                )
                for name in names:
                    others = set[str]().union(*(made_of.get(other, ()) for other in read)) & set(called_with) - {name}
                    if others:
                        known = plain and not (read - {name}) & made
                        axes = max(max(called_with[other]) for other in others) if known else float("inf")
                        found.setdefault(name, []).append((_start(value), axes))
    return found


def _extract_body_cues(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    param_names: set[str],
    aliases: LibAliases,
    called_with: Mapping[str, Set[int]],
) -> tuple[dict[str, int], dict[tuple[str, int], str], list[set[str]], set[str]]:
    """Extract (exact_ranks, preferred_axis_names, equal_rank_groups, any_rank) from body cues.

    ``any_rank`` are the parameters that the function takes with more than
    one rank: ``if x.ndim == 1: ...`` has a branch for one of them.
    ``called_with`` are the ranks of the arrays that the calls give.
    """
    stated: dict[str, set[int]] = {}
    axis_names: dict[tuple[str, int], str] = {}
    equal_groups: list[set[str]] = []
    until = _parameter_until(fn, param_names, lambda value, name: _keeps_axes(value, name, aliases))
    # A rank holds for each call only when the code that states it runs in each call.
    for_all = {id(node): given for node, given in run_by_all(fn.body)}

    wider = _broadcast_with(fn, called_with) if len(called_with) > 1 else {}

    def got_axes(name: str, node: ast.AST, rank: int | None = None) -> bool:
        """Whether the calls show that the parameter got axes from another one before ``node``: ``x = x - c``."""
        fewest = min(called_with.get(name, {0}))
        return any(
            at < _start(node) and (axes > fewest if rank is None else axes >= rank > fewest)
            for at, axes in wider.get(name, ())
        )

    def state_rank(name: str, rank: int, node: ast.AST) -> bool:
        """Take ``rank`` for the parameter, unless it has got axes that it did not come with."""
        if got_axes(name, node, rank):
            return False
        if for_all.get(id(node), "") in (None, name):
            stated.setdefault(name, set()).add(rank)
        return True

    def is_param(node: ast.AST) -> TypeGuard[ast.Name]:
        """A parameter, read where it still has the axes it came with."""
        return isinstance(node, ast.Name) and node.id in param_names and _start(node) < until.get(node.id, _NEVER)

    def is_param_shape(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "shape"
            and is_param(node.value)
        ):
            return node.value.id
        # PyTorch `x.size()` with no args
        if (
            isinstance(node, ast.Call)
            and not node.args
            and not node.keywords
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "size"
            and is_param(node.func.value)
        ):
            return node.func.value.id
        return None

    def is_param_ndim(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "ndim"
            and is_param(node.value)
        ):
            return node.value.id
        return None

    def _array_func(node: ast.AST) -> str | None:
        return _function_name(node, aliases)

    for node in _walk_without_nested_defs(fn):
        # 1. `b, c, h, w = x.shape` or `b, c, h, w = x.size()`
        if isinstance(node, ast.Assign):
            pname = is_param_shape(node.value)
            if pname is not None:
                for tgt in node.targets:
                    if isinstance(tgt, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in tgt.elts):
                        for i, elt in enumerate(tgt.elts if state_rank(pname, len(tgt.elts), node) else ()):
                            if isinstance(elt, ast.Name) and elt.id != "_" and elt.id.isidentifier():
                                axis_names[(pname, i)] = elt.id
            # `n = x.shape[0]`
            if (
                isinstance(node.value, ast.Subscript)
                and (pname2 := is_param_shape(node.value.value)) is not None
            ):
                idx = _int_literal(node.value.slice)
                if idx is not None and idx >= 0:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id != "_":
                            axis_names.setdefault((pname2, idx), tgt.id)
            # `n = x.size(0)` (PyTorch)
            if (
                isinstance(node.value, ast.Call)
                and len(node.value.args) == 1
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "size"
                and is_param(node.value.func.value)
            ):
                idx = _int_literal(node.value.args[0])
                if idx is not None and idx >= 0:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id != "_":
                            axis_names.setdefault((node.value.func.value.id, idx), tgt.id)

        # 2. `assert x.ndim == 3` / `assert x.shape == y.shape`
        elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
            op = node.test.ops[0]
            left, right = node.test.left, node.test.comparators[0]
            if isinstance(op, ast.Eq):
                if (p := is_param_ndim(left)) is not None and (r := _int_literal(right)) is not None and r >= 0:
                    state_rank(p, r, node)
                elif (p := is_param_ndim(right)) is not None and (r := _int_literal(left)) is not None and r >= 0:
                    state_rank(p, r, node)
                elif (p1 := is_param_shape(left)) is not None and (p2 := is_param_shape(right)) is not None:
                    if for_all.get(id(node), "") is None and not got_axes(p1, node) and not got_axes(p2, node):
                        equal_groups.append({p1, p2})

        # 2b. `if x.ndim != 3: raise ValueError(...)` or `if a.ndim != 2 or b.ndim != 2: raise ...`
        elif refuses(node):
            branches = (
                list(node.test.values)
                if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.Or)
                else [node.test]
            )
            for br in branches:
                if isinstance(br, ast.Compare) and len(br.ops) == 1 and isinstance(br.ops[0], ast.NotEq):
                    left, right = br.left, br.comparators[0]
                    if (p := is_param_ndim(left)) is not None and (r := _int_literal(right)) is not None and r >= 0:
                        state_rank(p, r, node)
                    elif (p := is_param_ndim(right)) is not None and (r := _int_literal(left)) is not None and r >= 0:
                        state_rank(p, r, node)

        # 3. `x.transpose((0, 2, 1))`, `x.permute(0, 2, 1)`, `np.transpose` / `torch.permute`
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ("transpose", "permute")
                and is_param(node.func.value)
            ):
                if node.func.attr == "permute" or aliases.torch is None:
                    if len(node.args) == 1:
                        perm = _parse_int_or_tuple(node.args[0])
                        if isinstance(perm, tuple):
                            state_rank(node.func.value.id, len(perm), node)
                    elif len(node.args) > 1 and all(_int_literal(a) is not None for a in node.args):
                        state_rank(node.func.value.id, len(node.args), node)
            elif _array_func(node.func) in ("transpose", "permute") and len(node.args) >= 2:
                if is_param(node.args[0]):
                    perm = _parse_int_or_tuple(node.args[1])
                    if isinstance(perm, tuple):
                        state_rank(node.args[0].id, len(perm), node)
            # 4. `np.einsum` / `jnp.einsum` / `torch.einsum` -> exact ranks + dim names!
            elif _is_einsum(node.func, aliases) and (labels := _einsum_labels(node)) is not None:
                for term, arg in zip(labels[0], node.args[1:]):
                    if is_param(arg):
                        for i, ch in enumerate(term if state_rank(arg.id, len(term), node) else ""):
                            axis_names.setdefault((arg.id, i), ch)
            # 5. `concatenate` / `cat` / `concat` / `stack` -> equal ranks
            elif _array_func(node.func) in ("concatenate", "cat", "concat", "stack") and node.args:
                if isinstance(node.args[0], (ast.List, ast.Tuple)):
                    pnames = {elt.id for elt in node.args[0].elts if is_param(elt) and not got_axes(elt.id, elt)}
                    if len(pnames) >= 2 and for_all.get(id(node), "") is None:
                        equal_groups.append(pnames)

    def rank_of(node: ast.AST) -> str | None:
        """The parameter whose rank ``node`` reads: ``x.ndim``, ``len(x.shape)``, ``np.ndim(x)``, ``x.dim()``."""
        if (p := is_param_ndim(node)) is not None:
            return p
        if not isinstance(node, ast.Call):
            return None
        if len(node.args) == 1 and isinstance(node.func, ast.Name) and node.func.id == "len":
            return is_param_shape(node.args[0])
        if len(node.args) == 1 and _array_func(node.func) == "ndim" and is_param(node.args[0]):
            return node.args[0].id
        if not node.args and isinstance(node.func, ast.Attribute) and node.func.attr in ("dim", "ndimension"):
            return node.func.value.id if is_param(node.func.value) else None
        return None

    any_rank = {name for name, found in stated.items() if len(found) > 1}
    checks: set[int] = set()
    for node in _walk_without_nested_defs(fn):
        if refuses(node) or isinstance(node, ast.Assert):
            checks |= {id(sub) for sub in ast.walk(node.test)}
        elif isinstance(node, ast.Match) and (p := rank_of(node.subject)) is not None:
            any_rank.add(p)
    for node in _walk_without_nested_defs(fn):
        if isinstance(node, ast.Compare) and id(node) not in checks:
            sides = [node.left, *node.comparators]
            if any(_parse_int_or_tuple(side) is not None for side in sides):
                any_rank |= {p for side in sides if (p := rank_of(side)) is not None}
    ranks = {name: found.pop() for name, found in stated.items() if len(found) == 1}
    # `if x.ndim == 1: y = x[None]` and then `n, m = x.shape` for all: the function takes that rank only.
    return ranks, axis_names, equal_groups, any_rank - set(ranks)


def _propagate_equal_ranks(ranks: dict[str, int], groups: list[set[str]]) -> None:
    """Propagate known ranks across equal-rank parameter groups until fixed point."""
    changed = True
    while changed:
        changed = False
        for group in groups:
            known = {ranks[p] for p in group if p in ranks}
            if len(known) == 1:
                r = next(iter(known))
                for p in group:
                    if p not in ranks:
                        ranks[p] = r
                        changed = True


def _is_overloaded(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _takes_others(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str, kinds: set[str], stated_rank: int | None
) -> bool:
    """Whether ``fn`` can run for a value that is no array, of one of ``kinds``, as its parameter ``name``.

    ``n, m = x.shape`` fails for a number, so a call with one is an error, and the annotation reports it.
    """
    if any(name in bound_names(stmt) for stmt in fn.body):
        reads = False  # `x = np.asarray(x)`
    else:
        reads = any(
            isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == name
            for node, given in run_by_all(fn.body) if given is None
        )
    has_axes = bool(stated_rank)
    refused = {"number": reads or has_axes, "scalar": has_axes, "none": reads, "other": reads}
    return any(not refused[kind] for kind in kinds)


def lower_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
    aliases: LibAliases,
    callsites: dict[str, list[ObservedArray]],
    *,
    is_method: bool = False,
    is_nn_module_method: bool = False,
    callee_defs: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] | None = None,
    class_layers: Mapping[str, LayerSpec] | None = None,
    default_dtype: str | None = None,
) -> tuple[FunctionChain | None, str | None]:
    """Lower one function AST into a ``FunctionChain``, or return ``(None, skip_reason)``."""
    if _is_overloaded(fn):
        return None, None

    all_params = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    if is_method and all_params and all_params[0].arg in ("self", "cls"):
        all_params = all_params[1:]
    if not all_params:
        return None, None
    if len(all_params) > MAX_PARAMS:
        return None, f"function has {len(all_params)} parameters (exceeds limit {MAX_PARAMS})"
    if exceeds_func_stmts(fn):
        return None, f"function exceeds {MAX_FUNC_STMTS} statements"

    own_aliases = function_aliases(fn, aliases)
    has_own_namespace = own_aliases is not aliases and own_aliases.xp is not None
    aliases = own_aliases
    param_names = {p.arg for p in all_params}
    called_with: dict[str, set[int]] = {}
    for name, found in callsites.items():
        given = {obs.rank for obs in found if obs.kind == "array"}
        if given and None not in given:  # one call of an unknown rank can give fewer axes than all others
            called_with[name] = {rank for rank in given if rank is not None}
    ranks, body_axis_names, equal_groups, any_rank = _extract_body_cues(fn, param_names, aliases, called_with)

    # Merge existing annotations & same-file / harvested call-site observations.
    param_dtypes: dict[str, str | None] = {}
    observed_libs: set[str] = set()
    # The libraries of arguments that were not read further.
    likely_libs: set[str] = set()
    mixed: list[str] = []
    defaults = dict(default_values(fn))
    not_numbers: set[str] = set()
    for p in all_params:
        ann_rank, ann_dtype, ann_dim_names = _existing_annotation_info(p.annotation)
        if ann_rank is not None:
            ranks[p.arg] = ann_rank
            any_rank.discard(p.arg)
        if ann_dtype is not None:
            param_dtypes[p.arg] = ann_dtype
        else:
            refinable, ref_dtype = is_refinable_array_annotation(p.annotation, aliases)
            if refinable and ref_dtype is not None:
                param_dtypes[p.arg] = ref_dtype
        if ann_dim_names is not None:
            for i, dname in enumerate(ann_dim_names):
                if dname is not None:
                    # Existing user-written dim names take priority over body guesses.
                    body_axis_names[(p.arg, i)] = dname

        observed = callsites.get(p.arg, [])
        obs_list = [o for o in observed if o.kind == "array"]
        others = {o.kind for o in observed} - {"array", "library", "computed"}
        likely_libs |= {o.library for o in observed if o.kind == "library"}
        default = defaults.get(p.arg)
        if isinstance(default, ast.Constant) and default.value is None:
            others.discard("none")
        if others and p.annotation is None and _takes_others(fn, p.arg, others, ranks.get(p.arg)):
            any_rank.add(p.arg)
        if obs_list or others & {"none", "other"} or (not others and any(o.kind == "computed" for o in observed)):
            not_numbers.add(p.arg)
        if obs_list:
            for o in obs_list:
                observed_libs.add(o.library)
            obs_ranks = {o.rank for o in obs_list if o.rank is not None}
            if len(obs_ranks) == 1 and p.arg not in any_rank:
                ranks.setdefault(p.arg, next(iter(obs_ranks)))
            obs_dtypes = {o.dtype for o in obs_list if o.dtype is not None}
            joined = join_dtype_heads(obs_dtypes)
            libraries = {o.library for o in obs_list}
            if obs_dtypes & {*_REAL_PART} and (libraries & {"numpy", "jax"} or len(obs_dtypes) > 1):
                joined = None  # `numty` and `numty.jax` have no head for complex numbers
            if joined not in (None, UNKNOWN_DTYPE) and p.arg not in param_dtypes:
                param_dtypes[p.arg] = joined
            elif joined is None and obs_dtypes and p.arg not in param_dtypes:
                # No annotation fits calls with integers and calls with floats, or calls with complex numbers.
                any_rank.add(p.arg)
                mixed.append(f"the calls give parameter {p.arg!r} the types {', '.join(sorted(obs_dtypes))}")

    _propagate_equal_ranks(ranks, equal_groups)
    for name in any_rank:
        ranks.pop(name, None)
    for pname, rank in ranks.items():
        if rank > MAX_RANK:
            return None, f"parameter {pname!r} has rank {rank} (exceeds limit {MAX_RANK})"

    array_params = [p.arg for p in all_params if p.arg in ranks]
    if not array_params:
        return None, mixed[0] if mixed else None

    library = detect_function_library(
        fn, aliases, observed_libs, likely_libs,
        is_nn_module_method=is_nn_module_method, has_own_namespace=has_own_namespace,
    )
    is_torch = library == "torch"
    is_jax = library == "jax"
    is_mlx = library == "mlx"
    is_strict = library == ARRAY_API
    if is_torch:
        rebound = {name for stmt in fn.body for name in bound_names(stmt)}  # `mask = mask == 0` takes any mask
        masks = (bool_masks(fn, aliases) & set(array_params)) - rebound
        param_dtypes = {**dict.fromkeys(masks, "Bool"), **param_dtypes}
    if is_strict:
        # numty.array_api has no head for NumPy's float16 and intp.
        param_dtypes = {p: {"F16": None, "Intp": "I64"}.get(dt or "", dt) for p, dt in param_dtypes.items()}

    # Build internal unique axis names for each array parameter:
    # `p__0`, `p__1`, ... so shaperules never collides two parameters' raw names.
    param_axis_names: dict[str, tuple[str, ...]] = {}
    inputs: dict[str, tuple[str, ...]] = {}
    preferred_names: dict[str, str] = {}
    for pname in array_params:
        r = ranks[pname]
        axes = tuple(f"{pname}__{i}" for i in range(r))
        param_axis_names[pname] = axes
        inputs[pname] = axes
        for i, internal in enumerate(axes):
            if (pname, i) in body_axis_names:
                preferred_names[internal] = body_axis_names[(pname, i)]

    # Walk straight-line body statements and emit shaperules Steps.
    steps: list[Step] = []
    env: dict[str, Ref | tuple[Any, ...]] = {p: Ref(p) for p in array_params}
    # Scalar/dim variable environment: maps local int var -> int | str (internal axis name or dim expr)
    dim_env: dict[str, Any] = {}
    # Dtypes of local array refs (best-effort single-file tracking for return dtype)
    ref_dtypes: dict[str, str | None] = {p: param_dtypes.get(p) or default_dtype for p in array_params}
    step_dtypes: list[str | None] = []
    facts = sr.Facts()
    incomplete_reasons: list[str] = []
    return_refs: list[Ref | tuple[Any, ...] | None] = []
    return_dtypes: list[str | None] = []
    return_non_array = is_generator(fn)
    known_callees = callee_defs or {}
    known_layers = class_layers or {}
    inline_stack: list[str] = [fn.name]
    inlined_steps = 0
    # The calls in this function that are being followed into, and the ones that were, to their end.
    inlined: list[ast.Call] = []
    followed: set[int] = set()
    cur_aliases = aliases
    # Names that a nested function can give another value at any call.
    shared: set[str] = set()
    # Which of the other names hold a number.
    numbers = Numbers(fn, aliases)
    for name in not_numbers:
        numbers.bind(name, None)
    # The steps whose result is a NumPy number and not an array: `x.sum()`.
    number_steps: set[int] = set()
    # The method calls whose object is a tracked array.
    on_arrays: set[int] = set()
    # `x.copy()`: a NumPy array gives an array and a NumPy number a number, also when there are no axes.
    same_kind: set[int] = set()
    repeated: set[str] = set()
    # The operations that are not followed, see `used_together`, and the expressions that `lower_expr` has read.
    unread: list[tuple[ast.AST, bool, str | None]] = []
    read: set[int] = set()
    in_each_call = running(fn.body)

    def add_step(step: Step, dtype: str | None = None) -> Ref:
        nonlocal inlined_steps
        if len(steps) >= MAX_CHAIN_STEPS:
            raise _LimitExceeded(f"chain exceeded {MAX_CHAIN_STEPS} steps")
        if len(inline_stack) > 1:
            if inlined_steps >= MAX_INLINED_STEPS:
                raise _LimitExceeded(f"inlined calls exceeded {MAX_INLINED_STEPS} steps")
            inlined_steps += 1
        idx = len(steps)
        steps.append(step)
        step_dtypes.append(dtype)
        if step.rule in ("like", "broadcast") and all(is_number_ref(arg) for arg in step.args):
            number_steps.add(idx)
        return Ref(idx)

    def promote_two(a: str | None, b: str | None) -> str | None:
        return promote(a, b, library, x64=x64())

    def promote_all(heads: list[str | None]) -> str | None:
        return reduce(promote_two, heads)

    def is_number_ref(val: Any) -> bool:
        return isinstance(val, Ref) and val.to in number_steps

    def x64() -> bool:
        return cur_aliases.jax_x64 or jax_x64_enabled()

    def number(node: ast.AST | None) -> str | None:
        """What number ``node`` is, None when it can be something else."""
        return numbers.kind(node, env, dim_env, reduced_kind)

    def reduced_kind(name: str, array: ast.expr) -> str:
        """The type of the number ``np.max(x)`` or ``x.max()``."""
        held = env.get(array.id) if isinstance(array, ast.Name) else None
        if held is None or library != "numpy" or name in ("argmax", "argmin"):
            return UNKNOWN_DTYPE
        return reduced(name, dtype_of(held), "numpy") or UNKNOWN_DTYPE

    def typed(ref: Ref | tuple[Any, ...], head: str | None) -> Ref | tuple[Any, ...]:
        """``ref`` with the element type ``head``."""
        return ref if head == dtype_of(ref) else add_step(Step("like", ref), head)

    def axes_counts(val: Any) -> set[int]:
        """How many axes the array can have, nothing when it is not known."""
        if not isinstance(val, Ref):
            return {len(val)} if isinstance(val, tuple) else set()
        if isinstance(val.to, str):
            return {len(inputs[val.to])}
        rules: Any = sr if library == "numpy" else sr.library(library)
        try:
            known = rules.requires(Chain(inputs=inputs, steps=steps[: val.to + 1]), facts=facts)
        except (ValueError, UnsupportedArgument):
            return set()
        shapes = [path.shape for path in known.paths]
        if known.open or any(isinstance(size, sr.Run) for shape in shapes for size in shape):
            return set()
        return {len(shape) for shape in shapes}

    def joined(left: Any, right: Any) -> tuple[str | None, str | None]:
        """The types of two operands. In PyTorch one with no axes does not widen the type of the other."""
        a, b = dtype_of(left), dtype_of(right)
        if is_jax and not x64() and a != b and {"F64", "I64", "U64"} & {a, b}:
            return UNKNOWN_DTYPE, UNKNOWN_DTYPE  # one is from NumPy, and JAX narrows it
        if not is_torch or a == b:
            return a, b
        counts = axes_counts(left), axes_counts(right)
        if (counts[0] == {0}) != (counts[1] == {0}):
            head = with_zero_axes(b, a) if counts[0] == {0} else with_zero_axes(a, b)
            return head, head
        if all(counts) and (0 not in counts[0] | counts[1] or counts[0] == counts[1] == {0}):
            return a, b
        return UNKNOWN_DTYPE, UNKNOWN_DTYPE

    def combine(
        name: str, left: Any, right: Any, left_node: ast.expr, right_node: ast.expr, library: str = library
    ) -> Ref | tuple[Any, ...] | None:
        """The function ``name`` of two operands. One of them can be a number.

        ``library`` is the one of the function: ``np.add`` of JAX arrays gives a NumPy array.
        """
        if left is not None and right is not None:
            head = elementwise_of_two(name, *joined(left, right), library, x64=x64())
            return add_step(Step("broadcast", left, right), "Bool" if name in _BOOL_RESULTS else head)
        array, other = (left, right_node) if left is not None else (right, left_node)
        kind = number(other)
        if array is None or kind is None:
            return None
        if name in _BOOL_RESULTS:
            return add_step(Step("like", array), "Bool")
        divide = name in ("div", "divide", "true_divide")
        head = with_number(dtype_of(array), kind, library, x64=x64(), divide=divide)
        if not divide:
            head = UNKNOWN_DTYPE if dtype_of(array) == "Bool" and name not in ("add", "multiply", "mul") else (
                elementwise_of_two(name, head, head, library, x64=x64())
            )
        return computed(array, head)

    def computed(array: Ref | tuple[Any, ...], head: str | None) -> Ref | tuple[Any, ...]:
        """The result of arithmetic on ``array``. NumPy gives a number for an array with no axes."""
        if library == "numpy" and isinstance(array, Ref) and (isinstance(array.to, int) or not inputs[array.to]):
            return add_step(Step("like", array), head)
        return typed(array, head)

    def kept(array: Ref | tuple[Any, ...], head: str | None) -> Ref:
        """The array itself, or a copy of it."""
        ref = add_step(Step("like", array), head)
        assert isinstance(ref.to, int)
        same_kind.add(ref.to)
        return ref

    def repeat_to(array: Ref | tuple[Any, ...], shape: tuple[int | str, ...], head: str | None) -> Ref:
        """``broadcast_to(array, shape)``, which repeats each axis of size 1."""
        axes: Iterable[Any] = _origin_input_axes(array) or ()
        if not axes and isinstance(array, Ref) and isinstance(array.to, int):
            axes = _step_shape(Chain(inputs=inputs, steps=steps[: array.to + 1]), library, facts) or ()
        names = (size if isinstance(size, str) else sr.forms.as_name(size) for size in axes)
        repeated.update(name for name in names if name is not None)
        return add_step(Step("broadcast_to", array, shape), head)

    def dtype_of(val: Ref | tuple[Any, ...] | None) -> str | None:
        if isinstance(val, Ref):
            if isinstance(val.to, str):
                return ref_dtypes.get(val.to)
            if 0 <= val.to < len(step_dtypes):
                return step_dtypes[val.to]
        return None

    def lower_product(name: str, left: Any, right: Any) -> Ref | None:
        """`dot`, `inner`, `outer`, `matmul`, or torch's `mm` and `bmm`, None when those two refuse the operands."""
        head = promote_two(dtype_of(left), dtype_of(right))
        if name in ("mm", "bmm"):
            sizes = [None if axes is None else tuple(axes) for axes in map(sizes_of_ref, (left, right))]
            equal = equal_batches(name, *sizes)
            if equal is None:
                return None
            for step in equal:
                add_step(step)
            name = "matmul"
        return add_step(Step(name, left, right), head)

    def axes_of(node: ast.AST) -> Sequence[Any] | None:
        """The sizes of the array that the name ``node`` holds now, None when they are not known."""
        return sizes_of_ref(env.get(node.id)) if isinstance(node, ast.Name) else None

    def sizes_of_ref(ref: Ref | tuple[Any, ...] | None) -> Sequence[Any] | None:
        if not isinstance(ref, Ref):
            return None
        axes = _origin_input_axes(ref)
        if axes is None and isinstance(ref.to, int):
            shape = _step_shape(Chain(inputs=inputs, steps=steps[: ref.to + 1]), library, facts)
            axes = None if shape is None else [sr.forms.as_name(size) or size for size in shape]
        return axes

    def shape_owner(node: ast.AST) -> ast.expr | None:
        """The array in ``x.shape`` and ``x.size()``."""
        if isinstance(node, ast.Attribute) and node.attr == "shape":
            return node.value
        if (
            isinstance(node, ast.Call)
            and not node.args
            and not node.keywords
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "size"
        ):
            return node.func.value
        return None

    def resolve_dim_expr(node: ast.AST) -> Any:
        """Resolve a dim expression inside reshape/etc. (int literal, -1, or unpacked axis name)."""
        v = _int_literal(node)
        if v is not None:
            return v
        if isinstance(node, ast.Name):
            return dim_env.get(node.id)
        idx: int | None = None
        owner: ast.expr | None = None
        if isinstance(node, ast.Subscript):
            idx, owner = _int_literal(node.slice), shape_owner(node.value)
        elif isinstance(node, ast.Call) and len(node.args) == 1:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "size":
                idx, owner = _int_literal(node.args[0]), node.func.value
            elif isinstance(node.func, ast.Name) and node.func.id == "len":
                idx, owner = 0, node.args[0]
        if idx is None or owner is None:
            return None
        axes = axes_of(owner)
        return axes[idx] if axes is not None and -len(axes) <= idx < len(axes) else None

    def sizes_of(node: ast.AST) -> tuple[Any, ...] | None:
        """The sizes that ``x.shape`` or one size like ``n`` stands for."""
        if (owner := shape_owner(node)) is not None:
            axes = axes_of(owner)
            return None if axes is None else tuple(axes)
        size = resolve_dim_expr(node)
        return None if size is None else (size,)

    def lose(names: Iterable[str]) -> None:
        """Forget ``names``, which get values that are not followed."""
        for name in names:
            env.pop(name, None)
            dim_env.pop(name, None)
            numbers.bind(name, None)

    def assign(targets: list[ast.expr], value: ast.expr) -> None:
        """Bind what ``targets`` get from ``value``, and forget the names that get something unknown."""
        owner, part_of_shape = shape_owner(value), slice(None)
        if isinstance(value, ast.Subscript) and isinstance(found_slice := resolve_index_item(value.slice), slice):
            owner, part_of_shape = shape_owner(value.value), found_slice  # `x.shape[:2]`
        values: dict[int, tuple[Any, Any, str | None]] = {}

        def evaluate(expr: ast.expr) -> tuple[Any, Any, str | None]:
            """The size, the array or the number that ``expr`` is."""
            if id(expr) not in values:
                dim = resolve_dim_expr(expr)
                ref = None if dim is not None else lower_expr(expr)
                values[id(expr)] = (dim, ref, number(expr) if dim is None and ref is None else None)
            return values[id(expr)]

        found: list[tuple[str, tuple[Any, Any, str | None]]] = []
        if owner is not None:
            axes = axes_of(owner)
            axes = None if axes is None else axes[part_of_shape]
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)):
                    found += [
                        (part.id, (size, None, "int")) for part, size in unpack(target, axes)
                        if isinstance(part, ast.Name)
                    ]
        else:
            for item in literal_items(value) or [value]:
                evaluate(item)
            found = [
                (name, evaluate(part))
                for target in targets for name, part in assigned(target, value) if part is not None
            ]
        for target in targets:
            lose(bound_names(target))
        for name, (dim, ref, kind) in found:
            lose([name])
            if name in shared:
                continue
            if dim is not None:
                dim_env[name] = dim
            elif ref is not None:
                env[name] = ref
            elif kind is not None:
                numbers.bind(name, kind)

    def resolve_shape_arg(args: list[ast.expr]) -> tuple[int | str, ...] | None:
        if len(args) == 1 and (owner := shape_owner(args[0])) is not None:
            axes = axes_of(owner)
            return None if axes is None or not all(isinstance(size, (int, str)) for size in axes) else tuple(axes)
        if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
            elts = args[0].elts
        else:
            elts = args
        if not elts:
            return ()
        dims: list[int | str] = []
        for elt in elts:
            d = resolve_dim_expr(elt)
            if d is None:
                return None
            dims.append(d)
        return tuple(dims)

    def resolve_index_item(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            return Ellipsis
        if _is_newaxis(node, cur_aliases):
            return None
        v = _int_literal(node)
        if v is not None:
            return v
        if isinstance(node, ast.Slice):
            lo = None if node.lower is None else _int_literal(node.lower)
            hi = None if node.upper is None else _int_literal(node.upper)
            st = None if node.step is None else _int_literal(node.step)
            if (
                (node.lower is not None and lo is None)
                or (node.upper is not None and hi is None)
                or (node.step is not None and st is None)
            ):
                return _UNRESOLVED
            return slice(lo, hi, st)
        return _UNRESOLVED

    def lower_expr(expr: ast.AST) -> Ref | tuple[Any, ...] | None:
        """The array that ``expr`` gives, None when its shape is not known. What it needs of the sizes is added."""
        read.add(id(expr))
        ref = lower_known(expr)
        if ref is None:
            parts = evaluated_parts(expr)
            for part in parts:
                if id(part) not in read:
                    lower_expr(part)
            not_followed(expr)
            for part in ast.iter_child_nodes(expr):
                if part not in parts:  # a side of `a if c else b`
                    for node in _walk_without_nested_defs(part):
                        not_followed(node)
        return ref

    def not_followed(node: ast.AST) -> None:
        """Note that nothing is known of what ``node`` needs, if it is an operation on arrays."""
        if isinstance(node, ast.Assign):
            if not any(isinstance(target, ast.Subscript) for target in node.targets):
                return
        elif not isinstance(node, OPERATIONS) or id(node) in followed or number(node) is not None:
            return
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BUILTINS and node.func.id not in known_callees:
                return
        used = inlined[0] if inlined else node
        runs = id(node) in in_each_call and id(used) in in_each_call
        unread.append((used, runs, in_each_call.get(id(used))))

    def says_nothing(node: ast.AST) -> None:
        """Note a call such as ``log(x, y)``, which gives nothing that says something of the sizes."""
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if _function_name(node.value.func, aliases) is None:
                followed.add(id(node.value))

    def lower_known(expr: ast.AST) -> Ref | tuple[Any, ...] | None:
        if isinstance(expr, ast.Name):
            return env.get(expr.id)

        if isinstance(expr, ast.Attribute) and expr.attr == "T":
            base = lower_expr(expr.value)
            if base is None:
                return None
            return add_step(Step("transpose", base), dtype_of(base))

        if is_strict and isinstance(expr, ast.Attribute) and expr.attr == "mT":
            base = lower_expr(expr.value)
            return None if base is None else add_step(Step("moveaxis", base, -1, -2), dtype_of(base))

        if (
            is_method
            and known_layers
            and isinstance(expr, ast.Attribute)
            and expr.attr in ("weight", "bias")
            and isinstance(expr.value, ast.Attribute)
            and isinstance(expr.value.value, ast.Name)
            and expr.value.value.id == "self"
        ):
            layer = known_layers.get(expr.value.attr)
            if isinstance(layer, LinearLayer):
                if expr.attr == "weight" and layer.in_features is not None and layer.out_features is not None:
                    return add_step(Step("like", (layer.out_features, layer.in_features)), layer.dtype)
                if expr.attr == "bias" and layer.out_features is not None and layer.bias is not False:
                    return add_step(Step("like", (layer.out_features,)), layer.dtype)
            return None

        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            ref = lower_expr(expr.operand)
            return None if ref is None else computed(ref, dtype_of(ref))

        if isinstance(expr, ast.BinOp):
            left = lower_expr(expr.left)
            right = lower_expr(expr.right)
            if isinstance(expr.op, ast.MatMult):
                if left is not None and right is not None:
                    dt = promote_two(dtype_of(left), dtype_of(right))
                    return add_step(Step("matmul", left, right), dt)
                return None
            if isinstance(
                expr.op,
                (
                    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                    ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor,
                ),
            ):
                if is_mlx and left is None and number(expr.left) not in {*PYTHON_NUMBERS, None} and right is not None:
                    return typed(right, UNKNOWN_DTYPE)  # a NumPy number on the left gives a NumPy array
                return combine(_OPERATORS.get(type(expr.op), "other"), left, right, expr.left, expr.right)

        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], _COMPARISONS):
            # `x is None` and `0 in x` are plain bools.
            other = expr.comparators[0]
            return combine("equal", lower_expr(expr.left), lower_expr(other), expr.left, other)

        if isinstance(expr, ast.Subscript):
            base = lower_expr(expr.value)
            if base is None:
                return None
            sl = expr.slice
            if isinstance(sl, ast.Tuple):
                items = [resolve_index_item(elt) for elt in sl.elts]
                if any(it is _UNRESOLVED for it in items):
                    incomplete_reasons.append(f"line {expr.lineno}: dynamic indexing")
                    return None
                key: Any = tuple(items)
            else:
                item = resolve_index_item(sl)
                if item is _UNRESOLVED:
                    incomplete_reasons.append(f"line {expr.lineno}: dynamic indexing")
                    return None
                key = item
            return add_step(Step("index", base, key), dtype_of(base))

        if isinstance(expr, ast.Call):
            return lower_call(expr)

        return None

    def _origin_input_axes(val: Ref | tuple[Any, ...]) -> tuple[str, ...] | None:
        """Trace ``val`` back through shape-preserving ``like`` steps to an input's axes."""
        seen: set[int] = set()
        cur: Ref | tuple[Any, ...] = val
        while isinstance(cur, Ref):
            if isinstance(cur.to, str):
                return param_axis_names.get(cur.to)
            if cur.to in seen or not (0 <= cur.to < len(steps)):
                return None
            seen.add(cur.to)
            st = steps[cur.to]
            if st.rule == "like" and st.args and isinstance(st.args[0], Ref):
                cur = st.args[0]
            else:
                return None
        return None

    def lower_flatten(
        recv: Ref | tuple[Any, ...],
        pos_args: list[ast.expr],
        keywords: list[ast.keyword],
        dt: str | None,
    ) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        start_node = pos_args[0] if len(pos_args) >= 1 else kw_map.get("start_dim", kw_map.get("start_axis"))
        end_node = pos_args[1] if len(pos_args) >= 2 else kw_map.get("end_dim", kw_map.get("end_axis"))
        start_dim = 0 if start_node is None else _int_literal(start_node)
        end_dim = -1 if end_node is None else _int_literal(end_node)
        if start_dim is None or end_dim is None:
            return None
        if start_dim == 0 and end_dim == -1:
            return add_step(Step("ravel", recv), dt)
        axes = _origin_input_axes(recv)
        if axes is None:
            return None
        rank = len(axes)
        s = start_dim + rank if start_dim < 0 else start_dim
        e = end_dim + rank if end_dim < 0 else end_dim
        if not (0 <= s <= e < rank):
            return None
        target: tuple[int | str, ...] = (*axes[:s], -1, *axes[e + 1 :])
        return add_step(Step("reshape", recv, target), dt)

    def _is_module_call(func: ast.Attribute) -> bool:
        if attr_of_dotted(func, cur_aliases.np) is not None:
            return True
        if attr_of_dotted(func, cur_aliases.jnp) is not None:
            return True
        if attr_of_dotted(func, cur_aliases.mx) is not None or attr_of_dotted(func, cur_aliases.mlx_nn) is not None:
            return True
        if attr_of_dotted(func, cur_aliases.torch) is not None or attr_of_dotted(func, cur_aliases.xp) is not None:
            return True
        if attr_of_dotted(func, cur_aliases.torch_f) is not None:
            return True
        if cur_aliases.jax is not None and (
            is_dotted_attr(func.value, cur_aliases.jax, "nn")
            or is_dotted_attr(func.value, cur_aliases.jax, "random")
        ):
            return True
        return False

    def lower_layer_spec(layer: LayerSpec, arg_ref: Ref | tuple[Any, ...]) -> Ref | tuple[Any, ...] | None:
        if isinstance(layer, SequentialLayer):
            cur: Ref | tuple[Any, ...] = arg_ref
            for child in layer.layers:
                nxt = lower_layer_spec(child, cur)
                if nxt is None:
                    return None
                cur = nxt
            return cur
        if isinstance(layer, SameShapeLayer):
            return add_step(Step("like", arg_ref), dtype_of(arg_ref) or "F32")
        if isinstance(layer, LinearLayer):
            if layer.in_features is None or layer.out_features is None:
                return None
            cur_ref: Ref | tuple[Any, ...] = arg_ref
            seen_steps: set[int] = set()
            while isinstance(cur_ref, Ref) and isinstance(cur_ref.to, int) and cur_ref.to not in seen_steps:
                seen_steps.add(cur_ref.to)
                st = steps[cur_ref.to] if 0 <= cur_ref.to < len(steps) else None
                if st is not None and st.rule in (
                    "like", "reshape", "ravel", "transpose", "swapaxes", "moveaxis", "squeeze", "expand_dims"
                ) and st.args and isinstance(st.args[0], Ref):
                    cur_ref = st.args[0]
                else:
                    break
            if isinstance(cur_ref, Ref) and isinstance(cur_ref.to, str) and param_dtypes.get(cur_ref.to) is None:
                param_dtypes[cur_ref.to] = layer.dtype
                ref_dtypes[cur_ref.to] = layer.dtype
                head = layer.dtype
            else:
                # PyTorch takes an input of the type of the weights only, which `net.double()` changes.
                given = dtype_of(arg_ref)
                head = given if is_torch and given in ("F16", "F32", "F64", "Floating") else layer.dtype
            return add_step(Step("matmul", arg_ref, (layer.in_features, layer.out_features)), head)
        if isinstance(layer, EmbeddingLayer):
            if layer.embedding_dim is None:
                return None
            if (
                isinstance(arg_ref, Ref)
                and isinstance(arg_ref.to, str)
                and param_dtypes.get(arg_ref.to) is None
            ):
                param_dtypes[arg_ref.to] = layer.index_dtype
                ref_dtypes[arg_ref.to] = layer.index_dtype
            expanded = add_step(Step("expand_dims", arg_ref, -1), layer.dtype)
            return add_step(Step("matmul", expanded, (1, layer.embedding_dim)), layer.dtype)
        if isinstance(layer, LayerNormLayer):
            dt = dtype_of(arg_ref) or layer.dtype
            if (
                isinstance(arg_ref, Ref)
                and isinstance(arg_ref.to, str)
                and param_dtypes.get(arg_ref.to) is None
            ):
                param_dtypes[arg_ref.to] = layer.dtype
                ref_dtypes[arg_ref.to] = layer.dtype
            if layer.normalized_shape and len(layer.normalized_shape) == 1:
                d = layer.normalized_shape[0]
                add_step(Step("matmul", arg_ref, (d, d)), dt)
            return add_step(Step("like", arg_ref), dt)
        if isinstance(layer, ChannelNormLayer):
            dt = dtype_of(arg_ref) or layer.dtype
            if (
                isinstance(arg_ref, Ref)
                and isinstance(arg_ref.to, str)
                and param_dtypes.get(arg_ref.to) is None
            ):
                param_dtypes[arg_ref.to] = layer.dtype
                ref_dtypes[arg_ref.to] = layer.dtype
            if layer.num_channels is not None:
                c = layer.num_channels
                swapped = add_step(Step("swapaxes", arg_ref, 1, -1), dt)
                add_step(Step("matmul", swapped, (c, c)), dt)
            return add_step(Step("like", arg_ref), dt)
        if isinstance(layer, ConvSameSpatialLayer):
            if layer.in_channels is None or layer.out_channels is None:
                return None
            dt = dtype_of(arg_ref) or layer.dtype
            if (
                isinstance(arg_ref, Ref)
                and isinstance(arg_ref.to, str)
                and param_dtypes.get(arg_ref.to) is None
            ):
                param_dtypes[arg_ref.to] = layer.dtype
                ref_dtypes[arg_ref.to] = layer.dtype
            if layer.channels_last:
                return add_step(Step("matmul", arg_ref, (layer.in_channels, layer.out_channels)), dt)
            channels = -layer.spatial - 1  # torch takes an image with no batch axis too
            swapped = add_step(Step("swapaxes", arg_ref, channels, -1), dt)
            projected = add_step(Step("matmul", swapped, (layer.in_channels, layer.out_channels)), dt)
            return add_step(Step("swapaxes", projected, channels, -1), dt)
        if isinstance(layer, FlattenLayer):
            if layer.start_dim is None or layer.end_dim is None:
                return None
            s_node: ast.expr = ast.Constant(value=layer.start_dim)
            e_node: ast.expr = ast.Constant(value=layer.end_dim)
            return lower_flatten(arg_ref, [s_node, e_node], [], dtype_of(arg_ref))
        if isinstance(layer, SoftmaxLayer):
            dt = dtype_of(arg_ref) or "F32"
            if layer.dim is not None:
                return add_step(Step("cumulative", arg_ref, axis=layer.dim), dt)
            return add_step(Step("like", arg_ref), dt)
        return None

    def lower_call(call: ast.Call) -> Ref | tuple[Any, ...] | None:
        before = len(steps)
        ref = lower_call_shape(call)
        if not isinstance(call.func, ast.Attribute):
            return ref
        of_module = _is_module_call(call.func)
        if library in ("numpy", "torch") and (of_module or id(call) in on_arrays):
            out = out_argument(call, cur_aliases, method_of=None if of_module else library)
            if out is not None:
                # The call returns `out`, whose shape can be larger than that of the result.
                held = env.get(out.id) if isinstance(out, ast.Name) else None
                if held is None or library == "numpy":
                    return None if held is None else kept(held, dtype_of(held))
                return None if ref is None else typed(ref, dtype_of(held))
        if not isinstance(ref, Ref):
            return ref
        if not of_module and layer_called(call.func) is not None:
            return ref
        name = call.func.attr
        if name in _BOOL_RESULTS:
            return ref
        node = dtype_argument(call, cur_aliases, method_of=None if of_module else library)
        head = dtype_of(ref) if node is None else head_of(node)
        if name in _REAL_RESULTS:
            head = _REAL_PART.get(head or "", head)
        if node is None and head == dtype_of(ref):
            return ref
        if isinstance(ref.to, int) and ref.to >= before:
            step_dtypes[ref.to] = head
            return ref
        return kept(ref, head)

    def head_of(node: ast.expr) -> str | None:
        """The head for ``node``: an element type, ``y.dtype`` or a tensor. None when `--default-dtype` decides."""
        if is_torch and isinstance(node, ast.Name) and isinstance(env.get(node.id), Ref):
            return dtype_of(env[node.id])
        if isinstance(node, ast.Attribute) and node.attr == "dtype" and isinstance(node.value, ast.Name):
            owner = env.get(node.value.id)
            return dtype_of(owner) if isinstance(owner, Ref) else UNKNOWN_DTYPE
        return stated_head(node, cur_aliases, None, jax=is_jax) or UNKNOWN_DTYPE

    def layer_called(func: ast.Attribute) -> str | None:
        """The layer that ``self.<layer>(x)`` or ``self.<layer>.forward(x)`` calls."""
        if not (is_method and known_layers):
            return None
        if isinstance(func.value, ast.Name) and func.value.id == "self":
            return func.attr if func.attr in known_layers else None
        if (
            func.attr == "forward"
            and isinstance(func.value, ast.Attribute)
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "self"
        ):
            return func.value.attr if func.value.attr in known_layers else None
        return None

    def lower_call_shape(call: ast.Call) -> Ref | tuple[Any, ...] | None:
        # 0. Stateful `self.<layer>(x)` / `self.<layer>.forward(x)` calls (#559, #561, #562).
        if isinstance(call.func, ast.Attribute):
            layer_attr = layer_called(call.func)
            if layer_attr is not None:
                arg_node = call.args[0] if call.args else _kwarg(call, "input")
                if arg_node is None:
                    return None
                arg_ref = lower_expr(arg_node)
                if arg_ref is None:
                    return None
                return lower_layer_spec(known_layers[layer_attr], arg_ref)

        # `np.sum(x, **options)` can have `keepdims=True` or `out=buf`: only the operands are read.
        if isinstance(call.func, ast.Attribute) and hides_arguments(call) and call.func.attr not in ("reshape", "view"):
            for operand in ([] if _is_module_call(call.func) else [call.func.value]) + call.args:
                lower_expr(operand)
            return None

        # 1. Method calls on a tracked array/tensor: `a.reshape(...)`, `a.view(...)`, `a.sum(dim=1)`, ...
        if isinstance(call.func, ast.Attribute) and not _is_module_call(call.func):
            receiver = call.func.value
            recv = lower_expr(receiver)
            if recv is None:
                return None
            m = call.func.attr
            on_arrays.add(id(call))
            dt = dtype_of(recv)
            if m in TORCH_CAST_METHODS and is_torch:
                return add_step(Step("like", recv), TORCH_CAST_METHODS[m])
            if m in _SHAPE_PRESERVING_METHODS or (is_torch and m in TORCH_SHAPE_PRESERVING_METHODS):
                if is_torch and m in ("to", "type", "type_as"):
                    dt = torch_cast_head(call, cur_aliases, head_of, dt)
                elif m in ("clip", "clamp"):
                    return lower_clip(recv, call.args, call.keywords)
                elif m in _BOOL_RESULTS:
                    dt = "Bool"
                elif m not in _SHAPE_PRESERVING_METHODS and m not in _SAME_TYPE_METHODS:
                    dt = elementwise(m, dt, library)
                return kept(recv, dt) if m in ("copy", "astype") else add_step(Step("like", recv), dt)
            if is_torch:
                named = with_positional(call, m)
                if named is None:
                    return None
                call = named
            if m == "reshape" or (m == "view" and is_torch):
                shape = resolve_shape_arg(list(call.args))
                if shape is None:
                    incomplete_reasons.append(f"line {call.lineno}: dynamic {m} target")
                    return None
                return add_step(Step("reshape", recv, shape), dt)
            if m == "ravel":
                return add_step(Step("ravel", recv), dt)
            if m == "flatten":
                return lower_flatten(recv, list(call.args), list(call.keywords), dt)
            if m == "permute":
                axes = _parse_int_or_tuple(call.args[0]) if len(call.args) == 1 else tuple(
                    v for a in call.args if (v := _int_literal(a)) is not None
                )
                if isinstance(axes, tuple) and (len(call.args) == 1 or len(axes) == len(call.args)):
                    return add_step(Step("transpose", recv, axes), dt)
                return None
            if m == "transpose":
                if is_torch and len(call.args) == 2:
                    a1, a2 = _int_literal(call.args[0]), _int_literal(call.args[1])
                    if a1 is not None and a2 is not None:
                        return add_step(Step("swapaxes", recv, a1, a2), dt)
                    return None
                if not call.args:
                    return add_step(Step("transpose", recv), dt)
                axes = _parse_int_or_tuple(call.args[0]) if len(call.args) == 1 else tuple(
                    v for a in call.args if (v := _int_literal(a)) is not None
                )
                if isinstance(axes, tuple) and (len(call.args) == 1 or len(axes) == len(call.args)):
                    return add_step(Step("transpose", recv, axes), dt)
                return None
            if m in ("swapaxes", "swapdims") and len(call.args) == 2:
                a1, a2 = _int_literal(call.args[0]), _int_literal(call.args[1])
                if a1 is not None and a2 is not None:
                    return add_step(Step("swapaxes", recv, a1, a2), dt)
            if m in ("moveaxis", "movedim") and len(call.args) == 2:
                src = _parse_int_or_tuple(call.args[0])
                dst = _parse_int_or_tuple(call.args[1])
                if src is not None and dst is not None:
                    return add_step(Step("moveaxis", recv, src, dst), dt)
            if m == "unsqueeze" and call.args:
                ax = _int_literal(call.args[0])
                if ax is not None:
                    return add_step(Step("expand_dims", recv, ax), dt)
            if m == "squeeze":
                ax_node = call.args[0] if call.args else (_kwarg(call, "axis") or _kwarg(call, "dim"))
                ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
                if ax_node is not None and ax is None:
                    return None
                return add_step(Step("squeeze", recv, ax), dt)
            if m == "expand" and is_torch and call.args:
                shape = resolve_shape_arg(list(call.args))
                if shape is not None and -1 not in shape:
                    return repeat_to(recv, shape, dt)
                return None
            if is_torch and m in TORCH_SHAPE_OF_OTHER:
                sizes = sizes_of_ref(lower_expr(argument(call, 0, "other") or ast.Constant(None)))
                if sizes is None:
                    return None
                return repeat_to(recv, tuple(sizes), dt) if m == "expand_as" else (
                    add_step(Step("reshape", recv, tuple(sizes)), dt)
                )
            if is_torch and m == "masked_fill":
                mask = lower_expr(argument(call, 0, "mask") or ast.Constant(None))
                return None if mask is None else add_step(Step("broadcast", recv, mask), dt)
            if is_torch and m == "where" and len(call.args) == 2:
                c, other = lower_expr(call.args[0]), lower_expr(call.args[1])
                if c is not None and other is not None:
                    return add_step(Step("where", c, recv, other), promote_two(*joined(recv, other)))
                return None
            if is_torch and m in TORCH_BINARY_BROADCAST_FUNCS and call.args:
                name = "floor_divide" if rounds(call) else m
                return combine(name, recv, lower_expr(call.args[0]), receiver, call.args[0])
            if m == "repeat" and call.args:
                if is_torch:
                    reps = resolve_shape_arg(list(call.args))
                    if reps is not None and all(isinstance(r, int) and r >= 0 for r in reps):
                        return add_step(Step("tile", recv, reps), dt)
                    return None
                rep_n = _int_literal(call.args[0])
                ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
                ax = None if ax_node is None else _int_literal(ax_node)
                if rep_n is not None and (ax_node is None or ax is not None) and not states_total(call):
                    return add_step(Step("repeat", recv, rep_n, axis=ax), dt)
                return None
            if m == "repeat_interleave" and is_torch and call.args:
                rep_n = _int_literal(call.args[0])
                ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "dim")
                ax = None if ax_node is None else _int_literal(ax_node)
                if rep_n is not None and (ax_node is None or ax is not None):
                    return add_step(Step("repeat", recv, rep_n, axis=ax), dt)
                return None
            if is_torch and torch_gives_pair(m, call):
                return None
            if m in _REDUCTION_NAMES or (is_torch and m in TORCH_REDUCTION_NAMES):
                return lower_reduction(m, recv, call.args, call.keywords, dt)
            if m in ("argmax", "argmin"):
                return lower_arg_reduce(recv, call.args, call.keywords)
            if m in ("cumsum", "cumprod"):
                ax_node = call.args[0] if call.args else (_kwarg(call, "axis") or _kwarg(call, "dim"))
                ax = None if ax_node is None else _int_literal(ax_node)
                if ax_node is not None and ax is None:
                    return None
                return add_step(Step("cumulative", recv, axis=ax), reduced(m, dt, library, x64=x64()))
            if m in ("dot", "matmul", "mm", "bmm") and call.args:
                other = lower_expr(call.args[0])
                if other is not None:
                    return lower_product(m, recv, other)
            return None

        if _is_einsum(call.func, cur_aliases) and len(call.args) > 1:
            return lower_einsum(call)

        # 2a''. `nn.relu(x)` and the other `mlx.nn` activation functions
        if isinstance(call.func, ast.Attribute) and cur_aliases.mlx_nn is not None and call.args:
            if attr_of_dotted(call.func, cur_aliases.mlx_nn) in MLX_NN_SHAPE_PRESERVING:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                return add_step(Step("like", arg), elementwise(call.func.attr, dtype_of(arg) or "F32", library))
        # 2a'. `mx.sigmoid(x)` and the other MLX functions NumPy has no counterpart for
        if isinstance(call.func, ast.Attribute) and cur_aliases.mx is not None:
            m_name = attr_of_dotted(call.func, cur_aliases.mx)
            if m_name in MLX_SHAPE_PRESERVING and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                return add_step(Step("like", arg), elementwise(call.func.attr, dtype_of(arg), library))
            if attr_of_dotted(call.func.value, cur_aliases.mx) == "random":
                shape_node = _kwarg(call, "shape")
                position = {"normal": 0, "uniform": 2, "truncated_normal": 2, "gumbel": 0, "laplace": 0}.get(
                    call.func.attr
                )
                if shape_node is None and position is not None and len(call.args) > position:
                    shape_node = call.args[position]
                shape = None if shape_node is None else resolve_shape_arg([shape_node])
                if shape is None or position is None:
                    return None
                return add_step(Step("like", shape), "F32")

        # 2a. `jax.nn.<op>(x, ...)` & `jax.random.<dist>(key, shape, ...)`
        if isinstance(call.func, ast.Attribute) and cur_aliases.jax is not None:
            if is_dotted_attr(call.func.value, cur_aliases.jax, "nn"):
                if call.func.attr in JAX_NN_SHAPE_PRESERVING and call.args:
                    arg = lower_expr(call.args[0])
                    if arg is not None:
                        head = elementwise(call.func.attr, dtype_of(arg), library, x64=x64())
                        return add_step(Step("like", arg), head)
                return None
            if is_dotted_attr(call.func.value, cur_aliases.jax, "random"):
                if (given := random_shape(call)) is not None:
                    shape = resolve_shape_arg([given])
                    if shape is not None:
                        default_dt = (
                            "Bool" if call.func.attr == "bernoulli" else ("F64" if x64() else "F32")
                        )
                        return add_step(Step("like", shape), default_dt)
                return None

        # 2b. `torch.<func>(...)` and `F.<func>(...)`
        torch_fn = attr_of_dotted(call.func, cur_aliases.torch) or attr_of_dotted(call.func, cur_aliases.torch_f)
        if torch_fn is not None:
            if torch_fn in TORCH_SHAPE_PRESERVING_FUNCS and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                if torch_fn in ("clip", "clamp"):
                    return lower_clip(arg, call.args[1:], call.keywords)
                head = elementwise(torch_fn, dtype_of(arg), library)
                return add_step(Step("like", arg), "Bool" if torch_fn in _BOOL_RESULTS else head)
            if torch_fn in TORCH_BINARY_BROADCAST_FUNCS and len(call.args) >= 2:
                a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
                return combine("floor_divide" if rounds(call) else torch_fn, a, b, call.args[0], call.args[1])
            if torch_fn == "masked_fill" and call.args:
                a, mask = lower_expr(call.args[0]), lower_expr(argument(call, 1, "mask") or ast.Constant(None))
                if a is None or mask is None:
                    return None
                return add_step(Step("broadcast", a, mask), dtype_of(a))
            if torch_fn == "where" and len(call.args) == 3:
                c, a, b = lower_expr(call.args[0]), lower_expr(call.args[1]), lower_expr(call.args[2])
                if c is not None and a is not None and b is not None:
                    return add_step(Step("where", c, a, b), promote_two(*joined(a, b)))
                return None
            if torch_fn in ("matmul", "mm", "bmm", "dot", "inner", "outer") and len(call.args) >= 2:
                a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
                if a is not None and b is not None:
                    return lower_product(torch_fn, a, b)
                return None
            if (
                torch_fn in ("cat", "concat", "concatenate", "stack", "vstack", "hstack", "dstack", "column_stack")
                and call.args
            ):
                seq = call.args[0]
                if not isinstance(seq, (ast.List, ast.Tuple)) or not seq.elts:
                    return None
                items: list[Ref | tuple[Any, ...]] = []
                dts: list[str | None] = []
                for elt in seq.elts:
                    r = lower_expr(elt)
                    if r is None:
                        return None
                    items.append(r)
                    dts.append(dtype_of(r))
                out_dt = promote_all(dts)
                if torch_fn in ("cat", "concat", "concatenate", "stack"):
                    ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
                    ax = 0 if ax_node is None else _int_literal(ax_node)
                    if ax is None:
                        return None
                    op_name = "stack" if torch_fn == "stack" else "concatenate"
                    return add_step(Step(op_name, items, axis=ax), out_dt)
                return add_step(Step(torch_fn, items), out_dt)
            if torch_fn == "reshape" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                shape = resolve_shape_arg(list(call.args[1:]))
                if arg is not None and shape is not None:
                    return add_step(Step("reshape", arg, shape), dtype_of(arg))
                return None
            if torch_fn == "ravel" and call.args:
                arg = lower_expr(call.args[0])
                if arg is not None:
                    return add_step(Step("ravel", arg), dtype_of(arg))
                return None
            if torch_fn == "flatten" and call.args:
                arg = lower_expr(call.args[0])
                if arg is not None:
                    return lower_flatten(arg, list(call.args[1:]), list(call.keywords), dtype_of(arg))
                return None
            if torch_fn == "transpose" and len(call.args) >= 3:
                arg = lower_expr(call.args[0])
                a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
                if arg is not None and a1 is not None and a2 is not None:
                    return add_step(Step("swapaxes", arg, a1, a2), dtype_of(arg))
                return None
            if torch_fn == "permute" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                axes = _parse_int_or_tuple(call.args[1])
                if arg is not None and isinstance(axes, tuple):
                    return add_step(Step("transpose", arg, axes), dtype_of(arg))
                return None
            if torch_fn in ("swapaxes", "swapdims") and len(call.args) >= 3:
                arg = lower_expr(call.args[0])
                a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
                if arg is not None and a1 is not None and a2 is not None:
                    return add_step(Step("swapaxes", arg, a1, a2), dtype_of(arg))
                return None
            if torch_fn in ("moveaxis", "movedim") and len(call.args) >= 3:
                arg = lower_expr(call.args[0])
                src = _parse_int_or_tuple(call.args[1])
                dst = _parse_int_or_tuple(call.args[2])
                if arg is not None and src is not None and dst is not None:
                    return add_step(Step("moveaxis", arg, src, dst), dtype_of(arg))
                return None
            if torch_fn == "squeeze" and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
                ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
                if ax_node is not None and ax is None:
                    return None
                return add_step(Step("squeeze", arg, ax), dtype_of(arg))
            if torch_fn == "unsqueeze" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                ax = _int_literal(call.args[1])
                if arg is not None and ax is not None:
                    return add_step(Step("expand_dims", arg, ax), dtype_of(arg))
                return None
            if torch_fn == "tile" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                reps = _parse_int_or_tuple(call.args[1])
                if arg is not None and reps is not None:
                    return add_step(Step("tile", arg, reps), dtype_of(arg))
                return None
            if torch_fn == "repeat_interleave" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                rep_n = _int_literal(call.args[1])
                ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "dim")
                ax = None if ax_node is None else _int_literal(ax_node)
                if arg is not None and rep_n is not None and (ax_node is None or ax is not None):
                    return add_step(Step("repeat", arg, rep_n, axis=ax), dtype_of(arg))
                return None
            if torch_fn == "broadcast_to" and len(call.args) >= 2:
                arg = lower_expr(call.args[0])
                shape = resolve_shape_arg([call.args[1]])
                if arg is not None and shape is not None:
                    return repeat_to(arg, shape, dtype_of(arg))
                return None
            if torch_fn == "diff" and call.args:
                arg = lower_expr(call.args[0])
                if arg is None or adds_ends(call):
                    return None
                n_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "n")
                ax_node = call.args[2] if len(call.args) >= 3 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
                n = 1 if n_node is None else _int_literal(n_node)
                ax = -1 if ax_node is None else _int_literal(ax_node)
                if n is None or ax is None:
                    return None
                return add_step(Step("diff", arg, n=n, axis=ax), dtype_of(arg))
            if torch_fn in TORCH_REDUCTION_NAMES and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                return lower_reduction(torch_fn, arg, call.args[1:], call.keywords, dtype_of(arg))
            if torch_fn in ("argmax", "argmin") and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                return lower_arg_reduce(arg, call.args[1:], call.keywords)
            if torch_fn in ("cumsum", "cumprod") and call.args:
                arg = lower_expr(call.args[0])
                if arg is None:
                    return None
                ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
                ax = None if ax_node is None else _int_literal(ax_node)
                if ax_node is not None and ax is None:
                    return None
                return add_step(Step("cumulative", arg, axis=ax), reduced(torch_fn, dtype_of(arg), library))
            if torch_fn in ("zeros", "ones", "empty", "randn", "rand") and call.args:
                shape = resolve_shape_arg(list(call.args))
                if shape is not None:
                    return add_step(Step("like", shape), "F32")
                return None
            if torch_fn == "arange" and len(call.args) == 1 and {kw.arg for kw in call.keywords} <= _ARRAY_OPTIONS:
                shape = resolve_shape_arg([ast.Tuple([call.args[0]], ast.Load())])
                if shape is not None and not (isinstance(shape[0], int) and shape[0] < 0):
                    return add_step(Step("like", shape), "I64" if _kwarg(call, "dtype") is None else UNKNOWN_DTYPE)
                return None
            if (
                torch_fn in ("zeros_like", "ones_like", "empty_like", "full_like", "randn_like", "rand_like")
                and call.args
            ):
                arg = lower_expr(call.args[0])
                if arg is not None:
                    return add_step(Step("like", arg), dtype_of(arg))
                return None
            return None

        # 2c. `np.<func>(...)` or `jnp.<func>(...)` calls
        is_jnp_call = False
        fn_name = attr_of_dotted(call.func, cur_aliases.np)
        if fn_name is None:
            fn_name = attr_of_dotted(call.func, cur_aliases.jnp)
            is_jnp_call = fn_name is not None
        is_mx_call = False
        if fn_name is None:
            fn_name = attr_of_dotted(call.func, cur_aliases.mx)
            is_mx_call = fn_name is not None
            if fn_name in ("max", "min"):
                fn_name = "a" + fn_name
        is_xp_call = False
        if fn_name is None:
            fn_name = array_api_function(call.func, cur_aliases)
            is_xp_call = fn_name is not None
        # `np.sqrt(x)` of a JAX array or a tensor follows the rules of NumPy.
        by_numpy = not (is_jnp_call or is_mx_call or is_xp_call) and library in ("jax", "torch", "mlx")
        rules = "numpy" if by_numpy else library
        if is_xp_call and fn_name in ("astype", "matrix_transpose") and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            if fn_name == "matrix_transpose":
                return add_step(Step("moveaxis", arg, -1, -2), dtype_of(arg))
            return add_step(Step("like", arg), dtype_of(arg))
        if fn_name is None:
            # 3. Same-repo user function calls: inline straight-line body into the Chain!
            if (
                isinstance(call.func, ast.Name)
                and call.func.id in known_callees
                and call.func.id not in numbers.local
                and call.func.id not in inline_stack
                and len(inline_stack) < MAX_INLINE_DEPTH
            ):
                return inline_callee_call(call.func.id, call)
            return None

        if fn_name in _SHAPE_PRESERVING_NP_FUNCS and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            if fn_name == "clip":
                return lower_clip(arg, call.args[1:], call.keywords, rules)
            head = elementwise(fn_name, dtype_of(arg), rules, x64=x64())
            rule = sort_rule(call) if fn_name == "sort" else "like"
            if rule is None:
                return None
            return add_step(Step(rule, arg), "Bool" if fn_name in _BOOL_RESULTS else head)

        if fn_name in _BINARY_BROADCAST_NP_FUNCS and len(call.args) >= 2:
            a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
            return combine(fn_name, a, b, call.args[0], call.args[1], rules)

        if fn_name == "where" and len(call.args) == 3:
            c, a, b = lower_expr(call.args[0]), lower_expr(call.args[1]), lower_expr(call.args[2])
            if c is not None and a is not None and b is not None:
                return add_step(Step("where", c, a, b), promote_two(dtype_of(a), dtype_of(b)))
            array, other = (a, call.args[2]) if a is not None else (b, call.args[1])
            kind = number(other)
            if c is None or array is None or kind is None:
                return None
            head = with_number(dtype_of(array), kind, library, x64=x64())
            return add_step(Step("broadcast", c, array), head)

        if fn_name in ("matmul", "dot", "inner", "outer") and len(call.args) >= 2:
            a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
            if a is not None and b is not None:
                return add_step(Step(fn_name, a, b), promote_two(dtype_of(a), dtype_of(b)))
            return None

        if fn_name == "vecdot" and len(call.args) >= 2:
            a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
            ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
            ax = -1 if ax_node is None else _int_literal(ax_node)
            if a is not None and b is not None and ax is not None:
                head = product("vecdot", dtype_of(a), dtype_of(b), rules, x64=x64())
                return add_step(Step("vecdot", a, b, axis=ax), head)
            return None

        if fn_name == "tensordot" and len(call.args) >= 2:
            a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
            axes_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axes")
            axes: Any = 2 if axes_node is None else _parse_int_or_tuple(axes_node)
            if a is not None and b is not None and axes is not None:
                return add_step(Step("tensordot", a, b, axes=axes), promote_two(dtype_of(a), dtype_of(b)))
            return None

        if fn_name in _REDUCTION_NAMES and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            return lower_reduction(fn_name, arg, call.args[1:], call.keywords, dtype_of(arg), rules)

        if fn_name in ("argmax", "argmin") and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            ref = lower_arg_reduce(arg, call.args[1:], call.keywords)
            return typed(ref, "Intp") if by_numpy and ref is not None else ref

        if fn_name in ("cumsum", "cumprod") and call.args:
            arg = lower_expr(call.args[0])
            if arg is None or adds_initial(call):
                return None
            ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
            ax = None if ax_node is None else _int_literal(ax_node)
            if ax_node is not None and ax is None:
                return None
            return add_step(Step("cumulative", arg, axis=ax), reduced(fn_name, dtype_of(arg), rules, x64=x64()))

        if fn_name == "reshape" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            shape = resolve_shape_arg(list(call.args[1:]))
            if arg is not None and shape is not None:
                return add_step(Step("reshape", arg, shape), dtype_of(arg))
            return None

        if fn_name == "ravel" and call.args:
            arg = lower_expr(call.args[0])
            if arg is not None:
                return add_step(Step("ravel", arg), dtype_of(arg))
            return None

        if fn_name == "transpose" and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axes")
            if ax_node is None:
                return add_step(Step("transpose", arg), dtype_of(arg))
            axes = _parse_int_or_tuple(ax_node)
            if isinstance(axes, tuple):
                return add_step(Step("transpose", arg, axes), dtype_of(arg))
            return None

        if fn_name == "swapaxes" and len(call.args) >= 3:
            arg = lower_expr(call.args[0])
            a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
            if arg is not None and a1 is not None and a2 is not None:
                return add_step(Step("swapaxes", arg, a1, a2), dtype_of(arg))
            return None

        if fn_name == "moveaxis" and len(call.args) >= 3:
            arg = lower_expr(call.args[0])
            src = _parse_int_or_tuple(call.args[1])
            dst = _parse_int_or_tuple(call.args[2])
            if arg is not None and src is not None and dst is not None:
                return add_step(Step("moveaxis", arg, src, dst), dtype_of(arg))
            return None

        if fn_name == "squeeze" and call.args:
            arg = lower_expr(call.args[0])
            if arg is None:
                return None
            ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
            ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
            if ax_node is not None and ax is None:
                return None
            return add_step(Step("squeeze", arg, ax), dtype_of(arg))

        if fn_name == "expand_dims" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            ax = _parse_int_or_tuple(call.args[1])
            if arg is not None and ax is not None:
                return add_step(Step("expand_dims", arg, ax), dtype_of(arg))
            return None

        if fn_name in ("concatenate", "concat", "stack", "vstack", "hstack", "dstack", "column_stack") and call.args:
            seq = call.args[0]
            if not isinstance(seq, (ast.List, ast.Tuple)) or not seq.elts:
                return None
            items = []
            dts = []
            for elt in seq.elts:
                r = lower_expr(elt)
                if r is None:
                    return None
                items.append(r)
                dts.append(dtype_of(r))
            out_dt = promote_all(dts)
            if fn_name in ("concatenate", "concat", "stack"):
                ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
                ax = 0 if ax_node is None else _int_literal(ax_node)
                if ax is None:
                    return None
                op_name = "stack" if fn_name == "stack" else "concatenate"
                return add_step(Step(op_name, items, axis=ax), out_dt)
            return add_step(Step(fn_name, items), out_dt)

        if fn_name == "diff" and call.args:
            arg = lower_expr(call.args[0])
            if arg is None or adds_ends(call):
                return None
            n_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "n")
            ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
            n = 1 if n_node is None else _int_literal(n_node)
            ax = -1 if ax_node is None else _int_literal(ax_node)
            if n is None or ax is None:
                return None
            return add_step(Step("diff", arg, n=n, axis=ax), dtype_of(arg))

        if fn_name == "pad" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            pw = _parse_pad_width(call.args[1])
            if arg is not None and pw is not None:
                return add_step(Step("pad", arg, pw), dtype_of(arg))
            return None

        if fn_name == "tile" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            reps = _parse_int_or_tuple(call.args[1])
            if arg is not None and reps is not None:
                return add_step(Step("tile", arg, reps), dtype_of(arg))
            return None

        if fn_name == "repeat" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            rep_n = _int_literal(call.args[1])
            ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
            ax = None if ax_node is None else _int_literal(ax_node)
            if states_total(call):
                return None
            if arg is not None and rep_n is not None and (ax_node is None or ax is not None):
                return add_step(Step("repeat", arg, rep_n, axis=ax), dtype_of(arg))
            return None

        if fn_name == "broadcast_to" and len(call.args) >= 2:
            arg = lower_expr(call.args[0])
            shape = resolve_shape_arg([call.args[1]])
            if arg is not None and shape is not None:
                return repeat_to(arg, shape, dtype_of(arg))
            return None

        if fn_name in _SHAPE_CONSTRUCTORS and call.args:
            shape = resolve_shape_arg([call.args[0]])
            if shape is not None:
                default_dt: str | None = ("F64" if x64() else "F32") if is_jnp_call else "F64"
                if is_mx_call:
                    default_dt = "F32"
                if is_xp_call:
                    default_dt = None  # float64 on NumPy, float32 on torch
                if fn_name == "full":
                    fill = call.args[1] if len(call.args) > 1 else _kwarg(call, "fill_value") or _kwarg(call, "vals")
                    held = None if fill is None else lower_expr(fill)
                    if held is not None:
                        default_dt = dtype_of(held)
                    elif not (is_xp_call and number(fill) == "float"):
                        default_dt = filled(number(fill), rules, x64=x64())
                return add_step(Step("like", shape), default_dt)
            return None

        return None

    def inline_callee_call(callee_name: str, call: ast.Call) -> Ref | tuple[Any, ...] | None:
        """Inline a straight-line same-repo callee into the caller's Chain."""
        nonlocal env, dim_env, cur_aliases, numbers, shared
        callee_fn, callee_aliases = known_callees[callee_name]
        if not returns_to_caller(callee_fn):
            return None
        pos_params = [a.arg for a in (*callee_fn.args.posonlyargs, *callee_fn.args.args)]
        bound_env: dict[str, Ref | tuple[Any, ...]] = {}
        bound_dims: dict[str, Any] = {}
        inside = function_aliases(callee_fn, callee_aliases)
        callee_numbers = Numbers(callee_fn, inside)
        for name, default in default_values(callee_fn):
            callee_numbers.bind(name, callee_numbers.kind(default, (), ()))
        given: list[tuple[str, ast.expr]] = []
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred) or i >= len(pos_params):
                return None
            given.append((pos_params[i], arg))
        for kw in call.keywords:
            if kw.arg is None:
                return None
            given.append((kw.arg, kw.value))
        for name, arg in given:
            val = lower_expr(arg)
            if val is not None:
                bound_env[name] = val
            elif (dv := resolve_dim_expr(arg)) is not None:
                bound_dims[name] = dv
            callee_numbers.bind(name, number(arg))
        if not bound_env:
            return None

        saved_env, saved_dims, saved_aliases, saved_names = env, dim_env, cur_aliases, (numbers, shared)
        saved_len = len(steps)
        saved_number_steps = set(number_steps)
        saved_same_kind = set(same_kind)
        saved_repeated = set(repeated)
        numbers, shared = callee_numbers, set()
        env = bound_env
        dim_env = bound_dims
        cur_aliases = inside
        inline_stack.append(callee_name)
        inlined.append(call)
        in_each_call.update(dict.fromkeys(running(callee_fn.body)))
        inlined_returns: list[Ref | tuple[Any, ...] | None] = []
        try:
            for cstmt in callee_fn.body:
                if (
                    isinstance(cstmt, ast.Expr)
                    and isinstance(cstmt.value, ast.Constant)
                    and isinstance(cstmt.value.value, str)
                ):
                    continue
                lose(walrus_names(cstmt))
                if isinstance(cstmt, ast.Assign):
                    assign(cstmt.targets, cstmt.value)
                elif isinstance(cstmt, ast.AnnAssign) and cstmt.value is not None:
                    assign([cstmt.target], cstmt.value)
                elif isinstance(cstmt, ast.Expr):
                    lower_expr(cstmt.value)
                elif isinstance(cstmt, ast.Return):
                    inlined_returns.append(None if cstmt.value is None else lower_expr(cstmt.value))
                elif isinstance(cstmt, ast.Assert):
                    continue
                else:
                    return None
        except _LimitExceeded as exc:
            del steps[saved_len:]
            del step_dtypes[saved_len:]
            number_steps.clear()
            number_steps.update(saved_number_steps)
            same_kind.clear()
            same_kind.update(saved_same_kind)
            repeated.clear()
            repeated.update(saved_repeated)
            _record_limit(incomplete_reasons, str(exc))
            return None
        finally:
            inline_stack.pop()
            inlined.pop()
            env, dim_env, cur_aliases, (numbers, shared) = saved_env, saved_dims, saved_aliases, saved_names
        followed.add(id(call))
        return inlined_returns[0] if len(inlined_returns) == 1 else None

    def lower_einsum(call: ast.Call) -> Ref | None:
        """``einsum("ij,jk->ik", a, b)``: the operands with an axis for each label are broadcast and summed."""
        found = [lower_expr(operand) for operand in call.args[1:]]
        parsed = _einsum_labels(call)
        if parsed is None:
            return None
        terms, result = parsed
        labels = result + "".join(dict.fromkeys(label for term in terms for label in term if label not in result))
        operands: list[Any] = []
        for term, ref in zip(terms, found):
            sizes = sizes_of_ref(ref)
            if sizes is not None and len(sizes) == len(term):
                own: dict[str, Any] = {}
                for label, size in zip(term, sizes):
                    if own.setdefault(label, size) != size:  # `ii->i`, where a size of 1 is not repeated
                        add_step(Step("concatenate", [(own[label], 1), (size, 1)], axis=1))
                operands.append(tuple(own.get(label, 1) for label in labels))
            elif ref is not None and axes_counts(ref) == {len(term)} == {len(set(term))}:
                turned = add_step(Step("transpose", ref, tuple(term.index(label) for label in labels if label in term)))
                key = tuple(slice(None) if label in term else None for label in labels)
                operands.append(add_step(Step("index", turned, key)))
        if operands:
            out = add_step(Step("broadcast", *operands))
        if len(operands) < len(terms):
            return None
        followed.add(id(call))
        summed = tuple(range(len(result), len(labels)))
        out = add_step(Step("reduce_shape", "sum", out, axis=summed), promote_all([dtype_of(ref) for ref in found]))
        if not result and library == "numpy" and isinstance(out.to, int):
            number_steps.add(out.to)
        return out

    def lower_clip(
        array: Ref | tuple[Any, ...], pos_args: list[ast.expr], keywords: list[ast.keyword], library: str = library
    ) -> Ref | tuple[Any, ...] | None:
        """``clip`` between numbers or arrays. A bound that is an array can give the result more axes."""
        given = {kw.arg: kw.value for kw in keywords}
        low = pos_args[0] if pos_args else given.get("a_min") or given.get("min")
        high = pos_args[1] if len(pos_args) > 1 else given.get("a_max") or given.get("max")
        head = dtype_of(array)
        bounds: list[Any] = []
        for node in (low, high):
            if node is None or (isinstance(node, ast.Constant) and node.value is None):
                bounds.append(())
                continue
            bound = lower_expr(node)
            if bound is not None:
                bounds.append(bound)
                here, there = joined(typed(array, head), bound)
                head = promote_two(here, there)
                continue
            kind = number(node)
            if kind is None:
                return None
            bounds.append(())
            head = with_number(head, kind, library, x64=x64())
        if bounds == [(), ()]:
            return add_step(Step("like", array), head)
        return add_step(Step("clip", array, *bounds), head)

    def lower_reduction(
        name: str,
        operand: Ref | tuple[Any, ...],
        pos_args: list[ast.expr],
        keywords: list[ast.keyword],
        dt: str | None,
        library: str = library,
    ) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        op_name, pos_args, q = reduction_arguments(name, pos_args, keywords, library)
        if (q is not None and number(q) is None) or "returned" in kw_map:
            return None  # an array of `q` gives one more axis, `returned` a pair
        ax_node = pos_args[0] if pos_args else (kw_map.get("axis") or kw_map.get("dim"))
        kd_node = keepdims_argument(name, pos_args, kw_map, library)
        ax: int | tuple[int, ...] | None
        if ax_node is None or (isinstance(ax_node, ast.Constant) and ax_node.value is None):
            ax = None
        else:
            ax = _parse_int_or_tuple(ax_node)
            if ax is None:
                return None
        kd = False if kd_node is None else _bool_literal(kd_node)
        if kd is None:
            return None
        out_dt = reduced(name, dt, library, x64=x64())
        if q is not None and (kind := number(q)) not in ("bool", "int", "float", "number", None):
            out_dt = with_number(out_dt, kind, library) if library == "numpy" else UNKNOWN_DTYPE
        weights = average_weights(pos_args, keywords) if name == "average" else None
        if weights is not None:
            held = lower_expr(weights)
            out_dt = UNKNOWN_DTYPE if held is None else promote(out_dt, dtype_of(held), library, x64=x64())
        if is_strict and out_dt == UNKNOWN_DTYPE:
            return None  # the standard has no mean of an integer array
        ref = add_step(Step("reduce_shape", op_name, operand, axis=ax, keepdims=kd), out_dt)
        if ax is None and not kd and library == "numpy" and isinstance(ref.to, int):
            number_steps.add(ref.to)
        return ref

    def lower_arg_reduce(
        operand: Ref | tuple[Any, ...],
        pos_args: list[ast.expr],
        keywords: list[ast.keyword],
    ) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        ax_node = pos_args[0] if pos_args else (kw_map.get("axis") or kw_map.get("dim"))
        kd_node = keepdims_argument("argmax", pos_args, kw_map, library)
        ax: int | None
        if ax_node is None or (isinstance(ax_node, ast.Constant) and ax_node.value is None):
            ax = None
        else:
            ax = _int_literal(ax_node)
            if ax is None:
                return None
        kd = False if kd_node is None else _bool_literal(kd_node)
        if kd is None:
            return None
        if is_torch:
            idx_dt = "I64"
        elif is_mlx:
            idx_dt = "U32"
        elif is_jax:
            idx_dt = "I64" if x64() else "I32"
        elif is_strict:
            idx_dt = "Integer"  # the library's default integer
        else:
            idx_dt = "Intp"
        step = Step("arg_reduce", operand, axis=ax, keepdims=kd)
        ref = add_step(step, idx_dt)
        if ax is None and not kd and library == "numpy" and isinstance(ref.to, int):
            number_steps.add(ref.to)
        return ref

    # Walk straight-line top-level statements of the function body.
    try:
        for stmt in fn.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue  # docstring
            shared |= nonlocal_names(stmt)
            lose(walrus_names(stmt))
            if isinstance(stmt, (ast.Assign, ast.AugAssign)):
                for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                    for node in _walk_without_nested_defs(target):
                        not_followed(node)  # `x[mask]` and `y > 0` in `x[mask], x[y > 0] = 0, 1`
            if isinstance(stmt, ast.Assign):
                assign(stmt.targets, stmt.value)
                not_followed(stmt)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                assign([stmt.target], stmt.value)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                binop = ast.BinOp(left=ast.Name(id=name, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                ast.copy_location(binop, stmt)
                in_each_call.pop(id(binop), None)
                if id(stmt) in in_each_call:
                    in_each_call[id(binop)] = in_each_call[id(stmt)]
                held = env.get(name)
                if held is None:
                    kind, ref = number(binop), lower_expr(binop)
                    lose([name])
                    if ref is not None and name not in shared:
                        env[name] = ref
                    elif name not in shared:
                        numbers.bind(name, kind)
                else:
                    ref = lower_expr(binop)
                    # NumPy and PyTorch write into the array, which keeps its shape and its type.
                    in_place = library in ("numpy", "torch") and not isinstance(stmt.op, ast.MatMult)
                    if in_place and library == "numpy" and isinstance(held, Ref) and isinstance(held.to, int):
                        # But `x[0]` and `x.sum()` give a NumPy number, and the name gets a new value.
                        counts = {0} if is_number_ref(held) else axes_counts(held)
                        if not counts or (0 in counts and counts != {0}):
                            ref = None
                        in_place = bool(counts) and 0 not in counts
                    if in_place:
                        env[name] = kept(held, dtype_of(held))
                    elif ref is None:
                        lose([name])
                    else:
                        env[name] = ref
            elif isinstance(stmt, ast.AugAssign):
                lower_expr(stmt.value)
                not_followed(stmt)
            elif isinstance(stmt, ast.Expr):
                says_nothing(stmt)
                lower_expr(stmt.value)
            elif isinstance(stmt, ast.Assert):
                facts = _extract_assert_facts(stmt.test, sizes_of, facts, overflow=incomplete_reasons)
            elif (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Raise)
            ):
                # Guard-and-raise (`if d < 2: raise ValueError(...)`, `if x.ndim != 3: raise ...`):
                # negate simple comparison guards into Facts without flagging incomplete control flow.
                facts = _extract_negated_guard_facts(stmt.test, sizes_of, facts, overflow=incomplete_reasons)
            elif isinstance(stmt, ast.Return):
                if stmt.value is None:
                    return_non_array = True
                else:
                    r = lower_expr(stmt.value)
                    if r is None or is_number_ref(r):
                        return_non_array = True
                        return_refs.append(None)
                        return_dtypes.append(None)
                    else:
                        return_refs.append(r)
                        return_dtypes.append(dtype_of(r))
            elif child_blocks(stmt) and not isinstance(stmt, _NESTED):
                incomplete_reasons.append(f"line {stmt.lineno}: control flow ({type(stmt).__name__}) not yet lowered")
                for node in _walk_without_nested_defs(stmt):
                    says_nothing(node)
                    not_followed(node)
                if returns_inside(stmt):
                    return_non_array = True
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                plain = numbers.after(stmt, env, dim_env) - shared
                lose(bound_names(stmt) - plain)
                for name in plain:
                    env.pop(name, None)
                    dim_env.pop(name, None)

        # Project the returned array ref as the final step so `path.shape` is the return shape.
        has_return_array = False
        return_dtype: str | None = None
        if not return_non_array and len(return_refs) == 1 and return_refs[0] is not None:
            ret_ref = return_refs[0]
            return_dtype = return_dtypes[0]
            if not (isinstance(ret_ref, Ref) and isinstance(ret_ref.to, int) and ret_ref.to == len(steps) - 1):
                kept(ret_ref, return_dtype)
            has_return_array = True
    except _LimitExceeded as exc:
        return None, str(exc)

    try:
        chain = Chain(inputs=inputs, steps=steps) if steps else None
    except (ValueError, UnsupportedArgument) as exc:
        incomplete_reasons.append(str(exc))
        chain = None
        has_return_array = False
    return FunctionChain(
        node=fn,
        qualname=qualname,
        library=library,
        array_params=array_params,
        param_ranks={p: ranks[p] for p in array_params},
        param_dtypes={p: param_dtypes.get(p) for p in array_params},
        preferred_names=preferred_names,
        param_axis_names=param_axis_names,
        chain=chain,
        facts=facts,
        has_return_array=has_return_array,
        return_dtype=return_dtype,
        return_is_non_array=return_non_array,
        incomplete_reasons=incomplete_reasons,
        same_kind=frozenset(same_kind),
        repeated=frozenset(repeated),
        seen_calls=_seen_calls(callsites, param_axis_names),
        together=used_together(fn, unread, array_params, lambda node: number(node) is not None),
    ), None


_UNRESOLVED = object()


class _LimitExceeded(Exception):
    """Raised internally when lowering hits a configured ceiling."""


def _record_limit(reasons: list[str] | None, message: str) -> None:
    if reasons is not None and message not in reasons:
        reasons.append(message)


_BUILTINS = frozenset(dir(builtins))


def _seen_calls(
    callsites: Mapping[str, list[ObservedArray]], axes: Mapping[str, tuple[str, ...]]
) -> tuple[dict[str, int], ...]:
    """The sizes that each call gives to the axes in ``axes``, each combination once."""
    shapes = {
        obs.beside or ((name, obs.shape),)
        for name, found in callsites.items() for obs in found if obs.kind == "array" and obs.shape is not None
    }
    calls = {
        frozenset(
            (axis, size) for name, shape in call if len(shape) == len(axes.get(name, ()))
            for axis, size in zip(axes[name], shape) if size is not None
        )
        for call in shapes
    }
    return tuple(dict(call) for call in sorted(sorted(call) for call in calls if call)[:MAX_HARVEST_CALLS_PER_FUNC])


def equal_batches(name: str, left: sr.Shape | None, right: sr.Shape | None) -> list[Step] | None:
    """The step that states the equal batch sizes `torch.bmm` needs, None when `mm` or `bmm` refuses the shapes.

    `matmul` broadcasts the batch sizes. A `concatenate` of two arrays of
    sizes ``(batch, 1)`` on axis 1 takes equal ones only.
    """
    rank = 2 if name == "mm" else 3
    if left is None or right is None or len(left) != rank or len(right) != rank:
        return None
    if name == "mm" or left[0] == right[0]:
        return []
    return [Step("concatenate", [(left[0], 1), (right[0], 1)], axis=1)]


def _step_shape(chain: Chain, library: str, facts: sr.Facts) -> sr.Shape | None:
    """The shape of the last step's array, None unless it is the same for all sizes that the steps take."""
    rules: Any = sr if library == "numpy" else sr.library(library)
    try:
        known = rules.requires(chain, facts=facts)
    except (ValueError, UnsupportedArgument):
        return None
    shapes = {path.shape for path in known.paths}
    if known.open or len(shapes) != 1:
        return None
    shape = shapes.pop()
    if any(isinstance(size, (sr.Run, sr.AnyDim)) for size in shape):
        return None
    return shape


def _parse_pad_width(node: ast.AST) -> Any:
    v = _int_literal(node)
    if v is not None:
        return v
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        items = []
        for elt in node.elts:
            sub = _parse_int_or_tuple(elt)
            if sub is None:
                return None
            items.append(sub)
        return tuple(items)
    return None


_SizesOf: TypeAlias = Callable[[ast.AST], "tuple[Any, ...] | None"]


def _extract_assert_facts(
    test: ast.AST, sizes_of: _SizesOf, facts: sr.Facts, *, overflow: list[str] | None = None
) -> sr.Facts:
    """Read ``assert d >= 1`` / ``assert a.shape == b.shape`` / ``assert a != b`` into ``shaperules.Facts``."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for val in test.values:
            facts = _extract_assert_facts(val, sizes_of, facts, overflow=overflow)
        return facts
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return facts
    lefts, op, rights = sizes_of(test.left), test.ops[0], sizes_of(test.comparators[0])
    if lefts is None or rights is None or len(lefts) != len(rights):
        return facts
    if len(lefts) != 1 and not isinstance(op, ast.Eq):
        return facts
    for left, right in zip(lefts, rights):
        if facts_count(facts) >= MAX_FACTS:
            _record_limit(overflow, f"facts exceeded limit {MAX_FACTS}")
            return facts
        try:
            facts = _with_comparison(facts, left, op, right)
        except sr.facts.Contradiction:
            continue
        except (TypeError, ValueError, UnsupportedArgument) as exc:
            if isinstance(exc, ValueError) and "at most" in str(exc):
                _record_limit(overflow, f"facts exceeded limit {MAX_FACTS}")
                return facts
            continue
    return facts


def _with_comparison(facts: sr.Facts, left: Any, op: ast.cmpop, right: Any) -> sr.Facts:
    if not isinstance(left, str):
        left, right = right, left
        op = _MIRROR_CMP.get(type(op), type(op))()
    if not isinstance(left, str) or left == right:
        return facts
    if isinstance(op, ast.Eq):
        return facts.equal(left, right)
    if isinstance(op, ast.NotEq) and isinstance(right, (int, str)):
        return facts.not_equal(left, right)
    if isinstance(right, int):
        if isinstance(op, ast.GtE):
            return facts.at_least(left, right)
        if isinstance(op, ast.Gt):
            return facts.at_least(left, right + 1)
        if isinstance(op, ast.LtE):
            return facts.at_most(left, right)
        if isinstance(op, ast.Lt) and right >= 1:
            return facts.at_most(left, right - 1)
    return facts


_MIRROR_CMP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE,
}

_NEGATE_CMP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}


def _extract_negated_guard_facts(
    test: ast.AST, sizes_of: _SizesOf, facts: sr.Facts, *, overflow: list[str] | None = None
) -> sr.Facts:
    """Read ``if d < 2: raise ...`` / ``if a != b: raise ...`` guards into ``shaperules.Facts``."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        for val in test.values:
            facts = _extract_negated_guard_facts(val, sizes_of, facts, overflow=overflow)
        return facts
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        neg_op_cls = _NEGATE_CMP.get(type(test.ops[0]))
        if neg_op_cls is not None:
            neg = ast.Compare(left=test.left, ops=[neg_op_cls()], comparators=test.comparators)
            return _extract_assert_facts(neg, sizes_of, facts, overflow=overflow)
    return facts
