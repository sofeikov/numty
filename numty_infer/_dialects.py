"""Library dialect helpers (NumPy, JAX, PyTorch, MLX, the Array API) for ``numty_infer``."""
from __future__ import annotations

import ast
import os
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace

import shaperules as sr
from _numty_source import (
    array_api_namespace_names,
    array_api_strict_alias,
    jax_alias,
    jax_numpy_alias,
    mlx_alias,
    mlx_nn_alias,
    numpy_alias,
    torch_alias,
    torch_functional_alias,
)

from ._ir import (
    MLX_DTYPE_TO_HEAD,
    NUMPY_CODE_TO_HEAD,
    NUMPY_DTYPE_TO_HEAD,
    TORCH_DTYPE_TO_HEAD,
    UNKNOWN_DTYPE,
    VALID_DTYPES,
)


@dataclass(frozen=True, slots=True)
class LibAliases:
    """Module-level aliases for NumPy, JAX, PyTorch, MLX and array-api-strict in one file.

    `xp` is the Array API namespace: array-api-strict's alias in the file,
    or in one function the name `function_aliases` finds. `namespaces` are
    the file's names of `numty.array_api.Namespace`.
    """

    np: str | None = None
    jnp: str | None = None
    jax: str | None = None
    torch: str | None = None
    torch_f: str | None = None
    mx: str | None = None
    mlx_nn: str | None = None
    xp: str | None = None
    namespaces: frozenset[str] = frozenset()
    jax_x64: bool = False
    # The module's names that hold a number, with its kind (see `_numbers`).
    numbers: Mapping[str, str] = field(default_factory=dict, hash=False)
    # The module's names that stand for the type of a number.
    number_types: Mapping[str, str | None] = field(default_factory=dict, hash=False)
    # The library of the array types that the module imports: `from numty.torch import F32`.
    array_types: Mapping[str, str] = field(default_factory=dict, hash=False)

    def default_library(self) -> str:
        """Primary library when only one array library is imported in the file."""
        present = []
        if self.np is not None:
            present.append("numpy")
        if self.jnp is not None or self.jax is not None:
            present.append("jax")
        if self.torch is not None or self.torch_f is not None:
            present.append("torch")
        if self.mx is not None or self.mlx_nn is not None:
            present.append("mlx")
        if self.xp is not None:
            present.append(ARRAY_API)
        if len(present) == 1:
            return present[0]
        return "numpy"


def module_head_libraries(tree: ast.Module) -> dict[str, str]:
    """Map imported local head names / module aliases to ``'numpy' | 'jax' | 'torch' | 'mlx' | 'array-api-strict'``."""
    libs: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            if stmt.module == "numty.jax":
                for a in stmt.names:
                    libs[a.asname or a.name] = "jax"
            elif stmt.module == "numty.torch":
                for a in stmt.names:
                    libs[a.asname or a.name] = "torch"
            elif stmt.module == "numty.mlx":
                for a in stmt.names:
                    libs[a.asname or a.name] = "mlx"
            elif stmt.module == "numty.array_api":
                for a in stmt.names:
                    libs[a.asname or a.name] = ARRAY_API
            elif stmt.module == "numty":
                for a in stmt.names:
                    libs[a.asname or a.name] = "numpy"
            elif stmt.module in ("torch", "jax"):
                for a in stmt.names:
                    if a.name in ("Tensor", "Array"):
                        libs[a.asname or a.name] = stmt.module
        elif isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.name == "numty.jax":
                    libs[a.asname or "numty.jax"] = "jax"
                elif a.name == "numty.torch":
                    libs[a.asname or "numty.torch"] = "torch"
                elif a.name == "numty.mlx":
                    libs[a.asname or "numty.mlx"] = "mlx"
                elif a.name == "numty.array_api":
                    libs[a.asname or "numty.array_api"] = ARRAY_API
                elif a.name == "numty":
                    libs[a.asname or "numty"] = "numpy"
    return libs


def _annotated_library(fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases) -> str | None:
    """The library, other than NumPy, whose arrays all the array parameters of ``fn`` are annotated with."""
    found = _parameter_libraries(fn, aliases)
    return found.pop() if len(found) == 1 and "numpy" not in found else None


def _parameter_libraries(fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases) -> set[str]:
    """The libraries of the arrays that the parameters of ``fn`` are annotated with."""
    annotations = [arg.annotation for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)]
    return {library for ann in annotations if ann is not None for library in _array_libraries(ann, aliases)}


def _array_libraries(annotation: ast.expr, aliases: LibAliases) -> set[str]:
    """The libraries of the array types that ``annotation`` allows: ``torch.Tensor``, but not ``torch.device``."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            return _array_libraries(ast.parse(annotation.value, mode="eval").body, aliases)
        except SyntaxError:
            return set()
    if isinstance(annotation, ast.BinOp):
        return _array_libraries(annotation.left, aliases) | _array_libraries(annotation.right, aliases)
    if isinstance(annotation, ast.Subscript):
        name = ast.unparse(annotation.value).rsplit(".", 1)[-1]
        if name in ("Optional", "Union", "Annotated"):
            parts = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            parts = parts[:1] if name == "Annotated" else parts
            return {library for part in parts for library in _array_libraries(part, aliases)}
        return _array_libraries(annotation.value, aliases)
    if isinstance(annotation, ast.Name):
        if annotation.id in ("ndarray", "NDArray"):
            return {"numpy"}
        library = aliases.array_types.get(annotation.id)
        return set() if library is None else {library}
    if not isinstance(annotation, ast.Attribute):
        return set()
    if annotation.attr in ("ndarray", "NDArray"):
        return {"jax" if attr_of_dotted(annotation, aliases.jnp) else "numpy"}
    if annotation.attr.endswith("Tensor") and attr_of_dotted(annotation, aliases.torch):
        return {"torch"}
    if annotation.attr == "Array" and attr_of_dotted(annotation, aliases.jax):
        return {"jax"}
    if annotation.attr == "array" and attr_of_dotted(annotation, aliases.mx):
        return {"mlx"}
    library = aliases.array_types.get(ast.unparse(annotation.value))
    is_array = annotation.attr in VALID_DTYPES or annotation.attr == "Array"
    return {library} if library is not None and is_array else set()


def aliases_of_module(tree: ast.Module) -> LibAliases:
    from ._numbers import module_numbers, number_types  # they need the aliases

    aliases = LibAliases(
        np=numpy_alias(tree),
        jnp=jax_numpy_alias(tree),
        jax=jax_alias(tree),
        torch=torch_alias(tree),
        torch_f=torch_functional_alias(tree),
        mx=mlx_alias(tree),
        mlx_nn=mlx_nn_alias(tree),
        xp=array_api_strict_alias(tree),
        namespaces=array_api_namespace_names(tree),
        jax_x64=_uses_jax_x64(tree),
    )
    return replace(
        aliases,
        numbers=module_numbers(tree, aliases),
        number_types=number_types(tree),
        array_types=module_head_libraries(tree),
    )


def _uses_jax_x64(tree: ast.Module) -> bool:
    """Whether a file has 64-bit JAX arrays: it turns them on, or imports a 64-bit head of ``numty.jax``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "numty.jax":
            if any(alias.name in _JAX_64 for alias in node.names):
                return True
        elif isinstance(node, ast.Call) and len(node.args) == 2:
            name, value = node.args
            if (
                isinstance(name, ast.Constant) and name.value == "jax_enable_x64"
                and isinstance(value, ast.Constant) and value.value is True
            ):
                return True
    return False


# shaperules' name of the Array API standard's rules.
ARRAY_API = "array-api-strict"

# NumPy's names for the functions the standard calls otherwise, as the
# lowering of `np.<f>` knows them.
_ARRAY_API_TO_NUMPY = {
    "acos": "arccos", "acosh": "arccosh", "asin": "arcsin", "asinh": "arcsinh", "atan": "arctan",
    "atan2": "arctan2", "atanh": "arctanh", "concat": "concatenate", "cumulative_prod": "cumprod",
    "cumulative_sum": "cumsum", "max": "amax", "min": "amin", "permute_dims": "transpose", "pow": "power",
}


def array_api_function(node: ast.AST, aliases: LibAliases) -> str | None:
    """The NumPy name of a function of the Array API namespace: ``concatenate`` for ``xp.concat``."""
    name = attr_of_dotted(node, aliases.xp)
    return None if name is None else _ARRAY_API_TO_NUMPY.get(name, name)


def adds_ends(call: ast.Call) -> bool:
    """Whether ``diff`` gets rows to put before or after the array."""
    return len(call.args) > 3 or any(kw.arg in ("prepend", "append") for kw in call.keywords)


def sort_rule(call: ast.Call) -> str | None:
    """The rule for the shape of ``sort(x, axis)``, None when the axis is not known.

    ``axis=None`` gives all the elements in one axis.
    """
    axis = call.args[1] if len(call.args) > 1 else next((kw.value for kw in call.keywords if kw.arg == "axis"), None)
    if isinstance(axis, ast.UnaryOp):
        axis = axis.operand
    if axis is None or (isinstance(axis, ast.Constant) and isinstance(axis.value, int)):
        return "like"
    return "ravel" if isinstance(axis, ast.Constant) and axis.value is None else None


_BY_NAME: dict[str, tuple[str, ...]] = {
    "permute": ("dims",), "transpose": ("dim0", "dim1"), "reshape": ("shape",), "view": ("size",),
    "expand": ("size",), "repeat": ("repeats",), "unsqueeze": ("dim",), "swapaxes": ("axis0", "axis1"),
    "swapdims": ("dim0", "dim1"), "moveaxis": ("source", "destination"), "movedim": ("source", "destination"),
}


def with_positional(call: ast.Call, name: str) -> ast.Call | None:
    """The method call with the axes and the shape that it gets by name as positional arguments.

    None when it has only other arguments, as in ``x.view(dtype=torch.int32)``.
    """
    given = {kw.arg: kw.value for kw in call.keywords}
    args = list(call.args)
    for key in _BY_NAME.get(name, ())[len(args) :]:
        if key not in given:
            break
        args.append(given.pop(key))
    if name in _BY_NAME and not args and given:
        return None
    if len(args) == len(call.args):
        return call
    keywords = [kw for kw in call.keywords if kw.arg in given]
    return ast.copy_location(ast.Call(func=call.func, args=args, keywords=keywords), call)


def random_shape(call: ast.Call) -> ast.expr | None:
    """The shape argument of ``jax.random.normal(key, shape)`` and the like."""
    at = {"normal": 1, "uniform": 1, "bernoulli": 2, "truncated_normal": 3}.get(getattr(call.func, "attr", ""))
    if at is None:
        return None
    return call.args[at] if len(call.args) > at else next((kw.value for kw in call.keywords if kw.arg == "shape"), None)


def adds_initial(call: ast.Call) -> bool:
    """Whether a cumulative sum or product may start with one more value: ``include_initial=True``."""
    given = [keyword.value for keyword in call.keywords if keyword.arg == "include_initial"]
    return any(not (isinstance(value, ast.Constant) and value.value is False) for value in given)


def states_total(call: ast.Call) -> bool:
    """Whether ``jnp.repeat`` gets the size of its result: ``total_repeat_length=5`` cuts or fills the axis."""
    given = [keyword.value for keyword in call.keywords if keyword.arg == "total_repeat_length"]
    return any(not (isinstance(value, ast.Constant) and value.value is None) for value in given)


def function_aliases(fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases) -> LibAliases:
    """The aliases inside one function: with its Array API namespace, when it has one of its own.

    A parameter annotated ``Namespace`` is one, and so is
    ``xp = x.__array_namespace__()`` or ``xp = array_namespace(x)``. A
    parameter named ``xp`` with no annotation is not: CuPy code has used
    the name for ``numpy`` or ``cupy`` since before the standard. It hides
    the module's own ``import array_api_strict as xp``.
    """
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        ann = arg.annotation
        text = ann.value if isinstance(ann, ast.Constant) else None if ann is None else ast.unparse(ann)
        if isinstance(text, str) and text.partition("|")[0].strip() in aliases.namespaces:
            return replace(aliases, xp=arg.arg)
        if arg.arg == aliases.xp:
            aliases = replace(aliases, xp=None)
    for stmt in fn.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        if is_namespace_call(stmt.value):
            return replace(aliases, xp=stmt.targets[0].id)
    return aliases


def is_namespace_call(node: ast.AST) -> bool:
    """Whether an expression asks an array for its namespace."""
    if not isinstance(node, ast.Call):
        return False
    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
    return name in ("__array_namespace__", "array_namespace")


def jax_x64_enabled() -> bool:
    return os.environ.get("JAX_ENABLE_X64", "").strip().lower() in ("1", "true", "yes", "on")


def attr_of_dotted(node: ast.AST, root_name: str | None) -> str | None:
    """Return ``attr`` if ``node`` is ``<root_name>.<attr>`` (supporting dotted roots like ``jax.numpy``)."""
    if root_name is None or not isinstance(node, ast.Attribute):
        return None
    parts = root_name.split(".")
    cur: ast.AST = node.value
    for idx in range(len(parts) - 1, -1, -1):
        expected = parts[idx]
        if idx == 0:
            return node.attr if isinstance(cur, ast.Name) and cur.id == expected else None
        if isinstance(cur, ast.Attribute) and cur.attr == expected:
            cur = cur.value
        else:
            return None
    return None


def is_dotted_attr(node: ast.AST, *parts: str) -> bool:
    """True when ``node`` is ``parts[0].parts[1]...`` (e.g. ``jax.nn.softmax``)."""
    cur: ast.AST = node
    for name in reversed(parts[1:]):
        if not (isinstance(cur, ast.Attribute) and cur.attr == name):
            return False
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id == parts[0]


def dtype_from_expr(node: ast.AST | None, aliases: LibAliases) -> str | None:
    """Map ``np.float32`` / ``jnp.float32`` / ``torch.long`` / ``"float32"`` to a numty head."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (
            NUMPY_DTYPE_TO_HEAD.get(node.value)
            or NUMPY_CODE_TO_HEAD.get(node.value.lstrip("<="))
        )
    if isinstance(node, ast.Call) and attr_of_dotted(node.func, aliases.np) == "dtype" and len(node.args) == 1:
        return dtype_from_expr(node.args[0], aliases)
    if isinstance(node, ast.Name):
        return NUMPY_DTYPE_TO_HEAD.get(node.id)
    for mod in (aliases.np, aliases.jnp, aliases.xp):
        a = attr_of_dotted(node, mod)
        if a is not None and a in NUMPY_DTYPE_TO_HEAD:
            return NUMPY_DTYPE_TO_HEAD[a]
    t_attr = attr_of_dotted(node, aliases.torch)
    if t_attr is not None and t_attr in TORCH_DTYPE_TO_HEAD:
        return TORCH_DTYPE_TO_HEAD[t_attr]
    m_attr = attr_of_dotted(node, aliases.mx)
    if m_attr is not None and m_attr in MLX_DTYPE_TO_HEAD:
        return MLX_DTYPE_TO_HEAD[m_attr]
    return None


_REDUCTIONS_WITH_DTYPE = (
    "sum", "prod", "mean", "std", "var", "cumsum", "cumprod",
    "nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nancumsum", "nancumprod",
)
# Where a call takes its dtype by position. The Array API takes it by name only.
_NUMPY_DTYPE_AT: dict[str, int] = {
    "zeros": 1, "ones": 1, "empty": 1, "full": 2, "zeros_like": 1, "ones_like": 1, "empty_like": 1, "full_like": 2,
    "array": 1, "asarray": 1, "asanyarray": 1, "ascontiguousarray": 1, "asfortranarray": 1,
    "arange": 3, "eye": 3, "identity": 1, "linspace": 5,
    **dict.fromkeys(_REDUCTIONS_WITH_DTYPE, 2),
}
_MLX_DTYPE_AT: dict[str, int] = {
    "zeros": 1, "ones": 1, "full": 2, "array": 1, "arange": 3, "eye": 3, "identity": 1, "linspace": 3,
}
_METHOD_DTYPE_AT: dict[str, int] = {"astype": 0, **dict.fromkeys(_REDUCTIONS_WITH_DTYPE[:7], 1)}
# PyTorch takes it by name only, except here: `torch.<f>`, `F.<f>` and `x.<f>`.
_TORCH_DTYPE_AT: dict[str, int] = {"softmax": 2, "log_softmax": 2}
_TORCH_F_DTYPE_AT: dict[str, int] = {"softmax": 3, "log_softmax": 3, "softmin": 3}
_TORCH_METHOD_DTYPE_AT: dict[str, int] = {"softmax": 1, "log_softmax": 1}
_JAX_64 = frozenset({"F64", "I64", "U64"})


def dtype_argument(call: ast.Call, aliases: LibAliases, *, method_of: str | None = None) -> ast.expr | None:
    """The ``dtype`` that ``call`` states, by name or by position, None when it states none.

    ``method_of`` is the library of the array when ``call`` is one of its methods.
    """
    stated = next((kw.value for kw in call.keywords if kw.arg == "dtype"), None)
    if stated is None and isinstance(call.func, ast.Attribute):
        name = call.func.attr
        at: int | None = None
        if method_of is not None:
            if method_of == "torch":
                at = _TORCH_METHOD_DTYPE_AT.get(name)
            elif method_of in ("numpy", "jax") or name == "astype":
                at = _METHOD_DTYPE_AT.get(name)
        elif attr_of_dotted(call.func, aliases.torch_f):
            at = _TORCH_F_DTYPE_AT.get(name)
        elif attr_of_dotted(call.func, aliases.torch):
            at = _TORCH_DTYPE_AT.get(name)
        elif attr_of_dotted(call.func, aliases.np) or attr_of_dotted(call.func, aliases.jnp):
            at = _NUMPY_DTYPE_AT.get(name)
        elif attr_of_dotted(call.func, aliases.mx):
            at = _MLX_DTYPE_AT.get(name)
        elif aliases.jax is not None and is_dotted_attr(call.func.value, aliases.jax, "random"):
            at = {"normal": 2, "uniform": 2}.get(name)
        elif array_api_function(call.func, aliases) == "astype":
            at = 1
        if at is not None and len(call.args) > at and not any(isinstance(a, ast.Starred) for a in call.args[: at + 1]):
            stated = call.args[at]
    if isinstance(stated, ast.Constant) and stated.value is None:
        return None
    return stated


_OUT_AT: dict[str, int] = {
    **dict.fromkeys(("sum", "prod", "mean", "std", "var", "cumsum", "cumprod", "clip"), 3),
    **dict.fromkeys(("nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nancumsum", "nancumprod"), 3),
    **dict.fromkeys(("max", "min", "amax", "amin", "any", "all", "ptp", "nanmax", "nanmin", "argmax", "argmin"), 2),
    **dict.fromkeys(("median", "nanmedian", "round", "matmul", "dot", "vecdot"), 2),
}
_ONE_ARRAY = frozenset({
    "abs", "absolute", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctanh", "ceil", "conj", "conjugate",
    "cos", "cosh", "deg2rad", "degrees", "exp", "exp2", "expm1", "fabs", "floor", "isfinite", "isinf", "isnan", "log",
    "log10", "log1p", "log2", "logical_not", "negative", "positive", "rad2deg", "radians", "reciprocal", "rint",
    "sign", "sin", "sinh", "sqrt", "square", "tan", "tanh", "trunc",
})
_TWO_ARRAYS = frozenset({
    "add", "arctan2", "bitwise_and", "bitwise_or", "bitwise_xor", "copysign", "divide", "equal", "float_power",
    "floor_divide", "fmax", "fmin", "fmod", "greater", "greater_equal", "hypot", "less", "less_equal", "logical_and",
    "logical_or", "logical_xor", "maximum", "minimum", "mod", "multiply", "not_equal", "power", "remainder",
    "subtract", "true_divide",
})
_OUT_AT |= dict.fromkeys(_ONE_ARRAY, 1) | dict.fromkeys(_TWO_ARRAYS, 2)


def out_argument(call: ast.Call, aliases: LibAliases, *, method_of: str | None = None) -> ast.expr | None:
    """The array that ``call`` writes its result into and returns: ``out=buf``, or NumPy's argument by position."""
    given = next((kw.value for kw in call.keywords if kw.arg == "out"), None)
    if given is None and isinstance(call.func, ast.Attribute):
        at = _OUT_AT.get(call.func.attr)
        if at is not None and method_of == "numpy":
            at -= 1
        elif at is not None and (method_of is not None or attr_of_dotted(call.func, aliases.np) is None):
            at = None
        if at is not None and len(call.args) > at:
            given = call.args[at]
    if isinstance(given, ast.Tuple) and len(given.elts) == 1:
        given = given.elts[0]
    return None if isinstance(given, ast.Constant) and given.value is None else given


_KEEPDIMS_BY_NAME = frozenset({
    "percentile", "quantile", "nanpercentile", "nanquantile", "average", "count_nonzero",
})
_WITH_Q = frozenset({"percentile", "quantile", "nanpercentile", "nanquantile"})


def reduction_arguments(
    name: str, args: Sequence[ast.expr], keywords: Sequence[ast.keyword], library: str
) -> tuple[str, list[ast.expr], ast.expr | None]:
    """The rule of the reduction ``name``, its arguments after the array without ``q``, and ``q``.

    ``max`` with ``initial=`` takes an empty array, as ``sum`` does.
    """
    rest, q = list(args), None
    if name in _WITH_Q:
        q = rest.pop(0) if rest else next((kw.value for kw in keywords if kw.arg == "q"), None)
    has_initial = any(kw.arg == "initial" for kw in keywords) or (library in ("numpy", "jax") and len(rest) > 3)
    if has_initial and name in ("min", "max", "amin", "amax", "nanmin", "nanmax"):
        return "sum", rest, q
    if name == "average" and average_weights(rest, keywords) is not None:
        # NumPy does not take weights with a sum of 0, which an empty axis has.
        return "max" if library == "numpy" else "sum", rest, q
    known = sr.reduce_shape_names() if library == "numpy" else sr.library(library).reduce_shape_names()
    # `max` and `amax` of PyTorch take other axes, and only some `nan` versions take an empty array.
    rules = (name, name.removeprefix("nan"), name.removeprefix("nan").removeprefix("a"))
    return next((rule for rule in rules if rule in known), "sum"), rest, q


def average_weights(args: Sequence[ast.expr], keywords: Sequence[ast.keyword]) -> ast.expr | None:
    """The weights of ``average(x, axis, weights)``, where ``args`` are its arguments after the array."""
    given = args[1] if len(args) > 1 else next((kw.value for kw in keywords if kw.arg == "weights"), None)
    return None if isinstance(given, ast.Constant) and given.value is None else given


def torch_gives_pair(name: str, call: ast.Call) -> bool:
    """Whether the PyTorch method call gives ``(values, indices)``: ``x.max(dim=0)``."""
    return name in ("max", "min", "median", "nanmedian") and bool(call.args or call.keywords)


def keepdims_argument(
    name: str, args: Sequence[ast.expr], keywords: Mapping[str, ast.expr], library: str
) -> ast.expr | None:
    """The ``keepdims`` of the reduction ``name``, where ``args`` are its arguments after the array."""
    if (given := keywords.get("keepdims") or keywords.get("keepdim")) is not None:
        return given
    spread = name in ("std", "var", "nanstd", "nanvar")
    if library in ("numpy", "jax"):
        if name in ("sum", "prod", "mean", "nansum", "nanprod", "nanmean", "median", "nanmedian"):
            at = 3
        elif name in ("argmax", "argmin") and library == "numpy" or name in _KEEPDIMS_BY_NAME:
            return None
        else:
            at = 4 if spread else 2
    elif library == "torch":
        at = 2 if spread else 1
    elif library == "mlx":
        at = 1
    else:
        return None
    return args[at] if len(args) > at else None


def stated_head(node: ast.expr | None, aliases: LibAliases, default: str | None, *, jax: bool = False) -> str | None:
    """The head for the element type ``node``: ``default`` when none is stated, unknown when it cannot be read."""
    if node is None:
        return default
    head = dtype_from_expr(node, aliases) or UNKNOWN_DTYPE
    # JAX makes 32-bit arrays of 64-bit types unless a setting, which can be in another file, turns them on.
    unsure = jax and head in _JAX_64 and not (aliases.jax_x64 or jax_x64_enabled())
    return UNKNOWN_DTYPE if unsure else head


def torch_cast_head(
    call: ast.Call, aliases: LibAliases, head_of: Callable[[ast.expr], str | None], before: str | None
) -> str | None:
    """The head of ``x.to(...)``, ``x.type(...)`` or ``x.type_as(...)``, where ``x`` has the head ``before``.

    ``to`` takes an element type, a device, a device and an element type, or another tensor.
    """
    stated = next((kw.value for kw in call.keywords if kw.arg == "dtype"), None)
    if stated is not None:
        return head_of(stated)
    if not call.args:
        return before if all(kw.arg != "other" for kw in call.keywords) else UNKNOWN_DTYPE
    if len(call.args) > 1 and not isinstance(call.args[1], ast.Constant):
        return head_of(call.args[1])
    node = call.args[0]
    head = head_of(node)
    if head != UNKNOWN_DTYPE:
        return head
    name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
    is_device = "dev" in name.lower() or attr_of_dotted(getattr(node, "func", node), aliases.torch) == "device"
    return before if is_device or isinstance(node, ast.Constant) else UNKNOWN_DTYPE


# Shape-preserving JAX neural-network activations (`jax.nn.<op>`).
JAX_NN_SHAPE_PRESERVING = frozenset({
    "celu", "elu", "gelu", "hard_sigmoid", "hard_silu", "hard_swish",
    "hard_tanh", "leaky_relu", "log_sigmoid", "log_softmax", "relu", "relu6",
    "selu", "sigmoid", "silu", "softmax", "softplus", "soft_sign", "swish", "tanh",
})

# `mx.<op>(x)` with no NumPy counterpart that keeps a float array's shape and dtype.
MLX_SHAPE_PRESERVING = frozenset({"sigmoid", "erf", "erfinv", "rsqrt", "stop_gradient", "softmax"})
# `nn.relu(x)` and the other `mlx.nn` activation functions: each keeps a float array's shape and dtype.
MLX_NN_SHAPE_PRESERVING = frozenset({
    "sigmoid", "relu", "relu2", "relu6", "leaky_relu", "log_softmax", "elu", "softmax", "softplus", "softsign",
    "softshrink", "celu", "silu", "log_sigmoid", "gelu", "gelu_approx", "gelu_fast_approx", "selu", "mish",
    "hardswish", "hard_tanh", "hard_shrink", "tanh",
})

# Shape-preserving PyTorch activations/functions (`torch.<op>` / `F.<op>`).
TORCH_SHAPE_PRESERVING_FUNCS = frozenset({
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "ceil", "celu",
    "clamp", "clip", "clone", "conj", "cos", "cosh", "deg2rad", "detach",
    "dropout", "elu", "erf", "erfc", "exp", "exp2", "expm1", "floor", "gelu",
    "hardsigmoid", "hardswish", "hardtanh", "isfinite", "isinf", "isnan",
    "leaky_relu", "log", "log10", "log1p", "log2", "log_softmax", "logical_not",
    "mish", "nan_to_num", "neg", "negative", "positive", "rad2deg", "reciprocal",
    "relu", "relu6", "round", "rsqrt", "selu", "sigmoid", "sign", "silu",
    "sin", "sinh", "softmax", "softplus", "softsign", "sqrt", "square",
    "tan", "tanh", "trunc",
})

# Shape-preserving PyTorch Tensor methods and their optional output dtype head.
TORCH_CAST_METHODS: dict[str, str] = {
    "float": "F32",
    "double": "F64",
    "half": "F16",
    "long": "I64",
    "int": "I32",
    "short": "I16",
    "char": "I8",
    "byte": "U8",
    "bool": "Bool",
}

TORCH_SHAPE_PRESERVING_METHODS = frozenset({
    "abs", "ceil", "clamp", "clamp_", "clip", "clone", "contiguous", "cpu",
    "cuda", "detach", "exp", "floor", "gelu", "isfinite", "isinf", "isnan", "log", "logical_not", "neg",
    "relu", "relu_",
    "round", "rsqrt", "sigmoid", "sign", "silu", "sin", "softmax", "sqrt",
    "square", "tanh", "to", "trunc", "type",
})

TORCH_BINARY_BROADCAST_FUNCS = frozenset({
    "add", "sub", "subtract", "mul", "multiply", "div", "divide", "true_divide",
    "floor_divide", "pow", "fmod", "remainder", "maximum", "minimum",
    "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_xor",
})

TORCH_REDUCTION_NAMES = frozenset({
    "sum", "mean", "std", "var", "prod", "any", "all", "amin", "amax",
    "nansum", "nanmean", "logsumexp",
})


# `x.view_as(y)` is `x.view(y.shape)`.
TORCH_SHAPE_OF_OTHER = {"view_as": "reshape", "reshape_as": "reshape", "expand_as": "broadcast_to"}


def argument(call: ast.Call, position: int, name: str) -> ast.expr | None:
    """The argument of ``call`` that is given by position or by name."""
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def rounds(call: ast.Call) -> bool:
    """Whether ``torch.div`` gets a ``rounding_mode``, after which integers stay integers."""
    mode = next((kw.value for kw in call.keywords if kw.arg == "rounding_mode"), None)
    return mode is not None and not (isinstance(mode, ast.Constant) and mode.value is None)


def bool_masks(fn: ast.AST, aliases: LibAliases) -> set[str]:
    """The names that ``fn`` gives to ``masked_fill`` as the mask, which takes only an array of bools."""
    found: set[str] = set()
    inner: set[str] = set()  # `lambda mask: x.masked_fill(mask, 0)` has a mask of its own
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and node is not fn:
            inner |= {sub.arg for sub in ast.walk(node.args) if isinstance(sub, ast.arg)}
        elif isinstance(node, ast.comprehension):
            inner |= {sub.id for sub in ast.walk(node.target) if isinstance(sub, ast.Name)}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "masked_fill":
            mask = argument(node, 0 if attr_of_dotted(node.func, aliases.torch) is None else 1, "mask")
            if isinstance(mask, ast.Name):
                found.add(mask.id)
    return found - inner


def detect_function_library(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    aliases: LibAliases,
    observed_libs: set[str],
    likely_libs: Set[str] = frozenset(),
    *,
    is_nn_module_method: bool = False,
    has_own_namespace: bool = False,
) -> str:
    """Choose ``"numpy"``, ``"jax"``, ``"torch"``, ``"mlx"`` or ``"array-api-strict"`` for ``fn``.

    A function with an Array API namespace of its own (`function_aliases`)
    is portable whatever arrays its callers give it. ``likely_libs`` are the
    libraries of arguments that were not read: ``f(jnp.tanh(xs))``. They
    count where the body calls no library.
    """
    if has_own_namespace:
        return ARRAY_API
    if (annotated := _annotated_library(fn, aliases)) is not None:
        return annotated
    if len(observed_libs) == 1:
        return next(iter(observed_libs))
    if is_nn_module_method:
        # A module class subclasses `mlx.nn.Module` where the file imports MLX and not PyTorch.
        mlx = aliases.mx is not None or aliases.mlx_nn is not None
        has_torch = aliases.torch is not None or aliases.torch_f is not None
        if mlx and not has_torch:
            return "mlx"
        if not mlx:
            return "torch"
    for dec in fn.decorator_list:
        # `@jax.jit`, `@jax.jit(static_argnums=1)` and `@partial(jax.jit, static_argnums=1)`.
        if aliases.jax is not None and any(is_dotted_attr(sub, aliases.jax, "jit") for sub in ast.walk(dec)):
            return "jax"
        if aliases.mx is not None and attr_of_dotted(dec, aliases.mx) == "compile":
            return "mlx"

    votes: set[str] = set()
    # `device: torch.device` says nothing where another parameter is annotated as a NumPy array.
    annotated = bool(_parameter_libraries(fn, aliases))
    parts = [fn.args.defaults, fn.args.kw_defaults, fn.body, fn.decorator_list] if annotated else [[fn]]
    for node in (node for part in parts for sub in part if sub is not None for node in ast.walk(sub)):
        if isinstance(node, ast.Attribute):
            if attr_of_dotted(node, aliases.jnp) is not None:
                votes.add("jax")
            elif aliases.jax is not None and (
                is_dotted_attr(node.value, aliases.jax, "nn")
                or is_dotted_attr(node.value, aliases.jax, "random")
            ):
                votes.add("jax")
            elif attr_of_dotted(node, aliases.torch) is not None or attr_of_dotted(node, aliases.torch_f) is not None:
                votes.add("torch")
            elif attr_of_dotted(node, aliases.mx) is not None or attr_of_dotted(node, aliases.mlx_nn) is not None:
                votes.add("mlx")
            elif attr_of_dotted(node, aliases.xp) is not None:
                votes.add(ARRAY_API)
            elif attr_of_dotted(node, aliases.np) is not None:
                votes.add("numpy")
            elif node.attr in ("view", "permute", "unsqueeze", "flatten", "contiguous", "detach"):
                if aliases.torch is not None:
                    votes.add("torch")
        elif isinstance(node, ast.keyword) and node.arg in ("dim", "keepdim"):
            if aliases.torch is not None:
                votes.add("torch")

    if len(votes) == 1:
        return next(iter(votes))
    if is_nn_module_method:
        if "mlx" in votes and "torch" not in votes:
            return "mlx"
        if fn.name == "__call__" and "torch" not in votes:
            return "mlx"
        return "torch"
    if not votes and ARRAY_API in observed_libs:
        # A portable function calls it, and its body fits any array. The
        # heads of `numty.array_api` take a NumPy caller's arrays too.
        return ARRAY_API
    if "torch" in votes and "numpy" not in votes:
        return "torch"
    if "jax" in votes and "numpy" not in votes:
        return "jax"
    if "mlx" in votes and "numpy" not in votes:
        return "mlx"
    if ARRAY_API in votes and "numpy" not in votes:
        return ARRAY_API
    if not votes and len(likely_libs) == 1:
        return next(iter(likely_libs))
    return aliases.default_library()
