"""Which expressions of a function are plain numbers.

``x - s`` has the shape of ``x`` only when ``s`` is a number. A name whose
value the lowering did not follow can hold an array, so it is not one.
"""
from __future__ import annotations

import ast
from collections.abc import Callable, Container, Iterable, Iterator, Mapping

from shaperules.cases import Condition

from ._bindings import bound_names, default_values, in_scope, value_bindings
from ._dialects import LibAliases, attr_of_dotted, dtype_from_expr
from ._dtypes import JAX_FLOAT, PYTHON_NUMBERS
from ._ir import UNKNOWN_DTYPE

_CONSTANTS = frozenset({"pi", "e", "inf", "nan", "euler_gamma", "tau"})
_BUILTINS = {"float": "float", "int": "int", "bool": "bool", "len": "int", "complex": "complex"}
_COUNTS = frozenset({"ndim", "size", "itemsize", "nbytes"})
_REDUCTIONS = frozenset({
    "sum", "prod", "mean", "std", "var", "min", "max", "amin", "amax", "any", "all", "median", "ptp", "argmax",
    "argmin", "count_nonzero", "nansum", "nanprod", "nanmean", "nanstd", "nanvar", "nanmin", "nanmax", "nanmedian",
})
_FUNCTIONS = frozenset({
    "sqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "sinh", "cosh", "tanh",
    "arcsin", "arccos", "arctan", "arctan2", "hypot", "cbrt", "deg2rad", "rad2deg", "power", "maximum", "minimum",
    "abs", "floor", "ceil", "square",
})
# Functions whose argument is an array in practice.
_ARRAY_FUNCTIONS = _REDUCTIONS | {
    "concatenate", "concat", "cat", "stack", "vstack", "hstack", "column_stack", "dot", "matmul", "einsum", "inner",
    "outer", "tensordot", "sort", "argsort", "cumsum", "cumprod", "diff", "transpose", "reshape", "ravel", "squeeze",
    "expand_dims", "unsqueeze", "swapaxes", "moveaxis", "tile", "repeat", "take", "diag", "trace", "norm", "asarray",
    "broadcast_to", "atleast_1d", "atleast_2d", "from_numpy", "as_tensor",
}
_MATH_INTS = frozenset({"floor", "ceil", "trunc", "gcd", "lcm", "comb", "perm", "factorial", "isqrt"})
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
# The names that the annotation of a number can have in it.
_NUMBER_TYPES = {
    "int": "int", "float": "float", "bool": "bool", "complex": "complex", "Integral": "int", "Real": "number",
    "Number": "number", "SupportsFloat": "number", "SupportsInt": "number", "SupportsIndex": "int",
}
_TYPE_WORDS = frozenset({"Optional", "Union", "Final", "Annotated", "typing", "t", "numbers"})


def number_kind(
    node: ast.AST | None,
    name_kind: Callable[[str], str | None],
    aliases: LibAliases,
    reduced_kind: Callable[[str, ast.expr], str] = lambda name, array: UNKNOWN_DTYPE,
) -> str | None:
    """What number ``node`` is, None when it can be something else.

    A kind is the type of a Python number, or the head of a NumPy number.
    With ``|`` it has one of some kinds. ``name_kind`` gives the kind of a
    name, ``reduced_kind`` the head of ``np.max(x)`` and ``x.max()``.
    """

    def kind(node: ast.AST | None) -> str | None:
        return number_kind(node, name_kind, aliases, reduced_kind)

    if isinstance(node, ast.Constant):
        name = type(node.value).__name__
        return name if name in PYTHON_NUMBERS else None
    if isinstance(node, ast.Name):
        return name_kind(node.id)
    if isinstance(node, ast.UnaryOp):
        return "bool" if isinstance(node.op, ast.Not) else kind(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC):
        found = _combined(kind(node.left), kind(node.right))
        if isinstance(node.op, ast.Pow) and found == "int":
            return "number"  # `2 ** -1` is a float
        return "float" if isinstance(node.op, ast.Div) and found in ("bool", "int") else found
    if isinstance(node, ast.Compare):
        given = [kind(part) for part in (node.left, *node.comparators)]
        return None if None in given else "bool"
    if isinstance(node, ast.IfExp):
        return _either([kind(node.body), kind(node.orelse)])
    if isinstance(node, ast.Subscript):
        of_shape = isinstance(node.value, ast.Attribute) and node.value.attr == "shape"
        return "int" if of_shape and not isinstance(node.slice, ast.Slice) else None
    if isinstance(node, ast.Attribute):
        if node.attr in _CONSTANTS and isinstance(node.value, ast.Name):
            return "float" if node.value.id in {"math", aliases.np, aliases.jnp, aliases.torch, aliases.mx} else None
        if node.attr in ("eps", "tiny", "max", "min") and isinstance(node.value, ast.Call):
            called = getattr(node.value.func, "attr", None)
            return UNKNOWN_DTYPE if called == "finfo" else "int" if called == "iinfo" else None
        return "int" if node.attr in _COUNTS else None
    if isinstance(node, ast.Call):
        return _call_kind(node, kind, aliases, reduced_kind)
    return None


def _call_kind(
    call: ast.Call,
    kind: Callable[[ast.AST | None], str | None],
    aliases: LibAliases,
    reduced_kind: Callable[[str, ast.expr], str],
) -> str | None:
    given = [kind(arg) for arg in call.args]
    numbers = bool(given) and None not in given
    if isinstance(call.func, ast.Name):
        name = call.func.id
        if name in _BUILTINS:
            return _BUILTINS[name]
        if not numbers or call.keywords:
            return None
        if name == "round" and len(given) == 1:
            return "int"
        if name == "pow":
            found = _combined(given[0], given[1]) if len(given) == 2 else "int"
            return "number" if found == "int" and len(given) == 2 else found
        return _either(given) if name in ("abs", "min", "max", "round") else None
    if not isinstance(call.func, ast.Attribute):
        return None
    name = call.func.attr
    if isinstance(call.func.value, ast.Name) and call.func.value.id == "math":
        if name in ("prod", "sumprod"):
            return "number"
        if name in ("frexp", "modf"):
            return None  # a tuple
        return "int" if name in _MATH_INTS else "bool" if name.startswith("is") else "float"
    if name in ("item", "numel", "dim") and not call.args:
        return "number" if name == "item" else "int"
    if name == "size" and len(call.args) == 1:
        return "int"
    if numbers and len(given) == 1 and {kw.arg for kw in call.keywords} <= {"dtype", "device"}:
        # `xp.asarray(0.0, dtype=d.dtype)` has no axes, whatever type it has.
        makes_array = [attr_of_dotted(call.func, module) for module in (aliases.xp, aliases.jnp, aliases.torch)]
        if call.keywords:
            return UNKNOWN_DTYPE if {"asarray", "array", "tensor"} & set(makes_array) else None
        if makes_array[-1] == "tensor":
            return given[0]
        if makes_array[0] == "asarray":
            return UNKNOWN_DTYPE
        jax_function = attr_of_dotted(call.func, aliases.jnp)
        if jax_function in _FUNCTIONS and given[0] in ("bool", "int", "float"):
            return JAX_FLOAT if jax_function not in ("abs", "square", "floor", "ceil") else UNKNOWN_DTYPE
        if jax_function in ("array", "asarray") or (jax_function and dtype_from_expr(call.func, aliases)):
            return UNKNOWN_DTYPE
    if name in _REDUCTIONS and not call.args and not call.keywords and not isinstance(call.func.value, ast.Call):
        return reduced_kind(name, call.func.value)
    if attr_of_dotted(call.func, aliases.np) is None:
        return None
    if name in _FUNCTIONS and numbers and not call.keywords:
        if any(k not in PYTHON_NUMBERS or k == "complex" for k in given if k is not None):
            return UNKNOWN_DTYPE
        same = name in ("power", "maximum", "minimum", "abs", "floor", "ceil", "square")
        return UNKNOWN_DTYPE if same and set(given) != {"float"} else "F64"
    if numbers and len(given) == 1 and (head := dtype_from_expr(call.func, aliases)) is not None:
        return head  # `np.float32(2)`
    only_type = all(keyword.arg == "dtype" for keyword in call.keywords)
    if name not in _REDUCTIONS or len(call.args) != 1 or not only_type:
        return None
    return UNKNOWN_DTYPE if call.keywords else reduced_kind(name, call.args[0])


def _combined(a: str | None, b: str | None) -> str | None:
    """The kind of ``a + b``."""
    if a is None or b is None:
        return None
    order = ("bool", "int", "float", "complex")
    if a in order and b in order:
        return "int" if a == b == "bool" else max(a, b, key=order.index)
    if a in PYTHON_NUMBERS and b in PYTHON_NUMBERS:
        return "number"
    head, other = (b, a) if a in PYTHON_NUMBERS else (a, b)
    return "F64" if head == "F64" and other in ("bool", "int", "float", "number", "F64", "F32") else UNKNOWN_DTYPE


def _either(kinds: Iterable[str | None]) -> str | None:
    """The kind of a value that has one of ``kinds``."""
    found = set(kinds)
    if None in found or not found:
        return None
    found = {part for kind in found if kind is not None for part in kind.split("|")}
    if len(found) == 1:
        return found.pop()
    if found <= PYTHON_NUMBERS:
        return "number"
    return UNKNOWN_DTYPE if UNKNOWN_DTYPE in found else "|".join(sorted(found))


def module_numbers(tree: ast.Module, aliases: LibAliases) -> Mapping[str, str]:
    """The module-level names that hold a number, whichever statement binds them."""
    found: dict[str, str | None] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        values = [(name, number_kind(value, found.get, aliases)) for name, value in value_bindings(stmt)]
        for sub in in_scope(stmt):
            if isinstance(sub, ast.Import):
                values += [(alias.asname or alias.name.split(".")[0], None) for alias in sub.names]
            elif isinstance(sub, ast.ImportFrom):
                known = sub.level == 0 and sub.module in ("math", "numpy")
                values += [
                    (alias.asname or alias.name, "float" if known and alias.name in _CONSTANTS else None)
                    for alias in sub.names
                ]
        for name, kind in values:
            found[name] = _either([kind, found[name]]) if name in found else kind
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Global):
            found |= dict.fromkeys(sub.names)  # a function can give it another value
    return {name: kind for name, kind in found.items() if kind is not None}


def annotated_numbers(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases
) -> Iterator[tuple[str, str | None]]:
    """The parameters of ``fn`` with the kind of number that their annotation states, None for another parameter."""
    types = dict(aliases.number_types)
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        yield arg.arg, _type_kind(arg.annotation, types, aliases)


def number_types(tree: ast.Module) -> Mapping[str, str | None]:
    """What number the module-level names stand for as a type: ``N = TypeVar("N", bound=int)``.

    The value is None for a name that stands for something else.
    """
    found: dict[str, str | None] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module not in ("numbers", "typing", "typing_extensions"):
            found |= dict.fromkeys(alias.asname or alias.name for alias in stmt.names)
        elif isinstance(stmt, ast.ClassDef):
            found[stmt.name] = None
        for name, value in value_bindings(stmt) if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else ():
            if isinstance(value, ast.Call):
                called = value.func.attr if isinstance(value.func, ast.Attribute) else getattr(value.func, "id", None)
                bound = next((kw.value for kw in value.keywords if kw.arg == "bound"), None)
                if called == "NewType" and len(value.args) == 2:
                    bound = value.args[1]
                value = bound if called in ("TypeVar", "NewType") else None
            kind = None if value is None else _type_kind(value, found)
            found[name] = kind
        if isinstance(stmt, ast.TypeAlias):
            found[stmt.name.id] = _type_kind(stmt.value, found)
    return found


class Numbers:
    """The names of one function that hold numbers, as the lowering walks through its statements."""

    def __init__(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases) -> None:
        self.aliases = aliases
        args = fn.args
        self.kinds: dict[str, str] = {}
        self.tests: dict[str, Condition] = {}  # what a name with the result of a test says about the sizes
        self.unknown = {arg.arg for arg in (args.vararg, args.kwarg) if arg is not None}
        types: dict[str, str | None] = dict(aliases.number_types)
        for param in getattr(fn, "type_params", ()):
            types[param.name] = _type_kind(getattr(param, "bound", None), types)
        defaults = dict(default_values(fn))
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            if arg.annotation is not None:
                kind = _type_kind(arg.annotation, types, aliases)
            elif arg.arg in defaults and number_kind(defaults[arg.arg], aliases.numbers.get, aliases) is None:
                kind = None  # `w=np.ones(3)`, and `w=None` for an optional array
            else:
                kind = None if _used_as_array(fn, arg.arg) else "number"
            if kind is None:
                self.unknown.add(arg.arg)
            else:
                self.kinds[arg.arg] = kind
        # A name that the function binds anywhere never means the name of the module.
        self.local = {*self.kinds, *self.unknown, *(name for stmt in fn.body for name in bound_names(stmt))}

    def copy(self) -> Numbers:
        """The same names, for a block that other statements do not follow."""
        new = object.__new__(Numbers)
        new.aliases, new.local = self.aliases, self.local
        new.kinds, new.unknown, new.tests = dict(self.kinds), set(self.unknown), dict(self.tests)
        return new

    def bind(self, name: str, kind: str | None) -> None:
        """``name`` now holds a number of the given kind, or something not known."""
        self.kinds.pop(name, None)
        self.tests.pop(name, None)
        self.unknown.discard(name)
        if kind is None:
            self.unknown.add(name)
        else:
            self.kinds[name] = kind

    def kind(
        self,
        node: ast.AST | None,
        arrays: Container[str],
        sizes: Container[str],
        reduced_kind: Callable[[str, ast.expr], str] = lambda name, array: UNKNOWN_DTYPE,
    ) -> str | None:
        """What number ``node`` is. ``arrays`` and ``sizes`` are the names known to hold those."""

        def name_kind(name: str) -> str | None:
            if name in arrays:
                return None
            if name in sizes:
                return "int"
            if name in self.unknown:
                return None
            if name in self.local:
                return self.kinds.get(name)
            return self.aliases.numbers.get(name)

        return number_kind(node, name_kind, self.aliases, reduced_kind)

    def after(self, stmt: ast.stmt, arrays: Container[str], sizes: Container[str]) -> set[str]:
        """Read a statement with blocks in it, and return the names that hold a number whichever way it ran."""
        values = value_bindings(stmt)
        names = {name for name, _ in values}
        before = {name: self.kinds.get(name) for name in names if name in self.kinds}
        was_other = {name for name in names if name in arrays or (name in self.unknown and name not in sizes)}
        # Take every name for a number, and drop those with another value until none is left to drop.
        found: dict[str, str | None] = {name: before.get(name, "number") for name in names - was_other}
        while True:
            for name in names:
                if name in found:
                    self.bind(name, found[name])
                else:
                    self.bind(name, None)
            # The names also held something before, which a later round of a loop does not see.
            arrays_left, sizes_left = _Without(arrays, names), _Without(sizes, names)
            kinds = [(name, self.kind(value, arrays_left, sizes_left)) for name, value in values]
            bad = {name for name, kind in kinds if kind is None} & set(found)
            if not bad:
                break
            for name in bad:
                del found[name]
        for name in found:
            given = [kind for other, kind in kinds if other == name]
            if name in before or name in sizes:
                given.append(before.get(name, "int"))
            self.bind(name, _either(given))
        return set(found)


class _Without:
    """The names in one collection that are not in another."""

    def __init__(self, names: Container[str], other: Container[str]) -> None:
        self.names, self.other = names, other

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.names and name not in self.other


def _type_kind(
    annotation: ast.expr | None, types: Mapping[str, str | None], aliases: LibAliases | None = None
) -> str | None:
    """The kind of number that ``annotation`` stands for, None when it can stand for something else."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    if annotation is None:
        return None
    if isinstance(annotation, ast.Attribute) and aliases is not None:
        if (head := dtype_from_expr(annotation, aliases)) is not None:
            return head  # `np.float32`
        if attr_of_dotted(annotation, aliases.np) in ("floating", "integer", "number"):
            return UNKNOWN_DTYPE
    if isinstance(annotation, ast.Subscript):
        name = getattr(annotation.value, "id", None) or getattr(annotation.value, "attr", None)
        if name == "Literal":
            values = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            return _either(type(getattr(value, "value", None)).__name__ for value in values) if all(
                isinstance(value, ast.Constant) and type(value.value).__name__ in PYTHON_NUMBERS for value in values
            ) else None
        if name == "Annotated" and isinstance(annotation.slice, ast.Tuple):
            return _type_kind(annotation.slice.elts[0], types, aliases)
    kinds: list[str | None] = []
    for sub in ast.walk(annotation):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            kinds.append(_type_kind(sub, types, aliases))  # `Union[float, "np.ndarray"]`
        elif isinstance(sub, (ast.Name, ast.Attribute)):
            word = sub.id if isinstance(sub, ast.Name) else sub.attr
            if word not in _TYPE_WORDS:
                kinds.append(types[word] if word in types else _NUMBER_TYPES.get(word))
    return _either(kinds)


def _used_as_array(fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    """Whether ``fn`` does something with its parameter ``name`` that a number does not take."""

    def is_it(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id == name

    for sub in ast.walk(fn):
        if isinstance(sub, (ast.Attribute, ast.Subscript)) and is_it(sub.value):
            return True
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult) and (is_it(sub.left) or is_it(sub.right)):
            return True
        if isinstance(sub, (ast.For, ast.AsyncFor, ast.comprehension)) and is_it(sub.iter):
            return True
        if not isinstance(sub, ast.Call) or not sub.args:
            continue
        called = getattr(sub.func, "id", None)
        if called == "isinstance" and is_it(sub.args[0]):
            kinds = {part.id for part in ast.walk(sub.args[-1]) if isinstance(part, ast.Name)}
            if not kinds <= set(_NUMBER_TYPES):
                return True
        given = [part for arg in sub.args for part in (arg.elts if isinstance(arg, (ast.List, ast.Tuple)) else [arg])]
        if called in ("len", "enumerate", "zip", "iter", "list", "sum", "sorted") and any(map(is_it, given)):
            return True
        if isinstance(sub.func, ast.Attribute) and sub.func.attr in _ARRAY_FUNCTIONS and any(map(is_it, given)):
            return True
    return False
