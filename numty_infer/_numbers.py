"""Which expressions of a function are plain numbers.

``x - s`` has the shape of ``x`` only when ``s`` is a number. A name whose
value the lowering did not follow can hold an array, so it is not one.
"""
from __future__ import annotations

import ast
from collections.abc import Callable, Container, Iterable, Mapping

from ._bindings import bound_names, value_bindings
from ._dialects import LibAliases, attr_of_dotted, dtype_from_expr
from ._dtypes import PYTHON_NUMBERS
from ._ir import UNKNOWN_DTYPE, VALID_DTYPES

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
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
# Annotations of parameters that hold something else than one number.
_NOT_NUMBERS = frozenset({
    "ndarray", "NDArray", "Array", "ArrayLike", "Tensor", "LooseArray", "array", "list", "List", "tuple", "Tuple",
    "Sequence", "Iterable", "Collection", "dict", "Dict", "Mapping", "set", "Set", "str", "bytes", "Callable",
})


def number_kind(node: ast.AST | None, name_kind: Callable[[str], str | None], aliases: LibAliases) -> str | None:
    """What number ``node`` is, None when it can be something else.

    A kind is the type of a Python number, or the head of a NumPy number.
    ``name_kind`` gives the kind of a name.
    """

    def kind(node: ast.AST | None) -> str | None:
        return number_kind(node, name_kind, aliases)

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
        return _call_kind(node, kind, aliases)
    return None


def _call_kind(
    call: ast.Call, kind: Callable[[ast.AST | None], str | None], aliases: LibAliases
) -> str | None:
    given = [kind(arg) for arg in call.args]
    numbers = bool(given) and None not in given
    if isinstance(call.func, ast.Name):
        name = call.func.id
        if name in _BUILTINS:
            return _BUILTINS[name]
        if name in ("abs", "min", "max", "round", "pow") and numbers and not call.keywords:
            return _either(given)
        return None
    if not isinstance(call.func, ast.Attribute):
        return None
    name = call.func.attr
    if isinstance(call.func.value, ast.Name) and call.func.value.id == "math":
        return "int" if name in ("floor", "ceil", "gcd", "prod", "comb", "isqrt") else "float"
    if name in ("item", "numel", "dim") and not call.args:
        return "number" if name == "item" else "int"
    if name == "size" and len(call.args) == 1:
        return "int"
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
    return UNKNOWN_DTYPE if name in _REDUCTIONS and len(call.args) == 1 and only_type else None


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
    if len(found) == 1:
        return found.pop()
    return "number" if found <= PYTHON_NUMBERS else UNKNOWN_DTYPE


def module_numbers(tree: ast.Module, aliases: LibAliases) -> Mapping[str, str]:
    """The module-level names that hold a number, whichever statement binds them."""
    found: dict[str, str | None] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import)):
            continue
        for name, value in value_bindings(stmt):
            kind = number_kind(value, found.get, aliases)
            found[name] = _either([kind, found[name]]) if name in found else kind
    return {name: kind for name, kind in found.items() if kind is not None}


class Numbers:
    """The names of one function that hold numbers, as the lowering walks through its statements."""

    def __init__(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, aliases: LibAliases) -> None:
        self.aliases = aliases
        args = fn.args
        self.kinds: dict[str, str] = {}
        self.unknown = {arg.arg for arg in (args.vararg, args.kwarg) if arg is not None}
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            kind = _parameter_kind(arg.annotation)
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
        new.kinds, new.unknown = dict(self.kinds), set(self.unknown)
        return new

    def bind(self, name: str, kind: str | None) -> None:
        """``name`` now holds a number of the given kind, or something not known."""
        self.kinds.pop(name, None)
        self.unknown.discard(name)
        if kind is None:
            self.unknown.add(name)
        else:
            self.kinds[name] = kind

    def kind(self, node: ast.AST | None, arrays: Container[str], sizes: Container[str]) -> str | None:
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

        return number_kind(node, name_kind, self.aliases)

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
            others = _Without(arrays, names)
            kinds = [(name, self.kind(value, others, sizes)) for name, value in values]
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


def _parameter_kind(annotation: ast.expr | None) -> str | None:
    """The kind of number a parameter is taken for, None when its annotation says that it is something else."""
    if annotation is None:
        return "number"
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return "number"
    if isinstance(annotation, ast.Name) and annotation.id in ("int", "float", "bool", "complex"):
        return "number" if annotation.id == "complex" else annotation.id
    names = {
        sub.id if isinstance(sub, ast.Name) else sub.attr
        for sub in ast.walk(annotation) if isinstance(sub, (ast.Name, ast.Attribute))
    }
    return None if names & (_NOT_NUMBERS | VALID_DTYPES) else "number"
