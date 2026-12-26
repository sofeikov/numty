"""Which sizes the parts of a body that are not followed can need equal.

``p[np.arange(len(y)), y]`` takes a ``y`` as long as ``p``. Two names say that
two sizes differ, so a file with ``p: F64["n m"], y: I64[k]`` would get a report
on right code. There is one rule for an operation, a branch, a loop and a call
of an unknown function. Two sizes that such a part uses together get two names
only when a call of the function shows that they differ. Otherwise one of them
gets ``int``.
"""
from __future__ import annotations

import ast
import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass

from shaperules import AnyDim, Dim

from ._bindings import in_scope, run_by_all

# What can need equal sizes of the arrays in it. An assignment to `x[key]` can too.
OPERATIONS = (ast.BinOp, ast.Compare, ast.Subscript, ast.Call, ast.AugAssign)

_SHAPES = frozenset({"shape", "ndim", "dtype", "size", "device"})
_TURNED = frozenset({
    "T", "mT", "H", "mH", "t", "transpose", "permute", "permute_dims", "swapaxes", "moveaxis", "matrix_transpose",
    "pinv",
})
_PRODUCTS = frozenset({"dot", "matmul", "mm", "bmm", "einsum", "tensordot", "inner", "vdot", "solve"})
# These take arrays of any two sizes.
_FREE = frozenset({"outer", "kron", "meshgrid", "print"})
# These take a square matrix only, as the first argument.
_SQUARE = frozenset({
    "inv", "det", "slogdet", "cholesky", "eig", "eigh", "eigvals", "eigvalsh", "solve", "expm", "logm", "sqrtm",
    "matrix_power", "matrix_exp", "cho_factor",
})
_RESIZED = frozenset({
    "diff", "pad", "reshape", "view", "flatten", "ravel", "concatenate", "concat", "cat", "hstack", "vstack",
    "append", "block", "delete", "insert", "tile", "repeat", "repeat_interleave", "convolve", "correlate",
})
_CREATED = frozenset({"ones", "zeros", "empty", "full", "eye", "identity", "arange", "linspace", "array", "asarray"})
_TOTALS = frozenset({"sum", "mean", "max", "min", "amax", "amin", "prod", "std", "var", "any", "all", "item", "norm"})

# What the value of a name is made of is a set of parameters, and of these marks. `#x` is a size of `x`.
# `!fixed` is an array whose last two axes have one size that the source states, as `np.eye(3)`.
_TURN, _GRAM, _MADE, _RESIZE, _FIXED = _MARKS = "!turned", "!gram", "!made", "!resized", "!fixed"


@dataclass(frozen=True, slots=True)
class Together:
    """Two parameters whose arrays a part that is not followed uses together.

    ``second`` is ``first`` for an array that meets its own transpose, and
    None for an array such as ``np.eye(3)``, which makes the last two axes equal.
    """

    first: str
    second: str | None
    # Whether each call runs the part with these sizes, so that a call can show that they differ.
    in_each_call: bool
    # Whether the sizes seem to differ when no call gives them: `x[np.arange(n)]` for a size `n` of `x`.
    seem_apart: bool = False


@dataclass(frozen=True, slots=True)
class _Use:
    """A name in an expression, and what the expression gets of the arrays and of the sizes in its value.

    It is an "array" or a "size", or an array "made" with a size, as ``np.ones(n)``.
    """

    name: str
    arrays: str | None = "array"
    sizes: str | None = "size"

    def of(self, made_of: Mapping[str, Set[str]]) -> Iterator[str]:
        for source in made_of.get(self.name, ()):
            is_size = source.startswith("#")
            given = self.sizes if is_size else self.arrays
            if given is not None:
                yield "#" * (given == "size") + source.lstrip("#")
            if given == "made":
                yield _MADE


def running(body: Sequence[ast.stmt], given: str | None = None) -> dict[int, str | None]:
    """The ids of what runs in each call, with the parameter that the call must give for it, or None.

    A loop counts as run. So does ``if w is not None: ...`` for a call that gives ``w``.
    """
    found: dict[int, str | None] = {}
    for node, name in run_by_all(body):
        if given is not None and name not in (None, given):
            continue
        found[id(node)] = name = given if name is None else name
        inside: list[ast.stmt] = []
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            if not any(isinstance(sub, (ast.Break, ast.Continue)) for sub in in_scope(node)):
                inside = node.body
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if not any(generator.ifs for generator in node.generators):
                parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                inside = [ast.Expr(part) for part in (*parts, *(gen.iter for gen in node.generators))]
        elif isinstance(node, ast.If) and (checked := _not_none(node.test)) is not None and name in (None, checked):
            inside, name = node.body, checked
        found.update({key: value for key, value in running(inside, name).items() if key not in found})
    return found


def _not_none(test: ast.expr) -> str | None:
    """The name ``w`` in ``w is not None``."""
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and isinstance(test.ops[0], ast.IsNot):
        other = test.comparators[0]
        return test.left.id if len(test.ops) == 1 and isinstance(other, ast.Constant) and other.value is None else None
    return None


def used_together(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    unread: Iterable[tuple[ast.AST, bool, str | None]],
    params: Sequence[str],
    is_number: Callable[[ast.AST], bool],
) -> tuple[Together, ...]:
    """The pairs of ``params`` in the operations ``unread`` of ``fn``, each once.

    An operation comes with whether each call runs it, and the parameter that the call must give for that.
    """
    order = {name: i for i, name in enumerate(params)}
    found: dict[tuple[str, str | None], Together] = {}

    def add(first: str, second: str | None, in_each_call: bool, seem_apart: bool = False) -> None:
        if second is not None and order[first] > order[second]:
            first, second = second, first
        known = found.get((first, second), Together(first, second, True, True))
        found[first, second] = Together(
            first, second, known.in_each_call and in_each_call, known.seem_apart and seem_apart
        )

    made_of: dict[str, set[str]] | None = None
    for node, runs, given in unread:
        if made_of is None:
            made_of = values_of_names(fn, params, is_number)
        uses = [_uses(part, is_number) for part in _sides(node)]
        sides = [{source for use in found_in for source in use.of(made_of)} for found_in in uses]
        shown = runs and not any(_RESIZE in side for side in sides)
        for (left, of_left), (right, of_right) in itertools.combinations(zip(uses, sides), 2):
            for first, second in itertools.product(params, params):
                if first in of_left and second in of_right:
                    seen = shown and given in (None, first, second)
                    # `x @ x.T + np.eye(n)` takes `np.eye(n)` for one axis of `x` only.
                    from_size = first == second and any(_only_sizes(side, made_of) for side in (left, right))
                    if first != second or (not from_size and _turns(node, left, right, of_left, of_right)):
                        add(first, second, seen)
                    elif _MADE in of_left | of_right and set(left) != set(right):
                        add(first, first, True, True)
            by_axis = isinstance(node, (ast.BinOp, ast.Compare, ast.AugAssign)) and not _is_product(node)
            for one, other in ((of_left, of_right), (of_right, of_left)):
                for param in params:
                    if by_axis and _FIXED in one and param in other - one:
                        add(param, None, False)
        if _called(node) in _SQUARE:
            for side in sides[:2]:  # `np.linalg` and the matrix, or the matrix in `x.det()`
                for param in params:
                    if param in side and _GRAM not in side:
                        add(param, param, shown and given in (None, param))
    return tuple(sorted(found.values(), key=lambda pair: (order[pair.first], order.get(pair.second or "", -1))))


def _only_sizes(uses: Iterable[_Use], made_of: Mapping[str, Set[str]]) -> bool:
    """Whether a value is made of sizes and of no array: ``np.eye(n)``."""
    sources = {source for use in uses for source in made_of.get(use.name, ()) if source not in _MARKS}
    return bool(sources) and all(source.startswith("#") for source in sources)


def _turns(node: ast.AST, left: list[_Use], right: list[_Use], of_left: Set[str], of_right: Set[str]) -> bool:
    """Whether ``node`` can bring two axes of one array together: ``x + x.T`` and ``x @ x``, but not ``x @ x.T``."""
    marks = [{_TURN, _GRAM} & side for side in (of_left, of_right)]
    if _is_product(node):
        return not any(_GRAM in side for side in marks) and marks[0] == marks[1]
    names = [{use.name for use in uses} for uses in (left, right)]
    if _TURN in names[0] | names[1]:
        return True
    return names[0] != names[1] and (_TURN in marks[0] | marks[1] or marks[0] != marks[1])


def _is_product(node: ast.AST) -> bool:
    return _called(node) in _PRODUCTS or (
        isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult)
    )


def _is_gram(node: ast.AST) -> bool:
    """``x @ x.T`` or ``x.T @ x``, which takes each ``x``."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)):
        return False
    left, right = ast.unparse(node.left), ast.unparse(node.right)
    return left == f"{right}.T" or right == f"{left}.T"


def _called(node: ast.AST) -> str | None:
    """The last part of the name of the function that ``node`` calls."""
    if not isinstance(node, ast.Call):
        return None
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)


def _sides(node: ast.AST) -> list[ast.AST]:
    """The parts of an operation whose sizes meet in it."""
    parts: list[ast.AST] = []
    if _called(node) in _FREE:
        return []
    if isinstance(node, ast.BinOp):
        parts = [node.left, node.right]
    elif isinstance(node, ast.Compare):
        parts = [node.left, *node.comparators]
    elif isinstance(node, ast.Subscript):
        parts = [node.value, node.slice]
    elif isinstance(node, ast.Call):
        parts = [node.func, *node.args, *(kw.value for kw in node.keywords)]
    elif isinstance(node, ast.AugAssign):
        parts = [node.target, node.value]
    elif isinstance(node, ast.Assign):
        parts = [*(target for target in node.targets if isinstance(target, ast.Subscript)), node.value]
    found: list[ast.AST] = []
    while parts:
        part = parts.pop(0)
        if isinstance(part, (ast.Tuple, ast.List)):
            parts = [*part.elts, *parts]  # `np.stack([a, b])` and `x[rows, y]`
        else:
            found.append(part)
    return found


def _uses(node: ast.AST, is_number: Callable[[ast.AST], bool]) -> list[_Use]:
    """The names in ``node`` that say what its value is made of."""
    if isinstance(node, ast.Name):
        return [_Use(node.id)]
    if isinstance(node, ast.Attribute) and node.attr in _SHAPES:
        return _shape_of(_uses(node.value, is_number))
    name = _called(node)
    if name == "range" and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return []
    parts: list[ast.AST] = list(ast.iter_child_nodes(node))
    if not is_number(node):
        # `x[i + 1]` and `x / (n - 1)` have the sizes of `x` only.
        if isinstance(node, ast.BinOp):
            parts = [part for part in parts if not is_number(part)]
        elif isinstance(node, ast.Subscript):
            index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            parts = [node.value, *(part for part in index if not is_number(part))]
    found = [use for part in parts for use in _uses(part, is_number)]
    if name == "len" and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _shape_of(found)
    if is_number(node) or _is_total(node):  # `x.sum()` has no size of `x`, and `n - 1` is made of a size
        if isinstance(node, ast.BinOp):
            found.append(_Use(_RESIZE, "size"))
        return [
            _Use(use.name, use.arrays if use.arrays == "size" else None, use.sizes if use.sizes == "size" else None)
            for use in found
        ]
    if isinstance(node, ast.Call):  # `np.ones(n)` has the size `n`
        found = [_Use(use.name, "made" if use.arrays == "size" else use.arrays, use.sizes and "made") for use in found]
        if name in _RESIZED:
            found.append(_Use(_RESIZE))
        if name in _CREATED and _is_square(node):
            found.append(_Use(_FIXED))
    if isinstance(node, ast.Subscript) and any(
        isinstance(sub, ast.Slice) and (sub.lower is not None or sub.upper is not None or sub.step is not None)
        for sub in ast.walk(node.slice)
    ):
        found.append(_Use(_RESIZE))
    if isinstance(node, ast.Subscript) or name in _RESIZED or _is_product(node):
        found = [use for use in found if use.name != _FIXED]  # `np.eye(3)[y]` and `x @ np.eye(3)`
    if (name or getattr(node, "attr", None)) in _TURNED:
        found.append(_Use(_TURN))
    if _is_gram(node) or name in ("cov", "corrcoef"):
        found = [use for use in found if use.name != _TURN] + [_Use(_GRAM)]
    return found


def _shape_of(uses: Iterable[_Use]) -> list[_Use]:
    return [_Use(use.name, "size" if use.arrays in ("array", "made") else None, None) for use in uses]


def _is_total(node: ast.AST) -> bool:
    """Whether ``node`` reduces all axes: ``x.sum()``, ``jnp.max(x)``."""
    return (
        isinstance(node, ast.Call) and _called(node) in _TOTALS and isinstance(node.func, ast.Attribute)
        and len(node.args) <= 1 and not node.keywords and not any(isinstance(arg, ast.Constant) for arg in node.args)
    )


def _is_square(call: ast.Call) -> bool:
    """Whether the source gives the last two axes of the array that ``call`` makes one size of more than 1."""
    name, args = _called(call), call.args
    shape: list[ast.expr] = []
    if args and isinstance(args[0], (ast.Tuple, ast.List)) and name in ("ones", "zeros", "empty", "full"):
        shape = args[0].elts
    elif name in ("ones", "zeros", "empty"):
        shape = args  # `torch.ones(3, 3)`
    elif name in ("eye", "identity") and args:
        shape = [args[0], args[1] if len(args) > 1 else args[0]]
    elif name in ("array", "asarray"):
        rows = args[0] if args else None
        while isinstance(rows, (ast.List, ast.Tuple)) and rows.elts:
            shape.append(ast.Constant(len(rows.elts)))
            rows = rows.elts[0]
    sizes = [size.value for size in shape[-2:] if isinstance(size, ast.Constant) and type(size.value) is int]
    return len(sizes) == 2 and sizes[0] == sizes[1] and sizes[0] != 1


def arrays_in(node: ast.AST) -> set[str]:
    """The names in ``node`` whose arrays its value is made of. ``x.shape[0]`` and ``x.sum()`` are made of none."""
    return {use.name for use in _uses(node, _no_number) if use.arrays in ("array", "made")} - {*_MARKS}


def _no_number(node: ast.AST) -> bool:
    return False


def values_of_names(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    params: Iterable[str],
    is_number: Callable[[ast.AST], bool] = _no_number,
) -> dict[str, set[str]]:
    """What the values of each name in ``fn`` are made of: parameters, ``#x`` for a size of ``x``, and marks."""
    made_of: dict[str, set[str]] = {name: {name} for name in (*params, *_MARKS)}
    pairs = [
        ({sub.id for target in targets for sub in _targets(target)}, _uses(value, is_number))
        for node in ast.walk(fn) for targets, value in values_given(node)
    ]
    grown = True
    while grown:
        grown = False
        for targets, uses in pairs:
            found = {source for use in uses for source in use.of(made_of)}
            for name in targets:
                if not found <= made_of.setdefault(name, set()):
                    made_of[name] |= found
                    grown = True
    return made_of


def _targets(target: ast.expr) -> Iterator[ast.Name]:
    """The names that get a value: ``x`` in ``x[i] = ...``, and both in ``x, y = ...``."""
    if isinstance(target, ast.Name):
        yield target
    elif isinstance(target, (ast.Tuple, ast.List)):
        for part in target.elts:
            yield from _targets(part)
    elif isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        yield from _targets(target.value)


def values_given(node: ast.AST) -> list[tuple[list[ast.expr], ast.expr]]:
    """The targets that ``node`` binds and the expression that their values come from."""
    if isinstance(node, ast.Assign):
        return [(node.targets, node.value)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return [] if node.value is None else [([node.target], node.value)]
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        return [([node.target], node.iter)]
    if isinstance(node, ast.withitem):
        return [] if node.optional_vars is None else [([node.optional_vars], node.context_expr)]
    return []


def not_told_apart(
    together: Iterable[Together],
    axes: Mapping[str, Sequence[str]],
    calls: Sequence[Mapping[str, int]],
    names: dict[str, str],
    classes: Iterable[Sequence[str]],
    solved: Mapping[str, Dim],
) -> set[str]:
    """The axes that get ``int``, since nothing shows that they differ from an axis that they meet.

    ``classes`` are the axes that the followed steps make equal. Of two axes the one with no name in the
    body, in ``names``, gives way, then the one that is equal to no other, then the later one.
    """
    members = {axis: group for group in classes for axis in group}
    first = {name: axis for axis, name in reversed(names.items())}  # the first axis of each name
    given_way = {axis for axis, size in solved.items() if isinstance(size, AnyDim)}
    found: set[str] = set()

    def claim(axis: str) -> tuple[bool, bool, bool]:
        """How much says that ``axis`` has a size of its own."""
        group = members[axis]
        return (
            any(m in solved for m in group), any(first.get(names.get(m, "")) == m for m in group), len(group) > 1
        )

    def met(param: str, by: str) -> set[str]:
        """The axes of ``param`` that are equal to an axis of ``by`` already, so that no other one needs to be."""
        return {axis for axis in axes[param] if param != by and any(m in axes[by] for m in members[axis])}

    def differ(pair: Together, one: str, other: str) -> bool:
        """Whether a call shows it. An axis of size 1 can be repeated, so it shows nothing."""
        known = [(call[one], call[other]) for call in calls if one in call and other in call]
        shown = any(a != b and 1 not in (a, b) for a, b in known)
        # With `b, t, d = x.shape` the body itself says that the axes of `x` differ.
        named_apart = pair.first == pair.second and claim(one)[1] and claim(other)[1]
        if pair.seem_apart or named_apart or other in later_met or len(earlier_met) == len(axes[pair.first]):
            return shown or not known
        return shown and pair.in_each_call

    def give_way(*axes: str) -> None:
        for axis in axes:
            found.update(members[axis])
            given_way.update(members[axis])

    for pair in together:
        if pair.second is None:
            # An axis with a name in the body, or that is equal to another one, keeps its name.
            last = axes[pair.first][-2:]
            give_way(*(axis for axis in last if len(last) == 2 and not any(claim(axis))))
            continue
        earlier_met, later_met = met(pair.first, pair.second), met(pair.second, pair.first)
        for axis, other in itertools.product(axes[pair.first], axes[pair.second]):
            mine, others = claim(axis), claim(other)
            if given_way & {axis, other} or members[axis] is members[other] or (mine[0] and others[0]):
                continue
            if not differ(pair, axis, other):
                if mine < others or (mine == others and pair.first == pair.second):  # both for `x + x.T`
                    give_way(axis)
                if mine >= others:
                    give_way(other)
    return found
