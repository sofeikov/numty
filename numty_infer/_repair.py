"""The one edit after which a function returns the shape it declares (issue #597).

``return x / x.sum(axis=-1)`` declared ``(B, N)`` divides ``(B, N)`` by
``(B,)``. The mistake is in the reduction and the error is at the
division. ``shaperules.repair_graph`` works back from the declared shape
through the whole function and finds the edits that make every step fit:
``keepdims=True`` on the sum. This module asks it for the functions that
`_guards` lowers, takes an edit only when it is the only one, and turns
it into a change of the source.

A function is looked at when nothing in it was left out (`_Reader`): it
is straight-line code, every value in it goes into the ``return``, and
every operand has a shape or is known to be a number. No line may depend
on the shape of a local in another way (``assert m.ndim == 1``,
``len(m)``), since an edit changes that shape. `_guards` may read an unknown name in
``x * k`` as a number, since a guard only gets weaker; an edit built on
that guess could be wrong, so here such a function is left alone.

Which edit is the only one:

- An edit that changes more of a step than another one needs to is left
  out: with ``keepdims=True`` alone enough, ``keepdims=True`` and another
  axis is no second answer.
- A ``reshape`` that mixes axes is no edit (`_adapters`). Each axis is
  followed from the parameters through the steps above the edit
  (`_axes_of_values`): what ``x.reshape(b, h * t, d)`` merged is not cut
  into ``(T, H)`` later.
- When no step can be changed and each fits, the pipeline between the
  returned shape and the declared one is taken, at the ``return``.

An edit is applied to the source, the source is lowered again, and the
edit is kept only if the function then fits. `numty_codmod --repairs` is
the command.
"""
from __future__ import annotations

import ast
import copy
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import shaperules as sr
from shaperules import AnyDim, Dim, Run, Shape
from shaperules.adapters import AdapterOp, AdapterStep
from shaperules.chains import Chain, Ref, Step
from shaperules.dims import equal, names, normalize
from shaperules.graph import EdgeEdit, GraphRepair, StepEdit
from shaperules.outcome import UnsupportedArgument

from _numty_source import Edit, Source, splice

from ._adapters import (
    Axes, Part, axes_after, axes_after_step, choose_adapter, contradicts, cuts_closed, has_few_factors, render,
    search_rules, whole_axes, written_axes,
)
from ._chains import _BINARY_BROADCAST_NP_FUNCS, _REDUCTION_NAMES, _int_literal, is_refinable_array_annotation
from ._dialects import (
    ARRAY_API, TORCH_REDUCTION_NAMES, LibAliases, aliases_of_module, attr_of_dotted, function_aliases,
)
from ._guards import (
    FunctionGuard, LoweringTrace, _is_nn_module_class, _is_pure_raise_block, module_head_libraries,
    analyze_function_guard, parse_param_annotation,
)

_MOST_REPAIRS = 256
# What a guard line can read the sizes of an array from.
_SIZE_WORDS = frozenset({"shape", "size", "numel", "nbytes", "strides"})
_VALUE_BUILTINS = frozenset({"isinstance", "bool", "int", "float", "abs", "any", "all", "min", "max", "hasattr"})
_SCALAR_TYPES = frozenset({"int", "float", "bool", "complex"})
_SCALAR_BUILTINS = frozenset({"int", "float", "abs", "min", "max", "round", "len"})
_SCALAR_MATH = frozenset({"sqrt", "log", "log2", "exp", "prod"})
_CONSTANTS = frozenset({"pi", "e", "inf", "nan", "newaxis"})
# Read as a reduction or a unary function by the lowering, but the shape
# depends on more than the axis, or the result is not one array.
_NOT_READ = frozenset({
    "sort", "glu", "type", "percentile", "quantile", "nanpercentile", "nanquantile", "average", "partition",
    "argpartition", "searchsorted", "argwhere", "flatnonzero", "clamp_", "relu_",
})
_KEYWORDS = frozenset({
    "axis", "dim", "axes", "keepdims", "keepdim", "dtype", "ddof", "correction", "unbiased", "a_min", "a_max", "min",
    "max", "copy", "start_dim", "end_dim", "n",
})
_LITERAL_KEYWORDS = frozenset({"axis", "dim", "axes", "keepdims", "keepdim", "start_dim", "end_dim", "n"})
# The functions whose positional arguments may be numbers known by name:
# sizes, and values that no shape depends on.
_SIZE_OR_VALUE_ARGUMENTS = frozenset({
    "reshape", "view", "broadcast_to", "expand", "clip", "clamp", "where", "masked_fill",
}) | _BINARY_BROADCAST_NP_FUNCS


@dataclass(frozen=True, slots=True)
class FunctionRepair:
    """What was found for one function that does not return its declared shape.

    Attributes:
        name: The function, ``Class.method`` for a method.
        lineno: Its first line.
        edits: The change of the source, empty when none was made.
        found: The one edit in words, or each of them when there are more.
        skipped: Why the source was left alone, empty when it was changed.
    """

    name: str
    lineno: int
    edits: tuple[Edit, ...] = ()
    found: tuple[str, ...] = ()
    skipped: str = ""


@dataclass(slots=True)
class _Lowered:
    """A function whose every step on the way to the return is known."""

    fn: ast.FunctionDef
    guard: FunctionGuard
    trace: LoweringTrace
    chain: Chain | None  # None when a parameter is returned as it came
    kept: list[int]  # the function's step behind each step of `chain`
    returned: Ref
    expect: Shape
    namespace: str | None  # the function's name for its Array API namespace
    stated: list[tuple[int, Shape | None]]  # the step of each annotated local, and its shape when that is known

    @property
    def facts(self) -> sr.Facts:
        """No axis is empty: ``x.max(axis=1)`` of an empty one raises, and no edit of a shape changes that."""
        facts = self.trace.facts
        for shape in (*self.guard.param_shapes.values(), self.expect):
            for name in names(shape):
                facts = facts.at_least(name, 1)
        return facts

    @property
    def input_axes(self) -> dict[str, Axes]:
        """The parts of each axis of the parameters, as their annotations write them."""
        annotations = {arg.arg: arg.annotation for arg in _parameters(self.fn)}
        return {name: _annotated(annotations[name], shape) for name, shape in self.guard.param_shapes.items()}

    @property
    def declared_axes(self) -> Axes:
        return _annotated(self.fn.returns, self.expect)

    @property
    def library(self) -> str:
        return self.guard.library

    @property
    def rules(self) -> Any:
        return sr if self.library == "numpy" else sr.library(self.library)

    @property
    def search_rules(self) -> Any:
        """The rules to look for edits with. What they find is checked with `rules`."""
        steps = self.chain.steps if self.chain is not None else ()
        faster = search_rules(self.library)
        return faster if all(step.rule == "ravel" or step.rule in faster.held for step in steps) else self.rules

    def node(self, step: int) -> ast.AST:
        return self.trace.nodes[self.kept[step]]


def repairs_for_source(text: str) -> list[FunctionRepair]:
    """What was found for each top-level function and method that does not return the shape it declares."""
    return [
        repair for name, lowered in _lowered_functions(text) if (repair := _repair(text, name, lowered)) is not None
    ]


def _lowered_functions(text: str) -> Iterator[tuple[str, _Lowered]]:
    tree = ast.parse(text)
    aliases = aliases_of_module(tree)
    head_libs = module_head_libraries(tree)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            found = _lower(stmt, stmt.name, aliases, head_libs)
            if found is not None:
                yield stmt.name, found
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, ast.FunctionDef):
                    name = f"{stmt.name}.{member.name}"
                    found = _lower(member, name, aliases, head_libs, stmt)
                    if found is not None:
                        yield name, found


def _lower(
    fn: ast.FunctionDef,
    name: str,
    aliases: LibAliases,
    head_libs: Mapping[str, str],
    owner: ast.ClassDef | None = None,
) -> _Lowered | None:
    """A function as a chain ending at its return, None when anything on the way is not known."""
    if not _is_straight_line(fn):
        return None
    expect, _ = parse_param_annotation(fn.returns, head_libs)
    if expect is None or not _sizes_only(expect):
        return None
    if owner is not None and any(
        isinstance(d, ast.Name) and d.id == "staticmethod" for d in fn.decorator_list
    ):
        return None
    scalars = _scalars(fn, aliases)
    trace = LoweringTrace(scalars=scalars)
    try:
        guard = analyze_function_guard(
            fn, qualname=name, aliases=aliases, head_libs=head_libs, is_method=owner is not None,
            is_nn_module_method=owner is not None and _is_nn_module_class(owner), trace=trace,
        )
    except UnsupportedArgument:  # a step shaperules cannot take
        return None
    if guard is None or trace.returned is None or not all(map(_sizes_only, guard.param_shapes.values())):
        return None
    if not all(has_few_factors(_dims(shape)) for shape in (*guard.param_shapes.values(), expect)):
        return None  # the search takes too long
    reader = _Reader(trace, aliases, guard)
    if not reader.reads(fn):
        return None
    chain, kept, returned = _pruned(guard.param_shapes, trace.steps, trace.returned)
    if len(kept) < len(trace.steps):
        return None  # an edit could break a step the return does not need
    namespace = function_aliases(fn, aliases).xp
    if guard.library == ARRAY_API and namespace is None:
        return None  # the standard's arrays have no methods to write an edit with
    return _Lowered(fn, guard, trace, chain, kept, returned, expect, namespace, reader.stated)


def _sizes_only(shape: Shape) -> bool:
    return not any(isinstance(size, (Run, AnyDim)) for size in shape)


def _refs(value: Any) -> Iterator[Ref]:
    if isinstance(value, Ref):
        yield value
    elif type(value) in (list, tuple):  # a size is a tuple of its own kind
        for item in value:
            yield from _refs(item)


def _pruned(inputs: Mapping[str, Shape], steps: Sequence[Step], returned: Ref) -> tuple[Chain | None, list[int], Ref]:
    """The steps the returned value is made of, numbered anew."""
    needed: set[int] = set()
    todo = [returned]
    while todo:
        at = todo.pop().to
        if isinstance(at, int) and at not in needed:
            needed.add(at)
            todo.extend(_refs(steps[at].args))
    kept = sorted(needed)
    number = {old: new for new, old in enumerate(kept)}

    def renumbered(value: Any) -> Any:
        if isinstance(value, Ref):
            return Ref(number[value.to]) if isinstance(value.to, int) else value
        if type(value) in (list, tuple):
            return type(value)(renumbered(item) for item in value)
        return value

    chain = None
    if kept:
        chain = Chain(
            inputs=inputs,
            steps=[Step(steps[old].rule, *renumbered(steps[old].args), **dict(steps[old].kwargs)) for old in kept],
        )
    return chain, kept, renumbered(returned)


# ---------------------------------------------------------------------------
# Is everything known?
# ---------------------------------------------------------------------------

def _statements(fn: ast.FunctionDef) -> list[ast.stmt]:
    """The body without a docstring."""
    first = fn.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return fn.body[1:]
    return fn.body


def _is_guard_line(stmt: ast.stmt) -> bool:
    """``assert ...`` or ``if ...: raise``."""
    return isinstance(stmt, ast.Assert) or (
        isinstance(stmt, ast.If) and not stmt.orelse and _is_pure_raise_block(stmt.body)
    )


def _is_straight_line(fn: ast.FunctionDef) -> bool:
    """Assignments and guard lines, then one ``return``."""
    body = _statements(fn)
    return bool(body) and isinstance(body[-1], ast.Return) and all(
        isinstance(stmt, (ast.Assign, ast.AnnAssign)) or _is_guard_line(stmt) for stmt in body[:-1]
    )


def _scalars(fn: ast.FunctionDef, aliases: LibAliases) -> set[int]:
    """The ids of the expressions of a function that are Python numbers, by their spelling alone."""
    names = {
        arg.arg
        for arg in _parameters(fn)
        if _type_name(arg) in _SCALAR_TYPES | _size_names(fn)
    }
    parameters = {arg.arg for arg in _parameters(fn)}
    found: set[int] = set()

    def is_scalar(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            known = isinstance(node.value, (int, float, complex))
        elif isinstance(node, ast.Name):
            known = node.id in names
        elif isinstance(node, ast.UnaryOp):
            known = is_scalar(node.operand)
        elif isinstance(node, ast.BinOp):
            known = all([is_scalar(node.left), is_scalar(node.right)])
        elif isinstance(node, ast.Subscript):
            known = _is_shape(node.value, parameters) and _int_literal(node.slice) is not None
        elif isinstance(node, ast.Attribute):
            root = node.value
            known = node.attr in _CONSTANTS - {"newaxis"} and isinstance(root, ast.Name)
            known = known and root.id in (aliases.np, aliases.jnp, aliases.torch, aliases.mx, "math")
            known = known or (node.attr in ("ndim", "size") and _is_one_of(root, parameters))
        elif isinstance(node, ast.Call) and _is_size_call(node, parameters):
            known = True
        elif isinstance(node, ast.Call) and not node.keywords and node.args:
            given = [is_scalar(arg) for arg in node.args]
            of_shape = _is_one_of(node.func, {"len"}) and _is_one_of(node.args[0], parameters)
            of_module = [attr_of_dotted(node.func, root) for root in (aliases.np, aliases.jnp, "math")]
            known = of_shape or (
                all(given)
                and (
                    (isinstance(node.func, ast.Name) and node.func.id in _SCALAR_BUILTINS)
                    or any(name in _SCALAR_MATH for name in of_module)
                )
            )
        else:
            known = False
        if known:
            found.add(id(node))
        return known

    for stmt in _statements(fn):
        value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return)) else None
        if value is None:
            continue
        for node in _depth_first(value):
            is_scalar(node)
        targets: list[ast.expr] = []
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
        for target in targets:
            items = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
            numbers = _is_shape(value, parameters) if items != [target] else id(value) in found
            for item in items:
                if isinstance(item, ast.Name):
                    (names.add if numbers else names.discard)(item.id)
    return found


def _type_name(arg: ast.arg) -> str | None:
    """The annotation of a parameter when it is one name: ``int``, or a size (``h: H``)."""
    return arg.annotation.id if isinstance(arg.annotation, ast.Name) else None


def _depth_first(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        yield from _depth_first(child)
    yield node


def _parameters(fn: ast.FunctionDef) -> list[ast.arg]:
    return [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]


def _is_one_of(node: ast.AST, names: set[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in names


def _mentions(node: ast.AST, names: set[str]) -> bool:
    return any(_is_one_of(child, names) for child in ast.walk(node))


def _is_shape(node: ast.AST, parameters: set[str]) -> bool:
    """``x.shape`` of a parameter. The shape of a local is no constant: an edit may change it."""
    return isinstance(node, ast.Attribute) and node.attr == "shape" and _is_one_of(node.value, parameters)


def _is_size_call(call: ast.Call, parameters: set[str]) -> bool:
    """``x.size(0)`` or ``x.dim()`` of a parameter, as torch writes them."""
    func = call.func
    if not isinstance(func, ast.Attribute) or call.keywords or not _is_one_of(func.value, parameters):
        return False
    if func.attr == "size":
        return len(call.args) == 1 and _int_literal(call.args[0]) is not None
    return func.attr in ("dim", "numel") and not call.args


def _size_names(fn: ast.FunctionDef) -> set[str]:
    """The names used as sizes in the annotations of the parameters."""
    found: set[str] = set()
    for arg in _parameters(fn):
        if isinstance(arg.annotation, ast.Subscript):
            for node in ast.walk(arg.annotation.slice):
                if isinstance(node, ast.Name):
                    found.add(node.id)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    found.update(re.findall(r"[^\W\d]\w*", node.value))
    return found


def _is_literal(node: ast.expr) -> bool:
    """A number, ``None``, a truth value, or a tuple of numbers."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_int_literal(item) is not None for item in node.elts)
    return isinstance(node, ast.Constant) or _int_literal(node) is not None


class _Reader:
    """Whether the lowering left nothing out of a function, statement by statement."""

    def __init__(self, trace: LoweringTrace, aliases: LibAliases, guard: FunctionGuard) -> None:
        self.trace = trace
        self.aliases = aliases
        self.library = guard.library
        self.shapes = guard.param_shapes
        self.stated: list[tuple[int, Shape | None]] = []

    def reads(self, fn: ast.FunctionDef) -> bool:
        """The body is straight-line code, and the returned value and all it is made of are known."""
        body = _statements(fn)
        parameters = {arg.arg for arg in _parameters(fn)}
        arrays: set[str] = set()
        sizes = {arg.arg for arg in _parameters(fn) if _type_name(arg) in _size_names(fn)}
        for stmt in body[:-1]:
            if isinstance(stmt, (ast.Assert, ast.If)):
                # `assert m.ndim == 1` fails after an edit of `m`.
                if any(_is_one_of(node, arrays) for node in ast.walk(stmt)):
                    return False
                # `assert a.shape == b.shape`: the function can be right for
                # the sizes that pass, and the facts do not say which.
                if stmt.test in self.trace.unread and self.is_about_sizes(stmt.test, parameters, sizes):
                    return False
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, value = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                target, value = stmt.target, stmt.value
                self.state(stmt.annotation, value)
            else:
                return False
            if isinstance(target, (ast.Tuple, ast.List)) and _is_shape(value, parameters):
                bound = {item.id for item in target.elts if isinstance(item, ast.Name)}
                arrays -= bound
            elif isinstance(target, ast.Name) and self.known(value):
                bound = {target.id}
                arrays |= bound
            else:
                return False
            # `_guards` reads `x.shape[0]` as the parameter's size, so a
            # parameter must keep the value it came with.
            if parameters & bound:
                return False
            sizes |= bound - arrays
        last = body[-1]
        return isinstance(last, ast.Return) and last.value is not None and self.known(last.value)

    def state(self, annotation: ast.expr, value: ast.expr) -> None:
        """Note what ``s: F64[N] = value`` says of the step that makes ``value``."""
        ref = self.ref(value)
        if ref is None or not isinstance(ref.to, int) or is_refinable_array_annotation(annotation, self.aliases)[0]:
            return  # `s: np.ndarray` states no shape
        shape, _ = parse_param_annotation(annotation, {})
        self.stated.append((ref.to, shape if shape is not None and _sizes_only(shape) else None))

    def is_about_sizes(self, test: ast.expr, parameters: set[str], sizes: set[str]) -> bool:
        """Whether a test may say something of the sizes of an array.

        ``x.ndim == 2`` and ``np.isfinite(x).all()`` do not. Two arrays in
        one comparison do: ``(a == b).all()`` needs shapes that fit.
        """
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.is_about_sizes(test.operand, parameters, sizes)
        if isinstance(test, ast.BoolOp):
            return any(self.is_about_sizes(value, parameters, sizes) for value in test.values)
        nodes = list(ast.walk(test))
        if any(isinstance(node, ast.Attribute) and node.attr in _SIZE_WORDS for node in nodes):
            return True
        if any(_is_one_of(node, sizes) for node in nodes):
            return True
        shaped = {name for name in parameters if name in self.shapes}
        if sum(_is_one_of(node, shaped) for node in nodes) > 1:
            return True
        return any(
            isinstance(node, ast.Call) and _mentions(node, shaped) and not self.is_value_call(node, shaped)
            for node in nodes
        )

    def is_value_call(self, call: ast.Call, arrays: set[str]) -> bool:
        """A function of the library, a method of an array, or a builtin that reads no size."""
        if isinstance(call.func, ast.Attribute):
            return self.is_static(call.func) or _mentions(call.func.value, arrays)
        return _is_one_of(call.func, set(_VALUE_BUILTINS))

    def ref(self, node: ast.AST) -> Ref | None:
        return self.trace.refs.get(id(node), (node, None))[1]

    def known(self, node: ast.expr) -> bool:
        """Whether an expression is a number, a constant, or an array the chain holds in full."""
        if id(node) in self.trace.scalars or self.is_static(node):
            return True
        if self.ref(node) is None:
            return False
        if isinstance(node, ast.Name):
            return True
        if isinstance(node, ast.UnaryOp):
            return self.known(node.operand)
        if isinstance(node, ast.BinOp):
            return self.known(node.left) and self.known(node.right)
        if isinstance(node, ast.Compare):
            return len(node.comparators) == 1 and self.known(node.left) and self.known(node.comparators[0])
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            return self.known(node.value)
        return isinstance(node, ast.Call) and self.reads_call(node)

    def is_static(self, node: ast.expr) -> bool:
        """A constant, a tuple of numbers, or an attribute of the library (``np.float32``)."""
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(id(item) in self.trace.scalars for item in node.elts)
        roots = (self.aliases.np, self.aliases.jnp, self.aliases.torch, self.aliases.mx)
        return any(attr_of_dotted(node, root) is not None for root in roots)

    def is_dtype(self, node: ast.expr) -> bool:
        return isinstance(node, ast.Attribute) and self.is_static(node)

    def reads_call(self, call: ast.Call) -> bool:
        """Every argument of a call is known and in the step the call became."""
        func = call.func
        if not isinstance(func, ast.Attribute) or func.attr in _NOT_READ:
            return False
        if any(keyword.arg not in _KEYWORDS for keyword in call.keywords):
            return False
        # `_guards` reads an axis it cannot see as no axis.
        if any(keyword.arg in _LITERAL_KEYWORDS and not _is_literal(keyword.value) for keyword in call.keywords):
            return False
        if func.attr not in _SIZE_OR_VALUE_ARGUMENTS and not all(
            self.holds_arrays(arg) or self.is_dtype(arg) or _is_literal(arg) for arg in call.args
        ):
            return False
        operands = self.operands(call)
        method = self.ref(func.value) is not None
        reduction = func.attr in _REDUCTION_NAMES or func.attr in TORCH_REDUCTION_NAMES
        if self.library == "torch" and reduction and func.attr not in TORCH_REDUCTION_NAMES:
            return False  # `x.max(dim=1)` is a pair of tensors
        if reduction and len(call.args) > (1 if method else 2):
            return False  # `x.sum(1, True)`: the lowering reads `keepdim` by its name only
        if func.attr in _BINARY_BROADCAST_NP_FUNCS and len(call.args) > 2:
            return False
        rest = [arg for arg in (*call.args, *(k.value for k in call.keywords)) if not self.holds_arrays(arg)]
        if not all(map(self.known, (*operands, *rest))):
            return False
        result = self.ref(call)
        in_step = [result]
        if result is not None and isinstance(result.to, int):
            in_step.extend(_refs(self.trace.steps[result.to].args))
        return all(self.ref(operand) in in_step for operand in operands)

    def holds_arrays(self, node: ast.expr) -> bool:
        if isinstance(node, (ast.Tuple, ast.List)):
            return any(self.ref(item) is not None for item in node.elts)
        return self.ref(node) is not None

    def operands(self, call: ast.Call) -> list[ast.expr]:
        """The array arguments: the receiver, each argument, and the items of a list of them."""
        found: list[ast.expr] = []
        if isinstance(call.func, ast.Attribute) and self.ref(call.func.value) is not None:
            found.append(call.func.value)
        for arg in (*call.args, *(keyword.value for keyword in call.keywords)):
            if self.holds_arrays(arg):
                found.extend(arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else [arg])
        return found


# ---------------------------------------------------------------------------
# The one edit
# ---------------------------------------------------------------------------

Change = tuple[Any, ...]
"""One changed thing, comparable: a step's argument and its new value, or an adapter on an operand."""

_EITHER_WAY: Change = ("either way",)


def _repair(text: str, name: str, lowered: _Lowered) -> FunctionRepair | None:
    """The outcome for one function, None when it fits already or nothing was found."""
    found = _candidates(lowered)
    if found is None:
        return None  # it fits
    source = Source(text)
    lineno = lowered.fn.lineno
    if all(_added_calls(repair) or _has_other_axis(repair) for repair in found):
        # Where every step runs as it is, the last shape alone is wrong: the change goes to the `return`.
        # shaperules does not list it, and it comes before another axis, which sums other numbers.
        at_return = _output_repair(text, name, lowered, source)
        if not found or (at_return is not None and at_return.edits):
            return at_return
    words = tuple(_words(lowered, repair) for repair in found)
    if len(found) > 1:
        return FunctionRepair(name, lineno, found=words, skipped=f"{len(found)} edits would do")
    edits = _source_edits(lowered, found[0], source)
    fits = edits is not None and _fits_after(text, name, lineno, edits)
    if fits is None:
        return None
    if edits is None or not fits:
        return FunctionRepair(name, lineno, found=words, skipped="make this edit by hand")
    return FunctionRepair(name, lineno, tuple(edits), words)


def _candidates(lowered: _Lowered) -> list[GraphRepair] | None:
    """The smallest edits of the steps, None when the function returns its declared shape as it is."""
    if lowered.chain is None:
        same = lowered.guard.param_shapes[str(lowered.returned.to)]
        return None if _same_shape(same, lowered.expect) else []
    if _fits(lowered, lowered.chain, lowered.expect) is not None:
        return None
    rules = lowered.search_rules
    for count in (1, 2):
        found = rules.repair_graph(
            lowered.chain, expect=lowered.expect, facts=lowered.facts, max_edits=count, max_candidates=_MOST_REPAIRS
        )
        if len(found) >= _MOST_REPAIRS:
            return []
        if rules is not lowered.rules:
            found = [repair for repair in found if _fits(lowered, repair.chain, lowered.expect) is not None]
        changes = [(_changes(lowered, repair), repair) for repair in found if repair.edits]
        sound = [
            (change, repair) for change, repair in changes
            if change is not None and _keeps_annotations(lowered, repair)
        ]
        smallest: dict[frozenset[Change], GraphRepair] = {}
        for change, repair in sorted(sound, key=lambda item: _reshapes(item[1])):
            if not any(other < change for other, _ in sound):
                smallest.setdefault(change, repair)
        if any(_EITHER_WAY in change for change in smallest):
            return []
        kept, sums_others = _likeliest(lowered, list(smallest.values()))
        if sums_others and any(_another_axis_fits(lowered, repair) for repair in kept):
            return []
        if kept:
            return kept
    return []


def _keeps_annotations(lowered: _Lowered, repair: GraphRepair) -> bool:
    """Whether each annotated local still has the shape that its annotation states: ``s: F64[N] = x.sum(axis=1)``."""
    changed = {_place(repair, edit.step if isinstance(edit, StepEdit) else edit.consumer) for edit in repair.edits}
    for i, step in enumerate(repair.chain.steps):
        if any(ref.to in changed for ref in _refs(step.args)):
            changed.add(i)
    return all(
        _place(repair, step) not in changed
        if shape is None
        else _same_shape(_shape_of(repair, Ref(_place(repair, step))), shape)
        for step, shape in lowered.stated
    )


def _reshapes(repair: GraphRepair) -> int:
    """How many ``reshape`` calls the adapters of a repair have: ``squeeze(2)`` says more than ``reshape((N, K))``."""
    adapters = [edit.adapter for edit in repair.edits if isinstance(edit, EdgeEdit)]
    return sum(step.op is AdapterOp.RESHAPE for adapter in adapters for step in adapter.steps)


_AXIS_RULES = frozenset({
    "reduce_shape", "arg_reduce", "cumulative", "concatenate", "stack", "squeeze", "expand_dims", "swapaxes",
    "moveaxis", "transpose",
})
_REDUCES = ("reduce_shape", "arg_reduce", "cumulative")


def _another_axis_fits(lowered: _Lowered, repair: GraphRepair) -> bool:
    """Whether a reduction given another axis by the repair could take a third one as well.

    shaperules' search is bounded, so a repair it does not list may
    still exist. For the axis of a reduction each one is tried.
    """
    for edit in repair.edits:
        if not isinstance(edit, StepEdit) or edit.after.rule not in _REDUCES:
            continue
        rank = _axis_rank(repair, edit) or 0
        used = {_from_front(dict(step.kwargs).get("axis"), rank) for step in (edit.before, edit.after)}
        for axis in set(range(rank)) - used:
            steps = list(repair.chain.steps)
            place = _place(repair, edit.step)
            steps[place] = Step(edit.after.rule, *steps[place].args, **{**dict(steps[place].kwargs), "axis": axis})
            if _fits(lowered, Chain(inputs=repair.chain.inputs, steps=steps), lowered.expect) is not None:
                return True
    return False


def _same_shape(a: Shape, b: Shape) -> bool:
    return len(a) == len(b) and all(
        not isinstance(x, Run) and not isinstance(y, Run) and equal(x, y) for x, y in zip(a, b)
    )


def _fits(lowered: _Lowered, chain: Chain, expect: Shape | None = None) -> GraphRepair | None:
    """A chain as it stands with the shape of each step, None when a step or `expect` is not proven to fit."""
    found = lowered.rules.repair_graph(chain, expect=expect, facts=lowered.facts, allow_insert=False)
    return next((repair for repair in found if not repair.edits), None)


# ---------------------------------------------------------------------------
# Where each axis comes from
# ---------------------------------------------------------------------------

_MOVES_AXES = frozenset({"reshape", "ravel", "transpose", "swapaxes", "moveaxis", "squeeze", "expand_dims"})
_KEEPS_AXES = frozenset({"like", "clip", "cumulative", "partition", "argpartition"})


def _annotated(annotation: ast.expr | None, shape: Shape) -> Axes:
    text = "" if annotation is None else ast.unparse(annotation)
    return written_axes(text, _dims(shape), _size_name)


def _likeliest(lowered: _Lowered, found: Sequence[GraphRepair]) -> tuple[list[GraphRepair], bool]:
    """The repairs to choose from, and whether they make a reduction run over another axis.

    An edit of what is written comes before a call that is added:
    ``keepdims=True`` before ``[:, None]`` on the sum. Another axis sums
    other numbers, and is the answer only when nothing else is. A call
    is not added where a reduction then runs over other axes: a
    ``swapaxes`` on ``x`` changes what a ``mean(axis=0)`` two lines down
    averages, and no shape shows it. Of two edits as few as possible
    are such a call.
    """
    edits = [repair for repair in found if all(isinstance(edit, StepEdit) for edit in repair.edits)]
    same_axes = [repair for repair in edits if not _has_other_axis(repair)]
    if same_axes:
        return same_axes, False
    before = _reduced_axes(lowered, _runs_until(lowered))
    for repair in found:
        if repair not in edits and not _has_other_axis(repair):
            after = _reduced_axes(lowered, repair)
            unknown = after.keys() - before.keys()
            if all(after.get(i, parts) == parts for i, parts in before.items()) and not (
                unknown and _turns_back(lowered, repair)
            ):
                same_axes.append(repair)
    if same_axes:
        fewest = min(map(_added_calls, same_axes))
        return [repair for repair in same_axes if _added_calls(repair) == fewest], False
    # A larger tuple or `axis=None` leaves a smaller result, which can fit only because it broadcasts.
    return [repair for repair in edits if not _reduces_more(repair)] or edits, True


def _reduces_more(repair: GraphRepair) -> bool:
    """Whether an edit makes a reduction run over more axes than the source writes."""
    def count(step: Step, rank: int) -> int:
        axis = dict(step.kwargs).get("axis")
        return rank if axis is None else len(axis) if isinstance(axis, tuple) else 1

    return any(
        count(edit.after, rank) > count(edit.before, rank)
        for edit in repair.edits if isinstance(edit, StepEdit) and edit.after.rule in _REDUCES
        for rank in (_axis_rank(repair, edit) or 0,)
    )


def _turns_back(lowered: _Lowered, repair: GraphRepair) -> bool:
    """Whether one added call reads what another one changed: ``x.swapaxes(0, 1)`` and later ``z.swapaxes(0, 1)``.

    What lies between the two runs over other axes, and a reduction that
    did not run before cannot be compared.
    """
    edges = [edit for edit in repair.edits if isinstance(edit, EdgeEdit)]
    steps = lowered.chain.steps if lowered.chain is not None else ()
    made = {min(edit.consumer for edit in edges)} if edges else set()
    for i, step in enumerate(steps):
        if any(ref.to in made for ref in _refs(step.args)):
            made.add(i)
    return any(edit.source_ref.to in made for edit in edges)


def _added_calls(repair: GraphRepair) -> int:
    return sum(isinstance(edit, EdgeEdit) for edit in repair.edits)


def _has_other_axis(repair: GraphRepair) -> bool:
    """Whether an edit gives a reduction another axis."""
    return any(
        key == "axis"
        for edit in repair.edits if isinstance(edit, StepEdit) and edit.after.rule in _REDUCES
        for key, _, _ in _written_changes(repair, edit)
    )


def _runs_until(lowered: _Lowered) -> GraphRepair | None:
    """The steps before the first one that does not fit, with their shapes. None when the first does not."""
    chain = lowered.chain
    for count in range(len(chain.steps) if chain is not None else 0, 0, -1):
        assert chain is not None
        fitted = _fits(lowered, Chain(inputs=chain.inputs, steps=chain.steps[:count]))
        if fitted is not None:
            return fitted
    return None


def _reduced_axes(lowered: _Lowered, repair: GraphRepair | None) -> dict[int, tuple[Part, ...]]:
    """The parts that each reduction of the function runs over, by its step there. One not known is left out."""
    if repair is None:
        return {}
    held = _axes_of_values(repair, lowered.input_axes)
    put_in = sum(len(edit.adapter.steps) for edit in repair.edits if isinstance(edit, EdgeEdit))
    found: dict[int, tuple[Part, ...]] = {}
    for i in range(len(repair.chain.steps) - put_in):
        step = repair.chain.steps[_place(repair, i)]
        if step.rule not in _REDUCES:
            continue
        axes = held[next(_refs(step.args)).to]
        axis = dict(step.kwargs).get("axis")
        over = axis if isinstance(axis, tuple) else (axis,)
        if axes is None or any(a is not None and not -len(axes) <= a < len(axes) for a in over):
            continue
        found[i] = tuple(part for a in over for part in (sum(axes, ()) if a is None else axes[a]))
    return found


def _place(repair: GraphRepair, step: int) -> int:
    """Where a step of the function stands in the repaired chain, after the steps of the adapters up to it."""
    edges = (edit for edit in repair.edits if isinstance(edit, EdgeEdit))
    return step + sum(len(edit.adapter.steps) for edit in edges if edit.consumer <= step)


def _adapted_value(repair: GraphRepair, edit: EdgeEdit) -> Ref:
    """The value an adapter reads, by its number in the repaired chain."""
    to = edit.source_ref.to
    return edit.source_ref if isinstance(to, str) else Ref(_place(repair, to))


def _axes_of_values(repair: GraphRepair, inputs: Mapping[str, Axes]) -> dict[str | int, Axes | None]:
    """The parts of each axis of every value of a chain, None for a value whose axes a ``reshape`` mixed.

    An axis from a step not followed here is closed.
    """
    found: dict[str | int, Axes | None] = {**inputs}
    for i, step in enumerate(repair.chain.steps):
        operands = [(_shape_of(repair, ref), found[ref.to]) for ref in _refs(step.args)]
        known = [(shape, axes) for shape, axes in operands if axes is not None]
        found[i] = _axes_of_step(step, known, _shape_of(repair, Ref(i))) if len(known) == len(operands) else None
    return found


def _axes_of_step(step: Step, operands: Sequence[tuple[tuple[Dim, ...], Axes]], shape: tuple[Dim, ...]) -> Axes | None:
    kwargs = dict(step.kwargs)
    first = operands[0][1] if operands else ()
    axes: Axes = ()
    if step.rule in _MOVES_AXES and len(operands) == 1 and not kwargs:
        args = tuple(arg for arg in step.args[1:] if arg is not None)
        if step.rule in ("reshape", "ravel"):
            return axes_after_step(first, AdapterStep(AdapterOp.RESHAPE, (shape,)))
        if step.rule == "moveaxis" and not all(isinstance(arg, int) for arg in args):
            pass  # several axes at once: not followed
        elif args or step.rule == "transpose":
            axes = axes_after_step(first, AdapterStep(step.rule, args)) or ()
        else:  # `squeeze()`
            axes = tuple(parts for parts in first if parts)
    elif step.rule in _KEEPS_AXES and len(operands) == 1:
        axes = first
    elif step.rule in ("reduce_shape", "arg_reduce") and len(operands) == 1:
        given = kwargs.get("axis")
        over = range(len(first)) if given is None else given if isinstance(given, tuple) else (given,)
        gone = {axis % len(first) for axis in over if first}
        axes = tuple(() if i in gone else parts for i, parts in enumerate(first))
        if not kwargs.get("keepdims"):
            axes = tuple(parts for i, parts in enumerate(axes) if i not in gone)
    elif step.rule == "matmul" and all(len(own) > 1 for own, _ in operands):
        (a, a_axes), (b, b_axes) = operands
        batch = [(own[:-2], held[:-2]) for own, held in operands]
        axes = (*_shared_axes(shape[:-2], batch), a_axes[-2], b_axes[-1])
        shape = (*shape[:-2], a[-2], b[-1])
    elif step.rule in ("broadcast", "where"):
        axes = _shared_axes(shape, operands)
    return axes if len(axes) == len(shape) else whole_axes(shape, closed=True)


def _shared_axes(shape: tuple[Dim, ...], operands: Sequence[tuple[tuple[Dim, ...], Axes]]) -> Axes:
    """The axes of operands joined element by element: an operand that knows the parts of an axis says them."""
    out: list[tuple[Part, ...]] = []
    for back in range(len(shape), 0, -1):
        size = shape[-back]
        held = {axes[-back] for own, axes in operands if back <= len(own) and equal(own[-back], size)}
        known = {parts for parts in held if len(parts) > 1 or not all(equal(part.size, size) for part in parts)}
        if len(known) == 1:
            out.extend(known)
        elif not known and len(held) == 1:
            out.extend(held)
        else:
            out.extend(whole_axes((size,), closed=True))
    return tuple(out)


_BY_ELEMENT = frozenset({
    "broadcast", "where", "clip", "broadcast_arrays", "vecdot", "concatenate", "stack", "vstack", "hstack", "dstack",
})


def _joined_axes(step: Step, operands: Sequence[tuple[tuple[Dim, ...], Axes]]) -> Iterator[tuple[Dim, Dim, Axes, Axes]]:
    """The axes of two operands whose elements a step takes together: their sizes and their parts."""
    if step.rule in _BY_ELEMENT:
        for i, (a, a_axes) in enumerate(operands):
            for b, b_axes in operands[i + 1 :]:
                for back in range(1, min(len(a), len(b)) + 1):
                    yield a[-back], b[-back], a_axes[-back:][:1], b_axes[-back:][:1]
    elif step.rule in ("matmul", "dot", "inner") and len(operands) == 2 and all(own for own, _ in operands):
        (a, a_axes), (b, b_axes) = operands
        at = -1 if len(b) == 1 or step.rule == "inner" else -2
        yield a[-1], b[at], a_axes[-1:], b_axes[at:][:1]
        if step.rule == "matmul":
            for back in range(3, min(len(a), len(b)) + 1):
                yield a[-back], b[-back], a_axes[-back:][:1], b_axes[-back:][:1]


def _joins_other_orders(repair: GraphRepair, held: Mapping[str | int, Axes | None]) -> bool:
    """Whether a step after an edit joins an axis of ``H`` rows of ``T`` with one of ``T`` rows of ``H``."""
    changed = {_place(repair, edit.step if isinstance(edit, StepEdit) else edit.consumer) for edit in repair.edits}
    for i, step in enumerate(repair.chain.steps):
        refs = list(_refs(step.args))
        if i not in changed and not any(ref.to in changed for ref in refs):
            continue
        changed.add(i)
        operands = [(_shape_of(repair, ref), held[ref.to] or ()) for ref in refs]
        if any(equal(a, b) and contradicts(own, other) for a, b, own, other in _joined_axes(step, operands)):
            return True
    return False


def _changes(lowered: _Lowered, repair: GraphRepair) -> frozenset[Change] | None:
    """What a repair changes, None when it mixes the axes of an array.

    An axis counts from the front, so ``-1`` and ``1`` of a matrix are
    one change, or none. `_EITHER_WAY` is among the changes when the
    shape alone does not say where each axis of an operand goes. An edit
    that moves axes is refused where any ``reshape`` of the function
    mixes them, since which axis is which is then not known, and where
    ``H*D`` is returned, or joined with another operand, as ``D`` rows of
    ``H``.
    """
    out: set[Change] = set()
    adapted = {edit.consumer for edit in repair.edits if isinstance(edit, EdgeEdit)}
    if any(isinstance(edit, StepEdit) and edit.step in adapted and _exchanged(lowered, edit) for edit in repair.edits):
        return None  # the operands of the adapter are counted in the new order
    held = _axes_of_values(repair, lowered.input_axes)
    returned = held[len(repair.chain.steps) - 1]
    if any(isinstance(edit, EdgeEdit) or edit.after.rule in _MOVES_AXES for edit in repair.edits) and (
        returned is None
        or None in held.values()
        or contradicts(returned, lowered.declared_axes)
        or _joins_other_orders(repair, held)
    ):
        return None
    for edit in repair.edits:
        if isinstance(edit, EdgeEdit):
            value = _adapted_value(repair, edit)
            axes = held[value.to] or ()
            moved = axes_after(axes, edit.adapter.steps)
            if moved is None or cuts_closed(moved):
                return None
            fed = repair.chain.steps[_place(repair, edit.consumer)]
            if fed.rule in _MOVES_AXES and edit.adapter.result.count(1) > _shape_of(repair, value).count(1):
                return None  # `w[:, None].swapaxes(0, 1)`: the added axis is only there to be moved
            if fed.rule in _REDUCES and not _has_axis(fed, len(_shape_of(repair, edit.source_ref))):
                return None  # `x[:, None].max(axis=-3)`: the added axis is only there to be counted
            out.add(("adapter", edit.consumer, edit.arg_index, moved, edit.adapter.result))
            if choose_adapter(lowered.library, _shape_of(repair, value), edit.adapter.result, axes) is None:
                out.add(_EITHER_WAY)
            continue
        if edit.after.rule == "reshape":
            place = _place(repair, edit.step)
            step = AdapterStep(AdapterOp.RESHAPE, (_shape_of(repair, Ref(place)),))
            moved = axes_after(held[repair.chain.steps[place].args[0].to] or (), (step,))
            if moved is None or cuts_closed(moved):
                return None
        rank = _axis_rank(repair, edit)
        between = {_from_front(axis, rank) for axis in edit.after.args[1:]}
        if edit.after.rule in ("swapaxes", "moveaxis") and len(between) == 1:
            return None  # an axis swapped with itself: the call does nothing
        if edit.after.rule == "transpose" and len(repair.edits) > 1 and any(
            new == tuple(range(rank or 0)) for _, _, new in _written_changes(repair, edit)
        ):
            return None  # so does an order that is the one there is
        out.update(
            ("step", edit.step, edit.after.rule, key, _from_front(new, rank))
            for key, _, new in _written_changes(repair, edit)
        )
    return frozenset(out)


def _has_axis(step: Step, rank: int) -> bool:
    """Whether an array of a rank has each axis a reduction names."""
    axis = dict(step.kwargs).get("axis")
    return all(a is None or -rank <= a < rank for a in (axis if isinstance(axis, tuple) else (axis,)))


def _shape_of(repair: GraphRepair, ref: Ref) -> tuple[Dim, ...]:
    return _dims(repair.shapes[ref.to])


def _changed_args(edit: StepEdit) -> Iterator[tuple[int | str, Any, Any]]:
    """The arguments a step edit gives a new value, by position or by name."""
    for i, (old, new) in enumerate(zip(edit.before.args, edit.after.args)):
        if old != new:
            yield i, old, new
    old_kwargs, new_kwargs = dict(edit.before.kwargs), dict(edit.after.kwargs)
    for name in sorted(old_kwargs.keys() | new_kwargs.keys()):
        if old_kwargs.get(name) != new_kwargs.get(name):
            yield name, old_kwargs.get(name), new_kwargs.get(name)


def _written_changes(repair: GraphRepair, edit: StepEdit) -> Iterator[tuple[int | str, Any, Any]]:
    """The changed arguments as they are written: a new axis counts from the end only where the old one did.

    ``-1`` made ``1`` in a matrix is the same axis, and no change.
    """
    rank = _axis_rank(repair, edit)
    for key, old, new in _changed_args(edit):
        if edit.after.rule == "transpose" and rank is not None:  # no axes is the reversed order
            old, new = (tuple(reversed(range(rank))) if axes is None else axes for axes in (old, new))
        if _from_front(old, rank) != _from_front(new, rank):
            from_end = isinstance(old, int) and old < 0
            yield key, old, new if from_end else _from_front(new, rank)


def _axis_rank(repair: GraphRepair, edit: StepEdit) -> int | None:
    """The rank an axis of the step counts in, None for a rule whose numbers are no axes."""
    refs = list(_refs(repair.chain.steps[_place(repair, edit.step)].args))
    if not refs or edit.after.rule not in _AXIS_RULES:
        return None
    return len(_shape_of(repair, refs[0])) + (edit.after.rule in ("stack", "expand_dims"))


def _from_front(value: Any, rank: int | None) -> Any:
    """An axis, or each axis of a tuple, counted from the front. One the array does not have stays as it is."""
    if rank and isinstance(value, int) and not isinstance(value, bool):
        return value % rank if -rank <= value < rank else value
    if isinstance(value, tuple) and len(value) == 1:
        value = value[0]  # `x[(...,)]` is `x[...]`, and `axis=(1,)` is `axis=1`
    if rank and isinstance(value, tuple) and all(isinstance(v, int) and -rank <= v < rank for v in value):
        return tuple(v % rank for v in value)
    return value


def _output_repair(text: str, name: str, lowered: _Lowered, source: Source) -> FunctionRepair | None:
    """The pipeline from the returned shape to the declared one, for a function whose every step fits."""
    if lowered.chain is None:
        parameter = str(lowered.returned.to)
        result, axes = lowered.guard.param_shapes[parameter], lowered.input_axes[parameter]
    else:
        fitted = _fits(lowered, lowered.chain)
        if fitted is None or not _sizes_only(fitted.result):
            return None
        held = _axes_of_values(fitted, lowered.input_axes)
        last = held[len(fitted.chain.steps) - 1]
        if last is None or None in held.values():
            return None
        result, axes = fitted.result, last
    steps = choose_adapter(lowered.library, _dims(result), lowered.expect, axes)
    moved = None if steps is None else axes_after(axes, steps)
    returned = lowered.fn.body[-1]
    if steps is None or moved is None or not isinstance(returned, ast.Return) or returned.value is None:
        return None
    if contradicts(moved, tuple(parts for parts in lowered.declared_axes if parts)):
        return None
    code, runs = _adapted(lowered, returned.value, _dims(result), steps, source)
    words = (f"line {returned.lineno}: {code} in place of {_short(source.segment(returned.value))}",)
    edits = [(*source.span(returned.value), code)]
    fits = runs and _fits_after(text, name, lowered.fn.lineno, edits)
    if fits is None:
        return None
    if not fits:
        return FunctionRepair(name, lowered.fn.lineno, found=words, skipped="make this edit by hand")
    return FunctionRepair(name, lowered.fn.lineno, tuple(edits), words)


def _fits_after(text: str, name: str, lineno: int, edits: Sequence[Edit]) -> bool | None:
    """Whether the function, read again from the changed source, returns the shape it declares.

    None when a PyTorch ``view`` then reads a tensor that is not
    contiguous, as after a ``transpose``: it would raise.
    """
    try:
        changed = splice(text, list(edits))
        for found, lowered in _lowered_functions(changed):
            if (found, lowered.fn.lineno) == (name, lineno):  # a name can be defined twice
                if lowered.trace.loose_views:
                    return None
                return _candidates(lowered) is None
    except (SyntaxError, ValueError):
        return False
    return False


# ---------------------------------------------------------------------------
# The change of the source
# ---------------------------------------------------------------------------

def _short(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= 60 else line[:57] + "..."


_ARGUMENT_NAMES: dict[tuple[str, int | str], str] = {
    ("swapaxes", 1): "first axis", ("swapaxes", 2): "second axis", ("transpose", 1): "axes",
    ("moveaxis", 1): "source", ("moveaxis", 2): "destination", ("squeeze", 1): "axis", ("expand_dims", 1): "axis",
    ("reshape", 1): "shape", ("index", 1): "index",
}


def _shown(value: Any) -> str:
    """An argument for a message: a shape by its names, anything else as Python writes it."""
    try:
        if isinstance(value, tuple):
            return sr.fmt_shape(value)
    except (TypeError, ValueError):
        pass
    return repr(value).replace("Ellipsis", "...")


def _words(lowered: _Lowered, repair: GraphRepair) -> str:
    """A repair in words, edit by edit: ``line 9, x.sum(axis=-1): keepdims False -> True``."""
    source = Source("")
    out: list[str] = []
    for edit in repair.edits:
        if isinstance(edit, StepEdit):
            node = lowered.node(edit.step)
            exchanged = _exchanged(lowered, edit)
            if exchanged is not None:
                turned = _exchanged_words(node, *exchanged)
                out.append(f"line {exchanged[0].lineno}: {turned} in place of {ast.unparse(node)}")
                continue
            what = ", ".join(
                f"{_ARGUMENT_NAMES.get((edit.after.rule, key), key)} {_shown(old)} -> {_shown(new)}"
                for key, old, new in _written_changes(repair, edit)
            )
            out.append(f"line {getattr(node, 'lineno', '?')}, {_short(ast.unparse(node))}: {what}")
            continue
        node = lowered.node(edit.consumer)
        operand = _operand_node(lowered, edit)
        if operand is None:
            out.append(f"line {getattr(node, 'lineno', '?')}, {_short(ast.unparse(node))}: {edit.adapter}")
            continue
        shape = _shape_of(repair, _adapted_value(repair, edit))
        code, _ = _adapted(lowered, operand, shape, edit.adapter.steps, source)
        out.append(f"line {operand.lineno}: {code} in place of {_short(ast.unparse(operand))}")
    return " and ".join(out)


def _source_edits(lowered: _Lowered, repair: GraphRepair, source: Source) -> list[Edit] | None:
    """The change of the text for each edit of a repair, None when one has no exact place in it."""
    edits: list[Edit] = []
    for edit in repair.edits:
        if isinstance(edit, StepEdit):
            node = lowered.node(edit.step)
            exchanged = _exchanged(lowered, edit)
            if exchanged is not None and _is_within(node, lowered.fn):
                left, right = exchanged
                edits.append((*source.span(left), _operand_text(node, left, right, source)))
                edits.append((*source.span(right), _operand_text(node, right, left, source)))
                continue
            own = _step_edits(lowered, repair, node, edit, source) if isinstance(node, ast.Call) else None
            if own is None or not _is_within(node, lowered.fn):
                return None
            edits.extend(own)
            continue
        operand = _operand_node(lowered, edit)
        if operand is None or not _is_within(operand, lowered.fn):
            return None
        shape = _shape_of(repair, _adapted_value(repair, edit))
        code, runs = _adapted(lowered, operand, shape, edit.adapter.steps, source)
        if not runs:
            return None
        # The operand stays as it is written: an edit of its own may be inside.
        start, end = source.span(operand)
        before, _, after = code.partition(source.segment(operand))
        edits += [(at, at, added) for at, added in ((start, before), (end, after)) if added]
    places = sorted((start, end) for start, end, _ in edits)
    if any(after[0] < before[1] or after == before for before, after in zip(places, places[1:])):
        return None  # one edit is inside the text the other replaces
    return edits


def _exchanged(lowered: _Lowered, edit: StepEdit) -> tuple[ast.expr, ast.expr] | None:
    """The two operands of a product whose edit exchanges them, as ``b @ a`` for ``a @ b``."""
    before, after = edit.before, edit.after
    if before.rule != after.rule or dict(before.kwargs) != dict(after.kwargs):
        return None
    if len(before.args) != 2 or before.args == after.args or tuple(after.args) != tuple(before.args)[::-1]:
        return None
    if not all(isinstance(arg, Ref) for arg in before.args):
        return None
    operands = _operand_nodes(lowered, edit.step)
    return (operands[0], operands[1]) if operands is not None and len(operands) == 2 else None


def _exchanged_words(node: ast.AST, left: ast.expr, right: ast.expr) -> str:
    """A product with its operands exchanged, ``torch.mm(x, w)`` for ``torch.mm(w, x)``."""
    other = {id(left): right, id(right): left}
    turned = copy.copy(node)
    if isinstance(turned, ast.BinOp):
        turned.left, turned.right = right, left
    elif isinstance(turned, ast.Call):
        turned.args = [other.get(id(arg), arg) for arg in turned.args]
        if isinstance(turned.func, ast.Attribute):
            turned.func = copy.copy(turned.func)
            turned.func.value = other.get(id(turned.func.value), turned.func.value)
    return ast.unparse(turned)


def _operand_text(node: ast.AST, place: ast.expr, operand: ast.expr, source: Source) -> str:
    """The text of `operand` where `place` stands in a product: an argument of a call needs no parentheses."""
    text = source.segment(operand)
    return text if isinstance(node, ast.Call) and any(place is arg for arg in node.args) else _atom(operand, text)


def _atom(operand: ast.expr, text: str) -> str:
    """The text of an operand, in parentheses where another operator could take part of it."""
    return text if isinstance(operand, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)) else f"({text})"


def _is_within(node: ast.AST, fn: ast.FunctionDef) -> bool:
    """Whether the expression is the function's own, not one of a function it calls."""
    return any(own is node for own in ast.walk(fn))


def _operand_nodes(lowered: _Lowered, step: int) -> list[ast.expr] | None:
    """The expressions of the operands of a step, None when the source writes them in another way."""
    node = lowered.node(step)
    given: list[ast.expr] = []
    if isinstance(node, ast.BinOp):
        given = [node.left, node.right]
    elif isinstance(node, ast.Compare):
        given = [node.left, node.comparators[0]]
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and _ref_of(lowered, node.func.value) is not None:
            given = [node.func.value]
        given += [item for arg in node.args for item in (arg.elts if isinstance(arg, (ast.List, ast.Tuple)) else [arg])]
    # The operands in the order they are written are the operands of the step.
    given = [item for item in given if _ref_of(lowered, item) is not None]
    refs = list(_refs(lowered.trace.steps[lowered.kept[step]].args))
    return given if [_ref_of(lowered, item) for item in given] == refs else None


def _operand_node(lowered: _Lowered, edit: EdgeEdit) -> ast.expr | None:
    """The expression of the operand an adapter is put on."""
    given = _operand_nodes(lowered, edit.consumer)
    first, *rest = edit.arg_index if isinstance(edit.arg_index, tuple) else (edit.arg_index,)
    if given is None or not isinstance(first, int):
        return None  # an operand a step has by name is not one `_guards` writes
    # `sum` is the first argument of its step and no operand.
    args = lowered.trace.steps[lowered.kept[edit.consumer]].args
    place = sum(1 for _ in _refs(args[:first])) + sum(index for index in rest if isinstance(index, int))
    return given[place] if place < len(given) else None


def _ref_of(lowered: _Lowered, node: ast.AST) -> Ref | None:
    return lowered.trace.refs.get(id(node), (node, None))[1]


def _adapted(
    lowered: _Lowered, operand: ast.expr, shape: tuple[Dim, ...], steps: Sequence[AdapterStep], source: Source
) -> tuple[str, bool]:
    """An operand after a pipeline, and whether the code runs as written."""
    text = _atom(operand, source.segment(operand) if source.text else ast.unparse(operand))
    sizes = _size_code(lowered)
    done = render(
        text, shape, steps, lowered.library, sizes.get, _size_name, lowered.namespace or "xp"
    )
    return done.code, done.runs


def _size_name(size: Dim) -> str:
    return sr.fmt_shape((size,)).strip("(),")


def _dims(shape: Shape) -> tuple[Dim, ...]:
    return tuple(normalize(size) for size in shape if not isinstance(size, Run))


def _size_code(lowered: _Lowered) -> dict[Dim, str]:
    """An expression for each size a parameter gives: ``h`` for ``h: H``, else ``x.shape[0]``."""
    code: dict[Dim, str] = {}
    for arg in _parameters(lowered.fn):
        size = _type_name(arg)
        if size is not None and size in _size_names(lowered.fn):
            code.setdefault(sr.dim(size), arg.arg)
    for name, shape in lowered.guard.param_shapes.items():
        for axis, size in enumerate(_dims(shape)):
            code.setdefault(size, f"{name}.shape[{axis}]")
    return code


# Where a step's argument stands in the call: the rule, then the argument
# as `Step` holds it, to the position after the array and the keywords.
_AXIS = (0, ("axis", "dim"))
_PLACES: dict[str, dict[int | str, tuple[int, tuple[str, ...]]]] = {
    "reduce_shape": {"axis": _AXIS},
    "arg_reduce": {"axis": _AXIS},
    "cumulative": {"axis": _AXIS},
    "concatenate": {"axis": _AXIS},
    "stack": {"axis": _AXIS},
    "squeeze": {1: _AXIS},
    "expand_dims": {1: _AXIS},
    "swapaxes": {1: (0, ()), 2: (1, ())},
    "moveaxis": {1: (0, ()), 2: (1, ())},
}


def _step_edits(
    lowered: _Lowered, repair: GraphRepair, call: ast.Call, edit: StepEdit, source: Source
) -> list[Edit] | None:
    """The changed arguments of a call, None when one is not written as a literal or an absent keyword."""
    torch = lowered.library == "torch"
    is_method = isinstance(call.func, ast.Attribute) and _ref_of(lowered, call.func.value) is not None
    own = call.args if is_method else call.args[1:]
    edits: list[Edit] = []
    added: list[str] = []
    for key, _, new in _written_changes(repair, edit):
        value = _axis_code(new)
        if value is None:
            return None
        if key == "keepdims":
            place, keywords = None, ("keepdims", "keepdim")
        elif edit.after.rule == "transpose" and key == 1:
            by_name = any(keyword.arg == "axes" for keyword in call.keywords)
            if len(own) != 1 and not by_name:  # `x.transpose(0, 2, 1)`: every axis is an argument
                if not own or not isinstance(new, tuple) or not is_method:
                    return None
                edits.append((source.span(own[0])[0], source.span(own[-1])[1], ", ".join(map(str, new))))
                continue
            place, keywords = 0, ("axes",)
        elif key in _PLACES.get(edit.after.rule, {}):
            place, keywords = _PLACES[edit.after.rule][key]
        else:
            return None
        written = next((keyword.value for keyword in call.keywords if keyword.arg in keywords), None)
        if written is None and place is not None and place < len(own):
            written = own[place]
        if written is not None:
            edits.append((*source.span(written), value))
        elif key == "keepdims":
            added.append(f"{'keepdim' if torch else 'keepdims'}={value}")
        elif key == "axis":
            added.append(f"{'dim' if torch else 'axis'}={value}")
        else:
            return None
    if added:
        written_args = [*call.args, *(keyword.value for keyword in call.keywords)]
        ends = [source.span(arg)[1] for arg in written_args]
        at = max(ends) if ends else source.span(call)[1] - 1
        edits.append((at, at, (", " if ends else "") + ", ".join(added)))
    return edits


def _axis_code(value: Any) -> str | None:
    """A new value as a literal, None for one that is not made of numbers."""
    parts = value if isinstance(value, tuple) else (value,)
    return repr(value) if all(isinstance(part, int) for part in parts) else None
