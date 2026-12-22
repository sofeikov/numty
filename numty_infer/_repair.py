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
- A ``reshape`` that mixes axes is no edit (`_adapters`).
- When no step can be changed and each fits, the pipeline between the
  returned shape and the declared one is taken, at the ``return``.

An edit is applied to the source, the source is lowered again, and the
edit is kept only if the function then fits. `numty_codmod --repairs` is
the command.
"""
from __future__ import annotations

import ast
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

from ._adapters import axes_after, choose_adapter, render
from ._chains import _BINARY_BROADCAST_NP_FUNCS, _REDUCTION_NAMES, _int_literal
from ._dialects import TORCH_REDUCTION_NAMES, LibAliases, aliases_of_module, attr_of_dotted
from ._guards import (
    FunctionGuard, LoweringTrace, _is_nn_module_class, _is_pure_raise_block, _module_head_libraries,
    analyze_function_guard, parse_param_annotation,
)

_MOST_REPAIRS = 256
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

    @property
    def facts(self) -> sr.Facts:
        """No axis is empty: ``x.max(axis=1)`` of an empty one raises, and no edit of a shape changes that."""
        facts = self.trace.facts
        for shape in (*self.guard.param_shapes.values(), self.expect):
            for name in names(shape):
                facts = facts.at_least(name, 1)
        return facts

    @property
    def library(self) -> str:
        return self.guard.library

    @property
    def rules(self) -> Any:
        return sr if self.library == "numpy" else sr.library(self.library)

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
    head_libs = _module_head_libraries(tree)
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
    except UnsupportedArgument:  # a step shaperules cannot take, as `np.flatnonzero` of an array
        return None
    if guard is None or trace.returned is None or not all(map(_sizes_only, guard.param_shapes.values())):
        return None
    if not _Reader(trace, aliases, guard.library).reads(fn):
        return None
    chain, kept, returned = _pruned(guard.param_shapes, trace.steps, trace.returned)
    if len(kept) < len(trace.steps):
        return None  # an edit could break a step the return does not need
    return _Lowered(fn, guard, trace, chain, kept, returned, expect)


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

    def __init__(self, trace: LoweringTrace, aliases: LibAliases, library: str) -> None:
        self.trace = trace
        self.aliases = aliases
        self.library = library

    def reads(self, fn: ast.FunctionDef) -> bool:
        """The body is straight-line code, and the returned value and all it is made of are known."""
        body = _statements(fn)
        parameters = {arg.arg for arg in _parameters(fn)}
        arrays: set[str] = set()
        for stmt in body[:-1]:
            if isinstance(stmt, ast.Assert) or (
                isinstance(stmt, ast.If) and not stmt.orelse and _is_pure_raise_block(stmt.body)
            ):
                # `assert m.ndim == 1` fails after an edit of `m`.
                if any(_is_one_of(node, arrays) for node in ast.walk(stmt)):
                    return False
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target, value = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                target, value = stmt.target, stmt.value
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
        last = body[-1]
        return isinstance(last, ast.Return) and last.value is not None and self.known(last.value)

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
    if not found:
        return _output_repair(text, name, lowered, source)
    words = tuple(_words(lowered, repair) for repair in found)
    if len(found) > 1:
        return FunctionRepair(name, lineno, found=words, skipped=f"{len(found)} edits would do")
    edits = _source_edits(lowered, found[0], source)
    if edits is None or not _fits_after(text, name, lineno, edits):
        return FunctionRepair(name, lineno, found=words, skipped="make this edit by hand")
    return FunctionRepair(name, lineno, tuple(edits), words)


def _candidates(lowered: _Lowered) -> list[GraphRepair] | None:
    """The smallest edits of the steps, None when the function returns its declared shape as it is."""
    if lowered.chain is None:
        same = _result(lowered)
        return None if same is not None and _same_shape(same, lowered.expect) else []
    for count in (1, 2):
        # shaperules numbers the second edit after the first was made, so
        # two edits are only taken where neither puts a step in between.
        found = lowered.rules.repair_graph(
            lowered.chain, expect=lowered.expect, facts=lowered.facts, max_edits=count, allow_insert=count == 1,
            max_candidates=_MOST_REPAIRS,
        )
        if any(not repair.edits for repair in found):
            return None
        if len(found) >= _MOST_REPAIRS:
            return []
        changes = [(_changes(lowered.rules, repair), repair) for repair in found]
        sound = [(change, repair) for change, repair in changes if change is not None]
        smallest: dict[frozenset[Change], GraphRepair] = {}
        for change, repair in sound:
            if not any(other < change for other, _ in sound):
                smallest.setdefault(change, repair)
        if any(_EITHER_WAY in change for change in smallest):
            return []
        # `keepdims=True` keeps what was summed. Another axis sums other
        # numbers, and is the answer only when nothing else is.
        same_values = [repair for change, repair in smallest.items() if not any(map(_is_other_axis, change))]
        if same_values:
            return same_values
        if any(_another_axis_fits(lowered, repair) for repair in smallest.values()):
            return []
        if smallest:
            return list(smallest.values())
    return []


_AXIS_RULES = frozenset({
    "reduce_shape", "arg_reduce", "cumulative", "concatenate", "stack", "squeeze", "expand_dims", "swapaxes",
    "moveaxis", "transpose",
})
_REDUCES = ("reduce_shape", "arg_reduce", "cumulative")


def _is_other_axis(change: Change) -> bool:
    """Whether a change makes a reduction run over another axis."""
    return change[0] == "step" and change[2] in _REDUCES and change[3] == "axis"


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
            steps[edit.step] = Step(edit.after.rule, *edit.after.args, **{**dict(edit.after.kwargs), "axis": axis})
            tried = lowered.rules.repair_graph(
                Chain(inputs=repair.chain.inputs, steps=steps), expect=lowered.expect, facts=lowered.facts
            )
            if any(not other.edits for other in tried):
                return True
    return False


def _same_shape(a: Shape, b: Shape) -> bool:
    return len(a) == len(b) and all(
        not isinstance(x, Run) and not isinstance(y, Run) and equal(x, y) for x, y in zip(a, b)
    )


def _result(lowered: _Lowered) -> Shape | None:
    """The returned shape as the function stands, None when a step in it is not proven to fit."""
    if lowered.chain is None:
        return lowered.guard.param_shapes[str(lowered.returned.to)]
    for repair in lowered.rules.repair_graph(lowered.chain, facts=lowered.facts):
        if not repair.edits:
            return repair.result
    return None


def _changes(rules: Any, repair: GraphRepair) -> frozenset[Change] | None:
    """What a repair changes, None when it mixes the axes of an array.

    An axis counts from the front, so ``-1`` and ``1`` of a matrix are
    one change, or none. `_EITHER_WAY` is among the changes when the
    shape alone does not say where each axis of an operand goes.
    """
    out: set[Change] = set()
    for edit in repair.edits:
        if isinstance(edit, EdgeEdit):
            source = _shape_of(repair, edit.source_ref)
            origins = axes_after(source, edit.adapter.steps)
            if origins is None:
                return None
            out.add(("adapter", edit.consumer, edit.arg_index, origins, edit.adapter.result))
            if choose_adapter(rules, source, edit.adapter.result) is None:
                out.add(_EITHER_WAY)
            continue
        if edit.after.rule == "reshape" and not _is_split(repair, edit):
            return None
        rank = _axis_rank(repair, edit)
        out.update(
            ("step", edit.step, edit.after.rule, key, _from_front(new, rank))
            for key, _, new in _written_changes(repair, edit)
        )
    return frozenset(out)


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
        if _from_front(old, rank) != _from_front(new, rank):
            from_end = isinstance(old, int) and old < 0
            yield key, old, new if from_end else _from_front(new, rank)


def _axis_rank(repair: GraphRepair, edit: StepEdit) -> int | None:
    """The rank an axis of the step counts in, None for a rule whose numbers are no axes."""
    refs = list(_refs(edit.after.args))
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


def _is_split(repair: GraphRepair, edit: StepEdit) -> bool:
    """Whether an edited ``reshape`` only splits axes and merges neighbours."""
    step = AdapterStep(AdapterOp.RESHAPE, (repair.shapes[edit.step],))
    return axes_after(_shape_of(repair, edit.after.args[0]), (step,)) is not None


def _output_repair(text: str, name: str, lowered: _Lowered, source: Source) -> FunctionRepair | None:
    """The pipeline from the returned shape to the declared one, for a function whose every step fits."""
    result = _result(lowered)
    if result is None or not _sizes_only(result):
        return None
    adapter = choose_adapter(lowered.rules, result, lowered.expect)
    returned = lowered.fn.body[-1]
    if adapter is None or not isinstance(returned, ast.Return) or returned.value is None:
        return None
    code, runs = _adapted(lowered, returned.value, _dims(result), adapter.steps, source)
    words = (f"line {returned.lineno}: {code} in place of {_short(source.segment(returned.value))}",)
    edits = [(*source.span(returned.value), code)]
    if not runs or not _fits_after(text, name, lowered.fn.lineno, edits):
        return FunctionRepair(name, lowered.fn.lineno, found=words, skipped="make this edit by hand")
    return FunctionRepair(name, lowered.fn.lineno, tuple(edits), words)


def _fits_after(text: str, name: str, lineno: int, edits: Sequence[Edit]) -> bool:
    """Whether the function, read again from the changed source, returns the shape it declares."""
    try:
        changed = splice(text, list(edits))
        for found, lowered in _lowered_functions(changed):
            if (found, lowered.fn.lineno) == (name, lineno):  # a name can be defined twice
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
                left, right = (_atom(operand, ast.unparse(operand)) for operand in exchanged)
                out.append(f"line {exchanged[0].lineno}: {right} @ {left} in place of {left} @ {right}")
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
        shape = _shape_of(repair, edit.source_ref)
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
                edits.append((*source.span(left), _atom(right, source.segment(right))))
                edits.append((*source.span(right), _atom(left, source.segment(left))))
                continue
            own = _step_edits(lowered, repair, node, edit, source) if isinstance(node, ast.Call) else None
            if own is None or not _is_within(node, lowered.fn):
                return None
            edits.extend(own)
            continue
        operand = _operand_node(lowered, edit)
        if operand is None or not _is_within(operand, lowered.fn):
            return None
        shape = _shape_of(repair, edit.source_ref)
        code, runs = _adapted(lowered, operand, shape, edit.adapter.steps, source)
        if not runs:
            return None
        edits.append((*source.span(operand), code))
    return edits


def _exchanged(lowered: _Lowered, edit: StepEdit) -> tuple[ast.expr, ast.expr] | None:
    """The two sides of an ``a @ b`` whose edit is ``b @ a``."""
    node = lowered.node(edit.step)
    before, after = edit.before, edit.after
    if not isinstance(node, ast.BinOp) or before.rule != "matmul" or after.rule != "matmul":
        return None
    if dict(before.kwargs) != dict(after.kwargs) or tuple(after.args) != tuple(before.args)[::-1]:
        return None
    return node.left, node.right


def _atom(operand: ast.expr, text: str) -> str:
    """The text of an operand, in parentheses where another operator could take part of it."""
    return text if isinstance(operand, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)) else f"({text})"


def _is_within(node: ast.AST, fn: ast.FunctionDef) -> bool:
    """Whether the expression is the function's own, not one of a function it calls."""
    return any(own is node for own in ast.walk(fn))


def _operand_node(lowered: _Lowered, edit: EdgeEdit) -> ast.expr | None:
    """The expression of the operand an adapter is put on."""
    node = lowered.node(edit.consumer)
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
    refs = list(_refs(lowered.trace.steps[lowered.kept[edit.consumer]].args))
    if [_ref_of(lowered, item) for item in given] != refs:
        return None
    first, *rest = edit.arg_index if isinstance(edit.arg_index, tuple) else (edit.arg_index,)
    place = rest[0] if rest else first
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
        text, shape, steps, lowered.library, sizes.get, lambda size: sr.fmt_shape((size,)).strip("(),")
    )
    return done.code, done.runs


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
            if len(own) != 1:  # `x.transpose(0, 2, 1)`: every axis is an argument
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
