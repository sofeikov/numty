"""Solve a lowered ``FunctionChain`` into an ``InferredFunction`` via shaperules."""
from __future__ import annotations

import ast
import itertools
import keyword
from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import replace
from typing import Any

import shaperules as sr
from shaperules import AnyDim, Dim, Run
from shaperules.cases import AllOf, AnyOf, Compare, Condition, all_of, any_of, compare
from shaperules.chains import Chain, GuardParts, Path, Ref, Step
from shaperules.forms import Floor, PolyForm
from shaperules.outcome import UnsupportedArgument

from ._bindings import default_values
from ._chains import FunctionChain
from ._guards import parse_param_annotation
from ._ir import UNKNOWN_DTYPE, ArraySpec, InferredFunction, is_int_token
from ._limits import MAX_CASES
from ._together import not_told_apart

# Default clean short names when the function body did not unpack `.shape`.
_FALLBACK_NAMES = (
    "n", "m", "k", "p", "q", "r",
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9",
)


def _is_linear_dim(dim: Dim | Run) -> bool:
    """Whether ``dim`` can be written in a numty annotation (int, name, or linear form).

    numty's string dims accept names, integers, ``+``, ``-``, ``*`` with
    degree <= 1 (no floor division ``//``, no products of two variables).
    """
    if isinstance(dim, int):
        return dim >= 0
    if isinstance(dim, (AnyDim, Run)):
        return False
    if isinstance(dim, PolyForm):
        for factors, _coeff in dim.terms:
            if len(factors) > 1:
                return False
            for factor in factors:
                if isinstance(factor, Floor):
                    return False
        return True
    return False


def _format_linear_dim(dim: Dim | Run, rename: Mapping[str, str]) -> str:
    """Format a shaperules ``Dim`` as one numty annotation token (or ``"int"``)."""
    if not _is_linear_dim(dim):
        return "int"
    if isinstance(dim, int):
        return str(dim)
    assert isinstance(dim, PolyForm)
    # Substitute internal axis names -> user-facing names, then render compactly.
    renamed_terms: list[tuple[tuple[str, ...], int]] = []
    for factors, coeff in dim.terms:
        if not factors:
            renamed_terms.append(((), coeff))
        else:
            name = factors[0]
            assert isinstance(name, str)
            renamed_terms.append(((rename.get(name, name),), coeff))
    rebuilt = PolyForm(tuple(renamed_terms))
    text = sr.fmt(rebuilt).replace(" ", "")
    # Guard against accidental invalid tokens.
    return text if text else "int"


def _declared_sizes(fc: FunctionChain, annotated: set[str]) -> dict[str, Dim]:
    """The size that an annotation in the source states for each axis: ``N``, ``4``, ``ANY`` for ``int``."""
    args = fc.node.args
    declared: dict[str, Dim] = {}
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        axes = fc.param_axis_names.get(arg.arg)
        if axes is None or arg.arg not in annotated:
            continue
        shape, _ = parse_param_annotation(arg.annotation, {})
        if shape is None or len(shape) != len(axes):
            continue
        declared.update((axis, size) for axis, size in zip(axes, shape) if not isinstance(size, Run))
    return declared


def _with_sizes(size: Dim, sizes: Mapping[str, Dim]) -> Dim:
    """``size`` with the axes in ``sizes`` replaced, ``ANY`` when it depends on an axis without a stated size."""
    if not isinstance(size, PolyForm):
        return size
    values: dict[str, PolyForm | int] = {}
    for name in sr.forms.names(size):
        value = sizes.get(name)
        if isinstance(value, AnyDim):
            return sr.ANY
        if value is not None:
            values[name] = value
    try:
        return sr.dim(sr.forms.substitute(size, values)) if values else size
    except ValueError:
        return sr.ANY  # `n-1` for an `n` of 0


def _choose_canonical_names(
    fc: FunctionChain,
    parts: GuardParts,
    forbidden: set[str],
    declared: Mapping[str, Dim],
) -> tuple[dict[str, str], dict[str, Dim]]:
    """Map every internal axis name to either a clean canonical name or a solved Dim.

    Returns ``(rename, solved_dims)`` where:
    - ``rename`` maps each free internal axis name (and all members of its
      ``parts.same`` equivalence class) to one clean identifier;
    - ``solved_dims`` maps internal axis names fixed by ``parts.solved`` to
      their solved ``Dim`` (e.g. ``3`` or ``2*c``).

    An axis in ``declared`` keeps the size its annotation states, and an axis
    without an annotation that must be equal to it gets the same size.
    """
    # Order all internal axis names deterministically in parameter/axis order.
    ordered_axes = [
        axis
        for pname in fc.array_params
        for axis in fc.param_axis_names[pname]
    ]

    # Build union-find over parts.same.
    parent: dict[str, str] = {a: a for a in ordered_axes}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in parts.same:
        members = [a for a in ordered_axes if a in group]
        if len(members) >= 2:
            root = find(members[0])
            for m in members[1:]:
                parent[find(m)] = root

    # `assert x.shape == y.shape` makes sizes equal, and the steps then need no condition.
    known: dict[object, str] = {}
    for axis in ordered_axes:
        first = known.setdefault(fc.facts.simplify(axis), axis)
        parent[find(axis)] = find(first)

    # Group internal axes by equivalence class representative (in first-seen order).
    classes: dict[str, list[str]] = {}
    for axis in ordered_axes:
        root = find(axis)
        classes.setdefault(root, []).append(axis)

    solved_dims: dict[str, Dim] = {}
    for name, expr in parts.solved.items():
        if name in parent:
            solved_dims[name] = expr
    for members in classes.values():
        stated = next(
            (size for given in (declared, solved_dims) for m in members
             if not isinstance(size := given.get(m, sr.ANY), AnyDim)),
            None,
        )
        for m in members:
            if m in declared:
                solved_dims[m] = declared[m]
            elif stated is not None:
                solved_dims[m] = stated

    unsure = not_told_apart(
        fc.together, fc.param_axis_names, fc.seen_calls, fc.preferred_names, classes.values(), solved_dims
    )
    solved_dims.update(dict.fromkeys(unsure, sr.ANY))

    used: set[str] = set(forbidden) | set(keyword.kwlist) | {"int"}
    used |= {name for size in declared.values() if isinstance(size, PolyForm) for name in sr.forms.names(size)}
    fallback_iter = iter(_FALLBACK_NAMES)
    extra_idx = 10

    def next_fresh() -> str:
        nonlocal extra_idx
        for cand in fallback_iter:
            if cand not in used:
                used.add(cand)
                return cand
        while True:
            cand = f"d{extra_idx}"
            extra_idx += 1
            if cand not in used:
                used.add(cand)
                return cand

    rename: dict[str, str] = {}
    for members in classes.values():
        # If any member is solved directly to a constant/formula, don't allocate
        # a free name for it unless another member still needs a representative.
        members = [m for m in members if m not in declared]
        if all(m in solved_dims for m in members):
            continue
        # Prefer a user-written name from `.shape` unpacking or `einsum`.
        chosen: str | None = None
        for m in members:
            pref = fc.preferred_names.get(m)
            if pref is not None and pref.isidentifier() and pref not in used:
                chosen = pref
                used.add(chosen)
                break
        if chosen is None:
            chosen = next_fresh()
        for m in members:
            rename[m] = chosen

    # A size solved from another axis, `y__0 == 2*x__0`, is written with that axis's own size.
    sizes = {**{axis: size for axis, size in solved_dims.items() if isinstance(size, AnyDim)}, **declared}
    return rename, {axis: _with_sizes(size, sizes) for axis, size in solved_dims.items()}


def _cases(condition: Condition, facts: sr.Facts) -> Iterator[sr.Facts]:
    """Facts that together cover every size for which ``condition`` holds."""
    if isinstance(condition, AnyOf):
        for part in condition.parts:
            yield from _cases(part, facts)
        return
    if isinstance(condition, AllOf):
        found = [facts]
        for part in condition.parts:
            found = list(itertools.islice((new for old in found for new in _cases(part, old)), MAX_CASES))
        yield from found
        return
    try:
        known = condition.as_facts(facts)
    except ValueError:
        return  # the condition cannot hold with these facts
    yield facts if known is None else known


def _declared_return(
    fc: FunctionChain, solved: Mapping[str, Dim], rename: Mapping[str, str], dialect: Any
) -> tuple[Dim | Run, ...] | None:
    """The return shape for the sizes that the annotations state, None when it is not the same for all of them.

    ``a + b`` with ``F64["N"]`` and ``F64["M"]`` has size N, except when N
    is 1. The annotations allow that call, so there is no one return shape.
    """
    assert fc.chain is not None
    sizes: dict[str, Dim] = {axis: sr.dim(name) for axis, name in rename.items()}
    sizes.update(solved)
    facts = fc.facts
    try:
        for axis, size in sizes.items():
            if not isinstance(size, AnyDim):
                facts = facts.equal(axis, size)
    except ValueError:
        return None  # the function refuses the sizes it is annotated with
    try:
        known = dialect.requires(fc.chain, facts=facts)
    except (ValueError, UnsupportedArgument):
        return None
    if known.open or not known.paths:
        return None
    shape = _select_generic_paths(known.paths)[0].shape
    for path in known.paths:
        if len(path.shape) != len(shape):
            return None
        cases = list(itertools.islice(_cases(path.when, facts), MAX_CASES + 1))
        if len(cases) > MAX_CASES or not all(
            _same_size(case, a, b) for case in cases for a, b in zip(path.shape, shape)
        ):
            return None
    return tuple(size if isinstance(size, Run) else _with_sizes(size, sizes) for size in shape)


# Rules that repeat an axis of size 1 of one array for another array.
_REPEATS = frozenset({"broadcast", "where", "clip"})


def _seen_by_plugin(
    fc: FunctionChain, shape: tuple[Dim | Run, ...], written: Mapping[str, Dim], dialect: Any
) -> tuple[Dim | Run, ...]:
    """``shape`` with ``ANY`` for each size that mypy cannot prove from the annotations.

    ``x + np.ones(5)`` has 5 columns, which the plugin does not know when those of ``x`` are ``int``.
    It knows that ``x.expand(5, 3)`` has 5 rows, but not that ``x.expand(5, 3) + x`` has.
    """
    chain = fc.chain
    if chain is None or not any(isinstance(size, AnyDim) for size in written.values()):
        return shape
    known: list[Any] = []

    def filled(value: Any) -> Any:
        """``value`` with the shape of each earlier step, and the sizes that the annotations state."""
        if isinstance(value, Ref):
            return filled(tuple(chain.inputs[value.to])) if isinstance(value.to, str) else known[value.to]
        if type(value) in (tuple, list):
            return type(value)(filled(sr.dim(part) if isinstance(part, str) else part) for part in value)
        return _with_sizes(value, written) if isinstance(value, PolyForm) else value

    def lost(given: Any, arg: Any) -> bool:
        """Whether ``given`` reads a step whose shape is not known, also inside a list: ``stack([x, x - y])``."""
        if type(given) in (tuple, list):
            return any(map(lost, given, arg))
        return isinstance(given, Ref) and arg is None

    def result(step: Step, args: list[Any]) -> tuple[Dim | Run, ...] | None:
        try:
            alone = Chain(inputs={}, steps=[Step(step.rule, *args, **step.kwargs)])
            paths = dialect.requires(alone, facts=fc.facts)
        except (ValueError, UnsupportedArgument):
            return None
        return paths.paths[0].shape if len(paths.paths) == 1 and not paths.open else None

    for step in chain.steps:
        args = [filled(arg) for arg in step.args]
        if lost(step.args, tuple(args)):
            known.append(None)
        elif step.rule == "broadcast_to":
            known.append(args[1])
        elif step.rule in _REPEATS:
            operands = [arg for arg in args if isinstance(arg, tuple)]
            ones = [tuple(1 if isinstance(size, AnyDim) else size for size in arg) for arg in operands]
            out = result(Step(step.rule), ones)
            known.append(None if out is None else tuple(
                sr.ANY if any(len(arg) >= back and isinstance(arg[-back], AnyDim) for arg in operands) else size
                for back, size in zip(range(len(out), 0, -1), out)
            ))
        else:
            known.append(result(step, args))
    seen = known[-1] if known else shape
    if seen is None or len(seen) != len(shape):
        return tuple(sr.ANY for _ in shape)
    return tuple(sr.ANY if isinstance(a, AnyDim) else size for a, size in zip(seen, shape))


def _same_size(facts: sr.Facts, a: Dim | Run, b: Dim | Run) -> bool:
    if isinstance(a, (AnyDim, Run)) or isinstance(b, (AnyDim, Run)):
        return False
    if facts.simplify(a) == facts.simplify(b):
        return True
    # `x[2:]` of one item has none, and its size is written N-2 all the same.
    return facts.simplify(a) == 0 and compare(b, "<=", 0).under(facts) is True


def _small_totals(condition: Condition) -> Iterator[frozenset[str]]:
    """The axes in each ``a+b == 1`` and ``a*b == 1`` that ``condition`` states: one of them is 0, or all are 1."""
    if (diff := _difference(condition)) is not None:
        sides = [(factors, coeff) for factors, coeff in diff.terms if factors]
        sign = 1 if all(coeff > 0 for _, coeff in sides) else -1
        names = frozenset(sr.forms.names(diff))
        total = -sign * sum(coeff for factors, coeff in diff.terms if not factors)
        if len(names) > 1 and total in (0, 1) and all(
            coeff * sign > 0 and not any(isinstance(factor, Floor) for factor in factors) for factors, coeff in sides
        ):
            yield names


def _difference(condition: Condition) -> PolyForm | None:
    """``a - b`` for the condition ``a == b``, None for any other."""
    if not isinstance(condition, Compare) or condition.op != "==":
        return None
    left, right = condition.left, condition.right
    if not isinstance(left, (int, PolyForm)) or not isinstance(right, (int, PolyForm)):
        return None
    return sr.forms.sub(*(sr.forms.const(side) if isinstance(side, int) else side for side in (left, right)))


def _is_degenerate(condition: Condition, ones: Set[str]) -> bool:
    """Whether ``condition`` sets an input size to 0 or 1. Size 1 is usual for the axes in ``ones``."""
    if isinstance(condition, AnyOf):
        return all(_is_degenerate(part, ones) for part in condition.parts)
    if isinstance(condition, AllOf):
        return any(_is_degenerate(part, ones) for part in condition.parts)
    return any(size == 0 or (size == 1 and axis not in ones) for axis, size in condition.pins().items()) or any(
        not names <= ones for names in _small_totals(condition)
    )


def _select_generic_paths(paths: tuple[Path, ...], ones: Set[str] = frozenset()) -> tuple[Path, ...]:
    """Filter out degenerate paths that pin an input size to 0 or 1, if a generic path exists."""
    if len(paths) <= 1:
        return paths
    generic = tuple(p for p in paths if not _is_degenerate(p.when, ones))
    return generic if generic else paths


def _without_degenerate(condition: Condition, ones: Set[str]) -> Condition:
    """``condition`` without the parts of each ``or`` that are degenerate, unless all of them are."""
    if isinstance(condition, AllOf):
        return all_of(*(_without_degenerate(part, ones) for part in condition.parts))
    if isinstance(condition, AnyOf):
        kept = [part for part in condition.parts if not _is_degenerate(part, ones)]
        return any_of(*(_without_degenerate(part, ones) for part in kept or condition.parts))
    return condition


def _generic_parts(condition: Condition, fixed: Set[str]) -> GuardParts:
    """The parts of ``condition`` where no size is 0 or 1 but those in ``fixed``, or all when it holds nowhere else."""
    path = Path(when=_without_degenerate(condition, fixed), shape=())
    parts = path.parts(generic=True)
    return path.parts() if parts.other == sr.cases.FALSE else parts


def _refuses(condition: Condition, call: Mapping[str, int], seen: Mapping[str, Set[int]]) -> bool:
    """Whether ``condition`` does not hold for ``call``. A size that it does not show is one that other calls give."""
    left = condition.substitute(call)
    names = left.names()
    if len(names) == 1 and (sizes := seen.get(names[0])):
        return all(left.substitute({names[0]: size}) == sr.cases.FALSE for size in sizes)
    return left == sr.cases.FALSE


def _small_axes(
    condition: Condition, call: Mapping[str, int], seen: Mapping[str, Set[int]]
) -> frozenset[str] | None:
    """The axes that must have size 0 or 1 for ``condition`` to hold for ``call``, None when it does not hold.

    ``x + y`` needs ``a == 1 or b == 1 or a == b``. A call with the sizes 4 and 1 needs ``b == 1``, one with
    1 and 1 needs no axis of size 1, since the sizes are equal.
    """
    if isinstance(condition, (AllOf, AnyOf)):
        found = [_small_axes(part, call, seen) for part in condition.parts]
        held = [axes for axes in found if axes is not None]
        if isinstance(condition, AnyOf):
            return min(held, key=len, default=None)
        return frozenset().union(*held) if len(held) == len(found) else None
    if isinstance(condition, Compare) and condition.op == "!=":
        return frozenset()  # only what tells one path from another: `a != 1`
    if _refuses(condition, call, seen):
        return None
    pinned = frozenset(axis for axis, size in condition.pins().items() if size in (0, 1))
    return pinned.union(*_small_totals(condition))


def _axes_of_size_one(
    fc: FunctionChain, paths: tuple[Path, ...], parts: GuardParts, seen: Mapping[str, Set[int]]
) -> set[str]:
    """The axes that can have size 1 where ``parts`` give them another size.

    ``o.expand(n, 5)`` repeats an axis of size 1. An axis that ``x + y``
    repeats counts when a call of the function shows it: ``f(np.ones((4, 3)), np.ones((1, 3)))``.
    """
    ones = {axis for group in parts.same for axis in group} | {a for a, size in parts.solved.items() if size != 1}
    ones &= fc.repeated
    for call in fc.seen_calls:
        needed = [axes for path in paths if (axes := _small_axes(path.when, call, seen)) is not None]
        ones.update(
            axis for axis in min(needed, key=len, default=())
            if call.get(axis) == 1 and not _keeps_size(axis, parts, call)
        )
    return ones


def _keeps_size(axis: str, parts: GuardParts, call: Mapping[str, int]) -> bool:
    """Whether ``axis``, of size 1 in ``call``, has the size there that ``parts`` say: 1 in ``x`` and in ``y``.

    ``x[1:]`` has one path for a size of 1 and one for more, but it repeats nothing.
    """
    groups = [group for group in parts.same if axis in group]
    solved = [(name, size) for name, size in parts.solved.items() if axis == name or axis in sr.forms.names(size)]
    return axis not in parts.other.names() and all(call.get(other) == 1 for group in groups for other in group) and all(
        name in call and _with_sizes(size, {**call}) == call[name] for name, size in solved
    )


# Steps that give an array with no axes for an array, and a number for a NumPy number.
_VIEWS = frozenset({"reshape", "transpose", "swapaxes", "moveaxis", "squeeze"})
_ARRAYS = frozenset({"where", "tensordot", "broadcast_to"})


def _gives_array(fc: FunctionChain, value: Any) -> bool:
    """Whether a result of NumPy that has no axes is an array for sure, and not a number as ``x[0]`` is."""
    if not isinstance(value, Ref) or isinstance(value.to, str):
        return True
    assert fc.chain is not None
    step = fc.chain.steps[value.to]
    if step.rule == "index":
        key = step.args[1]
        return any(item is Ellipsis for item in (key if isinstance(key, tuple) else (key,)))
    if step.rule in _ARRAYS or (step.rule == "like" and not isinstance(step.args[0], Ref)):
        return True
    if step.rule not in _VIEWS and value.to not in fc.same_kind:
        return False
    operand = step.args[0]
    if _gives_array(fc, operand):
        return True
    try:
        known = sr.requires(Chain(inputs=fc.chain.inputs, steps=fc.chain.steps[: operand.to + 1]), facts=fc.facts)
    except (ValueError, UnsupportedArgument):
        return False
    return bool(known.paths) and not known.open and all(
        path.shape and not any(isinstance(size, Run) for size in path.shape) for path in known.paths
    )


def _branches(condition: Condition) -> list[tuple[Condition, ...]]:
    """The conditions with no ``or`` that together say what ``condition`` says, nothing when they are too many."""
    if isinstance(condition, AnyOf):
        found = [branch for part in condition.parts for branch in _branches(part)]
    elif isinstance(condition, AllOf):
        options = [_branches(part) for part in condition.parts]
        chosen = itertools.islice(itertools.product(*options), MAX_CASES + 1)
        found = [tuple(itertools.chain.from_iterable(parts)) for parts in chosen]
    else:
        return [(condition,)]
    return found if len(found) <= MAX_CASES else []


def _is_limit(condition: Condition, least: bool) -> bool:
    """Whether ``condition`` is ``x <= 1``, or ``x >= 2`` for the ``least`` size, for one axis ``x``."""
    names = condition.names()
    if not isinstance(condition, Compare) or condition.op == "==" or len(names) != 1:
        return False
    at = [condition.substitute({names[0]: size}) for size in (0, 10**9)]
    return at == ([sr.cases.FALSE, sr.cases.TRUE] if least else [sr.cases.TRUE, sr.cases.FALSE])


def _equal_in_each(branches: Iterable[tuple[Condition, ...]], axes: Iterable[str]) -> list[frozenset[str]]:
    """The groups of ``axes`` that have one size in each of ``branches``.

    ``(x == m and x == s) or (x == 1 and m == s)`` gives ``m`` and ``s``.
    """
    keys: dict[str, tuple[int, ...]] = dict.fromkeys(axes, ())
    for branch in branches:
        group = {axis: i for i, axis in enumerate(keys)}
        for terms in (dict(diff.terms) for condition in branch if (diff := _difference(condition)) is not None):
            names = [factors[0] for factors in terms if len(factors) == 1]
            numbers = [group[str(name)] for name in names if name in group]
            if len(numbers) == len(terms) == 2 and set(terms.values()) == {1, -1}:
                new, old = numbers
                group = {axis: new if number == old else number for axis, number in group.items()}
        keys = {axis: (*key, group[axis]) for axis, key in keys.items()}
    found = [frozenset(axis for axis in keys if keys[axis] == key) for key in dict.fromkeys(keys.values())]
    return [group for group in found if len(group) > 1]


def _with_extra_equalities(
    fc: FunctionChain, parts: GuardParts, ones: Set[str], seen: Mapping[str, Set[int]]
) -> GuardParts:
    """``parts`` with the linear equalities that hold unless an axis is stretched from size 1.

    ``np.diff(offsets)[:, None] + signal[:, 1:]`` gives ``o == 2 or o-1 == b``, where ``o == 2`` is the
    case ``o-1 == 1``. The equality gives ``o -> b+1``. For ``y[1:] + x[1:]`` it is ``x == 2 or y == 2 or
    x-1 == y-1``. When a call of the function needs ``o == 2``, the size of ``o`` is ``ANY``.
    For ``y[2:] + x[2:]`` there is also ``x <= 1 and y <= 1``, where both parts are empty.
    An equality that holds in each case is taken too.
    """
    order = [axis for name in fc.array_params for axis in fc.param_axis_names[name]]
    same, solved, other = list(parts.same), dict(parts.solved), []
    for clause in parts.other.parts if isinstance(parts.other, AllOf) else (parts.other,):
        other.append(clause)
        if not isinstance(clause, AnyOf):
            continue
        branches = [(branch, all_of(*branch).pins()) for branch in _branches(clause)]
        if branches:
            same += [group for group in _equal_in_each([branch for branch, _ in branches], order) if group not in same]
        pinned = {axis for _, pins in branches for axis in pins if axis in order}
        limits = [part for branch, _ in branches for part in branch if _is_limit(part, least=False)]
        kept = [
            branch for branch, pins in branches if not pins and not any(_is_limit(part, least=False) for part in branch)
        ]
        if len(kept) != 1 or not pinned or pinned & (ones | set(solved)):
            continue
        left = [part for part in kept[0] if not (limits and _is_limit(part, least=True))]
        for equality in kept[0]:
            if (diff := _difference(equality)) is None:
                continue
            stretched = {
                axis for call in fc.seen_calls if _refuses(equality, call, seen)
                for _, pins in branches for axis, size in pins.items() if call.get(axis) == size
            } | {
                axis for call in fc.seen_calls if _refuses(equality, call, seen)
                for part in limits for axis in part.names() if part.substitute(call) == sr.cases.TRUE
            }
            if stretched:
                solved.update(dict.fromkeys(stretched, sr.ANY))
                continue
            if any(isinstance(solved.get(axis), AnyDim) for axis in sr.forms.names(diff)):
                continue
            held = {axis: size for axis, size in solved.items() if isinstance(size, (int, PolyForm))}
            size = sr.forms.substitute(diff, held)
            terms = dict(size.terms)
            if len(terms) == 2 and set(terms.values()) == {1, -1} and all(len(f) == 1 and f[0] in order for f in terms):
                same.append(frozenset(str(factors[0]) for factors in terms))
                left.remove(equality)
                other[-1] = all_of(*left)
                continue
            found = []
            for axis in pinned - set(solved):
                sign = terms.get((axis,), 0)
                rest = PolyForm(tuple((factors, -sign * c) for factors, c in size.terms if factors != (axis,)))
                if sign in (1, -1) and rest.terms and axis not in sr.forms.names(rest):
                    # `y -> x+1` says the same as `x -> y-1`, with no lower limit.
                    found.append((any(c < 0 for _, c in rest.terms), -order.index(axis), axis, rest))
            if found:
                _, _, axis, rest = min(found)
                solved[axis] = sr.dim(rest)
                left.remove(equality)
                other[-1] = all_of(*left)
    return _replace_parts(replace(parts, other=all_of(*other)), same, solved)


def _replace_parts(parts: GuardParts, same: Iterable[frozenset[str]], solved: Mapping[str, Dim]) -> GuardParts:
    """``parts`` with other equal and solved sizes. A size that is solved from another solved one is written out."""
    known = dict(solved)
    for _ in known:
        known = {axis: _with_sizes(size, known) for axis, size in known.items()}
    return GuardParts(
        same=tuple(same),
        solved=known,  # type: ignore[arg-type]
        bounds=parts.bounds,
        divides=parts.divides,
        other=parts.other,
    )


def _format_guard_notes(
    parts: GuardParts,
    rename: Mapping[str, str],
    solved_dims: Mapping[str, Dim],
) -> tuple[str, ...]:
    """Format residual preconditions (bounds, divisibility, other) in user-facing dim names."""
    notes: list[str] = []
    display_map: dict[str, str] = dict(rename)
    for internal, expr in solved_dims.items():
        if isinstance(expr, AnyDim):
            param, _, axis = internal.rpartition("__")
            display_map.setdefault(internal, f"{param}.shape[{axis}]")
        display_map.setdefault(internal, _format_linear_dim(expr, rename))

    def rewrite_names(text: str) -> str:
        # Replace internal axis identifiers (e.g. `x__0`) longest-first.
        for internal in sorted(display_map, key=len, reverse=True):
            text = text.replace(internal, display_map[internal])
        return text

    bounds_str = str(parts.bounds)
    if bounds_str and bounds_str != "Facts()":
        # `Facts(w__1 >= 2)` -> `w1 >= 2`
        inner = bounds_str.removeprefix("Facts(").removesuffix(")")
        if inner:
            notes.append(rewrite_names(inner))
    for div in parts.divides:
        notes.append(rewrite_names(str(div)))
    other_str = str(parts.other)
    if other_str and other_str != "True":
        notes.append(rewrite_names(other_str))
    return tuple(dict.fromkeys(notes))


def _is_made_of(fc: FunctionChain, param: str, rules: frozenset[str] | None = None) -> bool:
    """Whether the returned array is computed from ``param``, by steps of ``rules`` alone when they are given."""
    steps = fc.chain.steps if fc.chain is not None and fc.has_return_array else ()

    def reads(value: Any) -> bool:
        if isinstance(value, Ref):
            if isinstance(value.to, str):
                return value.to == param
            step = steps[value.to]
            return (rules is None or step.rule in rules) and reads(step.args)
        return type(value) in (list, tuple) and any(map(reads, value))

    return bool(steps) and reads(Ref(len(steps) - 1))


def _with_defaults(fc: FunctionChain, params: dict[str, ArraySpec]) -> tuple[dict[str, ArraySpec], bool]:
    """The annotations that also hold for the defaults, and whether the return shape holds for them.

    ``w=None`` gives ``F64[n] | None``. mypy checks another default against
    the annotation, and no array has the size ``n`` of every call: such a
    parameter gets no annotation.
    """
    out, holds = dict(params), True
    for name, default in default_values(fc.node):
        if name not in fc.param_ranks:
            continue
        spec = params.get(name)
        without_names = not any(isinstance(sub, ast.Name) for sub in ast.walk(default))  # a number, and no array
        if isinstance(default, ast.Constant) and default.value is None:
            if spec is not None:
                out[name] = replace(spec, optional=True)
            holds = holds and not _is_made_of(fc, name, frozenset({"like"}))
        elif without_names or (spec is not None and any(d != "int" and not is_int_token(d) for d in spec.dims)):
            out.pop(name, None)
            holds = holds and not _is_made_of(fc, name)
    return out, holds


def solve_function(
    fc: FunctionChain,
    *,
    default_dtype: str | None,
    existing_annotated_params: set[str],
    has_existing_return: bool,
    forbidden_names: set[str] | None = None,
) -> InferredFunction:
    """Solve ``fc`` with ``shaperules.requires`` and build an ``InferredFunction``."""
    # Check dtypes before solving: every parameter we plan to annotate needs a head.
    resolved_param_dtypes: dict[str, str] = {}
    for pname in fc.array_params:
        dt = fc.param_dtypes.get(pname)
        if dt in (None, UNKNOWN_DTYPE):
            dt = default_dtype
        if dt is None:
            return InferredFunction(
                name=fc.node.name,
                qualname=fc.qualname,
                lineno=fc.node.lineno,
                library=fc.library,
                skipped_reason=(
                    f"dtype of parameter {pname!r} is unknown "
                    "(pass --default-dtype, e.g. --default-dtype F64)"
                ),
            )
        resolved_param_dtypes[pname] = dt

    if fc.chain is not None and fc.chain.steps:
        dialect = sr if fc.library == "numpy" else sr.library(fc.library)
        try:
            pre = dialect.requires(fc.chain, facts=fc.facts)
        except (ValueError, UnsupportedArgument) as exc:
            return InferredFunction(
                name=fc.node.name,
                qualname=fc.qualname,
                lineno=fc.node.lineno,
                library=fc.library,
                complete=False,
                skipped_reason=f"outside supported envelope: {exc}",
            )
        if not pre.paths:
            # All paths refused (potential bug in the function!) or open with no closed path.
            reason = (
                f"no valid shape path ({pre.open[0].reason})"
                if pre.open
                else "calls in body have no satisfiable shape precondition"
            )
            return InferredFunction(
                name=fc.node.name,
                qualname=fc.qualname,
                lineno=fc.node.lineno,
                library=fc.library,
                complete=False,
                skipped_reason=reason,
            )
        seen: dict[str, set[int]] = {}
        for call in fc.seen_calls:
            for axis, size in call.items():
                seen.setdefault(axis, set()).add(size)
        # `np.squeeze(x, 1)` takes a size of 1 only.
        pins = [path.when.pins() for path in pre.paths]
        fixed = {axis for axis, size in pins[0].items() if size == 1 and all(other.get(axis) == 1 for other in pins)}
        selected = _select_generic_paths(pre.paths, fixed)
        # Prefer the generic path when there is a single non-degenerate path.
        parts = _generic_parts(selected[0].when if len(selected) == 1 else pre.guard, fixed)
        full = _with_extra_equalities(fc, parts, frozenset(), seen)
        ones = _axes_of_size_one(fc, pre.paths, full, seen) - fixed
        if ones:
            selected = _select_generic_paths(pre.paths, ones | fixed)
            condition = _without_degenerate(any_of(*(path.when for path in selected)), ones | fixed)
            parts = Path(when=condition, shape=()).parts()
            full = _with_extra_equalities(fc, parts, ones, seen)
            # What another step says of an axis holds. A name of its own would say that it differs from the others.
            free = ones - set(parts.solved) - {axis for group in parts.same if not group <= ones for axis in group}
            full = _replace_parts(full, full.same, {**full.solved, **dict.fromkeys(free, sr.ANY)})
        parts = full
        complete = pre.complete and not fc.incomplete_reasons
        return_shape = selected[0].shape if fc.has_return_array else None
        # With these the shape depends on the call, unless `_declared_return` finds that it does not.
        several = bool(ones) or len(selected) > 1 or any(len(p.shape) != len(selected[0].shape) for p in pre.paths)
    else:
        parts = GuardParts(
            same=(),
            solved={},  # type: ignore[arg-type]
            bounds=sr.Facts(),
            divides=(),
            other=sr.cases.TRUE,
        )
        complete = not fc.incomplete_reasons
        return_shape = None
        several = False

    declared = _declared_sizes(fc, existing_annotated_params)
    rename, solved_dims = _choose_canonical_names(
        fc, parts, forbidden=forbidden_names or set(), declared=declared
    )
    if return_shape is not None and not has_existing_return:
        dialect = sr if fc.library == "numpy" else sr.library(fc.library)
        written = {axis: size if _is_linear_dim(size) else sr.ANY for axis, size in solved_dims.items()}
        if declared or several:
            return_shape = _declared_return(fc, written, rename, dialect)
        else:
            return_shape = tuple(size if isinstance(size, Run) else _with_sizes(size, written) for size in return_shape)
        if return_shape is not None:
            return_shape = _seen_by_plugin(fc, return_shape, written, dialect)
    if return_shape == () and fc.library == "numpy" and fc.chain is not None:
        if not _gives_array(fc, Ref(len(fc.chain.steps) - 1)):
            return_shape = None

    def axis_token(internal: str) -> str:
        if internal in solved_dims:
            return _format_linear_dim(solved_dims[internal], rename)
        return rename[internal]

    inferred_params: dict[str, ArraySpec] = {}
    for pname in fc.array_params:
        if pname in existing_annotated_params:
            continue
        dims = tuple(axis_token(ax) for ax in fc.param_axis_names[pname])
        inferred_params[pname] = ArraySpec(head=resolved_param_dtypes[pname], dims=dims)
    inferred_params, holds_for_defaults = _with_defaults(fc, inferred_params)

    inferred_return: ArraySpec | None = None
    if not has_existing_return and return_shape is not None and holds_for_defaults:
        ret_dt = fc.return_dtype or default_dtype
        if ret_dt is not None and ret_dt != UNKNOWN_DTYPE:
            ret_dims = tuple(_format_linear_dim(d, rename) for d in return_shape)
            inferred_return = ArraySpec(head=ret_dt, dims=ret_dims)

    guard_notes = _format_guard_notes(parts, rename, solved_dims)

    return InferredFunction(
        name=fc.node.name,
        qualname=fc.qualname,
        lineno=fc.node.lineno,
        library=fc.library,
        params=inferred_params,
        returns=inferred_return,
        guard_notes=guard_notes,
        complete=complete,
    )


def annotated_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters of ``fn`` that already carry a user-written annotation."""
    all_params = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    return {p.arg for p in all_params if p.annotation is not None}
