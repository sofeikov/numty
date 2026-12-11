"""Solve a lowered ``FunctionChain`` into an ``InferredFunction`` via shaperules 0.18.0."""
from __future__ import annotations

import ast
import keyword
from collections.abc import Mapping

import shaperules as sr
from shaperules import AnyDim, Dim, Run
from shaperules.cases import AllOf, AnyOf, Compare, Condition
from shaperules.chains import GuardParts, Path
from shaperules.forms import Floor, PolyForm

from ._chains import FunctionChain
from ._ir import ArraySpec, InferredFunction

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


def _choose_canonical_names(
    fc: FunctionChain,
    parts: GuardParts,
    forbidden: set[str],
) -> tuple[dict[str, str], dict[str, Dim]]:
    """Map every internal axis name to either a clean canonical name or a solved Dim.

    Returns ``(rename, solved_dims)`` where:
    - ``rename`` maps each free internal axis name (and all members of its
      ``parts.same`` equivalence class) to one clean identifier;
    - ``solved_dims`` maps internal axis names fixed by ``parts.solved`` to
      their solved ``Dim`` (e.g. ``3`` or ``2*c``).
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

    # Group internal axes by equivalence class representative (in first-seen order).
    classes: dict[str, list[str]] = {}
    for axis in ordered_axes:
        root = find(axis)
        classes.setdefault(root, []).append(axis)

    solved_dims: dict[str, Dim] = {}
    for name, expr in parts.solved.items():
        if name in parent:
            solved_dims[name] = expr

    used: set[str] = set(forbidden) | set(keyword.kwlist) | {"int"}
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

    return rename, solved_dims


def _select_generic_paths(paths: tuple[Path, ...]) -> tuple[Path, ...]:
    """Filter out degenerate paths that pin an input size to 0 or 1, if a generic path exists."""
    if len(paths) <= 1:
        return paths
    generic = tuple(
        p for p in paths if not any(v in (0, 1) for v in p.when.pins().values())
    )
    return generic if generic else paths


def _extra_solved_from_other(
    other: Condition,
    already_solved: set[str],
) -> dict[str, Dim]:
    """Extract linear equalities hidden inside stretch-at-1 ``or`` branches.

    For example, ``np.diff(offsets)[:, None] + signal[:, 1:]`` gives
    ``o == 2 or o-1 == b`` (``o == 2`` is the degenerate stretch case where
    ``o - 1 == 1``). Taking the non-pinned equality solves ``o -> b + 1``.
    """
    clauses: list[Condition]
    if isinstance(other, AllOf):
        clauses = list(other.parts)
    else:
        clauses = [other]

    extra: dict[str, Dim] = {}
    for clause in clauses:
        if not isinstance(clause, AnyOf) or len(clause.parts) != 2:
            continue
        pinned_side: str | None = None
        eq_side: Compare | None = None
        for branch in clause.parts:
            if (
                isinstance(branch, Compare)
                and branch.op == "=="
                and isinstance(branch.left, PolyForm)
                and isinstance(branch.right, int)
                and len(branch.left.terms) == 1
                and len(branch.left.terms[0][0]) == 1
                and isinstance(branch.left.terms[0][0][0], str)
                and branch.left.terms[0][1] == 1
            ):
                pinned_side = branch.left.terms[0][0][0]
            elif isinstance(branch, Compare) and branch.op == "==":
                eq_side = branch
        if pinned_side is None or eq_side is None or pinned_side in already_solved or pinned_side in extra:
            continue
        if not isinstance(eq_side.left, (int, PolyForm)) or not isinstance(eq_side.right, (int, PolyForm)):
            continue
        # Solve `eq_side.left == eq_side.right` for `pinned_side` if unit coefficient and linear.
        diff = sr.forms.sub(
            sr.forms.const(eq_side.left) if isinstance(eq_side.left, int) else eq_side.left,
            sr.forms.const(eq_side.right) if isinstance(eq_side.right, int) else eq_side.right,
        )
        if not _is_linear_dim(diff):
            continue
        # Find coefficient of `pinned_side` in `diff`.
        coeff = 0
        rest_terms: list[tuple[tuple[str | Floor, ...], int]] = []
        for factors, c in diff.terms:
            if factors == (pinned_side,):
                coeff = c
            else:
                rest_terms.append((factors, c))
        if coeff not in (1, -1) or not rest_terms:
            continue
        # diff == 0 => pinned_side = (-rest) / coeff
        sign = -1 if coeff == 1 else 1
        rhs = PolyForm(tuple((f, sign * c) for f, c in rest_terms))
        if _is_linear_dim(rhs):
            extra[pinned_side] = rhs
    return extra


def _format_guard_notes(
    parts: GuardParts,
    rename: Mapping[str, str],
    solved_dims: Mapping[str, Dim],
) -> tuple[str, ...]:
    """Format residual preconditions (bounds, divisibility, other) in user-facing dim names."""
    notes: list[str] = []
    display_map: dict[str, str] = dict(rename)
    for internal, expr in solved_dims.items():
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
    return tuple(notes)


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
        dt = fc.param_dtypes.get(pname) or default_dtype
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
        pre = dialect.requires(fc.chain, facts=fc.facts)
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
        selected = _select_generic_paths(pre.paths)
        # Prefer the generic path when there is a single non-degenerate path.
        parts = selected[0].parts(generic=True) if len(selected) == 1 else pre.parts(generic=True)
        complete = pre.complete and not fc.incomplete_reasons
        return_shape = selected[0].shape if (fc.has_return_array and len(selected) == 1) else None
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

    extra_solved = _extra_solved_from_other(parts.other, set(parts.solved))
    if extra_solved:
        merged_solved = dict(parts.solved)
        merged_solved.update(extra_solved)
        parts = GuardParts(
            same=parts.same,
            solved=merged_solved,  # type: ignore[arg-type]
            bounds=parts.bounds,
            divides=parts.divides,
            other=parts.other,
        )

    rename, solved_dims = _choose_canonical_names(
        fc, parts, forbidden=forbidden_names or set()
    )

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

    inferred_return: ArraySpec | None = None
    if not has_existing_return and return_shape is not None:
        ret_dt = fc.return_dtype or default_dtype
        if ret_dt is not None:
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
