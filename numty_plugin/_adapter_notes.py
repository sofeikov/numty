"""A note under mypy's own shape error: the view pipeline that gives the declared shape (issue #597).

An array returned, assigned to an annotated name or passed to a parameter
with other sizes than it declares is mypy's error, not numty's:
`Incompatible return value type (got ..., expected ...)`. When the two
shapes hold the same values and one pipeline of views takes the first to
the second, this module adds it as code: `x.reshape((B, T, H,
D)).swapaxes(1, 2) gives (B, H, T, D), the declared shape`. shaperules
proves the pipeline for every value of the names, and
`numty_infer._adapters` picks the one that is not a guess. An axis of a
product is cut only for a parameter as it came (`_annotations`): its
annotation `H*D` says `H` rows of `D`. In any other array it can be `D`
rows of `H`, and the type does not say so.

No plugin hook runs when mypy compares a returned type with the declared
one. The hold on the error is an `ErrorWatcher`, the class mypy itself
puts on a stack to see errors as they are made. Ours is at the bottom of
the stack (`watch_errors`), so an error of a trial that mypy drops never
reaches it. It looks at an error the second time mypy shows it, just
before the error is recorded and after `# type: ignore` was applied: a
silenced error has no note, and a note never stands without its error.
mypy stores the note with the error, so a run from the cache prints the
same.

Top-level imports go to earlier layers only (tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mypy.argmap import map_actuals_to_formals
from mypy.checker_state import checker_state
from mypy.errorcodes import ARG_TYPE, ASSIGNMENT, RETURN_VALUE
from mypy.errors import ErrorInfo, Errors, ErrorWatcher
from mypy.nodes import (
    AssignmentStmt, CallExpr, Expression, FloatExpr, FuncItem, IndexExpr, IntExpr, LambdaExpr, MemberExpr, NameExpr,
    OpExpr, ReturnStmt, TypeInfo, UnaryExpr, Var,
)
from mypy.types import AnyType, CallableType, Instance, Type, TypeOfAny, TypeVarType, get_proper_type
from shaperules import forms as _sf
from shaperules.forms import PolyForm

from numty_infer._adapters import choose_adapter, copies, render, whole_axes, written_axes

from ._bindings import _count_var_assignments, _walk_nodes
from ._callbind import _formal_name, _strip_optional
from ._errors import _swallowed
from ._exprs import _expr_str, _iter_tvarlikes, _resolve_dim
from ._forms import _names, _substitute
from ._library import (
    JAX_ARRAY_FULLNAME, MLX_ARRAY_FULLNAME, STRICT_ARRAY_FULLNAME, TORCH_PARAMETER_FULLNAME, TORCH_TENSOR_FULLNAME,
    both_arrays_mode,
)
from ._repairs import namespace_name
from ._rules import Dim, _compared
from ._types import _dim_value, _named_size, _ndarray_parts, _rule_size
from ._unknowns import source_path

if TYPE_CHECKING:
    from mypy.checker import TypeChecker

_CODES = (RETURN_VALUE, ASSIGNMENT, ARG_TYPE)
_LONGEST_OPERAND = 40
_LIBRARIES = {
    JAX_ARRAY_FULLNAME: "jax", TORCH_TENSOR_FULLNAME: "torch", MLX_ARRAY_FULLNAME: "mlx",
    STRICT_ARRAY_FULLNAME: "array-api-strict",
}
# The operators that keep each value of an array at its place.
_ARITHMETIC = frozenset({"+", "-", "*", "/", "//", "%", "**"})

Dims = list[int | Type]


@dataclass(frozen=True, slots=True)
class _Mismatch:
    """An expression whose sizes are not the declared ones.

    Attributes:
        expr: The expression.
        actual: Its type.
        declared: The declared type, None when `dims` gives the sizes.
        dims: The sizes a parameter asks for, in the caller's names.
        what: What declares the shape, for the note.
    """

    expr: Expression
    actual: Type
    declared: Type
    dims: tuple[Dim, ...] | None = None
    what: str = "the declared shape"


class _Notes:
    """The filter of the bottom watcher: records an error itself when it has a note to put under it."""

    def __init__(self, errors: Errors) -> None:
        self.errors = errors
        self.watcher: ErrorWatcher | None = None
        self.seen: ErrorInfo | None = None

    def __call__(self, file: str, info: ErrorInfo) -> bool:
        if self.watcher is not None:
            # numty asks the innermost watcher whether a trial has failed
            # (`_trial_failed`). This one is no trial: it never has.
            self.watcher._has_new_errors = False
        if info.severity != "error" or info.code not in _CODES:
            return False
        if self.seen is not info:
            self.seen = info  # from `Errors.add_error_info`: ignore comments come next
            return False
        self.seen = None  # `Errors._add_error_info`: the error is about to be recorded
        if info.hidden:
            return False
        try:
            message = _adapter_note(self.errors, file, info)
        except Exception:
            _swallowed(None, "_adapter_note")
            return False
        if message is None:
            return False
        # A third look at `info` is a first one to `seen`: it is recorded.
        self.errors._add_error_info(file, info)
        self.seen = None
        self.errors.note_for_info(file, info, message, info.code)
        return True


def _is_watched(errors: Errors) -> bool:
    """Whether the note writer is at the bottom of a watcher stack.

    mypy builds one `Errors` for a run, and dmypy empties it between
    runs, so only the stack itself can say.
    """
    return bool(errors._watchers) and isinstance(errors._watchers[0]._filter, _Notes)


# The `Errors` of the run, for a hook lookup that has no context yet.
_LAST: list[Errors] = []


def watch_errors(errors: Errors | None) -> None:
    """Put the note writer at the bottom of a watcher stack, once."""
    if errors is None or _is_watched(errors):
        return
    notes = _Notes(errors)
    notes.watcher = ErrorWatcher(errors, filter_errors=notes)
    errors._watchers.insert(0, notes.watcher)
    _LAST[:] = [errors]


def is_watching() -> bool:
    """Whether the notes have started in this run."""
    return bool(_LAST) and _is_watched(_LAST[0])


def stop_watching() -> None:
    """Forget the `Errors` of an earlier run in this process."""
    _LAST.clear()


def watch_checker() -> None:
    """`watch_errors` for the checker that is running, if one is."""
    checker = _checker()
    if checker is not None:
        watch_errors(checker.errors)


def watch_analyzer(ctx: Any) -> None:
    """`watch_errors` for the semantic analyzer behind an `AnalyzeTypeContext`: type checking shares its `Errors`."""
    watch_errors(getattr(getattr(ctx.api, "api", None), "errors", None))


def _checker() -> TypeChecker | None:
    return cast("TypeChecker | None", checker_state.type_checker)


def _adapter_note(errors: Errors, file: str, info: ErrorInfo) -> str | None:
    """The note for an error, None when nothing is proven or more than one pipeline would do."""
    checker = _checker()
    if checker is None or checker.errors is not errors or errors.file != file:
        return None
    with both_arrays_mode():
        found = _mismatch(checker, info)
        if found is None:
            return None
        # `x` of type `F32[N, M] | None` has no method to call: `_parts` of a union is None.
        actual, declared = _parts(found.actual), _parts(_strip_optional(found.declared))
        if actual is None or declared is None or actual[0] != declared[0]:
            return None
        library = _LIBRARIES.get(actual[0], "numpy")
        xp = namespace_name(checker.scope.stack)
        if xp is None and library == "array-api-strict":
            return None
        source = _sizes(actual[1])
        target = found.dims if found.dims is not None else _sizes(declared[1])
        if source is None or target is None:
            return None
        sizes = _size_texts(checker, found.expr, source)
    text = _annotations(checker.scope.current_function(), found.expr)
    axes = whole_axes(source, closed=True) if text is None else written_axes(text, source, _size_name)
    steps = choose_adapter(library, source, target, axes)
    if steps is None:
        return None
    remark = "; it copies the data" if library == "numpy" and copies(source, steps) else ""
    if remark and _sf_names(source):
        remark += " unless an axis has size 0 or 1"
    code = render(_operand(checker, found.expr), source, steps, library, sizes.get, _size_name, xp or "xp").code
    shape = ", ".join(_size_name(size) for size in target) + ("," if len(target) == 1 else "")
    return f"{code} gives ({shape}), {found.what}{remark}"


def _annotations(function: FuncItem | None, expr: Expression) -> str | None:
    """The annotations behind an expression, None for one that is not a parameter or arithmetic on parameters.

    Only those show how the axes lie. `x.ravel()` of an `(N, M)` has the
    size `N*M` as well, in whatever order `M*N` is written elsewhere.
    """
    if isinstance(expr, (IntExpr, FloatExpr)):
        return ""
    if isinstance(expr, NameExpr) and function is not None:
        given = next((arg for arg in function.arguments if arg.variable is expr.node), None)
        if given is None or _count_var_assignments(function, expr.name, deep=True)[0]:
            return None
        return str(given.type_annotation)
    if isinstance(expr, UnaryExpr):
        return _annotations(function, expr.expr)
    if not isinstance(expr, OpExpr) or expr.op not in _ARITHMETIC:
        return None
    left, right = _annotations(function, expr.left), _annotations(function, expr.right)
    return None if left is None or right is None else f"{left} {right}"


def _parts(tp: Type) -> tuple[str, Dims] | None:
    """The array class and the sizes of a type."""
    proper = get_proper_type(tp)
    parts = _ndarray_parts(proper)
    if parts is None or not isinstance(proper, Instance):
        return None
    name = proper.type.fullname
    return (TORCH_TENSOR_FULLNAME if name == TORCH_PARAMETER_FULLNAME else name), parts[0]


def _sizes(dims: Sequence[int | Type]) -> tuple[Dim, ...] | None:
    """Sizes for shaperules, None when one is not a literal or spelled over names alone."""
    if not all(d >= 0 if isinstance(d, int) else _named_size(d) for d in dims):
        return None
    held: dict[object, int | Type] = {}
    return tuple(cast(Dim, _rule_size(d, held)) for d in dims)


def _sf_names(sizes: Sequence[Dim]) -> bool:
    return any(isinstance(size, PolyForm) for size in sizes)


def _size_name(size: Dim) -> str:
    return _expr_str(size) if isinstance(size, PolyForm) else str(size)


# --- which expression the error is about -----------------------------------


def _mismatch(checker: TypeChecker, info: ErrorInfo) -> _Mismatch | None:
    """What was given and what was declared, for the expression a mypy error points at."""
    at = (info.line, info.column, info.end_line, info.end_column)

    def pointed(expr: Expression | None) -> bool:
        return expr is not None and (expr.line, expr.column, expr.end_line, expr.end_column) == at

    function = checker.scope.current_function()
    for node in _walk_nodes(function if function is not None else checker.tree.defs, info.line):
        if info.code is RETURN_VALUE and isinstance(node, ReturnStmt) and pointed(node.expr):
            return _returned(checker, function, node)
        if info.code is ASSIGNMENT and isinstance(node, AssignmentStmt) and pointed(node.rvalue):
            return _assigned(checker, node)
        if info.code is ARG_TYPE and isinstance(node, CallExpr):
            for i, arg in enumerate(node.args):
                if pointed(arg):
                    return _passed(checker, node, i)
    return None


def _type_of(checker: TypeChecker, expr: Expression) -> Type | None:
    """The type mypy gave an expression.

    `return attn(x)` is checked twice, with the declared return type as
    context and without. mypy then reports the errors of the first check
    before it keeps the types of that check, so `x` may have no type yet
    when its error arrives. It is checked again, the way mypy itself
    does it: no error, type or narrowing of this check is kept.
    """
    known = checker.lookup_type_or_none(expr)
    if known is not None:
        return known
    unkept = checker.binder.frame_context(can_skip=False, discard=True)
    with checker.msg.filter_errors(), checker.local_type_map, unkept:
        return checker.expr_checker.accept(expr)


def _returned(checker: TypeChecker, function: FuncItem | None, stmt: ReturnStmt) -> _Mismatch | None:
    if function is None or stmt.expr is None or not checker.return_types:
        return None
    if isinstance(function, LambdaExpr) or function.is_generator:
        return None
    declared = checker.return_types[-1]
    if function.is_coroutine:
        declared = checker.get_coroutine_return_type(declared)
    actual = _type_of(checker, stmt.expr)
    return None if actual is None else _Mismatch(stmt.expr, actual, declared)


def _assigned(checker: TypeChecker, stmt: AssignmentStmt) -> _Mismatch | None:
    """`y: F32[M, N] = x`, and a later `y = x` or `self.y = x` where the annotation is elsewhere."""
    if len(stmt.lvalues) != 1:
        return None
    target = stmt.lvalues[0]
    declared: Type | None = None
    if isinstance(target, NameExpr) and isinstance(target.node, Var) and not target.node.is_inferred:
        declared = target.node.type
    elif isinstance(target, MemberExpr):
        owner = _type_of(checker, target.expr)
        instance = get_proper_type(owner) if owner is not None else None
        member = instance.type.get(target.name) if isinstance(instance, Instance) else None
        if member is not None and isinstance(member.node, Var):
            annotated = not member.node.is_inferred or member.node.explicit_self_type
            if annotated and not member.node.is_property:
                declared = _type_of(checker, target)
    actual = _type_of(checker, stmt.rvalue)
    if declared is None or actual is None:
        return None
    return _Mismatch(stmt.rvalue, actual, declared)


# --- the shape a parameter asks for, in the caller's names ------------------


def _passed(checker: TypeChecker, call: CallExpr, index: int) -> _Mismatch | None:
    """An argument against its parameter, with the parameter's sizes put in the caller's names.

    `attn(q: F32[B, H, T, D], w: F32[H])` called with a `w` of `K` sizes
    asks for `K` heads. A name that the other arguments bind is what they
    bind it to, and must be one size. A name they do not bind is taken as
    the caller's own name, when the argument has that name among its
    sizes; mypy binds it to that size once the shape fits. Anything else
    is not known here, and there is no note.
    """
    actual = _type_of(checker, call.args[index])
    callee = _type_of(checker, call.callee)
    sig = get_proper_type(callee) if callee is not None else None
    if actual is None or not isinstance(sig, CallableType):
        return None
    given = [_type_of(checker, arg) for arg in call.args]
    unknown = AnyType(TypeOfAny.special_form)
    formals = map_actuals_to_formals(
        call.arg_kinds, call.arg_names, sig.arg_kinds, sig.arg_names, lambda i: given[i] or unknown
    )
    own = [formal for formal, actuals in enumerate(formals) if index in actuals]
    if len(own) != 1 or formals[own[0]] != [index] or call.arg_kinds[index].is_star():
        return None
    formal = sig.arg_types[own[0]]
    wanted, held = _parts(_strip_optional(formal)), _parts(actual)
    if wanted is None or held is None or _sizes(held[1]) is None or _sizes(wanted[1]) is None:
        return None
    bound, unsure = _bound_names(sig, formals, own[0], given)
    same = {name for d in held[1] for name in _dim_names(d)}
    info = getattr(sig.definition, "info", None)
    of_class = {tv.fullname for tv in info.defn.type_vars} if isinstance(info, TypeInfo) and info else set()
    dims: list[Dim] = []
    for d in wanted[1]:
        form = _resolve_dim(d)
        if form is None:
            return None
        for name in _names(form):
            if name in bound:
                continue
            if name in unsure or name not in same or (name in of_class and _sf.as_name(form) is None):
                return None
        dims.append(_compared(_substitute(form, bound)))
    return _Mismatch(
        call.args[index], actual, formal, tuple(dims), f"the shape argument '{_formal_name(sig, own[0])}' takes"
    )


def _dim_names(d: int | Type) -> tuple[str, ...]:
    form = _resolve_dim(d)
    return () if form is None else _names(form)


def _bound_names(
    sig: CallableType, formals: Sequence[Sequence[int]], own: int, given: Sequence[Type | None]
) -> tuple[dict[str, int | PolyForm], set[str]]:
    """The sizes the other arguments give the callee's names, and the names they leave in doubt.

    A name is in doubt when an argument mentions it in a way not read
    here: inside a formula or a container, at an unknown size, or at two
    different sizes.
    """
    bound: dict[str, int | PolyForm] = {}
    unsure: set[str] = set()
    for i, actuals in enumerate(formals):
        if i == own or not actuals:
            continue
        formal = sig.arg_types[i]
        actual = given[actuals[0]] if len(actuals) == 1 else None
        wanted = _parts(_strip_optional(formal))
        held = _parts(_strip_optional(actual)) if actual is not None else None
        pairs: list[tuple[int | Type, int | Type | None]] = []
        if wanted is not None and held is not None and len(wanted[1]) == len(held[1]):
            pairs = list(zip(wanted[1], held[1]))
        elif isinstance(scalar := get_proper_type(formal), TypeVarType) and actual is not None:
            pairs = [(scalar, _dim_value(actual))]
        else:
            unsure.update(name for tv in _iter_tvarlikes(formal) for name in _dim_names(tv))
        for d, size in pairs:
            form = _resolve_dim(d)
            name = _sf.as_name(form)
            known = size is not None and (size >= 0 if isinstance(size, int) else _named_size(size))
            value = _resolve_dim(size) if known and size is not None else None
            if name is None or value is None or bound.setdefault(name, value) != value:
                unsure.update(_dim_names(d))
    return {name: value for name, value in bound.items() if name not in unsure}, unsure


# --- the code of the note ---------------------------------------------------


def _operand(checker: TypeChecker, expr: Expression) -> str:
    """The expression as written, `(...)` for a long one.

    The columns count bytes. Those of mypy's native parser are wrong on a
    line that is not ASCII, so nothing of such a line is shown.
    """
    if isinstance(expr, NameExpr):
        return expr.name
    try:
        with open(source_path(checker.path), "rb") as source:
            line = source.read().splitlines()[expr.line - 1]
        exact = expr.end_line == expr.line and (line.isascii() or not checker.options.native_parser)
        text = line[expr.column:expr.end_column].decode() if exact else ""
    except (OSError, IndexError, UnicodeDecodeError):
        text = ""
    if not text or len(text) > _LONGEST_OPERAND:
        return "(...)"
    return text if isinstance(expr, (MemberExpr, CallExpr, IndexExpr)) else f"({text})"


def _size_texts(checker: TypeChecker, expr: Expression, source: Sequence[Dim]) -> dict[Dim, str]:
    """An expression for each size the function already has: `x.shape[0]`, or a parameter that is the size."""
    texts: dict[Dim, str] = {}
    if isinstance(expr, NameExpr):
        for axis, size in enumerate(source):
            texts.setdefault(size, f"{expr.name}.shape[{axis}]")
    function = checker.scope.current_function()
    if function is None or isinstance(function, LambdaExpr):
        return texts
    arrays: list[tuple[str, Dims]] = []
    for argument in function.arguments:
        var = argument.variable
        if var.type is None or argument.kind.is_star():
            continue
        proper = get_proper_type(var.type)
        if isinstance(proper, TypeVarType):
            for size in _sizes([proper]) or ():
                texts.setdefault(size, var.name)
        elif (parts := _parts(proper) if isinstance(proper, Instance) else None) is not None:
            arrays.append((var.name, parts[1]))
    for name, dims in arrays:
        for axis, d in enumerate(dims):
            for size in _sizes([d]) or ():
                texts.setdefault(size, f"{name}.shape[{axis}]")
    return texts
