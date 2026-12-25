"""Exact function precondition guards via ``shaperules.requires`` (issue #551).

Pure stdlib ``ast`` + ``shaperules`` — zero ``mypy`` imports — shared by
``numty_plugin`` (for ``reveal_guard`` notes) and ``numty_codmod`` (for
inserting ``if not (...): raise ValueError(...)`` runtime guards).

Unlike ``numty_infer`` (which projects generic paths to infer signatures on
unannotated code), this module reads a function's *declared* named sizes
directly into ``Chain.inputs`` and asks ``shaperules.requires`` for the exact
weakest guard in the parameters' own dim names, with strict completeness
tracking across straight-line code and branch-scoped ``if``/``assert`` facts.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import shaperules as sr
from shaperules import AnyDim, Dim, Run, Shape
from shaperules.cases import FALSE, TRUE, Condition, all_of, any_of, compare, divides, negate
from shaperules.chains import Chain, Ref, Step
from shaperules.forms import PolyForm

from ._bindings import (
    assigned,
    bound_names,
    default_values,
    hides_arguments,
    literal_items,
    module_functions,
    nonlocal_names,
    returns_inside,
    returns_to_caller,
    suppresses,
    unpack,
    walrus_names,
)
from ._chains import (
    _BINARY_BROADCAST_NP_FUNCS,
    _REDUCTION_NAMES,
    _SHAPE_CONSTRUCTORS,
    _SHAPE_PRESERVING_METHODS,
    _SHAPE_PRESERVING_NP_FUNCS,
    _bool_literal,
    _int_literal,
    _is_newaxis,
    _is_overloaded,
    _kwarg,
    _parse_int_or_tuple,
    _parse_pad_width,
    _step_shape,
    equal_batches,
)
from ._dialects import (
    ARRAY_API,
    JAX_NN_SHAPE_PRESERVING,
    TORCH_BINARY_BROADCAST_FUNCS,
    TORCH_CAST_METHODS,
    TORCH_REDUCTION_NAMES,
    TORCH_SHAPE_OF_OTHER,
    TORCH_SHAPE_PRESERVING_FUNCS,
    TORCH_SHAPE_PRESERVING_METHODS,
    LibAliases,
    adds_ends,
    adds_initial,
    aliases_of_module,
    argument,
    array_api_function,
    attr_of_dotted,
    detect_function_library,
    function_aliases,
    is_dotted_attr,
    is_namespace_call,
    keepdims_argument,
    module_head_libraries,
    out_argument,
    random_shape,
    reduction_arguments,
    sort_rule,
    states_total,
    torch_gives_pair,
    with_positional,
)
from ._ir import VALID_DTYPES
from ._numbers import Numbers

# Unary shape-preserving functions excluding `clip` (which has its own broadcast rule).
_UNARY_SHAPE_PRESERVING_NP = _SHAPE_PRESERVING_NP_FUNCS - frozenset({"clip"})
_UNARY_SHAPE_PRESERVING_METHODS = _SHAPE_PRESERVING_METHODS - frozenset({"clip"})
_UNARY_SHAPE_PRESERVING_TORCH = TORCH_SHAPE_PRESERVING_FUNCS - frozenset({"clip", "clamp"})
_UNARY_SHAPE_PRESERVING_TORCH_METHODS = TORCH_SHAPE_PRESERVING_METHODS - frozenset({"clip", "clamp"})

_EXITS = (ast.Raise, ast.Return, ast.Continue, ast.Break)
_COMPARISONS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
# How many branches that return may follow one another. Each doubles the paths to read.
_MAX_SPLITS = 5
_UNRESOLVED = object()


@dataclass(frozen=True, slots=True)
class FunctionGuard:
    """Computed size guard for one annotated function or method."""

    name: str
    qualname: str
    lineno: int
    library: str
    guard: Condition
    complete: bool
    incomplete_reasons: tuple[str, ...] = ()
    param_shapes: Mapping[str, Shape] = field(default_factory=dict)
    dim_exprs: Mapping[str, str] = field(default_factory=dict)
    no_copy: bool = False
    unsupported_no_copy: bool = False

    @property
    def is_trivial(self) -> bool:
        return self.guard == TRUE

    @property
    def is_unsatisfiable(self) -> bool:
        return self.guard == FALSE

    @property
    def guard_str(self) -> str:
        return str(self.guard)

    def runtime_expr(self) -> tuple[str | None, list[str]]:
        """Render ``guard`` in runtime Python using parameter ``.shape[i]`` accesses.

        Returns ``(expr, missing_names)``. When ``missing_names`` is non-empty,
        ``expr`` is ``None``.
        """
        missing = [n for n in self.guard.names() if n not in self.dim_exprs]
        if missing:
            return None, missing
        return self.guard.text(display=lambda n: self.dim_exprs[n]), []

    def format_note(self) -> str | None:
        """Format the mypy note message, or ``None`` when no note should be emitted.

        Design Q3 of #551:
        - always-true guard (when complete) -> no note;
        - always-false guard (when complete) -> no note (reported at the failing call);
        - non-trivial guard or incomplete guard -> note with Python guard text.
        """
        if self.unsupported_no_copy:
            return f"guard for {self.name}: no_copy is only supported for NumPy (got {self.library})"
        if self.complete and (self.is_trivial or self.is_unsatisfiable):
            return None
        prefix = f"guard (no_copy) for {self.name}" if self.no_copy else f"guard for {self.name}"
        if self.complete:
            return f"{prefix}: {self.guard_str}"
        why = "; ".join(self.incomplete_reasons) if self.incomplete_reasons else "open path"
        if self.is_trivial:
            return f"{prefix}: incomplete ({why})"
        if self.is_unsatisfiable:
            return f"{prefix}: False (incomplete: {why})"
        return f"{prefix}: {self.guard_str} (incomplete: {why})"


# ---------------------------------------------------------------------------
# Annotation parsing: extract exact declared shapes into Chain.inputs
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class LoweringTrace:
    """What the lowering made of each expression of a function (issue #597).

    `_repair` changes the source where a step came from, so it needs the
    way back from a step to its expression, and to know what the lowering
    left out. The lists are filled up to the function's ``return``. A
    lowering with a trace makes no guard: only the steps are asked for.

    Attributes:
        scalars: Given: the ids of the expressions that are known to be
            Python numbers. A product of an array and one of them is the
            array.
        nodes: The expression each step was made for.
        refs: By the id of an expression, the expression and its operand
            in the chain, None when it has none.
        steps: The steps.
        returned: The operand of the returned expression.
        facts: What the ``assert`` and ``raise`` lines above it say.
        unread: The tests of those lines that say more than `facts` holds.
    """

    scalars: set[int] = field(default_factory=set)
    nodes: list[ast.AST] = field(default_factory=list)
    refs: dict[int, tuple[ast.AST, Ref | None]] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    returned: Ref | None = None
    facts: sr.Facts = field(default_factory=sr.Facts)
    unread: list[ast.expr] = field(default_factory=list)

    def read(self, test: ast.expr, cond: Condition | None, facts: sr.Facts) -> None:
        """Note a guard line: its test, what it says of the sizes, and the facts after it."""
        if cond is None or cond.under(facts) is not True:
            self.unread.append(test)

    def record(self, expr: ast.AST, ref: Ref | None, steps: list[Step]) -> None:
        self.nodes.extend([expr] * (len(steps) - len(self.nodes)))
        self.refs[id(expr)] = (expr, ref)


def _parse_dim_token(tok: str) -> Dim | Run | None:
    """Parse one string-spec dim token (``'batch'``, ``'16'``, ``'2*c'``, ``'int'``, ``'*Ts'``)."""
    tok = tok.strip()
    if not tok:
        return None
    if tok == "..." or tok.startswith("*"):
        return sr.ANY_RUN
    if tok in ("int", "Any", "_"):
        return sr.ANY
    try:
        return sr.parse(tok)
    except Exception:
        return None


def _parse_dim_ast(node: ast.AST) -> Dim | Run | None:
    """Parse one AST dim element inside ``F64[...]`` or ``tuple[...]``."""
    if isinstance(node, ast.Starred):
        return sr.ANY_RUN
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value if node.value >= 0 else None
        if node.value is Ellipsis:
            return sr.ANY_RUN
        if isinstance(node.value, str):
            return _parse_dim_token(node.value)
        return None
    if isinstance(node, ast.Name):
        if node.id in ("int", "Any"):
            return sr.ANY
        try:
            return sr.dim(node.id)
        except Exception:
            return None
    if isinstance(node, ast.Subscript):
        base = node.value
        base_name = base.attr if isinstance(base, ast.Attribute) else (base.id if isinstance(base, ast.Name) else None)
        if base_name == "Literal":
            v = _int_literal(node.slice)
            if v is not None and v >= 0:
                return v
            return None
        if base_name == "Unpack":
            return sr.ANY_RUN
    return None


def _parse_shape_slice(sl: ast.AST) -> Shape | None:
    """Parse the subscript slice of a numty head (e.g. ``a, b, 16`` or ``"a 2*c"``)."""
    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
        words = sl.value.split()
        if not words:
            return ()
        dims: list[Dim | Run] = []
        for w in words:
            d = _parse_dim_token(w)
            if d is None:
                return None
            dims.append(d)
        return tuple(dims)
    if isinstance(sl, ast.Tuple):
        if not sl.elts:
            return ()
        dims = []
        for elt in sl.elts:
            d = _parse_dim_ast(elt)
            if d is None:
                return None
            dims.append(d)
        return tuple(dims)
    d = _parse_dim_ast(sl)
    if d is None:
        return None
    return (d,)


def _annotation_head_name(base: ast.AST) -> tuple[str | None, str | None]:
    """Return ``(head_name, module_alias_or_none)`` for ``F64`` or ``nj.F32``."""
    if isinstance(base, ast.Name):
        return base.id, base.id
    if isinstance(base, ast.Attribute):
        if isinstance(base.value, ast.Name):
            return base.attr, base.value.id
        if isinstance(base.value, ast.Attribute) and isinstance(base.value.value, ast.Name):
            return base.attr, f"{base.value.value.id}.{base.value.attr}"
    return None, None


def parse_param_annotation(
    ann: ast.expr | None,
    head_libs: Mapping[str, str],
) -> tuple[Shape | None, str | None]:
    """Parse a parameter annotation into ``(shape, library_hint)`` or ``(None, None)``.

    Recognizes:
    - ``F64[a, b]``, ``F32["batch seq 16"]``, ``F64[()]``, ``nj.F32[a, b]``, ...
    - ``Arr[T, a, b]`` (drops leading dtype type parameter)
    - ``Index[p, n]`` (drops leading indexed-axis size parameter)
    - ``Array1D[n]``, ``Array2D[m, n]``, ``Vector``, ``Matrix``
    - ``np.ndarray[tuple[a, b], ...]``, ``Array[tuple[a, b], ...]``, ``Tensor[tuple[a, b], ...]``
    """
    if ann is None:
        return None, None
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            inner = ast.parse(ann.value.strip(), mode="eval").body
        except SyntaxError:
            return None, None
        return parse_param_annotation(inner, head_libs)

    if isinstance(ann, ast.Name):
        if ann.id == "Vector":
            return (sr.ANY,), head_libs.get("Vector", "numpy")
        if ann.id == "Matrix":
            return (sr.ANY, sr.ANY), head_libs.get("Matrix", "numpy")
        return None, None

    if not isinstance(ann, ast.Subscript):
        return None, None

    head, lib_key = _annotation_head_name(ann.value)
    if head is None:
        return None, None
    lib_hint = head_libs.get(lib_key or "")

    if head in VALID_DTYPES:
        shape = _parse_shape_slice(ann.slice)
        return shape, lib_hint

    if head == "Arr":
        if isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) >= 2:
            rest = ann.slice.elts[1:]
            if len(rest) == 1:
                return _parse_shape_slice(rest[0]), lib_hint
            fake = ast.Tuple(elts=rest, ctx=ast.Load())
            return _parse_shape_slice(fake), lib_hint
        return None, None

    if head == "Index":
        if isinstance(ann.slice, ast.Constant) and isinstance(ann.slice.value, str):
            words = ann.slice.value.split()
            if len(words) == 1:
                return (sr.ANY,), lib_hint
            if len(words) >= 2:
                dims = [_parse_dim_token(w) for w in words[1:]]
                if all(d is not None for d in dims):
                    return tuple(d for d in dims if d is not None), lib_hint
        elif isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) >= 2:
            rest = ann.slice.elts[1:]
            fake = rest[0] if len(rest) == 1 else ast.Tuple(elts=rest, ctx=ast.Load())
            return _parse_shape_slice(fake), lib_hint
        else:
            return (sr.ANY,), lib_hint
        return None, None

    if head == "Array1D":
        d = _parse_dim_ast(ann.slice)
        return ((d,), lib_hint) if d is not None else (None, None)

    if head == "Array2D":
        if isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2:
            d0, d1 = _parse_dim_ast(ann.slice.elts[0]), _parse_dim_ast(ann.slice.elts[1])
            if d0 is not None and d1 is not None:
                return (d0, d1), lib_hint
        return None, None

    if head in ("ndarray", "Array", "Tensor"):
        if isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2:
            shape_arg = ann.slice.elts[0]
            if (
                isinstance(shape_arg, ast.Subscript)
                and isinstance(shape_arg.value, ast.Name)
                and shape_arg.value.id == "tuple"
            ):
                sl = shape_arg.slice
                if (
                    isinstance(sl, ast.Tuple)
                    and len(sl.elts) == 2
                    and isinstance(sl.elts[1], ast.Constant)
                    and sl.elts[1].value is Ellipsis
                ):
                    return None, None  # unshaped tuple[int, ...]
                shape = _parse_shape_slice(sl)
                if head == "Array":
                    lib_hint = lib_hint or "jax"
                elif head == "Tensor":
                    lib_hint = lib_hint or "torch"
                return shape, lib_hint
    return None, None


def _collect_dim_exprs(
    param_shapes: Mapping[str, Shape],
    scalar_dim_params: Mapping[str, str],
) -> dict[str, str]:
    """Map every named dim to a runtime Python expression (e.g. ``'a' -> 'x.shape[0]'``).

    Direct bare axis names come first (``param.shape[i]``), then scalar dim
    parameters (``n: N`` -> ``'n'``), then simple unit-coefficient affine
    formulas (``x: F64["n+1"]`` -> ``'(x.shape[0] - 1)'``).
    """
    exprs: dict[str, str] = {}
    # Pass 1: bare dim names directly at `param.shape[i]`.
    for pname, shape in param_shapes.items():
        for i, d in enumerate(shape):
            if isinstance(d, Run) or isinstance(d, AnyDim) or isinstance(d, int):
                continue
            name = sr.forms.as_name(d)
            if name is not None and name not in exprs:
                exprs[name] = f"{pname}.shape[{i}]"
    # Pass 2: scalar dim parameters (e.g. `k: K`).
    for pname, dim_name in scalar_dim_params.items():
        exprs.setdefault(dim_name, pname)
    # Pass 3: unit-coefficient affine single-var dims (e.g. `n + 1` or `n - 1`).
    for pname, shape in param_shapes.items():
        for i, d in enumerate(shape):
            if not isinstance(d, PolyForm):
                continue
            var_name: str | None = None
            var_coeff = 0
            const = 0
            ok = True
            for factors, coeff in d.terms:
                if not factors:
                    const += coeff
                elif len(factors) == 1 and isinstance(factors[0], str) and var_name is None:
                    var_name = factors[0]
                    var_coeff = coeff
                else:
                    ok = False
                    break
            if ok and var_name is not None and var_name not in exprs and var_coeff in (1, -1):
                if var_coeff == 1:
                    if const > 0:
                        exprs[var_name] = f"({pname}.shape[{i}] - {const})"
                    elif const < 0:
                        exprs[var_name] = f"({pname}.shape[{i}] + {-const})"
                else:  # -n + const == shape[i] => n == const - shape[i]
                    exprs[var_name] = f"({const} - {pname}.shape[{i}])"
    return exprs


# ---------------------------------------------------------------------------
# Condition / Facts parsing from `if` and `assert` tests
# ---------------------------------------------------------------------------

def _call_label(call: ast.Call) -> str:
    """Short human-readable name for a call expression (for incomplete notes)."""
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = [fn.attr]
        cur: ast.AST = fn.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return "<call>"


def _block_exits(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], _EXITS)


def _always_raises(stmts: list[ast.stmt]) -> bool:
    """Whether running ``stmts`` can only end in an exception."""
    return bool(stmts) and isinstance(stmts[-1], ast.Raise) and not any(returns_inside(stmt) for stmt in stmts)


def _is_pure_raise_block(stmts: list[ast.stmt]) -> bool:
    return len(stmts) == 1 and isinstance(stmts[0], ast.Raise)


def _axis(shape: Shape | None, idx: int) -> Dim | None:
    """One size of a shape, None when it is not known which size that is."""
    if shape is None or any(isinstance(d, Run) for d in shape) or not -len(shape) <= idx < len(shape):
        return None
    size = shape[idx]
    return None if isinstance(size, Run) else size


def _dim_add(a: Dim, b: Dim) -> Dim | None:
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return None
    fa = sr.forms.const(a) if isinstance(a, int) else a
    fb = sr.forms.const(b) if isinstance(b, int) else b
    return sr.forms.add(fa, fb)


def _dim_sub(a: Dim, b: Dim) -> Dim | None:
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return None
    fa = sr.forms.const(a) if isinstance(a, int) else a
    fb = sr.forms.const(b) if isinstance(b, int) else b
    return sr.forms.sub(fa, fb)


def _dim_mul(a: Dim, b: Dim) -> Dim | None:
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return None
    fa = sr.forms.const(a) if isinstance(a, int) else a
    fb = sr.forms.const(b) if isinstance(b, int) else b
    return sr.forms.mul(fa, fb)


def _dim_floordiv(a: Dim, b: Dim) -> Dim | None:
    if isinstance(a, AnyDim) or not isinstance(b, int) or b <= 0:
        return None
    if isinstance(a, int):
        return a // b
    return sr.forms.floor_div(a, b)


def _parse_condition(
    test: ast.AST,
    resolve_dim: Any,
    *,
    holds: bool = True,
) -> Condition | None:
    """Convert an AST boolean/comparison test on sizes into a ``shaperules.Condition``."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _parse_condition(test.operand, resolve_dim, holds=not holds)

    if isinstance(test, ast.BoolOp):
        is_and = isinstance(test.op, ast.And)
        parts: list[Condition] = []
        for val in test.values:
            c = _parse_condition(val, resolve_dim, holds=holds)
            if c is None:
                return None
            parts.append(c)
        if (is_and and holds) or (not is_and and not holds):
            return all_of(*parts)
        return any_of(*parts)

    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op = test.ops[0]
        left_node, right_node = test.left, test.comparators[0]

        # Divisibility: `expr % k == 0` / `expr % k != 0`, and `expr % 2 == 1`
        if (
            isinstance(op, (ast.Eq, ast.NotEq))
            and isinstance(left_node, ast.BinOp)
            and isinstance(left_node.op, ast.Mod)
            and (rest := _int_literal(right_node)) in (0, 1)
            and (rest == 0 or _int_literal(left_node.right) == 2)
        ):
            divisor = _int_literal(left_node.right)
            lhs_dim = resolve_dim(left_node.left)
            if divisor is not None and divisor > 0 and lhs_dim is not None and not isinstance(lhs_dim, AnyDim):
                cond = divides(lhs_dim, divisor)
                want_div = isinstance(op, ast.Eq) == (rest == 0)
                if not holds:
                    want_div = not want_div
                return cond if want_div else negate(cond)

        left = resolve_dim(left_node)
        right = resolve_dim(right_node)
        if left is None or right is None or isinstance(left, AnyDim) or isinstance(right, AnyDim):
            return None

        cond = _compare_dims(left, op, right)
        if cond is None:
            return None
        return cond if holds else negate(cond)

    return None


def _compare_dims(left: Dim, op: ast.cmpop, right: Dim) -> Condition | None:
    if isinstance(op, ast.Eq):
        return compare(left, "==", right)
    if isinstance(op, ast.NotEq):
        return compare(left, "!=", right)
    if isinstance(op, ast.GtE):
        return compare(left, ">=", right)
    if isinstance(op, ast.LtE):
        return compare(left, "<=", right)
    if isinstance(op, ast.Gt):
        plus1 = _dim_add(right, 1)
        return compare(left, ">=", plus1) if plus1 is not None else None
    if isinstance(op, ast.Lt):
        plus1 = _dim_add(left, 1)
        return compare(plus1, "<=", right) if plus1 is not None else None
    return None


def _facts_from_condition(cond: Condition | None, base: sr.Facts) -> sr.Facts:
    """Safely fold all representable facts of ``cond`` into ``base``."""
    if cond is None:
        return base
    try:
        merged = cond.as_facts(base)
        if merged is not None:
            return merged
    except Exception:
        return base
    try:
        extra = cond.facts_part()
        return _merge_facts(base, extra)
    except Exception:
        return base


def _merge_facts(a: sr.Facts, b: sr.Facts) -> sr.Facts:
    """Merge two ``Facts`` instances conservatively without raising on contradiction."""
    # `cond.as_facts(base)` already folds; if we only have a standalone `Facts`,
    # apply via its public `Condition` representation where possible.
    if str(b) == "Facts()":
        return a
    if str(a) == "Facts()":
        return b
    # Combine by copying bounds/equalities through `Condition.as_facts`.
    out = a
    for cond_str in str(b).removeprefix("Facts(").removesuffix(")").split(", "):
        cond_str = cond_str.strip()
        if not cond_str:
            continue
        try:
            tree = ast.parse(cond_str, mode="eval").body
        except SyntaxError:
            continue
        parsed = _parse_condition(tree, _parse_simple_dim_node)
        if parsed is not None:
            try:
                nxt = parsed.as_facts(out)
                if nxt is not None:
                    out = nxt
            except Exception:
                continue
    return out


def _parse_simple_dim_node(node: ast.AST) -> Dim | None:
    v = _int_literal(node)
    if v is not None:
        return v
    if isinstance(node, ast.Name):
        try:
            return sr.dim(node.id)
        except Exception:
            return None
    if isinstance(node, ast.BinOp):
        l = _parse_simple_dim_node(node.left)
        r = _parse_simple_dim_node(node.right)
        if l is None or r is None:
            return None
        if isinstance(node.op, ast.Add):
            return _dim_add(l, r)
        if isinstance(node.op, ast.Sub):
            return _dim_sub(l, r)
        if isinstance(node.op, ast.Mult):
            return _dim_mul(l, r)
        if isinstance(node.op, ast.FloorDiv):
            return _dim_floordiv(l, r)
    return None


def _simplify_guard_under_conds(guard: Condition, assumed: list[Condition]) -> Condition:
    """Drop conjuncts of ``guard`` that are already guaranteed by ``assumed``."""
    if not assumed or guard == TRUE or guard == FALSE:
        return guard
    assumed_set: set[Condition] = set()
    facts = sr.Facts()
    for c in assumed:
        if isinstance(c, sr.cases.AllOf):
            assumed_set.update(c.parts)
        else:
            assumed_set.add(c)
        facts = _facts_from_condition(c, facts)

    if guard in assumed_set:
        return TRUE
    verdict = guard.under(facts)
    if verdict is True:
        return TRUE
    if verdict is False:
        return FALSE
    if isinstance(guard, sr.cases.AllOf):
        kept: list[Condition] = []
        for part in guard.parts:
            if part in assumed_set:
                continue
            pv = part.under(facts)
            if pv is True:
                continue
            if pv is False:
                return FALSE
            kept.append(part)
        return all_of(*kept)
    return guard


# ---------------------------------------------------------------------------
# Core lowering & evaluation for one function
# ---------------------------------------------------------------------------

def _reads_only_sizes(node: ast.AST, tracked: set[str]) -> bool:
    """Whether ``node`` uses the arrays ``tracked`` only as in ``x.shape``, ``x.ndim`` and ``len(x)``."""
    if isinstance(node, ast.Name):
        return node.id not in tracked
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.attr in ("shape", "ndim", "size"):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        return all(isinstance(arg, ast.Name) for arg in node.args)
    return all(_reads_only_sizes(child, tracked) for child in ast.iter_child_nodes(node))


def _expr_references_tracked(node: ast.AST, tracked_names: set[str]) -> bool:
    """Whether ``node`` loads any variable currently holding a tracked array."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in tracked_names:
            return True
    return False


def _without_with(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """``stmts`` with the body of each ``with`` in its place, where it runs."""
    out: list[ast.stmt] = []
    for stmt in stmts:
        if not isinstance(stmt, (ast.With, ast.AsyncWith)):
            out.append(stmt)
            continue
        if any(suppresses(item.context_expr) for item in stmt.items):
            out.append(ast.copy_location(ast.Try(body=stmt.body, handlers=[], orelse=[], finalbody=[]), stmt))
            continue
        for item in stmt.items:
            out.append(ast.copy_location(ast.Expr(item.context_expr), stmt))
            if item.optional_vars is not None:
                # What the context manager gives is not known.
                nothing = ast.copy_location(ast.Constant(None), item.optional_vars)
                out.append(ast.copy_location(ast.Assign([item.optional_vars], nothing), stmt))
        out += _without_with(stmt.body)
    return out


def analyze_function_guard(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    qualname: str | None = None,
    aliases: LibAliases,
    head_libs: Mapping[str, str],
    is_method: bool = False,
    is_nn_module_method: bool = False,
    no_copy: bool = False,
    param_shapes_override: Mapping[str, Shape] | None = None,
    library_override: str | None = None,
    callee_defs: Mapping[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] | None = None,
    trace: LoweringTrace | None = None,
) -> FunctionGuard | None:
    """Compute the exact ``FunctionGuard`` for an annotated function, or ``None`` if no shaped array params."""
    if _is_overloaded(fn):
        return None

    own_aliases = function_aliases(fn, aliases)
    has_own_namespace = own_aliases is not aliases and own_aliases.xp is not None
    aliases = own_aliases
    qname = qualname or fn.name
    all_params = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    if is_method and all_params and all_params[0].arg in ("self", "cls"):
        all_params = all_params[1:]
    if not all_params:
        return None

    param_shapes: dict[str, Shape] = {}
    ann_libs: set[str] = set()
    for p in all_params:
        if param_shapes_override and p.arg in param_shapes_override:
            param_shapes[p.arg] = param_shapes_override[p.arg]
            continue
        shape, lib_hint = parse_param_annotation(p.annotation, head_libs)
        if shape is not None:
            param_shapes[p.arg] = shape
            if lib_hint is not None:
                ann_libs.add(lib_hint)

    if not param_shapes:
        return None

    # Collect all dim names referenced across parameter shapes so we can detect scalar dim params (`n: N`).
    declared_dim_names: set[str] = set()
    for shape in param_shapes.values():
        for d in shape:
            if isinstance(d, PolyForm):
                declared_dim_names.update(sr.forms.names(d))

    scalar_dim_params: dict[str, str] = {}
    for p in all_params:
        if p.arg in param_shapes or p.annotation is None:
            continue
        if isinstance(p.annotation, ast.Name) and p.annotation.id in declared_dim_names:
            scalar_dim_params[p.arg] = p.annotation.id

    library = library_override or (
        next(iter(ann_libs))
        if len(ann_libs) == 1
        else detect_function_library(
            fn, aliases, ann_libs, is_nn_module_method=is_nn_module_method, has_own_namespace=has_own_namespace
        )
    )
    dim_exprs = _collect_dim_exprs(param_shapes, scalar_dim_params)

    if no_copy and library != "numpy":
        return FunctionGuard(
            name=fn.name,
            qualname=qname,
            lineno=fn.lineno,
            library=library,
            guard=TRUE,
            complete=False,
            incomplete_reasons=("no_copy is only supported for NumPy",),
            param_shapes=param_shapes,
            dim_exprs=dim_exprs,
            no_copy=True,
            unsupported_no_copy=True,
        )

    dialect = sr if library == "numpy" else sr.library(library)
    known_callees = callee_defs or {}

    init_env: dict[str, Ref] = {p: Ref(p) for p in param_shapes}
    init_dims: dict[str, Dim] = {p: sr.dim(dname) for p, dname in scalar_dim_params.items()}

    guard, complete, reasons = _eval_block(
        list(fn.body),
        inputs=param_shapes,
        steps=[],
        env=init_env,
        dim_env=init_dims,
        facts=sr.Facts(),
        assumed=[],
        library=library,
        dialect=dialect,
        aliases=aliases,
        no_copy=no_copy,
        known_callees=known_callees,
        inline_stack=[fn.name],
        trace=trace,
        numbers=Numbers(fn, aliases),
    )

    # Deduplicate reasons preserving order.
    dedup_reasons = tuple(dict.fromkeys(reasons))
    return FunctionGuard(
        name=fn.name,
        qualname=qname,
        lineno=fn.lineno,
        library=library,
        guard=guard,
        complete=complete,
        incomplete_reasons=dedup_reasons,
        param_shapes=param_shapes,
        dim_exprs=dim_exprs,
        no_copy=no_copy,
    )


def _eval_chain_steps(
    inputs: Mapping[str, Shape],
    steps: list[Step],
    facts: sr.Facts,
    assumed: list[Condition],
    dialect: Any,
    *,
    no_copy: bool,
) -> tuple[Condition, bool, list[str]]:
    if not steps:
        return TRUE, True, []
    chain = Chain(inputs=inputs, steps=steps)
    pre = dialect.requires(chain, facts=facts, no_copy=no_copy)
    guard = _simplify_guard_under_conds(pre.guard, assumed)
    reasons: list[str] = []
    for op in pre.open:
        step = steps[op.step] if 0 <= op.step < len(steps) else None
        label = step.rule if step is not None else f"step {op.step}"
        reasons.append(f"{label}: {op.reason}")
    return guard, pre.complete, reasons


def _eval_block(
    stmts: list[ast.stmt],
    *,
    inputs: Mapping[str, Shape],
    steps: list[Step],
    env: dict[str, Ref],
    dim_env: dict[str, Dim],
    facts: sr.Facts,
    assumed: list[Condition],
    library: str,
    dialect: Any,
    aliases: LibAliases,
    no_copy: bool,
    known_callees: Mapping[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]],
    inline_stack: list[str],
    shared: frozenset[str] = frozenset(),
    unclear: frozenset[str] = frozenset(),
    trace: LoweringTrace | None = None,
    numbers: Numbers,
    splits: int = 0,
) -> tuple[Condition, bool, list[str]]:
    """Lower and evaluate a block of statements, supporting branch-scoped ``if`` facts.

    ``shared`` are the names a nested function can give another value at any
    call. ``unclear`` are the names that held an array or a size, and now
    hold something the lowering did not follow. ``numbers`` are the names
    that hold a number. ``splits`` counts the branches with a ``return`` in
    them above this block.
    """
    stmts = _without_with(stmts)
    numbers = numbers.copy()
    is_torch = library == "torch"
    is_strict = library == ARRAY_API

    steps = list(steps)
    env = dict(env)
    dim_env = dict(dim_env)
    assumed = list(assumed)
    unconditional_assumed = list(assumed)
    incomplete_reasons: list[str] = []
    branch_guards: list[Condition] = []
    cur_aliases = aliases
    cur_facts = facts
    shared_here = set(shared)
    lost = set(unclear)
    on_arrays: set[int] = set()  # the method calls whose object is a tracked array

    def add_step(step: Step) -> Ref:
        idx = len(steps)
        steps.append(step)
        return Ref(idx)

    def number(node: ast.AST | None) -> bool:
        """Whether ``node`` is a number, which leaves the shape of the other operand as it is."""
        known = trace is not None and id(node) in trace.scalars
        return known or numbers.kind(node, env, dim_env) is not None

    def computed(array: Ref) -> Ref:
        """The result of arithmetic on ``array``, which has the same shape."""
        if no_copy or (library == "numpy" and is_written(array)):
            return add_step(Step("like", array))
        return array

    def combine(left: Ref | None, right: Ref | None, left_node: ast.expr, right_node: ast.expr) -> Ref | None:
        """An elementwise function of two operands. One of them can be a number."""
        if left is not None and right is not None:
            return add_step(Step("broadcast", left, right))
        array, other = (left, right_node) if left is not None else (right, left_node)
        if array is None:
            return None
        if number(other):
            return computed(array)
        incomplete_reasons.append(f"line {other.lineno}: the shape of `{ast.unparse(other)}` is not known")
        return None

    def lower_product(name: str, left: Ref, right: Ref) -> Ref | None:
        """`dot`, `inner`, `outer`, `matmul`, or torch's `mm` and `bmm`, None when those two refuse the operands."""
        if name in ("mm", "bmm"):
            equal = equal_batches(name, shape_of_ref(left), shape_of_ref(right))
            if equal is None or (equal and trace is not None):
                return None  # with a trace, each step has an expression
            for step in equal:
                add_step(step)
            name = "matmul"
        return add_step(Step(name, left, right))

    def matmul_in_place(product: Ref) -> bool:
        """State what NumPy asks of ``x @= y`` beside `matmul`: the product has the shape of ``x``.

        False when no step says it: an operand of unknown shape, a ``y``
        with one axis or with more than ``x``.
        """
        operands = steps[product.to].args if isinstance(product.to, int) else ()
        held, value = (shape_of_ref(arg if isinstance(arg, Ref) else None) for arg in operands[:2])
        if held is None or value is None or not 2 <= len(value) <= max(len(held), 2):
            return False
        if held[-1] != value[-1]:
            add_step(Step("concatenate", [(1, held[-1]), (1, value[-1])], axis=0))
        if len(value) > 2:
            add_step(Step("broadcast_to", product, held))
        return True

    def _origin_input_shape(val: Ref) -> Shape | None:
        seen: set[int] = set()
        cur: Ref = val
        while True:
            if isinstance(cur.to, str):
                return inputs.get(cur.to)
            if cur.to in seen or not (0 <= cur.to < len(steps)):
                return None
            seen.add(cur.to)
            st = steps[cur.to]
            if st.rule == "like" and st.args and isinstance(st.args[0], Ref):
                cur = st.args[0]
            else:
                return None

    def is_written(ref: Ref) -> bool:
        """Whether ``x += y`` writes into the array with no axes ``ref``: `x[0]` and `x.sum()` give NumPy numbers."""
        return inputs.get(ref.to) == () if isinstance(ref.to, str) else steps[ref.to] == Step("like", ())

    def shape_of(node: ast.AST) -> Shape | None:
        """The shape of the array that the name ``node`` holds now, None when it is not known."""
        return shape_of_ref(env.get(node.id)) if isinstance(node, ast.Name) else None

    def shape_of_ref(ref: Ref | None) -> Shape | None:
        if ref is None:
            return None
        shape = _origin_input_shape(ref)
        if shape is None and isinstance(ref.to, int):
            shape = _step_shape(Chain(inputs=inputs, steps=steps[: ref.to + 1]), library, cur_facts)
        return shape

    def shape_owner(node: ast.AST) -> ast.expr | None:
        """The array in ``x.shape`` and ``x.size()``."""
        if isinstance(node, ast.Attribute) and node.attr == "shape":
            return node.value
        if (
            isinstance(node, ast.Call)
            and not node.args
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "size"
        ):
            return node.func.value
        return None

    def resolve_dim_expr(node: ast.AST) -> Dim | None:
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
        if idx is not None and owner is not None:
            return _axis(shape_of(owner), idx)
        if isinstance(node, ast.BinOp):
            left = resolve_dim_expr(node.left)
            right = resolve_dim_expr(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return _dim_add(left, right)
            if isinstance(node.op, ast.Sub):
                return _dim_sub(left, right)
            if isinstance(node.op, ast.Mult):
                return _dim_mul(left, right)
            if isinstance(node.op, ast.FloorDiv):
                return _dim_floordiv(left, right)
        return None

    def resolve_shape_arg(args: list[ast.expr]) -> tuple[Dim, ...] | None:
        if len(args) == 1 and (owner := shape_owner(args[0])) is not None:
            sizes = [size for size in shape_of(owner) or (sr.ANY,) if not isinstance(size, Run)]
            return None if any(isinstance(size, AnyDim) for size in sizes) else tuple(sizes)
        elts = args[0].elts if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)) else args
        if not elts:
            return ()
        dims: list[Dim] = []
        for elt in elts:
            d = resolve_dim_expr(elt)
            if d is None or isinstance(d, AnyDim):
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

    def _is_module_call(func: ast.Attribute) -> bool:
        if attr_of_dotted(func, cur_aliases.np) is not None:
            return True
        if attr_of_dotted(func, cur_aliases.jnp) is not None:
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

    def lower_flatten(recv: Ref, pos_args: list[ast.expr], keywords: list[ast.keyword]) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        start_node = pos_args[0] if len(pos_args) >= 1 else kw_map.get("start_dim", kw_map.get("start_axis"))
        end_node = pos_args[1] if len(pos_args) >= 2 else kw_map.get("end_dim", kw_map.get("end_axis"))
        start_dim = 0 if start_node is None else _int_literal(start_node)
        end_dim = -1 if end_node is None else _int_literal(end_node)
        if start_dim is None or end_dim is None:
            return None
        if start_dim == 0 and end_dim == -1:
            return add_step(Step("ravel", recv))
        shape = _origin_input_shape(recv)
        if shape is None or any(isinstance(d, Run) for d in shape):
            return None
        rank = len(shape)
        s = start_dim + rank if start_dim < 0 else start_dim
        e = end_dim + rank if end_dim < 0 else end_dim
        if not (0 <= s <= e < rank):
            return None
        # Not -1, which `reshape` does not take next to a size of 0.
        joined: Any = 1
        for size in shape[s : e + 1]:
            joined = None if joined is None or isinstance(size, Run) else _dim_mul(joined, size)
        if joined is None:
            return None
        target: tuple[Any, ...] = (*shape[:s], joined, *shape[e + 1 :])
        return add_step(Step("reshape", recv, target))

    def lower_reduction(name: str, operand: Ref, pos_args: list[ast.expr], keywords: list[ast.keyword]) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        op_name, pos_args, q = reduction_arguments(name, pos_args, keywords, library)
        if (q is not None and not number(q)) or "returned" in kw_map:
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
        return add_step(Step("reduce_shape", op_name, operand, axis=ax, keepdims=kd))

    def lower_arg_reduce(operand: Ref, pos_args: list[ast.expr], keywords: list[ast.keyword]) -> Ref | None:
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
        return add_step(Step("arg_reduce", operand, axis=ax, keepdims=kd))

    def lower_clip(recv: Ref, pos_args: list[ast.expr], keywords: list[ast.keyword]) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        a_min_node = pos_args[0] if len(pos_args) >= 1 else (kw_map.get("a_min") or kw_map.get("min"))
        a_max_node = pos_args[1] if len(pos_args) >= 2 else (kw_map.get("a_max") or kw_map.get("max"))

        def bound_operand(node: ast.expr | None) -> Ref | tuple[()] | None:
            if node is None or (isinstance(node, ast.Constant) and node.value is None):
                return ()
            r = lower_expr(node)
            if r is not None:
                return r
            if number(node):
                return ()
            return None

        lo = bound_operand(a_min_node)
        hi = bound_operand(a_max_node)
        if lo is None or hi is None:
            return None
        return add_step(Step("clip", recv, lo, hi))

    def lower_partition(
        rule: str,
        operand: Ref,
        pos_args: list[ast.expr],
        keywords: list[ast.keyword],
    ) -> Ref | None:
        kw_map = {kw.arg: kw.value for kw in keywords if kw.arg is not None}
        kth_node = pos_args[0] if pos_args else kw_map.get("kth")
        if kth_node is None:
            return None
        kth = _parse_int_or_tuple(kth_node)
        if kth is None:
            return None
        ax_node = pos_args[1] if len(pos_args) >= 2 else kw_map.get("axis")
        if ax_node is None:
            ax: int | None = -1
        elif isinstance(ax_node, ast.Constant) and ax_node.value is None:
            ax = None
        else:
            ax = _int_literal(ax_node)
            if ax is None:
                return None
        return add_step(Step(rule, operand, kth, axis=ax))

    def inline_callee_call(callee_name: str, call: ast.Call) -> Ref | None:
        nonlocal env, dim_env, cur_aliases, lost, shared_here, numbers
        callee_fn, callee_aliases = known_callees[callee_name]
        if not returns_to_caller(callee_fn):
            return None
        pos_params = [a.arg for a in (*callee_fn.args.posonlyargs, *callee_fn.args.args)]
        bound_env: dict[str, Ref] = {}
        bound_dims: dict[str, Dim] = {}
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
            callee_numbers.bind(name, "number" if number(arg) else None)
        if not bound_env:
            return None

        saved_env, saved_dims, saved_aliases, saved_names = env, dim_env, cur_aliases, (lost, shared_here, numbers)
        lost, shared_here, numbers = set(), set(), callee_numbers
        env = bound_env
        dim_env = bound_dims
        cur_aliases = inside
        inline_stack.append(callee_name)
        inlined_returns: list[Ref | None] = []
        ok = True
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
                else:
                    ok = False
                    break
        finally:
            inline_stack.pop()
            env, dim_env, cur_aliases, (lost, shared_here, numbers) = saved_env, saved_dims, saved_aliases, saved_names
        if ok and len(inlined_returns) == 1:
            return inlined_returns[0]
        return None

    def lower_expr(expr: ast.AST) -> Ref | None:
        if lost:
            used = sorted({sub.id for sub in ast.walk(expr) if isinstance(sub, ast.Name) and sub.id in lost})
            if used:
                line = getattr(expr, "lineno", 0)
                incomplete_reasons.append(f"line {line}: {', '.join(used)} can have another value")
                return None
        ref = lower_node(expr)
        if trace is not None:
            trace.record(expr, ref, steps)
        return ref

    def lower_node(expr: ast.AST) -> Ref | None:
        if isinstance(expr, ast.Name):
            return env.get(expr.id)

        if isinstance(expr, ast.Attribute) and expr.attr == "T":
            base = lower_expr(expr.value)
            if base is None:
                return None
            return add_step(Step("transpose", base))

        if is_strict and isinstance(expr, ast.Attribute) and expr.attr == "mT":
            base = lower_expr(expr.value)
            return None if base is None else add_step(Step("moveaxis", base, -1, -2))

        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            ref = lower_expr(expr.operand)
            return None if ref is None else computed(ref)

        if isinstance(expr, ast.BinOp):
            left = lower_expr(expr.left)
            right = lower_expr(expr.right)
            if isinstance(expr.op, ast.MatMult):
                if left is not None and right is not None:
                    return add_step(Step("matmul", left, right))
                if left is not None or right is not None:
                    incomplete_reasons.append(f"line {expr.lineno}: matmul with untracked operand")
                return None
            if isinstance(
                expr.op,
                (
                    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                    ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor,
                ),
            ):
                return combine(left, right, expr.left, expr.right)

        if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
            other = expr.comparators[0]
            left, right = lower_expr(expr.left), lower_expr(other)
            # `x is None` and `0 in x` are plain bools.
            return combine(left, right, expr.left, other) if isinstance(expr.ops[0], _COMPARISONS) else None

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
            return add_step(Step("index", base, key))

        if isinstance(expr, ast.Call):
            ref = lower_call(expr)
            if library in ("numpy", "torch") and isinstance(expr.func, ast.Attribute):
                of_module = _is_module_call(expr.func)
                known = of_module or id(expr) in on_arrays
                out = out_argument(expr, cur_aliases, method_of=None if of_module else library) if known else None
                if out is not None:
                    incomplete_reasons.append(f"line {expr.lineno}: `out` must have the shape of the result")
                    return env.get(out.id) if isinstance(out, ast.Name) else None
            return ref

        return None

    def lower_call(call: ast.Call) -> Ref | None:
        # Builtin `len(x)` / `print(...)` / `x.size(...)` don't raise shape errors on arrays.
        if isinstance(call.func, ast.Name) and call.func.id in ("len", "print", "type", "id", "repr", "str"):
            return None
        if isinstance(call.func, ast.Name) and call.func.id == "reveal_type" and len(call.args) == 1:
            return lower_expr(call.args[0])
        if isinstance(call.func, ast.Name) and call.func.id in ("max", "min", "abs", "float", "int", "round"):
            # `max(x.max(), 1e-8)` is a number, and `x.max()` has its own guard.
            if call.args and not call.keywords and number(call) and all(number(arg) for arg in call.args):
                for arg in call.args:
                    lower_expr(arg)
                return None
        if is_namespace_call(call):
            return None  # `xp = x.__array_namespace__()`
        if _reads_only_sizes(call, set(env)) and numbers.kind(call, env, dim_env) is not None:
            return None  # `round(x.shape[0] / 2)`

        # `np.sum(x, **options)` can have `keepdims=True` or `out=buf`: only the operands are read.
        if isinstance(call.func, ast.Attribute) and hides_arguments(call) and call.func.attr not in ("reshape", "view"):
            held = [lower_expr(arg) for arg in ([] if _is_module_call(call.func) else [call.func.value]) + call.args]
            if any(ref is not None for ref in held) or _expr_references_tracked(call, set(env)):
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
            return None

        # 1. Method calls on a tracked array/tensor
        if isinstance(call.func, ast.Attribute) and not _is_module_call(call.func):
            if call.func.attr in ("size", "dim", "numel", "item", "tolist"):
                return None
            receiver = call.func.value
            recv = lower_expr(receiver)
            if recv is None:
                # Check if an argument is a tracked array passed to an unknown method
                if any(_expr_references_tracked(a, set(env)) for a in call.args):
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            m = call.func.attr
            on_arrays.add(id(call))
            if m in TORCH_CAST_METHODS and is_torch:
                return add_step(Step("like", recv))
            if m in _UNARY_SHAPE_PRESERVING_METHODS or (is_torch and m in _UNARY_SHAPE_PRESERVING_TORCH_METHODS):
                return add_step(Step("like", recv))
            if m == "clip" or (is_torch and m == "clamp"):
                res = lower_clip(recv, list(call.args), list(call.keywords))
                if res is not None:
                    return res
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if is_torch:
                named = with_positional(call, m)
                if named is None:
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                    return None
                call = named
            if m == "reshape" or (m == "view" and is_torch):
                shape = resolve_shape_arg(list(call.args))
                if shape is None:
                    incomplete_reasons.append(f"line {call.lineno}: dynamic {m} target")
                    return None
                return add_step(Step("reshape", recv, shape))
            if m == "ravel":
                return add_step(Step("ravel", recv))
            if m == "flatten":
                res = lower_flatten(recv, list(call.args), list(call.keywords))
                if res is not None:
                    return res
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m == "permute":
                axes = (
                    _parse_int_or_tuple(call.args[0])
                    if len(call.args) == 1
                    else tuple(v for a in call.args if (v := _int_literal(a)) is not None)
                )
                if isinstance(axes, tuple) and (len(call.args) == 1 or len(axes) == len(call.args)):
                    return add_step(Step("transpose", recv, axes))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m == "transpose":
                if is_torch and len(call.args) == 2:
                    a1, a2 = _int_literal(call.args[0]), _int_literal(call.args[1])
                    if a1 is not None and a2 is not None:
                        return add_step(Step("swapaxes", recv, a1, a2))
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                    return None
                if not call.args:
                    return add_step(Step("transpose", recv))
                axes = (
                    _parse_int_or_tuple(call.args[0])
                    if len(call.args) == 1
                    else tuple(v for a in call.args if (v := _int_literal(a)) is not None)
                )
                if isinstance(axes, tuple) and (len(call.args) == 1 or len(axes) == len(call.args)):
                    return add_step(Step("transpose", recv, axes))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m in ("swapaxes", "swapdims") and len(call.args) == 2:
                a1, a2 = _int_literal(call.args[0]), _int_literal(call.args[1])
                if a1 is not None and a2 is not None:
                    return add_step(Step("swapaxes", recv, a1, a2))
            if m in ("moveaxis", "movedim") and len(call.args) == 2:
                src = _parse_int_or_tuple(call.args[0])
                dst = _parse_int_or_tuple(call.args[1])
                if src is not None and dst is not None:
                    return add_step(Step("moveaxis", recv, src, dst))
            if m == "unsqueeze" and call.args:
                ax = _int_literal(call.args[0])
                if ax is not None:
                    return add_step(Step("expand_dims", recv, ax))
            if m == "squeeze":
                ax_node = call.args[0] if call.args else (_kwarg(call, "axis") or _kwarg(call, "dim"))
                ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
                if ax_node is not None and ax is None:
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                    return None
                return add_step(Step("squeeze", recv, ax))
            if m == "expand" and is_torch and call.args:
                shape = resolve_shape_arg(list(call.args))
                if shape is not None and -1 not in shape:
                    return add_step(Step("broadcast_to", recv, shape))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if is_torch and m in TORCH_SHAPE_OF_OTHER:
                sizes = shape_of_ref(lower_expr(argument(call, 0, "other") or ast.Constant(None)))
                if sizes is not None and not any(isinstance(size, (AnyDim, Run)) for size in sizes):
                    return add_step(Step(TORCH_SHAPE_OF_OTHER[m], recv, sizes))
            if is_torch and m == "masked_fill":
                mask = lower_expr(argument(call, 0, "mask") or ast.Constant(None))
                if mask is not None:
                    return add_step(Step("broadcast", recv, mask))
            if is_torch and m == "where" and len(call.args) == 2:
                c, other = lower_expr(call.args[0]), lower_expr(call.args[1])
                if c is not None and other is not None:
                    return add_step(Step("where", c, recv, other))
            if is_torch and m in TORCH_BINARY_BROADCAST_FUNCS and call.args:
                return combine(recv, lower_expr(call.args[0]), receiver, call.args[0])
            if m == "repeat" and call.args:
                if is_torch:
                    reps = resolve_shape_arg(list(call.args))
                    if reps is not None and all(isinstance(r, int) and r >= 0 for r in reps):
                        return add_step(Step("tile", recv, reps))
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                    return None
                rep_n = _int_literal(call.args[0])
                ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
                ax = None if ax_node is None else _int_literal(ax_node)
                if rep_n is not None and (ax_node is None or ax is not None) and not states_total(call):
                    return add_step(Step("repeat", recv, rep_n, axis=ax))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m == "repeat_interleave" and is_torch and call.args:
                rep_n = _int_literal(call.args[0])
                ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "dim")
                ax = None if ax_node is None else _int_literal(ax_node)
                if rep_n is not None and (ax_node is None or ax is not None):
                    return add_step(Step("repeat", recv, rep_n, axis=ax))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if is_torch and torch_gives_pair(m, call):
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m in _REDUCTION_NAMES or (is_torch and m in TORCH_REDUCTION_NAMES):
                before = len(steps)
                res = lower_reduction(m, recv, list(call.args), list(call.keywords))
                if res is not None or len(steps) > before:
                    return res
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m in ("argmax", "argmin"):
                before = len(steps)
                res = lower_arg_reduce(recv, list(call.args), list(call.keywords))
                if res is not None or len(steps) > before:
                    return res
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if m in ("cumsum", "cumprod"):
                ax_node = call.args[0] if call.args else (_kwarg(call, "axis") or _kwarg(call, "dim"))
                ax = None if ax_node is None else _int_literal(ax_node)
                if ax_node is not None and ax is None:
                    incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                    return None
                return add_step(Step("cumulative", recv, axis=ax))
            if m in ("dot", "matmul", "mm", "bmm") and call.args:
                other = lower_expr(call.args[0])
                res = None if other is None else lower_product(m, recv, other)
                if res is not None:
                    return res
            if m in ("partition", "argpartition"):
                res = lower_partition(m, recv, list(call.args), list(call.keywords))
                if res is not None:
                    return res
            if m == "searchsorted" and call.args:
                vals = lower_expr(call.args[0])
                if vals is not None:
                    return add_step(Step("searchsorted", recv, vals))
                if number(call.args[0]):
                    return add_step(Step("searchsorted", recv, ()))
            incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
            return None

        # 2a. `jax.nn.<op>` / `jax.random.<dist>`
        if isinstance(call.func, ast.Attribute) and cur_aliases.jax is not None:
            if is_dotted_attr(call.func.value, cur_aliases.jax, "nn"):
                if call.func.attr in JAX_NN_SHAPE_PRESERVING and call.args:
                    arg = lower_expr(call.args[0])
                    if arg is not None:
                        return add_step(Step("like", arg))
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
                return None
            if is_dotted_attr(call.func.value, cur_aliases.jax, "random"):
                if (given := random_shape(call)) is not None:
                    shape = resolve_shape_arg([given])
                    if shape is not None:
                        return add_step(Step("like", shape))
                return None

        # 2b. `torch.<func>` / `F.<func>`
        torch_fn = attr_of_dotted(call.func, cur_aliases.torch) or attr_of_dotted(call.func, cur_aliases.torch_f)
        if torch_fn is not None:
            res = _lower_torch_call(
                torch_fn,
                call,
                lower_expr=lower_expr,
                add_step=add_step,
                resolve_shape_arg=resolve_shape_arg,
                lower_flatten=lower_flatten,
                lower_reduction=lower_reduction,
                lower_arg_reduce=lower_arg_reduce,
                lower_clip=lower_clip,
                combine=combine,
                lower_product=lower_product,
                steps=steps,
            )
            if res is not _UNRESOLVED:
                return res  # type: ignore[return-value]
            if any(_expr_references_tracked(a, set(env)) for a in call.args):
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
            return None

        # 2c. `np.<func>` / `jnp.<func>`
        fn_name = attr_of_dotted(call.func, cur_aliases.np) or attr_of_dotted(call.func, cur_aliases.jnp)
        if fn_name is None:
            fn_name = array_api_function(call.func, cur_aliases)
            if fn_name in ("astype", "matrix_transpose") and call.args:
                arg = lower_expr(call.args[0])
                if arg is not None:
                    swapped = fn_name == "matrix_transpose"
                    return add_step(Step("moveaxis", arg, -1, -2) if swapped else Step("like", arg))
        if fn_name is not None:
            res = _lower_np_call(
                fn_name,
                call,
                lower_expr=lower_expr,
                add_step=add_step,
                resolve_shape_arg=resolve_shape_arg,
                lower_reduction=lower_reduction,
                lower_arg_reduce=lower_arg_reduce,
                lower_clip=lower_clip,
                lower_partition=lower_partition,
                combine=combine,
                number=number,
                steps=steps,
            )
            if res is not _UNRESOLVED:
                return res  # type: ignore[return-value]
            if any(_expr_references_tracked(a, set(env)) for a in call.args):
                incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
            return None

        # 3. Same-file user function calls
        if (
            isinstance(call.func, ast.Name)
            and call.func.id in known_callees
            and call.func.id not in numbers.local
            and call.func.id not in inline_stack
            and len(inline_stack) < 4
        ):
            inlined = inline_callee_call(call.func.id, call)
            if inlined is not None:
                return inlined

        # Any other call touching tracked arrays leaves the guard incomplete.
        if any(_expr_references_tracked(a, set(env)) for a in call.args) or any(
            _expr_references_tracked(kw.value, set(env)) for kw in call.keywords
        ):
            incomplete_reasons.append(f"line {call.lineno}: {_call_label(call)}")
        return None

    def lose(names: Iterable[str]) -> None:
        """Forget ``names``, which get values that are not followed."""
        for name in names:
            if name in env or name in dim_env:
                lost.add(name)
            env.pop(name, None)
            dim_env.pop(name, None)
            numbers.bind(name, None)

    def assign(targets: list[ast.expr], value: ast.expr) -> None:
        """Bind what ``targets`` get from ``value``, and forget the names that get something unknown."""
        nonlocal lost
        owner, part_of_shape = shape_owner(value), slice(None)
        if isinstance(value, ast.Subscript) and isinstance(found_slice := resolve_index_item(value.slice), slice):
            owner, part_of_shape = shape_owner(value.value), found_slice  # `x.shape[:2]`
        values: dict[int, tuple[Dim | None, Ref | None, str | None]] = {}

        def evaluate(expr: ast.expr) -> tuple[Dim | None, Ref | None, str | None]:
            """The size, the array or the number that ``expr`` is."""
            if id(expr) not in values:
                dim = resolve_dim_expr(expr)
                ref = None if dim is not None else lower_expr(expr)
                values[id(expr)] = (dim, ref, "number" if ref is None and number(expr) else None)
            return values[id(expr)]

        copied: set[str] = set()  # names that get the value of one of `lost`
        found: list[tuple[str, tuple[Dim | None, Ref | None, str | None]]] = []
        if owner is not None:
            shape = shape_of(owner)
            sizes = None if shape is None else [_axis(shape, i) for i in range(len(shape))]
            if shape is not None and any(isinstance(d, Run) for d in shape):
                sizes = None
            sizes = None if sizes is None else sizes[part_of_shape]
            for target in targets:
                found += [
                    (part.id, (size, None, "int")) for part, size in unpack(target, sizes)
                    if isinstance(part, ast.Name)
                ]
        else:
            for item in literal_items(value) or [value]:
                evaluate(item)
            for target in targets:
                for name, part in assigned(target, value):
                    if part is None or (isinstance(part, ast.Name) and part.id in lost):
                        copied |= {name} if part is not None else set()
                    else:
                        found.append((name, evaluate(part)))
        for target in targets:
            lose(bound_names(target))
        lost |= copied
        for name, (dim, ref, kind) in found:
            env.pop(name, None)
            dim_env.pop(name, None)
            if name in shared_here:
                continue
            lost.discard(name)
            numbers.bind(name, kind)
            if dim is not None:
                dim_env[name] = dim
            elif ref is not None:
                env[name] = ref

    # Walk statements sequentially; handle `if` branches by splitting facts.
    for at, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue  # docstring

        shared_here |= nonlocal_names(stmt)
        lose(nonlocal_names(stmt) | walrus_names(stmt))
        if isinstance(stmt, ast.Assign):
            assign(stmt.targets, stmt.value)

        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            assign([stmt.target], stmt.value)

        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            held = ast.copy_location(ast.Name(id=name, ctx=ast.Load()), stmt)
            binop = ast.copy_location(ast.BinOp(left=held, op=stmt.op, right=stmt.value), stmt)
            size = resolve_dim_expr(binop)
            if name in dim_env and size is not None:
                dim_env[name] = size
            elif name in env and not isinstance(stmt.op, ast.MatMult) and library in ("numpy", "torch"):
                # They write into the array, which keeps its shape.
                target, value = shape_of(held), lower_expr(stmt.value)
                if target == () and library == "numpy" and not is_written(env[name]):
                    ref = combine(env[name], value, held, stmt.value)
                    if ref is None:
                        lose([name])
                    else:
                        env[name] = ref
                elif value is None:
                    if not number(stmt.value):
                        incomplete_reasons.append(
                            f"line {stmt.lineno}: the shape of `{ast.unparse(stmt.value)}` is not known"
                        )
                elif target is None or any(isinstance(size, (Run, AnyDim)) for size in target):
                    incomplete_reasons.append(f"line {stmt.lineno}: the shape of `{name}` is not known")
                else:
                    add_step(Step("broadcast_to", value, target))
            elif name in env:
                ref = lower_expr(binop)
                if library == "numpy" and isinstance(stmt.op, ast.MatMult) and ref is not None and trace is None:
                    # NumPy writes into the array here too. PyTorch, JAX and MLX give the name a new one.
                    if not matmul_in_place(ref):
                        incomplete_reasons.append(f"line {stmt.lineno}: `{ast.unparse(stmt)}`")
                if ref is None:
                    lose([name])
                else:
                    env[name] = ref
            else:
                kind, ref = numbers.kind(binop, env, dim_env), lower_expr(binop)
                dim_env.pop(name, None)
                numbers.bind(name, kind)
                if ref is not None and name not in shared_here:
                    env[name] = ref

        elif isinstance(stmt, ast.Expr):
            lower_expr(stmt.value)

        elif isinstance(stmt, ast.Assert):
            cond = _parse_condition(stmt.test, resolve_dim_expr, holds=True)
            if cond is not None:
                cur_facts = _facts_from_condition(cond, cur_facts)
                assumed.append(cond)
                unconditional_assumed.append(cond)
            if trace is not None:
                trace.read(stmt.test, cond, cur_facts)

        elif isinstance(stmt, ast.Return):
            ref = None if stmt.value is None else lower_expr(stmt.value)
            if trace is not None:
                trace.returned, trace.steps, trace.facts = ref, steps, cur_facts
            break

        elif isinstance(stmt, ast.Raise):
            break

        elif isinstance(stmt, ast.If):
            cond_then = _parse_condition(stmt.test, resolve_dim_expr, holds=True)
            cond_else = _parse_condition(stmt.test, resolve_dim_expr, holds=False)

            # Pure guard-and-raise (`if not (...): raise ValueError(...)`):
            # matches `_guards.py` and makes `numty_codmod --guards` idempotent.
            if not stmt.orelse and _is_pure_raise_block(stmt.body):
                if cond_else is not None:
                    cur_facts = _facts_from_condition(cond_else, cur_facts)
                    assumed.append(cond_else)
                    unconditional_assumed.append(cond_else)
                if trace is not None:
                    trace.read(stmt.test, cond_else, cur_facts)
                continue

            # A branch that returns is read with the code after the `if` behind the other branch only.
            split = trace is None and returns_inside(stmt) and splits < _MAX_SPLITS
            rest = stmts[at + 1 :] if split else []

            # Flush prefix steps before branching.
            prefix_guard, prefix_ok, prefix_reasons = _eval_chain_steps(
                inputs, steps, cur_facts, assumed, dialect, no_copy=no_copy
            )
            if prefix_guard != TRUE:
                branch_guards.append(prefix_guard)
            if not prefix_ok:
                incomplete_reasons.extend(prefix_reasons)

            base_facts = (
                _facts_from_condition(prefix_guard, cur_facts)
                if prefix_ok and prefix_guard not in (TRUE, FALSE)
                else cur_facts
            )
            base_assumed = (
                [*assumed, prefix_guard]
                if prefix_ok and prefix_guard not in (TRUE, FALSE)
                else list(assumed)
            )
            facts_then = _facts_from_condition(cond_then, base_facts)
            facts_else = _facts_from_condition(cond_else, base_facts)
            assumed_then = [*base_assumed, cond_then] if cond_then is not None else list(base_assumed)
            assumed_else = [*base_assumed, cond_else] if cond_else is not None else list(base_assumed)

            def branch(block: list[ast.stmt], facts: sr.Facts, assumed: list[Condition]) -> tuple[Condition, list[str]]:
                """What ``block`` needs, and the code after the ``if`` when it is read with it."""
                if _always_raises(block):
                    return TRUE, []
                guard, ok, reasons = _eval_block(
                    [*block, *rest],
                    inputs=inputs,
                    steps=steps,
                    env=env,
                    dim_env=dim_env,
                    facts=facts,
                    assumed=assumed,
                    library=library,
                    dialect=dialect,
                    aliases=cur_aliases,
                    no_copy=no_copy,
                    known_callees=known_callees,
                    inline_stack=inline_stack,
                    shared=frozenset(shared_here),
                    unclear=frozenset(lost),
                    numbers=numbers,
                    splits=splits + 1,
                )
                return guard, [] if ok else reasons

            then_guard, then_reasons = branch(stmt.body, facts_then, assumed_then)
            else_guard, else_reasons = branch(stmt.orelse, facts_else, assumed_else)
            incomplete_reasons += then_reasons + else_reasons
            if cond_then is not None and cond_else is not None:
                branch_guards.append(any_of(cond_else, then_guard))
                branch_guards.append(any_of(cond_then, else_guard))
            else:
                branch_guards += [then_guard, else_guard]
                if then_guard != else_guard:
                    # Each guard is needed for one value of the test only.
                    incomplete_reasons.append(f"line {stmt.lineno}: the test of `if` is not about sizes")
            if split:
                combined = _simplify_guard_under_conds(all_of(*branch_guards), unconditional_assumed)
                return combined, not incomplete_reasons, incomplete_reasons
            if trace is None and returns_inside(stmt):
                incomplete_reasons.append(f"line {stmt.lineno}: too many branches that return")

            body_exits = _block_exits(stmt.body)
            else_exits = _block_exits(stmt.orelse)
            if body_exits and else_exits:
                # Both branches exit: nothing after this `if` runs.
                combined = _simplify_guard_under_conds(
                    all_of(*branch_guards) if branch_guards else TRUE,
                    unconditional_assumed,
                )
                return combined, not incomplete_reasons, incomplete_reasons
            if body_exits and not stmt.orelse:
                # Rest of block runs only when `not test` holds.
                if cond_else is not None:
                    cur_facts = facts_else
                    assumed = assumed_else
                continue
            if else_exits and not body_exits:
                if cond_then is not None:
                    cur_facts = facts_then
                    assumed = assumed_then
                lose({name for sub in stmt.body for name in bound_names(sub)})
                continue
            # After a branch that does not exit, a name that it binds can have either value.
            lose(bound_names(stmt))
            lost |= bound_names(stmt)

        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match)):
            incomplete_reasons.append(f"line {stmt.lineno}: {type(stmt).__name__.lower()} statement")
            lose(bound_names(stmt))

        else:
            lose(bound_names(stmt))

    if trace is not None:
        return TRUE, False, incomplete_reasons
    tail_guard, tail_ok, tail_reasons = _eval_chain_steps(
        inputs, steps, cur_facts, assumed, dialect, no_copy=no_copy
    )
    if tail_guard != TRUE:
        branch_guards.append(tail_guard)
    if not tail_ok:
        incomplete_reasons.extend(tail_reasons)

    combined = _simplify_guard_under_conds(
        all_of(*branch_guards) if branch_guards else TRUE,
        unconditional_assumed,
    )
    return combined, not incomplete_reasons, incomplete_reasons


# ---------------------------------------------------------------------------
# Module-function lowering helpers (NumPy/JAX and PyTorch)
# ---------------------------------------------------------------------------

def _lower_torch_call(
    torch_fn: str,
    call: ast.Call,
    *,
    lower_expr: Any,
    add_step: Any,
    resolve_shape_arg: Any,
    lower_flatten: Any,
    lower_reduction: Any,
    lower_arg_reduce: Any,
    lower_clip: Any,
    combine: Any,
    lower_product: Any,
    steps: list[Step],
) -> Any:
    if torch_fn in _UNARY_SHAPE_PRESERVING_TORCH and call.args:
        arg = lower_expr(call.args[0])
        return add_step(Step("like", arg)) if arg is not None else _UNRESOLVED
    if torch_fn in ("clip", "clamp") and call.args:
        arg = lower_expr(call.args[0])
        if arg is not None:
            res = lower_clip(arg, list(call.args[1:]), list(call.keywords))
            if res is not None:
                return res
        return _UNRESOLVED
    if torch_fn in TORCH_BINARY_BROADCAST_FUNCS and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        return combine(a, b, call.args[0], call.args[1])
    if torch_fn == "masked_fill" and call.args:
        a, mask = lower_expr(call.args[0]), lower_expr(argument(call, 1, "mask") or ast.Constant(None))
        return add_step(Step("broadcast", a, mask)) if a is not None and mask is not None else _UNRESOLVED
    if torch_fn == "where" and len(call.args) == 3:
        c, a, b = lower_expr(call.args[0]), lower_expr(call.args[1]), lower_expr(call.args[2])
        if c is not None and a is not None and b is not None:
            return add_step(Step("where", c, a, b))
        return _UNRESOLVED
    if torch_fn in ("matmul", "mm", "bmm", "dot", "inner", "outer") and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        if a is not None and b is not None:
            res = lower_product(torch_fn, a, b)
            if res is not None:
                return res
        return _UNRESOLVED
    if (
        torch_fn in ("cat", "concat", "concatenate", "stack", "vstack", "hstack", "dstack", "column_stack")
        and call.args
    ):
        seq = call.args[0]
        if not isinstance(seq, (ast.List, ast.Tuple)) or not seq.elts:
            return _UNRESOLVED
        items: list[Ref] = []
        for elt in seq.elts:
            r = lower_expr(elt)
            if r is None:
                return _UNRESOLVED
            items.append(r)
        if torch_fn in ("cat", "concat", "concatenate", "stack"):
            ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
            ax = 0 if ax_node is None else _int_literal(ax_node)
            if ax is None:
                return _UNRESOLVED
            op_name = "stack" if torch_fn == "stack" else "concatenate"
            return add_step(Step(op_name, items, axis=ax))
        return add_step(Step(torch_fn, items))
    if torch_fn == "reshape" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        shape = resolve_shape_arg(list(call.args[1:]))
        if arg is not None and shape is not None:
            return add_step(Step("reshape", arg, shape))
        return _UNRESOLVED
    if torch_fn == "ravel" and call.args:
        arg = lower_expr(call.args[0])
        return add_step(Step("ravel", arg)) if arg is not None else _UNRESOLVED
    if torch_fn == "flatten" and call.args:
        arg = lower_expr(call.args[0])
        if arg is not None:
            res = lower_flatten(arg, list(call.args[1:]), list(call.keywords))
            if res is not None:
                return res
        return _UNRESOLVED
    if torch_fn == "transpose" and len(call.args) >= 3:
        arg = lower_expr(call.args[0])
        a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
        if arg is not None and a1 is not None and a2 is not None:
            return add_step(Step("swapaxes", arg, a1, a2))
        return _UNRESOLVED
    if torch_fn == "permute" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        axes = _parse_int_or_tuple(call.args[1])
        if arg is not None and isinstance(axes, tuple):
            return add_step(Step("transpose", arg, axes))
        return _UNRESOLVED
    if torch_fn in ("swapaxes", "swapdims") and len(call.args) >= 3:
        arg = lower_expr(call.args[0])
        a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
        if arg is not None and a1 is not None and a2 is not None:
            return add_step(Step("swapaxes", arg, a1, a2))
        return _UNRESOLVED
    if torch_fn in ("moveaxis", "movedim") and len(call.args) >= 3:
        arg = lower_expr(call.args[0])
        src = _parse_int_or_tuple(call.args[1])
        dst = _parse_int_or_tuple(call.args[2])
        if arg is not None and src is not None and dst is not None:
            return add_step(Step("moveaxis", arg, src, dst))
        return _UNRESOLVED
    if torch_fn == "squeeze" and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
        ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
        if ax_node is not None and ax is None:
            return _UNRESOLVED
        return add_step(Step("squeeze", arg, ax))
    if torch_fn == "unsqueeze" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        ax = _int_literal(call.args[1])
        if arg is not None and ax is not None:
            return add_step(Step("expand_dims", arg, ax))
        return _UNRESOLVED
    if torch_fn == "tile" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        reps = _parse_int_or_tuple(call.args[1])
        if arg is not None and reps is not None:
            return add_step(Step("tile", arg, reps))
        return _UNRESOLVED
    if torch_fn == "repeat_interleave" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        rep_n = _int_literal(call.args[1])
        ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "dim")
        ax = None if ax_node is None else _int_literal(ax_node)
        if arg is not None and rep_n is not None and (ax_node is None or ax is not None):
            return add_step(Step("repeat", arg, rep_n, axis=ax))
        return _UNRESOLVED
    if torch_fn == "broadcast_to" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        shape = resolve_shape_arg([call.args[1]])
        if arg is not None and shape is not None:
            return add_step(Step("broadcast_to", arg, shape))
        return _UNRESOLVED
    if torch_fn == "diff" and call.args:
        arg = lower_expr(call.args[0])
        if arg is None or adds_ends(call):
            return _UNRESOLVED
        n_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "n")
        ax_node = call.args[2] if len(call.args) >= 3 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
        n = 1 if n_node is None else _int_literal(n_node)
        ax = -1 if ax_node is None else _int_literal(ax_node)
        if n is None or ax is None:
            return _UNRESOLVED
        return add_step(Step("diff", arg, n=n, axis=ax))
    if torch_fn in TORCH_REDUCTION_NAMES and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        before = len(steps)
        res = lower_reduction(torch_fn, arg, list(call.args[1:]), list(call.keywords))
        return res if (res is not None or len(steps) > before) else _UNRESOLVED
    if torch_fn in ("argmax", "argmin") and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        before = len(steps)
        res = lower_arg_reduce(arg, list(call.args[1:]), list(call.keywords))
        return res if (res is not None or len(steps) > before) else _UNRESOLVED
    if torch_fn in ("cumsum", "cumprod") and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        ax_node = call.args[1] if len(call.args) >= 2 else (_kwarg(call, "dim") or _kwarg(call, "axis"))
        ax = None if ax_node is None else _int_literal(ax_node)
        if ax_node is not None and ax is None:
            return _UNRESOLVED
        return add_step(Step("cumulative", arg, axis=ax))
    if torch_fn in ("zeros", "ones", "empty", "randn", "rand") and call.args:
        shape = resolve_shape_arg(list(call.args))
        return add_step(Step("like", shape)) if shape is not None else None
    if torch_fn in ("zeros_like", "ones_like", "empty_like", "full_like", "randn_like", "rand_like") and call.args:
        arg = lower_expr(call.args[0])
        return add_step(Step("like", arg)) if arg is not None else _UNRESOLVED
    return _UNRESOLVED


def _lower_np_call(
    fn_name: str,
    call: ast.Call,
    *,
    lower_expr: Any,
    add_step: Any,
    resolve_shape_arg: Any,
    lower_reduction: Any,
    lower_arg_reduce: Any,
    lower_clip: Any,
    lower_partition: Any,
    combine: Any,
    number: Any,
    steps: list[Step],
) -> Any:
    if fn_name in _UNARY_SHAPE_PRESERVING_NP and call.args:
        arg = lower_expr(call.args[0])
        rule = sort_rule(call) if fn_name == "sort" else "like"
        return add_step(Step(rule, arg)) if arg is not None and rule is not None else _UNRESOLVED
    if fn_name == "clip" and call.args:
        arg = lower_expr(call.args[0])
        if arg is not None:
            res = lower_clip(arg, list(call.args[1:]), list(call.keywords))
            if res is not None:
                return res
        return _UNRESOLVED
    if fn_name in _BINARY_BROADCAST_NP_FUNCS and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        return combine(a, b, call.args[0], call.args[1])
    if fn_name == "broadcast_arrays" and call.args:
        ops = [lower_expr(a) for a in call.args]
        if all(o is not None for o in ops):
            return add_step(Step("broadcast_arrays", *ops))
        return _UNRESOLVED
    if fn_name == "where" and len(call.args) == 3:
        c, a, b = lower_expr(call.args[0]), lower_expr(call.args[1]), lower_expr(call.args[2])
        if c is not None and a is not None and b is not None:
            return add_step(Step("where", c, a, b))
        array, other = (a, call.args[2]) if a is not None else (b, call.args[1])
        if c is not None and array is not None and number(other):
            return add_step(Step("broadcast", c, array))
        return _UNRESOLVED
    if fn_name in ("matmul", "dot", "inner", "outer") and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        if a is not None and b is not None:
            return add_step(Step(fn_name, a, b))
        return _UNRESOLVED
    if fn_name == "vecdot" and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
        ax = -1 if ax_node is None else _int_literal(ax_node)
        if a is not None and b is not None and ax is not None:
            return add_step(Step("vecdot", a, b, axis=ax))
        return _UNRESOLVED
    if fn_name == "tensordot" and len(call.args) >= 2:
        a, b = lower_expr(call.args[0]), lower_expr(call.args[1])
        axes_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axes")
        axes: Any = 2 if axes_node is None else _parse_int_or_tuple(axes_node)
        if a is not None and b is not None and axes is not None:
            return add_step(Step("tensordot", a, b, axes=axes))
        return _UNRESOLVED
    if fn_name in _REDUCTION_NAMES and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        before = len(steps)
        res = lower_reduction(fn_name, arg, list(call.args[1:]), list(call.keywords))
        return res if (res is not None or len(steps) > before) else _UNRESOLVED
    if fn_name in ("argmax", "argmin") and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        before = len(steps)
        res = lower_arg_reduce(arg, list(call.args[1:]), list(call.keywords))
        return res if (res is not None or len(steps) > before) else _UNRESOLVED
    if fn_name in ("cumsum", "cumprod") and call.args:
        arg = lower_expr(call.args[0])
        if arg is None or adds_initial(call):
            return _UNRESOLVED
        ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
        ax = None if ax_node is None else _int_literal(ax_node)
        if ax_node is not None and ax is None:
            return _UNRESOLVED
        return add_step(Step("cumulative", arg, axis=ax))
    if fn_name == "reshape" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        shape = resolve_shape_arg(list(call.args[1:]))
        if arg is not None and shape is not None:
            return add_step(Step("reshape", arg, shape))
        return _UNRESOLVED
    if fn_name == "ravel" and call.args:
        arg = lower_expr(call.args[0])
        return add_step(Step("ravel", arg)) if arg is not None else _UNRESOLVED
    if fn_name == "transpose" and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axes")
        if ax_node is None:
            return add_step(Step("transpose", arg))
        axes = _parse_int_or_tuple(ax_node)
        if isinstance(axes, tuple):
            return add_step(Step("transpose", arg, axes))
        return _UNRESOLVED
    if fn_name == "swapaxes" and len(call.args) >= 3:
        arg = lower_expr(call.args[0])
        a1, a2 = _int_literal(call.args[1]), _int_literal(call.args[2])
        if arg is not None and a1 is not None and a2 is not None:
            return add_step(Step("swapaxes", arg, a1, a2))
        return _UNRESOLVED
    if fn_name == "moveaxis" and len(call.args) >= 3:
        arg = lower_expr(call.args[0])
        src = _parse_int_or_tuple(call.args[1])
        dst = _parse_int_or_tuple(call.args[2])
        if arg is not None and src is not None and dst is not None:
            return add_step(Step("moveaxis", arg, src, dst))
        return _UNRESOLVED
    if fn_name == "squeeze" and call.args:
        arg = lower_expr(call.args[0])
        if arg is None:
            return _UNRESOLVED
        ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
        ax = None if ax_node is None else _parse_int_or_tuple(ax_node)
        if ax_node is not None and ax is None:
            return _UNRESOLVED
        return add_step(Step("squeeze", arg, ax))
    if fn_name == "expand_dims" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        ax = _parse_int_or_tuple(call.args[1])
        if arg is not None and ax is not None:
            return add_step(Step("expand_dims", arg, ax))
        return _UNRESOLVED
    if fn_name in ("concatenate", "concat", "stack", "vstack", "hstack", "dstack", "column_stack") and call.args:
        seq = call.args[0]
        if not isinstance(seq, (ast.List, ast.Tuple)) or not seq.elts:
            return _UNRESOLVED
        items: list[Ref] = []
        for elt in seq.elts:
            r = lower_expr(elt)
            if r is None:
                return _UNRESOLVED
            items.append(r)
        if fn_name in ("concatenate", "concat", "stack"):
            ax_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "axis")
            ax = 0 if ax_node is None else _int_literal(ax_node)
            if ax is None:
                return _UNRESOLVED
            op_name = "stack" if fn_name == "stack" else "concatenate"
            return add_step(Step(op_name, items, axis=ax))
        return add_step(Step(fn_name, items))
    if fn_name == "diff" and call.args:
        arg = lower_expr(call.args[0])
        if arg is None or adds_ends(call):
            return _UNRESOLVED
        n_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "n")
        ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
        n = 1 if n_node is None else _int_literal(n_node)
        ax = -1 if ax_node is None else _int_literal(ax_node)
        if n is None or ax is None:
            return _UNRESOLVED
        return add_step(Step("diff", arg, n=n, axis=ax))
    if fn_name == "pad" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        pw = _parse_pad_width(call.args[1])
        if arg is not None and pw is not None:
            return add_step(Step("pad", arg, pw))
        return _UNRESOLVED
    if fn_name == "tile" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        reps = _parse_int_or_tuple(call.args[1])
        if arg is not None and reps is not None:
            return add_step(Step("tile", arg, reps))
        return _UNRESOLVED
    if fn_name == "repeat" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        rep_n = _int_literal(call.args[1])
        ax_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "axis")
        ax = None if ax_node is None else _int_literal(ax_node)
        if arg is not None and rep_n is not None and (ax_node is None or ax is not None) and not states_total(call):
            return add_step(Step("repeat", arg, rep_n, axis=ax))
        return _UNRESOLVED
    if fn_name == "broadcast_to" and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        shape = resolve_shape_arg([call.args[1]])
        if arg is not None and shape is not None:
            return add_step(Step("broadcast_to", arg, shape))
        return _UNRESOLVED
    if fn_name in ("partition", "argpartition") and len(call.args) >= 2:
        arg = lower_expr(call.args[0])
        if arg is not None:
            res = lower_partition(fn_name, arg, list(call.args[1:]), list(call.keywords))
            if res is not None:
                return res
        return _UNRESOLVED
    if fn_name == "searchsorted" and len(call.args) >= 2:
        a = lower_expr(call.args[0])
        if a is not None:
            v = lower_expr(call.args[1])
            if v is not None:
                return add_step(Step("searchsorted", a, v))
            if number(call.args[1]):
                return add_step(Step("searchsorted", a, ()))
        return _UNRESOLVED
    if fn_name in ("argwhere", "flatnonzero") and call.args:
        # How many entries are true depends on the values, as for `x[mask]`,
        # and a chain has no step for it. The argument's own steps count.
        lower_expr(call.args[0])
        return _UNRESOLVED
    if fn_name in _SHAPE_CONSTRUCTORS and call.args:
        shape = resolve_shape_arg([call.args[0]])
        return add_step(Step("like", shape)) if shape is not None else None
    if fn_name in ("zeros_like", "ones_like", "empty_like", "full_like") and call.args:
        arg = lower_expr(call.args[0])
        return add_step(Step("like", arg)) if arg is not None else _UNRESOLVED
    return _UNRESOLVED


# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

def _is_nn_module_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id == "Module":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Module":
            return True
    return False


def guards_for_module(
    tree: ast.Module,
    *,
    no_copy: bool = False,
) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, FunctionGuard]]:
    """Compute ``(fn_node, FunctionGuard)`` for every top-level function and method in ``tree``."""
    aliases = aliases_of_module(tree)
    head_libs = module_head_libraries(tree)
    callees: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] = {
        name: (fn, aliases) for name, fn in module_functions(tree).items()
    }

    found: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, FunctionGuard]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fg = analyze_function_guard(
                stmt,
                qualname=stmt.name,
                aliases=aliases,
                head_libs=head_libs,
                no_copy=no_copy,
                callee_defs=callees,
            )
            if fg is not None:
                found.append((stmt, fg))
        elif isinstance(stmt, ast.ClassDef):
            nn_mod = _is_nn_module_class(stmt)
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fg = analyze_function_guard(
                        member,
                        qualname=f"{stmt.name}.{member.name}",
                        aliases=aliases,
                        head_libs=head_libs,
                        is_method=True,
                        is_nn_module_method=nn_mod,
                        no_copy=no_copy,
                        callee_defs=callees,
                    )
                    if fg is not None:
                        found.append((member, fg))
    return found


def guard_for_source(
    src: str,
    func_name: str,
    *,
    no_copy: bool = False,
) -> FunctionGuard | None:
    """Convenience helper: compute ``FunctionGuard`` for ``func_name`` (or ``Cls.meth``) in ``src``."""
    tree = ast.parse(src)
    for _, fg in guards_for_module(tree, no_copy=no_copy):
        if fg.qualname == func_name or fg.name == func_name:
            return fg
    return None
