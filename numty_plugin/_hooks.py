"""_hooks.py — sole dispatch owner (Plugin + get_* + _method_hook; the numpy
function table is _table.py). (Phase 5, #199). Top-level imports go to earlier
layers only (order in tests/test_layout.py, _LAYERS). A function-local
facade import is used only for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

from mypy.nodes import (
    ARG_POS, CallExpr, Decorator, Expression, FuncDef, ListExpr, MypyFile, OpExpr,
    OverloadedFuncDef, StarExpr, SymbolNode, TupleExpr, TypeAlias, TypeInfo, TypeVarLikeExpr, Var,
)
from mypy.argmap import map_actuals_to_formals
from mypy.build import PRI_MED
from mypy.plugin import (
    AnalyzeTypeContext, AttributeContext, FunctionContext, FunctionSigContext, MethodContext,
    MethodSigContext, Plugin, ReportConfigContext,
)
from mypy.plugins.default import DefaultPlugin
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, Overloaded, RawExpressionType,
    Type,
    TypeOfAny, TypeVarLikeType, UnionType, get_proper_type,
)

if TYPE_CHECKING:
    from mypy.tvar_scope import TypeVarLikeScope
    from mypy.typeanal import TypeAnalyser
    from mypy.types import UnboundType

from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_ANNOTATION, NUMTY_BROADCAST, _CANARY_BY_MODULE, _swallowed, _warn_startup
from ._errors import _checked_operand, _quiet_type
from ._memo import expression_type
from ._trace import _numty_strict
from ._state import STATE

from ._exprs import _LATE_PREFIXES

from ._types import (
    _ndarray_parts, _parts_or_unpack, _distribute_solve, _mentions_ndarray,
    _info_mentions_array, _note_rank_mismatches, _ndarray_type, _union_members, _OPERATOR_DUNDERS,
)
from ._adapter_notes import is_watching, stop_watching, watch_analyzer, watch_checker
from ._callbind import (
    TS_SHAPE_FUNCTIONS, _conflict_pairs, _emit_call_site_conflicts, _callsite_formula_return, _relax_free_unpack,
    _union_actual_variants, outer_sizes, ts_shape_signature_hook, without_shadowed,
)
from ._builders import _display_list_dtype, _guard_mixed, _named_dtype
from ._joins import _JOIN_SIGNATURES, c_getitem_hook, grid_getitem_hook, join_signature_hook, r_getitem_hook
from ._matmul import (
    _contraction_parts, _matmul_names_report, _matmul_result, _partly_known_clash, matmul_hook,
    contraction_signature_hook, dot_method_hook, matmul_method_hook, rmatmul_method_hook,
    imatmul_method_hook,
)
from ._ops import nonzero_method_hook, trace_method_hook, repeat_method_hook, searchsorted_method_hook
from ._matrix import diagonal_method_hook, multi_dot_signature_hook
from ._reshape import (
    _reshape_new_dims, _scalar_key, reshape_method_hook, transpose_method_hook, swapaxes_method_hook,
    mt_attribute_hook, squeeze_method_hook,
)
from ._reductions import (
    _display_operand, allany_method_hook, reduction_method_hook, ufunc_method_hook, arg_method_hook,
    cumsum_method_hook, ravel_method_hook, flatten_method_hook,
)
from ._random import RNG_METHODS, legacy_rand_hook, rng_method_hook
from ._einsum import _einsum_signature_hook
from ._linalg import _linalg_cross_signature_hook, _norm_signature_hook
from ._indexing import (
    compress_method_hook, getitem_method_hook, iter_method_hook, setitem_method_hook, take_method_hook,
    ufunc_at_method_hook,
)
from ._apply import apply_along_axis_signature_hook, axis_move_signature_hook
from ._shaped import inplace_sort_method_hook, item_method_hook, put_method_hook, view_method_hook
from ._poly import series_val_method_hook
from ._broadcast import (
    broadcast_method_hook, choose_method_hook, clip_method_hook, compare_method_hook, divmod_function_hook,
    divmod_method_hook, floordiv_mod_pow_method_hook, inplace_method_hook, logical_method_hook,
    round_method_hook, subtract_method_hook, truediv_method_hook, ufunc_call_hook, ufunc_named_hook,
)
from ._heads import (
    _FAM_HEAD_DTYPES, _arr_head, _class_type_arg, _fam_applied, _fam_arg, _fam_bare, _fam_bind_words,
    _fam_ensure_implicit,
    _fam_expr, _fam_head, _fam_string, _index_head,
)
from ._exprs import _form_names, _iter_tvarlikes
from ._reshape import _known_rank_parts, _movable_parts
from ._linalg import _dtype_base
from ._broadcast_core import _rank_in_doubt
from ._types import (
    _mask_pair_in, _named_pair_in, _names_enabled, _unpack_shape,
)
from ._unions import (
    _UNION_PAIR_METHODS, _reflected_name, _union_pair_hook, _union_reflected_hook, paired_members_hook,
    _union_signature_clash,
)
from ._values import value_checked_method
from ._callsite import _relax_dynamic_formals, _report_call_site_names, _report_index_call_site, minmax_function_hook
from ._protocols import widen_protocol_formals
from ._callsite import _overloaded_method, failed_overload_hook, overloaded_with_arrays, record_overload_start
from ._callsite import (
    FOLDS, decorator_hook, folded_sizes_hook, keep_returned_sizes, open_left_out_sizes, solved_sizes_hook,
    takes_a_function,
)
from ._types import shape_attribute_hook
from ._attrs import (  # noqa: F401 (re-exported by __init__.py)
    _has_expr_var, _subst_attr_type, _subst_expr_dim, _subst_method_sig, alias_with_args, base_has_formula,
    fields_with_args, open_attributes, replace_signature_hook, substituted_attribute_hook, with_open_fields,
)
from ._returns import _return_sig_for_dynamic
from ._sequences import len_function_hook, ndim_attribute_hook, rows_function_hook, size_attribute_hook
from ._frames import POLARS_FRAME_TO_NUMPY, POLARS_SERIES_TO_NUMPY, frame_to_numpy_hook
from ._aliases import held_call_hook, holds_numpy_function, masked_attribute_hook
from ._aliases import masked_function_hook, masked_method_hook
from ._table import _NUMPY_FUNCTION_HOOKS
from ._export import wrap_infer_export
from ._require import reveal_guard_hook
from ._guards import at_site
from ._library import LIB, LIBRARY_PACKAGES, both_arrays_mode, jax_mode, jax_x64, mlx_mode, strict_mode, torch_mode
from ._jax import (
    CONTAINER_READS, CONTAINER_WRITES, JAX_ARRAY_NAMES, JAX_AT_DIVIDE, JAX_CARRIER_METHOD, JAX_HEAD_DTYPES,
    JAX_MODULE, JAX_SCAN, JaxRouter, array_annotation_hook, builtin_hook, container_read_hook,
    container_signature_hook, container_write_hook, imports_jax as _imports_jax, invariant_formals,
    let_plain_arrays_fit, library_value_hook, numpy_hook, scan_signature_hook, user_hook,
)
from ._torch import (
    TORCH_HEAD_DTYPES, TORCH_MODULE, TORCH_PARAMETER_NAMES, TORCH_TENSOR_NAMES, imports_torch,
    parameter_annotation_hook, torch_annotation_hook,
)
from ._torch_layers import TORCH_CARRIER_PREFIX, TorchLayerRouter
from ._mlx import (
    MLX_ARRAY_NAMES, MLX_HEAD_DTYPES, MLX_MODULE, imports_mlx, mlx_annotation_hook,
)
from ._mlx_layers import MLX_CARRIER_PREFIX, MlxLayerRouter
from ._array_api import (
    ARRAY_API_HEAD_DTYPES, ARRAY_API_MODULE, ARRAY_API_NAMESPACES, ARRAY_API_PREFIXES, ArrayApiRouter,
    imports_array_api, strict_head,
)
from ._portable import (
    array_namespace_hook, dtype_signature, field_hook, is_array_namespace, library_signature,
    partial_call_hook, partial_hook, strict_module_hook, strict_module_signature,
)



# Bare ufunc objects (np.sqrt, np.add, ...) are stub variables, not
# functions, so get_function_hook never sees them. Their generic type
# carries the ufunc name as a Literal, which ufunc_call_hook reads.
_UFUNC_CALLS = frozenset({
    "numpy.ufunc.__call__",
    "numpy._typing._ufunc._UFunc_Nin1_Nout1.__call__",
    "numpy._typing._ufunc._UFunc_Nin2_Nout1.__call__",
    "numpy._typing._ufunc._UFunc_Nin1_Nout2.__call__",
    "numpy._typing._ufunc._UFunc_Nin2_Nout2.__call__",
    "numpy._typing._ufunc._GUFunc_Nin2_Nout1.__call__",
})


def _display_array(ctx: FunctionContext | MethodContext, tp: Type, expr: Expression) -> Type:
    """The array numpy makes of a list or tuple display operand, else `tp`.

    A flat display of Python numbers is `(len,)` in int64 or float64, and
    a display of arrays or of such lists is stacked (`_display_operand`).
    numpy makes the array before the operation, so its dtype counts in
    full, unlike a Python scalar's: `x32 + [1.0, 2.0]` is float64.
    """
    if not isinstance(expr, (ListExpr, TupleExpr)) or not expr.items:
        return tp
    if any(isinstance(e, StarExpr) for e in expr.items):
        return tp
    flat = _display_list_dtype(ctx, expr.items)
    if flat is not None:
        return _ndarray_type(ctx, [len(expr.items)], flat)
    return _display_operand(ctx, (tp, expr))


# Functions whose array operands may be written as displays, read through
# displays_as_arrays_hook as the ufunc calls are: `np.cross(p, [0, 0, 1])`.
# The value says whether a report for the array reading is kept. It is
# not for the functions whose overloads mypy would then try again with
# the list, which adds an `[arg-type]` or `[type-var]` error of its own.
# The ndarray methods that read a display argument the same way
# (`m.dot([1.0, 2.0, 3.0])`), with the same flag: mypy adds nothing of
# its own to a method's report.
_DISPLAY_METHODS = {"clip": True, "dot": True}

_DISPLAY_FUNCTIONS = {
    "numpy._core.multiarray.dot": False,
    "numpy._core.multiarray.inner": False,
    "numpy._core.multiarray.vdot": False,
    "numpy._core.multiarray.where": True,
    "numpy._core.einsumfunc.einsum": False,
    "numpy._core.numeric.convolve": False,
    "numpy._core.numeric.correlate": False,
    "numpy._core.numeric.cross": True,
    "numpy._core.numeric.tensordot": True,
    "numpy.lib._arraysetops_impl.intersect1d": True,
    "numpy.lib._arraysetops_impl.setdiff1d": True,
    "numpy.lib._arraysetops_impl.setxor1d": True,
    "numpy.lib._arraysetops_impl.union1d": True,
    "numpy.lib._arraysetops_impl.unique": True,
    "numpy._core.fromnumeric.clip": True,
    "numpy.lib._function_base_impl.append": True,
    "numpy.lib._function_base_impl.average": True,
    "numpy.lib._function_base_impl.meshgrid": True,
    "numpy.lib._polynomial_impl.polyfit": True,
    "numpy.lib._function_base_impl.digitize": True,
    "numpy.lib._function_base_impl.interp": True,
    "numpy._core.numeric.isclose": False,
    "numpy._core.numeric.outer": True,
    "numpy.lib._shape_base_impl.kron": True,
    "numpy.linalg._linalg.cross": False,
    "numpy.linalg._linalg.outer": True,
    "numpy.linalg._linalg.solve": True,
}


def displays_as_arrays_hook(hook: Callable[..., Type], reports: bool) -> Callable[..., Type]:
    """`hook` with each list or tuple display operand read as its array (`_display_array`).

    For the ndarray operators, ufunc calls and `_DISPLAY_FUNCTIONS`:
    `a * [1.0, 3.0]` keeps `a`'s `(K, 2)`, and `np.maximum(a, [0, 0])`
    broadcasts against `(2,)`. Without `reports`, a call whose answer for
    the array would be a report keeps the answer it had for the list
    instead, with no report. That is for the operators: mypy then tries
    the list's own reflected method, and `list.__rmul__` and `list.__eq__`
    accept an ndarray, so the report would be dropped and the list's type
    would win (`a * [1.0, 2.0]` would be `list[float]`).
    """
    def wrapped(ctx: FunctionContext | MethodContext) -> Type:
        types = [
            [_display_array(ctx, tp, expr) for tp, expr in zip(group, exprs)]
            for group, exprs in zip(ctx.arg_types, ctx.args)
        ]
        if not any(a is not b for new, old in zip(types, ctx.arg_types) for a, b in zip(new, old)):
            return hook(ctx)
        read = ctx._replace(arg_types=types)
        msg = getattr(ctx.api, "msg", None)
        if reports:
            return hook(read)
        if msg is None:
            return hook(ctx)
        with msg.filter_errors() as watcher:
            result = hook(read)
        return hook(ctx) if watcher.has_new_errors() else result
    return wrapped

class NumtyPlugin(Plugin):
    def __init__(self, options) -> None:
        super().__init__(options)
        # Phase 4 (#198): process-global bundle; never NumtyState() here.
        self.state = STATE
        # Fullnames of TypeVars first bound from inside a string dim spec
        # (see _fam_bind_words). The pre-pass never saw them, so they are
        # missing from the analyzed function's variables; the call-site
        # hook adds them back so concrete calls still check and infer.
        self._fam_late_bound: set[str] = set()
        self._bare_tuple_guard: set[str] = set()
        self._alias_guard: set[str] = set()
        # mypy takes the first plugin with a hook, and its own comes last.
        self._mypys = DefaultPlugin(options)
        stop_watching()
        # Issue #164 step 2: stub canary state, once per module per run.
        self._startup_canary_checked: set[str] = set()
        # Bundle fields mirror the owning plugin's set objects (identity).
        self.state.fam_late_bound = self._fam_late_bound
        self.state.startup_canary_checked = self._startup_canary_checked
        self.state.shadow_files = [(checked, read) for checked, read in options.shadow_file or []]
        flags = ("disallow_any_expr", "disallow_any_explicit")
        self.state.strict_any = any(getattr(options, flag) for flag in flags) or any(
            section.get(flag) for section in options.per_module_options.values() for flag in flags
        )

    def _ensure_startup_check(self, fullname: str) -> None:
        """Warn once about hooked names missing from the loaded stubs.

        Runs on hook lookup during type checking, when every reachable
        module is fully loaded: the requested `fullname` itself must
        resolve first, which proves its module is in the symbol table.
        Only canary entries under that same module are judged then, so
        a module the checked code never imports stays silent instead
        of false-positive warning. (Signature and type-analyze hooks
        run during semantic analysis, when modules are still loading,
        so they do not run this check.)
        """
        if not fullname.startswith("numpy."):
            return
        try:
            module, _, _ = fullname.rpartition(".")
            candidates = _CANARY_BY_MODULE.get(module)
            if not candidates:
                return
            unchecked = [c for c in candidates if c not in self._startup_canary_checked]
            if not unchecked:
                return
            try:
                sym = self.lookup_fully_qualified(fullname)
            except Exception:
                _swallowed(None, "_startup_canary")
                return
            if sym is None or getattr(sym, "node", None) is None:
                return  # module not loaded yet; retry on a later hook
            missing: list[str] = []
            for candidate in unchecked:
                try:
                    resolved = self.lookup_fully_qualified(candidate)
                except Exception:
                    _swallowed(None, "_startup_canary")
                    continue
                self._startup_canary_checked.add(candidate)
                if resolved is None or getattr(resolved, "node", None) is None:
                    missing.append(candidate)
            if missing:
                _warn_startup(
                    "numty: warning: "
                    f"{len(missing)} hooked name(s) missing from the loaded "
                    "numpy stubs, those hooks will silently never fire "
                    f"(see issue #164): {', '.join(missing)}"
                )
        except Exception:
            _swallowed(None, "startup_check")

    def _start(self) -> None:
        """What must hold before the first types are compared, for each hook that mypy asks for early."""
        watch_checker()
        let_plain_arrays_fit(self._modules or {})

    @at_site
    def get_function_signature_hook(
        self, fullname: str
    ) -> Callable[[FunctionSigContext], FunctionLike] | None:
        # Dedicated hooks own numpy/numty calls; everything else with
        # shape TypeVars in its formals gets the call-site conflict
        # check. Overloads are skipped: the hook runs per candidate and
        # a non-matching item would false-positive.
        self._start()
        if fullname == "numpy.linalg._linalg.norm":
            return _norm_signature_hook
        if fullname == "numpy._core.einsumfunc.einsum":
            return _einsum_signature_hook
        if fullname == "numpy.lib._shape_base_impl.apply_along_axis":
            return apply_along_axis_signature_hook
        if fullname in ("numpy._core.numeric.moveaxis", "numpy._core.numeric.rollaxis"):
            return axis_move_signature_hook
        if fullname == "numpy.linalg._linalg.cross":
            return _linalg_cross_signature_hook
        if fullname == "numpy.linalg._linalg.multi_dot":
            return multi_dot_signature_hook
        if fullname in TS_SHAPE_FUNCTIONS:
            return partial(ts_shape_signature_hook, position=TS_SHAPE_FUNCTIONS[fullname])
        join = _JOIN_SIGNATURES.get(fullname)
        if join is not None:
            return partial(join_signature_hook, op=join)
        if fullname.startswith(("numpy.", "numty.")):
            return contraction_signature_hook(fullname)  # np.dot, np.inner (issue 326), else None
        if fullname == JAX_SCAN:
            return scan_signature_hook
        if fullname.startswith(("jax.", "torch.", "mlx.")):
            return container_signature_hook
        if fullname.startswith("array_api_strict."):
            return strict_module_signature
        own = self._mypys.get_function_signature_hook(fullname)
        if own is not None:
            return user_hook(partial(replace_signature_hook, hook=own))
        return user_hook(self.callsite_signature_hook)

    def callsite_signature_hook(self, ctx: FunctionSigContext) -> FunctionLike:
        if isinstance(ctx.context, CallExpr) and overloaded_with_arrays(getattr(ctx.context.callee, "node", None)):
            record_overload_start(ctx)
        try:
            sig = self._callsite_check(ctx)
        except Exception:
            _swallowed(ctx, "callsite_signature_hook")
            return ctx.default_signature
        _note_rank_mismatches(ctx, sig)
        return container_signature_hook(ctx, sig) if LIB.loaded else sig

    @at_site
    def get_method_signature_hook(
        self, fullname: str
    ) -> Callable[[MethodSigContext], FunctionLike] | None:
        # Instance/class/static methods and __call__ get the call-site
        # conflict check plus rank notes; anything else the checker
        # resolves without shape generics stays unhooked.
        self._start()
        if fullname == "numpy.ndarray.reshape":
            return _reshape_signature_hook
        # Broadcast operators: suppress mechanical [operator] duplicate
        # when our hook already reports the mismatch (issue #148). Only
        # for dunders that broadcast; clean calls keep default.
        if fullname in {
            "numpy.ndarray.__add__",
            "numpy.ndarray.__radd__",
            "numpy.ndarray.__sub__",
            "numpy.ndarray.__rsub__",
            "numpy.ndarray.__mul__",
            "numpy.ndarray.__rmul__",
            "numpy.ndarray.__truediv__",
            "numpy.ndarray.__rtruediv__",
            "numpy.ndarray.__floordiv__",
            "numpy.ndarray.__rfloordiv__",
            "numpy.ndarray.__mod__",
            "numpy.ndarray.__rmod__",
            "numpy.ndarray.__pow__",
            "numpy.ndarray.__rpow__",
            "numpy.ndarray.__xor__",
            "numpy.ndarray.__rxor__",
            "numpy.ndarray.__lshift__",
            "numpy.ndarray.__rlshift__",
            "numpy.ndarray.__rshift__",
            "numpy.ndarray.__rrshift__",
            "numpy.ndarray.__divmod__",
            "numpy.ndarray.__rdivmod__",
            "numpy.ndarray.__eq__",
            "numpy.ndarray.__ne__",
            "numpy.ndarray.__lt__",
            "numpy.ndarray.__le__",
            "numpy.ndarray.__gt__",
            "numpy.ndarray.__ge__",
            "numpy.ndarray.__and__",
            "numpy.ndarray.__rand__",
            "numpy.ndarray.__or__",
            "numpy.ndarray.__ror__",
        }:
            return _broadcast_signature_hook
        # Matmul operators: suppress the mechanical [operator] duplicate
        # when the method hook already reports the mismatch (issue #140).
        # Same widening trick as broadcast; clean calls keep default.
        if fullname in {
            "numpy.ndarray.__matmul__",
            "numpy.ndarray.__rmatmul__",
            "numpy.ndarray.__imatmul__",
        }:
            return _matmul_signature_hook
        if fullname.startswith(ARRAY_API_NAMESPACES):
            return dtype_signature
        if fullname.startswith(("jax.", "torch.", "mlx.", "numty.torch.")):
            return container_signature_hook
        if fullname.startswith(("numpy.", "numty.", "array_api_strict.")):
            return None
        # mypy names the call after the class of the callee, not after
        # the class that declares `__call__` (numba._dispatcher.Dispatcher).
        if fullname in ("numba.core.dispatcher.Dispatcher.__call__", "numba._dispatcher.Dispatcher.__call__"):
            return partial(self.dispatcher_signature_hook, fullname)
        if fullname in CONTAINER_WRITES:
            return container_write_hook
        if self._mypys.get_method_signature_hook(fullname) is not None:
            return None
        # A hook here would make every method call in the program (list,
        # dict and str ones included) walk the plugin chain and scan its
        # arguments. A method none of whose parameters is declared with an
        # ndarray can never get a note, so leave it unhooked: mypy then
        # asks the later plugins itself.
        if not self._method_may_take_array(fullname):
            return None
        return user_hook(partial(self.method_signature_hook, fullname))

    def _method_may_take_array(self, fullname: str) -> bool:
        """False when `fullname`'s declared parameters and return mention no ndarray, no list of layers and no formula.

        A cheap, conservative look at the declaration: anything it cannot
        resolve counts as possibly taking an array. The return counts
        (issue 276): `def rows(self) -> I64[E]` names a size nothing
        binds, and without the hook that size was `Never`. A formula
        (`-> Mat["N-1", K]`, or one a base class is written with) needs the
        class arguments put in, with or without an array.
        """
        class_name, _, method = fullname.rpartition(".")
        try:
            sym = self.lookup_fully_qualified(class_name)
        except Exception:
            _swallowed(None, "_method_may_take_array")
            return True
        if sym is None or not isinstance(sym.node, TypeInfo):
            return True
        member = sym.node.get(method)
        if member is None:
            return True
        node = member.node
        if isinstance(node, Decorator):
            node = node.var
        tp = get_proper_type(getattr(node, "type", None))
        if tp is None and isinstance(node, FuncDef):
            return False  # unannotated: every parameter is Any
        if isinstance(tp, CallableType):
            items = [tp]
        elif isinstance(tp, Overloaded):
            items = tp.items
        else:
            return True
        if base_has_formula(sym.node, method):
            return True
        with both_arrays_mode():  # a JAX array or a torch tensor declared with a head counts
            return any(
                _mentions_ndarray(arg) or _has_expr_var(arg) or bool(invariant_formals(arg))
                for item in items
                for arg in [*item.arg_types, item.ret_type]
            )

    def dispatcher_signature_hook(self, fullname: str, ctx: MethodSigContext) -> FunctionLike:
        """A call of a numba-jitted function, checked as a call of the function itself.

        `@njit` gives `Dispatcher[F]`, with `F` the function's own
        signature, and `Dispatcher.__call__` is declared over a ParamSpec
        taken from `F`. mypy does not solve the function's size variables
        through that, so every call of a jitted function with named
        sizes was `expected "Never"` (issue 281). The signature here is
        `F`, with the call's arguments put in the order of its
        parameters, so the call-site checks of a plain function apply.
        """
        try:
            receiver = get_proper_type(ctx.type)
            wrapped = get_proper_type(receiver.args[0]) if isinstance(receiver, Instance) and receiver.args else None
            call = ctx.context
            if not isinstance(wrapped, CallableType) or not isinstance(call, CallExpr):
                return ctx.default_signature
            formal_to_actual = map_actuals_to_formals(
                call.arg_kinds,
                call.arg_names,
                wrapped.arg_kinds,
                wrapped.arg_names,
                lambda i: expression_type(ctx.api, call.args[i]),
            )
            args = [[call.args[i] for i in actuals] for actuals in formal_to_actual]
            return self.method_signature_hook(fullname, ctx._replace(args=args, default_signature=wrapped))
        except Exception:
            _swallowed(ctx, "dispatcher_signature_hook")
            return ctx.default_signature

    def method_signature_hook(self, fullname: str, ctx: MethodSigContext) -> FunctionLike:
        # This hook covers every method, so first run whatever a later
        # plugin (mypy's default one included) would have hooked here.
        sig: Type = ctx.default_signature
        hook = self._later_plugin_hook(ctx, "get_method_signature_hook", fullname)
        if hook is not None:
            sig = hook(ctx)
        try:
            sig = library_signature(sig, ctx)
        except Exception:
            _swallowed(ctx, "library_signature")
        # Dataclass __init__ (issue #29): string-spec words bound late
        # (see _fam_bind_words) are missing from the method's variables,
        # so `A1(grid=int-dims)` rigid-fails instead of inferring the
        # implicit dims like a generic function does. Add exactly those
        # back, same as the function call-site hook does. The registry
        # behind _fam_late_bound is empty on warm cache hits (issue #42),
        # so the marker/declared checks there keep this working
        # incrementally; a tvar owned by the method's own class is never
        # added (it stays class-bound).
        try:
            if isinstance(sig, CallableType):
                # Substitute receiver class type args into expr dims (e.g. "I+2" -> 5)
                # before collecting late-bound variables (#560).
                class_fullname, _, method = fullname.rpartition(".")
                sig, fixed = _subst_method_sig(ctx, sig, method)
                sig = with_open_fields(sig)
                have = {v.fullname for v in sig.variables} | fixed
                # Issue #220: a method of a generic class takes an ndarray
                # with a method dim K and returns G[P, K]. When the receiver
                # uses a TypeVar from another scope (G[Q, H]), member access
                # already expanded the signature to mention caller Q. Adding
                # Q to variables makes it call-bound with no inference source
                # -> Never. Only late-bound/FAM vars need adding; receiver
                # tvars stay free.
                try:
                    # `M` of a `Steps["M+1"]` is the caller's too.
                    receiver_names = {
                        name for tvar in _iter_tvarlikes(ctx.type) for name in (tvar.fullname, *_form_names(tvar))
                    }
                except Exception:
                    _swallowed(ctx, "method_signature_hook")
                    receiver_names = set()
                have |= receiver_names
                missing: list[TypeVarLikeType] = []
                outer = outer_sizes(sig, ctx)
                for formal in list(sig.arg_types) + [sig.ret_type]:
                    for tvar in _iter_tvarlikes(formal):
                        if tvar.fullname in have or tvar.fullname in outer:
                            continue
                        if tvar.fullname in self._fam_late_bound or tvar.fullname.startswith(
                            _LATE_PREFIXES
                        ):
                            have.add(tvar.fullname)
                            missing.append(tvar)
                        elif self._resolves_to_tvar(
                            tvar.fullname
                        ) and not self._is_class_tvar(class_fullname, tvar.fullname):
                            have.add(tvar.fullname)
                            missing.append(tvar)
                if missing:
                    sig = sig.copy_modified(
                        variables=tuple(sig.variables) + tuple(missing)
                    )
        except Exception:
            _swallowed(ctx, "method_signature_hook")
            pass
        # Call-site shape conflicts (issue #53): the same shared-TypeVar
        # check free functions get. Skipped for overloads (per-candidate
        # hooks would false-positive) and guarded separately so a failure
        # here can never lose the repaired signature above.
        overloaded = isinstance(ctx.context, CallExpr) and isinstance(
            ctx.context.callee.node if hasattr(ctx.context.callee, "node") else None,
            OverloadedFuncDef,
        )
        # An overloaded method reached through its receiver: no reports
        # either, its signature is still put in the caller's terms. mypy
        # tries an operator from both sides, so it has no reports either.
        quiet = overloaded or _overloaded_method(ctx, fullname) or fullname.rpartition(".")[2] in _OPERATOR_DUNDERS
        if quiet:
            record_overload_start(ctx)
        try:
            if isinstance(sig, CallableType) and not quiet:
                # A union actual is checked per member (issue 331).
                for overrides in _union_actual_variants(sig, ctx):
                    _emit_call_site_conflicts(ctx, _conflict_pairs(sig, ctx, overrides))
                    _report_call_site_names(sig, ctx, overrides)
        except Exception:
            _swallowed(ctx, "method_signature_hook")
            pass
        if isinstance(sig, CallableType) and LIB.loaded:
            sig = container_signature_hook(ctx, sig)
        if isinstance(sig, CallableType) and not overloaded:
            if not quiet:
                _report_call_site_names(sig, ctx)
            sig = open_left_out_sizes(widen_protocol_formals(
                _return_sig_for_dynamic(_relax_dynamic_formals(_callsite_formula_return(sig, ctx), ctx), ctx), ctx
            ), ctx)
        _note_rank_mismatches(ctx, sig)
        return sig

    def _later_plugin_hook(
        self, ctx: MethodSigContext, getter: str, fullname: str
    ) -> Callable[[MethodSigContext], FunctionLike] | None:
        """The hook the plugins after this one return for `fullname`.

        mypy asks plugins in order and takes the first hook, so a
        catch-all hook here would hide theirs. Reaches through the
        checker's ChainedPlugin (`_plugins`; pinned with mypy).
        """
        chain = getattr(getattr(ctx.api, "plugin", None), "_plugins", None)
        if not isinstance(chain, list) or self not in chain:
            return None
        for plugin in chain[chain.index(self) + 1 :]:
            hook = getattr(plugin, getter)(fullname)
            if hook is not None:
                return hook
        return None

    def _resolves_to_tvar(self, fullname: str) -> bool:
        """Whether `fullname` names a declared type variable."""
        try:
            sym = self.lookup_fully_qualified(fullname)
        except Exception:
            _swallowed(None, "_resolves_to_tvar")
            return False
        return sym is not None and isinstance(sym.node, TypeVarLikeExpr)

    def _is_class_tvar(self, class_fullname: str, fullname: str) -> bool:
        """Whether `fullname` is one of the class's own type variables."""
        try:
            sym = self.lookup_fully_qualified(class_fullname)
        except Exception:
            _swallowed(None, "_is_class_tvar")
            return False
        if sym is None or not isinstance(sym.node, TypeInfo):
            return False
        try:
            return any(v.fullname == fullname for v in sym.node.defn.type_vars)
        except Exception:
            _swallowed(None, "_is_class_tvar")
            return False

    def _callsite_check(self, ctx: FunctionSigContext) -> FunctionLike:
        sig = library_signature(ctx.default_signature, ctx)
        if not isinstance(sig, CallableType) or holds_numpy_function(ctx, _NUMPY_FUNCTION_HOOKS):
            return sig
        sig = without_shadowed(with_open_fields(sig), ctx)
        if isinstance(ctx.context, CallExpr) and isinstance(
            ctx.context.callee.node if hasattr(ctx.context.callee, "node") else None,
            OverloadedFuncDef,
        ):
            # The hook runs per overload candidate; a non-matching
            # item would false-positive, so overloaded callees stay out
            # of the reports. A formula in an item's return is still put
            # in the caller's terms (issue 324: `coef: F64["C F+1"]` ->
            # `F64[C, F]` given (K, G+1) is (K, G), not (K, Never)); it
            # rewrites that item's return only, never its formals' match.
            return _callsite_formula_return(sig, ctx)
        # String-spec words bound late (see _fam_bind_words) are missing
        # from the function's variables, so core checking would reject
        # concrete actuals against the free typevars. Add exactly those
        # back: the call then checks and infers like a written generic.
        # Names already generic (mixed bare + string) are left alone, so
        # no fullname ever appears twice. The registry behind
        # _fam_late_bound is empty on warm cache hits (issue #42), so the
        # marker/declared checks there keep this working incrementally.
        # Declared words are only added for real function callees: a
        # Callable-typed value keeps its free tvars rigid (issue #35).
        callee_node = None
        if isinstance(ctx.context, CallExpr):
            callee_node = getattr(ctx.context.callee, "node", None)
        is_func = isinstance(callee_node, (FuncDef, Decorator))
        if isinstance(callee_node, Decorator) and callee_node.func.type is not None:
            sig = keep_returned_sizes(sig, callee_node.func.type)
        have = {v.fullname for v in sig.variables}
        missing: list[TypeVarLikeType] = []
        value = isinstance(callee_node, Var) and sig.definition is None and not sig.variables
        outer = outer_sizes(sig, ctx, value)
        for formal in list(sig.arg_types) + [sig.ret_type]:
            for tvar in _iter_tvarlikes(formal):
                if tvar.fullname in have or tvar.fullname in outer:
                    continue
                if tvar.fullname in self._fam_late_bound or tvar.fullname.startswith(
                    _LATE_PREFIXES
                ):
                    have.add(tvar.fullname)
                    missing.append(tvar)
                elif is_func and self._resolves_to_tvar(tvar.fullname):
                    have.add(tvar.fullname)
                    missing.append(tvar)
        if missing:
            sig = sig.copy_modified(
                variables=tuple(sig.variables) + tuple(missing)
            )
        # A failure here must never lose the repaired signature above,
        # so it is guarded separately (the outer hook would otherwise
        # fall back to the default, unrepaired signature).
        try:
            # A union actual is checked per member (issue 331).
            for overrides in _union_actual_variants(sig, ctx):
                _emit_call_site_conflicts(ctx, _conflict_pairs(sig, ctx, overrides))
                _report_call_site_names(sig, ctx, overrides)
            _report_index_call_site(sig, ctx)
        except Exception:
            _swallowed(ctx, "_callsite_check")
            pass
        _report_call_site_names(sig, ctx)
        return open_left_out_sizes(widen_protocol_formals(
            _return_sig_for_dynamic(_relax_dynamic_formals(_callsite_formula_return(sig, ctx), ctx), ctx), ctx
        ), ctx)

    # Familiar-style heads (_FAM_HEAD_DTYPES, defined in numty/__init__.py): the
    # dtype rides the head name, dims ride flat args. Hooked here because
    # mypy resolves `Head[...]` through Annotated-free generic application,
    # so the raw args (quoted names included) still reach us.
    def get_type_analyze_hook(
        self, fullname: str
    ) -> Callable[[AnalyzeTypeContext], Type] | None:
        """The hook of an annotation, which also starts the notes of `_adapter_notes`.

        A module checked again from the cache may name its shapes only
        through an alias of another module, so an alias starts them too:
        it is analyzed as mypy would, once, with this hook out of the way.
        """
        hook = self._type_hook(fullname)
        if hook is not None:

            def watched(ctx: AnalyzeTypeContext) -> Type:
                watch_analyzer(ctx)
                let_plain_arrays_fit(self._modules or {})
                return hook(ctx)

            return watched
        if fullname in self._alias_guard or not self._starts_notes(fullname):
            return None

        def alias_hook(ctx: AnalyzeTypeContext) -> Type:
            watch_analyzer(ctx)
            let_plain_arrays_fit(self._modules or {})
            self._alias_guard.add(fullname)
            try:
                return ctx.api.analyze_type(ctx.type)
            finally:
                self._alias_guard.discard(fullname)

        return alias_hook

    def _starts_notes(self, fullname: str) -> bool:
        """Whether a name with no hook of its own may be an array type, and the notes have not started."""
        if is_watching() or fullname.startswith(("builtins.", "typing.", "typing_extensions.", "mypy.")):
            return False
        if fullname == "numpy.ndarray":
            return True
        sym = self.lookup_fully_qualified(fullname)
        return sym is not None and isinstance(sym.node, TypeAlias)

    def _type_hook(self, fullname: str) -> Callable[[AnalyzeTypeContext], Type] | None:
        # Issue #286: Index[P, N] spells positions on P, N of them. Flat
        # args like the other heads (a nested Index[P][N] cannot round-trip
        # through analyze hooks), so it dispatches before the dtype map.
        if fullname == "numty.Index":

            def index_hook(ctx: AnalyzeTypeContext) -> Type:
                return self._index_head(ctx)

            return index_hook
        dtype_fullname = _FAM_HEAD_DTYPES.get(fullname)
        if dtype_fullname is not None:

            def hook(ctx: AnalyzeTypeContext) -> Type:
                return self._fam_head(ctx, dtype_fullname)

            return hook
        if fullname in JAX_ARRAY_NAMES:
            return array_annotation_hook
        if fullname in TORCH_TENSOR_NAMES:
            return torch_annotation_hook
        if fullname in TORCH_PARAMETER_NAMES:
            return parameter_annotation_hook
        if fullname in MLX_ARRAY_NAMES:
            return mlx_annotation_hook
        for heads, arr, mode in (
            (JAX_HEAD_DTYPES, "numty.jax.Arr", jax_mode), (TORCH_HEAD_DTYPES, "numty.torch.Arr", torch_mode),
            (MLX_HEAD_DTYPES, "numty.mlx.Arr", mlx_mode),
            (ARRAY_API_HEAD_DTYPES, "numty.array_api.Arr", strict_mode),
        ):
            # The heads of numty.jax and numty.torch: the same spelling, and
            # the type is the library's (see _fam_build).
            dtype = heads.get(fullname)
            if dtype is not None or fullname == arr:

                def library_head_hook(
                    ctx: AnalyzeTypeContext, dtype: str | None = dtype, mode: Callable[[], Any] = mode
                ) -> Type:
                    with mode():
                        made = self._arr_head(ctx) if dtype is None else self._fam_head(ctx, dtype)
                        return strict_head(ctx, made) if LIB.strict and dtype is None else made

                return library_head_hook
        if fullname == "numty.Arr":
            # The generic head (issue #278): the dtype rides the first
            # arg, the dims ride the rest flat.

            def arr_hook(ctx: AnalyzeTypeContext) -> Type:
                return self._arr_head(ctx)

            return arr_hook
        # Issue #38: a bare shape-carrying generic (e.g. list[Box] where
        # Box has F64[...] fields) silently means Any shapes downstream.
        # Flag the bare use so it can be parameterized instead.
        if fullname.startswith(
            (
                "builtins.",
                "typing.",
                "collections.",
                "abc.",
                "numpy.",
                "numty.",
                "mypy.",
                "typing_extensions.",
            )
        ):
            return None
        try:
            sym = self.lookup_fully_qualified(fullname)
        except Exception:
            _swallowed(None, "get_type_analyze_hook")
            return None
        node = sym.node if sym is not None else None
        if isinstance(node, TypeAlias) and node.alias_tvars and _has_expr_var(node.target):
            return None if fullname in self._alias_guard else self._formula_alias_hook(fullname)
        if not isinstance(node, TypeInfo):
            return None
        info = node
        if not info.type_vars:
            return None
        if fullname in self._bare_tuple_guard:
            self._bare_tuple_guard.discard(fullname)  # an argument of the class has the hook again
            return None
        typed_dict = info.typeddict_type is not None
        if not typed_dict and not _info_mentions_array(info):
            # A class whose fields are not analyzed yet (a base class
            # list, `class AR(Model[N, "N-1"])`) still takes a formula
            # as a type argument (issue 358); anything else is mypy's.

            def formula_args_hook(ctx: AnalyzeTypeContext) -> Type:
                return self._analyzed_class(ctx, fullname)

            return formula_args_hook

        def implicit_any(ctx: AnalyzeTypeContext) -> bool:
            """Whether the class is written alone, with a type variable that has no default."""
            if ctx.type.args or ctx.type.empty_tuple_index:
                return False
            return not all(tv.has_default() for tv in info.defn.type_vars)

        # Issues #219/#221: a generic NamedTuple (e.g. Block[int]) must keep
        # mypy's default TupleType handling, which carries per-field types for
        # _replace self-checks and tuple unpacking. Rebuilding via named_type
        # loses the TupleType and makes _replace reject and unpacking union
        # all fields. So the type is mypy's own: the hook reports the bare
        # use (issue 279: a bare `Box` parameter turned the checks of its
        # function off without a word) and analyzes the name again with
        # itself out of the way.
        if (
            getattr(info, "is_named_tuple", False)
            or getattr(info, "tuple_type", None) is not None
            or typed_dict
        ):

            def bare_tuple_hook(ctx: AnalyzeTypeContext) -> Type:
                if implicit_any(ctx) and not typed_dict:
                    short = fullname.rsplit(".", 1)[-1]
                    ctx.api.fail(
                        f"{short} used bare (implicit Any); parameterize as "
                        f"{short}[...] so shapes check instead of silently going Any",
                        ctx.context,
                        code=NUMTY_ANNOTATION,
                    )
                analyzed = self._analyzed_class(ctx, fullname)
                try:
                    return fields_with_args(analyzed)
                except Exception:
                    _swallowed(ctx, "bare_tuple_hook")
                    return analyzed

            return bare_tuple_hook

        def bare_hook(ctx: AnalyzeTypeContext) -> Type:
            if not implicit_any(ctx):
                return self._analyzed_class(ctx, fullname)
            short = fullname.rsplit(".", 1)[-1]
            try:
                ctx.api.fail(
                    f"{short} used bare (implicit Any); parameterize as "
                    f"{short}[...] so shapes check instead of silently going Any",
                    ctx.context,
                    code=NUMTY_ANNOTATION,
                )
            except Exception:
                _swallowed(ctx, "bare_hook")
                pass
            return AnyType(TypeOfAny.from_error)

        return bare_hook

    def _formula_alias_hook(self, fullname: str) -> Callable[[AnalyzeTypeContext], Type]:
        def hook(ctx: AnalyzeTypeContext) -> Type:
            self._alias_guard.add(fullname)
            try:
                return alias_with_args(ctx.api.analyze_type(ctx.type))
            finally:
                self._alias_guard.discard(fullname)

        return hook

    def _analyzed_class(self, ctx: AnalyzeTypeContext, fullname: str) -> Type:
        """`Model[N, "N-1"]` as mypy analyzes it, with the sizes of its formula strings put in.

        The whole type is mypy's to read: it knows a `*Ts`, a default, a
        ParamSpec and the number of arguments.
        """
        args = [_class_type_arg(ctx, fullname, arg, self._fam_late_bound) for arg in ctx.type.args]
        self._bare_tuple_guard.add(fullname)
        try:
            return ctx.api.analyze_type(ctx.type.copy_modified(args=args))
        finally:
            self._bare_tuple_guard.discard(fullname)

    # Phase 3 (#197) delegators: _fam_* bodies live in _heads.py as
    # module functions taking late_bound explicitly (same object as
    # self._fam_late_bound, mutated in place).
    def _fam_head(self, ctx: AnalyzeTypeContext, dtype_fullname: str) -> Type:
        return _fam_head(ctx, dtype_fullname, self._fam_late_bound)

    def _arr_head(self, ctx: AnalyzeTypeContext) -> Type:
        return _arr_head(ctx, self._fam_late_bound)

    def _index_head(self, ctx: AnalyzeTypeContext) -> Type:
        return _index_head(ctx, self._fam_late_bound)

    def _fam_arg(
        self, ctx: AnalyzeTypeContext, head: str, arg: Type
    ) -> int | Type | list[int | Type]:
        return _fam_arg(ctx, head, arg, self._fam_late_bound)

    def _fam_string(
        self, ctx: AnalyzeTypeContext, head: str, text: str, node: RawExpressionType | UnboundType
    ) -> list[int | Type]:
        return _fam_string(ctx, head, text, node, self._fam_late_bound)

    def _fam_expr(
        self, ctx: AnalyzeTypeContext, head: str, word: str, node: RawExpressionType | UnboundType
    ) -> int | Type:
        return _fam_expr(ctx, head, word, node, self._fam_late_bound)

    def _fam_bind_words(
        self, ctx: AnalyzeTypeContext, words: list[str], node: RawExpressionType | UnboundType
    ) -> dict[str, TypeVarLikeType]:
        return _fam_bind_words(ctx, words, node, self._fam_late_bound)

    def _fam_ensure_implicit(
        self,
        ctx: AnalyzeTypeContext,
        analyzer: TypeAnalyser,
        scope: TypeVarLikeScope,
        word: str,
        node: RawExpressionType | UnboundType,
    ) -> TypeVarLikeType:
        return _fam_ensure_implicit(ctx, analyzer, scope, word, node, self._fam_late_bound)

    def _fam_bare(self, ctx: AnalyzeTypeContext, head: str, arg: UnboundType) -> int | Type:
        return _fam_bare(ctx, head, arg, self._fam_late_bound)

    def _fam_applied(
        self, ctx: AnalyzeTypeContext, head: str, arg: UnboundType
    ) -> int | Type | list[int | Type]:
        return _fam_applied(ctx, head, arg, self._fam_late_bound)

    def report_config_data(self, ctx: ReportConfigContext) -> dict[str, bool]:
        """Settings that change the plugin's output, for mypy's cache key.

        NUMTY_STRICT=1 adds [numty-unsolved] reports, so a module checked
        without it must be checked again with it (issue 334); a cached
        run would otherwise report success. `ids_by_key` drops a cache
        with sizes numbered by mypy's counter (`_unknowns._id_of_key`).
        """
        return {"numty_strict": _numty_strict(), "jax_x64": jax_x64(), "ids_by_key": True}

    def get_additional_deps(self, file: MypyFile) -> list[tuple[int, str, int]]:
        """`numty.jax` for a file that imports JAX, `numty.torch` for one that imports torch, and so on.

        The plugin gives `jax.numpy` calls the type `numty.jax.Array`,
        which must be in the build for a file that never names it.
        """
        if file.fullname.partition(".")[0] in LIBRARY_PACKAGES:
            # A library's own modules need nothing of numty's, and a
            # dependency from them would tie it and numty into one cycle.
            return []
        libraries = (
            (_imports_jax, JAX_MODULE), (imports_torch, TORCH_MODULE), (imports_mlx, MLX_MODULE),
            (imports_array_api, ARRAY_API_MODULE),
        )
        return [
            (PRI_MED, module, -1) for names, module in libraries if any(names(node) for node in file.imports)
        ]

    @at_site
    @open_attributes
    def get_function_hook(self, fullname: str) -> Callable[[FunctionContext], Type] | None:
        if fullname.startswith("jax."):
            return self._jax.function(fullname)
        if fullname.startswith("torch."):
            return self._torch.function(fullname)
        if fullname.startswith("mlx."):
            return self._mlx.function(fullname)
        if fullname.startswith("array_api_strict."):
            return strict_module_hook(fullname, self._array_api)
        if fullname == "functools.partial":
            return partial_hook
        if not fullname.startswith("builtins.") and self._mypys.get_function_hook(fullname) is not None:
            return None
        hook = self._solved_function_hook(fullname)
        if fullname.startswith("numpy."):
            return numpy_hook(hook)
        if fullname == "builtins.map":
            return self._given_a_function(fullname, None)
        if fullname.startswith("builtins."):
            return builtin_hook(hook, fullname[len("builtins."):])
        if is_array_namespace(fullname):
            return array_namespace_hook
        hook = decorator_hook if self._returns_its_parameters(fullname) else self._given_a_function(fullname, hook)
        hook = user_hook(hook)
        if self._holds_a_library_value(fullname):
            hook = partial(library_value_hook, hook=hook)
        return wrap_infer_export(self, fullname, hook, method=False)

    def _declared(self, fullname: str) -> SymbolNode | None:
        """What declares the function `fullname`, or the method of a class, one it has from a base included."""
        owner, _, name = fullname.rpartition(".")
        if not owner:
            return None  # a local name
        try:
            sym = self.lookup_fully_qualified(owner)
            info = sym.node if sym is not None else None
            found = info.get(name) if isinstance(info, TypeInfo) else self.lookup_fully_qualified(fullname)
        except Exception:
            _swallowed(None, "_declared")
            return None
        return found.node if found is not None else None

    def _holds_a_library_value(self, fullname: str) -> bool:
        """Whether a name that is called is a variable, or a method that its class has from a library."""
        if "." not in fullname:
            return True
        node = self._declared(fullname)
        return isinstance(node, Var) or getattr(node, "fullname", "").partition(".")[0] in LIBRARY_PACKAGES

    def _returns_its_parameters(self, fullname: str) -> bool:
        """Whether a function returns one with the parameters of its argument (`-> Callable[P, T]`)."""
        node = self._declared(fullname)
        made = get_proper_type(node.type) if isinstance(node, FuncDef) else None
        ret = get_proper_type(made.ret_type) if isinstance(made, CallableType) else None
        return isinstance(ret, CallableType) and ret.param_spec() is not None

    def _given_a_function(self, fullname: str, hook: Callable[..., Type] | None) -> Callable[..., Type] | None:
        """`hook`, for a call that may be given a function (`map`, `submit`), which has no hook of its own there.

        No size of the result is left `Never`, and a plain `torch.Tensor`
        that `torch.tanh` returns is numty's class.
        """
        if "." in fullname and not takes_a_function(self._declared(fullname)):
            return hook
        return partial(library_value_hook, hook=partial(solved_sizes_hook, hook=hook))

    def _numpy_fullname(self, name: str) -> str | None:
        """The name mypy reports for a public numpy name: `numpy._core.fromnumeric.sum` for `numpy.sum`."""
        try:
            sym = self.lookup_fully_qualified(name)
        except Exception:
            _swallowed(None, "_numpy_fullname")
            return None
        node = sym.node if sym is not None else None
        fullname = getattr(node, "fullname", None)
        return fullname if isinstance(fullname, str) and fullname else None

    @cached_property
    def _solvers(self) -> dict[str, Any]:
        """The lookups a library's router takes: the hooks below, by NumPy's names."""
        def ufunc_hook(short: str) -> Callable[..., Type] | None:
            solve = displays_as_arrays_hook(partial(ufunc_named_hook, name=short), reports=True)
            return _guard_mixed("numpy." + short, solve)

        def function_hook(canonical: str) -> Callable[..., Type] | None:
            return self._solved_function_hook(canonical) if canonical in _NUMPY_FUNCTION_HOOKS else None

        return dict(
            numpy_fullname=self._numpy_fullname,
            function_hook=function_hook,
            method_hook=self._solved_method_hook,
            attribute_hook=self._solved_attribute_hook,
            ufunc_hook=ufunc_hook,
        )

    @cached_property
    def _jax(self) -> JaxRouter:
        """The JAX names, routed to the hooks below (_jax)."""
        return JaxRouter(**self._solvers)

    @cached_property
    def _mlx(self) -> MlxLayerRouter:
        """The MLX names, routed to the hooks below (_mlx, _mlx_layers)."""
        return MlxLayerRouter(**self._solvers)

    @cached_property
    def _array_api(self) -> ArrayApiRouter:
        """The names of the Array API standard, routed to the hooks below (_array_api)."""
        return ArrayApiRouter(**self._solvers)

    @cached_property
    def _torch(self) -> TorchLayerRouter:
        """The torch names, routed to the hooks below (_torch, _torch_layers)."""
        return TorchLayerRouter(**self._solvers, lookup=self.lookup_fully_qualified)

    def _solved_function_hook(self, fullname: str) -> Callable[[FunctionContext], Type] | None:
        if fullname in CONTAINER_READS:
            return container_read_hook
        self._ensure_startup_check(fullname)
        hook = masked_function_hook(fullname, self._function_hook(fullname))
        if hook is not None and fullname in _DISPLAY_FUNCTIONS:
            hook = displays_as_arrays_hook(hook, reports=_DISPLAY_FUNCTIONS[fullname])
        if hook is not None and fullname.startswith("numpy."):
            hook = partial(paired_members_hook, hook=hook)
        hook = _guard_mixed(fullname, hook) or held_call_hook(fullname, _NUMPY_FUNCTION_HOOKS)
        return self._failed_overload_hook(fullname, hook)

    @at_site
    @open_attributes
    def get_attribute_hook(
        self, fullname: str
    ) -> Callable[[AttributeContext], Type] | None:
        self._start()
        if fullname.startswith("jax."):
            return self._jax.attribute(fullname)
        if fullname.startswith(("torch.", TORCH_CARRIER_PREFIX)):
            return self._torch.attribute(fullname)
        if fullname.startswith(("mlx.", MLX_CARRIER_PREFIX)):
            return self._mlx.attribute(fullname)
        if fullname.startswith(ARRAY_API_PREFIXES):
            return self._array_api.attribute(fullname)
        if self._mypys.get_attribute_hook(fullname) is not None:
            return None  # the `name` and `value` of an enum's member
        hook = self._solved_attribute_hook(fullname)
        return numpy_hook(hook) if fullname.startswith("numpy.") else field_hook(user_hook(hook))

    def _solved_attribute_hook(
        self, fullname: str
    ) -> Callable[[AttributeContext], Type] | None:
        self._ensure_startup_check(fullname)
        hook = masked_attribute_hook(fullname, self._attribute_hook(fullname))
        return _guard_mixed(
            fullname, hook, strict_reports=getattr(hook, "func", None) is not substituted_attribute_hook
        )

    @at_site
    @open_attributes
    def get_method_hook(self, fullname: str) -> Callable[[MethodContext], Type] | None:
        if fullname.startswith(("jax.", JAX_CARRIER_METHOD)) or fullname == JAX_AT_DIVIDE:
            return self._jax.method(fullname)
        if fullname.startswith(("torch.", TORCH_CARRIER_PREFIX)):
            return self._torch.method(fullname)
        if fullname.startswith(("mlx.", MLX_CARRIER_PREFIX)):
            return self._mlx.method(fullname)
        if fullname.startswith(ARRAY_API_PREFIXES):
            return self._array_api.method(fullname)
        if fullname == "functools.partial.__call__":
            return partial_call_hook
        if fullname.endswith(".__call__"):
            called = self._torch.module_call(fullname)  # `layer(x)` of the user's own torch.nn.Module
            if called is not None:
                return called
        hook = self._solved_method_hook(fullname)
        if fullname.startswith("numpy."):
            return numpy_hook(hook)
        hook = user_hook(self._given_a_function(fullname, hook))
        if self._holds_a_library_value(fullname):
            hook = partial(library_value_hook, hook=hook)
        return wrap_infer_export(self, fullname, hook, method=True)

    def _solved_method_hook(self, fullname: str) -> Callable[[MethodContext], Type] | None:
        if fullname in CONTAINER_READS:
            return container_read_hook  # not through _guard_mixed: the item is the array that was put in
        self._ensure_startup_check(fullname)
        hook = masked_method_hook(fullname, self._method_hook(fullname), self._method_hook)
        short = fullname[len("numpy.ndarray."):] if fullname.startswith("numpy.ndarray.") else ""
        hook = value_checked_method(short, hook)
        if hook is not None and (short in _UNION_PAIR_METHODS or fullname in _UFUNC_CALLS):
            hook = displays_as_arrays_hook(hook, reports=not short)
        elif hook is not None and short in _DISPLAY_METHODS:
            hook = displays_as_arrays_hook(hook, reports=_DISPLAY_METHODS[short])
        if hook is not None and short in _UNION_PAIR_METHODS:
            # Issue #265: one error for an operator on a union of arrays.
            hook = partial(_union_pair_hook, hook=hook, name=short)
        elif hook is not None and fullname.startswith("numpy."):
            hook = partial(paired_members_hook, hook=hook)
        return self._failed_overload_hook(fullname, _guard_mixed(fullname, hook), method=True)

    def _failed_overload_hook(
        self, fullname: str, hook: Callable[..., Type] | None, *, method: bool = False
    ) -> Callable[..., Type] | None:
        """`hook`, made Any for a call that matches no overload item (issue 416).

        Only for overloaded definitions outside numpy and numty with an
        ndarray in an item; see failed_overload_hook.
        """
        if fullname.startswith(("numpy.", "numty.", "builtins.")):
            return hook
        try:
            if method:
                owner, _, name = fullname.rpartition(".")
                sym = self.lookup_fully_qualified(owner)
                info = sym.node if sym is not None else None
                node = info.get_method(name) if isinstance(info, TypeInfo) else None
            else:
                sym = self.lookup_fully_qualified(fullname)
                node = sym.node if sym is not None else None
        except Exception:
            _swallowed(None, "_failed_overload_hook")
            return hook
        if not isinstance(node, OverloadedFuncDef) or not overloaded_with_arrays(node):
            return hook
        return partial(failed_overload_hook, node=node, hook=hook)

    def _function_hook(self, fullname: str) -> Callable[..., Type] | None:
        if fullname == "builtins.len":
            return len_function_hook
        if fullname in ("builtins.list", "builtins.iter", "builtins.enumerate", "builtins.zip"):
            return rows_function_hook
        if fullname == "builtins.divmod":
            return divmod_function_hook
        if fullname in ("builtins.max", "builtins.min"):
            return minmax_function_hook
        if fullname in FOLDS:
            return partial(folded_sizes_hook, fullname=fullname)
        reflected = _reflected_name(fullname)
        if reflected is not None:
            # Issues #252, #255, #256: a reflected operator on a union of arrays.
            return partial(
                _union_reflected_hook,
                name=reflected,
                solve=self._method_hook(f"numpy.ndarray.{reflected}"),
            )
        # Raw np.matmul solves through the ufunc __call__ hook; the
        # numty.matmul wrapper below stays as a convenience alias.
        if fullname == "numty.matmul":
            return matmul_hook
        if fullname == "numty.reveal_guard":
            return reveal_guard_hook
        # Exact canonical names only (see _numpy_function_hooks): a name
        # tail would also catch np.ma / np.emath / numpy.matlib twins.
        hook = _NUMPY_FUNCTION_HOOKS.get(fullname)
        if hook is not None:
            return hook
        short = fullname.rsplit(".", 1)[-1]
        if fullname.startswith("numpy.random._generator.Generator.") and short in RNG_METHODS:
            return partial(rng_method_hook, op=short)
        return None

    def _attribute_hook(
        self, fullname: str
    ) -> Callable[[AttributeContext], Type] | None:
        if fullname == "numpy.ndarray.shape":
            return shape_attribute_hook
        if fullname == "numpy.ndarray.size":
            return size_attribute_hook
        if fullname == "numpy.ndarray.ndim":
            return ndim_attribute_hook
        # T lives on the shared _ArrayOrScalarCommon base in the stubs.
        if fullname == "numpy._ArrayOrScalarCommon.T":
            return t_attribute_hook
        if fullname in {
            "numpy.ndarray.mT",
            "numpy._ArrayOrScalarCommon.mT",
        }:
            return mt_attribute_hook
        return partial(substituted_attribute_hook, fullname=fullname)

    def _method_hook(self, fullname: str) -> Callable[[MethodContext], Type] | None:
        if fullname == POLARS_SERIES_TO_NUMPY:
            return partial(frame_to_numpy_hook, rank=1)
        if fullname == POLARS_FRAME_TO_NUMPY:
            return partial(frame_to_numpy_hook, rank=2)
        reflected = _reflected_name(fullname)
        if reflected is not None:
            # Issues #252, #255, #256: a reflected operator on a union of arrays.
            return partial(
                _union_reflected_hook,
                name=reflected,
                solve=self._method_hook(f"numpy.ndarray.{reflected}"),
            )
        if fullname == "numpy.ndarray.__matmul__":
            return matmul_method_hook
        if fullname == "numpy.ndarray.__rmatmul__":
            return rmatmul_method_hook
        if fullname == "numpy.ndarray.__imatmul__":
            return imatmul_method_hook
        if fullname in {
            "numpy.ndarray.__add__",
            "numpy.ndarray.__radd__",
        }:
            return partial(broadcast_method_hook, op="add")
        if fullname in {
            "numpy.ndarray.__mul__",
            "numpy.ndarray.__rmul__",
            "numpy.ndarray.__xor__",
            "numpy.ndarray.__rxor__",
            "numpy.ndarray.__lshift__",
            "numpy.ndarray.__rlshift__",
            "numpy.ndarray.__rshift__",
            "numpy.ndarray.__rrshift__",
        }:
            return broadcast_method_hook
        if fullname == "numpy.ndarray.__sub__":
            return subtract_method_hook
        if fullname == "numpy.ndarray.__rsub__":
            return partial(subtract_method_hook, reflected=True)
        if fullname in {
            "numpy.ndarray.__pow__",
            "numpy.ndarray.__rpow__",
            "numpy.ndarray.__floordiv__",
            "numpy.ndarray.__rfloordiv__",
            "numpy.ndarray.__mod__",
            "numpy.ndarray.__rmod__",
        }:
            return floordiv_mod_pow_method_hook
        if fullname in {
            "numpy.ndarray.__divmod__",
            "numpy.ndarray.__rdivmod__",
        }:
            return divmod_method_hook
        if fullname in {
            "numpy.ndarray.__iadd__",
            "numpy.ndarray.__isub__",
            "numpy.ndarray.__imul__",
            "numpy.ndarray.__itruediv__",
            "numpy.ndarray.__ifloordiv__",
            "numpy.ndarray.__imod__",
            "numpy.ndarray.__ipow__",
            "numpy.ndarray.__iand__",
            "numpy.ndarray.__ior__",
            "numpy.ndarray.__ixor__",
            "numpy.ndarray.__ilshift__",
            "numpy.ndarray.__irshift__",
        }:
            return inplace_method_hook
        if fullname == "numpy.ndarray.clip":
            return clip_method_hook
        if fullname == "numpy.ndarray.round":
            return round_method_hook
        # Bare ufunc objects (np.sqrt, np.add, ...) are stub variables, not
        # functions, so get_function_hook never sees them. Their generic
        # type carries the ufunc name as a Literal, which this hook reads.
        if fullname in _UFUNC_CALLS:
            return ufunc_call_hook
        if fullname in {
            "numpy.ndarray.__truediv__",
            "numpy.ndarray.__rtruediv__",
        }:
            return truediv_method_hook
        if fullname in {
            "numpy.ndarray.__invert__",
            "numpy.ndarray.__neg__",
            "numpy.ndarray.__pos__",
        }:
            return identity_method_hook
        if fullname == "numpy.ndarray.astype":
            return astype_method_hook
        if fullname == "numpy.ndarray.reshape":
            return reshape_method_hook
        if fullname == "numpy.ndarray.transpose":
            return transpose_method_hook
        if fullname == "numpy.ndarray.squeeze":
            return squeeze_method_hook
        if fullname == "numpy.ndarray.__iter__":
            return iter_method_hook
        if fullname == "numpy.ndarray.__getitem__":
            return getitem_method_hook
        if fullname == "numpy.ndarray.__setitem__":
            return setitem_method_hook
        if fullname == "numpy.polynomial._polytypes._FuncVal.__call__":
            return series_val_method_hook
        if fullname == "numpy.lib._index_tricks_impl.RClass.__getitem__":
            return r_getitem_hook
        if fullname == "numpy.lib._index_tricks_impl.CClass.__getitem__":
            return c_getitem_hook
        if fullname in ("numpy.lib._index_tricks_impl.MGridClass.__getitem__",
                        "numpy.lib._index_tricks_impl.OGridClass.__getitem__"):
            return partial(grid_getitem_hook, sparse="OGrid" in fullname)
        short = fullname.rsplit(".", 1)[-1]
        if fullname.startswith("numpy.ndarray.") and short in {
            "__eq__",
            "__ne__",
            "__lt__",
            "__le__",
            "__gt__",
            "__ge__",
        }:
            return compare_method_hook
        if fullname.startswith("numpy.ndarray.") and short in {
            "__and__",
            "__rand__",
            "__or__",
            "__ror__",
        }:
            return logical_method_hook
        if fullname.startswith("numpy.ndarray.") and short in {"any", "all"}:
            return partial(allany_method_hook, op=short)
        if fullname.startswith("numpy.ndarray.") and short in {
            "argmax",
            "argmin",
            "argsort",
            "argpartition",
        }:
            return partial(arg_method_hook, op=short)
        if fullname.startswith("numpy.ndarray.") and short in {"sort", "partition"}:
            return partial(inplace_sort_method_hook, op=short)
        if fullname == "numpy.ndarray.item":
            return item_method_hook
        # put lives on the shared _ArrayOrScalarCommon base in the stubs.
        if fullname in {"numpy.ndarray.put", "numpy._ArrayOrScalarCommon.put"}:
            return put_method_hook
        if fullname.startswith("numpy.random._generator.Generator.") and short in RNG_METHODS:
            return partial(rng_method_hook, op=short)
        if fullname.startswith("numpy.random.mtrand.RandomState.") and short in RNG_METHODS:
            return partial(rng_method_hook, op=short)
        if fullname.startswith("numpy.random.mtrand.RandomState.") and short in {
            "rand",
            "randn",
        }:
            return legacy_rand_hook
        short = fullname.rsplit(".", 1)[-1]
        if fullname.startswith("numpy.ndarray.") and short in {
            "sum",
            "prod",
            "mean",
            "min",
            "max",
            "std",
            "var",
        }:
            return partial(reduction_method_hook, op=short)
        # ufunc methods (np.add.reduce, .accumulate, .outer, .reduceat):
        # axis-checked shape solves; .at is checked as a write (issue 421).
        if fullname in {"numpy.ufunc.at", "numpy._typing._ufunc._UFunc_Nin2_Nout1.at"}:
            return ufunc_at_method_hook
        if short in {"reduce", "accumulate", "outer", "reduceat"} and (
            fullname.startswith("numpy.ufunc.")
            or fullname.startswith("numpy._typing._ufunc.")
        ):
            return partial(ufunc_method_hook, op=short)
        if fullname.startswith("numpy.ndarray.") and short in {"cumsum", "cumprod"}:
            return partial(cumsum_method_hook, op=short)
        if fullname.startswith("numpy.ndarray.") and short == "ravel":
            return ravel_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "flatten":
            return flatten_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "take":
            return take_method_hook
        if fullname == "numpy.ndarray.compress":
            return compress_method_hook
        if fullname == "numpy.ndarray.choose":
            return choose_method_hook
        if fullname == "numpy.ndarray.view":
            return view_method_hook
        if fullname == "numpy.ndarray.searchsorted":
            return searchsorted_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "swapaxes":
            return swapaxes_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "dot":
            return dot_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "repeat":
            return repeat_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "trace":
            return trace_method_hook
        if fullname == "numpy.ndarray.nonzero":
            return nonzero_method_hook
        if fullname.startswith("numpy.ndarray.") and short == "diagonal":
            return diagonal_method_hook
        return None


def _reshape_signature_hook(ctx: MethodSigContext) -> FunctionLike:
    """Widen reshape formals to Any on provable int total mismatch (issue #148).

    The function hook reports `reshape changes total size` then mypy's
    fallback (empty_sequence overload with Sequence[Never]) reports a
    mechanical arg-type second error. When old and new are all ints with
    different totals (no -1), return Any formals so the fallback's arg
    check succeeds and only the single [numty-shape] error remains.
    All other calls keep the default signature.
    """
    try:
        sig = ctx.default_signature
        if not isinstance(sig, CallableType):
            return ctx.default_signature
        relaxed = _relax_free_unpack(ctx, 0)
        if relaxed is not None:
            return relaxed
        part = _ndarray_parts(ctx.type)
        if part is None:
            return ctx.default_signature
        dims_old, _ = part
        if not dims_old or not all(isinstance(d, int) for d in dims_old):
            return ctx.default_signature
        call = ctx.context
        if not isinstance(call, CallExpr):
            return ctx.default_signature
        pairs: list[tuple[Type, Expression | None]] = []
        for expr, kind in zip(call.args, call.arg_kinds):
            if kind != ARG_POS:
                continue
            try:
                tp = expression_type(ctx.api, expr)
            except Exception:
                _swallowed(ctx, "_reshape_signature_hook")
                return ctx.default_signature
            pairs.append((tp, expr))
        if not pairs:
            return ctx.default_signature
        raw = _reshape_new_dims(pairs)
        if raw is None:
            return ctx.default_signature
        if not raw or not all(isinstance(d, int) for d in raw):
            return ctx.default_signature
        if any(d == -1 for d in raw):  # type: ignore[comparison-overlap]
            return ctx.default_signature
        size_old = 1
        for d in dims_old:
            assert isinstance(d, int)
            size_old *= d
        size_new = 1
        for d in raw:
            assert isinstance(d, int)
            size_new *= d
        if size_new == size_old:
            return ctx.default_signature
        return sig.copy_modified(
            arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
        )
    except Exception:
        _swallowed(ctx, "_reshape_signature_hook")
        return ctx.default_signature


def _broadcast_signature_hook(ctx: MethodSigContext) -> FunctionLike:
    """Widen other to Any on provable broadcast mismatch (issue #148).

    The method hook reports `broadcast shapes disagree` then mypy reports
    a mechanical [operator] duplicate. When both operands have known
    shapes that provably cannot broadcast (ints or N vs N-1 linear
    forms), return Any formals so the fallback's arg check succeeds and
    only the single [numty-broadcast] error remains. All other calls
    keep the default signature.
    """
    from numty_plugin import _broadcast_result
    try:
        sig = ctx.default_signature
        if not isinstance(sig, CallableType):
            return ctx.default_signature
        call = ctx.context
        # Issue #217: the method hook never runs when BOTH operands are
        # pure array unions, so a provable clash would pass silently.
        # Emit it here when every member pairing clashes (co-derived
        # unions share matching pairs, which must stay silent); the
        # widening below still suppresses the mechanical [operator]
        # duplicate, and any method-hook duplicate dedupes to one line.
        # This runs before the part_a bail: a union self has no single
        # dims list, so the per-operand path below cannot see it.
        try:
            from mypy.nodes import CallExpr as _CallExpr0
            from mypy.nodes import OpExpr as _OpExpr0
            uu_left: Type | None = None
            uu_right: Type | None = None
            if isinstance(call, _OpExpr0):
                try:
                    uu_left, left_reports = _checked_operand(ctx, call.left)
                    uu_right, right_reports = _checked_operand(ctx, call.right)
                except Exception:
                    _swallowed(ctx, "_broadcast_signature_hook")
                    uu_left = uu_right = None
                    left_reports = right_reports = False
                if left_reports or right_reports:
                    # An operand that reports fails every overload, and
                    # mypy adds `Unsupported operand types` (issue 363).
                    return sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types])
            elif isinstance(call, _CallExpr0) and call.args:
                try:
                    uu_right = _quiet_type(ctx, call.args[0])
                    uu_left = ctx.type
                except Exception:
                    _swallowed(ctx, "_broadcast_signature_hook")
                    uu_left = uu_right = None
            if (
                uu_left is not None
                and uu_right is not None
                and _union_members(uu_left) is not None
                and _union_members(uu_right) is not None
            ):
                def _uu_dims(tp: Type) -> list[list[int | Type]] | None:
                    proper = get_proper_type(tp)
                    if not isinstance(proper, UnionType):
                        return None
                    out: list[list[int | Type]] = []
                    for item in proper.relevant_items():
                        part = _ndarray_parts(item)
                        if part is None:
                            part = _movable_parts(item)
                        if part is None:
                            return None
                        if part[0]:
                            out.append(list(part[0]))
                    return out or None

                llist0 = _uu_dims(uu_left)
                rlist0 = _uu_dims(uu_right)
                if llist0 is not None and rlist0 is not None:
                    first_msg: str | None = None
                    all_bad = True
                    for _da in llist0:
                        for _db in rlist0:
                            _, _m = _broadcast_result(list(_da), list(_db), None)
                            if _m is None:
                                all_bad = False
                                break
                            if first_msg is None:
                                first_msg = _m
                        if not all_bad:
                            break
                    if all_bad and first_msg is not None:
                        if isinstance(call, _OpExpr0) and call.op == "/":
                            # The message of the true-division hook: one
                            # line for the mismatch, not two (issue #252).
                            first_msg = f"true_divide shapes disagree: {first_msg}"
                        try:
                            ctx.api.fail(first_msg, ctx.context, code=NUMTY_BROADCAST)
                        except Exception:
                            _swallowed(ctx, "_broadcast_signature_hook")
                        return sig.copy_modified(
                            arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                        )
        except Exception:
            _swallowed(ctx, "_broadcast_signature_hook")
            pass
        try:
            if _union_signature_clash(ctx, matmul=False):
                return sig.copy_modified(
                    arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                )
        except Exception:
            _swallowed(ctx, "_broadcast_signature_hook")
        if isinstance(call, OpExpr) and call.op in ("//", "%"):
            # No complex loop for floor_divide/remainder: the method
            # hook reports it, so let the call through to reach it
            # (an inline complex operand otherwise matches the first
            # overload as `ndarray[Any, Any]` and nothing is said).
            for side in (call.left, call.right):
                side_part = _parts_or_unpack(_quiet_type(ctx, side))
                if side_part is not None and _dtype_base(side_part[1]) == "c":
                    return sig.copy_modified(
                        arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                    )
        if _names_enabled(ctx) and _unpack_shape(ctx.type) is not None:
            # `(*Ts,)` against `(*Ts, K)` is the method hook's names
            # report (issue 411): no `[operator]` next to it.
            sides = [call.left, call.right] if isinstance(call, OpExpr) else []
            if isinstance(call, CallExpr):
                sides = call.args[:1]
            if any(_rank_in_doubt(ctx.type, _quiet_type(ctx, side)) for side in sides):
                return sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types])
        part_a = _ndarray_parts(ctx.type)
        if part_a is None:
            # Issue #227: mixed/plain-int shapes bail in _ndarray_parts but
            # the rank and literal axes are known via _movable_parts. Use
            # those for the provable-mismatch check so the [operator]
            # duplicate stays suppressed.
            part_a = _movable_parts(ctx.type)
        if part_a is None:
            return ctx.default_signature
        dims_a, _ = part_a
        if not dims_a:
            return ctx.default_signature
        # Other operand: OpExpr (a+b) has left/right; explicit
        # a.__add__(b) is a CallExpr with one arg.
        from mypy.nodes import CallExpr as _CallExpr
        from mypy.nodes import OpExpr as _OpExpr

        def _member_dims(tp: Type) -> list[list[int | Type]] | None:
            """Array dims per union member, else None.

            Issue #217: a union argument (e.g. F64[N] | F32[N]) must not
            hide a provable mismatch. Only pure array unions are handled
            (mirroring _union_members distribution); mixed unions bail.
            Issue #227: plain-int/mixed shapes fall back to _movable_parts
            so provable literal clashes still suppress [operator].
            """
            proper = get_proper_type(tp)
            if isinstance(proper, UnionType):
                out: list[list[int | Type]] = []
                for item in proper.relevant_items():
                    part = _ndarray_parts(item)
                    if part is None:
                        part = _movable_parts(item)
                    if part is None:
                        return None
                    dims, _ = part
                    if dims:
                        out.append(list(dims))
                return out or None
            part = _ndarray_parts(tp)
            if part is None:
                part = _movable_parts(tp)
            if part is None:
                return None
            dims, _ = part
            if not dims:
                return None
            return [list(dims)]

        def _any_mismatch(
            a_list: list[list[int | Type]], b_list: list[list[int | Type]]
        ) -> bool:
            try:
                names_on = _names_enabled(ctx)
            except Exception:
                _swallowed(ctx, "_any_mismatch")
                names_on = False
            for da in a_list:
                for db in b_list:
                    _, msg = _broadcast_result(list(da), list(db), None)
                    if msg is not None:
                        return True
                    # The reports for two different names (issue
                    # #280) and for selection counts (issue #288) are
                    # errors of the method hook as well.
                    if names_on and (_named_pair_in(da, db) or _mask_pair_in(da, db)):
                        return True
            return False

        other_expr = None
        call = ctx.context
        if isinstance(call, _OpExpr):
            # a + b: left is self, right is other (or vice versa for __radd__?).
            # For __radd__, self is right operand (b in a+b where b.__radd__(a))?
            # To be safe, try both sides: if left matches self type, other is right, else vice versa.
            # Simpler: use right for __add__ etc., left for __radd__? Actually for `a+b`,
            # mypy tries both `a.__add__(b)` (self=a, other=b) and `b.__radd__(a)` (self=b, other=a).
            # In the first, ctx.type is a, other is b (right). In the second, ctx.type is b, other is a (left).
            # We don't know which hook invocation this is (fullname tells: __add__ vs __radd__).
            # For __add__ etc. (normal), other is right; for __radd__ etc. (reflected), other is left.
            # Detect via fullname? We don't have fullname here (hook doesn't receive it).
            # Instead, try right first: if right type has known dims and mismatches, use it;
            # otherwise try left. Simplest: check both, if either mismatches with self, trigger.
            try:
                right_tp = _quiet_type(ctx, call.right)
                right_list = _member_dims(right_tp)
                if right_list is not None and _any_mismatch([list(dims_a)], right_list):
                    return sig.copy_modified(
                        arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                    )
            except Exception:
                _swallowed(ctx, "_broadcast_signature_hook")
                pass
            try:
                left_tp = _quiet_type(ctx, call.left)
                left_list = _member_dims(left_tp)
                if left_list is not None and _any_mismatch([list(dims_a)], left_list):
                    return sig.copy_modified(
                        arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                    )
            except Exception:
                _swallowed(ctx, "_broadcast_signature_hook")
                pass
            return ctx.default_signature
        elif isinstance(call, _CallExpr) and call.args:
            # Explicit a.__add__(b): first arg is other.
            other_expr = call.args[0]
        else:
            return ctx.default_signature
        if other_expr is None:
            return ctx.default_signature
        try:
            other_tp = _quiet_type(ctx, other_expr)
        except Exception:
            _swallowed(ctx, "_broadcast_signature_hook")
            return ctx.default_signature
        other_list = _member_dims(other_tp)
        if other_list is None:
            return ctx.default_signature
        if not _any_mismatch([list(dims_a)], other_list):
            return ctx.default_signature
        return sig.copy_modified(
            arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
        )
    except Exception:
        _swallowed(ctx, "_broadcast_signature_hook")
        return ctx.default_signature


def _matmul_signature_hook(ctx: MethodSigContext) -> FunctionLike:
    """Widen formals to Any on provable matmul mismatch (issue #140).

    The method hook reports `matmul ... disagree` then mypy's overload
    fallback checks the actuals against an early (bool) overload and
    reports a mechanical [operator] duplicate. When the operands'
    true-order shapes provably clash (same conditions the method hook
    errors on: 0-d/scalar operands, inner or batch mismatch), return
    Any formals so the fallback's arg check succeeds and only the
    single [numty-shape] error remains. All other calls keep the
    default signature.
    """
    try:
        sig = ctx.default_signature
        if not isinstance(sig, CallableType):
            return ctx.default_signature
        from mypy.nodes import CallExpr as _CallExpr
        from mypy.nodes import OpExpr as _OpExpr

        call = ctx.context
        if isinstance(call, _OpExpr) and any(_checked_operand(ctx, side)[1] for side in (call.left, call.right)):
            # An operand that reports fails every overload (issue 363).
            return sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types])
        left_tp: Type | None = None
        right_tp: Type | None = None
        if isinstance(call, _OpExpr):
            # `a @ b`: true runtime order is (left, right) for both the
            # forward (__matmul__) and the reverse (__rmatmul__) check.
            # `a @= b` never arrives as an OpExpr.
            if call.op != "@":
                return ctx.default_signature
            try:
                left_tp = _quiet_type(ctx, call.left)
                right_tp = _quiet_type(ctx, call.right)
            except Exception:
                _swallowed(ctx, "_matmul_signature_hook")
                return ctx.default_signature
        elif isinstance(call, _CallExpr) and call.args:
            # Explicit `a.__matmul__(b)` / `a.__imatmul__(b)`: (self, arg).
            # Explicit `b.__rmatmul__(a)`: true order is (arg, self).
            callee = call.callee
            name = getattr(callee, "name", None)
            try:
                arg_tp = _quiet_type(ctx, call.args[0])
            except Exception:
                _swallowed(ctx, "_matmul_signature_hook")
                return ctx.default_signature
            if name == "__rmatmul__":
                left_tp, right_tp = arg_tp, ctx.type
            elif name in ("__matmul__", "__imatmul__"):
                left_tp, right_tp = ctx.type, arg_tp
            else:
                return ctx.default_signature
        else:
            return ctx.default_signature
        if left_tp is None or right_tp is None:
            return ctx.default_signature
        if isinstance(call, _OpExpr) and _union_signature_clash(ctx, matmul=True):
            return sig.copy_modified(
                arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
            )
        # 0-d arrays and scalars: the method hook rejects these outright.
        for tp in (left_tp, right_tp):
            parts = _ndarray_parts(tp)
            if parts is not None and not parts[0]:
                return sig.copy_modified(
                    arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                )
            if _scalar_key(tp) is not None or _partly_known_clash(left_tp, right_tp) is not None:
                return sig.copy_modified(
                    arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
                )
        parts_a, parts_b = _contraction_parts(left_tp, right_tp)
        if parts_a is None or parts_b is None:
            return ctx.default_signature
        (dims_a, _), (dims_b, _) = parts_a, parts_b
        _, message = _matmul_result(dims_a, dims_b, None)
        if message is None and not _matmul_names_report(ctx, dims_a, dims_b):
            return ctx.default_signature
        return sig.copy_modified(
            arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]
        )
    except Exception:
        _swallowed(ctx, "_matmul_signature_hook")
        return ctx.default_signature


def identity_method_hook(ctx: MethodContext) -> Type:
    dist = _distribute_solve([ctx.type], lambda t: _identity_type(ctx, t))
    if dist is not None:
        return dist
    return _identity_type(ctx, ctx.type)


def _identity_type(ctx: FunctionContext | MethodContext, tp: Type) -> Type:
    parts = _parts_or_unpack(tp)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    return _ndarray_type(ctx, dims, dtype)


def astype_method_hook(ctx: MethodContext) -> Type:
    # dtype is the first positional or the named formal; _formal_pair
    # covers both through the callee's argument names. Shared by all
    # members, so it resolves once outside distribution.
    named = _named_dtype(ctx)
    if named is None:
        return ctx.default_return_type
    dist = _distribute_solve([ctx.type], lambda t: _astype_type(ctx, t, named))
    if dist is not None:
        return dist
    return _astype_type(ctx, ctx.type, named)


def _astype_type(ctx: FunctionContext | MethodContext, tp: Type, named: Type) -> Type:
    # A shape with an `int` or `Any` size is read too (issues 270 and
    # 299): an array read from a frame always has an `int` size, and
    # `astype(d)` with `d: np.dtype[T]` lost it altogether.
    parts = _parts_or_unpack(tp) or _known_rank_parts(tp)
    if parts is None:
        # No rank to read (`s.to_numpy()` of a plain Series): the dtype
        # after an `astype` does not depend on it. `astype(float)` gives
        # what `astype(np.float64)` gives through the stubs.
        proper = get_proper_type(tp)
        if isinstance(proper, Instance) and _is_array_class(proper.type.fullname) and len(proper.args) == 2:
            return proper.copy_modified(args=[proper.args[0], named])
        return ctx.default_return_type
    dims, _ = parts
    return _ndarray_type(ctx, dims, named)


def t_attribute_hook(ctx: AttributeContext) -> Type:
    # On a union mypy asks once per member, with that member's stub type
    # as the default but the whole union as `ctx.type`. A member that
    # does not solve keeps its own stub type (`Self`), not the default of
    # the member being asked about (issue 331: `(M, N) | (Any, ...)` got
    # the untransposed (M, N) as a third member).
    dist = _distribute_solve([ctx.type], lambda t: _t_type(ctx, t, t))
    if dist is not None:
        return dist
    return _t_type(ctx, ctx.type, ctx.default_attr_type)


def _t_type(ctx: AttributeContext, tp: Type, default: Type) -> Type:
    """The .T view: full reversal, concrete or mixed shapes only.

    Unpack shapes bail: reversing would also reverse *Ts itself, which
    no annotation can spell (issue #48). Anything else stays on the
    stubs (`default`, the stub's `Self`).
    """
    parts = _movable_parts(tp)
    if parts is not None:
        dims, dtype = parts
        return _ndarray_type(ctx, list(reversed(dims)), dtype)
    return default
