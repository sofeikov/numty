"""Process-lifetime state bundle (Phase 4 Phase 0, #198; part of #192).

Module-level singleton STATE; NumtyPlugin.__init__ does
self.state = STATE (never NumtyState()). No clearing in hooks.
Region B is keyed (ns, fullname) since #209.

Region C is not pruned (Phase 2 of #198), on purpose:
- An unknown is named once per source site. A type that another module
  already holds can contain that name. If the entry is dropped and made
  again, the letter after the line can differ, and one size prints with
  two names. (The ids depend on the site only: `_unknowns._id_of_key`.)
- The mypy plugin API has no hook for "a re-check of module M starts",
  so there is no point in a daemon run where a module's entries are
  known to be unused.
- The cost of no pruning is one small dict entry per unknown site per
  (line, column) seen in the life of a dmypy process.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from mypy.nodes import FuncDef
    from mypy.types import Type, TypeVarId, TypeVarLikeType, TypeVarType

    from shaperules.forms import PolyForm


class IndexRecord(NamedTuple):
    """One int array whose values are positions on `size`.

    `dims` is the shape of the array, None when it is not known. `exact`
    says that the array holds every position below `size` (`arange(n)`,
    `argsort`): only then is an overrun certain.
    """

    dims: list[int | Type] | None
    size: int | Type
    exact: bool


@dataclass
class NumtyState:
    # Region A - content-addressed, process-stable, never cleared.
    expr_forms: dict[str, PolyForm] = field(default_factory=dict)
    expr_ids: dict[str, TypeVarId] = field(default_factory=dict)
    # Region B (Phase 1 #198): scope-bound, keyed (ns, fullname).
    # Outer expr key stays global (expr vars are namespace="").
    seen_vars: dict[tuple[str, str], TypeVarType] = field(default_factory=dict)
    expr_constituents: dict[str, dict[tuple[str, str], TypeVarType]] = field(default_factory=dict)
    implicit_scope_vars: dict[tuple[str, str], TypeVarLikeType] = field(default_factory=dict)
    # Issue 324: per full tvar namespace, the lowest function-scope id a
    # dim kept in implicit_scope_vars holds, so a fresh bind_new in a
    # frame that reuses those dims never takes one of their ids.
    reserved_func_ids: dict[str, int] = field(default_factory=dict)
    # Issue 324: overload items/implementations whose signature binds a
    # string-spec word late, with the fullnames to add to their type's
    # variables once semantic analysis is done (drained by the patch).
    overload_late: dict[FuncDef, set[str]] = field(default_factory=dict)
    # Region C - ephemeral display/debug (never cleared in Phase 0).
    unknown_ids: dict[str, TypeVarId] = field(default_factory=dict)
    unknown_names: dict[str, str] = field(default_factory=dict)
    unknown_per_line: dict[tuple[str, int], int] = field(default_factory=dict)
    recheck_depth: int = 0
    # `--shadow-file`: the files checked, each with the file read in its place.
    shadow_files: list[tuple[str, str]] = field(default_factory=list)
    # `--disallow-any-expr` or `--disallow-any-explicit`, for some module or all (`_unknowns.fallback_any`).
    strict_any: bool = False
    # Instance-mirrored sets (per-Plugin lifetime; STATE fields alias the
    # owning plugin's objects - see NumtyPlugin.__init__).
    fam_late_bound: set[str] = field(default_factory=set)
    startup_canary_checked: set[str] = field(default_factory=set)
    # Region D - index positions (issues #285-287): producer calls and
    # Index[...] annotations record the size an int array's values index
    # into ("positions on P"). Calls are kept per module: the statements
    # of the tree the records were made from, and the records of each call
    # by its place in the text, start and end. A module that is parsed
    # again has a new list of statements, and starts with no records.
    index_on: dict[str, tuple[object, dict[tuple[int, int, int, int], list[IndexRecord]]]] = field(
        default_factory=dict
    )
    # Annotations are analyzed before the daemon puts the new statements in
    # the tree. Each is kept by (module, line, column): every parse makes
    # the records of its annotations again, and the last one is right.
    index_declared: dict[tuple[str, int, int], IndexRecord] = field(default_factory=dict)


STATE: NumtyState = NumtyState()
