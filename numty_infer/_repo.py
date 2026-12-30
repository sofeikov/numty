"""Whole-repo multi-round inference, stub generation, and per-function rollback."""
from __future__ import annotations

import ast
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from _numty_source import read_source

from ._bindings import module_functions
from ._chains import ObservedArray, PassedOn, pass_on
from ._dialects import LibAliases, aliases_of_module
from ._emit import heads_of_others, module_non_typevar_names
from ._harvest import MypyDiagnostic, calls_between, harvest_repo, verify_repo
from ._ir import InferResult
from ._layers import replaced_layers
from ._stubs import SourceModule, render_stub

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", ".tox", ".nox",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".hypothesis", "node_modules", "build", "dist", "site",
})


@dataclass(frozen=True, slots=True)
class RolledBackFunction:
    """One inferred function rolled back because verification surfaced new error(s)."""

    path: Path
    rel_path: str
    qualname: str
    diagnostics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.rel_path,
            "qualname": self.qualname,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(slots=True)
class RepoInferResult:
    """Outcome of running ``infer_repo`` across one or more files/directories."""

    repo_root: Path
    files: dict[Path, InferResult] = field(default_factory=dict)
    encodings: dict[Path, str] = field(default_factory=dict)
    stubs: dict[Path, str] = field(default_factory=dict)
    rounds: int = 1
    verified: bool | None = None
    verify_diagnostics: list[MypyDiagnostic] = field(default_factory=list)
    rolled_back: list[RolledBackFunction] = field(default_factory=list)

    @property
    def combined_diff(self) -> str:
        return "".join(
            res.diff for _, res in sorted(self.files.items(), key=lambda kv: str(kv[0])) if res.diff
        )

    @property
    def changed_files(self) -> list[Path]:
        return [p for p, res in sorted(self.files.items(), key=lambda kv: str(kv[0])) if res.diff]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "verified": self.verified,
            "changed_files": [
                str(p.resolve().relative_to(self.repo_root.resolve()).as_posix())
                for p in self.changed_files
            ],
            "files": {
                str(p.resolve().relative_to(self.repo_root.resolve()).as_posix()): res.to_dict()
                for p, res in sorted(self.files.items(), key=lambda kv: str(kv[0]))
            },
            "rolled_back": [rb.to_dict() for rb in self.rolled_back],
            "verify_errors": [d.raw for d in self.verify_diagnostics if d.kind == "error"],
        }


def discover_python_files(paths: Sequence[str | Path]) -> tuple[Path, list[Path]]:
    """Expand files/directories into ``(repo_root, sorted_py_files)``."""
    resolved_inputs = [Path(p).resolve() for p in paths]
    found: set[Path] = set()
    for p in resolved_inputs:
        if p.is_file():
            found.add(p)
        elif p.is_dir():
            for root_s, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in _SKIP_DIRS and not d.startswith(".mypy-")
                )
                for fname in filenames:
                    if fname.endswith(".py"):
                        found.add((Path(root_s) / fname).resolve())
        else:
            raise FileNotFoundError(str(p))

    files = sorted(found)
    if not files:
        base = resolved_inputs[0] if resolved_inputs[0].is_dir() else resolved_inputs[0].parent
        return base, []

    if len(resolved_inputs) == 1 and resolved_inputs[0].is_dir():
        repo_root = resolved_inputs[0]
    else:
        parents = [str(f.parent) for f in files]
        repo_root = Path(os.path.commonpath(parents))
    return repo_root, files


def _diag_key(d: MypyDiagnostic) -> tuple[str, str]:
    """Stable error identity ignoring line shifts from inserted imports."""
    return (d.rel_path, d.message)


def _new_errors(
    baseline: list[MypyDiagnostic],
    candidate: list[MypyDiagnostic],
) -> list[MypyDiagnostic]:
    base_keys = {_diag_key(d) for d in baseline if d.kind == "error"}
    return [d for d in candidate if d.kind == "error" and _diag_key(d) not in base_keys]


def _func_spans(src: str) -> list[tuple[str, int, int]]:
    """``[(qualname, start_line, end_line), ...]`` for top-level defs and class methods."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    spans: list[tuple[str, int, int]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append((stmt.name, stmt.lineno, stmt.end_lineno or stmt.lineno))
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spans.append((f"{stmt.name}.{member.name}", member.lineno, member.end_lineno or member.lineno))
    return spans


def _merge_callsites(
    acc: dict[tuple[Path, str], dict[str, list[ObservedArray]]],
    new_obs: dict[tuple[Path, str], dict[str, list[ObservedArray]]],
) -> None:
    """Merge harvested call-site observations without duplicating identical records."""
    for key, params in new_obs.items():
        bucket = acc.setdefault(key, {})
        for pname, items in params.items():
            existing = bucket.setdefault(pname, [])
            seen = {(o.rank, o.dtype, o.shape, o.library, o.kind, o.beside) for o in existing}
            for item in items:
                sig = (item.rank, item.dtype, item.shape, item.library, item.kind, item.beside)
                if sig not in seen:
                    existing.append(item)
                    seen.add(sig)


def _module_name(path: Path, repo_root: Path) -> str:
    """The name that ``path`` is imported under: ``pkg.layers``, and ``pkg`` for its ``__init__.py``."""
    parts = path.resolve().relative_to(repo_root.resolve()).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _packages_of(paths: Iterable[Path]) -> set[Path]:
    """The ``__init__.py`` of each package that has one of ``paths`` in it."""
    found: set[Path] = set()
    for path in paths:
        for parent in path.parents:
            if not (parent / "__init__.py").exists():
                break
            found.add(parent / "__init__.py")
    return found


def _names_of_star_importers(modules: Mapping[str, SourceModule]) -> dict[str, set[str]]:
    """For each module, the names that the modules with ``from it import *`` have from elsewhere.

    A name added to the module would take their place. ``numty.F64`` says that the name ``F64`` is another one.
    """
    found: dict[str, set[str]] = {name: set() for name in modules}
    names = {
        name: module_non_typevar_names(module.tree) | heads_of_others(module.tree) for name, module in modules.items()
    }
    stars = {
        name: {
            source for star in module.stars
            if (source := module.source_of(star)) in modules and "__all__" not in modules[source].bound
        }
        for name, module in modules.items()
    }
    changed = True
    while changed:  # the names of an importer's importer too
        changed = False
        for name, sources in stars.items():
            for source in sources:
                others = {other for more in sources - {source} for other in names[more]}
                new = (names[name] | others | found[name]) - names[source] - found[source]
                found[source] |= new
                changed = changed or bool(new)
    return found


def _resolve_repo_callees(
    originals: dict[Path, str],
    repo_root: Path,
) -> tuple[
    dict[Path, dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]]],
    dict[tuple[Path, str], list[PassedOn]],
]:
    """Resolve ``from mod import fn [as alias]`` across repo files for chain inlining.

    Also gives the calls in which a function passes its own arguments on to another one.
    """
    # Map dotted module name (e.g. "layers", "pkg.layers") -> {func_name: (ast_node, aliases)}
    mod_funcs: dict[str, dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]]] = {}
    trees: dict[Path, ast.Module] = {}
    places: dict[int, tuple[Path, str]] = {}  # the file and the name of each function
    for p, text in originals.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        trees[p] = tree
        mod_aliases = aliases_of_module(tree)
        functions = module_functions(tree)
        mod_funcs[_module_name(p, repo_root)] = {name: (fn, mod_aliases) for name, fn in functions.items()}
        places.update((id(fn), (p, name)) for name, fn in functions.items())

    per_file: dict[Path, dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]]] = {}
    passed: dict[tuple[Path, str], list[PassedOn]] = {}
    for p, tree in trees.items():
        rel = p.resolve().relative_to(repo_root.resolve())
        pkg_parts = list(rel.parent.parts)
        resolved: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom):
                if stmt.level > 0:
                    up = len(pkg_parts) - (stmt.level - 1)
                    base_parts = pkg_parts[: max(0, up)]
                    if stmt.module:
                        base_parts.extend(stmt.module.split("."))
                    target_mod = ".".join(base_parts)
                else:
                    target_mod = stmt.module or ""
                if target_mod in mod_funcs:
                    for alias in stmt.names:
                        if alias.name in mod_funcs[target_mod]:
                            resolved[alias.asname or alias.name] = mod_funcs[target_mod][alias.name]
        per_file[p] = resolved
        imported = {name: (places[id(fn)], fn) for name, (fn, _) in resolved.items()}
        passed.update(calls_between(tree, aliases_of_module(tree), partial(_place, p), imported))
    return per_file, passed


def _place(path: Path, qualname: str) -> tuple[Path, str]:
    return path, qualname


def infer_repo(
    paths: Sequence[str | Path],
    *,
    default_dtype: str | None = None,
    max_rounds: int = 3,
    refine: bool = False,
    verify: bool = False,
    rollback: bool = False,
    harvest: bool = True,
) -> RepoInferResult:
    """Infer shape annotations across one or more files / directories.

    Runs up to ``max_rounds`` fixed-point iterations: each round harvests
    cross-file call-site shapes and dtypes via ``mypy`` + ``NUMTY_INFER_EXPORT``
    (when ``harvest=True``), solves every function with ``shaperules.requires``,
    and feeds newly inferred return signatures into the next round.
    """
    from . import infer_source

    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    repo_root, py_files = discover_python_files(paths)
    originals: dict[Path, str] = {}
    encodings: dict[Path, str] = {}
    for p in py_files:
        text, enc = read_source(p)
        originals[p] = text
        encodings[p] = enc

    if not originals:
        return RepoInferResult(repo_root=repo_root, encodings=encodings, rounds=0)

    def rel_label(p: Path) -> str:
        return str(p.resolve().relative_to(repo_root.resolve()).as_posix())

    current: dict[Path, str] = dict(originals)
    accumulated: dict[tuple[Path, str], dict[str, list[ObservedArray]]] = {}
    callees_by_file, passed = _resolve_repo_callees(originals, repo_root)
    modules: dict[str, SourceModule] = {}
    module_of = {p: _module_name(p, repo_root) for p in py_files}
    for p, name in module_of.items():
        modules[name] = SourceModule(ast.parse(originals[p]), name, p.name == "__init__.py", modules)
    star_names = {p: modules[name].names_of_stars() for p, name in module_of.items()}
    replaced = replaced_layers(module.tree for module in modules.values())
    importers = _names_of_star_importers(modules)
    results: dict[Path, InferResult] = {}
    rounds_run = 0
    cache_tmp = tempfile.TemporaryDirectory(prefix="numty-infer-cache-")
    shared_cache = Path(cache_tmp.name) / "cache"
    try:
        for round_idx in range(1, max_rounds + 1):
            rounds_run = round_idx
            if harvest:
                obs = harvest_repo(current, repo_root=repo_root, cache_dir=shared_cache)
                _merge_callsites(accumulated, obs)
                pass_on(accumulated, passed)

            next_sources: dict[Path, str] = {}
            next_results: dict[Path, InferResult] = {}
            for p in py_files:
                file_obs: dict[str, dict[str, list[ObservedArray]]] = {
                    qname: params
                    for (fp, qname), params in accumulated.items()
                    if fp == p
                }
                res = infer_source(
                    originals[p],
                    default_dtype=default_dtype,
                    filename=rel_label(p),
                    external_callsites=file_obs,
                    callee_defs=callees_by_file.get(p),
                    refine=refine,
                    star_names=star_names[p],
                    replaced=replaced,
                    star_importers=importers[module_of[p]],
                )
                next_results[p] = res
                next_sources[p] = res.source_out

            results = next_results
            if next_sources == current:
                break
            current = next_sources

        verified: bool | None = None
        verify_diags: list[MypyDiagnostic] = []
        rolled_back: list[RolledBackFunction] = []

        if (verify or rollback) and any(r.diff for r in results.values()):
            _, base_diags, _ = verify_repo(originals, repo_root=repo_root, cache_dir=shared_cache)
            _, cand_diags, _ = verify_repo(current, repo_root=repo_root, cache_dir=shared_cache)
            new_errs = _new_errors(base_diags, cand_diags)

            if not new_errs:
                verified = True
            elif not rollback:
                verified = False
                verify_diags = new_errs
            else:
                # Per-function rollback: exclude only the inferred function(s) that
                # introduced new mypy errors, keeping every verified function intact.
                excluded: set[tuple[Path, str]] = set()
                inferred_keys: list[tuple[Path, str]] = [
                    (p, fn.qualname)
                    for p in py_files
                    for fn in results[p].functions
                    if fn.has_edits
                ]

                def rebuild_with_exclusions(
                    excl: set[tuple[Path, str]],
                ) -> tuple[dict[Path, str], dict[Path, InferResult]]:
                    srcs: dict[Path, str] = {}
                    res_map: dict[Path, InferResult] = {}
                    for p in py_files:
                        file_obs = {
                            qname: params
                            for (fp, qname), params in accumulated.items()
                            if fp == p
                        }
                        skip_q = {q for (fp, q) in excl if fp == p}
                        r = infer_source(
                            originals[p],
                            default_dtype=default_dtype,
                            filename=rel_label(p),
                            external_callsites=file_obs,
                            callee_defs=callees_by_file.get(p),
                            refine=refine,
                            skip_functions=skip_q,
                            star_names=star_names[p],
                            replaced=replaced,
                            star_importers=importers[module_of[p]],
                        )
                        res_map[p] = r
                        srcs[p] = r.source_out
                    return srcs, res_map

                # Iteratively identify and roll back offending inferred functions.
                remaining_errs = new_errs
                while remaining_errs and inferred_keys:
                    # Prioritize functions whose body contains a new error, then all others.
                    err_files = {d.rel_path for d in remaining_errs}
                    spans_by_rel = {rel_label(p): _func_spans(current[p]) for p in py_files}
                    prioritized: list[tuple[Path, str]] = []
                    rest: list[tuple[Path, str]] = []
                    for p, q in inferred_keys:
                        if (p, q) in excluded:
                            continue
                        rl = rel_label(p)
                        hit_body = any(
                            d.rel_path == rl and lo <= d.line <= hi
                            for d in remaining_errs
                            for sq, lo, hi in spans_by_rel.get(rl, [])
                            if sq == q
                        )
                        if hit_body or rl in err_files:
                            prioritized.append((p, q))
                        else:
                            rest.append((p, q))

                    dropped_one = False
                    for p, q in prioritized + rest:
                        trial_excl = excluded | {(p, q)}
                        trial_srcs, trial_res = rebuild_with_exclusions(trial_excl)
                        _, trial_diags, _ = verify_repo(
                            trial_srcs, repo_root=repo_root, cache_dir=shared_cache
                        )
                        trial_new = _new_errors(base_diags, trial_diags)
                        if len(trial_new) < len(remaining_errs):
                            fixed = [
                                d.raw for d in remaining_errs
                                if _diag_key(d) not in {_diag_key(td) for td in trial_new}
                            ]
                            excluded = trial_excl
                            current = trial_srcs
                            results = trial_res
                            remaining_errs = trial_new
                            rolled_back.append(
                                RolledBackFunction(
                                    path=p,
                                    rel_path=rel_label(p),
                                    qualname=q,
                                    diagnostics=tuple(fixed),
                                )
                            )
                            dropped_one = True
                            break
                    if not dropped_one:
                        break

                verified = not remaining_errs
                verify_diags = remaining_errs
    finally:
        cache_tmp.cleanup()

    stubs: dict[Path, str] = {}
    for p in py_files:
        stub_text = render_stub(originals[p], results[p].functions, module=modules[module_of[p]])
        if stub_text:
            stubs[p] = stub_text
    # mypy skips a stub in a package that has no stub of its own.
    for p in sorted(_packages_of(stubs) & set(py_files) - set(stubs)):
        stubs[p] = render_stub(originals[p], results[p].functions, module=modules[module_of[p]], always=True)

    return RepoInferResult(
        repo_root=repo_root,
        files=results,
        encodings=encodings,
        stubs=stubs,
        rounds=rounds_run,
        verified=verified,
        verify_diagnostics=verify_diags,
        rolled_back=rolled_back,
    )
