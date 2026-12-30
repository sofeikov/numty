"""Out-of-process mypy call-site harvesting and whole-repo verification.

Invokes ``mypy`` with ``numty_plugin`` and ``NUMTY_INFER_EXPORT=<jsonl>``
against an isolated shadow directory so user files are never mutated during
multi-round inference or verification. Zero imports from ``mypy`` or
``numty_plugin``.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from ._bindings import keeps_calls, module_functions
from ._chains import NOT_ARRAYS, ObservedArray, PassedOn, calls_passed_on, of_one_call
from ._dialects import LibAliases
from ._limits import MAX_HARVEST_CALLS_PER_FUNC

_MYPY_ERR_RE = re.compile(r"^(.+?):(\d+): (error|note): (.*)$")


@dataclass(frozen=True, slots=True)
class MypyDiagnostic:
    """One parsed line of mypy output, mapped back to a repo-relative path."""

    rel_path: str
    line: int
    kind: str  # "error" | "note"
    message: str
    raw: str


def _qualname_by_line(src: str) -> dict[int, str]:
    """Map ``def`` line numbers in ``src`` to their qualname (``f`` or ``C.m``)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}
    mapping: dict[int, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mapping[stmt.lineno] = stmt.name
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mapping[member.lineno] = f"{stmt.name}.{member.name}"
    return mapping


def calls_between(
    tree: ast.Module,
    aliases: LibAliases,
    key: Callable[[str], _K],
    imported: Mapping[str, tuple[_K, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> dict[_K, list[PassedOn]]:
    """The calls that the functions and methods in ``tree`` pass their own arguments on to, by ``key(qualname)``."""
    functions = {name: (key(name), fn) for name, fn in module_functions(tree).items()}
    bodies: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, dict[str, Any]]] = [
        (name, fn, {**imported, **functions}) for name, (_, fn) in functions.items()
    ]
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            methods = {
                member.name: member for member in stmt.body
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and keeps_calls(member)
            }
            own = {f"self.{name}": (key(f"{stmt.name}.{name}"), fn) for name, fn in methods.items()}
            bodies += [(f"{stmt.name}.{name}", fn, {**imported, **functions, **own}) for name, fn in methods.items()]
    found = {key(name): calls_passed_on(fn, aliases, callees) for name, fn, callees in bodies}
    return {caller: calls for caller, calls in found.items() if calls}


_K = TypeVar("_K")


def _materialize_shadow(
    shadow_root: Path,
    files: Mapping[Path, str],
    repo_root: Path,
) -> dict[Path, Path]:
    """Write ``files`` into ``shadow_root`` preserving relative paths.

    Returns ``shadow_abs_path -> orig_path``.
    """
    shadow_to_orig: dict[Path, Path] = {}
    for orig, text in files.items():
        rel = orig.resolve().relative_to(repo_root.resolve())
        dest = shadow_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        shadow_to_orig[dest.resolve()] = orig
    return shadow_to_orig


def _write_mypy_config(tmp: Path, *, check_untyped: bool) -> Path:
    cfg = tmp / "mypy.ini"
    lines = [
        "[mypy]",
        "plugins = numty_plugin",
        "allow_redefinition = True",
    ]
    if check_untyped:
        lines.append("check_untyped_defs = True")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def _prepare_cache_dir(tmp: Path, seed_cache: Path | None) -> Path:
    """Return a fresh per-call mypy cache dir, optionally seeded from a base cache."""
    dest = tmp / "cache"
    seed = seed_cache
    if seed is None:
        env_seed = os.environ.get("NUMTY_INFER_SEED_CACHE")
        if env_seed:
            seed = Path(env_seed)
    if seed is not None and seed.is_dir():
        shutil.copytree(seed, dest, dirs_exist_ok=True)
    return dest


def harvest_repo(
    files: Mapping[Path, str],
    *,
    repo_root: Path,
    seed_cache: Path | None = None,
) -> dict[tuple[Path, str], dict[str, list[ObservedArray]]]:
    """Run mypy with ``NUMTY_INFER_EXPORT`` on ``files`` and harvest call sites.

    Returns ``(orig_file, qualname) -> param_name -> [ObservedArray, ...]``.
    Keying by ``qualname`` instead of raw line number keeps observations valid
    even when earlier rounds insert imports and shift lines.
    """
    if not files:
        return {}

    with tempfile.TemporaryDirectory(prefix="numty-infer-harvest-") as tmpdir:
        tmp = Path(tmpdir)
        shadow_root = (tmp / "src")
        shadow_root.mkdir()
        shadow_root = shadow_root.resolve()
        shadow_to_orig = _materialize_shadow(shadow_root, files, repo_root)
        cfg = _write_mypy_config(tmp, check_untyped=True)
        export_file = tmp / "export.jsonl"
        effective_cache = _prepare_cache_dir(tmp, seed_cache)

        # Precompute line -> qualname in the shadow snapshot for exact matching.
        qmap: dict[Path, dict[int, str]] = {
            shadow_path: _qualname_by_line(files[orig])
            for shadow_path, orig in shadow_to_orig.items()
        }

        env = dict(os.environ)
        env["NUMTY_INFER_EXPORT"] = str(export_file)
        env["MYPYPATH"] = str(shadow_root) + (
            os.pathsep + env["MYPYPATH"] if env.get("MYPYPATH") else ""
        )
        env.pop("NUMTY_DEBUG", None)

        targets = sorted(str(p) for p in shadow_to_orig)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(cfg),
                "--cache-dir",
                str(effective_cache),
                "--explicit-package-bases",
                "--namespace-packages",
                "--no-error-summary",
                *targets,
            ],
            cwd=str(shadow_root),
            capture_output=True,
            text=True,
            env=env,
        )

        if not export_file.exists():
            return {}

        harvested: dict[tuple[Path, str], dict[str, list[ObservedArray]]] = {}
        seen_calls: dict[tuple[Path, str], set[tuple[Any, ...]]] = {}
        for raw_line in export_file.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") != "call":
                continue
            def_file_raw = rec.get("def_file")
            def_line = rec.get("def_line")
            if not isinstance(def_file_raw, str) or not isinstance(def_line, int):
                continue
            shadow_path = Path(def_file_raw).resolve()
            orig = shadow_to_orig.get(shadow_path)
            if orig is None:
                continue
            qualname = qmap.get(shadow_path, {}).get(def_line)
            if qualname is None:
                continue
            args = rec.get("args")
            if not isinstance(args, dict):
                continue
            given: dict[str, ObservedArray] = {}
            for pname, desc in args.items():
                lib = desc.get("lib") if isinstance(desc, dict) else None
                if lib in NOT_ARRAYS:
                    given[pname] = ObservedArray(rank=0, kind=lib)
                    continue
                if not isinstance(desc, dict) or lib not in ("numpy", "jax", "torch", "mlx", "array-api-strict"):
                    continue
                rank = desc.get("rank")
                if not isinstance(rank, int):
                    continue
                dtype = desc.get("dtype")
                shape_raw = desc.get("shape")
                shape: tuple[int | None, ...] | None = None
                if isinstance(shape_raw, list):
                    shape = tuple(d if isinstance(d, int) else None for d in shape_raw)
                given[pname] = ObservedArray(
                    rank=rank,
                    dtype=dtype if isinstance(dtype, str) else None,
                    shape=shape,
                    library=lib,
                )
            key = (orig, qualname)
            one_call = of_one_call(given)
            sig = tuple(
                (pname, obs.kind, obs.rank, obs.dtype, obs.shape, obs.library)
                for pname, obs in sorted(one_call.items())
            )
            seen = seen_calls.setdefault(key, set())
            if sig in seen or len(seen) >= MAX_HARVEST_CALLS_PER_FUNC:
                continue
            seen.add(sig)
            bucket = harvested.setdefault(key, {})
            for pname, obs in one_call.items():
                bucket.setdefault(pname, []).append(obs)
        return harvested


def verify_repo(
    files: Mapping[Path, str],
    *,
    repo_root: Path,
    seed_cache: Path | None = None,
) -> tuple[bool, list[MypyDiagnostic], str]:
    """Run mypy with ``numty_plugin`` on ``files`` in a shadow workspace.

    Returns ``(ok, diagnostics, raw_output)``.
    """
    if not files:
        return True, [], ""

    with tempfile.TemporaryDirectory(prefix="numty-infer-verify-") as tmpdir:
        tmp = Path(tmpdir)
        shadow_root = (tmp / "src")
        shadow_root.mkdir()
        shadow_root = shadow_root.resolve()
        shadow_to_orig = _materialize_shadow(shadow_root, files, repo_root)
        cfg = _write_mypy_config(tmp, check_untyped=True)
        effective_cache = _prepare_cache_dir(tmp, seed_cache)

        env = dict(os.environ)
        env["MYPYPATH"] = str(shadow_root) + (
            os.pathsep + env["MYPYPATH"] if env.get("MYPYPATH") else ""
        )
        env.pop("NUMTY_DEBUG", None)
        env.pop("NUMTY_INFER_EXPORT", None)

        targets = sorted(str(p.relative_to(shadow_root)) for p in shadow_to_orig)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(cfg),
                "--cache-dir",
                str(effective_cache),
                "--explicit-package-bases",
                "--namespace-packages",
                "--no-error-summary",
                *targets,
            ],
            cwd=str(shadow_root),
            capture_output=True,
            text=True,
            env=env,
        )
        raw = (proc.stdout or "") + (proc.stderr or "")
        diags: list[MypyDiagnostic] = []
        for line in raw.splitlines():
            m = _MYPY_ERR_RE.match(line)
            if not m:
                continue
            fpath, lineno_s, kind, msg = m.groups()
            try:
                rel = str(Path(fpath).as_posix())
            except Exception:
                rel = fpath
            diags.append(
                MypyDiagnostic(
                    rel_path=rel,
                    line=int(lineno_s),
                    kind=kind,
                    message=msg,
                    raw=line,
                )
            )
        return proc.returncode == 0, diags, raw
