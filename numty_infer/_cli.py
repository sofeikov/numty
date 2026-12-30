"""CLI entrypoint for ``python -m numty_infer``."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _numty_source import read_source

from ._ir import VALID_DTYPES


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="numty_infer",
        description=(
            "Infer static numty shape annotations for unannotated NumPy "
            "code using shaperules.requires and cross-file call-site harvesting. "
            "Prints a unified diff by default; pass --in-place or --stubs to write."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Python source file(s) or directory(ies) to annotate",
    )
    parser.add_argument(
        "--default-dtype",
        default=None,
        choices=sorted(VALID_DTYPES),
        metavar="HEAD",
        help=(
            "numty dtype head to use when a parameter's dtype is not observed "
            "from call sites (e.g. F64, F32, I64, Floating)"
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="write inferred annotations back to the source files (default: print unified diff)",
    )
    parser.add_argument(
        "--stubs",
        default=None,
        metavar="DIR",
        help="write inferred .pyi stub files under DIR instead of modifying .py files",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="replace bare unshaped annotations (np.ndarray, NDArray[...], LooseArray) with shaped heads",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=3,
        metavar="N",
        help="maximum fixed-point inference rounds for multi-file repos (default: 3)",
    )
    parser.add_argument(
        "--no-harvest",
        action="store_true",
        help="skip mypy cross-file call-site harvesting (fast AST-only pass)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="run mypy with numty_plugin on the inferred output to verify it checks clean",
    )
    parser.add_argument(
        "--rollback",
        action="store_true",
        help=(
            "with --verify (or implied), roll back only functions whose inferred "
            "annotations introduce new mypy errors and report them as suspects"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit the inferred signatures and guard notes as JSON instead of a diff",
    )
    parser.add_argument(
        "--show-guards",
        action="store_true",
        help="print residual size preconditions (e.g. w1 >= 2, d %% 4 == 0) to stderr",
    )
    return parser


def verify_source(
    source_text: str,
    *,
    filename: str = "inferred.py",
    cache_dir: str | None = None,
) -> tuple[bool, str]:
    """Run ``mypy`` with ``numty_plugin`` on ``source_text`` in a temp directory.

    Returns ``(ok, combined_output)``.
    """
    with tempfile.TemporaryDirectory(prefix="numty-infer-verify-") as tmpdir:
        tmp = Path(tmpdir)
        target = tmp / Path(filename).name
        target.write_text(source_text, encoding="utf-8")
        cfg = tmp / "mypy.ini"
        cfg.write_text(
            "[mypy]\nplugins = numty_plugin\nallow_redefinition = True\n",
            encoding="utf-8",
        )
        cdir = cache_dir
        if cdir is None:
            dest = tmp / "cache"
            seed = os.environ.get("NUMTY_INFER_SEED_CACHE")
            if seed and Path(seed).is_dir():
                shutil.copytree(seed, dest, dirs_exist_ok=True)
            cdir = str(dest)
        env = dict(os.environ)
        env.pop("NUMTY_DEBUG", None)
        env.pop("NUMTY_INFER_EXPORT", None)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(cfg),
                "--cache-dir",
                cdir,
                "--no-error-summary",
                str(target),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode == 0, output


def _single_file_fast(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Fast single-file path when no cross-file harvest or rollback is needed."""
    from . import infer_source, render_stub

    src_path = Path(args.paths[0])
    try:
        src, encoding = read_source(src_path)
        result = infer_source(
            src,
            default_dtype=args.default_dtype,
            filename=str(src_path),
            refine=args.refine,
        )
    except OSError as exc:
        parser.exit(2, f"{parser.prog}: error: {src_path}: {exc.strerror or exc}\n")
    except UnicodeDecodeError as exc:
        parser.exit(2, f"{parser.prog}: error: {src_path}: cannot decode: {exc.reason}\n")
    except SyntaxError as exc:
        where = f"{src_path}:{exc.lineno}" if exc.lineno else str(src_path)
        parser.exit(2, f"{parser.prog}: error: {where}: syntax error: {exc.msg}\n")

    for warning in result.warnings:
        print(f"{src_path}: {warning}", file=sys.stderr)

    if args.show_guards:
        for fn in result.functions:
            if fn.guard_notes:
                joined = "; ".join(fn.guard_notes)
                print(f"{src_path}:{fn.lineno}: note: {fn.qualname} requires {joined}", file=sys.stderr)
            if fn.skipped_reason:
                print(f"{src_path}:{fn.lineno}: note: skipped {fn.qualname}: {fn.skipped_reason}", file=sys.stderr)

    if args.verify and result.diff:
        ok, output = verify_source(result.source_out, filename=str(src_path))
        if not ok:
            print(f"{src_path}: verification failed (file not modified):", file=sys.stderr)
            if output:
                sys.stderr.write(output)
            return 1

    if args.stubs is not None:
        stub = render_stub(src, result.functions)
        if stub:
            stub_dir = Path(args.stubs)
            stub_dir.mkdir(parents=True, exist_ok=True)
            (stub_dir / f"{src_path.stem}.pyi").write_text(stub, encoding="utf-8")
        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.in_place and result.diff:
        try:
            src_path.write_bytes(result.source_out.encode(encoding))
        except OSError as exc:
            parser.exit(2, f"{parser.prog}: error: {src_path}: {exc.strerror or exc}\n")

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if not args.in_place and result.diff:
        sys.stdout.write(result.diff)
    return 0


def main(argv: list[str] | None = None) -> int:
    from . import infer_repo

    parser = _build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv[1:])

    if args.in_place and args.stubs is not None:
        parser.exit(2, f"{parser.prog}: error: --in-place and --stubs cannot be used together\n")

    # Single-file fast path (preserves PR 1 single-file JSON schema and speed)
    # when given one regular file without --rollback.
    is_single_file = len(args.paths) == 1 and Path(args.paths[0]).is_file()
    if is_single_file and not args.rollback:
        return _single_file_fast(args, parser)

    try:
        repo_res = infer_repo(
            args.paths,
            default_dtype=args.default_dtype,
            max_rounds=args.max_rounds,
            refine=args.refine,
            verify=args.verify,
            rollback=args.rollback,
            harvest=not args.no_harvest,
        )
    except OSError as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    except UnicodeDecodeError as exc:
        parser.exit(2, f"{parser.prog}: error: cannot decode: {exc.reason}\n")
    except SyntaxError as exc:
        where = f"{exc.filename}:{exc.lineno}" if exc.filename and exc.lineno else "<input>"
        parser.exit(2, f"{parser.prog}: error: {where}: syntax error: {exc.msg}\n")

    for p, res in sorted(repo_res.files.items(), key=lambda kv: str(kv[0])):
        rel = p.resolve().relative_to(repo_res.repo_root.resolve()).as_posix()
        for warning in res.warnings:
            print(f"{rel}: {warning}", file=sys.stderr)
        if args.show_guards:
            for fn in res.functions:
                if fn.guard_notes:
                    joined = "; ".join(fn.guard_notes)
                    print(f"{rel}:{fn.lineno}: note: {fn.qualname} requires {joined}", file=sys.stderr)
                if fn.skipped_reason:
                    print(f"{rel}:{fn.lineno}: note: skipped {fn.qualname}: {fn.skipped_reason}", file=sys.stderr)

    for rb in repo_res.rolled_back:
        print(
            f"{rb.rel_path}: rolled back {rb.qualname} (surfaced diagnostic):",
            file=sys.stderr,
        )
        for diag in rb.diagnostics:
            print(f"  {diag}", file=sys.stderr)

    if args.verify and repo_res.verified is False:
        print("numty_infer: verification failed (files not modified):", file=sys.stderr)
        for d in repo_res.verify_diagnostics:
            print(d.raw, file=sys.stderr)
        return 1

    if args.stubs is not None:
        stub_root = Path(args.stubs)
        for p, stub_text in sorted(repo_res.stubs.items(), key=lambda kv: str(kv[0])):
            rel = p.resolve().relative_to(repo_res.repo_root.resolve()).with_suffix(".pyi")
            dest = stub_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(stub_text, encoding="utf-8")
        if args.as_json:
            print(json.dumps(repo_res.to_dict(), indent=2))
        return 0

    if args.in_place:
        for p in repo_res.changed_files:
            res = repo_res.files[p]
            enc = repo_res.encodings[p]
            try:
                p.write_bytes(res.source_out.encode(enc))
            except OSError as exc:
                parser.exit(2, f"{parser.prog}: error: {p}: {exc.strerror or exc}\n")

    if args.as_json:
        print(json.dumps(repo_res.to_dict(), indent=2))
        return 0

    if not args.in_place and repo_res.combined_diff:
        sys.stdout.write(repo_res.combined_diff)
    return 0
