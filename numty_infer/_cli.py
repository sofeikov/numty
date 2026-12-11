"""CLI entrypoint for ``python -m numty_infer``."""
from __future__ import annotations

import argparse
import json
import os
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
            "functions using shaperules.requires. Prints a unified diff by "
            "default; pass --in-place to update the file."
        ),
    )
    parser.add_argument(
        "src",
        help="Python source file to annotate",
    )
    parser.add_argument(
        "--default-dtype",
        default=None,
        choices=sorted(VALID_DTYPES),
        metavar="HEAD",
        help=(
            "numty dtype head to use when a parameter's dtype is not observed "
            "from same-file call sites (e.g. F64, F32, I64, Floating)"
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="write inferred annotations back to the file (default: print unified diff)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="run mypy with numty_plugin on the inferred output to verify it checks clean",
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
        cdir = cache_dir or str(tmp / "cache")
        env = dict(os.environ)
        env.pop("NUMTY_DEBUG", None)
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


def main(argv: list[str] | None = None) -> int:
    from . import infer_source

    parser = _build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv[1:])
    src_path = Path(args.src)
    try:
        src, encoding = read_source(src_path)
        result = infer_source(src, default_dtype=args.default_dtype, filename=str(src_path))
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

    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.in_place:
        if result.diff:
            try:
                src_path.write_bytes(result.source_out.encode(encoding))
            except OSError as exc:
                parser.exit(2, f"{parser.prog}: error: {src_path}: {exc.strerror or exc}\n")
        return 0

    if result.diff:
        sys.stdout.write(result.diff)
    return 0
