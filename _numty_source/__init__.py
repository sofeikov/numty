"""Shared source-span splicing and AST/import helpers for numty's rewrite tools.

Used by ``numty_convert``, ``numty_codmod`` and ``numty_infer`` so every
rewriter preserves comments, pragmas, blank lines, encoding and line
endings byte for byte outside the exact spans it edits.
"""
from __future__ import annotations

import argparse
import ast
import io
import sys
import tokenize
from collections.abc import Callable
from pathlib import Path


class Source:
    """Source text with ast positions mapped to string offsets.

    ast columns are UTF-8 byte offsets into a line; lines split on
    ``\\n``, ``\\r\\n`` and ``\\r`` only, exactly like the tokenizer.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = io.StringIO(text, newline="").readlines()
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))

    def offset(self, lineno: int, col: int) -> int:
        if lineno > len(self.lines):
            return len(self.text)
        line = self.lines[lineno - 1]
        return self.starts[lineno - 1] + len(
            line.encode("utf-8")[:col].decode("utf-8")
        )

    def span(self, node: ast.AST) -> tuple[int, int]:
        end_lineno = getattr(node, "end_lineno")
        end_col = getattr(node, "end_col_offset")
        return (
            self.offset(getattr(node, "lineno"), getattr(node, "col_offset")),
            self.offset(end_lineno, end_col),
        )

    def segment(self, node: ast.AST) -> str:
        start, end = self.span(node)
        return self.text[start:end]

    def newline(self) -> str:
        """The file's own line terminator (first one seen)."""
        for line in self.lines:
            stripped = line.rstrip("\r\n")
            if stripped != line:
                return line[len(stripped):]
        return "\n"


Edit = tuple[int, int, str]


def splice(text: str, edits: list[Edit]) -> str:
    """Replace each ``text[start:end]`` with its replacement.

    Edits must not overlap; insertions (``start == end``) at the same
    offset land in the order given.
    """
    out: list[str] = []
    pos = 0
    for start, end, repl in sorted(edits, key=lambda e: (e[0], e[1])):
        if start < pos:
            raise ValueError(f"overlapping edits at offset {start}")
        out.append(text[pos:start])
        out.append(repl)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def read_source(path: str | Path) -> tuple[str, str]:
    """(text, encoding) of a Python file; newlines stay untranslated."""
    data = Path(path).read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding), encoding


def numpy_alias(tree: ast.Module) -> str | None:
    """The `np` in `import numpy as np` (or `numpy` for plain import)."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "numpy":
                    return a.asname or "numpy"
    return None


def jax_numpy_alias(tree: ast.Module) -> str | None:
    """The `jnp` in `import jax.numpy as jnp` or `from jax import numpy as jnp`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "jax.numpy":
                    return a.asname or "jax.numpy"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "jax":
            for a in node.names:
                if a.name == "numpy":
                    return a.asname or "numpy"
    return None


def jax_alias(tree: ast.Module) -> str | None:
    """The `jax` in `import jax [as ...]`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "jax":
                    return a.asname or "jax"
                if a.name.startswith("jax.") and a.asname is None:
                    return "jax"
    return None


def mlx_alias(tree: ast.Module) -> str | None:
    """The `mx` in `import mlx.core as mx` or `from mlx import core as mx`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "mlx.core":
                    return a.asname or "mlx.core"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "mlx":
            for a in node.names:
                if a.name == "core":
                    return a.asname or "core"
    return None


def mlx_nn_alias(tree: ast.Module) -> str | None:
    """The `nn` in `import mlx.nn as nn` or `from mlx import nn`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "mlx.nn":
                    return a.asname or "mlx.nn"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "mlx":
            for a in node.names:
                if a.name == "nn":
                    return a.asname or "nn"
    return None


def array_api_strict_alias(tree: ast.Module) -> str | None:
    """The `xp` in `import array_api_strict as xp`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "array_api_strict":
                    return a.asname or a.name
    return None


def array_api_namespace_names(tree: ast.Module) -> frozenset[str]:
    """How a file writes `numty.array_api.Namespace`, one under `if TYPE_CHECKING:` included."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(f"{a.asname or a.name}.Namespace" for a in node.names if a.name == "numty.array_api")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "numty.array_api":
                names.update(a.asname or a.name for a in node.names if a.name == "Namespace")
            elif node.module == "numty":
                names.update(f"{a.asname or a.name}.Namespace" for a in node.names if a.name == "array_api")
    return frozenset(names)


def torch_alias(tree: ast.Module) -> str | None:
    """The `torch` in `import torch [as ...]`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "torch":
                    return a.asname or "torch"
                if a.name.startswith("torch.") and a.asname is None:
                    return "torch"
    return None


def torch_functional_alias(tree: ast.Module) -> str | None:
    """The `F` in `import torch.nn.functional as F` or `from torch.nn import functional as F`."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "torch.nn.functional":
                    return a.asname or "torch.nn.functional"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "torch.nn":
            for a in node.names:
                if a.name == "functional":
                    return a.asname or "functional"
    return None


def import_insert_position(
    tree: ast.Module, source: Source, first_edited_lineno: int
) -> tuple[int, list[ast.Import | ast.ImportFrom]]:
    """Offset where new top-level imports belong, and preceding imports.

    Places new imports right after the last top-level import before the
    first edited statement (keeping module docstrings, ``from __future__``
    imports, and any pre-import setup ahead of them), or just above that
    statement when no import precedes it.
    """
    body = tree.body
    first_idx = 0
    for i, stmt in enumerate(body):
        end = stmt.end_lineno or stmt.lineno
        if stmt.lineno <= first_edited_lineno <= end:
            first_idx = i
            break
    before = body[:first_idx]
    imports = [s for s in before if isinstance(s, (ast.Import, ast.ImportFrom))]
    if imports:
        last = imports[-1]
        return source.starts[last.end_lineno or last.lineno], imports
    stmt = body[first_idx]
    top = min([stmt.lineno] + [d.lineno for d in getattr(stmt, "decorator_list", [])])
    return source.starts[top - 1], imports


def imported_names(
    imports: list[ast.Import | ast.ImportFrom], module: str
) -> set[str]:
    """Names already imported unaliased from ``module`` in ``imports``."""
    return {
        a.name
        for s in imports
        if isinstance(s, ast.ImportFrom) and s.module == module and s.level == 0
        for a in s.names
        if a.asname is None or a.asname == a.name
    }


def run_cli(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    transform: Callable[[str], tuple[str, list[str]]],
) -> int:
    """Read ``args.src``, transform, write ``args.dst`` or stdout.

    I/O, decoding and syntax errors print one ``prog: error: ...`` line
    and exit 2 instead of a traceback.
    """
    src_path: str = args.src
    try:
        src, encoding = read_source(src_path)
        out, warnings = transform(src)
    except OSError as exc:
        parser.exit(2, f"{parser.prog}: error: {src_path}: {exc.strerror or exc}\n")
    except UnicodeDecodeError as exc:
        parser.exit(2, f"{parser.prog}: error: {src_path}: cannot decode: {exc.reason}\n")
    except SyntaxError as exc:
        where = f"{src_path}:{exc.lineno}" if exc.lineno else src_path
        parser.exit(2, f"{parser.prog}: error: {where}: syntax error: {exc.msg}\n")
    for warning in warnings:
        print(f"{src_path}: {warning}", file=sys.stderr)
    if args.dst is None:
        sys.stdout.write(out)
        return 0
    try:
        Path(args.dst).write_bytes(out.encode(encoding))
    except OSError as exc:
        parser.exit(2, f"{parser.prog}: error: {args.dst}: {exc.strerror or exc}\n")
    return 0
