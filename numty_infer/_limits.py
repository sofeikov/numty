"""Centralized ceilings for ``numty_infer`` and ``numty_codmod``."""
from __future__ import annotations

import ast

import shaperules as sr

MAX_CHAIN_STEPS: int = sr.chains.MAX_CHAIN_STEPS  # 256
MAX_FACTS: int = sr.facts.MAX_FACTS  # 128

MAX_RANK = 32
MAX_PARAMS = 32
MAX_FUNC_STMTS = 300

MAX_INLINE_DEPTH = 4
MAX_INLINED_STEPS = 256

MAX_CASES = 64
MAX_FACTORS = 8
MAX_SPLITS = 5
MAX_REEXPORTS = 10

MAX_SEQUENTIAL_LAYERS = 64
MAX_LAYER_PARAM = 1024
MAX_HARVEST_CALLS_PER_FUNC = 256


def exceeds_func_stmts(fn: ast.AST) -> bool:
    """Return True if ``fn`` contains more than ``MAX_FUNC_STMTS`` statements."""
    count = 0
    for node in ast.walk(fn):
        if node is not fn and isinstance(node, ast.stmt):
            count += 1
            if count > MAX_FUNC_STMTS:
                return True
    return False


def facts_count(facts: sr.Facts) -> int:
    """Number of stated facts held in ``facts``."""
    return len(getattr(facts, "_stated", ()))


def facts_error_reason(exc: Exception) -> str:
    """Format a non-contradiction ``Facts`` update error as an incomplete reason."""
    if isinstance(exc, ValueError) and "at most" in str(exc):
        return f"facts exceeded limit {MAX_FACTS}"
    return f"facts update failed: {exc}"
