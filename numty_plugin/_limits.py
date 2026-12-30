"""Shared envelope limits aligned with shaperules 0.26.0.

No mypy import, no package imports.
"""
from __future__ import annotations

from shaperules import forms as _sf
from shaperules.forms import Floor, PolyForm

MAX_RANK = 32
MAX_KEY = 32
MAX_OPERANDS = 32

AXIS_LIMIT = 1024
SIZE_LIMIT = 10**15
CONTROL_LIMIT = 10**9

MAX_UNION_MEMBERS = 16
MAX_EXTREME_ARGS = 8
MAX_EXTREME_DEPTH = 4
MAX_NEVER_SIZE_BRANCHES = 64
MAX_FOLD_DEPTH = 32
MAX_SITE_TESTS = 128
MAX_FUNC_STMTS = 500
MAX_EINSUM_SUBSCRIPTS = 256
MAX_SEQUENTIAL_LAYERS = 64
MAX_LAYER_PARAM = 1024
CACHE_MAXSIZE = 4096


def form_within_envelope(form: PolyForm) -> bool:
    """Return True if `form` stays within shaperules and plugin size limits."""
    if len(form.terms) > _sf.MAX_TERMS or not _sf.within(form):
        return False
    for mono, coeff in form.terms:
        if abs(coeff) > SIZE_LIMIT:
            return False
        for atom in mono:
            if isinstance(atom, Floor):
                if abs(atom.div) > SIZE_LIMIT or not form_within_envelope(atom.inner):
                    return False
    return True
