"""Symbolic dim algebra, and numty's naming of unknown sizes.

The forms and their arithmetic are `shaperules.forms`: the same algebra,
with no mypy in it, that other clients of the shape rules use. They are
re-exported here under the names the plugin has always used. What stays
in this module is numty's own: how an unknown size is named, and which
unknowns nothing may be proven from.

No mypy import, no package imports.
"""
from __future__ import annotations

import re

from shaperules.forms import DivForm as _DivForm
from shaperules.forms import LinForm as _LinForm
from shaperules.forms import MonoForm as _MonoForm
from shaperules.forms import as_product as _form_to_coeff_vars
from shaperules.forms import exact_div as _canon_div
from shaperules.forms import from_product as _coeff_vars_to_form
from shaperules.forms import from_repr as _eval_form
from shaperules.forms import lin_add as _lin_add
from shaperules.forms import lin_scale as _lin_scale
from shaperules.forms import mono_normalize as _mono_normalize
from shaperules.forms import mul as _form_mul
from shaperules.forms import never_size as _form_never_size
from shaperules.forms import provably_ne as _provably_ne

__all__ = [
    "_DivForm", "_LinForm", "_MonoForm", "_UNKNOWN_PREFIX", "_REPEATS_MARK", "_canon_div", "_coeff_vars_to_form",
    "_eval_form", "_form_has_clash", "_form_has_site_unknown", "_form_has_unknown", "_form_mul",
    "_form_never_size", "_form_to_coeff_vars", "_forms_provably_ne", "_is_own_size_fullname",
    "_is_unknown_fullname", "_lin_add", "_lin_scale", "_mono_normalize",
]

_UNKNOWN_PREFIX = "__numty_unknown__."


def _is_unknown_fullname(name: str) -> bool:
    return name.startswith(_UNKNOWN_PREFIX)


def _form_has_unknown(form: object) -> bool:
    """Whether a canonical form mentions any ?U unknown."""
    if isinstance(form, _LinForm):
        return any(_is_unknown_fullname(name) for name, _ in form.coeffs)
    if isinstance(form, _MonoForm):
        return any(_is_unknown_fullname(v) for v in form.vars)
    return False


# An unknown minted where a broadcast paired two different names (role
# "clash" in `_broadcast_result`). It marks a pairing that is right only
# when the names are equal, so a later name does not absorb it (issue 333
# keeps a name against other unknowns).
_CLASH_RE = re.compile(r"_\d+_\d+_clash_\d+$")


def _form_has_clash(form: object) -> bool:
    """Whether a canonical form mentions an unknown from a two-names broadcast."""
    if isinstance(form, _LinForm):
        names = [name for name, _ in form.coeffs]
    elif isinstance(form, _MonoForm):
        names = list(form.vars)
    else:
        return False
    return any(_is_unknown_fullname(n) and _CLASH_RE.search(n) is not None for n in names)


# A selection count (`x[keep]`, one per mask variable, issue 288) and the
# size a call chose for a name only its return declares (`?K@line`,
# issue 307): unknowns that are sizes of their own.
_OWN_SIZE_MARKS = (".maskcount_", ".ownsize_")
# On one minted where it can stand for several sizes: a call in a loop or
# a comprehension, a mask variable bound in a loop (issue 328).
_REPEATS_MARK = ".repeats"


def _is_own_size_fullname(name: str) -> bool:
    """An own size that is one size on every use, like a name."""
    return (
        _is_unknown_fullname(name)
        and any(mark in name for mark in _OWN_SIZE_MARKS)
        and not name.endswith(_REPEATS_MARK)
    )


def _form_has_site_unknown(form: object) -> bool:
    """Whether a form mentions an unknown that is not one size on every use.

    A site unknown (`?U@14`) is named after the line that minted it, and
    one site can stand for several sizes (the items of a comprehension),
    so nothing is proved from it; so is an own size minted in a loop or
    a comprehension. Any other own size is one size, like a name.
    """
    if isinstance(form, _LinForm):
        return any(_is_unknown_fullname(name) and not _is_own_size_fullname(name) for name, _ in form.coeffs)
    if isinstance(form, _MonoForm):
        return any(_is_unknown_fullname(v) and not _is_own_size_fullname(v) for v in form.vars)
    return False


def _forms_provably_ne(fa: object, fb: object, nonzero: bool = False) -> bool:
    """Provably-unequal forms: `shaperules.forms.provably_ne`, with numty's unknowns.

    `N+1` vs `N` and `N+2` vs `N` can never be equal, and neither can
    same-division plus diffs (`N//2+1` vs `N//2`). Different vars, divs
    vs linears or site unknowns stay unprovable (issue #56). A selection
    count or a size a call chose is one size, so `?K-1` vs `?K-2` is
    provably unequal like `N-1` vs `N-2` (issue 328).

    Coefficient diffs (`2*N` vs `N`) are equal exactly when a variable
    is 0, so they count only under `nonzero=True`, which reshape passes
    because its literal-factor check already reads totals up to a zero
    factor (issues #63, #137).

    The proof itself is shaperules'. What numty adds is the rule for its
    own names: nothing is proven from a site unknown.
    """
    if fa is None or fb is None:
        return False
    if _form_has_site_unknown(fa) or _form_has_site_unknown(fb):
        return False
    return _provably_ne(fa, fb, nonzero)
