"""numty's side of the size algebra: what it asks of a form, and its unknowns.

A size that is a formula is a `shaperules.forms.PolyForm`: a polynomial
with integer coefficients over names and floored divisions (`2*N+3`,
`M*N+M`, `N//2+1`). The arithmetic is `shaperules.forms` (`add`, `sub`,
`scale`, `mul`, `floor_div`, `exact_div`, `substitute`, `provably_ne`),
which the plugin calls directly. A form is always in its one spelling,
so equal sizes compare equal with `==`.

What stays here is numty's own:

- the questions about a form that the rules ask and shaperules has no
  function for: whether it is linear in names and with what
  coefficients, whether it is one name times a constant, whether it has
  a division in it;
- how an unknown size is named, and which unknowns nothing may be
  proven from.

No mypy import, no package imports.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping

from shaperules import forms as _sf
from shaperules.forms import Floor, PolyForm
from shaperules.forms import from_repr as _eval_form

__all__ = [
    "_REPEATS_MARK", "_UNKNOWN_PREFIX", "_eval_form", "_extreme", "_extreme_of", "_form_has_clash",
    "_form_has_floor", "_form_has_site_unknown", "_form_has_unknown", "_forms_provably_ne",
    "_is_extreme_fullname", "_is_own_size_fullname", "_is_site_unknown_fullname", "_is_unknown_fullname",
    "_linear_coeffs", "_names", "_scaled_name", "_substitute",
]


# The larger or smaller of several sizes (issue 582): `max(M, N)`, as
# `np.arange(max(m, n))` and scipy's `lfilter_zi` build. shaperules has
# no atom for it, so it is a name whose text holds its arguments
# (`__numty_max__.(<form>, <form>)`), sorted, so that equal sizes are one
# name. `_names` and `_substitute` see through it to the names it is
# made of; to shaperules it is a size like any other name.
_EXTREME_PREFIXES = {"max": "__numty_max__.", "min": "__numty_min__."}
_extremes: dict[str, tuple[str, tuple[PolyForm, ...]] | None] = {}


def _is_extreme_fullname(name: str) -> bool:
    return name.startswith(("__numty_max__.", "__numty_min__."))


def _extreme_of(name: str) -> tuple[str, tuple[PolyForm, ...]] | None:
    """`("max", args)` or `("min", args)` for a name `_extreme` made, else None."""
    if not _is_extreme_fullname(name):
        return None
    if name in _extremes:
        return _extremes[name]
    kind, _, text = name.partition("__.")
    found: tuple[str, tuple[PolyForm, ...]] | None = None
    try:
        tree = ast.parse(text, mode="eval").body
        if isinstance(tree, ast.Tuple) and len(tree.elts) >= 2:
            found = (kind[len("__numty_"):], tuple(_eval_form(elt) for elt in tree.elts))
    except (SyntaxError, ValueError):
        found = None
    _extremes[name] = found
    return found


def _at_least(a: PolyForm, b: PolyForm) -> bool:
    """Whether `a >= b` for every value of the names."""
    low = _sf.lower_bound(_sf.sub(a, b))
    return low is not None and low >= 0


def _extreme(kind: str, args: list[PolyForm]) -> PolyForm:
    """`max(*args)` (`kind` "max") or `min(*args)` as a form.

    A nested one of the same kind is spread, equal arguments are one,
    and an argument another bounds is dropped: `max(M, M+1)` is `M+1`
    and `max(3, 5)` is `5`. What is left of two or more is one name.
    """
    flat: list[PolyForm] = []
    for arg in args:
        name = _sf.as_name(arg)
        inner = _extreme_of(name) if name is not None else None
        for part in inner[1] if inner is not None and inner[0] == kind else (arg,):
            if part not in flat:
                flat.append(part)
    def beats(a: PolyForm, b: PolyForm) -> bool:
        return _at_least(a, b) if kind == "max" else _at_least(b, a)

    # An argument another beats goes; of two that beat each other (one
    # value spelled two ways), the first stays.
    kept = [
        arg
        for i, arg in enumerate(flat)
        if not any(j != i and beats(other, arg) and (j < i or not beats(arg, other)) for j, other in enumerate(flat))
    ]
    if len(kept) == 1:
        return kept[0]
    kept.sort(key=repr)
    name = f"{_EXTREME_PREFIXES[kind]}{tuple(kept)!r}"
    _extremes[name] = (kind, tuple(kept))
    return _sf.atom(name)


def _names(form: object) -> tuple[str, ...]:
    """`shaperules.forms.names`, with a `max` or `min` read as the names in its arguments."""
    found: set[str] = set()
    for name in _sf.names(form):
        inner = _extreme_of(name)
        if inner is None:
            found.add(name)
        else:
            for arg in inner[1]:
                found.update(_names(arg))
    return tuple(sorted(found))


def _substitute(form: PolyForm, values: Mapping[str, int | PolyForm]) -> PolyForm:
    """`shaperules.forms.substitute`, into the arguments of a `max` or `min` too."""
    extra: dict[str, int | PolyForm] = {}
    for name in _sf.names(form):
        inner = _extreme_of(name)
        if inner is not None and name not in values:
            kind, args = inner
            if any(n in values for arg in args for n in _names(arg)):
                extra[name] = _extreme(kind, [_substitute(arg, values) for arg in args])
    return _sf.substitute(form, {**values, **extra} if extra else values)


def _linear_coeffs(form: PolyForm) -> dict[str, int] | None:
    """The coefficient of each name in a form linear in names, else None.

    `2*N-M+3` gives `{N: 2, M: -1}` (the constant is `forms.constant`),
    a constant gives `{}`, and a product of names or a division gives
    None.
    """
    coeffs: dict[str, int] = {}
    for mono, coeff in form.terms:
        if not mono:
            continue
        if len(mono) != 1 or not isinstance(mono[0], str) or _is_extreme_fullname(mono[0]):
            return None
        coeffs[mono[0]] = coeff
    return coeffs


def _scaled_name(form: PolyForm) -> tuple[str, int] | None:
    """`(name, coefficient)` for a form that is one name times a constant, plus a constant.

    `2*N+3` gives `(N, 2)`; `N+M`, `M*N` and `5` give None.
    """
    coeffs = _linear_coeffs(form)
    if coeffs is None or len(coeffs) != 1:
        return None
    ((name, coeff),) = coeffs.items()
    return name, coeff


def _form_has_floor(form: PolyForm) -> bool:
    """Whether a form has a floored division in it (`N//2+1`, `M*(N//2)`)."""
    return any(isinstance(atom, Floor) for mono, _ in form.terms for atom in mono)


_UNKNOWN_PREFIX = "__numty_unknown__."


def _is_unknown_fullname(name: str) -> bool:
    return name.startswith(_UNKNOWN_PREFIX)


def _form_has_unknown(form: object) -> bool:
    """Whether a form mentions any ?U unknown, inside a division too."""
    return any(_is_unknown_fullname(name) for name in _names(form))


# An unknown minted where a broadcast paired two different names (role
# "clash" in `_broadcast_result`). It marks a pairing that is right only
# when the names are equal, so a later name does not absorb it (issue 333
# keeps a name against other unknowns).
_CLASH_RE = re.compile(r"_\d+_\d+_clash_\d+$")


def _form_has_clash(form: object) -> bool:
    """Whether a form mentions an unknown from a two-names broadcast."""
    return any(_is_unknown_fullname(n) and _CLASH_RE.search(n) is not None for n in _names(form))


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


def _is_site_unknown_fullname(name: str) -> bool:
    """An unknown that can stand for several sizes: a site unknown, or an own size minted in a loop."""
    return _is_unknown_fullname(name) and not _is_own_size_fullname(name)


def _form_has_site_unknown(form: object) -> bool:
    """Whether a form mentions an unknown that is not one size on every use.

    A site unknown (`?U@14`) is named after the line that minted it, and
    one site can stand for several sizes (the items of a comprehension),
    so nothing is proved from it; so is an own size minted in a loop or
    a comprehension. Any other own size is one size, like a name.
    """
    return any(_is_site_unknown_fullname(n) for n in _names(form))


def _forms_provably_ne(fa: object, fb: object, nonzero: bool = False) -> bool:
    """Provably-unequal sizes: `shaperules.forms.provably_ne`, with numty's unknowns.

    `N+1` vs `N` and `N+2` vs `N` can never be equal, and neither can
    same-division plus diffs (`N//2+1` vs `N//2`). Different names, or a
    size with a site unknown, stay unprovable (issue #56). A selection
    count or a size a call chose is one size, so `?K-1` vs `?K-2` is
    provably unequal like `N-1` vs `N-2` (issue 328).

    Coefficient diffs (`2*N` vs `N`) are equal exactly when a name is 0,
    so they count only under `nonzero=True`, which reshape passes because
    its literal-factor check already reads totals up to a zero factor
    (issues #63, #137).
    """
    return _sf.provably_ne(fa, fb, nonzero, is_wild=_is_wild)


def _is_wild(name: str) -> bool:
    """A site unknown, or a `max` or `min` of one."""
    inner = _extreme_of(name)
    if inner is None:
        return _is_site_unknown_fullname(name)
    return any(_is_site_unknown_fullname(n) for arg in inner[1] for n in _names(arg))
