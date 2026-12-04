"""Symbolic dim algebra, and numty's naming of unknown sizes.

The algebra is `shaperules.forms`: every size that is a formula is a
`PolyForm`, a polynomial over names and floored divisions, with the
arithmetic other clients of the shape rules use. The plugin reads a
polynomial through three views, the shapes most of its rules handle:

- `LinForm(coeffs, const)`: a sum of names with coefficients, plus a
  constant (`2*N+3`, `N-M`, `6`).
- `MonoForm(coeff, vars)`: one product of two or more names (`M*N`).
- `DivForm(inner, div, plus)`: a linear dividend divided by an integer,
  rounded down, plus a constant (`(N+1)//2+3`).

`_view` gives one of these, or the `PolyForm` itself for any other size
(a sum of products, `M*N+M`). The views are read-only: the arithmetic
below takes views or polynomials and gives a view where one fits, so a
rule that knows only the views passes a sum of products by as a size it
proves nothing about. Their `repr` is the spelling `from_repr` reads
back. What stays in this module is numty's own: the views, how an
unknown size is named, and which unknowns nothing may be proven from.

No mypy import, no package imports.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import NamedTuple, overload

from shaperules import forms as _sf
from shaperules.forms import Floor as _Floor
from shaperules.forms import PolyForm as _PolyForm


class LinForm(NamedTuple):
    """A linear size: `sum(coeff * name) + const`, coefficients sorted by name, none 0."""

    coeffs: tuple[tuple[str, int], ...]
    const: int


class MonoForm(NamedTuple):
    """One product of two or more names: `coeff * prod(vars)`, names sorted."""

    coeff: int
    vars: tuple[str, ...]


class DivForm(NamedTuple):
    """A floored division of a linear size, plus a constant: `inner // div + plus`."""

    inner: LinForm
    div: int
    plus: int


_LinForm = LinForm
_MonoForm = MonoForm
_DivForm = DivForm
_View = LinForm | MonoForm | DivForm
_AnyForm = LinForm | MonoForm | DivForm | _PolyForm


def _poly(form: object) -> _PolyForm:
    """A view, a polynomial or an integer as the polynomial it stands for."""
    if isinstance(form, _PolyForm):
        return form
    if isinstance(form, int) and not isinstance(form, bool):
        return _sf.const(form)
    if isinstance(form, LinForm):
        out = _sf.const(form.const)
        for name, coeff in form.coeffs:
            out = _sf.add(out, _sf.scale(_sf.atom(name), coeff))
        return out
    if isinstance(form, MonoForm):
        out = _sf.const(form.coeff)
        for name in form.vars:
            out = _sf.mul(out, _sf.atom(name))
        return out
    if isinstance(form, DivForm):
        return _sf.add(_sf.floor_div(_poly(form.inner), form.div), _sf.const(form.plus))
    raise TypeError(f"not a size form: {form!r}")


def _linear(poly: _PolyForm) -> LinForm | None:
    """A polynomial with no product and no division as a `LinForm`, else None."""
    coeffs: list[tuple[str, int]] = []
    const = 0
    for mono, coeff in poly.terms:
        if not mono:
            const += coeff
        elif len(mono) == 1 and isinstance(mono[0], str):
            coeffs.append((mono[0], coeff))
        else:
            return None
    return LinForm(tuple(sorted(coeffs)), const)


def _view(poly: _PolyForm) -> _AnyForm:
    """The view of a polynomial (see the module docstring), else the polynomial."""
    linear = _linear(poly)
    if linear is not None:
        return linear
    terms = poly.terms
    if len(terms) == 1:
        mono, coeff = terms[0]
        names = tuple(sorted(a for a in mono if isinstance(a, str)))
        if len(names) == len(mono) >= 2:
            return MonoForm(coeff, names)
    floors = [(mono, c) for mono, c in terms if mono]
    if len(floors) == 1:
        (mono, coeff), = floors
        atom = mono[0]
        if coeff == 1 and len(mono) == 1 and isinstance(atom, _Floor):
            inner = _linear(atom.inner)
            if inner is not None:
                return DivForm(inner, atom.div, sum(c for m, c in terms if not m))
    return poly


def _as_view(form: object) -> _AnyForm:
    """A form in its one spelling, as a view where one fits.

    A view built by hand (`DivForm(inner, 2, 0)` with a negative
    coefficient in `inner`) is put in the spelling `_view` gives the
    same size, so the two compare equal and name one variable.
    """
    return _view(_poly(form))


def _form_names(form: object) -> tuple[str, ...]:
    """The names a form mentions, inside a division too."""
    if isinstance(form, LinForm):
        return tuple(name for name, _ in form.coeffs)
    if isinstance(form, MonoForm):
        return form.vars
    if isinstance(form, (DivForm, _PolyForm)):
        return _sf.names(_poly(form))
    return ()


@overload
def _lin_add(a: LinForm, b: LinForm) -> LinForm: ...
@overload
def _lin_add(a: object, b: object) -> _AnyForm: ...
def _lin_add(a: object, b: object) -> _AnyForm:
    """The sum of two forms: a `LinForm` for two `LinForm`s."""
    return _view(_sf.add(_poly(a), _poly(b)))


@overload
def _lin_scale(form: LinForm, c: int) -> LinForm: ...
@overload
def _lin_scale(form: object, c: int) -> _AnyForm: ...
def _lin_scale(form: object, c: int) -> _AnyForm:
    """A form times an integer: a `LinForm` for a `LinForm`."""
    return _view(_sf.scale(_poly(form), c))


def _form_mul(a: object, b: object) -> _AnyForm:
    """The product of two forms: a sum of products is a `PolyForm`."""
    return _view(_sf.mul(_poly(a), _poly(b)))


def _canon_div(numer: object, denom: object) -> _AnyForm | None:
    """`numer / denom` when the quotient is a form, else None."""
    out = _sf.exact_div(_poly(numer), _poly(denom))
    return None if out is None else _view(out)


def _eval_form(text: str | ast.AST) -> _AnyForm:
    """A form read back from its `repr` (a view's or a polynomial's)."""
    return _view(_sf.from_repr(text))


def _form_never_size(form: object) -> bool:
    """Whether a form is negative for every assignment of its names."""
    return _sf.never_size(_poly(form))


def _provably_ne(fa: object, fb: object, nonzero: bool = False) -> bool:
    """`shaperules.forms.provably_ne` over views, polynomials and integers."""
    if fa is None or fb is None:
        return False
    return _sf.provably_ne(_poly(fa), _poly(fb), nonzero)


def _mono_normalize(coeff: int, vars: tuple[str, ...]) -> MonoForm:
    """A product of names in its one spelling: names sorted, zero collapsed."""
    if coeff == 0:
        return MonoForm(0, ())
    return MonoForm(coeff, tuple(sorted(vars)))


def _form_to_coeff_vars(form: object) -> tuple[int, tuple[str, ...]] | None:
    """A form read as one product `(coefficient, names)`, None for a sum."""
    if isinstance(form, MonoForm):
        return form.coeff, form.vars
    if isinstance(form, LinForm):
        if not form.coeffs:
            return form.const, ()
        if len(form.coeffs) == 1 and form.const == 0:
            name, c = form.coeffs[0]
            return c, (name,)
    return None


def _coeff_vars_to_form(coeff: int, vars: tuple[str, ...]) -> LinForm | MonoForm:
    """The view of one product: a `LinForm` for fewer than two names."""
    if coeff == 0:
        return LinForm((), 0)
    if len(vars) <= 1:
        return LinForm((), coeff) if not vars else LinForm(((vars[0], coeff),), 0)
    return _mono_normalize(coeff, vars)


def _format_poly(form: _PolyForm, display: Callable[[str], str]) -> str:
    """A polynomial printed with numty's display names."""
    return _sf.format_form(form, display)


__all__ = [
    "DivForm", "LinForm", "MonoForm", "_AnyForm", "_DivForm", "_Floor", "_LinForm", "_MonoForm", "_PolyForm",
    "_UNKNOWN_PREFIX", "_REPEATS_MARK", "_View", "_as_view", "_canon_div", "_coeff_vars_to_form", "_eval_form",
    "_form_has_clash", "_form_has_site_unknown", "_form_has_unknown", "_form_mul", "_form_names",
    "_form_never_size", "_form_to_coeff_vars", "_format_poly", "_forms_provably_ne", "_is_own_size_fullname",
    "_is_unknown_fullname", "_lin_add", "_lin_scale", "_mono_normalize", "_poly", "_provably_ne", "_view",
]

_UNKNOWN_PREFIX = "__numty_unknown__."


def _is_unknown_fullname(name: str) -> bool:
    return name.startswith(_UNKNOWN_PREFIX)


def _form_has_unknown(form: object) -> bool:
    """Whether a canonical form mentions any ?U unknown."""
    if isinstance(form, DivForm):
        return False
    return any(_is_unknown_fullname(name) for name in _form_names(form))


# An unknown minted where a broadcast paired two different names (role
# "clash" in `_broadcast_result`). It marks a pairing that is right only
# when the names are equal, so a later name does not absorb it (issue 333
# keeps a name against other unknowns).
_CLASH_RE = re.compile(r"_\d+_\d+_clash_\d+$")


def _form_has_clash(form: object) -> bool:
    """Whether a canonical form mentions an unknown from a two-names broadcast."""
    if isinstance(form, DivForm):
        return False
    return any(_is_unknown_fullname(n) and _CLASH_RE.search(n) is not None for n in _form_names(form))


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
    if isinstance(form, DivForm):
        return False
    return any(_is_unknown_fullname(n) and not _is_own_size_fullname(n) for n in _form_names(form))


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
