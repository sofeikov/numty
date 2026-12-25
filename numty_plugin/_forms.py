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
from collections import Counter
from collections.abc import Callable, Mapping
from functools import cache
from itertools import product

from shaperules import Facts, dims as _sd, forms as _sf
from shaperules.forms import Floor, PolyForm
from shaperules.forms import from_repr as _eval_form

__all__ = [
    "_ANY_TIME", "_DYNAMIC_MARK", "_ONCE_MARK", "_REPEATS_MARK", "_UNKNOWN_PREFIX", "_WRITTEN_MARK", "_as_name",
    "_at_any_time",
    "_eval_form",
    "_extreme",
    "_extreme_of", "_extreme_positive",
    "_form_has_clash", "_form_has_floor", "_form_has_site_unknown", "_form_has_unknown", "_forms_never_equal",
    "_forms_provably_eq", "_forms_provably_ne",
    "_is_dynamic_fullname", "_is_extreme_fullname", "_is_own_size_fullname", "_is_rewritten_fullname",
    "_is_single_site_fullname",
    "_is_site_unknown_fullname", "_is_unknown_fullname",
    "_joined", "_linear_coeffs", "_linear_in", "_masks_in", "_names", "_never_size", "_one_mask", "_scaled_name",
    "_substitute",
]


# The larger or smaller of several sizes (issue 582): `max(M, N)`, as
# `np.arange(max(m, n))` and scipy's `lfilter_zi` build. shaperules has
# no atom for it, so it is a name whose text holds its arguments
# (`__numty_max__.(<form>, <form>)`), sorted, so that equal sizes are one
# name. `_names` and `_substitute` see through it to the names it is
# made of; to shaperules it is a size like any other name, which every
# bound it proves takes to be an integer of 0 or more. `_extreme` moves a
# shared constant out to keep it so (`max(M-1, N-1)` is `max(M, N)-1`)
# and refuses what it cannot prove (`max(M-N, N-M)`).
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


def _extreme_positive(name: str) -> bool:
    """Whether `name` is at least 1 when every real name in it is at least 1.

    A regular name is assumed >= 1 when excluding empty arrays in reshape.
    A `max`/`min` atom is shifted by +1 for each name inside it and checked
    via `lower_bound`: `max(M, N)` and `min(M, N)` are >= 1, while
    `min(M // 2, N)` can still be 0 when M = 1.
    """
    inner = _extreme_of(name)
    if inner is None:
        return True
    kind, args = inner
    lbs = []
    for arg in args:
        shift_map = {n: _sf.add(_sf.atom(n), _sf.const(1)) for n in _names(arg)}
        shifted = _substitute(arg, shift_map) if shift_map else arg
        lbs.append(_sf.lower_bound(shifted))
    if kind == "max":
        return any(lb is not None and lb >= 1 for lb in lbs)
    return all(lb is not None and lb >= 1 for lb in lbs)


def _as_name(form: PolyForm) -> str | None:
    """`shaperules.forms.as_name`, but a `max` or `min` is no name: it is a formula."""
    name = _sf.as_name(form)
    return None if name is None or _is_extreme_fullname(name) else name


def _at_least(a: PolyForm, b: PolyForm) -> bool:
    """Whether `a >= b` for every value of the names."""
    return _never_negative(_sf.sub(a, b))


@cache
def _never_negative(form: PolyForm) -> bool:
    """Whether a difference of sizes is at least 0 for every value of the names.

    `N*N + 1 - 2*N` is (issue 595): `(N-1)**2`. Past the least value of
    each term, only a form with no unknown, `max` or `min` in it.
    """
    low = _sf.lower_bound(form)
    if low is not None and low >= 0:
        return True
    return _open_to_rules(form, _form_has_unknown) and _sd.never_negative(form)


def _shifted_extreme(form: PolyForm, kind: str) -> tuple[tuple[PolyForm, ...], int] | None:
    """`(args, c)` for a form that is one `kind` atom plus the constant `c`, else None."""
    named = [(mono, coeff) for mono, coeff in form.terms if mono]
    if len(named) != 1 or named[0][1] != 1 or len(named[0][0]) != 1 or not isinstance(named[0][0][0], str):
        return None
    inner = _extreme_of(named[0][0][0])
    if inner is None or inner[0] != kind:
        return None
    return inner[1], _sf.constant(form)


def _build_extreme(kind: str, args: list[PolyForm]) -> PolyForm:
    """The atom of `args` as they stand: sorted, two or more, each already shifted."""
    args = sorted(args, key=repr)
    name = f"{_EXTREME_PREFIXES[kind]}{tuple(args)!r}"
    _extremes[name] = (kind, tuple(args))
    return _sf.atom(name)


def _extreme(kind: str, args: list[PolyForm]) -> PolyForm | None:
    """`max(*args)` (`kind` "max") or `min(*args)` as a form, or None.

    A nested one of the same kind is spread, equal arguments are one,
    and an argument another bounds is dropped: `max(M, M+1)` is `M+1`
    and `max(3, 5)` is `5`. The least constant of the arguments, `c`,
    comes out: `max(M-2, N-2)` is `max(M, N)-2`, and `max(N, 3)` stays.
    What is left of two or more is one atom, which must be at least 0
    for every value of the names, as shaperules takes every atom to be:
    for `max` one argument less `c` is, for `min` every one. Where that
    is not proven (`max(M-N, N-M)`), None.
    """
    flat: list[PolyForm] = []
    for arg in args:
        nested = _shifted_extreme(arg, kind)
        parts = [_sf.add(a, _sf.const(nested[1])) for a in nested[0]] if nested is not None else [arg]
        for part in parts:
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
    shift = min(_sf.constant(arg) for arg in kept)
    floor_ok = [_at_least(arg, _sf.const(shift)) for arg in kept]
    if not (any(floor_ok) if kind == "max" else all(floor_ok)):
        return None
    return _sf.add(_build_extreme(kind, [_sf.sub(arg, _sf.const(shift)) for arg in kept]), _sf.const(shift))


def _never_size(form: PolyForm) -> bool:
    """`shaperules.forms.never_size`, reading a `max` or `min` through its arguments.

    `min(M, 5)-10` is below 0 for every `M`, as `5-10` is: a `min` with
    a positive coefficient is the least of the forms with each argument
    in its place, so one of them below 0 is enough. A `max` there needs
    every one of them below 0, and a negative coefficient swaps the two.
    """
    if _sf.never_size(form):
        return True
    for mono, coeff in form.terms:
        if len(mono) != 1 or not isinstance(mono[0], str):
            continue
        inner = _extreme_of(mono[0])
        if inner is None or any(mono[0] in _sf.names(PolyForm(((m, 1),))) for m, _ in form.terms if m != mono):
            continue
        kind, args = inner
        rest = _sf.sub(form, PolyForm(((mono, coeff),)))
        each = [_never_size(_sf.add(rest, _sf.scale(arg, coeff))) for arg in args]
        return any(each) if (kind == "min") == (coeff > 0) else all(each)
    return False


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
                put = [_substitute(arg, values) for arg in args]
                # Sizes put in for sizes keep the atom at least 0, proven or not.
                extra[name] = _extreme(kind, put) or _build_extreme(kind, put)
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


def _linear_in(form: PolyForm, name: str) -> tuple[PolyForm, PolyForm] | None:
    """`(coef, rest)` with `form == coef*name + rest`, neither mentioning `name`, else None.

    `C*D + D + 2` in `D` is `(C + 1, 2)`. A name under a power, in a
    division or in a `max` gives None.
    """
    co = left = _sf.ZERO
    found = False
    for mono, c in form.terms:
        if mono.count(name) > 1:
            return None
        term = _sf.const(c)
        for a in mono:
            if a != name:
                term = _sf.mul(term, _sf.atom(a))
        if name in mono:
            found = True
            co = _sf.add(co, term)
        else:
            left = _sf.add(left, term)
    if not found:
        return None
    if name in _names(co) or name in _names(left):
        return None
    return co, left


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


def _first_division(form: PolyForm) -> Floor | None:
    """A division in a form whose own argument has none, of the largest divisor there, else None."""
    found: list[Floor] = []
    for mono, _ in form.terms:
        for atom in mono:
            if isinstance(atom, Floor):
                found.append(_first_division(atom.inner) or atom)
    return max(found, key=lambda atom: atom.div) if found else None


def _factors_decide(old: PolyForm | None, new: PolyForm | None) -> bool:
    """Whether two element counts with other literal factors are other counts.

    True for two counts with no division. A division hides a factor:
    `D` elements go into `(8, D//8)` whenever 8 divides `D`. So with one,
    no sizes of at least 1 may make the counts equal (`_counts_apart`).
    """
    if old is None or new is None:
        return False
    if not _form_has_floor(old) and not _form_has_floor(new):
        return True
    if new.terms and _sd.never_positive(new):
        # A size asked for is negative, and a -1 is worked out from the others.
        return False
    names = frozenset(name for name in (*_sf.names(old), *_sf.names(new)) if _extreme_positive(name))
    return _counts_apart(old, new, names)


# How many remainders `_counts_apart` tries for one pair of counts: enough
# for the patches of an image, `(H//16, W//16)`.
_MOST_REMAINDERS = 256


@cache
def _counts_apart(old: PolyForm, new: PolyForm, positive: frozenset[str], budget: int = _MOST_REMAINDERS) -> bool:
    """Whether two element counts differ for all sizes that leave an element, each `positive` name at least 1.

    `B*D` and `2*B*(D//4)` do. `D` and `3*(D//2)` are both 3 for a `D`
    of 3, so they do not. The counts are first compared with each
    division as a size of its own: `3*(D//2)` is never `2*(D//2)`. Where
    that leaves it open, a name `N` divided by `d` is written `d*N + r`,
    once for each remainder `r`, which leaves no division to round. Past
    `budget` remainders the answer is False: not known.
    """
    division = _first_division(old) or _first_division(new)
    if _whole_counts_apart(_with_named_divisions(old), _with_named_divisions(new), positive):
        return True
    if division is None:
        return False
    names = _sf.names(division.inner)
    ways = division.div ** len(names)
    if ways > budget:
        return False
    for rests in product(range(division.div), repeat=len(names)):
        written = {
            name: _sf.add(_sf.scale(_sf.atom(name), division.div), _sf.const(rest))
            for name, rest in zip(names, rests)
        }
        # `d*N + r` is at least 1 for every `N` where `r` is.
        low = positive - {name for name, rest in zip(names, rests) if rest}
        if not _counts_apart(_sf.substitute(old, written), _sf.substitute(new, written), low, budget // ways):
            return False
    return True


def _with_named_divisions(form: PolyForm) -> PolyForm:
    """A form with a name in the place of each division."""
    out = _sf.ZERO
    for mono, coeff in form.terms:
        term = _sf.const(coeff)
        for atom in mono:
            term = _sf.mul(term, _sf.atom(repr(atom) if isinstance(atom, Floor) else atom))
        out = _sf.add(out, term)
    return out


def _whole_counts_apart(old: PolyForm, new: PolyForm, positive: frozenset[str]) -> bool:
    """`_counts_apart` for two counts with no division in them."""
    difference = _sf.sub(old, new)
    if not difference.terms:
        return False
    if not old.terms or not new.terms:
        return True
    # A name in every term of a count is not 0 where the count is not 0.
    for count in (old, new):
        positive |= set.intersection(*(set(mono) for mono, _ in count.terms))
    # Two sizes that differ still differ times a size that is not 0:
    # `B*(2*N - 1)` is 0 for no `N`, as `2*N - 1` is.
    shared = Counter(difference.terms[0][0])
    for mono, _ in difference.terms:
        shared &= Counter(mono)
    left = {True: _sf.ZERO, False: _sf.ZERO}
    for mono, coeff in difference.terms:
        own = Counter(mono) - Counter({name: n for name, n in shared.items() if name in positive})
        term = _sf.const(abs(coeff))
        for name in own.elements():
            term = _sf.mul(term, _sf.atom(name))
        left[coeff > 0] = _sf.add(left[coeff > 0], term)
    one_more = {name: _sf.add(_sf.atom(name), _sf.const(1)) for name in positive}
    return _sd.unequal(_sf.substitute(left[True], one_more), _sf.substitute(left[False], one_more))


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
_CLASH_RE = re.compile(r"_\d+_\d+_clash_\d+(?:\.once)?$")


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
# On a site unknown whose site runs once: outside a loop, a comprehension
# or a lambda (issue 352). A mark in the name, like the others, because the
# name is all of an unknown that comes back from mypy's cache.
_ONCE_MARK = ".once"
# At the end of the role of one minted when adding a plain `int` to a known
# or `int` size (#590): `?U@line` in expressions, treated like `int` at a return.
_DYNAMIC_MARK = ".dynamic"
_DYNAMIC_RE = re.compile(r"\.dynamic_\d+(?:\.once)?$")


def _is_dynamic_fullname(name: str) -> bool:
    """An unknown that is a known or `int` size plus a plain `int`."""
    return _is_unknown_fullname(name) and _DYNAMIC_RE.search(name) is not None


# On the count of a mask after a write into it (`keep[i] = False`):
# `.written2` after the second one. `.written2in1` is a use in loop 1 of
# the function, which holds a write too: each pass has a count of its
# own. `.writtenanytime` is a count that a write can change between any
# two uses: a nested function holds the write, or one local holds counts
# from before and after it.
_WRITTEN_MARK = ".written"
_ANY_TIME = f"{_WRITTEN_MARK}anytime"
_WRITTEN_RE = re.compile(re.escape(_WRITTEN_MARK) + r"(?:\d+(?:in\d+)?|anytime)")
_REWRITTEN_RE = re.compile(re.escape(_WRITTEN_MARK) + r"(?:\d+in\d+|anytime)")


def _one_mask(name: str) -> str:
    """The name of a mask count, or of a formula over one, without the writes: which mask it counts."""
    return _WRITTEN_RE.sub("", name) if ".maskcount_" in name else name


def _at_any_time(name: str) -> str:
    """The name of the count that the mask of the count `name` has before or after any write: it proves nothing."""
    mask = _one_mask(name)
    end = _REPEATS_MARK if mask.endswith(_REPEATS_MARK) else ""
    return mask.removesuffix(end) + _ANY_TIME + end


def _masks_in(form: object) -> set[str]:
    """The mask variables whose counts a form mentions, whatever was written into them."""
    return {_one_mask(name) for name in _names(form) if ".maskcount_" in name}


def _is_rewritten_fullname(name: str) -> bool:
    """The count of one mask, where a write can stand between two uses with one name."""
    return ".maskcount_" in name and _REWRITTEN_RE.search(name) is not None


def _is_own_size_fullname(name: str) -> bool:
    """An own size that is one size on every use, like a name."""
    return (
        _is_unknown_fullname(name)
        and any(mark in name for mark in _OWN_SIZE_MARKS)
        and not name.endswith(_REPEATS_MARK)
        and not _is_rewritten_fullname(name)
    )


def _is_single_site_fullname(name: str) -> bool:
    """A site unknown minted outside a loop, a comprehension or a lambda: one evaluation, so one size on every use."""
    return _is_unknown_fullname(name) and name.endswith(_ONCE_MARK)


def _is_site_unknown_fullname(name: str) -> bool:
    """An unknown that can stand for several sizes: a site unknown, or an own size minted in a loop."""
    return _is_unknown_fullname(name) and not _is_own_size_fullname(name)


def _form_has_site_unknown(form: object, except_counts: bool = False) -> bool:
    """Whether a form mentions an unknown that is not one size on every use.

    A site unknown (`?U@14`) is named after the line that minted it, and
    one site can stand for several sizes (the items of a comprehension),
    so nothing is proved from it; so is an own size minted in a loop or
    a comprehension. Any other own size is one size, like a name. With
    `except_counts` the count of a mask that is written is no such size.
    """
    return any(
        _is_site_unknown_fullname(n) and not (except_counts and _is_rewritten_fullname(n)) for n in _names(form)
    )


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


def _joined(form: PolyForm) -> PolyForm:
    """`form` with the parts a size was split into added up again: `N//2 + (N+1)//2` is `N` (issue 595).

    Hermite's identity: `E//d + (E+1)//d + ... + (E+d-1)//d` is `E` for
    every whole `E`. shaperules proves the two spellings equal but keeps
    both; here the short one is taken, so that mypy compares one type.
    A shared factor stays (`M*(N//2) + M*((N+1)//2)` is `M*N`), and what
    is left over of a part does too (`2*(N//2) + (N+1)//2`, `N//2 + N`).
    """
    if sum(isinstance(atom, Floor) for mono, _ in form.terms for atom in mono) < 2:
        return form
    parts: dict[tuple[tuple[str | Floor, ...], int, PolyForm], dict[int, int]] = {}
    for mono, coeff in form.terms:
        floors = [atom for atom in mono if isinstance(atom, Floor)]
        if len(floors) != 1:
            continue
        rest = tuple(atom for atom in mono if atom is not floors[0])
        offset = _sf.constant(floors[0].inner)
        base = _sf.sub(floors[0].inner, _sf.const(offset))
        parts.setdefault((rest, floors[0].div, base), {})[offset] = coeff
    for (rest, div, base), coeffs in parts.items():
        if set(coeffs) != set(range(div)):
            continue
        if not (all(c > 0 for c in coeffs.values()) or all(c < 0 for c in coeffs.values())):
            continue
        times = min(coeffs.values(), key=abs)
        shared = PolyForm(((rest, times),)) if rest else _sf.const(times)
        for offset in coeffs:
            part = _sf.floor_div(_sf.add(base, _sf.const(offset)), div)
            form = _sf.sub(form, _sf.mul(shared, part))
        form = _sf.add(form, _sf.mul(shared, base))
    return form


def _forms_provably_eq(fa: PolyForm, fb: PolyForm) -> bool:
    """Whether two forms spelled apart are one size at every value of their names (issue 595).

    `N//2 + (N+1)//2` is `N`: the two halves a split leaves, joined
    again. Not for a form with an unknown in it, which is not even equal
    to itself (issue #63), nor with a `max` or `min`, an atom shaperules
    cannot see into.
    """
    if not (_form_has_floor(fa) or _form_has_floor(fb)):
        # Without a division, forms have one spelling each.
        return False
    return _open_to_rules(fa, _form_has_unknown) and _open_to_rules(fb, _form_has_unknown) and _equal_forms(fa, fb)


def _forms_never_equal(fa: PolyForm | None, fb: PolyForm | None, nonzero: bool = False) -> bool:
    """`_forms_provably_ne` for what its linear reading leaves open (issue 595).

    `N*N` and `2*N+1` have no whole `N` in common. The limits are the
    same: nothing is proven of a site unknown, and only `nonzero` takes
    every name to be at least 1. A `max` or `min` is left out.
    """
    if fa is None or fb is None:
        return False
    if not (_open_to_rules(fa, _form_has_site_unknown) and _open_to_rules(fb, _form_has_site_unknown)):
        return False
    return _unequal_forms(fa, fb, nonzero)


def _open_to_rules(form: PolyForm, unknown: Callable[[object], bool]) -> bool:
    """Whether shaperules may reason about every atom of `form`: none is `unknown`, a `max` or a `min`."""
    return not unknown(form) and not any(_is_extreme_fullname(name) for name in _sf.names(form))


@cache
def _equal_forms(fa: PolyForm, fb: PolyForm) -> bool:
    return _sd.equal(fa, fb)


@cache
def _unequal_forms(fa: PolyForm, fb: PolyForm, nonzero: bool) -> bool:
    facts = Facts()
    if nonzero:
        for name in {*_sf.names(fa), *_sf.names(fb)}:
            facts = facts.at_least(_sf.atom(name), 1)
    return _sd.unequal(fa, fb, facts)


def _is_wild(name: str) -> bool:
    """A site unknown, or a `max` or `min` of one."""
    inner = _extreme_of(name)
    if inner is None:
        return _is_site_unknown_fullname(name)
    return any(_is_site_unknown_fullname(n) for arg in inner[1] for n in _names(arg))
