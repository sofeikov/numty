"""Properties of numty's dim algebra, for every size (issue #165 follow-up).

The arithmetic on sizes is `shaperules.forms`, tested in shaperules.
What is numty's, and is tested here for *all* sizes:

- "provably unequal", with numty's rule that nothing is proven from a
  site unknown, is never claimed for two forms some sizes make equal;
- a form survives the incremental-cache round trip, and its printed
  formula evaluates to the form's value;
- the `_dim_*` entry points compute what they say;
- a string dim (`F64["2*N+1"]`) means what Python says it means.

`evaluate` is the reference: what a form means under an assignment of
sizes. Hypothesis generates the forms and shrinks any failure.

The `_dim_*` entry points take a mypy context only to turn the
resulting form into a TypeVar. `without_typevars` swaps that last step
for the identity, so their arithmetic is tested here too.
"""

from __future__ import annotations

import ast
import functools
import itertools
import os
import random
import re
from pathlib import Path
from math import prod
from typing import Any

import pytest
import shaperules as sr
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from shaperules import forms as sf
from shaperules.forms import PolyForm, evaluate

import numty_plugin as p
from tests import differential as d

# Fullnames, as the plugin stores them; messages show the last segment.
VARS = ("t.K", "t.M", "t.N")
SHORT = tuple(v.rsplit(".", 1)[-1] for v in VARS)

# Every assignment of small sizes: exhaustive, so a property is checked
# at 0 and 1 for each variable whatever Hypothesis draws.
SIZES = [dict(zip(VARS, vals)) for vals in itertools.product(range(5), repeat=len(VARS))]
POSITIVE = [env for env in SIZES if all(env.values())]

# Fixed examples by default, like the oracle's fixed seeds: a red suite
# should mean the change under test broke something. For a longer hunt
# with fresh examples every run:
#
#     NUMTY_PROPERTY_EXAMPLES=5000 uv run pytest tests/test_dim_algebra.py
_HUNT = os.environ.get("NUMTY_PROPERTY_EXAMPLES")
settings.register_profile(
    "numty", max_examples=int(_HUNT or 300), derandomize=_HUNT is None, deadline=None
)
settings.load_profile("numty")


def value(form: PolyForm | int, env: dict[str, int]) -> int:
    """What a form means: the reference the plugin's answers must match."""
    return form if isinstance(form, int) else evaluate(form, env)


def same_function(a: PolyForm | int, b: PolyForm | int, envs: list[dict[str, int]] = SIZES) -> bool:
    return all(value(a, env) == value(b, env) for env in envs)


def linear(coeffs: dict[str, int], const: int) -> PolyForm:
    out = sf.const(const)
    for name, coeff in coeffs.items():
        out = sf.add(out, sf.scale(sf.atom(name), coeff))
    return out


def product(coeff: int, names: list[str]) -> PolyForm:
    return sf.scale(functools.reduce(sf.mul, map(sf.atom, names)), coeff)


small = st.integers(-6, 6)
nonzero = small.filter(bool)

# A sum of names with coefficients (`2*N-M+3`).
lins = st.builds(linear, st.dictionaries(st.sampled_from(VARS), nonzero, max_size=len(VARS)), small)
# One product of names (`2*M*N`).
monos = st.builds(product, nonzero, st.lists(st.sampled_from(VARS), min_size=2, max_size=4))
# A floored division plus a constant (`(N+1)//2+3`).
divs = st.builds(
    lambda inner, div, plus: sf.add(sf.floor_div(inner, div), sf.const(plus)),
    lins.filter(lambda f: sf.as_constant(f) is None),
    st.integers(2, 5),
    small,
)
# A sum of products (`M*N+M+N+1`).
polys = st.builds(sf.mul, lins, lins)
forms = st.one_of(lins, monos, divs, polys)


@st.composite
def near_pairs(draw: st.DrawFn) -> tuple[PolyForm, PolyForm]:
    """Two forms that differ in one coefficient, or not at all.

    Independent forms almost never share their variables, so the
    inequality rules would never fire on them.
    """
    a = draw(forms)
    which = draw(st.integers(0, 3))
    delta = draw(nonzero)
    if which == 0 or (which == 1 and not a.terms):
        return a, sf.add(a, sf.const(delta))
    if which == 1:
        mono, _ = a.terms[draw(st.integers(0, len(a.terms) - 1))]
        return a, sf.add(a, PolyForm(((mono, delta),)))
    return a, draw(forms) if which == 2 else a


# --------------------------------------------------------------------------
# Provably unequal means unequal at every size


@given(near_pairs())
def test_provably_ne_holds_at_every_size(pair: tuple[PolyForm, PolyForm]) -> None:
    a, b = pair
    if p._forms_provably_ne(a, b):
        clash = [env for env in SIZES if value(a, env) == value(b, env)]
        assert not clash, f"equal at {clash[0]}"


@given(near_pairs())
def test_provably_ne_nonzero_holds_off_empty_axes(pair: tuple[PolyForm, PolyForm]) -> None:
    # Reshape's reading: sound once no size is 0, and never weaker than
    # the strict one.
    a, b = pair
    if p._forms_provably_ne(a, b, nonzero=True):
        clash = [env for env in POSITIVE if value(a, env) == value(b, env)]
        assert not clash, f"equal at {clash[0]}"
    if p._forms_provably_ne(a, b):
        assert p._forms_provably_ne(a, b, nonzero=True)


@given(near_pairs(), st.booleans())
def test_provably_ne_is_symmetric_and_irreflexive(pair: tuple[PolyForm, PolyForm], nz: bool) -> None:
    a, b = pair
    assert p._forms_provably_ne(a, b, nz) == p._forms_provably_ne(b, a, nz)
    assert not p._forms_provably_ne(a, a, nz)


def test_provably_ne_fires_where_it_should() -> None:
    # The soundness properties pass vacuously if the rules never fire.
    n, m = sf.atom("t.N"), sf.atom("t.M")
    one = sf.const(1)
    assert p._forms_provably_ne(n, sf.add(n, one))
    assert p._forms_provably_ne(sf.add(sf.floor_div(n, 2), one), sf.floor_div(n, 2))
    double = sf.scale(n, 2)
    assert not p._forms_provably_ne(n, double)  # equal on an empty axis
    assert p._forms_provably_ne(n, double, nonzero=True)
    nm = sf.mul(m, n)
    assert not p._forms_provably_ne(nm, sf.scale(nm, 2))
    assert p._forms_provably_ne(nm, sf.scale(nm, 2), nonzero=True)
    assert p._forms_provably_ne(sf.mul(sf.add(m, one), sf.add(n, one)), nm)
    assert not p._forms_provably_ne(n, m, nonzero=True)
    unknown = sf.atom(p._UNKNOWN_PREFIX + "x")
    assert not p._forms_provably_ne(unknown, sf.add(unknown, one))
    # Issue 328: a size a call chose, or one mask's count, is one size
    # like a name; minted in a loop or a comprehension it is not.
    from numty_plugin._forms import _REPEATS_MARK

    for key in ("ownsize_m_1_2_t.K", "maskcount_m::f::keep"):
        own = sf.atom(p._UNKNOWN_PREFIX + key)
        assert p._forms_provably_ne(sf.sub(own, one), sf.sub(own, sf.const(2)))
        assert not p._forms_provably_ne(sf.sub(own, one), sf.sub(sf.scale(own, 2), one))
        repeated = sf.atom(p._UNKNOWN_PREFIX + key + _REPEATS_MARK)
        assert not p._forms_provably_ne(sf.sub(repeated, one), sf.sub(repeated, sf.const(2)))


def test_a_written_mask_has_counts_that_prove_nothing_in_a_loop() -> None:
    """A write with one place in the code order gives a count of its own; any other proves nothing."""
    from numty_plugin._forms import _one_mask

    mask = p._UNKNOWN_PREFIX + "maskcount_m::f::keep"
    one = sf.const(1)
    for label, proves in ((".written2", True), (".written2in1", False), (".writtenanytime", False)):
        count = sf.atom(mask + label)
        assert p._forms_provably_ne(sf.sub(count, one), count) is proves, label
        assert _one_mask(mask + label) == mask
    assert not p._forms_provably_ne(sf.sub(sf.atom(mask + ".written2"), one), sf.atom(mask))


def test_an_unknown_says_what_it_is_in_its_name() -> None:
    """mypy's cache keeps the name of an unknown and nothing else of it."""
    from numty_plugin._forms import _form_has_clash, _is_dynamic_fullname, _is_single_site_fullname

    site = p._UNKNOWN_PREFIX + "m_4_2_bcast_0"
    assert _is_single_site_fullname(site + ".once") and not _is_single_site_fullname(site)
    for key in ("ownsize_m_1_2_t.K", "maskcount_m::f::keep", "intvar_m::f::n"):
        assert not _is_single_site_fullname(p._UNKNOWN_PREFIX + key)
    assert not _is_single_site_fullname("m.N") and not _is_dynamic_fullname(site)
    dynamic = p._UNKNOWN_PREFIX + "m_4_2_concatenate.dynamic_0"
    assert _is_dynamic_fullname(dynamic) and _is_dynamic_fullname(dynamic + ".once")
    clash = p._UNKNOWN_PREFIX + "m_4_2_clash_0"
    assert _form_has_clash(sf.atom(clash)) and _form_has_clash(sf.atom(clash + ".once"))


def test_a_printed_formula_names_the_unknowns_in_it() -> None:
    """A formula read from the cache prints as it did where it was made; no key reaches a message."""
    from numty_plugin._exprs import _learn_names

    names = [p._UNKNOWN_PREFIX + key for key in ("t_9_1_a_0", "t_9_1_b_0")]
    a, b = map(sf.atom, names)
    form = sf.add(sf.mul(a, sf.atom("t.N")), sf.add(sf.scale(b, 2), sf.add(sf.floor_div(a, 2), sf.const(-1))))
    try:
        assert "t_9_1" not in p._expr_str(form)
        shown = p._expr_str(form, dict(zip(names, ("?U@9", "?p.?U@11b"))))
        _learn_names("N+1", form)
        assert not any(name in p._unknown_names for name in names)
        _learn_names(shown, form)
        assert [p._unknown_names[name] for name in names] == ["?U@9", "?p.?U@11b"]
        assert p._expr_str(form) == shown
    finally:
        for name in names:
            p._unknown_names.pop(name, None)


# --------------------------------------------------------------------------
# Spelling: the cache round trip and the printed formula


@given(forms)
def test_form_survives_the_cache_round_trip(form: PolyForm) -> None:
    # An expr dim loaded from mypy's cache has only its fullname, which
    # embeds `repr(form)` (issue #42). It reads back as the same form.
    assert p._eval_form(ast.parse(repr(form), mode="eval").body) == form
    fullname = p._EXPR_PREFIX + repr(form)
    try:
        assert p._form_from_fullname(fullname) == form
    finally:
        p._expr_forms.pop(fullname, None)


def sizes_for(env: dict[str, int]) -> dict[str, int]:
    return {v.rsplit(".", 1)[-1]: n for v, n in env.items()}


@given(forms)
def test_printed_formula_means_the_form(form: PolyForm) -> None:
    # The oracle reads numty's answer back from this text, and a user
    # reads it in every message.
    text = p._expr_str(form)
    for env in SIZES:
        assert d._eval_dim(text, sizes_for(env)) == value(form, env), text


@given(forms)
def test_printed_formula_is_tidy(form: PolyForm) -> None:
    text = p._expr_str(form)
    assert "+-" not in text and "--" not in text and " " not in text, text


@given(forms, forms)
def test_different_forms_print_differently(a: PolyForm, b: PolyForm) -> None:
    # Two dims that are not the same must not read the same in an error
    # ("N+1 vs N+1").
    assume(not same_function(a, b))
    assert p._expr_str(a) != p._expr_str(b)


# --------------------------------------------------------------------------
# The `_dim_*` entry points, with the TypeVar step taken out

UNKNOWN = object()


def as_dim(form: PolyForm) -> Any:
    """A form as the solver holds it: a constant is a plain int."""
    fixed = sf.as_constant(form)
    return form if fixed is None else fixed


def without_typevars(test: Any) -> Any:
    """Run a test with dims as forms: no TypeVars, so no mypy context.

    Patches the three seams between the arithmetic and mypy for the
    whole Hypothesis run of one test, and restores them after.
    """

    def resolve(dim: object) -> PolyForm | None:
        if isinstance(dim, int):
            return sf.const(dim)
        return dim if isinstance(dim, PolyForm) else None

    def materialize(_ctx: object, _op: str, _i: int, form: PolyForm, prefer: object = None) -> object:
        # As the real one: a constant is an int.
        return as_dim(form)

    @functools.wraps(test)
    def run() -> None:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(p, "_resolve_dim", resolve)
            patch.setattr(p, "_materialize_dim", materialize)
            patch.setattr(p, "_fresh_unknown", lambda *_a: UNKNOWN)
            test()

    del run.__wrapped__  # pytest must see no parameters
    return run


def call(fn: Any, *args: Any) -> Any:
    return fn(None, "op", 0, *args)


@without_typevars
@given(forms, small)
def test_dim_add_const(a: PolyForm, b: int) -> None:
    out = call(p._dim_add_const, as_dim(a), b)
    assert out is not UNKNOWN
    assert all(value(out, env) == value(a, env) + b for env in SIZES)


@without_typevars
@given(forms, forms)
def test_dim_add2(a: PolyForm, b: PolyForm) -> None:
    out = call(p._dim_add2, as_dim(a), as_dim(b))
    assert out is not UNKNOWN
    assert all(value(out, env) == value(a, env) + value(b, env) for env in SIZES)


@without_typevars
@given(forms, small)
def test_dim_mul_const(a: PolyForm, c: int) -> None:
    out = call(p._dim_mul_const, as_dim(a), c)
    assert out is not UNKNOWN
    assert all(value(out, env) == value(a, env) * c for env in SIZES)


@without_typevars
@given(forms, st.integers(0, 6), small)
def test_dim_div(a: PolyForm, div: int, plus: int) -> None:
    out = call(p._dim_div, as_dim(a), div, plus)
    if out is UNKNOWN:
        assert div == 0
        return
    assert all(value(out, env) == value(a, env) // div + plus for env in SIZES)


@without_typevars
@given(forms, st.integers(1, 6), small, small)
def test_dim_div_has_one_spelling(a: PolyForm, div: int, plus: int, k: int) -> None:
    # Whole multiples of div move out of the floor, so the same size
    # reached two ways is the same dim: `(N+3)//2` is `(N+1)//2+1`.
    out = call(p._dim_div, as_dim(a), div, plus)
    shifted = sf.add(a, sf.const(k * div))
    assert call(p._dim_div, as_dim(shifted), div, plus - k) == out


@without_typevars
@given(st.lists(forms, max_size=4))
def test_mul_dims(parts: list[PolyForm]) -> None:
    # A product of sizes always has a form: it never degrades to an unknown.
    out = call(p._mul_dims, [as_dim(f) for f in parts])
    assert out is not UNKNOWN
    assert all(value(out, env) == prod(value(f, env) for f in parts) for env in SIZES)
    assert p._linear_product([as_dim(f) for f in parts]) == p._resolve_dim(out)


# --------------------------------------------------------------------------
# String dims: `F64["2*N+1"]` means what Python says it means


def _random_formula(rng: random.Random, depth: int = 0) -> str:
    roll = rng.random()
    if depth > 2 or roll < 0.3:
        return rng.choice(SHORT)
    if roll < 0.45:
        return str(rng.randint(0, 5))
    if roll < 0.75:
        return f"{_random_formula(rng, depth + 1)}{rng.choice('+-')}{_random_formula(rng, depth + 1)}"
    inner = f"({_random_formula(rng, depth + 1)})"
    if roll < 0.9:
        k = rng.randint(0, 4)
        return f"{k}*{inner}" if rng.random() < 0.5 else f"{inner}*{k}"
    return f"-{inner}" if rng.random() < 0.5 else inner


@pytest.mark.parametrize("seed", [1, 2])
def test_string_dims_mean_what_python_says(seed: int, tmp_path: Path) -> None:
    # The annotation parser is a method on the plugin, so it is checked
    # through mypy: one run over a batch of generated formulas. Each
    # must come back as a dim with the same value at every size, or be
    # refused when no sizes make it a size at all.
    rng = random.Random(seed)
    formulas = [_random_formula(rng) for _ in range(250)]
    # Declared, because a lone one-word string is a forward reference.
    source = ["from typing import TypeVar", "import numpy as np", "from numty import F64"]
    source += [f'{name} = TypeVar("{name}", bound=int)' for name in SHORT]
    lines = []
    for i, formula in enumerate(formulas):
        source.append(f'def f{i}(a: F64["{formula}"]) -> None:')
        source.append("    reveal_type(a)")
        lines.append(len(source))
    reveals, errors, raw = d.run_mypy("\n".join(source) + "\n", tmp_path)
    assert "INTERNAL ERROR" not in raw and "Traceback" not in raw, raw[-3000:]
    envs: list[dict[str, int]] = [
        dict(zip(SHORT, vals)) for vals in itertools.product((0, 1, 2, 50), repeat=len(SHORT))
    ]
    refused = solved = 0
    for formula, line in zip(formulas, lines):
        want = [eval(formula, {"__builtins__": {}}, dict(env)) for env in envs]
        problems = errors.get(line - 1, [])
        if all(w < 0 for w in want):
            assert any("[numty-annotation]" in e for e in problems), formula
            refused += 1
            continue
        assert not problems, (formula, problems)
        shape = re.match(r"numpy\.ndarray\[tuple\[(.*)\], numpy\.dtype", reveals[line])
        assert shape is not None, (formula, reveals[line])
        literal = re.fullmatch(r"Literal\[(-?\d+)\]", shape[1])
        for env, expected in zip(envs, want):
            got = int(literal[1]) if literal else d._eval_dim(shape[1], env)
            assert got == expected, (formula, shape[1], env)
        solved += 1
    assert solved >= 200 and refused >= 1, (solved, refused)


def _random_size_formula(rng: random.Random, depth: int = 0) -> str:
    """`_random_formula` with products of names, `//` and max/min (issue 582)."""
    roll = rng.random()
    if depth > 2 or roll < 0.25:
        return rng.choice(SHORT)
    if roll < 0.35:
        return str(rng.randint(0, 5))
    left, right = _random_size_formula(rng, depth + 1), _random_size_formula(rng, depth + 1)
    if roll < 0.55:
        return f"{left}{rng.choice('+-')}{right}"
    if roll < 0.7:
        return f"({left})*({right})"
    if roll < 0.8:
        return f"({left})//{rng.randint(1, 4)}"
    return f"{rng.choice(['max', 'min'])}({left}, {right})"


# What the parser may refuse a formula for, other than its value.
_SIZE_REFUSALS = ("is negative", "cannot bound its", "terms multiplied out")


@pytest.mark.parametrize("seed", [3, 4])
def test_size_formulas_mean_what_python_says(seed: int, tmp_path: Path) -> None:
    # A formula with a product, a division or a max/min is the size Python
    # computes from it at every size, or is refused for a reason that
    # holds: a refusal as negative must be right.
    rng = random.Random(seed)
    formulas = [_random_size_formula(rng) for _ in range(250)]
    source = ["from typing import TypeVar", "import numpy as np", "from numty import F64"]
    source += [f'{name} = TypeVar("{name}", bound=int)' for name in SHORT]
    lines = []
    for i, formula in enumerate(formulas):
        source.append(f'def f{i}(a: F64["{formula}"]) -> None:')
        source.append("    reveal_type(a)")
        lines.append(len(source))
    reveals, errors, raw = d.run_mypy("\n".join(source) + "\n", tmp_path)
    assert "INTERNAL ERROR" not in raw and "Traceback" not in raw, raw[-3000:]
    envs: list[dict[str, int]] = [
        dict(zip(SHORT, vals)) for vals in itertools.product((0, 1, 2, 7, 50), repeat=len(SHORT))
    ]
    refused = solved = 0
    for formula, line in zip(formulas, lines):
        want = [eval(formula, {"__builtins__": {"max": max, "min": min}}, dict(env)) for env in envs]
        problems = errors.get(line - 1, [])
        if problems:
            assert len(problems) == 1 and any(r in problems[0] for r in _SIZE_REFUSALS), (formula, problems)
            if "is negative" in problems[0]:
                assert all(w < 0 for w in want), (formula, problems)
            refused += 1
            continue
        shape = re.match(r"numpy\.ndarray\[tuple\[(.*)\], numpy\.dtype", reveals[line])
        assert shape is not None, (formula, reveals[line])
        literal = re.fullmatch(r"Literal\[(-?\d+)\]", shape[1])
        for env, expected in zip(envs, want):
            got = int(literal[1]) if literal else d._eval_dim(shape[1], env)
            assert got == expected, (formula, shape[1], env)
        solved += 1
    assert solved >= 150, (solved, refused)


def test_counts_apart_against_numbers() -> None:
    # `shaperules.reshape` refuses pairs of element counts that no positive
    # sizes make equal: held to the counts themselves for every pair of
    # sizes in reach.
    b, d = sf.atom("B"), sf.atom("D")
    facts = sr.Facts().at_least("B", 1).at_least("D", 1)
    sizes = [
        sf.const(2), sf.const(3), sf.const(8), b, d, sf.floor_div(d, 2), sf.floor_div(d, 8), sf.floor_div(b, 3),
        sf.add(sf.floor_div(d, 2), sf.const(1)), sf.floor_div(sf.add(d, sf.const(1)), 2),
        sf.floor_div(sf.add(b, d), 2), sf.add(d, sf.const(1)),
    ]
    values = [{"B": m, "D": n} for m in range(1, 13) for n in range(1, 40)]
    pairs = [sf.mul(x, y) for i, x in enumerate(sizes) for y in sizes[i:]]
    counts = {form: [evaluate(form, at) for at in values] for form in pairs}
    apart = 0
    for i, old in enumerate(pairs):
        for new in pairs[i + 1:]:
            if isinstance(sr.reshape((old,), (new,), facts=facts), sr.Refused):
                apart += 1
                equal = [at for at, m, n in zip(values, counts[old], counts[new]) if m == n and m != 0]
                assert not equal, (sf.format_form(old), sf.format_form(new), equal[0])
    assert apart > 100
