"""Dtype promotion, and the names numpy's stubs give the element types.

What NumPy promotes two element types to is `shaperules.dtypes`: the same
rules, with no mypy in them, that other clients use, each checked against
NumPy itself. This module speaks the plugin's language on top of them:
mypy fullnames (`numpy.float64`, `builtins.int`) in and out. The tables
further down are about numpy's stubs (bit-width tags, generic scalar
classes); those are numty's own. What a ufunc returns for its operands is
read from shaperules too, at the end of the module.

No mypy import, no package imports.
"""
from __future__ import annotations

from collections.abc import Sequence

from shaperules import Known, Refused, Unknown
from shaperules import dtypes as _numpy_rules

from ._library import DTYPES as _rules
from ._library import LIB
from ._library import canonical as _canonical
from ._library import jax_x64
from ._library import library_cache as cache

_NUMPY = "numpy."

_DTYPE_INFO: dict[str, tuple[str, int]] = {
    _NUMPY + name: info for name, info in _numpy_rules.DTYPE_INFO.items()
}


_NAME_OF_KIND_SIZE = {v: k for k, v in _DTYPE_INFO.items()}

# dtype= strings: the names, and the sized type codes with or without a
# byte-order mark ("<f4" is float32).
_DTYPE_CODES = {
    "?": "numpy.bool", "b1": "numpy.bool",
    "i1": "numpy.int8", "i2": "numpy.int16", "i4": "numpy.int32", "i8": "numpy.int64",
    "u1": "numpy.uint8", "u2": "numpy.uint16", "u4": "numpy.uint32", "u8": "numpy.uint64",
    "f2": "numpy.float16", "f4": "numpy.float32", "f8": "numpy.float64",
    "c8": "numpy.complex64", "c16": "numpy.complex128",
    # One-letter codes of the C types (issue 581: statsmodels'
    # `np.zeros((n, n), "d")`). Only those of one width on every platform:
    # not `l`/`L` (C long, 32 bits on Windows), `g`/`G` (long double).
    "b": "numpy.int8", "B": "numpy.uint8", "h": "numpy.int16", "H": "numpy.uint16",
    "i": "numpy.int32", "I": "numpy.uint32", "q": "numpy.int64", "Q": "numpy.uint64",
    "e": "numpy.float16", "f": "numpy.float32", "d": "numpy.float64",
    "F": "numpy.complex64", "D": "numpy.complex128",
}
_DTYPE_STRINGS = {
    **{name.removeprefix("numpy."): name for name in _DTYPE_INFO},
    **{order + code: name for code, name in _DTYPE_CODES.items() for order in ("", "<", ">", "=", "|")},
    "float": "numpy.float64", "int": "numpy.int64", "complex": "numpy.complex128",
    "half": "numpy.float16", "single": "numpy.float32", "double": "numpy.float64",
}


# Generic scalar classes whose width is a bit-width tag argument
# (floating[_32Bit] is float32), by the kind they stand for.
_GENERIC_KIND = {
    "numpy.floating": "f",
    "numpy.complexfloating": "c",
    "numpy.signedinteger": "i",
    "numpy.unsignedinteger": "u",
}


def _nbit_tag_bits(fullname: str) -> int | None:
    """Bits of a bit-width tag class (numpy._typing._nbit_base._32Bit -> 32)."""
    tail = fullname.rsplit(".", 1)[-1]
    digits = tail[1:-3]
    if not (tail.startswith("_") and tail.endswith("Bit") and digits.isdecimal()):
        return None
    return int(digits)


def _kind_bits_name(kind: str, bits: int) -> str | None:
    """Canonical dtype fullname for a kind and a width in bits, else None.

    The width counts the whole item: ("c", 64) is complex64.
    """
    name = _numpy_rules.kind_bits_name(kind, bits)
    return None if name is None else _NUMPY + name


_DATETIME_FULLNAMES = frozenset({"numpy.datetime64", "numpy.timedelta64"})


def _datetime_string_kind(value: str) -> str | None:
    """'M'/'m' for datetime64/timedelta64 strings with any unit, else None."""
    text = value.strip()
    if text in ("datetime64", "timedelta64"):
        return "M" if text == "datetime64" else "m"
    for base, kind in (("datetime64", "M"), ("timedelta64", "m")):
        if text.startswith(base + "[") and text.endswith("]"):
            return kind
    return None


# The Python number behind each builtins fullname: shaperules writes a
# Python operand as its type.
_WEAK_TYPES: dict[str, type] = {
    "builtins.bool": bool,
    "builtins.int": int,
    "builtins.float": float,
    "builtins.complex": complex,
}


_WEAK_SCALARS = frozenset(_WEAK_TYPES)


def _rule_name(fullname: str) -> str | None:
    """The shaperules name of a numpy dtype fullname, else None.

    In a JAX hook it is the name of the type as JAX makes it: `int64`
    is `int32` in JAX's 32-bit mode.
    """
    if fullname in _DTYPE_INFO:
        return _canonical(fullname[len(_NUMPY):])
    return None


def _library_fullname(fullname: str) -> str:
    """A numpy dtype fullname as the library of the hook makes it.

    Itself under NumPy, and under JAX for a name JAX has no other type
    for; `numpy.float64` is `numpy.float32` in JAX's 32-bit mode.
    """
    name = _rule_name(fullname)
    return fullname if name is None else _NUMPY + name


def _promote_strong(a: str, b: str) -> str | None:
    """numpy.result_type for two array dtypes, else None to bail."""
    if a == b:
        return _library_fullname(a)
    name_a, name_b = _rule_name(a), _rule_name(b)
    if name_a is None or name_b is None:
        return None
    promoted = _rules.promote(name_a, name_b)
    return None if promoted is None else _NUMPY + promoted


def _promote_many(names: list[str]) -> str | None:
    """numpy.result_type for several array dtypes at once, else None to bail.

    Not a fold of `_promote_strong` over the list: numpy promotes all the
    operands together, and for some mixes the fold is wider than numpy's
    answer. `int8` with `uint8` is `int16`, and `int16` with `float16` is
    `float32`, but `np.stack` of the three is `float16`.
    """
    if not names:
        return None
    if all(name == names[0] for name in names):
        return _library_fullname(names[0])
    rule_names = [_rule_name(name) for name in names]
    if any(name is None for name in rule_names):
        return None
    promoted = _rules.promote_all([name for name in rule_names if name is not None])
    return None if promoted is None else _NUMPY + promoted


def _promote_weak(scalar: str, strong: str) -> str | None:
    """numpy.result_type for a Python scalar and an array dtype."""
    name = _rule_name(strong)
    number = _WEAK_TYPES.get(scalar)
    if name is None or number is None:
        return None
    promoted = _rules.promote_weak(number, name)
    return None if promoted is None else _NUMPY + promoted


_DTYPE_BASE = {
    "numpy.float16": "numpy.floating",
    "numpy.float32": "numpy.floating",
    "numpy.complex64": "numpy.complexfloating",
    "numpy.int8": "numpy.signedinteger",
    "numpy.int16": "numpy.signedinteger",
    "numpy.int32": "numpy.signedinteger",
    "numpy.int64": "numpy.signedinteger",
    "numpy.uint8": "numpy.unsignedinteger",
    "numpy.uint16": "numpy.unsignedinteger",
    "numpy.uint32": "numpy.unsignedinteger",
    "numpy.uint64": "numpy.unsignedinteger",
}


_NBIT_TAG_BY_BYTES = {
    1: "_8Bit",
    2: "_16Bit",
    4: "_32Bit",
    8: "_64Bit",
    16: "_128Bit",
}


_NBIT_MODULES = ("numpy._typing._nbit_base", "numpy._typing._nbit")


_WEAK_DEFAULT = {fullname: _NUMPY + _numpy_rules.WEAK_DEFAULT[number] for fullname, number in _WEAK_TYPES.items()}


# What a ufunc returns for its operands. shaperules has it as tables
# generated from NumPy, one cell for each ufunc and each mix of the
# fourteen element types and the three Python numbers. The plugin asks
# for a cell when it knows the operand types exactly, and reads the
# tables by family (every float, every integer) when it knows only that.

# The answer for a call NumPy refuses: it has no loop for these types.
_NO_LOOP = "no loop"
# The answer for a family whose every type comes back as itself.
_SAME = "same"

_UFUNC_NAMES = frozenset(_numpy_rules.ufunc_names())

# The element types of each family (b, i, u, f, c), as shaperules names.
_FAMILY_MEMBERS: dict[str, tuple[str, ...]] = {}
for _name, (_kind, _size) in _numpy_rules.DTYPE_INFO.items():
    _FAMILY_MEMBERS[_kind] = (*_FAMILY_MEMBERS.get(_kind, ()), _name)

_ARRAY_TYPES: tuple[str, ...] = tuple(_numpy_rules.DTYPE_INFO)
_NUMBERS: tuple[type, ...] = (int, float, complex)


def _library_types(names: tuple[str, ...]) -> tuple[str, ...]:
    """The element types of `names` a family's answer ranges over in the hook being run.

    The Array API has no `float16`, so what `Floating[N]` stands for
    there is float32 or float64. Every other library answers for each
    name as it did before.
    """
    if not LIB.strict:
        return names
    return tuple(name for name in names if _canonical(name) is not None)


def _ufunc_cell(name: str, operands: tuple[str | type, ...]) -> str | None:
    """The dtype fullname of one cell, `_NO_LOOP`, or None when not covered."""
    try:
        answer = _rules.ufunc_dtype(name, *operands)
    except ValueError:
        # The ufunc takes another number of operands.
        return None
    if isinstance(answer, Unknown) and answer.likely is not None:
        # A Python int given by its type: the answer for one that fits.
        answer = answer.likely
    if isinstance(answer, Known):
        return _NUMPY + answer.value
    if isinstance(answer, Refused):
        return _NO_LOOP
    return None


@cache
def _ufunc_arity(name: str) -> int | None:
    """How many inputs a ufunc takes, 1 or 2, else None when it is not covered."""
    arity = _rules.ufunc_arity(name)
    return None if arity is None else arity[0]


def _ufunc_dtype(name: str, specs: Sequence[tuple[str, str]]) -> str | None:
    """What a ufunc returns for operands whose types are known exactly.

    Args:
        name: The ufunc's numpy name.
        specs: One (kind, fullname) for each operand: "strong" with a
            numpy fullname for an array or a numpy scalar, "weak" with a
            builtins fullname for a Python number.

    Returns:
        The result's dtype fullname, `_NO_LOOP` when NumPy raises
        `TypeError` for these types, None when the ufunc or a type is
        not covered.
    """
    operands: list[str | type] = []
    for kind, fullname in specs:
        operand = _WEAK_TYPES.get(fullname) if kind == "weak" else _rule_name(fullname)
        if operand is None:
            return None
        operands.append(operand)
    return _ufunc_cell(name, tuple(operands))


@cache
def _ufunc_family_refused(name: str, position: int, family: str) -> bool:
    """Whether a ufunc has no loop for any type of a family at one operand.

    `floor` for a complex operand, `invert` for a float one,
    `floor_divide` for a complex one on either side. The other operand
    of a two-input ufunc ranges over every type.
    """
    members = _library_types(_FAMILY_MEMBERS.get(family, ()))
    arity = _ufunc_arity(name)
    operands = (*_library_types(_ARRAY_TYPES), *_NUMBERS)
    if not members or arity is None or position >= arity:
        return False
    for member in members:
        if arity == 1:
            cells = [_ufunc_cell(name, (member,))]
        elif position == 0:
            cells = [_ufunc_cell(name, (member, other)) for other in operands]
        else:
            cells = [_ufunc_cell(name, (other, member)) for other in operands]
        if any(cell != _NO_LOOP for cell in cells):
            return False
    return True


@cache
def _ufunc_family_result(name: str, family: str | None) -> str | None:
    """What a one-input ufunc returns for a type known only by its family.

    `sqrt` of some float is that float, `isnan` of anything is bool,
    `sqrt` of some integer depends on its width.

    Args:
        name: The ufunc's numpy name.
        family: b, i, u, f or c. None for a type of no known family,
            which is read as any type the ufunc has a loop for, bool
            aside (`square` of a bool array is int8).

    Returns:
        `_SAME` when every type of the family comes back as itself, a
        dtype fullname when they all give that one type, else None.
    """
    if family is None:
        members: tuple[str, ...] = tuple(t for t in _library_types(_ARRAY_TYPES) if t != "bool")
    else:
        members = _library_types(_FAMILY_MEMBERS.get(family, ()))
    cells = {member: _ufunc_cell(name, (member,)) for member in members}
    if family is None:
        cells = {member: cell for member, cell in cells.items() if cell != _NO_LOOP}
    if not cells or None in cells.values() or _NO_LOOP in cells.values():
        return None
    results = set(cells.values())
    if len(results) == 1:
        return results.pop()
    if all(cell == _library_fullname(_NUMPY + member) for member, cell in cells.items()):
        return _SAME
    return None


def _ufunc_cells(name: str) -> list[tuple[tuple[str | type, ...], str | None]]:
    """Every cell of a ufunc's table: the operands and the answer."""
    arity = _ufunc_arity(name)
    operands: tuple[str | type, ...] = (*_library_types(_ARRAY_TYPES), *_NUMBERS)
    if arity == 1:
        mixes: list[tuple[str | type, ...]] = [(a,) for a in operands]
    elif arity == 2:
        mixes = [(a, b) for a in operands for b in operands]
    else:
        mixes = []
    return [(mix, _ufunc_cell(name, mix)) for mix in mixes]


@cache
def _ufunc_fixed_result(name: str) -> str | None:
    """The one dtype a ufunc returns from every loop it has, else None.

    bool for the comparisons, the logical ufuncs and the `isnan` family.
    """
    results = {cell for _, cell in _ufunc_cells(name)} - {_NO_LOOP}
    if len(results) != 1:
        return None
    return results.pop()


@cache
def _ufunc_promotes(name: str) -> bool:
    """Whether a two-input ufunc returns the promotion of its operands.

    True for `add`, `multiply`, `maximum`, `bitwise_and`: wherever the
    ufunc has a loop, the result is `numpy.result_type` of the two.
    Two bool operands are left out (`floor_divide` of two bool arrays
    is int8), and so are two Python numbers.
    """
    if _ufunc_arity(name) != 2:
        return False
    found = False
    for (a, b), cell in _ufunc_cells(name):
        if cell == _NO_LOOP or (a == "bool" and b == "bool"):
            continue
        if isinstance(a, type) and isinstance(b, type):
            continue
        promoted = _rules.result_type(a, b)
        if LIB.strict and isinstance(promoted, Unknown):
            # A Python int given by its type: the answer for one that fits, as `_ufunc_cell` reads it.
            promoted = promoted.likely
        if cell is None or not isinstance(promoted, Known) or _NUMPY + promoted.value != cell:
            return False
        found = True
    return found


@cache
def _ufunc_method_result(name: str, family: str | None, exact: str | None) -> str | None:
    """What `ufunc.reduce`, `.accumulate` and `.reduceat` return for an operand.

    Read from shaperules' table for the ufunc's methods, which is not
    the table of its calls: `np.add.reduce` of int8 is int64.

    Args:
        name: The ufunc's numpy name.
        family: The operand's family (b, i, u, f, c) when it is known.
        exact: The operand's dtype fullname when it is known exactly.

    Returns:
        `_SAME` for the operand's own dtype, a dtype fullname, `_NO_LOOP`
        where numpy has no such reduction, None when nothing is known:
        the exact answer for an exact type, else the answer every type
        of the family shares.
    """
    def cell(member: str) -> str | None:
        answer = _rules.ufunc_method_dtype(name, member)
        if isinstance(answer, Known):
            return _NUMPY + answer.value
        return _NO_LOOP if isinstance(answer, Refused) else None

    rule_name = _rule_name(exact) if exact is not None else None
    if rule_name is not None:
        found = cell(rule_name)
        return _SAME if found == exact else found
    members = _library_types(_FAMILY_MEMBERS.get(family or "", ()))
    cells = {member: cell(member) for member in members}
    if not cells or None in cells.values():
        return None
    results = set(cells.values())
    if all(found == _library_fullname(_NUMPY + member) for member, found in cells.items()):
        return _SAME
    return results.pop() if len(results) == 1 else None



def _integers_as_float(fullname: str | None) -> str | None:
    """The float type of a function that reads an integer array as floats (`trapezoid`), None when not known.

    float64 in numpy, whatever the integer. JAX with 64-bit types on goes
    by its width, as its `sin` does: float32 below 64 bits.

    Args:
        fullname: The integer dtype's fullname, None when its width is not known.
    """
    if not LIB.jax or not jax_x64():
        return "numpy.float64"
    return None if fullname is None else _ufunc_dtype("sin", [("strong", fullname)])


# The reductions numpy also spells another way: `amax` is `max`, and the
# array API's `cumulative_sum` has the dtype of `cumsum`.
_REDUCTION_ALIASES = {"amax": "max", "amin": "min", "cumulative_sum": "cumsum", "cumulative_prod": "cumprod"}

# What `_reduction_dtype` answers where numpy raises TypeError.
_REFUSED = "refused"


def _reduction_dtype(op: str, fullname: str) -> str | None:
    """What a reduction or a running total of one dtype returns, by shaperules' table.

    Args:
        op: The numpy name: `sum`, `nanmean`, `amax`, `cumsum`, ...
        fullname: The operand's dtype fullname.

    Returns:
        The result's dtype fullname; `_REFUSED` where numpy raises
        TypeError (`np.ptp` of booleans); None for a reduction or a
        dtype the table does not cover.
    """
    rule_name = _rule_name(fullname)
    if rule_name is None:
        return None
    base = op.removeprefix("nan")
    # JAX adds up small integers in `cumulative_sum` as `sum` does (int8
    # to int32), and in `cumsum` keeps their type.
    alias = "sum" if LIB.jax and base == "cumulative_sum" else _REDUCTION_ALIASES.get(base, base)
    answer = _rules.reduce_dtype(alias, rule_name)
    if isinstance(answer, Known):
        return _NUMPY + answer.value
    return _REFUSED if isinstance(answer, Refused) else None


def _result_type(specs: Sequence[tuple[str, str]]) -> str | None:
    """numpy.result_type of the operands, all at once; None to bail.

    Args:
        specs: (kind, name) for each operand: "strong" with a numpy dtype
            fullname for an array or a numpy scalar, "weak" with a
            builtins fullname for a Python number (NEP 50).

    Returns:
        The dtype fullname. Python numbers alone give their default
        type: `int64` for an int.
    """
    if specs and all(spec == specs[0] for spec in specs) and specs[0][0] == "strong":
        # One dtype, covered or not (datetime64): itself.
        return _library_fullname(specs[0][1])
    operands: list[str | type] = []
    for kind, name in specs:
        operand = _rule_name(name) if kind == "strong" else _WEAK_TYPES.get(name)
        if operand is None:
            return None
        operands.append(operand)
    if not operands:
        return None
    answer = _rules.result_type(*operands)
    if isinstance(answer, Unknown):
        answer = answer.likely
    return _NUMPY + answer.value if isinstance(answer, Known) else None
