"""Whose size a name is: a class's, a method's, a local function's, a branch's or a fold's."""
import re

from tests.test_static import FIXTURES, _errors_by_line, _run_fixture, reveals_by_line, run_mypy

_F64 = "numpy.dtype[numpy.float64]"
_BOOL = "numpy.dtype[numpy.bool[bool]]"


def _check_marked(name: str, flags: tuple[str, ...] = ()) -> None:
    """The fixture has an error of the code after `# E:` on each marked line and no other."""
    result = run_mypy(FIXTURES / name, flags=flags)
    lines = (FIXTURES / name).read_text().splitlines()
    marked = {i: found[1] for i, line in enumerate(lines, 1) if (found := re.search(r"# E: ([\w-]+)", line))}
    errors = _errors_by_line(result)
    assert sorted(errors) == sorted(marked), result.stdout
    for line, messages in errors.items():
        assert all(f"[{marked[line]}]" in message for message in messages), messages


def _shapes(name: str, flags: tuple[str, ...] = ()) -> list[str]:
    """The sizes of each revealed array of a clean fixture, in order."""
    result = run_mypy(FIXTURES / name, flags=flags)
    assert result.returncode == 0, result.stdout
    out = [text for _, text in sorted(reveals_by_line(result).items())]
    return [
        text.strip('"').replace("numpy.ndarray[tuple[", "(").replace(f"], {_F64}]", ")").replace(f"], {_BOOL}]", ")")
        for text in out
    ]


def test_a_class_argument_over_the_name_of_the_class() -> None:
    # The argument of `Pair[N]` is put in one time, also where it is a
    # formula over the caller's own N, and a name of the method is not a
    # name of the caller.
    assert _shapes("class_size_names_ok.py") == [
        "tests.fixtures.class_size_names_ok.Pair[N-1]", "(N-1)", "(N-2)", "(N-1)", "(N-2)", "(N-1)", "(N-2)",
        "(N-1, N-2)", "(2*N)", "(N-1)", "(N-2)",
        "(K, J)", "(J+K)", "(K-1, J-1)",
        "(K-1, J)", "(J+K-1)", "(K-2, J-1)",
        "(N)", "(N-1)", "(N+1, N)",
        "(K, N)", "(N, K)",
        "(N)", "(2*N+1)",
    ]
    assert _run_fixture("class_size_names_ok.py") == [
        "(5,)", "(4,)", "(5,)", "(4,)", "(5,)", "(4,)", "(5, 4)", "(12,)", "(5,)", "(4,)",
        "(6, 3)", "(9,)", "(5, 2)",
        "(6, 3)", "(9,)", "(5, 2)",
        "(6,)", "(5,)", "(6, 5)",
        "(5, 2)", "(2, 5)",
        "(5,)", "(11,)",
    ]


def test_a_wrong_class_or_method_size_is_reported() -> None:
    _check_marked("bad_class_size_names.py")


def test_a_local_function_has_the_sizes_around_it() -> None:
    assert _shapes("local_function_sizes_ok.py") == [
        "(N)", "(N-1, D+N)", "(?K@33)", "(n, k)", "(n-1, d)", "(n, k)", "(N, N)", "(N)", "(N-1)",
    ]
    assert _run_fixture("local_function_sizes_ok.py") == [
        "(5,)", "(4, 7)", "(4, 3)", "(3, 2)", "(4, 3)", "(2, 2)", "(4,)", "(3,)",
    ]


def test_a_mismatch_in_a_local_function_is_reported() -> None:
    _check_marked("bad_local_function_sizes.py")


def test_unions_of_one_branch_pair_in_an_operator() -> None:
    assert _shapes("union_branch_pairs.py", ("--allow-redefinition",)) == [
        "(N, D) | (?U@22, D)", "(N, D) | (?U@22, D)", "(N) | (?U@22)", "(D, N) | (D, (N+1)//2)",
    ]
    assert _run_fixture("union_branch_pairs.py") == [
        "(5, 2)", "(5, 2)", "(5,)", "(3, 3)", "(3, 3)", "(3,)", "(2, 3)",
    ]


def test_a_mismatch_in_a_pair_of_one_branch_is_reported() -> None:
    _check_marked("bad_union_branch_pairs.py", ("--allow-redefinition",))


def test_unions_of_one_branch_pair_in_a_call() -> None:
    result = run_mypy(FIXTURES / "union_branch_calls_ok.py", flags=("--allow-redefinition",))
    assert result.returncode == 0, result.stdout
    assert _run_fixture("union_branch_calls_ok.py") == []


def test_operands_of_one_variable_pair_and_others_keep_each_pair() -> None:
    crossed = "(N-1, N-1) | (N-1, N) | (N, N-1) | (N, N)"
    assert _shapes("union_one_source_ok.py") == [
        *["(N-1, N-1) | (N, N)"] * 3, *["(D-1, D-1) | (D, D)"] * 2, "(D, N) | (N, D)", "(D) | (N)",
        "(N) | (N, K)", "Any | (N, K)", "(Literal[7], Literal[2]) | (Literal[7])",
        "(Literal[3]) | float", "(Literal[3]) | bool", *["(K, 2*D) | (N, 2*D)"] * 2,
        *[crossed] * 3, "(N, N) | (N, Literal[3]) | (Literal[3], N) | (Literal[3], Literal[3])",
    ]
    assert _run_fixture("union_one_source_ok.py") == [
        *["(4, 4)"] * 6, "(2, 2)", "(2, 2)", "(4, 4)", "(4, 4)", "(3, 5)", "(4, 7)", "(3,)", "(4,)", "(5,)", "(5,)",
        "(5, 3)", "(5, 3)", "(7, 2)", "(7,)", "(3,)", "(3,)", "()", "()", "(3, 10)", "(3, 10)", "(7, 10)", "(7, 10)",
        "(3, 4)", "(3, 3)", "(3, 4)",
    ]


def test_a_mismatch_between_operands_of_one_variable_is_reported() -> None:
    _check_marked("bad_union_one_source.py")


def test_a_fold_of_sizes_is_an_int() -> None:
    assert _shapes("folded_sizes_ok.py") == ["(int)"] * 7 + ["(N)", "(N)", "(N) | Literal[0]"] + ["(int)"] * 2
    assert _run_fixture("folded_sizes_ok.py") == [
        "(12,)", "(12,)", "(16,)", "(16,)", "(16,)", "(9,)", "(8,)", "(4,)", "(4,)", "(4,)", "(16,)", "(16,)",
    ]


def test_an_unknown_size_that_self_holds_is_silent() -> None:
    _check_marked("attribute_selections.py")
    assert _run_fixture("attribute_selections.py") == ["(2,)", "(3,)"]


def test_a_formula_of_a_class_follows_the_receiver() -> None:
    assert _shapes("class_formula_members_ok.py") == [
        "(K-1, N)", "(K-1, N)", "(K-1, N)", "(N+1) | (K+1)", "(Any)", "(K+1)", "(K-1, N)", "(N-1)", "(K+N)",
        "(K)", "(K-1)", "(K-1)",
    ]
    assert _run_fixture("class_formula_members_ok.py") == [
        "(4, 3)", "(4, 3)", "(4, 3)", "(6,)", "(6,)", "(6,)", "(4, 3)", "(2,)", "(8,)", "(5,)", "(4,)", "(4,)",
    ]


def test_a_wrong_size_next_to_a_class_formula_is_reported() -> None:
    _check_marked("bad_class_formula_members.py")


def test_a_formula_is_the_one_of_the_class_that_declares_it() -> None:
    _check_marked("class_formula_owner.py")
    assert _run_fixture("class_formula_owner.py") == ["(3,) (4,) (6,)", "(4,) (6,) (5,)"]


def test_the_fields_of_a_named_tuple_and_a_typed_dict() -> None:
    assert _shapes("tuple_field_sizes_ok.py") == [
        "(Any)", "(Any)", "(K-1)", "(N-1)", "(K-1)", "(Any)", "(K-1)",
    ]
    assert _run_fixture("tuple_field_sizes_ok.py") == ["(4,)"] * 10


def test_a_wrong_field_of_a_named_tuple_is_reported() -> None:
    _check_marked("bad_tuple_field_sizes.py")


def test_a_product_is_not_one_of_the_sizes() -> None:
    _check_marked("bad_folded_sizes.py")
