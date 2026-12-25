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


def test_a_function_used_as_a_value() -> None:
    # mypy applies `partial` and a decorator itself, so the words of a
    # string are variables of the function, as declared names are. A
    # formula over them is a size that is not known.
    assert _shapes("functions_as_values_ok.py") == [
        "(Any)", *["(Literal[5], Literal[4])"] * 5, "(Any)", "(Any)",
    ]
    assert _run_fixture("functions_as_values_ok.py") == ["(5, 4) (5, 4) (4,)"]


def test_a_wrong_argument_of_a_function_used_as_a_value() -> None:
    _check_marked("bad_functions_as_values.py")


def test_a_lambda_that_names_the_variable_of_its_call() -> None:
    # The arguments are read before mypy checks the call, where the
    # variable has no type yet: `t = Timer(0.0, lambda: t.cancel())`.
    result = run_mypy(FIXTURES / "lambda_names_own_target_ok.py")
    assert result.returncode == 0, result.stdout
    assert _run_fixture("lambda_names_own_target_ok.py") == ["Timer off 1 (4,)"]


def test_a_wrong_size_next_to_such_a_lambda_is_reported() -> None:
    _check_marked("bad_lambda_names_own_target.py")


def test_the_formula_a_function_returns_along_an_axis() -> None:
    # numty calls `func1d` itself, for one slice, with no call-site hook.
    assert _shapes("apply_along_axis_formulas_ok.py") == [
        "(A-1, B)", "(A, B-1, 2*B-2)", "(Literal[3], Literal[4])", "(Literal[3], Literal[4], Literal[8])",
    ]
    assert _run_fixture("apply_along_axis_formulas_ok.py") == ["(3, 4) (2, 5) (3, 4, 8)"]


def test_a_wrong_formula_along_an_axis_is_reported() -> None:
    _check_marked("bad_apply_along_axis_formulas.py")


def test_a_size_only_a_formula_names_under_a_decorator() -> None:
    # mypy finds nothing for the `N` of `(F64["N+1"]) -> F64[N]` when it
    # solves `(Callable[P, T]) -> Callable[P, T]`, and wrote `Never`.
    assert _shapes("decorated_formula_sizes_ok.py") == ["(N)", "(N-1)", "(N-1)", "(N-1)", "(Literal[3])"]
    assert _run_fixture("decorated_formula_sizes_ok.py") == ["(5,)", "(4,) (3,)"]


def test_a_wrong_size_under_a_decorator_is_reported() -> None:
    _check_marked("bad_decorated_formula_sizes.py")


def test_a_lambda_that_takes_what_another_returns() -> None:
    # The first lambda gave `A-1`, in the callee's own `A`, and the second
    # was checked against that.
    assert _shapes("chained_lambdas_ok.py") == ["(2*A-2)", "(K)", "(Literal[3])"]
    assert _run_fixture("chained_lambdas_ok.py") == ["(6,) (3,)", "(3,) (1,) (5,)"]


def test_a_wrong_size_from_chained_lambdas_is_reported() -> None:
    _check_marked("bad_chained_lambdas.py")
