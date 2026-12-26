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


def test_variables_of_one_condition_pair_and_those_of_two_keep_each_pair() -> None:
    assert _shapes("union_one_choice_ok.py") == ["(N-1) | (N)", "(N)", *["(N, Literal[3]) | (Literal[3])"] * 3]
    assert _run_fixture("union_one_choice_ok.py") == ["(4,)", "(5,)"] + ["(3,)"] * 5


def test_a_mismatch_between_variables_of_two_conditions_is_reported() -> None:
    _check_marked("bad_union_two_choices.py", ("--allow-redefinition",))


def test_a_local_of_a_union_variable_set_before_it_pairs_with_the_variable() -> None:
    _check_marked("union_set_before_use.py", ("--allow-redefinition",))
    assert _run_fixture("union_set_before_use.py") == ["ValueError"] * 2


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
    assert _run_fixture("functions_as_values_ok.py") == ["(5, 4) (5, 4) (4,)", "(2, 2) (3, 3) (3, 2) (3, 2)"]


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


def test_a_type_variable_that_is_no_size() -> None:
    # `Stack(1)` was a `Stack[Literal[1]]`, and a list of a method's own
    # `T` in an attribute was a "method-scoped dim".
    _check_marked("plain_type_vars.py")
    assert _run_fixture("plain_type_vars.py") == ["[0, 2] 3 [3, 4, 5] 1 [1]", "(3,) (3,)", "a (3,) 3 2 b"]


def test_the_checks_of_mypy_itself_stay() -> None:
    # A hook of the plugin takes the place of mypy's own: the fields of
    # `replace` were not checked and `Size.H.value` was `Any`.
    _check_marked("mypy_own_checks.py")
    shapes = reveals_by_line(run_mypy(FIXTURES / "mypy_own_checks.py")).values()
    assert [re.findall(r"Literal\[(\d)\]", text) for text in shapes] == [["2"], ["3"], ["4", "2"]]
    assert _run_fixture("mypy_own_checks.py") == ["(2,)", "(3,)", "TypeError", "(4, 2)", "3 1 {'n': 1}"]


def test_the_arguments_of_a_generic_class() -> None:
    _check_marked("class_arguments.py")
    assert _run_fixture("class_arguments.py") == ["(2, 3) () (2, 3, 4)", "(5, 3)", "(4,)"]


def test_a_formula_over_the_size_of_a_container() -> None:
    # `diffs(b: Box[N]) -> F64["N-1"]` was unknown, and two unknown sizes
    # of one result had one name.
    _check_marked("container_sizes.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "container_sizes.py"))
    assert [re.sub(r".*tuple\[(.*)\], numpy.dtype.*", r"\1", text) for text in shown.values()] == [
        "?U@120", "?U@121-1", "?U@122", "?U@127", "?U@127b", "?U@131",
        "Literal[4], Literal[9]", "Literal[2], Literal[8]", "Literal[6]", "Literal[2]",
    ]
    assert _run_fixture("container_sizes.py") == [
        "(2,) (2,)", "(1,)", "(2,)", "(2,)", "(4, 9)", "(2, 8)", "(6,)", "(2,)", "(3,)", "(4,)", "(3,)", "(3,)",
    ]


def test_a_dict_display_given_for_a_typed_dict() -> None:
    # `{"a": x}` is a plain dict without the parameter, and the size of the result was unknown.
    _check_marked("typed_dict_displays.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "typed_dict_displays.py"))
    assert [re.sub(r".*tuple\[(.*)\], numpy.dtype.*", r"\1", text) for text in shown.values()] == [
        "Literal[5]", "Literal[6]",
    ]
    assert _run_fixture("typed_dict_displays.py") == ["(5,)", "(6,)", "(4,)"]


def test_a_formula_in_an_alias() -> None:
    # `N` stayed bound in the module after `F64["N+1"]`, and `Edges[K]`
    # kept the `A+1` of the alias.
    _check_marked("formula_aliases.py")
    assert _run_fixture("formula_aliases.py") == ["[(3,), (3,)]", "[(3,), (4,)]", "[(3,), (4,)]", "(3,)", "(3,) 2"]


def test_a_lone_name_in_a_local_function() -> None:
    # The `N` of an inner `F64[N]` was not the `N` of an outer `F64["N D"]`.
    # A callable parameter then refused each array whose size is not a name of the function that has it.
    _check_marked("local_function_words.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "local_function_words.py")).values()
    assert [re.findall(r"tuple\[(.*?)\],", text) for text in shown] == [["N"], ["N-1"], ["Literal[3]"]]
    assert _run_fixture("local_function_words.py") == ["(5,)", "(4,)", "(3,)", "(5,)"]


def test_an_attribute_set_again_has_no_size_of_its_first_value() -> None:
    for flags in ((), ("--allow-redefinition",)):
        _check_marked("attributes_set_again.py", flags)
    shown = reveals_by_line(run_mypy(FIXTURES / "attributes_set_again.py")).values()
    assert [re.findall(r"tuple\[(.*?)\], ", text) for text in shown] == [["int"], ["int, Literal[3]"]]
    assert _run_fixture("attributes_set_again.py") == ["(2,) (1,) (1, 3) (3, 1) (8,) (1, 3)", "(2,)", "(1, 3)"]


def test_an_attribute_set_again_to_a_part_of_a_value() -> None:
    # `self.hits = np.where(m)[0]` in two methods kept the unknown size of the first one.
    for flags in ((), ("--allow-redefinition", "--local-partial-types")):
        _check_marked("attributes_set_again_parts.py", flags)
    assert _run_fixture("attributes_set_again_parts.py") == ["(4,) (2,) (4,) (0,)"]


def test_an_item_of_a_container_keeps_its_known_sizes() -> None:
    # The read was taken for an operation on an array, which can move an axis.
    _check_marked("container_items.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "container_items.py")).values()
    assert [re.sub(r".*tuple\[(.*)\], numpy.dtype.*", r"\1", text) for text in shown] == [
        *["int, Literal[3]"] * 8, "Literal[3]",
    ]
    assert _run_fixture("container_items.py") == [
        "(8, 3)", "train (8,)", "(2, 3)", "test (2,)", "(2, 3)", "(2, 3)", "(8, 3)", "(4, 3)", "(2, 3)", "(4, 3)",
        "(5, 3)", "(3,)",
    ]


def test_a_size_that_no_argument_gives_is_unknown() -> None:
    # mypy wrote `Never` for it, and asked for an annotation of the variable.
    _check_marked("unsolved_sizes.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "unsolved_sizes.py")).values()
    assert [re.sub(r".*tuple\[(.*)\], numpy.dtype.*", r"\1", text) for text in shown] == [
        "Literal[3], Any", "Literal[3], Literal[2]", "Literal[5], Literal[2]",
    ]
    assert _run_fixture("unsolved_sizes.py") == [
        "(3, 3) (3, 1) (3, 1) (3, 1) (3, 1) (3, 2)", "(3, 2) (3, 1)",
        "(3, 1) (3, 1) (3, 1) (3, 1) 1 (3, 1) (3, 1)", "(3, 1)", "(3, 2)", "(5, 2)",
    ]


def test_a_lambda_next_to_a_container() -> None:
    # The size that `xs: list[F64[N]]` gives was `Any` in the whole call.
    _check_marked("lambda_after_container.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "lambda_after_container.py")).values()
    assert [re.findall(r"tuple\[(.*?)\], ", text) for text in shown] == [["Literal[4]"]] * 4
    assert _run_fixture("lambda_after_container.py") == [*["(4,)"] * 4, "(2,) (4,) 0"]


def test_a_local_function_that_uses_no_outer_array() -> None:
    # Its `N` was the `N` of the `F64["N D"]` around it, so `map(unit, rows)` was refused for rows of size `D`.
    _check_marked("local_functions_of_their_own.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "local_functions_of_their_own.py")).values()
    assert [re.findall(r"tuple\[(.*?)\], ", text) for text in shown] == [["D"]] * 3
    assert _run_fixture("local_functions_of_their_own.py") == [*["(3,)"] * 3, "(2,) (3,) True (4,)", "1 (4,)"]


def test_a_replace_that_changes_a_size() -> None:
    # The new arrays were checked against the sizes of the old object.
    _check_marked("replaced_sizes.py")
    shown = reveals_by_line(run_mypy(FIXTURES / "replaced_sizes.py")).values()
    assert [re.sub(r".*tuple\[(.*)\], numpy.dtype.*", r"\1", text) for text in shown] == [
        "Literal[4], Any", "Literal[4], Literal[3]",
    ]
    assert _run_fixture("replaced_sizes.py") == [
        "(2, 3) (2,) (4, 3)", "(4, 5)", "(2, 3)", "(2,) (5,) (7,)",
    ]


def test_a_local_function_that_uses_an_outer_number() -> None:
    # `rng`, `len(x)` and `self.eps` counted as arrays, and the function got the `N` around it.
    _check_marked("local_functions_outer_values.py")
    assert _run_fixture("local_functions_outer_values.py") == [
        "(4, 3) (3,)", "(3,) (3,) (3,)", "(3,) (3,) (3,)", "(4,) (4,) (4,) (4,) 4.0 (3,)", "(3,)",
    ]


def test_replace_on_a_class_with_words() -> None:
    # `n` and `d` of a class that is not generic stayed in what `replace` asks for, and no array has them.
    _check_marked("replaced_words.py")
    assert _run_fixture("replaced_words.py") == ["(1, 2) (2, 2) (2, 2)", "(5, 2)", "(4, 3) (5, 3)"]
