"""What numty_infer writes for code that runs is accepted by numty, and a wrong call of it is still reported.

Each case is a function, its right calls, the annotations it gets, and one
wrong call. The right calls and the wrong one also run in the real library.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import pytest

from numty_infer import infer_repo
from tests.test_static import run_mypy


class Case(NamedTuple):
    code: str  # the function `f`, or the module class `F`
    calls: tuple[str, ...]
    signature: str
    wrong: str | None = None


def _ones(*shapes: tuple[int, ...]) -> str:
    return f"f({', '.join(f'np.ones({shape})' for shape in shapes)})"


_NUMPY = {
    # `np.eye(n)` meets one axis of `x @ x.T`, which is not an axis of `x` of another size.
    "gram_and_eye": Case(
        "def f(x):\n    n, d = x.shape\n    return x @ x.T + np.eye(n) * 1e-3",
        (_ones((4, 3)),),
        'x: F64["n d"])',
    ),
    "gram_and_eye_of_the_other_axis": Case(
        "def f(x, k):\n    n, d = x.shape\n    g = x.T @ x\n    return np.linalg.inv(g + k * np.eye(d))",
        ("f(np.ones((4, 3)), 0.1)",),
        'x: F64["n d"], k)',
    ),
    # The body says that the axes differ, unless the calls say the opposite.
    "axes_named_apart": Case(
        "def f(x, h):\n    b, t, d = x.shape\n    q = np.stack(np.split(x, h, axis=2))\n"
        "    a = np.exp(q @ np.swapaxes(q, -1, -2))\n    return (a @ q).sum()",
        ("f(np.ones((2, 5, 8)), 2)",),
        'x: F64["b t d"], h)',
    ),
    "axes_named_apart_and_equal_in_each_call": Case(
        "def f(a):\n    n, m = a.shape\n    for _ in range(2):\n        a = (a + a.T) / 2\n    return a.sum()",
        (_ones((3, 3)),),
        'a: F64["int int"])',
    ),
    "normal_equations": Case(
        "def f(x, y, k):\n    n, d = x.shape\n"
        "    return np.linalg.solve(x.T @ x + k * np.eye(d), x.T @ y)",
        ("f(np.ones((9, 3)), np.ones(9), 0.1)",),
        'x: F64["n d"], y: F64[n], k)',
    ),
    # An operand of a join is a result whose shape is not known, since one of its sizes is `int`.
    "join_of_a_result": Case(
        "def f(x, mu):\n    return np.concatenate([x, x - mu], axis=1)",
        (_ones((4, 3), (1, 3)),),
        'x: F64["n m"], mu: F64["int m"]) -> F64["int int"]',
        _ones((4, 3), (4, 1, 3)),
    ),
    "stack_of_a_result": Case(
        "def f(x, s):\n    return np.vstack((x, x * s))",
        (_ones((5, 2), (5, 1)), _ones((7, 3), (7, 1))),
        'x: F64["n m"], s: F64["n int"]) -> F64["int int"]',
        _ones((5, 2), (5, 1, 1)),
    ),
    # An array of size 1 against a computed size.
    "gate": Case(
        "def f(a, b, w):\n    return w * np.concatenate([a, b], axis=1)",
        (_ones((5, 2), (5, 4), (5, 1)), _ones((7, 3), (7, 1), (7, 1))),
        'a: F64["n m"], b: F64["n k"], w: F64["n int"])',
        _ones((5, 2), (4, 4), (5, 1)),
    ),
    "weights": Case(
        "def f(a, b, w):\n    return w * np.concatenate([a, b], axis=1)",
        (_ones((5, 2), (5, 4), (5, 6)),),
        'a: F64["n m"], b: F64["n k"], w: F64["n m+k"]) -> F64["n m+k"]',
        _ones((5, 2), (5, 4), (5, 5)),
    ),
    "column": Case(
        "def f(b, x):\n    return b + x.reshape(-1, 1)",
        (_ones((1, 4), (2, 3)),),
        'b: F64["int n"], x: F64["m k"])',
    ),
    "joined_with_its_factor": Case(
        "def f(x, bias):\n    full = np.concatenate([x, bias], axis=1)\n    return full * bias",
        (_ones((5, 4), (5, 1)),),
        'x: F64["n m"], bias: F64["n 1"]) -> F64["n m+1"]',
        _ones((5, 4), (5, 2)),
    ),
    # Two calls that repeat the other array, and two calls that repeat none.
    "both_ways": Case(
        "def f(a, b):\n    return a * b",
        (_ones((6, 2), (6, 1)), _ones((6, 1), (6, 2))),
        'a: F64["n int"], b: F64["n int"])',
        _ones((6, 2), (5,)),
    ),
    "square_of_size_one": Case(
        "def f(x, y):\n    z = y @ y\n    return x * y, z",
        (_ones((4, 4), (4, 4)), _ones((5, 3), (1, 1))),
        'x: F64["n m"], y: F64["int int"])',
        _ones((5, 3), (4,)),
    ),
    "one_column_only": Case(
        "def f(x, y):\n    return np.squeeze(x, 1)[1:] * np.diff(y)",
        (_ones((4, 1), (4,)),),
        'x: F64["n 1"], y: F64[n]) -> F64["n-1"]',
        _ones((4, 2), (4,)),
    ),
    "a_joined_array_of_the_other_size": Case(
        "def f(x, y):\n    x = y + x\n    z = np.concatenate([x, y], axis=0)\n    return z",
        (_ones((1,), (4, 4)), _ones((1, 1), (2, 2))),
        'x, y: F64["n m"])',
    ),
    "equal_sizes": Case(
        "def f(a, b):\n    return a * b",
        (_ones((6, 2), (6, 2)), _ones((6, 1), (6, 1))),
        'a: F64["n m"], b: F64["n m"]) -> F64["n m"]',
        _ones((6, 2), (6, 3)),
    ),
    # `a-1 == 1 or b-1 == 1 or a-1 == b-1`
    "trapezoids": Case(
        "def f(y, x):\n    return 0.5 * (y[1:] + y[:-1]) * np.diff(x)",
        (_ones((5,), (5,)),),
        'y: F64[n], x: F64[n]) -> F64["n-1"]',
        _ones((5,), (4,)),
    ),
    "area": Case(
        "def f(x, y):\n    dx = x[1:] - x[:-1]\n    mid = (y[1:] + y[:-1]) / 2\n    return (mid * dx).sum()",
        (_ones((6,), (6,)), _ones((9,), (9,))),
        "x: F64[n], y: F64[n])",
        _ones((6,), (7,)),
    ),
    "two_offsets": Case(
        "def f(x, y):\n    return x[1:] * y[2:]",
        (_ones((5,), (6,)),),
        'x: F64[n], y: F64["n+1"]) -> F64["n-1"]',
        _ones((5,), (5,)),
    ),
    "two_offsets_with_one_item": Case(
        "def f(x, y):\n    return x[1:] * y[2:]",
        (_ones((2,), (6,)), _ones((5,), (6,))),
        "x: F64[int], y: F64[n])",
        "f(np.ones((2, 2)), np.ones(6))",
    ),
    # Two arrays with no more than two items give nothing.
    "slopes": Case(
        "def f(y, x):\n    return (y[2:] - y[:-2]) / (x[2:] + x[:-2])",
        (_ones((7,), (7,)),),
        'y: F64[n], x: F64[n]) -> F64["n-2"]',
        _ones((7,), (9,)),
    ),
    "inner_part": Case(
        "def f(u, h):\n    return u[:, 1:-1] * h[1:-1] + np.diff(u, n=2, axis=1)",
        (_ones((3, 7), (7,)), _ones((3, 2), (2,))),
        'u: F64["n m"], h: F64[m]) -> F64["n m-2"]',
        _ones((3, 7), (9,)),
    ),
    "inner_part_and_its_size": Case(
        "def f(u, h):\n    return (u[2:] - 2 * u[1:-1] + u[:-2]) / h",
        (_ones((9,), (7,)),),
        'u: F64["n+2"], h: F64[n]) -> F64[n]',
        _ones((9,), (9,)),
    ),
    "inner_part_of_three_items": Case(
        "def f(y, x):\n    return y[2:] * x[2:]",
        (_ones((7,), (3,)),),
        "y: F64[n], x: F64[int])",
    ),
    "inner_parts_that_are_empty": Case(
        "def f(y, x):\n    return y[2:] * x[2:]",
        (_ones((1,), (0,)), _ones((7,), (7,))),
        "y: F64[int], x: F64[int])",
    ),
    # `x` has one column, so the other two repeat it, and have one size.
    "two_rows_that_meet_one_size": Case(
        "def f(x, mu, s):\n    return ((x - mu) / s) ** 2 - np.log(s)",
        (_ones((9, 1), (2,), (2,)),),
        'x: F64["n int"], mu: F64[m], s: F64[m])',
        _ones((9, 1), (2,), (3,)),
    ),
    "one_column_and_one_mean": Case(
        "def f(x, mu, s):\n    return ((x - mu) / s) ** 2",
        (_ones((9, 1), (1,), (2,)),),
        'x: F64["n int"], mu: F64[int], s: F64[m])',
    ),
    # `p[rows, y]` is not followed, and takes a `y` as long as `p`.
    "positions": Case(
        "def f(p, y):\n    return -np.log(p[np.arange(len(y)), y]).mean()",
        ("f(np.ones((4, 3)), np.zeros(4, dtype=np.int64))",),
        'p: F64["n m"], y: I64[int])',
        "f(np.ones(4), np.zeros(4, dtype=np.int64))",
    ),
    "positions_that_have_their_own_size": Case(
        "def f(p, y):\n    return p[y, 0]",
        ("f(np.ones((4, 3)), np.zeros(6, dtype=np.int64))",),
        'p: F64["n m"], y: I64[k])',
        "f(np.ones(4), np.zeros(6, dtype=np.int64))",
    ),
    "mask": Case(
        "def f(x, m):\n    return x[m > 0]",
        (_ones((4,), (4,)),),
        "x: F64[n], m: F64[int])",
    ),
    "optional_mask": Case(
        "def f(x, mask=None):\n    n, m = x.shape\n    if mask is not None:\n        x = x * mask\n    return x.sum()",
        (_ones((4, 3), (4, 3)),),
        'x: F64["n m"], mask: F64["int int"] | None = None)',
    ),
    "blocks": Case(
        "def f(a, b):\n    return np.block([[a, b]])",
        (_ones((4, 3), (4, 2)),),
        'a: F64["n m"], b: F64["int k"])',
        _ones((4, 3), (4, 3, 2)),
    ),
    "loop": Case(
        "def f(x, w):\n    t = 0.0\n    for row in x:\n        t = t + row @ w\n    return t",
        (_ones((2, 3), (3,)),),
        'x: F64["n m"], w: F64[int])',
        _ones((2, 3), (3, 1, 1)),
    ),
    "a_branch_that_reads_one_of_them": Case(
        "def f(x, w):\n    if x[0, 0] > 1:\n        print(x[0])\n    return x.sum(axis=0), w.sum(axis=0)",
        (_ones((2, 3), (3, 4)),),
        'x: F64["n m"], w: F64["k p"])',
    ),
    "a_branch_that_logs_both": Case(
        "def log(*values):\n    pass\n\n\n"
        "def f(x, w):\n    if x[0, 0] > 1:\n        log(x, w)\n    return x.sum(axis=0), w.sum(axis=0)",
        (_ones((2, 3), (2, 3)),),
        'x: F64["n m"], w: F64["k p"])',
    ),
    # The parts of a returned tuple run in each call, and so does the argument of `float`.
    "pair": Case(
        "def f(y, t0):\n    z = y * 2.0\n    return z, np.where(y > 0, y, t0)",
        (_ones((4,), (4,)),),
        "y: F64[n], t0: F64[n])",
        _ones((4,), (5,)),
    ),
    "plain_number": Case(
        "def f(x, w):\n    return float((x @ w).sum())",
        (_ones((2, 3), (3, 4)),),
        'x: F64["n m"], w: F64["m k"])',
        _ones((2, 3), (2, 4)),
    ),
    "a_function_that_is_not_followed": Case(
        "def g(x, w):\n    for _ in range(2):\n        x = x * w\n    return x\n\n\n"
        "def f(x, w):\n    return g(x, w)",
        (_ones((2, 3), (2, 3)),),
        'x: F64["n m"], w: F64["int int"])',
    ),
    # One label is one size.
    "product": Case(
        'def f(a, b):\n    return np.einsum("ij,jk->ik", a, b)',
        (_ones((4, 3), (3, 5)),),
        'a: F64["i j"], b: F64["j k"]) -> F64["i k"]',
        _ones((4, 3), (4, 5)),
    ),
    "bilinear": Case(
        'def f(u, w, v):\n    return np.einsum("bi, ij, bj -> b", u, w, v)',
        (_ones((5, 2), (2, 3), (5, 3)),),
        'u: F64["b i"], w: F64["i j"], v: F64["b j"]) -> F64[b]',
        _ones((5, 2), (2, 3), (4, 3)),
    ),
    "attention": Case(
        'def f(q, k, v):\n    s = np.einsum("btd,bsd->bts", q, k)\n    return np.einsum("bts,bsd->btd", s, v)',
        (_ones((2, 5, 3), (2, 4, 3), (2, 4, 6)),),
        'q: F64["b t d"], k: F64["b s d"], v: F64["b s n"]) -> F64["b t n"]',
        _ones((2, 5, 3), (2, 4, 3), (2, 5, 6)),
    ),
    "diagonal": Case(
        'def f(a):\n    return np.einsum("ii->i", a)',
        (_ones((3, 3)),),
        'a: F64["i i"]) -> F64[i]',
        _ones((3, 4)),
    ),
    "label_of_size_one": Case(
        'def f(a, b):\n    return np.einsum("ij,ij->ij", a, b)',
        (_ones((5, 2), (1, 2)),),
        'a: F64["i j"], b: F64["int j"])',
        _ones((5, 2), (1, 2, 2)),
    ),
    "total": Case(
        'def f(a, b):\n    return np.einsum("i,i", a, b)',
        (_ones((5,), (5,)),),
        "a: F64[i], b: F64[i])",
        _ones((5,), (4,)),
    ),
    # The unpacked array has the axes of the other one too, which the calls show.
    "rebound_to_a_larger_array": Case(
        "def f(x, c):\n    x = x - c\n    k, d = x.shape\n    return (x ** 2).sum(axis=1)",
        (_ones((2,), (6, 2)),),
        'x: F64[n], c: F64["m n"]) -> F64[m]',
        _ones((3,), (6, 2)),
    ),
    "rebound_with_a_row": Case(
        "def f(x, c):\n    x = x - c\n    k, d = x.shape\n    return x",
        (_ones((6, 2), (2,)),),
        'x: F64["k d"], c: F64[d]) -> F64["k d"]',
        _ones((2,), (2,)),
    ),
    # The sizes of `y` have names in the body, so `x` gives way.
    "index_by_a_named_size": Case(
        "def f(x, y):\n    k = y.shape[0]\n    return x[np.arange(k), 0] * y",
        (_ones((3, 5), (3,)),),
        'x: F64["int n"], y: F64[k])',
        _ones((3,), (3,)),
    ),
    # A call shows that two sizes differ, and says nothing of two that are equal.
    "distances": Case(
        "def f(x, y):\n    n, d = x.shape\n    m, e = y.shape\n    out = np.zeros((n, m))\n    for i in range(n):\n"
        "        for j in range(m):\n            out[i, j] = ((x[i] - y[j]) ** 2).sum()\n    return out",
        (_ones((5, 3), (7, 3)),),
        'x: F64["n d"], y: F64["m int"]) -> F64["n m"]',
        _ones((5, 3), (7, 3, 1)),
    ),
    # But not when the call does not run the part, when an axis has size 1, or after `x[1:]`.
    "a_branch_that_a_call_does_not_run": Case(
        "def f(x, w, scale):\n    if scale:\n        x = x * w[:, None]\n    return x.sum()",
        ("f(np.ones((4, 3)), np.ones(4), True)", "f(np.ones((4, 3)), np.ones(5), False)"),
        'x: F64["n m"], w: F64[int], scale)',
    ),
    "a_branch_for_the_calls_that_give_it": Case(
        "def f(p, y=None):\n    if y is not None:\n        p = p[y, :]\n    return p.sum()",
        ("f(np.ones((4, 3)), np.zeros(6, dtype=np.int64))", "f(np.ones((4, 3)))"),
        'p: F64["n m"], y: I64[k] | None = None)',
    ),
    "a_mask_of_one_column": Case(
        "def f(x, mask):\n    for _ in range(2):\n        x = x * mask\n    return x.sum()",
        (_ones((4, 3), (4, 1)),),
        'x: F64["n m"], mask: F64["int int"])',
    ),
    "steps_in_a_loop": Case(
        "def f(y, dt):\n    total = 0.0\n    for _ in range(2):\n        total = total + (y[1:] * dt).sum()\n"
        "    return total",
        (_ones((5,), (4,)),),
        "y: F64[n], dt: F64[int])",
    ),
    # Two axes of one array.
    "a_sum_with_the_transpose_in_a_loop": Case(
        "def f(a):\n    for _ in range(2):\n        a = (a + a.T) / 2\n    return a.sum()",
        (_ones((3, 3)),),
        'a: F64["int int"])',
    ),
    "gram_matrix_in_a_loop": Case(
        "def f(x, w):\n    for _ in range(2):\n        w = w - x.T @ (x @ w)\n        g = np.linalg.inv(x.T @ x)\n"
        "    return g.sum() + w.sum()",
        ("f(np.eye(4, 3), np.ones(3))",),
        'x: F64["n m"], w: F64[int])',
    ),
    "rows_by_the_number_of_columns": Case(
        "def f(a):\n    return a[np.arange(a.shape[1])].sum(), a.sum(axis=0)",
        (_ones((3, 3)),),
        'a: F64["int int"])',
    ),
    "a_size_that_the_body_states": Case(
        "def f(x, shift):\n    if shift:\n        x = x + np.eye(3)\n    return x.sum()",
        ("f(np.ones((3, 3)), True)", "f(np.ones((3, 3)), False)"),
        'x: F64["int int"], shift)',
    ),
    # Three numbers meet the last axis only, and the other array has the same one.
    "three_numbers": Case(
        "def f(a, b):\n    return ((a - b) * np.array([1.0, 2.0, 0.5])).sum()",
        (_ones((7, 3), (7, 3)),),
        'a: F64["n m"], b: F64["n m"])',
        _ones((7, 3), (8, 3)),
    ),
    "weights_of_the_last_axis": Case(
        "def f(x):\n    b, h, w, c = x.shape\n    return x @ np.array([0.3, 0.6, 0.1]) / np.ones(h)[:, None]",
        (_ones((2, 4, 5, 3)),),
        'x: F64["b h w c"])',
        _ones((4, 3)),
    ),
    "one_row_for_each_position": Case(
        "def f(p, y):\n    return ((p - np.eye(10)[y]) ** 2).sum()",
        ("f(np.ones((4, 10)), np.zeros(4, dtype=np.int64))",),
        'p: F64["n m"], y: I64[int])',
    ),
    "a_stack_of_square_arrays": Case(
        "def f(a):\n    for _ in range(2):\n        a = a + np.array([[1.0, 0.0], [0.0, 1.0]])\n    return a.sum()",
        (_ones((5, 2, 2)),),
        'a: F64["n int int"])',
    ),
    # The part that an assignment writes to needs sizes too.
    "assignment_to_a_mask": Case(
        "def f(x, mask):\n    out = x.copy()\n    out[mask] = 0.0\n    return out",
        ("x = np.ones((3, 4))\nf(x, x > 0.5)",),
        'x: F64["n m"], mask: Bool["int int"]) -> F64["n m"]',
    ),
    "assignment_in_place_to_a_mask": Case(
        "def f(x, y, z):\n    out = x * 2\n    out[y == z] -= 1.0\n    return out",
        (_ones((3, 4), (3,), (3,)),),
        'x: F64["n m"], y: F64[int], z: F64[int]) -> F64["n m"]',
    ),
    # `y[i - 1]` is a row of `y`, and not a part of another size.
    "the_row_before": Case(
        "def f(y0, t):\n    y = np.zeros((len(t), len(y0)))\n    y[0] = y0\n    for i in range(1, len(t)):\n"
        "        y[i] = y[i - 1] + (t[i] - t[i - 1]) * np.sin(y[i - 1])\n    return y",
        (_ones((2,), (11,)),),
        'y0: F64[n], t: F64[m]) -> F64["m n"]',
        _ones((2, 3), (11,)),
    ),
    # Both arrays have size 1 there in the same call, and none of them is repeated.
    "size_one_in_each_array": Case(
        "def f(p, y):\n    e = p - y\n    return e, p[1:] - p[:-1]",
        (_ones((1, 3), (1, 3)), _ones((4, 3), (4, 3))),
        'p: F64["n m"], y: F64["n m"])',
        _ones((4, 3), (3, 3)),
    ),
    "size_one_in_one_array": Case(
        "def f(p, y):\n    e = p - y\n    return e, p[1:] - p[:-1]",
        (_ones((1, 3), (1, 3)), _ones((1, 3), (4, 3))),
        'p: F64["int n"], y: F64["m n"])',
        _ones((4, 3), (5, 2, 3)),
    ),
    "complex_and_real": Case(
        "def f(q, w):\n    r, c = q.shape\n    return q * 2, w * 2",
        ("f(np.zeros((2, 5), dtype=np.complex128), np.ones(2))", "f(np.zeros((2, 5)), np.ones(3))"),
        "q, w: F64[n])",
    ),
    # `f` gets another type or more axes than `g` gets.
    "scaled_before_it_is_passed_on": Case(
        "def f(x):\n    return x - x.min()\n\n\ndef g(x):\n    x = x / 255\n    return f(x)",
        ("g(np.zeros((4, 5), dtype=np.uint8))",),
        'x: F64["n m"]) -> F64["n m"]',
    ),
    "passed_on_with_more_axes": Case(
        "def f(d):\n    return np.exp(-0.5 * d ** 2)\n\n\ndef g(x):\n    return f(x[:, None] - x)",
        ("g(np.linspace(0, 1, 5))",),
        'd: F64["n m"]) -> F64["n m"]',
    ),
    # `f` gets what `g` gets, and `g` gets arrays of one and of two axes.
    "called_through_another_function": Case(
        "def f(x):\n    return x / x.sum()\n\n\ndef g(x):\n    return f(x) * 100",
        ("g(np.ones(6))", "g(np.ones((2, 3)))", "f(np.ones((2, 3)))"),
        "x)",
    ),
    "called_with_a_local_name": Case(
        "def f(x):\n    return x / x.sum()\n\n\ndef g(raw):\n    x = np.asarray(raw)\n    y = x * 2\n    return f(y)",
        ("g(np.ones(4))", "g(np.ones((5, 2)))", "f(np.ones((5, 2)))"),
        "x)",
    ),
    "called_with_one_rank": Case(
        "def f(x):\n    return x / x.sum()\n\n\ndef g(raw):\n    x = np.asarray(raw)\n    return f(x)",
        ("g(np.ones((4, 1)))", "g(np.ones((5, 2)))"),
        'x: F64["n m"]) -> F64["n m"]',
    ),
    # `g` writes `F64[int]` for its array, whose rank is known.
    "called_with_a_size_of_int": Case(
        "def f(v):\n    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])\n\n\n"
        "def g(v, t):\n    k = f(v / np.linalg.norm(v))\n    return np.eye(3) + t * k + (1 - t) * k @ k",
        ("g(np.ones(3), 0.1)",),
        "v: F64[n])",
        "f(np.ones(()))",
    ),
    "called_in_a_loop": Case(
        "def f(x, y, w):\n    return x.T @ (x @ w - y) / len(y)\n\n\n"
        "def g(x, y):\n    w = np.zeros(x.shape[1])\n    for _ in range(3):\n"
        "        w = w - 0.1 * f(x, y, w)\n    return w",
        (_ones((6, 2), (6,)).replace("f(", "g("),),
        'x: F64["n m"], y: F64[n], w: F64[m]) -> F64[m]',
        _ones((6, 2), (5,), (2,)),
    ),
    "called_in_a_branch_of_another_function": Case(
        "def f(x):\n    return x / x.sum()\n\n\ndef g(x):\n    return f(x) if x.ndim == 2 else x",
        ("g(np.ones(6))", "g(np.ones((2, 3)))", "f(np.ones((2, 3)))"),
        'x: F64["n m"]) -> F64["n m"]',
    ),
    "called_after_a_check": Case(
        "def f(x):\n    return x * 2\n\n\ndef g(x):\n    assert x.ndim == 2\n    return f(x)",
        ("g(np.ones((2, 3)))",),
        'x: F64["n m"]) -> F64["n m"]',
        "g(np.ones(3))",
    ),
}

_TORCH = {
    "attention": Case(
        'def f(q, k):\n    return torch.einsum("btd,bsd->bts", q, k).softmax(-1)',
        ("f(torch.ones(2, 5, 3), torch.ones(2, 4, 3))",),
        'q: F32["b t d"], k: F32["b s d"]) -> F32["b t s"]',
        "f(torch.ones(2, 5, 3), torch.ones(2, 4, 6))",
    ),
    "stack_of_a_result": Case(
        "def f(x, mu):\n    return torch.stack([x, x - mu])",
        ("f(torch.ones(4, 2), torch.ones(1, 2))",),
        'x: F32["n m"], mu: F32["int m"]) -> F32["int int int"]',
        "f(torch.ones(4, 2), torch.ones(4, 1, 2))",
    ),
    **{
        f"conv_{given}".replace(", ", "_"): Case(
            f"class F(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
            f"        self.conv = nn.Conv{dims}d(4, 6, 3, padding=1)\n\n"
            "    def forward(self, x):\n        return self.conv(x)\n\nf = F()",
            (f"f(torch.ones({given}))",),
            f'self, x: F32["{taken}"]) -> F32["{taken.replace("4", "6")}"]',
            f"f(torch.ones({given.replace('4', '5')}))",
        )
        for dims, given, taken in [
            (1, "4, 9", "4 n"), (1, "2, 4, 9", "n 4 m"), (2, "4, 9, 11", "4 n m"), (2, "2, 4, 9, 11", "n 4 m k"),
        ]
    },
}


def _check(cases: dict[str, Case], header: str, tmp_path: Path) -> None:
    """Infer all functions in one run, one file each: a failure in one of them must not stop the others."""
    for name, case in cases.items():
        calls = "\n".join(case.calls)
        (tmp_path / f"{name}.py").write_text(f"{header}\n\n{case.code}\n\n{calls}\n")
        exec(f"{header}\n{case.code}\n{calls}", {"__name__": name})
        if case.wrong is not None:
            with pytest.raises((ValueError, RuntimeError, IndexError, AssertionError)):
                exec(f"{header}\n{case.code}\n{case.wrong}", {"__name__": name})
    result = infer_repo([tmp_path], verify=True)
    found = {path.stem: res.source_out for path, res in result.files.items()}
    signatures = {name: "\n".join(re.findall(r"def (?:f|forward)\((.*):$", text, re.M)) for name, text in found.items()}
    assert signatures == {name: case.signature for name, case in cases.items()}
    assert result.verified is True, "\n".join(diag.raw for diag in result.verify_diagnostics)

    for name, case in cases.items():
        if case.wrong is not None:
            (tmp_path / f"{name}.py").write_text(f"{found[name]}\n{case.wrong}  # wrong\n")
    out = run_mypy(*(tmp_path / f"{name}.py" for name in cases), flags=("--allow-redefinition",)).stdout
    for name, case in cases.items():
        wrong = found[name].count("\n") + 2
        lines = {int(line) for line in re.findall(rf"/{name}\.py:(\d+): error", out)}
        assert lines == (set() if case.wrong is None else {wrong}), out


def test_numpy(tmp_path: Path) -> None:
    _check(_NUMPY, "import numpy as np", tmp_path)


def test_torch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _check(_TORCH, "import torch\nfrom torch import nn", tmp_path)
