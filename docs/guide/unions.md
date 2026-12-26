# Unions that check every member

A union-typed array (`(N, K, M) | (N, 1, M)`, or a loop variable over mixed shapes) solves once per member and unions the results, so bodies that used to dissolve to `Any` now check each shape:

```python
b = np.where(valid, distance, np.inf)  # union in, union of precise out
clean = [np.where(np.isfinite(v), v, np.nan) for v in (p1, p2)]
```

Members pair index-wise, which is exact for co-derived unions (the same value mapped through ops — the overwhelmingly common source): `np.append(1 - y, y, axis=1)` and `np.concatenate([x, x])` with `y`, `x` unions pair the first member with the first, never across. Unrelated unions of different member counts bail out instead of guessing. Operands made of one union variable pair index-wise in each operator, index and call: `u + u`, `y[:, None] - y`, `Z.T @ Z`, `y - y.mean(axis=0)`, `A[np.arange(len(A)), A.argmax(axis=1)]`. A local bound once counts as the value it is bound to (`sd = Z.std(axis=0)`), until the variable in that value is bound again. Two variables that one choice makes count as one: both changed in the same branches (`if skip: X = X[1:]; y = y[1:]`), or both of one condition (`M = A[1:] if skip else A; v = b[1:] if skip else b`). With two conditions, a call such as `np.linalg.solve(M, v)` or `M.clip(v, None)` checks every member of one with every member of the other. Other dunder ops with unions on both sides go through mypy's own matching, which asks for every member of one with every member of the other, so `p[:, None] * q` with `p = x[1:] if a else x` and `q = x[1:] if b else x` has four members. When the members of the same place fit and a pair of different places does not, numty keeps the pairs of the same place only. So after `if skip: x = x[ok]; y = y[ok]` (with `allow_redefinition`), `x * y[:, None]` of an `(N, D) | (?U, D)` and an `(N, 1) | (?U, 1)` array is `(N, D) | (?U, D)` with no report. A mismatch in the pair of any place is reported (`tests/fixtures/union_branch_pairs.py`, `tests/fixtures/bad_union_branch_pairs.py`, `tests/fixtures/union_one_source_ok.py`, `tests/fixtures/bad_union_one_source.py`, `tests/fixtures/union_one_choice_ok.py`, `tests/fixtures/bad_union_two_choices.py`).

`np.atleast_1d` / `atleast_2d` / `atleast_3d` of a union keep the stubs' answer (see [Narrowing on `.ndim`](#narrowing-on-ndim) for why). `.shape` of a union keeps a literal size as a literal on an axis where the members differ, so `U.shape[0]` of `(N, N) | (0, 0)` is `N | Literal[0]`, and `np.zeros(U.shape[0])` is `(N,) | (0,)` (`np.empty((U.shape[0], 3))` is `(N, 3) | (0, 3)`). An axis with one size on every member widens to `int` in a local, as on a single array. A union value written with `out[i] = v`, `out[0, 0] = v` or `t += v` is checked per member: each array member must fit the target. A union target (`v += U.sum(axis=0)` with `v = np.zeros(U.shape[0])`) keeps each member's shape when one member of the value fits it in place, and is reported when none does. When the left operand is a single array and the right operand is a union (`x + u`, `x += u`), every array member of `u` must broadcast with `x`.

## Narrowing on `.ndim`

Code that takes one point or many, a scalar or a matrix, dispatches on `.ndim`. A test `x.ndim == c` (or `!=`) narrows a union of arrays of several ranks to the members of rank `c` in the branch where it holds, and to the others in the branch where it fails ([#354](https://github.com/sofeikov/numty/issues/354)):

```python
def lift(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    if x.ndim == 1:
        return x[np.newaxis, :]  # x is F64[N] here: (1, N)
    return x                     # x is F64[P, N] here
```

Indexing, operators, numpy calls, assignments and returns in the branch see only the kept members, so a lift in the wrong place (`x[:, np.newaxis]`, `(N, 1)`) is reported against the declared return. mypy does the narrowing, as it does for a tagged union: numty gives `x.ndim` the literal rank of each member (`Literal[1] | Literal[2]`) where it is one side of `==` or `!=` against an int. So the test counts wherever mypy narrows: an `if`/`elif`/`else`, the code after an `assert` or after an `if` that leaves, a conditional expression, `and`/`or`/`not`, and up to the next assignment to `x`. A numpy scalar member has rank 0. `len(x.shape) == c` narrows too: mypy narrows the shape tuple by its length.

Not narrowed: an ordering test (`x.ndim < 2`, `x.ndim > 1`; mypy does not narrow on order), `np.ndim(x) == 1`, a local holding the rank (`nd = x.ndim; if nd == 1:`), and a test against a rank no member has. A union with an array of unknown rank (`ndarray[Any, ...]`) keeps that member in every branch, and mypy keeps with it each member it may overlap. Elsewhere `x.ndim` stays `int`, so `n = x.ndim; n -= 1` is fine. Code that lifts a parameter in place (`x = x[np.newaxis, :]` under `if x.ndim == 1:`) is still refused: `x` keeps its declared union, and `(1, N)` is not one of its members. A new name for the lifted value (`x2 = x[np.newaxis, :]`) is checked.

`np.asarray` of a union with a scalar member, held in a local bound once, gives that member as a 0-d array, so the test dispatches over a scalar too ([#414](https://github.com/sofeikov/numty/issues/414)):

```python
def scale_matrix(scale: F64[N, N] | F64[N] | float, n: N) -> F64[N, N]:
    scale_a = np.asarray(scale, dtype=float)  # (N, N) | (N,) | ()
    if scale_a.ndim == 0:
        return scale_a * np.eye(n)
    if scale_a.ndim == 1:
        return np.diag(scale_a)
    return scale_a
```

A local bound again (`w = np.array(weights)`, then `if w.shape == (): w = np.repeat(w, n)`) keeps the stubs' answer for the scalar member: mypy narrows on `w.shape == ()` in the branch where it holds only, so the 0-d member would stay after the `if`. So does a call whose expected type refuses the 0-d member (an argument, a declared target). `np.array([v])` of a union `v` keeps the stubs' answer: per member it would be `(1, N) | (1, N, P)`, and code that then tests the result's `.ndim` uses the union `v` was computed from in the branch (`x` after `xk = np.array([1 - np.sum(x, 0)])` in scipy.stats' `multinomial`), which a test on `xk.ndim` does not narrow.

`np.atleast_1d` / `atleast_2d` / `atleast_3d` of a union, and of a `list[F64[Z]]`, keep the stubs' answer. Lifting each member would make code that is correct fail where the test it relies on is not one numty reads: a lifted union assigned before the test, an ordering test (`if z.ndim > 1:`), or a rank-1 member whose lift is `(n, 1)` where the declared `(n, n_inputs)` holds only because `n_inputs` is 1 for 1-D input. A list read as `np.asarray` reads it, `(?U, Z)`, would be refused where a declared name takes it (`self.sigmas_h = np.atleast_2d(sigmas_h)` with `self.sigmas_h: F64[n_sig, n_z]`): a fresh unknown size does not fit a declared name in a later assignment.

The fixtures are `tests/fixtures/ndim_narrowing_ok.py`, `tests/fixtures/bad_ndim_narrowing.py`, `tests/fixtures/asarray_scalar_member_ok.py` and `tests/fixtures/bad_asarray_scalar_member.py`.

## Optional and scalar members

A union with `None` or with a Python or NumPy scalar distributes the same way ([#331](https://github.com/sofeikov/numty/issues/331)):

```python
def loss(y: F64[N, K], sample_weight: F64[N] | None = None) -> F64[K]:
    return np.average(y, weights=sample_weight, axis=0)  # (K,), weights checked

def kernel(x: F64[N, M], length_scale: F64[M] | float) -> F64[N, M]:
    return x / length_scale  # both members give (N, M)

threshold = 0.5 if y.min() >= 0 else 0  # float | int
y > threshold  # (N,) bool
```

Each array member is checked as a plain array would be: `weights=` of the wrong length errors although the `None` member would not. `None` distributes where it has a meaning (`np.average(weights=...)` and the arguments of a user function); in arithmetic and comparisons a scalar member is an operand like any other number. So it is in `np.dot`, where it multiplies (`np.dot(B, u)` with `u: F64[N, 1] | float` is `(X, 1) | (X, N)`), and in `np.atleast_1d/2d/3d`, where it is a `(1,)` or `(1, 1)` array ([#581](https://github.com/sofeikov/numty/issues/581)). A union with a scalar distributes when it is the only union among the operands, or when one variable makes both (`y - y.mean(axis=0)` with `y: F64[N] | F64[N, K]`). So does one with an `Any` member (`F64[5, 1] | Any`, from `np.dot(B, u)` with an untyped `u`), on either side of an operator: the array member is checked, and the `Any` member stays `Any` in the result. `np.asarray` of a union mixing arrays with `list[...]` or `tuple[..., ...]` distributes per member too, keeping each array member's shape alongside `(?U,)` for the sequence member.

## Calls of your functions

A union actual at a call of a function you wrote is checked per member, as an operator is: `xl(t, p)` with `p: F64[3, 2] | F64[6, 2]` is the call-site conflict of the `(6, 2)` member (`[numty-callsite]`, and the `[numty-names]` report for names), and an `F64[N] | None` actual is checked with its array member. Several union actuals pair index-wise. The return is still mypy's single solve, not a union per member.

## Loops

Inside a `for` or `while` body the joins that grow a size (`np.concatenate`, the stacks, `np.append`) do not distribute: mypy checks the body a few times and stops, so the accumulator `out = np.concatenate([out, row])` would end on the members of the last pass. It ends on the stubs' answer instead.

## Unpacking

Unpacking is the one place precision does not follow the members: a generator, list comprehension, `tuple(...)` call, starred target, or `map` assigns the union to every name (mypy semantics — `map` dissolves further to `Any`). Only the tuple display unpacks per name:

```python
a, b = (clean(p1), clean(p2))   # (N, 2) and (N, K, 2): precise
a, b = (clean(v) for v in (p1, p2))  # both: the union (body still checked)
```

So when the shapes must reach the code below, spell the display; when only the per-member checking matters, the generator form is fine. `python -m numty_codmod --unpack-displays` rewrites the displayable forms for you, including mapped comprehensions over bare names (`(f(v) for v in (p1, p2))` -> `(f(p1), f(p2))`).
