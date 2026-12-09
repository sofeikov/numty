# Supported operations

What the solver follows, family by family. Anything not listed keeps
NumPy's own stub type: unknown is never an error.

## Construction

`zeros_like` keeps shape and dtype, `full((2, 3), 5.0)`
is a known 2x3 float64, plus `eye(3)`, `arange(6)`, and `atleast_2d`
promoting `(N,)` to `(1, N)`. A `dtype=` string is read when it is a
dtype name (`"float32"`), a sized type code with or without a byte-order
mark (`"f4"`, `"<i8"`, `"?"`), or `"float"`, `"int"`, `"complex"`,
`"half"`, `"single"`, `"double"`, here and in `astype`; a numpy type
(`np.float32`, `np.complex64`) is read by its kind and width.
`np.arange` with a step of 1 has
`stop - start` entries for a literal start, with the stop folded like a
builder's size: `np.arange(m + 1)` is `(M+1,)` and `np.arange(1, m + 1)`
is `(M,)`, as `x[1:]` is `(N-1,)`. A start that is an `int` expression
is read like the bound of a slice: `np.arange(ws, we)` is `(?we-?ws,)`,
the size of `x[ws:we]`, and `np.arange(i, i + 3)` is `(3,)`. A float
literal bound makes it float64 (the stubs say `float64 | Any`, since a
`float` may be an int at runtime), and when every bound is a number
literal the length is numpy's `ceil((stop - start) / step)`:
`np.arange(0.0, 1.0, 0.01)` is `(100,)` float64; a zero step is an
error (`tests/fixtures/arange_float.py`).
`np.linspace(a, b, n)` is `(n,)`: float64, or complex128 for a complex
endpoint, and with `retstep=True` the pair `(samples, step)`. An array
endpoint of shape `S` gives `(n, *S)`, with `n` moved to `axis=` when one
is given, in the dtype of `a` and `b` together (a Python scalar taken
weakly, an integer one made float64): `np.linspace(w, 1.0, 4)` of a
float32 `(N,)` array is `(4, N)` float32. Two arrays of different shapes
keep the stubs' answer.
`np.logspace` and `np.geomspace` are `(n,)` the same way (a complex
`base` also gives complex128), and read array endpoints as `linspace`
does. `logspace` raises `base` to `linspace`'s samples, so a Python-number
base keeps a float32 dtype and an array base keeps the stubs' answer;
`geomspace` promotes its endpoints with float64. The window functions (`np.hamming`, `hanning`,
`blackman`, `bartlett`, `kaiser`) are `(M,)` float64, `M` read like
`np.eye`'s size: `x * np.hanning(x.shape[1])` keeps `x`'s shape. A builder
keeps its shape when the
`dtype=` it is given is `Any` (`np.full((n, k), np.nan,
dtype=other.dtype)` with a bare `np.ndarray` is `(int, int)` with dtype
`Any`). `np.eye(n)` and `np.identity(n)` read their size like a
builder: with `n = X.shape[1]` both are `(D, D)`, `np.eye(k + 1)` is
`(D+1, D+1)`, and `np.eye(n, m, k=1)` is `(n, m)` (the offset never
resizes). `np.tri(n, m)` is `(n, m)` too, and a negative literal size
there is 0, as numpy gives it (where `eye` and `identity` raise).
`np.vander(x, n)` of an `(M,)` vector is `(M, n)`, and
`(M, M)` without `n`, in `promote_types(x.dtype, int)` as NumPy fills
it (float32 gives float64, bool gives int64); an `x` that is not 1-D is
an error. A local bound once to a size formula is read through
(`m = x.shape[0] + 1; np.zeros(m)` is `(N+1,)`); a local bound to a
product stays `int`, since a free name of the return may stand for it
(`kp = k * p` declared `F64["kp kp"]`). `x.size` is the product of the
axes (`S` for `(S,)`, `12` for `(3, 4)`, `S*X` for `(S, X)`), and
`len()` of a size a call chose is that size, as `.shape[0]` is (issue
359). `np.shape(x)` is the tuple `x.shape` gives, so `np.zeros(np.shape(x))`
has `x`'s shape. Assigned to a local that is bound again in the function (`total =
x.size; total += y.size`, `n = len(d); n //= 2`, or a parameter),
`.size` and `len()` stay `int`, since mypy types the local from its
first binding. A negative literal size (`np.zeros((2, -1))`, `np.full`,
`np.zeros_like(x, shape=...)`, a sampler's `size=`, a size given to
`np.random.rand` or `randn`, the shape given to
`np.resize`, `np.indices`, `np.unravel_index`, `np.ravel_multi_index`
and `as_strided`) is an error, as numpy refuses it.

## Joining

`concatenate` (and `concat`, its array-API name) adds dims on the axis, `stack` adds the
stacked axis, `vstack`/`hstack`/`dstack`/`column_stack` promote then
concatenate — including enum-driven stacks; mismatches error. `append`
with an axis is `concatenate` of the two, by the same rule: two ranks,
or two sizes on another axis that never agree, are an error as there,
two names there are the `[numty-names]` report, and `*Ts` is kept.
Without an axis it ravels both, so
`np.append(v, 0.0)` of `(N,)` is `(N+1,)`, and a Python scalar counts as
an array of its default dtype (`np.append(w, 0.0)` of float32 is float64,
as numpy has it). `unstack`
undoes `stack`: one array per entry of the axis, each without it, as a
tuple of that many for a literal size up to 32 (so `a, b = ...` is
checked) and `tuple[A, ...]` otherwise; a 0-d array and an axis out of
range are errors. Lists
built at runtime whose items share one shape (typed lists, list
comprehensions) leave only the joined axis unknown. Items typed as a
union of arrays of one rank join too: `np.hstack([l.ravel() for l in
(W, b)])` is `(?U,)`. An axis the join does not grow keeps a name one
item has there against an `int` or unknown size, since the items must
agree: `np.hstack` of two `(N, N, ?U)` arrays is `(N, 2*N, ?U)`. Two
unknowns, or two different names (a `[numty-names]` report), make it
unknown. `np.r_[...]` joins along the first axis (a scalar or a 0-d
array is `(1,)`) and `np.c_[...]` like `column_stack` (a 1-D item is a
column, a scalar or a 0-d array `(1, 1)`), along the last. A slice item
is the range numpy makes of it, counted as an `np.mgrid` slice is:
`np.r_[0:3, v]` of an `(N,)` `v` is `(N+3,)`, int64 for int parts and
float64 with a float part or a complex step (`-1:1:5j` is 5 points). `np.block` of a nested list display promotes every item to the
nesting depth (or the largest rank) and joins the innermost lists along
the last axis, the lists around them along the one before:
`np.block([a, b])` of matrices is `hstack`, `np.block([[a], [b]])` is
`vstack`, with the same errors (issue 350). Each join in it has its own
unknowns: two block rows of `int` heights are `?U+?U'` tall (issue 405).

## Reshape

Conserves the total with symbolic sizes and infers `-1`
(`(N, 10, 2)` to `(N, 20)` is fine, `(N, 10, 2)` to `(N, 21)` errors).
A target with no `-1` whose total is not proven different from the
input's is the result, since numpy returns that shape or raises:
`(N, 10)` to `(M, 10)` is `(M, 10)`, `(B, N, M)` to `(N, M)` or to
`mean.shape[::-1]` of an `(N, M)` mean is `(N, M)` or `(M, N)`, and
`(N, N)` to `(1, 1)` is `(1, 1)` (issue 413). A total that never
matches (`(N+1, M)` or `(2*N, M)` to `(N, M)`) is an error. Over `*Ts` the spelled target is the
whole new shape (`(*Ts, 2, 3)` to `(6,)`; a `-1` that would absorb
`*Ts`, or a total no `*Ts` can absorb, bails or errors respectively).
A target spelled in literals and names, with no `-1`, is the result
whatever the input's size, since numpy raises otherwise: from a `?U`
slice (`np.reshape(p[k:k + n * h], (n, h))`), from an `int` input, and
to a tuple-typed value (`x.reshape(W.shape)`) it is `(N, H)` for `n: N`,
`h: H`, in the method form (`p.reshape(n, h)`) as in the function form.
A list target reads like a tuple (`np.reshape(H, [d, n])` is `(X, N)`).
A `-1` next to the input's own leading (or trailing) axes is the one
axis left, whatever the form of the kept ones: `np.reshape(a, (a.shape[0],
-1))` of `(n-1, c)` is `(n-1, c)`. Next to a size name on an input of
`int` sizes it is unknown (`params.reshape(k, -1)` is `(K, Any)`), and
a target `.shape` of unknown length (an untracked join) gives an unknown
rank, `ndarray[Any, ...]` (issue 353).
`np.reshape` of an operand numty does not track, such as a `list[float]`,
has the spelled sizes with `-1` an `int` next to literal sizes only, else
unknown: `np.reshape(values, (-1, 3))` is `(int, 3)`, where the stubs give
the size `Literal[-1]` (`tests/fixtures/reshape_list_minus_one.py`).

## Rank changes

`transpose`/`.T` (which bail out over `*Ts`: no
annotation can spell its reversal), `squeeze`, `expand_dims`; bad
permutations, repeated axes and non-1 squeeze axes error.
`np.transpose` of a list or tuple display of arrays of one shape
transposes the array numpy makes of it: `np.transpose([xs, ys])` of two
`(N,)` arrays is `(N, 2)` (`tests/fixtures/transpose_list_display.py`).
A `list[...]` of arrays held in a variable is read as `np.array` reads
it: `np.transpose(rows)` of `list[F64[N]]` is `(N, ?U)`, as
`np.array(rows).T` is (`tests/fixtures/transpose_list_of_arrays.py`). `squeeze`
without `axis=` drops the literal 1s and keeps the names (a size name
is taken not to be 1, as for `np.cov`): `(n, 1)` is `(n,)`. An `int` or
unknown axis may be 1, so the rank is open there: `ndarray[tuple[Any,
...]]` with the input's dtype (issue 351). The method on a union
(`np.asarray(s).squeeze()` of `float | F64[n] | F64[n, n]`) keeps the
stubs' answer, as `atleast_2d` does: such code narrows on `.ndim`
afterwards. `np.ravel` and `np.diag` of a union answer per member, as
`u.ravel()` does: `np.ravel(u)` of `F64[K] | F64[K, M]` is `(K,) | (K*M,)`.
`np.concatenate(x)` of one array joins its first-axis items:
`(2, n, m)` along axis 1 is `(n, 2*m)`; a product of two names (`(k, n,
m)`) is an unknown, since code names it on its own (`kp = k * p`
declared `F64["kp kp"]`), as a local bound to a product stays `int`.
A 1-D array has 0-d items, which numpy refuses, unless its dtype is
`object` or unknown: an object array's items may be arrays (ragged
chunks in `np.empty(k, dtype=object)`), so that one keeps the stubs'
answer.

## Reductions

`sum(axis=1)` (plus `median` and every `nan*` twin:
`nansum`, `nanmean`, `nanargmin`, …), `average` (1-D weights must match
the averaged axis; `weights: F64[N] | None` is checked on its array
member, and named sizes that differ are `numty-names`), `diff` (concrete lengths subtract, bad axes and
negative orders error; `prepend=` and `append=` are joined on first, so each
adds its length along the axis, one for a scalar, and the dtype is promoted
as `concatenate` promotes it, with a Python scalar in its default dtype;
`ediff1d` flattens first, so `(N,)` gives `(N-1,)`, and `to_begin=` and
`to_end=` add their flattened lengths, one for a scalar; one whose dtype numpy
will not cast to the input's under `same_kind` (a Python int with an unsigned
input, a float with an integer one) keeps the stubs' answer, since numpy raises),
`cumsum`/`cumprod` (shape-preserving; `cumulative_sum` and `cumulative_prod`
likewise, with one more along the axis for `include_initial=True`, and
an error without an axis for more than one dimension; a
`dtype=` is the result's dtype, with the same shape), `trapezoid` (drops `axis`, -1 by
default; integer and bool samples give float64, and an array `x` of
sample points joins the dtype; an axis out of range, as -1 is for 0-d
samples, is an error, and so is an `x` whose spacings along the axis do
not broadcast with the pairs of samples), `percentile`/`quantile` and their `nan`
twins (the shape of `q`, then the reduced shape; a scalar `q` over every
axis is a numpy scalar, `np.float64` for float64 data, as `median` gives).
A `dtype=` the reduction is given sets the result's dtype and leaves the
shape as it is without one: `i.sum(axis=0, dtype=np.float32)` of a
`(3, 4)` array is `(4,)` float32, and `keepdims=True` gives `(1, 4)`.
Over every axis it is a scalar of that dtype, a string `dtype=` too:
`v.sum(dtype="float32")` is `np.float32`.
A list or tuple display of arrays of one shape is the array numpy makes
of it, `(k, *shape)` in their promoted dtype: `np.mean([a, b], axis=0)`
of two `(N,)` float64 arrays is `(N,)` float64, and `max`, `any`,
`median`, `argmax`, `cumsum`, `percentile` and `average` read the same
stacked array (`tests/fixtures/reduction_list_operand.py`).

What each reduction refuses is read from
[shaperules](https://github.com/sofeikov/shaperules) by the reduction's
name, as NumPy has it: an axis out of range or named twice is an error
for all of them; `mean`, `std`, `var`, `median` and `average` refuse
`axis=0` on a 0-d array, where `sum`, `max` and `any` accept it;
`axis=(0,)` on a 0-d array is an error for every one; `max`, `min`,
`ptp`, `argmax` and their `nan` forms have no value for an axis with no
elements (`np.max(x, axis=0)` of a `(0, 3)` array, unless `initial=` is
given), and `argmax` and `argmin` none for an array with no elements
when no axis is written; and `average` of a `(0, 3)` array along axis 1
has no elements to divide by.

## Matmul family

`matmul` solves inner dims and batch-broadcasts
through shared `*Ts` (a lone concrete 1-D/2-D operand contributes an
empty batch). The rest solves through the same inner-dim machinery:
`dot` (no batch broadcast past rank 2), `tensordot` (int or pair-of-lists
axes; a name contracted against two different literals, `(N, 2, 3)` with
`(N, N)`, is an error), `inner`/`outer`/`vdot` (scalars included; `outer` ravels each
operand, so `(N,)` by `(T,)` is `(N, T)` and an `(N, D)` operand counts
`D*N`), and `take` (the axis is
swapped for the index shape; literal indices past the axis error unless
`mode` clips or wraps). `matmul` on a scalar or 0-d operand errors, while
`dot` with a scalar or 0-d operand is multiplication (`np.dot(B, 0)` and
`B.dot(0)` keep `B`'s shape), and
`linalg.norm` with an explicit `ord` needs one or two reduced axes.
`linalg.matrix_norm` reduces the last two axes and `linalg.vector_norm`
reduces `axis` (every axis by default), both in the real dtype, with
`keepdims=True` keeping the reduced axes as 1; a 1-D `matrix_norm` and
a `vector_norm` axis out of range are errors.
`linalg.det` and `linalg.slogdet` keep an `int` batch axis: `(int, N, N)` gives `(int,)`.
A linalg report (a non-square `inv`, a 1-D `svd`) names the function and
comes alone: mypy adds no `[arg-type]` or `[type-var]` error of its own.
`linalg.diagonal` and `linalg.trace` work on the last two axes, where
`np.diagonal` and `np.trace` take the first two: `(B, N, N)` gives `(B, N)`
and `(B,)`, the trace in `sum`'s dtype. A 1-D input is an error for
both, and for `linalg.svdvals`.
`linalg.matmul` is `matmul`, and its errors are the same; `linalg.outer` is
`outer` for two vectors (NumPy refuses any other rank, which keeps the
stubs' answer).
`linalg.multi_dot` folds `matmul` over a list or tuple display of arrays,
a 1-D first array a row and a 1-D last one a column: `(N, K)`, `(K, M)`,
`(M, P)` give `(N, P)`, two vectors at the ends give a scalar, and a
mismatch names the two arrays (`arrays[0] and arrays[1]`). Fewer than two
arrays, and from three a first or last array that is not 1-D or 2-D or
one between them that is not 2-D, are errors, as numpy raises for them.
`linalg.tensorinv(a, ind)` moves the first `ind` axes to the end
(`(N, K, N, K)` stays `(N, K, N, K)`, `(6, 2, 3)` with `ind=1` gives
`(2, 3, 6)`) in `inv`'s dtype, when the two products are shown equal.
`vecdot`, `matvec` and `vecmat` are `matmul` with each vector made a row or
a column: stacks broadcast, the core sizes must agree, and the axes the
vectors gained are dropped, so `vecdot` of `(N, K)` and `(K,)` is `(N,)`.
An operand below its core rank (a 1-D matrix for `matvec`, a 0-d
vector) is an error.
`kron` multiplies the aligned dims, symbolic ones too (`(a, a)` kron
`(b, b)` is `(a*b, a*b)`; an `int` size gives `?U`).
A union operand of `dot` or `matmul` solves per member, as `@` does: a
member that fits no member of the other operand is the error
(`matmul inner dimensions disagree: 3 vs 5`), otherwise the result is the
union of the pairs that fit; two union operands pair every member with
every member, as `@` does, and a scalar member's product stays `Any` (`np.dot(B, u)` with
`u: F64[N, 1] | float` is `(X, 1) | Any`). `linalg.solve` and `linalg.lstsq` check b's
rows like a matmul's inner pair: `N` against `N-1` is an error, two
different names are the `[numty-names]` report, and the result keeps its
shape; a union `b` is solved per member (`F64[N, 1] | F64[N, P]` gives
`(N, 1) | (N, P)`). A matrix whose sizes mention unknowns (`(?U+?U', ?U'')`
of an `np.block`, `(?U, M)` for R of a reduced `qr`) cannot be proven square
or not square; whenever `solve` runs, its two sizes and b's rows are one
number, so the result takes the first of them free of unknowns (`M` for R)
or else b's rows. An `int` on one of the two sizes is the other one, as `a`
has to be square: `solve(ct, pmat)` with `ct: (N, int)` and `pmat: (N, N)`
is `(N, N)`, and a `b` with another name on its rows is the `[numty-names]`
report (issue 406, `tests/fixtures/linalg_solve_int_axis.py`). One unknown on both sides of a contraction (`q @ r` of one
`np.linalg.qr`, `u @ vt` of one `svd`) is one size when the call that
made it is not in a loop or a comprehension, so `q @ r` is `(M, N)`.

## Diagonals and covariance

`np.diag` of a vector `(N,)` is the square `(N, N)` (`(N+2, N+2)` with
`k=2`); of a matrix it is the diagonal: `(N,)` for a square `(N, N)`,
the exact count for literal sizes, and a `?U` for two different names
(numpy's `min(N, M)`) or an offset on a symbolic size. `np.diagflat`
flattens first: `(N, K)` gives `(K*N, K*N)`, and `k=2` adds 2 to both
sizes. `np.diagonal`
and `.diagonal()` drop `axis1`/`axis2` and append the diagonal, so
`np.diagonal(P, axis1=1, axis2=2)` of `(C, D, D)` is `(C, D)`; an axis
out of range or the same axis twice is an error. `np.cov(m)` reads rows
as variables: `(D, N)` gives `(D, D)`, `rowvar=False` reads columns
(`(N, D)` gives `(D, D)`), a vector is one variable (`()`), and the
dtype is `result_type(m, float64)` (`float32` input gives `float64`).
A `y=` adds its variables, read the same way, after `m`'s: `np.cov(v, w)`
of two vectors is `(2, 2)`, `np.cov(a, v)` of a `(K, N)` array and a
vector is `(K+1, K+1)`, and the dtype is `result_type(m, y, float64)`
(`tests/fixtures/cov_y.py`).
`np.corrcoef(x)` has the same shape and dtype, except that one variable
is a numpy scalar rather than a 0-d array.

## Indexing

Consumes leading dims without an ellipsis (`v[0]`,
`v[None, ...]`). Comparisons broadcast and return bool arrays; `argmax`
drops the axis, `sort` keeps the shape (so does `sort_complex`, in
complex64 for int8, int16, uint8 and uint16 and in complex128 for the
other real dtypes; a 0-d input is an error), and a literal `partition` kth
past the axis errors. The in-place `a.sort()` and `a.partition(kth)`
report an axis out of range and such a kth the same way. `a.item()`
reports what numpy refuses: no index when the size is not 1, a literal
index out of range (flat, or along its axis), and a count of indices
other than the rank. `a.put(ind, v)` and `np.put(a, ind, v)` report a
literal index out of range of the flattened array, unless `mode` is
`"wrap"` or `"clip"` or there are no values to put. A list of integers is a 1-D fancy index
(`x[:, [k]]` is `(N, 1)`, a `list[int]` value adds a `?U` axis, or
leaves the result unknown as before when it is assigned to a local
bound again, such as `rows = x[train]; rows = x[test]`), and
`list()`, `iter()`, `enumerate()` and `zip()` give an array's rows as a
`for` does (issue 361). Slice bounds over `int` variables are in
[Indexing](../guide/indexing.md). `np.copyto(dst, src)` is checked as the
write `dst[...] = src`: `src` has to broadcast to `dst`, or numpy raises
(its `where=` mask and casting rule are not read).

## Shape math

`tril`/`triu` preserve (a 1-D input becomes `(N, N)`, a 0-d input is an
error, as numpy raises for it);
`trace` drops `axis1` and `axis2`, the first two axes unless written
(a scalar for a matrix), and reports equal or out-of-range axes;
`interp(x, xp, fp)` has the shape of `x` in float64 (a float64 for a
scalar `x`), and `xp` and `fp` must be 1-D and of one length, each read as an
array when written as a list or tuple display (`np.interp(t, [0.0, 1.0],
[0.0, 2.0])`, as `np.digitize(x, [0.0, 0.5, 1.0])`); an empty `xp` is an
error for a scalar `x` or one of literal sides above 0, as numpy raises
for it (an empty `x` gives an empty answer);
`piecewise(x, condlist, funclist)` has the shape and dtype of `x`, since
NumPy fills `zeros_like(x)`, and a funclist display whose count is
neither the conditions' nor one more is an error;
`apply_along_axis(func1d, axis, a)` puts the shape that `func1d` returns
for a 1-D slice of `a` where the axis was (a scalar drops it, `np.diag`
makes it two), with mypy's own type for that call, so a function of
yours is read from its annotation; extra arguments for `func1d` keep the
stubs;
`flip`/`fliplr`/`flipud`/`roll` preserve (with rank floors
and axis checks; `flip` rejects a repeated axis, `roll` a shift that does
not match its axes), `rot90` swaps dims on odd turns (equal axes error),
`gradient` keeps the shape for one resolved axis and gives a tuple of one
such array per axis for several (every axis of an N-d array by default;
an axis of fewer than 2 elements, or 3 with `edge_order=2`, is an error,
among several as alone),
`unwrap` keeps the shape
(float dtypes stay, integer and bool samples give float64; a `period` that
is not a Python float keeps the stubs' answer; a 0-d `p` and an axis
out of range are errors), `i0` keeps the shape (float
dtypes stay, integer and bool input gives float64, as for `sinc`),
`real_if_close` keeps the shape (a real input keeps its dtype; a complex
input's dtype is left open, since numpy picks it from the values),
`convolve`/`correlate`
compute full/valid/same lengths (empty operands error). The fft family tracks complex dtypes — `rfft` halves (`N//2+1`),
`ihfft` has `rfft`'s shape and dtype and `hfft` `irfft`'s (`n`, or
`2*(m-1)` points from `m`, so `2*K-2` from `K`, in the real dtype),
`fftn`/`rfftn` apply `s` over `axes` with trailing alignment, and the
2-D ones (`fft2`, `ifft2`, `rfft2`, `irfft2`) over their `axes`, `(-2, -1)`
by default; bad axes and non-positive sizes error, and so does a
transformed axis of size 0 that no `n` or `s` entry pads (`fft` of a
`(3, 0)` array), an `s` that is not two long for the 2-D ones, and a
last axis of one point for `irfftn` and `irfft2`, which leaves
`2*(1-1) = 0` output points. `irfftn` and `irfft2` are `irfft` on the last
axis they transform (`(N, 2*K-2)` from `(N, K)`), or its `s` entry; the
other axes keep their size. numpy's stubs keep the input's shape for every
transform, so a call that changes the shape where the plugin cannot read
it keeps their dtype with an unknown shape: an `n` or `s` entry that is a
plain `int`, or an `axis` or `axes` that is not a literal with `n`, `s` or a
real transform. `fft(z, axis=ax)` and `fftn(z, axes=(ax,))` keep the shape. `fftfreq(n)` is `(n,)` and `rfftfreq(n)` is
`(n//2+1,)`, the size `rfft` gives an `n`-long axis, so
`np.fft.rfft(v) * np.fft.rfftfreq(len(v))` lines up; a plain `int` `n` or
an array `d` keeps the stubs' answer. `n=0` is an error for both (numpy
divides by `n*d`), and so is a negative `n` for `fftfreq`. `fftshift` and
`ifftshift` keep the shape; a literal axis out of range is an error, and
so is a 0-d array with every axis (`axes=None`).

## Data prep

`tile` multiplies reps, `repeat` scales the axis
(flattening to one dim for `axis=None`; a count list of several entries
must have one per element and literal counts sum to the new size; an
array of counts gives a plain `int`, a size that is not followed; a
scalar count that is a size multiplies, as a `tile` rep does, so
`np.repeat(c, k)` of `(N,)` with `k: K` is `(K*N,)`, and any other
scalar count that is not a literal gives `?U`), `pad`
adds widths per axis (a width that is a size adds: `np.pad(v, (0, k))`
of `(N,)` with `k: K` is `(K+N,)`; an `int` width gives `?U`: with `k: int`
it is `(?U,)`), `np.ravel` of an input whose total is not spelled is `(?U,)`
with its dtype, `np.delete` with one integer index removes one entry
(`np.delete(X, j, axis=1)` of `(n, n)` is `(n, n-1)`; a list, slice or
mask gives `?U`), `np.insert` with one integer index adds the first axis
of the values padded to the array's rank (`np.insert(X, 0, 1.0, axis=1)`
of `(N, K)` is `(N, K+1)`, values of shape `(2, 4)` on axis 0 add two
rows, and values whose other axes are neither 1 nor the array's are an
error; a list of indices gives `?U`; for either, a literal index out of
range of a literal size is an error, the end itself allowed for
`insert`), `split` into a number of sections returns a list of equal
parts (`N//3`; `?U` for a count that is not a literal), a split at
indices has `int` on the split axis (each piece has its own size), and
`vsplit`, `hsplit` and `dsplit` split along axis 0, 1 (0 for a vector)
and 2, from rank 2, 1 and 3 (a lower rank is an error); negative counts
and uneven divisions error. `np.packbits(b, axis=1)` of `(N, K)` is `(N, (K+7)//8)` uint8, the
size `b[:, ::8]` has, and `np.unpackbits(u, axis=1)` is `(N, 8*K)`, or
`count` bits (`count=-3` drops three: `8*K-3`; `count=b.shape[1]` is
`K`). Without `axis` both flatten first. Other dtypes than numpy takes
(integer or bool for `packbits`, uint8 for `unpackbits`) and an axis
that is not a literal keep the stubs' answer; an axis out of range and a
negative `count` past every bit are errors. `x.view(dtype)` reads the
last axis as items of the new size: `(N, K)` float64 viewed as float32 is
`(N, 2*K)`, as uint8 `(N, 8*K)`, and float32 viewed as float64 is
`(N, K//2)` (numpy raises unless the bytes divide evenly). The dtype may
be a string (`x.view("i8")`); one of the same size keeps the shape, a 0-d
array's too. A `type=`, a dtype of unknown size and a 0-d array viewed as
another size keep the stubs' answer.

## Selection

`unique` keeps the dtype with a `?U` length (rank kept for
`axis=`). With literal `return_index`/`return_inverse`/`return_counts`
it is numpy's tuple: the index and counts arrays are int64 and share
the values' `?U`, and the inverse has the input's shape (its axis length
with `axis=`), and `unique_values(x)` is `unique(x)`.
`union1d`/`intersect1d`/`setdiff1d`/`setxor1d` of two arrays
are `(?U,)` in the promoted dtype (`setdiff1d`: the first array's), with
a list or tuple display read as the array numpy makes of it, as in
`np.unique([3, 1, 1])`.
`count_nonzero(a, axis=...)` drops the axes like
`a.sum(axis=...)` (keeps them as 1 with `keepdims=True`) in int64; a
full count stays numpy's scalar. `select(condlist, choicelist, default)`
broadcasts every condition and choice, in the result type of the choices
and the default, Python scalars weak (`[w, 1]` keeps float32); displays
of two lengths, or no conditions, are an error.
`choose(a, choices)` and `a.choose(choices)` do the same for an
integer or bool `a` and its choices (a list or tuple display, or an
array whose first axis lists them). Operands that cannot broadcast
together are an error for both.
`nonzero`/`where` with one argument (and `a.nonzero()`) return per-dim `?U` tuples (one
`?U` shared by every axis when the input has an `int` size, so
`np.stack(np.nonzero(m))` is `(2, ?U)`)
(`flatnonzero` flattens, `argwhere` pairs), `extract(condition, arr)` is
`(?U,)` in arr's dtype (`putmask(a, mask, values)` and `place(arr, mask, vals)`
report a mask whose size is not the array's), `compress(condition, a, axis)` and
`a.compress(condition, axis)` cut `axis` to
`?U` (1-D without an axis; a display of `True`/`False` literals keeps its
count of `True`, and a `list[bool]` is a `?U` too; a condition that is
not 1-D, a `True` past the axis and an axis out of range are errors), `trim_zeros` gives each trimmed axis (all of
them without `axis=`) a `?U` of its own, `isin` keeps the input shape
with a bool dtype, `searchsorted` follows the values shape (one scalar
value, or a 0-d array, gives an int64 scalar; a display of arrays such as
`[r, r]` adds their axes, for `np.insert`'s values too), and so does
`digitize(x, bins)` (the shape of `x`, int64; `bins` of a known rank
other than 1 is an error); 0-d nonzero errors. `histogram` returns `(counts, edges)` with one edge more than
counts: `bins=16` gives `(16,)` and `(17,)`, an array of `B` edges gives
`(B-1,)` and `(B,)`; a count that is a size, `bins=k` with `k: K`, gives
`(K,)` and `(K+1,)`. The counts are int64, and the edges have the dtype
of the edges array, or of the data for a count of bins (float64 for
integer data). An empty edges array gives `(0,)` counts. A count below
1, edges of a known rank other than 1, a nested display of edges and
`weights` of another shape than the data (numpy does not broadcast
them) are errors, as numpy raises for them. `histogram_bin_edges` is
that edges array alone.
`histogram2d(x, y, bins)` returns `(H, xedges, yedges)`: H is float64
with one axis per count (`bins=[3, 4]` gives `(3, 4)`, `bins=k` with
`k: K` gives `(K, K)`), and each edges array has one entry more, in
the promoted float dtype of `x` and `y` (float64 for integer data);
`x` and `y` of provably different lengths are an error, and so is a
literal count of bins below 1 (for `histogramdd` too).
`histogramdd(sample, bins)` returns `(H, edges)` the same way, H with one
axis per dimension of an `(N, D)` sample with a literal `D` (or a display
of `D` 1-D arrays); the edges are a list, so its item has one length only
when every count is the same. Arrays of edges keep the stubs' answer.
An `x` or `y` that is not 1-D, a sample array of 3 or more dimensions,
and a display holding an array of 2 or more are errors, as numpy raises
for them (`tests/fixtures/bad_histogram_rank.py`). `split` and `array_split` at a 1-D array of positions,
or at a list or tuple of literal positions, return a list of pieces with
`int` on the split axis: `np.split(X, np.cumsum(lengths))` of `(N, M)` is
`list[ndarray[(int, M)]]`, which a `list[F64[int, M]]` annotation takes.
The pieces have different sizes, so they share no `?U`: `a + b` of two
of them is not taken as equal sizes. `bincount(x,
weights=w)` needs one weight per entry of `x`: provably different
lengths are an error, two different names a `[numty-names]` report.
An `x` or `weights` of a known rank other than 1 and a negative literal
`minlength` are errors, as numpy raises for them.

## Arrays from lists built at runtime

`np.array` of a list
comprehension or of a `list[...]` value has one `?U` axis in front:
`np.array([i == 1 for i in kinds])` is `(?U,)` bool, and a list of
`F64[N]` items is `(?U, N)`, as for `np.stack`. An unfiltered
comprehension with one `for` over a known size has that many items, in
`np.array` and `np.stack`: over `range(3)` it is 3, over `range(lags,
nobs)` it is `nobs - lags` (`N-S` with `nobs = len(y)`, `lags: S`, the
bounds taken in order, issue 359; a formula that falls as its names
grow, `range(N, 2)`, is left unknown), over the rows of an
`(N, M)` array, `zip` of such arrays or `enumerate` of one it is `N`,
over a tuple of two arrays 2. A filter (`if`), a second `for`, or an
`int` length (`range(n)` with `n: int`) leave the `?U`. `np.array([a, b])` of
two arrays of one shape is `(2, *shape)`; an axis where an item has an
`int` or unknown size is a `?U` (`(2, ?U)` for two `F64[int]`, as for
`np.stack`). A nested display has one axis per level
(`np.array([[-a, a]])` is `(1, 2)`), and a list repetition repeats its
items: `np.array([0.0] * 3)` is `(3,)`, `np.array([v] * n)` of `(N,)` is
`(n, N)` for a size `n` and `(Any, N)` for an `int` one (an unknown
size that a declared name takes, as filterpy's `self.z =
np.array([[None] * self._dim_z]).T` needs). Rows of
different lengths are numpy's error and keep the stubs' answer.
`np.array(1.0)` and `np.asarray(x)` of a scalar are 0-d, with the
scalar's dtype for a literal or a numpy scalar and an open dtype for a
value typed `float` (issue 360). A scalar member of a union (`float |
F64[n]`) is 0-d too where the call is the value of a local bound once
(`c_a = np.asarray(c)`), so that a test on `c_a.ndim` dispatches over
the ranks (issue 414, see
[Unions](../guide/unions.md#narrowing-on-ndim)); elsewhere, and where
the expected type refuses the 0-d member (a parameter, a declared
target), it keeps the stubs' answer. `np.array([v])` of a union `v`
keeps the stubs' answer. As the value of a local that is bound
again (`Istar = np.array([[a, b]])`, grown in a loop), of an attribute
set again in its class (`self.Q = np.array([[1.0, 0.0], [0.0, 1.0]])`
in `__init__`, `self.Q = np.eye(n)` in a method) or of a module name
bound again (at module level or under `global`), these displays,
repetitions and scalars keep the stubs' answer, which the later
bindings fit. The dtype is the one the call
names, else `bool` for `bool` items (a display too: `np.array([True])`
is `(1,)` bool), else the item arrays' dtype; for
`int` and `float` items it is left to numpy's stubs, because a
`list[int]` may hold bools and a `list[float]` may hold ints. A builder
whose sizes are all runtime ints keeps the dtype it is given
(`np.zeros((n, k), dtype=bool)`, `np.full((n, k), np.nan)`), and
`np.broadcast_to(x, (n, len(x)))` has the shape it is asked for
(`tests/fixtures/coverage_batch_ok.py`). So does `np.resize(a, new_shape)`,
in `a`'s dtype (`np.resize(v, x.shape)` is `x`'s shape), and so does
`as_strided(x, shape=...)`, in `x`'s dtype and with `x`'s shape when no
`shape` is given (the strides are not checked, as numpy does not check
them; `tests/fixtures/as_strided_shape.py`), and
`np.indices(dims)` is `(len(dims), *dims)`: `np.indices((n, 3))` is
`(2, N, 3)`. With `sparse=True` it is one grid per axis, that axis's
size on it and 1 elsewhere: `(2, 3)` gives `(2, 1)` and `(1, 3)`. A
negative literal size keeps the stubs' answer. `np.fromiter` and
`np.frombuffer` with `count=k` are `(k,)`; the default `count=-1` reads
every item and keeps the stubs' `(int,)`. `np.mgrid[...]` of `k` slices is `(k, *lengths)` and `np.ogrid[...]`
is `k` arrays with each length on its own axis and 1 elsewhere; one slice
gives a 1-D array either way. A length is `ceil((stop - start) / step)`,
a complex step such as `5j` is a count of points, and a stop held in a size
with no start or step is that size: `yy, xx = np.mgrid[:h, :w]` after
`h, w = img.shape` are `(H, W)`. A float anywhere makes them float64,
else int64. `np.broadcast_shapes(*shapes)` is the shape its arguments
broadcast to: `np.broadcast_shapes(x.shape, v.shape)` of `(N, K)` and
`(K,)` is `tuple[N, K]`. Shapes that cannot broadcast are an error, and a
shape with a plain `int` size keeps the stubs' `tuple[Any, ...]`.
`np.meshgrid(x, y)` of `(N,)` and `(K,)` is two `(K, N)` grids
(`(N, K)` with `indexing="ij"`), each in its own input's dtype; an
input of higher rank counts its total size, and `sparse=True` keeps
each size on its own axis. `np.unravel_index(i, shape)` is one
intp array per entry of `shape`, each of `i`'s shape (intp scalars for a
scalar `i`), so `r, c = np.unravel_index(np.argmax(x), x.shape)` checks
the count; a literal `i` outside `[0, size)` is an error. `np.ravel_multi_index((i, j), dims)` has the index arrays'
shape; index arrays of different shapes keep the stubs' answer, and a
count of indices other than the length of `dims` is an error, as is a
literal coordinate outside `[0, size)` of its axis with `mode="raise"`, the
default. `np.lexsort(keys)`
has the shape of one key, for a tuple of keys of one shape or an array
whose first axis counts them; keys whose shapes provably differ are an
error, as numpy does not broadcast them. `np.diag_indices(n, ndim)` is `ndim` intp
arrays of `(n,)`, and `np.diag_indices_from(a)` reads both from a square `a`
(sizes that provably differ are an error). `np.fill_diagonal(a, val)` is
`None`; an `a` of fewer than 2 dimensions, and one of 3 or more whose
sides provably differ, are errors, as numpy raises for them (a 2-D `a`
may be any rectangle).
`np.tril_indices(n, k, m)` and `np.triu_indices` (and their `_from` forms
for a 2-D array; another known rank is an error) are two intp arrays of
one length: the count of the triangle for literal sizes and a literal `k`
(`np.triu_indices(4, 1)` is `(6,)` twice), one fresh unknown shared by
both otherwise.

A display whose items are numpy scalars has the display's length:
`np.array([v[0], v[1], 0.0])` is `(3,)`. numpy promotes the items as
arrays, so a Python float counts as float64 there
(`np.array([np.float32(1), 0.0])` is float64). The dtype of a value typed
`float` or `int` is claimed only next to a float64 or complex128 item,
where what it really holds cannot change the answer. Rows written as
tuples of scalars give the width: `np.array(rows)` for `rows:
list[tuple[float, float, float]]` is `(?U, 3)`, and a display of such
tuples is `(len, 3)`. An item typed `Any` counts as one value next to
an item that is certainly a scalar: were it an array, numpy would
refuse the ragged display (`setting an array element with a sequence`).
So `np.array([a, v[0]])` with `a: Any` is `(2,)`, and a row `(f, x, y)`
with `x, y: Any` has width 3. An item that indexes every axis of an
array with an integer (`ball["x"][row]`) is one value whatever the
array's dtype. A display of `Any` items alone keeps numpy's own answer,
with the dtype the call names (`dtype=float` as well as
`dtype=np.float64`), `tests/fixtures/array_any_items.py`.

## Functions held in a variable

A numpy function bound to a name is solved by its own rule: `op =
np.nansum if flag else np.sum`, then `op(a, axis=0)` is `(N,)` for an
`(M, N)` array, as is a module-level alias (`total = np.sum`). Ufuncs
in a variable (`f = np.exp`) were already followed.

## Masked arrays

`np.ma.masked_array(data, mask=...)` (and `np.ma.array`) has its data's
shape and dtype. A `MaskedArray` goes through the ndarray rules and
stays masked: `sm.min(axis=1)` of an `(N, M)` masked array is a
`MaskedArray` of `(N,)`, `.reshape((-1, 1))` is `(N, 1)`, `.T` swaps,
`np.sum(sm, axis=0)` and a comparison with a plain array broadcast and
check like ndarray's. `.filled()` keeps numpy's own answer, a plain
array of the same shape.

## Ufunc methods

`np.add.at(a, idx, b)` is checked as the write `a[idx] += b`: the index
is solved against `a`, and `b` has to broadcast into the selection.
The same holds for `.at` of the other two-input ufuncs (`np.subtract.at`,
`np.multiply.at`, `np.maximum.at`, ...). The one-input form
(`np.negative.at(a, idx)`) checks the index only.

`reduce` drops the axis, `accumulate` keeps the shape, `outer` joins the
two shapes, and `reduceat` has one entry per index, whatever kind of size
the index array has (`I64[K]`, `I64[int]`). `maximum`, `minimum`, `fmax`
and `fmin` keep the operand's dtype; `add` and `multiply` keep a float or
complex operand and widen a bool or signed integer to int64 and an
unsigned one to uint64; the `logical_*` ufuncs give bool
(`tests/fixtures/coverage_batch_2.py`). A list or tuple display of
arrays of one shape is the array numpy makes of it, so
`np.logical_and.reduce([m1, m2, m3])` of `(N,)` masks is `(N,)` bool.
`outer` gives the dtype the
ufunc gives for its two operands, as a call would, except that a Python
scalar counts in its default dtype: `outer` makes it an array first, so
`np.add.outer(w, 1.0)` of a float32 `w` is float64.

## Symbolic arithmetic

Dims stay exact through arithmetic (`N*2`, `N+2`, `N//2+1`, `C*H*W`).
See [Symbolic arithmetic](../guide/symbolic.md).

## polars and numba

See [polars and numba](../guide/integrations.md).

## JAX

The `jax.numpy` functions, array methods, and the parts of
`jnp.linalg`, `jnp.fft`, `jax.random` and `jax.nn` that are solved are
listed in [JAX](../guide/jax.md#what-is-solved). Each is solved by the
hook of the NumPy operation on this page, with JAX's dtype rules.

## Elementwise, einsum, linalg, random

An `einsum` operand with an `int` axis is read too: that label is `int`
in the result (the literal, where it meets one), and the other labels are
compared as usual.

Operators and bare `np.*`
ufuncs alike — broadcast shapes and promote dtypes. In-place ops
(`+=`, `-=`, …) reuse the broadcast check and additionally require the
result to fit the target (`(3,) += (2, 3)` errors). With symbolic sizes
the result must be the target too: a size over names that grows a
`1` axis (`(N, 1, M) *= (N, N, 1)`) and literal sizes that set one name
to two values (`(d, d) += (2, 3)`) are errors, while a literal against
one name (`(d, d) += (3, 3)`) and an `int` or unknown axis stay
silent, and two different names are a `[numty-names]` report. Promotion matches
NumPy (`np.result_type` over the full dtype matrix, plus weak Python
and numpy scalars; a size taken from a shape, `X.shape[0]` or
`len(X)`, is a Python `int`, so `X / len(X)` keeps `X`'s shape): what a ufunc call returns is read from NumPy's own tables (`sqrt(uint8)`
is `float16`, `hypot(int8, uint8)` is `float16`, `power` of two bool arrays is `int8`)
for every ufunc of one or two inputs and one output, a call NumPy has no loop for
(`floor` of a complex array, `bitwise_and` of a float one) is a `[numty-broadcast]` error, true division of ints is `float64` (`f32 / u8` stays
`float32`), `rng(..., dtype=np.float32)` is honored (and an integer or
bool `dtype=` of `rng.integers`, with the `size=` shape), `clip` promotes
across all operands, `linalg.solve` maps ints to `float64` and rejects
`float16`, `np.angle` is `arctan2(0, z)` (`angle(int8)` is `float16`,
`angle(bool)` is `float64`, `angle(complex64)` is `float32`), and
reductions keep NumPy dtypes (`sum` of ints is `int64`, `mean` is
`float64`, complex `std` is real; `np.intp` reads as int64, so `np.sum`,
`np.cumsum`, `np.cumprod` and `.cumsum()` of an `Intp[K]` array are
int64 with the shape the reduction gives).
A list or tuple display as an operand of an operator or a ufunc call is
the array numpy makes of it: a flat display of Python numbers is `(len,)`
in int64 or float64, not weak like a scalar (`x32 * [1.0, 2.0]` is
float64), and a display of arrays or of such lists is stacked
(`m * [[1.0], [2.0]]` broadcasts against `(2, 1)`). A ufunc call whose
display does not broadcast is an error. For an operator it keeps the
stubs' answer instead: mypy would then try the list's own reflected
method, and `list.__rmul__` and `list.__eq__` accept an ndarray, so the
report would be dropped and the list's type would win. `np.cross`,
`np.linalg.solve`, `np.where`, `np.outer`, `np.linalg.outer` and `np.kron`
read a display the same way and report a mismatch (`np.cross(p, [0.0,
0.0, 1.0])` of a `(K, 3)` `p` is `(K, 3)`). `np.dot`, `np.inner`, `np.vdot`,
`np.isclose` and `np.linalg.cross` read it too, but keep the stubs' answer
for a display that does not fit: mypy would try their other overloads
with the list and add an `[arg-type]` or `[type-var]` error of its own.
`np.append`, `np.tensordot`, `np.clip`, `np.average` (its `weights=`
too), `np.meshgrid`, `np.polyfit` and the `a.dot` and `a.clip` methods
report the same way
(`np.append(a, [[1.0, 2.0, 3.0]], axis=0)` of a `(K, 3)` `a` is
`(K + 1, 3)`); `np.convolve`, `np.correlate` and `np.einsum` read a
display but keep the stubs' answer for one that does not fit.
A `datetime64` or `timedelta64` scalar meets an array as a 0-d array of
its kind, operators and ufuncs alike: `d - d[0]` and `np.subtract(d, d0)`
are `timedelta64`, `d0 - t` is `datetime64`, `t / np.timedelta64(1, "s")`
is `float64` and `t // t0` is `int64`.
`einsum` parses the subscript string (explicit, implicit,
ellipsis, diagonals); one that contracts every label (`"ii"`, `"i,i->"`)
is a numpy scalar in the promoted dtype, as numpy returns it. `linalg` checks squareness and inner dims while
tracking dtypes (`eigh` and `eigvalsh` stay real, `eigvals` checks
squareness like `eig` and keeps the stubs' type, `svd` shrinks with
`full_matrices=False`). `svd` and `qr` of a symbolic `(M, N)` matrix
(stacked ones too) give `K = min(M, N)` as one fresh unknown per call,
shared by the factors: `qr` (reduced) is `(M, ?K)` and `(?K, N)`, `svd`
is `(M, ?K)`, `(?K,)`, `(?K, N)` with `full_matrices=False` and `(M, M)`,
`(?K,)`, `(N, N)` with the default; a square `(D, D)` input is exact.
`linalg.svdvals(a)` is that `s`: `(?K,)` in the real dtype, `(D,)` for a
square input.
`linalg.matrix_rank(a)` is one int64 rank per matrix: a scalar for one
matrix, `(B,)` for a `(B, N, K)` stack.
With a `full_matrices` that is a `bool` variable, `s` is `(?K,)` either
way, and `u` and `vh` keep the axes the two answers agree on: `(M, ?U)`
and `(?V, N)` for a symbolic matrix, `(3, 3)` and `(?V, 5)` for a `(3,
5)` one.
The results of `svd`, `qr`, `eig`, `eigh` and `slogdet` keep their
NamedTuple fields (`.U`, `.S`, `.Q`, `.eigenvalues`, `.eigenvectors`,
`.sign`, `.logabsdet`), typed by the stubs; unpacking and indexing give
the solved shapes (`tests/fixtures/svd_qr_symbolic_ok.py`). `linalg.cross` takes batches of vectors of any
rank, where NumPy's stubs stop at 2-D. `np.round` and `np.around` keep
the shape and dtype; a bool array comes back `float16`, and rounding
one to `decimals` other than 0, which NumPy refuses, is typed `Any`
(numty reports shape errors, not dtype errors). `np.poly` has
one coefficient more than it has roots: `(k+1,)` for `(k,)` roots and
`(n+1,)` for an `(n, n)` matrix, float32 for a float32 input and
float64 for another real one; `np.roots` is
`(?U,)` (leading and trailing zeros are dropped), complex or float as
the stubs say. `np.polyfit(x, y, deg)` is `(deg+1,)` float64, and
`(deg+1, K)` for an `(M, K)` `y`; with `cov=True` (or `"unscaled"`) it
is those coefficients and their covariance, `(deg+1, deg+1)` and then
`K` (`tests/fixtures/polyfit_cov.py`). An `x` that is not 1-D or is
empty, a `y` that is not 1-D or 2-D, a literal `deg` below 0, and an `x`
and `y` of different lengths are errors, as numpy raises for them, with
`cov=` and `full=` as without. `np.polyval(p, x)` has the shape of
`x` in the promoted dtype of `p` and `x`. numpy makes `p` an array, so
`np.polyval([1.0, 2.0], x)` of a float32 `x` is float64, and a scalar `x`
gives a numpy scalar. `np.polyder(p, m)` has `m`
coefficients fewer (`(N-m,)`, `(0,)` once `m` reaches a literal count)
in `p`'s dtype promoted with int64, and `np.polyint(p, m)` has `m` more
in float64 (complex128 for complex `p`); `m=0` gives `p` back, and a
literal `m` below 0 is an error for either. A `p` of another rank is an
error where numpy raises for it: for `polyint` at any `m` of at least 1
(without a `k`, for a `p` of 2 or more dimensions), for `polyder` when
`p` is 0-d, or when the powers it multiplies `p` by do not broadcast
against `p`'s last axis (`tests/fixtures/bad_poly_rank.py`).
`np.polyadd(a1, a2)` and `np.polysub` have as many coefficients as the
longer polynomial (the larger of two literal counts, or the one size on
both sides) in the promoted dtype; `polysub` of two bool arrays is an
error, as `-` of two bools is. The `numpy.polynomial` evaluators
(`polynomial.polyval`, `chebyshev.chebval`, `legendre.legval`,
`laguerre.lagval`, `hermite.hermval`, `hermite_e.hermeval`) take `x`
first and the coefficients `c` second, and give `c.shape[1:] + x.shape`
for an array `x`: a `(3, K)` `c` at an `(N,)` `x` is `(K, N)`. The dtype is
`c`'s (float64 for integer coefficients) promoted with `x`'s. `tensor=False`
with a `c` of more than one dimension, and an `x` that is not an array,
keep the stubs' answer; a `c` with no coefficients is an error.
`Generator` and `RandomState` random methods, and the
module functions bound to the global `RandomState` (`np.random.normal`,
`np.random.choice`, ...), solve from `size=` (`RandomState.random_sample`,
`np.random.sample` and `np.random.ranf` as `Generator.random`); the integer
samplers (`poisson`, `binomial`, `geometric`, `hypergeometric`,
`negative_binomial`, `zipf`, `logseries`, and `RandomState.randint`) keep the stubs' dtype. A plain `int`
member of `size=` next to a size is an `int` axis there: `size=(m, t)`
with `m: M`, `t: int` is `(M, int)`, as `np.zeros((m, t))` is. As the
whole value of a name, attribute or global bound more than once (`x =
rng.standard_normal((n, 3, 4))`, then `x = rng.standard_normal((n, d,
4))`), such a draw keeps the stubs' `tuple[Any, ...]`, since mypy types
the name from its first binding; a `size=` of plain `int`s alone keeps it
too. With no `size=`, a sampler
draws one value per element of its parameters' broadcast shape
(`rng.normal(mu, 1.0)` with `mu: F64[K]` is `(K,)`); parameters that
cannot broadcast are an error. `dirichlet`, `multinomial` and
`multivariate_normal` append the length of their vector argument to the
size; an `alpha` or `mean` that is not 1-D is an error, and so are
`RandomState` `pvals` that are not 1-D and `Generator` `pvals` that are
0-d or have an empty last axis, as numpy raises for them. The legacy `rand(d0, d1, ...)` and
`randn(...)` (module and `RandomState`) take each positional as a size,
as `np.zeros` does: `rs.rand(n, m)` with `n: N`, `m: M` is `(N, M)`, and
a starred shape spreads its sizes (`np.random.randn(*x.shape)` is `x`'s
shape); a plain `int` size next to a size is an `int` axis, as in
`size=`, while plain `int` sizes alone, or a star of a tuple of unknown
length, keep the stubs' answer. The
`permutation` method (and `np.random.permutation`) reads a scalar count
the same way: `rng.permutation(n)` is `(N,)` int64, and
`rng.permutation(x.shape[1])` is the size of that axis. `rng.permuted(x,
axis=k)` keeps `x`'s shape and dtype; a 0-d `x` and an axis out of range
are errors, and so are they for `shuffle` (`Generator.shuffle(x, axis)`,
`RandomState.shuffle(x)` and `np.random.shuffle`). `choice` with `replace=False` and more samples than its
population (a literal int `a`, a flat display, or the literal side of an
array along `axis`), and an int `a` below 1 or an empty `a` with samples
taken, are errors, as numpy raises for them. Tuple and list displays keep per-item precision. An explicit
`dtype=` you name is used as-is when it resolves (a type such as `float`
or `np.float64`, a scalar constructor such as `np.float32`, a string
such as `"float64"`, or an `np.dtype`, including the `.dtype` of a
float32 or int32 array); anything exotic bails out
instead of guessing. Builders, `arange` and conversions keep their shape
under every spelling: `np.zeros(n + 1, np.float64)` is `(N+1,)` and
`np.asarray(c, np.float64)` keeps `c`'s shape (issue 349).
`np.asarray_chkfinite` and `np.require` are `np.asarray` with a check or
flags: the same shape and dtype, `np.require(x, np.float32)` included.
