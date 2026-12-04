# Supported operations

What the solver follows, family by family. Anything not listed keeps
NumPy's own stub type: unknown is never an error.

## Construction

`zeros_like` keeps shape and dtype, `full((2, 3), 5.0)`
is a known 2x3 float64, plus `eye(3)`, `arange(6)`, and `atleast_2d`
promoting `(N,)` to `(1, N)`. `np.arange` with a step of 1 has
`stop - start` entries for a literal start, with the stop folded like a
builder's size: `np.arange(m + 1)` is `(M+1,)` and `np.arange(1, m + 1)`
is `(M,)`, as `x[1:]` is `(N-1,)`. A start that is an `int` expression
is read like the bound of a slice: `np.arange(ws, we)` is `(?we-?ws,)`,
the size of `x[ws:we]`, and `np.arange(i, i + 3)` is `(3,)`.
`np.linspace(a, b, n)` is `(n,)`: float64, or complex128 for a complex
endpoint, and with `retstep=True` the pair `(samples, step)`. An array
endpoint of shape `S` gives `(n, *S)`, with `n` moved to `axis=` when one
is given, in the dtype of `a` and `b` together (a Python scalar taken
weakly, an integer one made float64): `np.linspace(w, 1.0, 4)` of a
float32 `(N,)` array is `(4, N)` float32. Two arrays of different shapes
keep the stubs' answer.
`np.logspace` and `np.geomspace` are `(n,)` the same way (a complex
`base` also gives complex128); an array endpoint or base keeps the
stubs' answer. The window functions (`np.hamming`, `hanning`,
`blackman`, `bartlett`, `kaiser`) are `(M,)` float64, `M` read like
`np.eye`'s size: `x * np.hanning(x.shape[1])` keeps `x`'s shape. A builder
keeps its shape when the
`dtype=` it is given is `Any` (`np.full((n, k), np.nan,
dtype=other.dtype)` with a bare `np.ndarray` is `(int, int)` with dtype
`Any`). `np.eye(n)` and `np.identity(n)` read their size like a
builder: with `n = X.shape[1]` both are `(D, D)`, `np.eye(k + 1)` is
`(D+1, D+1)`, and `np.eye(n, m, k=1)` is `(n, m)` (the offset never
resizes). `np.vander(x, n)` of an `(M,)` vector is `(M, n)`, and
`(M, M)` without `n`, in `promote_types(x.dtype, int)` as NumPy fills
it (float32 gives float64, bool gives int64). A local bound once to a size formula is read through
(`m = x.shape[0] + 1; np.zeros(m)` is `(N+1,)`); a local bound to a
product stays `int`, since a free name of the return may stand for it
(`kp = k * p` declared `F64["kp kp"]`). `x.size` is the product of the
axes (`S` for `(S,)`, `12` for `(3, 4)`, `S*X` for `(S, X)`), and
`len()` of a size a call chose is that size, as `.shape[0]` is (issue
359). `np.shape(x)` is the tuple `x.shape` gives, so `np.zeros(np.shape(x))`
has `x`'s shape. Assigned to a local that is bound again in the function (`total =
x.size; total += y.size`, `n = len(d); n //= 2`, or a parameter),
`.size` and `len()` stay `int`, since mypy types the local from its
first binding.

## Joining

`concatenate` (and `concat`, its array-API name) adds dims on the axis, `stack` adds the
stacked axis, `vstack`/`hstack`/`dstack`/`column_stack` promote then
concatenate — including enum-driven stacks; mismatches error. `append`
with an axis is `concatenate` of the two; without one it ravels both, so
`np.append(v, 0.0)` of `(N,)` is `(N+1,)`, and a Python scalar counts as
an array of its default dtype (`np.append(w, 0.0)` of float32 is float64,
as numpy has it). `unstack`
undoes `stack`: one array per entry of the axis, each without it, as a
tuple of that many for a literal size up to 32 (so `a, b = ...` is
checked) and `tuple[A, ...]` otherwise. Lists
built at runtime whose items share one shape (typed lists, list
comprehensions) leave only the joined axis unknown. Items typed as a
union of arrays of one rank join too: `np.hstack([l.ravel() for l in
(W, b)])` is `(?U,)`. An axis the join does not grow keeps a name one
item has there against an `int` or unknown size, since the items must
agree: `np.hstack` of two `(N, N, ?U)` arrays is `(N, 2*N, ?U)`. Two
unknowns, or two different names (a `[numty-names]` report), make it
unknown. `np.r_[...]` joins along the first axis (a scalar or a 0-d
array is `(1,)`) and `np.c_[...]` like `column_stack` (a 1-D item is a
column, a scalar or a 0-d array `(1, 1)`), along the last. `np.block` of a nested list display promotes every item to the
nesting depth (or the largest rank) and joins the innermost lists along
the last axis, the lists around them along the one before:
`np.block([a, b])` of matrices is `hstack`, `np.block([[a], [b]])` is
`vstack`, with the same errors (issue 350). Each join in it has its own
unknowns: two block rows of `int` heights are `?U+?U'` tall (issue 405).

## Reshape

Conserves the total with symbolic sizes and infers `-1`
(`(N, 10, 2)` to `(N, 20)` is fine, `(N, 10, 2)` to `(N, 21)` errors,
`(N, 10)` to `(M, 10)` bails). Over `*Ts` the spelled target is the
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

## Rank changes

`transpose`/`.T` (which bail out over `*Ts`: no
annotation can spell its reversal), `squeeze`, `expand_dims`; bad
permutations, repeated axes and non-1 squeeze axes error. `squeeze`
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
`ediff1d` flattens first, so `(N,)` gives `(N-1,)`),
`cumsum`/`cumprod` (shape-preserving; `cumulative_sum` and `cumulative_prod`
likewise, with one more along the axis for `include_initial=True`), `trapezoid` (drops `axis`, -1 by
default; integer and bool samples give float64, and an array `x` of
sample points joins the dtype), `percentile`/`quantile` and their `nan`
twins (the shape of `q`, then the reduced shape; a scalar `q` over every
axis is a numpy scalar, `np.float64` for float64 data, as `median` gives).
A `dtype=` the reduction is given sets the result's dtype and leaves the
shape as it is without one: `i.sum(axis=0, dtype=np.float32)` of a
`(3, 4)` array is `(4,)` float32, and `keepdims=True` gives `(1, 4)`.

What each reduction refuses is read from
[shaperules](https://github.com/sofeikov/shaperules) by the reduction's
name, as NumPy has it: an axis out of range or named twice is an error
for all of them; `mean`, `std`, `var`, `median` and `average` refuse
`axis=0` on a 0-d array, where `sum`, `max` and `any` accept it;
`axis=(0,)` on a 0-d array is an error for every one; `max`, `min`,
`ptp`, `argmax` and their `nan` forms have no value for an axis with no
elements (`np.max(x, axis=0)` of a `(0, 3)` array, unless `initial=` is
given); and `average` of a `(0, 3)` array along axis 1 has no elements
to divide by.

## Matmul family

`matmul` solves inner dims and batch-broadcasts
through shared `*Ts` (a lone concrete 1-D/2-D operand contributes an
empty batch). The rest solves through the same inner-dim machinery:
`dot` (no batch broadcast past rank 2), `tensordot` (int or pair-of-lists
axes), `inner`/`outer`/`vdot` (scalars included; `outer` ravels each
operand, so `(N,)` by `(T,)` is `(N, T)` and an `(N, D)` operand counts
`D*N`), and `take` (the axis is
swapped for the index shape; literal indices past the axis error unless
`mode` clips or wraps). `matmul` on a scalar or 0-d operand errors, while
`dot` with a scalar or 0-d operand is multiplication (`np.dot(B, 0)` and
`B.dot(0)` keep `B`'s shape), and
`linalg.norm` with an explicit `ord` needs one or two reduced axes.
`linalg.matrix_norm` reduces the last two axes and `linalg.vector_norm`
reduces `axis` (every axis by default), both in the real dtype, with
`keepdims=True` keeping the reduced axes as 1.
`linalg.det` and `linalg.slogdet` keep an `int` batch axis: `(int, N, N)` gives `(int,)`.
`linalg.diagonal` and `linalg.trace` work on the last two axes, where
`np.diagonal` and `np.trace` take the first two: `(B, N, N)` gives `(B, N)`
and `(B,)`, the trace in `sum`'s dtype.
`linalg.matmul` is `matmul`, and its errors are the same; `linalg.outer` is
`outer` for two vectors (NumPy refuses any other rank, which keeps the
stubs' answer).
`linalg.multi_dot` folds `matmul` over a list or tuple display of arrays,
a 1-D first array a row and a 1-D last one a column: `(N, K)`, `(K, M)`,
`(M, P)` give `(N, P)`, two vectors at the ends give a scalar, and a
mismatch names the two arrays (`arrays[0] and arrays[1]`).
`linalg.tensorinv(a, ind)` moves the first `ind` axes to the end
(`(N, K, N, K)` stays `(N, K, N, K)`, `(6, 2, 3)` with `ind=1` gives
`(2, 3, 6)`) in `inv`'s dtype, when the two products are shown equal.
`vecdot`, `matvec` and `vecmat` are `matmul` with each vector made a row or
a column: stacks broadcast, the core sizes must agree, and the axes the
vectors gained are dropped, so `vecdot` of `(N, K)` and `(K,)` is `(N,)`.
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
or else b's rows. One unknown on both sides of a contraction (`q @ r` of one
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
`np.corrcoef(x)` has the same shape and dtype, except that one variable
is a numpy scalar rather than a 0-d array.

## Indexing

Consumes leading dims without an ellipsis (`v[0]`,
`v[None, ...]`). Comparisons broadcast and return bool arrays; `argmax`
drops the axis, `sort` keeps the shape (so does `sort_complex`, in
complex64 for int8, int16, uint8 and uint16 and in complex128 for the
other real dtypes), and a literal `partition` kth
past the axis errors. A list of integers is a 1-D fancy index
(`x[:, [k]]` is `(N, 1)`, a `list[int]` value adds a `?U` axis, or
leaves the result unknown as before when it is assigned to a local
bound again, such as `rows = x[train]; rows = x[test]`), and
`list()`, `iter()`, `enumerate()` and `zip()` give an array's rows as a
`for` does (issue 361). Slice bounds over `int` variables are in
[Indexing](../guide/indexing.md).

## Shape math

`tril`/`triu` preserve (a 1-D input becomes `(N, N)`);
`trace` drops `axis1` and `axis2`, the first two axes unless written
(a scalar for a matrix), and reports equal or out-of-range axes;
`interp(x, xp, fp)` has the shape of `x` in float64 (a float64 for a
scalar `x`), and `xp` and `fp` must be one length;
`piecewise(x, condlist, funclist)` has the shape and dtype of `x`, since
NumPy fills `zeros_like(x)`;
`apply_along_axis(func1d, axis, a)` puts the shape that `func1d` returns
for a 1-D slice of `a` where the axis was (a scalar drops it, `np.diag`
makes it two), with mypy's own type for that call, so a function of
yours is read from its annotation; extra arguments for `func1d` keep the
stubs;
`flip`/`fliplr`/`flipud`/`roll` preserve (with rank floors
and axis checks; `flip` rejects a repeated axis, `roll` a shift that does
not match its axes), `rot90` swaps dims on odd turns (equal axes error),
`gradient` keeps the shape for one resolved axis and gives a tuple of one
such array per axis for several (every axis of an N-d array by default),
`unwrap` keeps the shape
(float dtypes stay, integer and bool samples give float64; a `period` that
is not a Python float keeps the stubs' answer), `i0` keeps the shape (float
dtypes stay, integer and bool input gives float64, as for `sinc`),
`convolve`/`correlate`
compute full/valid/same lengths (empty operands error). The fft family tracks complex dtypes — `rfft` halves (`N//2+1`),
`ihfft` has `rfft`'s shape and dtype and `hfft` `irfft`'s (`n`, or
`2*(m-1)` points from `m`, so `2*K-2` from `K`, in the real dtype),
`fftn`/`rfftn` apply `s` over `axes` with trailing alignment, and the
2-D ones (`fft2`, `ifft2`, `rfft2`, `irfft2`) over their `axes`, `(-2, -1)`
by default; bad axes and non-positive sizes error. `irfftn` and `irfft2` are `irfft` on the last
axis they transform (`(N, 2*K-2)` from `(N, K)`), or its `s` entry; the
other axes keep their size. numpy's stubs keep the input's shape for every
transform, so a call that changes the shape where the plugin cannot read
it keeps their dtype with an unknown shape: an `n` or `s` entry that is a
plain `int`, or an `axis` or `axes` that is not a literal with `n`, `s` or a
real transform. `fft(z, axis=ax)` and `fftn(z, axes=(ax,))` keep the shape. `fftfreq(n)` is `(n,)` and `rfftfreq(n)` is
`(n//2+1,)`, the size `rfft` gives an `n`-long axis, so
`np.fft.rfft(v) * np.fft.rfftfreq(len(v))` lines up; a plain `int` `n` or
an array `d` keeps the stubs' answer.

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
rows; a list of indices gives `?U`), `split` returns a list of equal parts (`?U` for
uneven index splits), and `vsplit`, `hsplit` and `dsplit` split along
axis 0, 1 (0 for a vector) and 2; negative counts and uneven divisions
error. `np.packbits(b, axis=1)` of `(N, K)` is `(N, (K+7)//8)` uint8, the
size `b[:, ::8]` has, and `np.unpackbits(u, axis=1)` is `(N, 8*K)`, or
`count` bits (`count=-3` drops three: `8*K-3`; `count=b.shape[1]` is
`K`). Without `axis` both flatten first. Other dtypes than numpy takes
(integer or bool for `packbits`, uint8 for `unpackbits`) and an axis
that is not a literal keep the stubs' answer. `x.view(dtype)` reads the
last axis as items of the new size: `(N, K)` float64 viewed as float32 is
`(N, 2*K)`, as uint8 `(N, 8*K)`, and float32 viewed as float64 is
`(N, K//2)` (numpy raises unless the bytes divide evenly). A `type=`, a
dtype of unknown size and a 0-d array keep the stubs' answer.

## Selection

`unique` keeps the dtype with a `?U` length (rank kept for
`axis=`). With literal `return_index`/`return_inverse`/`return_counts`
it is numpy's tuple: the index and counts arrays are int64 and share
the values' `?U`, and the inverse has the input's shape (its axis length
with `axis=`), and `unique_values(x)` is `unique(x)`.
`union1d`/`intersect1d`/`setdiff1d`/`setxor1d` of two arrays
are `(?U,)` in the promoted dtype (`setdiff1d`: the first array's).
`count_nonzero(a, axis=...)` drops the axes like
`a.sum(axis=...)` (keeps them as 1 with `keepdims=True`) in int64; a
full count stays numpy's scalar. `select(condlist, choicelist, default)`
broadcasts every condition and choice, in the result type of the choices
and the default, Python scalars weak (`[w, 1]` keeps float32).
`choose(a, choices)` and `a.choose(choices)` do the same for an
integer or bool `a` and its choices (a list or tuple display, or an
array whose first axis lists them).
`nonzero`/`where` with one argument (and `a.nonzero()`) return per-dim `?U` tuples (one
`?U` shared by every axis when the input has an `int` size, so
`np.stack(np.nonzero(m))` is `(2, ?U)`)
(`flatnonzero` flattens, `argwhere` pairs), `extract(condition, arr)` is
`(?U,)` in arr's dtype, `compress(condition, a, axis)` and
`a.compress(condition, axis)` cut `axis` to
`?U` (1-D without an axis), `trim_zeros` gives each trimmed axis (all of
them without `axis=`) a `?U` of its own, `isin` keeps the input shape
with a bool dtype, `searchsorted` follows the values shape (one scalar
value, or a 0-d array, gives an int64 scalar), and so does
`digitize(x, bins)` (the shape of `x`, int64); 0-d nonzero
errors. `histogram` returns `(counts, edges)` with one edge more than
counts: `bins=16` gives `(16,)` and `(17,)`, an array of `B` edges gives
`(B-1,)` and `(B,)`; a count that is a size, `bins=k` with `k: K`, gives
`(K,)` and `(K+1,)`. The counts are int64, and the edges have the dtype
of the edges array, or of the data for a count of bins (float64 for
integer data). `histogram_bin_edges` is that edges array alone.
`histogram2d(x, y, bins)` returns `(H, xedges, yedges)`: H is float64
with one axis per count (`bins=[3, 4]` gives `(3, 4)`, `bins=k` with
`k: K` gives `(K, K)`), and each edges array has one entry more, in
the promoted float dtype of `x` and `y` (float64 for integer data).
`histogramdd(sample, bins)` returns `(H, edges)` the same way, H with one
axis per dimension of an `(N, D)` sample with a literal `D` (or a display
of `D` 1-D arrays); the edges are a list, so its item has one length only
when every count is the same. Arrays of edges keep the stubs' answer. `split` and `array_split` at a 1-D array of positions
return a list of pieces with a `?U` size on the axis. `bincount(x,
weights=w)` needs one weight per entry of `x`: provably different
lengths are an error, two different names a `[numty-names]` report.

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
value typed `float` (issue 360); a scalar member of a union (`float |
F64[n]`) keeps the stubs' answer. As the value of a local that is bound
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
in `a`'s dtype (`np.resize(v, x.shape)` is `x`'s shape), and
`np.indices(dims)` is `(len(dims), *dims)`: `np.indices((n, 3))` is
`(2, N, 3)`. `sparse=True` and a negative literal size keep the stubs'
answer. `np.mgrid[...]` of `k` slices is `(k, *lengths)` and `np.ogrid[...]`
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
the count. `np.ravel_multi_index((i, j), dims)` has the index arrays'
shape; index arrays of different shapes keep the stubs' answer. `np.lexsort(keys)`
has the shape of one key, for a tuple of keys of one shape or an array
whose first axis counts them. `np.diag_indices(n, ndim)` is `ndim` intp
arrays of `(n,)`, and `np.diag_indices_from(a)` reads both from a square `a`.
`np.tril_indices(n, k, m)` and `np.triu_indices` (and their `_from` forms
for a 2-D array) are two intp arrays of one length: the count of the
triangle for literal sizes and a literal `k` (`np.triu_indices(4, 1)` is
`(6,)` twice), one fresh unknown shared by both otherwise.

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

`reduce` drops the axis, `accumulate` keeps the shape, `outer` joins the
two shapes, and `reduceat` has one entry per index, whatever kind of size
the index array has (`I64[K]`, `I64[int]`). `maximum`, `minimum`, `fmax`
and `fmin` keep the operand's dtype; `add` and `multiply` keep a float or
complex operand and widen a bool or signed integer to int64 and an
unsigned one to uint64; the `logical_*` ufuncs give bool
(`tests/fixtures/coverage_batch_2.py`).

## Symbolic arithmetic

Dims stay exact through arithmetic (`N*2`, `N+2`, `N//2+1`, `C*H*W`).
See [Symbolic arithmetic](../guide/symbolic.md).

## polars and numba

See [polars and numba](../guide/integrations.md).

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
`float32`), `rng(..., dtype=np.float32)` is honored, `clip` promotes
across all operands, `linalg.solve` maps ints to `float64` and rejects
`float16`, and reductions keep NumPy dtypes (`sum` of ints is `int64`,
`mean` is `float64`, complex `std` is real).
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
`(deg+1, K)` for an `(M, K)` `y`; `np.polyval(p, x)` has the shape of
`x` in the promoted dtype of `p` and `x`. numpy makes `p` an array, so
`np.polyval([1.0, 2.0], x)` of a float32 `x` is float64, and a scalar `x`
gives a numpy scalar. `np.polyder(p, m)` has `m`
coefficients fewer (`(N-m,)`, `(0,)` once `m` reaches a literal count)
in `p`'s dtype promoted with int64, and `np.polyint(p, m)` has `m` more
in float64 (complex128 for complex `p`); `m=0` gives `p` back.
`np.polyadd(a1, a2)` and `np.polysub` have as many coefficients as the
longer polynomial (the larger of two literal counts, or the one size on
both sides) in the promoted dtype.
`Generator` and `RandomState` random methods, and the
module functions bound to the global `RandomState` (`np.random.normal`,
`np.random.choice`, ...), solve from `size=`; the integer
samplers (`poisson`, `binomial`, `geometric`, `hypergeometric`,
`negative_binomial`, `zipf`, `logseries`, and `RandomState.randint`) keep the stubs' dtype. With no `size=`, a sampler
draws one value per element of its parameters' broadcast shape
(`rng.normal(mu, 1.0)` with `mu: F64[K]` is `(K,)`); parameters that
cannot broadcast are an error. The legacy `rand(d0, d1, ...)` and
`randn(...)` (module and `RandomState`) take each positional as a size,
as `np.zeros` does: `rs.rand(n, m)` with `n: N`, `m: M` is `(N, M)`; a
plain `int` size keeps the stubs' answer, as in `size=`. The
`permutation` method (and `np.random.permutation`) reads a scalar count
the same way: `rng.permutation(n)` is `(N,)` int64, and
`rng.permutation(x.shape[1])` is the size of that axis. Tuple and list displays keep per-item precision. An explicit
`dtype=` you name is used as-is when it resolves (a type such as `float`
or `np.float64`, a scalar constructor such as `np.float32`, a string
such as `"float64"`, or an `np.dtype`, including the `.dtype` of a
float32 or int32 array); anything exotic bails out
instead of guessing. Builders, `arange` and conversions keep their shape
under every spelling: `np.zeros(n + 1, np.float64)` is `(N+1,)` and
`np.asarray(c, np.float64)` keeps `c`'s shape (issue 349).
`np.asarray_chkfinite` and `np.require` are `np.asarray` with a check or
flags: the same shape and dtype, `np.require(x, np.float32)` included.
