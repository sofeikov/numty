"""scipy.stats wishart and invwishart, extracted and annotated for the numty bug hunt.

Upstream: scipy v1.18.1 (commit e4e854eaa8f18d807cd3496028e257e36caa93cc)

- scipy/stats/_multivariate.py: _squeeze_output (60-68), wishart_gen
  (_process_parameters 2740-2766, _process_quantiles 2768-2803, _process_size
  2805-2817, _logpdf 2819-2863, logpdf 2865-2892, _mean 2916-2931, mean
  2933-2947, _mode 2949-2968, mode 2970-2987, _var 2989-3008, var 3010-3024,
  _standard_rvs 3026-3076, _rvs 3078-3121, rvs 3123-3152, _entropy 3154-3180,
  entropy 3182-3201, _cholesky_logdet 3203-3229), invwishart_gen (_logpdf
  3428-3469, logpdf 3471-3495, _mean 3519-3538, mean 3540-3558, _mode
  3560-3575, mode 3577-3592, _var 3594-3616, var 3618-3635,
  _inv_standard_rvs 3637-3689, _rvs 3691-3732, rvs 3734-3763, _entropy
  3765-3772, entropy 3774-3777).
- scipy.linalg.cholesky(lower=True) is numpy's cholesky; cho_solve and the
  BLAS trsm/trmm calls are np.linalg.solve and a matmul;
  scipy.special.multigammaln and psi are written out below.

The methods of the two ``*_gen`` classes are module functions (``w_*`` for
wishart, ``iw_*`` for invwishart). The typed API takes float64 arrays: a
scale that is a scalar, a 1-D diagonal or a 2-D matrix, and quantiles
``(dim, dim)`` or ``(dim, dim, n_pts)``: the points are on the LAST axis.
Draws put the sample axes first: ``(*size, dim, dim)``. Sizes: ``dim``,
``n_pts`` (quantiles), ``n_draws`` (the size: an integer or a 1-tuple; a
size of several axes runs, but has no spelling here).
"""

from __future__ import annotations

import math
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64

dim = TypeVar("dim", bound=int)
n_pts = TypeVar("n_pts", bound=int)
n_draws = TypeVar("n_draws", bound=int)
n_arg = TypeVar("n_arg", bound=int)
Ts = TypeVarTuple("Ts")

_LOG_2 = float(np.log(2))


# ---------------------------------------------------------------- helpers


def _squeeze_output(out: F64[*Ts]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Remove single-dimensional entries and convert a 0-d result to a scalar.

    The rank of the result depends on which sizes are 1, so it has no
    static spelling.
    """
    sq = out.squeeze()
    if sq.ndim == 0:
        return sq[()]
    return sq


def _multigammaln(a: float, d: int) -> float:
    """scipy.special.multigammaln for a scalar ``a``."""
    res = (d * (d - 1) * 0.25) * math.log(math.pi)
    for j in range(1, d + 1):
        res += math.lgamma(a - (j - 1.0) / 2)
    return res


def _psi(x: F64[n_arg]) -> F64[n_arg]:
    """scipy.special.psi (digamma) for positive arguments: recurrence, then the asymptotic series."""
    y = np.array(x, dtype=float)
    res = np.zeros_like(y)
    while np.any(y < 10.0):
        small = y < 10.0
        res[small] -= 1.0 / y[small]
        y[small] += 1.0
    f = 1.0 / (y * y)
    series = f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))))
    return res + np.log(y) - 0.5 / y - series


def _cholesky_logdet(scale: F64[dim, dim]) -> tuple[F64[dim, dim], float]:
    """Lower Cholesky factor of ``scale`` and ``log(det(scale))``."""
    c_decomp = np.linalg.cholesky(scale)
    logdet = 2 * np.sum(np.log(c_decomp.diagonal()))
    return c_decomp, float(logdet)


def _process_size(size: n_draws | tuple[n_draws]) -> tuple[int, tuple[n_draws]]:
    size_a = np.asarray(size)

    if size_a.ndim == 0:
        size_a = size_a[np.newaxis]
    elif size_a.ndim > 1:
        raise ValueError(
            "Size must be an integer or tuple of integers;"
            " thus must have dimension <= 1."
            f" Got size.ndim = {str(tuple(size_a))}"
        )
    n = int(size_a.prod())
    shape = tuple(size_a)

    return n, shape


# ----------------------------------------------------------------- wishart


def w_process_parameters(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> tuple[int, float, F64[dim, dim]]:
    if scale is None:
        scale = 1.0
    scale_a = np.asarray(scale, dtype=float)

    scale2: F64[dim, dim]
    if scale_a.ndim == 0:
        scale2 = scale_a[np.newaxis, np.newaxis]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, and the (1, 1) result cannot be declared for the name the scalar case fixes at 1
    elif scale_a.ndim == 1:
        scale2 = np.diag(scale_a)
    elif scale_a.ndim == 2 and not scale_a.shape[0] == scale_a.shape[1]:
        raise ValueError(
            f"Array 'scale' must be square if it is two dimensional, but scale.scale = {str(scale_a.shape)}."
        )
    elif scale_a.ndim > 2:
        raise ValueError(f"Array 'scale' must be at most two-dimensional, but scale.ndim = {scale_a.ndim}")
    else:
        scale2 = scale_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 1-D and 0-d members reach the 2-D branch

    d = scale2.shape[0]

    if df is None:
        df = d
    elif not np.isscalar(df):
        raise ValueError("Degrees of freedom must be a scalar.")
    elif df <= d - 1:
        raise ValueError("Degrees of freedom must be greater than the dimension of scale matrix minus 1.")

    return d, df, scale2


def w_process_quantiles(
    x: F64[dim, dim, n_pts] | F64[dim, dim] | F64[dim] | float, d: dim
) -> F64[dim, dim, n_pts] | F64[dim, dim, 1]:
    """Make the last axis label the data points: the result is ``(dim, dim, n_pts)``."""
    x_a = np.asarray(x, dtype=float)

    x3: F64[dim, dim, n_pts] | F64[dim, dim, 1]
    if x_a.ndim == 0:
        x3 = x_a * np.eye(d)[:, :, np.newaxis]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D member is broadcast to (dim, dim, dim) and the 0-d member is Any
    elif x_a.ndim == 1:
        if d == 1:
            x3 = x_a[np.newaxis, np.newaxis, :]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so every member is lifted
        else:
            x3 = np.diag(x_a)[:, :, np.newaxis]  # type: ignore[numty-shape, numty-axis, arg-type]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 3-D members reach np.diag
    elif x_a.ndim == 2:
        if not x_a.shape[0] == x_a.shape[1]:
            raise ValueError(
                f"Quantiles must be square if they are two dimensional, but x.shape = {str(x_a.shape)}."
            )
        x3 = x_a[:, :, np.newaxis]  # type: ignore[numty-axis, assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 1-D member is indexed with two slices
    elif x_a.ndim == 3:
        if not x_a.shape[0] == x_a.shape[1]:
            raise ValueError(
                "Quantiles must be square in the first two dimensions "
                f"if they are three dimensional, but x.shape = {str(x_a.shape)}."
            )
        x3 = x_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so every member reaches the 3-D branch
    else:
        raise ValueError(
            "Quantiles must be at most two-dimensional with an "
            f"additional dimension for multiple components, but x.ndim = {x_a.ndim}"
        )

    # Now we have 3-dim array; should have shape [dim, dim, *]
    if not x3.shape[0:2] == (d, d):
        raise ValueError(
            f"Quantiles have incompatible dimensions: should be {(d, d)}, got {x3.shape[0:2]}."
        )

    return x3


def w_logpdf_core(
    x: F64[dim, dim, n_pts], d: int, df: float, scale: F64[dim, dim], log_det_scale: float, C: F64[dim, dim]
) -> F64[n_pts]:
    """Log of the Wishart probability density function (upstream ``_logpdf``).

    ``C`` is the lower Cholesky factor of the scale matrix.
    """
    # log determinant of x
    # Note: x has components along the last axis, so that x.T has
    # components alone the 0-th axis. Then since det(A) = det(A'), this
    # gives us a 1-dim vector of determinants

    # Retrieve tr(scale^{-1} x)
    log_det_x = np.empty(x.shape[-1])
    scale_inv_x = np.empty(x.shape)
    tr_scale_inv_x = np.empty(x.shape[-1])
    for i in range(x.shape[-1]):
        _, log_det_x[i] = _cholesky_logdet(x[:, :, i])
        # scipy.linalg.cho_solve((C, True), x[:, :, i])
        scale_inv_x[:, :, i] = np.linalg.solve(C.T, np.linalg.solve(C, x[:, :, i]))
        tr_scale_inv_x[i] = scale_inv_x[:, :, i].trace()

    # Log PDF
    out = (0.5 * (df - d - 1) * log_det_x - 0.5 * tr_scale_inv_x) - (
        0.5 * df * d * _LOG_2 + 0.5 * df * log_det_scale + _multigammaln(0.5 * df, d)
    )

    return out


def w_logpdf(
    x: F64[dim, dim, n_pts] | F64[dim, dim] | F64[dim] | float,
    df: float | None,
    scale: F64[dim, dim] | F64[dim] | float | None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Log of the Wishart probability density function, one value per point."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    xq = w_process_quantiles(x, scale_f.shape[0])

    # Cholesky decomposition of scale, get log(det(scale))
    C, log_det_scale = _cholesky_logdet(scale_f)

    out = w_logpdf_core(xq, d, df_f, scale_f, log_det_scale, C)
    return _squeeze_output(out)


def w_mean_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim]:
    return df * scale


def w_mean(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Mean of the Wishart distribution."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = w_mean_core(d, df_f, scale_f)
    return _squeeze_output(out)


def w_mode_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim] | None:
    if df >= d + 1:
        return (df - d - 1) * scale
    return None


def w_mode(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64 | None:
    """Mode of the Wishart distribution, defined for ``df >= dim + 1``."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = w_mode_core(d, df_f, scale_f)
    return _squeeze_output(out) if out is not None else out


def w_var_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim]:
    var = scale**2
    diag = scale.diagonal()  # 1 x dim array
    var += np.outer(diag, diag)
    var *= df
    return var


def w_var(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Variance of each entry of a Wishart matrix."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = w_var_core(d, df_f, scale_f)
    return _squeeze_output(out)


def w_standard_rvs(
    n: int, shape: tuple[n_draws], d: dim, df: float, random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Lower-triangular Bartlett factors ``A`` of standard Wishart draws, ``(*shape, dim, dim)``.

    ``n`` is the product of ``shape``.
    """
    # Random normal variates for off-diagonal elements
    n_tril = d * (d - 1) // 2
    covariances = random_state.normal(size=n * n_tril).reshape(shape + (n_tril,))

    # Random chi-square variates for diagonal elements
    variances = (
        np.r_[[random_state.chisquare(df - (i + 1) + 1, size=n) ** 0.5 for i in range(d)]]
        .reshape((d,) + shape[::-1])
        .T
    )

    # Create the A matri(ces) - lower triangular
    A = np.zeros(shape + (d, d))

    # Input the covariances
    size_idx = tuple([slice(None, None, None)] * len(shape))
    tril_idx = np.tril_indices(d, k=-1)
    A[size_idx + tril_idx] = covariances

    # Input the variances
    diag_idx = np.diag_indices(d)
    A[size_idx + diag_idx] = variances

    return A


def w_rvs_core(
    n: int, shape: tuple[n_draws], d: dim, df: float, C: F64[dim, dim], random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Wishart draws ``(*shape, dim, dim)`` from the Bartlett decomposition (upstream ``_rvs``).

    ``C`` is the lower Cholesky factor of the scale matrix.
    """
    # Calculate the matrices A, which are actually lower triangular
    # Cholesky factorizations of a matrix B such that B ~ W(df, I)
    A = w_standard_rvs(n, shape, d, df, random_state)

    # Calculate SA = C A A' C', where SA ~ W(df, scale)
    # Note: this is the product of a (lower) (lower) (lower)' (lower)'
    #       or, denoting B = AA', it is C B C' where C is the lower
    #       triangular Cholesky factorization of the scale matrix.
    #       this appears to conflict with the instructions in [1]_, which
    #       suggest that it should be D' B D where D is the lower
    #       triangular factorization of the scale matrix. However, it is
    #       meant to refer to the Bartlett (1933) representation of a
    #       Wishart random variate as L A A' L' where L is lower triangular
    #       so it appears that understanding D' to be upper triangular
    #       is either a typo in or misreading of [1]_.
    for index in np.ndindex(A.shape[:-2]):
        CA = np.dot(C, A[index])
        A[index] = np.dot(CA, CA.T)

    return A


def w_rvs(
    df: float | None,
    scale: F64[dim, dim] | F64[dim] | float | None,
    size: n_draws | tuple[n_draws],
    random_state: np.random.RandomState,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Draw random samples from a Wishart distribution: ``(*size, dim, dim)``, squeezed."""
    n, shape = _process_size(size)
    d, df_f, scale_f = w_process_parameters(df, scale)

    # Cholesky decomposition of scale
    C = np.linalg.cholesky(scale_f)

    out = w_rvs_core(n, shape, scale_f.shape[0], df_f, C, random_state)

    return _squeeze_output(out)


def w_entropy_core(d: int, df: float, log_det_scale: float) -> float:
    return float(
        0.5 * (d + 1) * log_det_scale
        + 0.5 * d * (d + 1) * _LOG_2
        + _multigammaln(0.5 * df, d)
        - 0.5 * (df - d - 1) * np.sum(_psi(np.array([0.5 * (df + 1 - (i + 1)) for i in range(d)])))
        + 0.5 * df * d
    )


def w_entropy(df: float | None, scale: F64[dim, dim] | F64[dim] | float | None) -> float:
    """Differential entropy of the Wishart distribution."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    _, log_det_scale = _cholesky_logdet(scale_f)
    return w_entropy_core(d, df_f, log_det_scale)


# -------------------------------------------------------------- invwishart


def iw_logpdf_core(
    x: F64[dim, dim, n_pts], d: int, df: float, log_det_scale: float, C: F64[dim, dim]
) -> F64[n_pts]:
    """Log of the inverse Wishart probability density function (upstream ``_logpdf``).

    ``C`` is the lower Cholesky factor of the scale matrix.
    """
    # Retrieve tr(scale x^{-1})
    log_det_x = np.empty(x.shape[-1])
    tr_scale_x_inv = np.empty(x.shape[-1])
    if d > 1:
        for i in range(x.shape[-1]):
            Cx, log_det_x[i] = _cholesky_logdet(x[:, :, i])
            # trsm(1., Cx, C, side=0, lower=True): solve Cx @ A = C
            A = np.linalg.solve(Cx, C)
            tr_scale_x_inv[i] = np.linalg.norm(A) ** 2
    else:
        log_det_x[:] = np.log(x[0, 0])
        tr_scale_x_inv[:] = C[0, 0] ** 2 / x[0, 0]

    # Log PDF
    out = (
        (0.5 * df * log_det_scale - 0.5 * tr_scale_x_inv)
        - (0.5 * df * d * _LOG_2 + 0.5 * (df + d + 1) * log_det_x)
        - _multigammaln(0.5 * df, d)
    )

    return out


def iw_logpdf(
    x: F64[dim, dim, n_pts] | F64[dim, dim] | F64[dim] | float,
    df: float | None,
    scale: F64[dim, dim] | F64[dim] | float | None,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Log of the inverse Wishart probability density function, one value per point."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    xq = w_process_quantiles(x, scale_f.shape[0])
    C, log_det_scale = _cholesky_logdet(scale_f)
    out = iw_logpdf_core(xq, d, df_f, log_det_scale, C)
    return _squeeze_output(out)


def iw_mean_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim] | None:
    if df > d + 1:
        return scale / (df - d - 1)
    return None


def iw_mean(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64 | None:
    """Mean of the inverse Wishart distribution, defined for ``df > dim + 1``."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = iw_mean_core(d, df_f, scale_f)
    return _squeeze_output(out) if out is not None else out


def iw_mode_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim]:
    return scale / (df + d + 1)


def iw_mode(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Mode of the inverse Wishart distribution."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = iw_mode_core(d, df_f, scale_f)
    return _squeeze_output(out)


def iw_var_core(d: int, df: float, scale: F64[dim, dim]) -> F64[dim, dim] | None:
    if df > d + 3:
        var = (df - d + 1) * scale**2
        diag = scale.diagonal()  # 1 x dim array
        var += (df - d - 1) * np.outer(diag, diag)
        var /= (df - d) * (df - d - 1) ** 2 * (df - d - 3)
        return var
    return None


def iw_var(
    df: float | None, scale: F64[dim, dim] | F64[dim] | float | None
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64 | None:
    """Variance of each entry of an inverse Wishart matrix, defined for ``df > dim + 3``."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    out = iw_var_core(d, df_f, scale_f)
    return _squeeze_output(out) if out is not None else out


def iw_inv_standard_rvs(
    n: int, shape: tuple[n_draws], d: dim, df: float, random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Lower-triangular factors ``A`` with ``A A'`` standard Wishart, ``(*shape, dim, dim)``."""
    A = np.zeros(shape + (d, d))

    # Random normal variates for off-diagonal elements
    tri_rows, tri_cols = np.tril_indices(d, k=-1)
    n_tril = d * (d - 1) // 2
    A[..., tri_rows, tri_cols] = random_state.normal(size=(*shape, n_tril))

    # Random chi variates for diagonal elements
    rows = np.arange(d)
    chi_dfs = (df - d + 1) + rows
    A[..., rows, rows] = random_state.chisquare(df=chi_dfs, size=(*shape, d)) ** 0.5

    return A


def iw_rvs_core(
    n: int, shape: tuple[n_draws], d: dim, df: float, C: F64[dim, dim], random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Inverse Wishart draws ``(*shape, dim, dim)`` (upstream ``_rvs``).

    ``C`` is the lower Cholesky factor of the scale matrix.
    """
    # Get random draws A such that inv(A) ~ iW(df, I)
    A = iw_inv_standard_rvs(n, shape, d, df, random_state)

    for index in np.ndindex(A.shape[:-2]):
        if d > 1:
            # Calculate CA = C A^{-1}: trsm(1., A[index], C, side=1, lower=True)
            CA = np.linalg.solve(np.tril(A[index]).T, C.T).T
            # Get SA = CA CA', where SA ~ iW(df, scale):
            # trmm(1., CA, CA, side=1, lower=True, trans_a=True)
            A[index] = CA @ np.tril(CA).T
        else:
            A[index][0, 0] = (C[0, 0] / A[index][0, 0]) ** 2

    return A


def iw_rvs(
    df: float | None,
    scale: F64[dim, dim] | F64[dim] | float | None,
    size: n_draws | tuple[n_draws],
    random_state: np.random.RandomState,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Draw random samples from an inverse Wishart distribution: ``(*size, dim, dim)``, squeezed."""
    n, shape = _process_size(size)
    d, df_f, scale_f = w_process_parameters(df, scale)

    # Cholesky decomposition of scale
    C = np.linalg.cholesky(scale_f)

    out = iw_rvs_core(n, shape, scale_f.shape[0], df_f, C, random_state)

    return _squeeze_output(out)


def iw_entropy_core(d: int, df: float, log_det_scale: float) -> float:
    # reference: eq. (17) from ref. 3
    psi_eval_points = np.asarray([0.5 * (df - d + i) for i in range(1, d + 1)])
    return float(
        _multigammaln(0.5 * df, d)
        + 0.5 * d * df
        + 0.5 * (d + 1) * (log_det_scale - _LOG_2)
        - 0.5 * (df + d + 1) * _psi(psi_eval_points).sum()
    )


def iw_entropy(df: float | None, scale: F64[dim, dim] | F64[dim] | float | None) -> float:
    """Differential entropy of the inverse Wishart distribution."""
    d, df_f, scale_f = w_process_parameters(df, scale)
    _, log_det_scale = _cholesky_logdet(scale_f)
    return iw_entropy_core(d, df_f, log_det_scale)
