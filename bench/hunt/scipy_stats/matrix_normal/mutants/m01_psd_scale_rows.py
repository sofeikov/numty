# MUTANT: PSD.__init__: U scales the rows of u, np.sqrt(s_pinv)[:, np.newaxis], instead of the columns (square)
"""scipy.stats matrix_normal and matrix_t, extracted and annotated for the numty bug hunt.

Upstream: scipy v1.18.1 (commit e4e854eaa8f18d807cd3496028e257e36caa93cc)

- scipy/stats/_multivariate.py: _squeeze_output (60-68), _eigvalsh_to_eps
  (71-102), _pinv_1d (105-121), _PSD (168-253), matrix_normal_gen
  (_process_parameters 1230-1294, _process_quantiles 1296-1307, _logpdf
  1309-1345, logpdf 1347-1373, rvs 1396-1435, entropy 1437-1473),
  matrix_t_gen (_process_parameters 1746-1831, _process_quantiles 1833-1846,
  _logpdf 1848-1911, logpdf 1913-1976, rvs 2023-2072),
  _cholesky_invwishart_rvs (2128-2163), invwishart_gen._inv_standard_rvs
  (3637-3689) and ._rvs (3691-3732) as used by it.
- scipy.linalg.eigh and scipy.linalg.cholesky(lower=True) are numpy's
  eigh and cholesky; the BLAS trsm/trmm calls of invwishart._rvs are
  np.linalg.solve and a matmul; scipy.special.multigammaln is written out
  with math.lgamma.

The methods of the two ``*_gen`` classes are module functions here
(``mn_*`` for matrix_normal, ``mt_*`` for matrix_t). The typed API takes
float64 arrays: a 2-D mean, covariances that are a scalar, a 1-D diagonal
or a 2-D matrix, and quantiles of rank 2, 3 or (matrix_t) 4. Sizes:
``n_rows`` (upstream's m, numrows), ``n_cols`` (n, numcols), ``n_draws``
(size), ``batch`` (leading axis of the quantiles), ``dim`` (a square side).
"""

from __future__ import annotations

import math
from typing import Generic, TypeVar, overload

import numpy as np

from numty import F64

n_rows = TypeVar("n_rows", bound=int)
n_cols = TypeVar("n_cols", bound=int)
n_draws = TypeVar("n_draws", bound=int)
batch = TypeVar("batch", bound=int)
batch2 = TypeVar("batch2", bound=int)
dim = TypeVar("dim", bound=int)
n_null = TypeVar("n_null", bound=int)

_LOG_2PI = float(np.log(2 * np.pi))
_LOG_PI = float(np.log(np.pi))


# ---------------------------------------------------------------- helpers


def _squeeze_output(out: F64[batch]) -> F64[batch] | F64[()] | np.float64:
    """Remove single-dimensional entries and convert a 0-d result to a scalar."""
    sq = out.squeeze()
    if sq.ndim == 0:
        return sq[()]
    return sq


def _eigvalsh_to_eps(spectrum: F64[dim], cond: float | None = None, rcond: float | None = None) -> float:
    """Cutoff below which an eigenvalue counts as zero."""
    if rcond is not None:
        cond = rcond
    if cond in [None, -1]:
        t = spectrum.dtype.char.lower()
        factor = {"f": 1e3, "d": 1e6}
        cond = factor[t] * float(np.finfo(t).eps)
    assert cond is not None
    eps = cond * float(np.max(abs(spectrum)))
    return eps


def _pinv_1d(v: F64[dim], eps: float = 1e-5) -> F64[dim]:
    """Pseudo-inverse of a vector of eigenvalues."""
    return np.array([0 if abs(x) <= eps else 1 / x for x in v], dtype=float)


def _multigammaln(a: float, d: int) -> float:
    """scipy.special.multigammaln for a scalar ``a``."""
    res = (d * (d - 1) * 0.25) * math.log(math.pi)
    for j in range(1, d + 1):
        res += math.lgamma(a - (j - 1.0) / 2)
    return res


class PSD(Generic[dim]):
    """Coordinated functions of a symmetric positive semidefinite matrix.

    ``U`` is such that ``U @ U.T`` is the pseudo-inverse, ``V`` holds the
    eigenvectors of the negligible eigenvalues (its column count is chosen
    by the data), ``log_pdet`` is the log of the pseudo-determinant.
    """

    def __init__(
        self,
        M: F64[dim, dim],
        cond: float | None = None,
        rcond: float | None = None,
        allow_singular: bool = True,
    ) -> None:
        self._M = M

        s, u = np.linalg.eigh(M)

        eps = _eigvalsh_to_eps(s, cond, rcond)
        if np.min(s) < -eps:
            msg = "The input matrix must be symmetric positive semidefinite."
            raise ValueError(msg)
        d = s[s > eps]
        if len(d) < len(s) and not allow_singular:
            msg = "When `allow_singular is False`, the input matrix must be symmetric positive definite."
            raise np.linalg.LinAlgError(msg)
        s_pinv = _pinv_1d(s, eps)
        U: F64[dim, dim] = np.multiply(u, np.sqrt(s_pinv)[:, np.newaxis])

        self.eps = 1e3 * eps
        self.V: F64[dim, int] = u[:, s <= eps]

        self.rank = len(d)
        self.U = U
        self.log_pdet = float(np.sum(np.log(d)))

        self._pinv: F64[dim, dim] | None = None

    def _support_mask(self, x: F64[batch, dim]) -> np.ndarray[tuple[batch], np.dtype[np.bool_]]:
        """Whether each row of x lies in the support of the distribution."""
        residual = np.linalg.norm(x @ self.V, axis=-1)
        in_support = residual < self.eps
        return in_support

    @property
    def pinv(self) -> F64[dim, dim]:
        if self._pinv is None:
            self._pinv = np.dot(self.U, self.U.T)
        return self._pinv


# ----------------------------------------------------------- matrix_normal


def mn_process_parameters(
    mean: F64[n_rows, n_cols] | None,
    rowcov: F64[n_rows, n_rows] | F64[n_rows] | float,
    colcov: F64[n_cols, n_cols] | F64[n_cols] | float,
) -> tuple[tuple[n_rows, n_cols], F64[n_rows, n_cols], F64[n_rows, n_rows], F64[n_cols, n_cols]]:
    """Infer the dimensions from the mean or the covariances, fill the defaults."""
    # Process mean
    meanshape: tuple[n_rows, n_cols] | None = None
    if mean is not None:
        mean = np.asarray(mean, dtype=float)
        meanshape = mean.shape
        if len(meanshape) != 2:
            raise ValueError("Array `mean` must be two dimensional.")
        if np.any(meanshape == 0):
            raise ValueError("Array `mean` has invalid shape.")

    # Process among-row covariance
    rowcov_a = np.asarray(rowcov, dtype=float)
    rowcov2: F64[n_rows, n_rows]
    if rowcov_a.ndim == 0:
        if meanshape is not None:
            rowcov2 = rowcov_a * np.identity(meanshape[0])
        else:
            rowcov2 = rowcov_a * np.identity(1)  # type: ignore[assignment]  # NUMTY: a 0-d array times identity(1) is Any, and the (1, 1) result cannot be declared for the name the scalar case fixes at 1
    elif rowcov_a.ndim == 1:
        rowcov2 = np.diag(rowcov_a)
    else:
        rowcov2 = rowcov_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 0-d members reach the 1-D branch
    rowshape = rowcov2.shape
    if len(rowshape) != 2:
        raise ValueError("`rowcov` must be a scalar or a 2D array.")
    if rowshape[0] != rowshape[1]:
        raise ValueError("Array `rowcov` must be square.")
    if rowshape[0] == 0:
        raise ValueError("Array `rowcov` has invalid shape.")
    numrows = rowshape[0]

    # Process among-column covariance
    colcov_a = np.asarray(colcov, dtype=float)
    colcov2: F64[n_cols, n_cols]
    if colcov_a.ndim == 0:
        if meanshape is not None:
            colcov2 = colcov_a * np.identity(meanshape[1])
        else:
            colcov2 = colcov_a * np.identity(1)  # type: ignore[assignment]  # NUMTY: a 0-d array times identity(1) is Any, and the (1, 1) result cannot be declared for the name the scalar case fixes at 1
    elif colcov_a.ndim == 1:
        colcov2 = np.diag(colcov_a)
    else:
        colcov2 = colcov_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 0-d members reach the 1-D branch
    colshape = colcov2.shape
    if len(colshape) != 2:
        raise ValueError("`colcov` must be a scalar or a 2D array.")
    if colshape[0] != colshape[1]:
        raise ValueError("Array `colcov` must be square.")
    if colshape[0] == 0:
        raise ValueError("Array `colcov` has invalid shape.")
    numcols = colshape[0]

    # Ensure mean and covariances compatible
    if mean is not None and meanshape is not None:
        if meanshape[0] != numrows:
            raise ValueError("Arrays `mean` and `rowcov` must have the same number of rows.")
        if meanshape[1] != numcols:
            raise ValueError("Arrays `mean` and `colcov` must have the same number of columns.")
    else:
        mean = np.zeros((numrows, numcols))
    dims = (numrows, numcols)

    return dims, mean, rowcov2, colcov2


@overload
def mn_process_quantiles(X: F64[n_rows, n_cols], dims: tuple[n_rows, n_cols]) -> F64[1, n_rows, n_cols]: ...
@overload
def mn_process_quantiles(
    X: F64[batch, n_rows, n_cols], dims: tuple[n_rows, n_cols]
) -> F64[batch, n_rows, n_cols]: ...
def mn_process_quantiles(
    X: F64[n_rows, n_cols] | F64[batch, n_rows, n_cols], dims: tuple[n_rows, n_cols]
) -> F64[1, n_rows, n_cols] | F64[batch, n_rows, n_cols]:
    """Make the last two axes label the components of each data point."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        X = X[np.newaxis, :]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the rank-3 member is lifted too
    if X.shape[-2:] != dims:
        raise ValueError("The shape of array `X` is not compatible with the distribution parameters.")
    return X  # type: ignore[return-value]  # NUMTY: the lifted (1, n_rows, n_cols) member is not tracked through the rebinding under the .ndim test


def mn_logpdf_core(
    dims: tuple[n_rows, n_cols],
    X: F64[batch, n_rows, n_cols],
    mean: F64[n_rows, n_cols],
    row_prec_rt: F64[n_rows, n_rows],
    log_det_rowcov: float,
    col_prec_rt: F64[n_cols, n_cols],
    log_det_colcov: float,
) -> F64[batch]:
    """Log of the matrix normal probability density function (upstream ``_logpdf``).

    ``row_prec_rt @ row_prec_rt.T`` is the inverse of the among-row
    covariance, and the same for the columns.
    """
    numrows, numcols = dims
    roll_dev = np.moveaxis(X - mean, -1, 0)
    scale_dev = np.tensordot(col_prec_rt.T, np.dot(roll_dev, row_prec_rt), 1)
    maha = np.sum(np.sum(np.square(scale_dev), axis=-1), axis=0)
    return -0.5 * (numrows * numcols * _LOG_2PI + numcols * log_det_rowcov + numrows * log_det_colcov + maha)


def mn_logpdf(
    X: F64[n_rows, n_cols] | F64[batch, n_rows, n_cols],
    mean: F64[n_rows, n_cols] | None = None,
    rowcov: F64[n_rows, n_rows] | F64[n_rows] | float = 1,
    colcov: F64[n_cols, n_cols] | F64[n_cols] | float = 1,
) -> F64[batch] | F64[()] | np.float64:
    """Log of the matrix normal probability density function."""
    dims, mean_f, rowcov_f, colcov_f = mn_process_parameters(mean, rowcov, colcov)
    Xq = mn_process_quantiles(X, dims)
    rowpsd = PSD(rowcov_f, allow_singular=False)
    colpsd = PSD(colcov_f, allow_singular=False)
    out = mn_logpdf_core(dims, Xq, mean_f, rowpsd.U, rowpsd.log_pdet, colpsd.U, colpsd.log_pdet)
    return _squeeze_output(out)


def mn_rvs(
    mean: F64[n_rows, n_cols] | None,
    rowcov: F64[n_rows, n_rows] | F64[n_rows] | float,
    colcov: F64[n_cols, n_cols] | F64[n_cols] | float,
    size: n_draws,
    random_state: np.random.RandomState,
) -> F64[n_draws, n_rows, n_cols] | F64[n_rows, n_cols]:
    """Draw random samples from a matrix normal distribution.

    ``size == 1`` gives one ``(n_rows, n_cols)`` matrix.
    """
    dims, mean_f, rowcov_f, colcov_f = mn_process_parameters(mean, rowcov, colcov)
    rowchol = np.linalg.cholesky(rowcov_f)
    colchol = np.linalg.cholesky(colcov_f)
    # The variates are drawn as (n_cols, size, n_rows) and transposed, to
    # keep the random stream of older versions (scipy/scipy#12312).
    std_norm = random_state.standard_normal(size=(dims[1], size, dims[0])).transpose(1, 2, 0)
    out = mean_f + np.einsum("jp,ipq,kq->ijk", rowchol, std_norm, colchol, optimize=True)
    if size == 1:
        return out.reshape(mean_f.shape)
    return out


def mn_entropy_core(dims: tuple[int, int], row_cov_logdet: float, col_cov_logdet: float) -> float:
    n, p = dims
    return 0.5 * n * p * (1 + _LOG_2PI) + 0.5 * p * row_cov_logdet + 0.5 * n * col_cov_logdet


def mn_entropy(
    rowcov: F64[n_rows, n_rows],
    colcov: F64[n_cols, n_cols],
) -> float:
    """Log of the matrix normal differential entropy."""
    dummy_mean = np.zeros((rowcov.shape[0], colcov.shape[0]))
    dims, _, rowcov_f, colcov_f = mn_process_parameters(dummy_mean, rowcov, colcov)
    rowpsd = PSD(rowcov_f, allow_singular=False)
    colpsd = PSD(colcov_f, allow_singular=False)
    return mn_entropy_core(dims, rowpsd.log_pdet, colpsd.log_pdet)


# ---------------------------------------------------------------- matrix_t


def mt_process_parameters(
    mean: F64[n_rows, n_cols] | None,
    row_spread: F64[n_rows, n_rows] | F64[n_rows] | float,
    col_spread: F64[n_cols, n_cols] | F64[n_cols] | float,
    df: float | None,
) -> tuple[tuple[n_rows, n_cols], F64[n_rows, n_cols], F64[n_rows, n_rows], F64[n_cols, n_cols], float]:
    """Infer the dimensions from the mean or the spread matrices, fill the defaults."""
    meanshape: tuple[n_rows, n_cols] | None = None
    if mean is not None:
        mean = np.asarray(mean, dtype=float)
        meanshape = mean.shape
        if 0 in meanshape:
            raise ValueError("Array `mean` has invalid shape.")
        if len(meanshape) != 2:
            raise ValueError("Array `mean` must be 2D.")

    row_a = np.asarray(row_spread, dtype=float)
    row2: F64[n_rows, n_rows]
    if row_a.ndim == 0:
        if meanshape is not None:
            row2 = row_a * np.identity(meanshape[0])
        else:
            row2 = row_a * np.identity(1)  # type: ignore[assignment]  # NUMTY: a 0-d array times identity(1) is Any, and the (1, 1) result cannot be declared for the name the scalar case fixes at 1
    elif row_a.ndim == 1:
        row2 = np.diag(row_a)
    else:
        row2 = row_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 0-d members reach the 1-D branch
    rowshape = row2.shape
    if 0 in rowshape:
        raise ValueError("Array `row_spread` has invalid shape.")
    if len(rowshape) != 2:
        raise ValueError("Array `row_spread` must be a scalar or a 2D array.")
    if rowshape[0] != rowshape[1]:
        raise ValueError("Array `row_spread` must be square.")
    numrows = rowshape[0]

    col_a = np.asarray(col_spread, dtype=float)
    col2: F64[n_cols, n_cols]
    if col_a.ndim == 0:
        if meanshape is not None:
            col2 = col_a * np.identity(meanshape[1])
        else:
            col2 = col_a * np.identity(1)  # type: ignore[assignment]  # NUMTY: a 0-d array times identity(1) is Any, and the (1, 1) result cannot be declared for the name the scalar case fixes at 1
    elif col_a.ndim == 1:
        col2 = np.diag(col_a)
    else:
        col2 = col_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 0-d members reach the 1-D branch
    colshape = col2.shape
    if 0 in colshape:
        raise ValueError("Array `col_spread` has invalid shape.")
    if len(colshape) != 2:
        raise ValueError("Array `col_spread` must be a scalar or a 2D array.")
    if colshape[0] != colshape[1]:
        raise ValueError("Array `col_spread` must be square.")
    numcols = colshape[0]

    if mean is not None and meanshape is not None:
        if meanshape[0] != numrows:
            raise ValueError("Arrays `mean` and `row_spread` must have the same number of rows.")
        if meanshape[1] != numcols:
            raise ValueError("Arrays `mean` and `col_spread` must have the same number of columns.")
    else:
        mean = np.zeros((numrows, numcols))
    dims = (numrows, numcols)

    if df is None:
        df = 1  # default to matrix variate Cauchy
    elif not np.isscalar(df):
        raise ValueError("Degrees of freedom must be a scalar.")
    elif df <= 0:
        raise ValueError("Degrees of freedom must be positive.")

    return dims, mean, row2, col2, df


@overload
def mt_process_quantiles(X: F64[n_rows, n_cols], dims: tuple[n_rows, n_cols]) -> F64[1, n_rows, n_cols]: ...
@overload
def mt_process_quantiles(
    X: F64[batch, n_rows, n_cols], dims: tuple[n_rows, n_cols]
) -> F64[batch, n_rows, n_cols]: ...
@overload
def mt_process_quantiles(
    X: F64[batch, batch2, n_rows, n_cols], dims: tuple[n_rows, n_cols]
) -> F64[batch, batch2, n_rows, n_cols]: ...
def mt_process_quantiles(
    X: F64[n_rows, n_cols] | F64[batch, n_rows, n_cols] | F64[batch, batch2, n_rows, n_cols],
    dims: tuple[n_rows, n_cols],
) -> F64[1, n_rows, n_cols] | F64[batch, n_rows, n_cols] | F64[batch, batch2, n_rows, n_cols]:
    """Make the last two axes label the components of each data point."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        X = X[np.newaxis, :]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the rank-3 member is lifted too
    if X.shape[-2:] != dims:
        raise ValueError("The shape of array `X` is not conformal with the distribution parameters.")
    return X  # type: ignore[return-value]  # NUMTY: the lifted (1, n_rows, n_cols) member is not tracked through the rebinding under the .ndim test


@overload
def mt_logpdf_core(
    dims: tuple[n_rows, n_cols],
    X: F64[batch, n_rows, n_cols],
    mean: F64[n_rows, n_cols],
    df: float,
    invrow_spread: F64[n_rows, n_rows],
    invcol_spread: F64[n_cols, n_cols],
    logdetrow_spread: float,
    logdetcol_spread: float,
) -> F64[batch]: ...
@overload
def mt_logpdf_core(
    dims: tuple[n_rows, n_cols],
    X: F64[batch, batch2, n_rows, n_cols],
    mean: F64[n_rows, n_cols],
    df: float,
    invrow_spread: F64[n_rows, n_rows],
    invcol_spread: F64[n_cols, n_cols],
    logdetrow_spread: float,
    logdetcol_spread: float,
) -> F64[batch, batch2]: ...
def mt_logpdf_core(
    dims: tuple[n_rows, n_cols],
    X: F64[batch, n_rows, n_cols] | F64[batch, batch2, n_rows, n_cols],
    mean: F64[n_rows, n_cols],
    df: float,
    invrow_spread: F64[n_rows, n_rows],
    invcol_spread: F64[n_cols, n_cols],
    logdetrow_spread: float,
    logdetcol_spread: float,
) -> F64[batch] | F64[batch, batch2]:
    """Log of the matrix t probability density function (upstream ``_logpdf``)."""
    m, n = dims
    X_shape = X.shape
    X3: F64[int, n_rows, n_cols]
    if X.ndim > 3:
        X3 = X.reshape(-1, m, n)
    else:
        X3 = X  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the rank-4 member reaches the rank-3 branch
    X_centered = X3 - mean[np.newaxis, ...]
    det_arg = np.identity(n) + np.einsum(
        "nij,njk,nkl,nlp->nip",
        X_centered.transpose(0, 2, 1),
        invrow_spread[np.newaxis, ...],
        X_centered,
        invcol_spread[np.newaxis, ...],
        optimize=True,
    )
    _, logdet = np.linalg.slogdet(det_arg)
    log_d_mn = -((df + m + n - 1) / 2) * logdet
    log_f_mn = (
        _multigammaln((df + m + n - 1) / 2, n)
        - _multigammaln((df + n - 1) / 2, n)
        - (m * n / 2) * _LOG_PI
        - (n / 2) * logdetrow_spread
        - (m / 2) * logdetcol_spread
    )
    retval = log_d_mn + log_f_mn
    if len(X_shape) > 3:
        return retval.reshape(X_shape[:-2])
    return retval


def mt_logpdf(
    X: F64[n_rows, n_cols] | F64[batch, n_rows, n_cols],
    mean: F64[n_rows, n_cols] | None = None,
    row_spread: F64[n_rows, n_rows] | F64[n_rows] | float = 1,
    col_spread: F64[n_cols, n_cols] | F64[n_cols] | float = 1,
    df: float | None = 1,
) -> F64[batch] | F64[()] | np.float64:
    """Log of the matrix t probability density function."""
    dims, mean_f, row_f, col_f, df_f = mt_process_parameters(mean, row_spread, col_spread, df)
    Xq = mt_process_quantiles(X, dims)
    rowpsd = PSD(row_f, allow_singular=False)
    colpsd = PSD(col_f, allow_singular=False)
    invrow_spread = rowpsd.pinv
    invcol_spread = colpsd.pinv
    logdetrow_spread = rowpsd.log_pdet
    logdetcol_spread = colpsd.log_pdet
    out = mt_logpdf_core(
        dims, Xq, mean_f, df_f, invrow_spread, invcol_spread, logdetrow_spread, logdetcol_spread
    )
    return _squeeze_output(out)


def _inv_standard_rvs(
    n_samples: n_draws, d: dim, df: float, random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Lower-triangular factors of standard Wishart draws (invwishart._inv_standard_rvs)."""
    A = np.zeros((n_samples, d, d))

    # Random normal variates for off-diagonal elements
    tri_rows, tri_cols = np.tril_indices(d, k=-1)
    n_tril = d * (d - 1) // 2
    A[..., tri_rows, tri_cols] = random_state.normal(size=(n_samples, n_tril))

    rows = np.arange(d)
    chi_dfs = (df - d + 1) + rows
    A[..., rows, rows] = random_state.chisquare(df=chi_dfs, size=(n_samples, d)) ** 0.5
    return A


def _invwishart_rvs(
    df: float, scale: F64[dim, dim], size: n_draws, random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """invwishart.rvs for a 2-D scale and an integer size, without the final squeeze."""
    d = scale.shape[0]
    C = np.linalg.cholesky(scale)
    A = _inv_standard_rvs(size, d, df, random_state)
    for index in range(size):
        if d > 1:
            # trsm(1., A[index], C, side=1, lower=True): solve X @ A[index] = C
            CA = np.linalg.solve(np.tril(A[index]).T, C.T).T
            # trmm(1., CA, CA, side=1, lower=True, trans_a=True): CA @ tril(CA).T
            A[index] = CA @ np.tril(CA).T
        else:
            A[index][0, 0] = (C[0, 0] / A[index][0, 0]) ** 2
    return A


def _cholesky_invwishart_rvs(
    df: float, scale: F64[dim, dim], size: n_draws, random_state: np.random.RandomState
) -> F64[n_draws, dim, dim]:
    """Lower Cholesky factors of inverse Wishart draws, with df shifted by ``dim - 1``."""
    df_iw = df + scale.shape[0] - 1
    iw_samples = _invwishart_rvs(df_iw, scale, size, random_state)
    chol_samples = np.empty_like(iw_samples)
    for idx in range(size):
        chol_samples[idx] = np.linalg.cholesky(iw_samples[idx]).reshape(iw_samples.shape[1:])
    return chol_samples.reshape((size, *scale.shape))


def mt_rvs(
    mean: F64[n_rows, n_cols] | None,
    row_spread: F64[n_rows, n_rows] | F64[n_rows] | float,
    col_spread: F64[n_cols, n_cols] | F64[n_cols] | float,
    df: float | None,
    size: n_draws,
    random_state: np.random.RandomState,
) -> F64[n_draws, n_rows, n_cols] | F64[n_rows, n_cols]:
    """Draw random samples from a matrix t distribution.

    The inverse Wishart factor is drawn on the smaller of the two sides.
    """
    dims, mean_f, row_f, col_f, df_f = mt_process_parameters(mean, row_spread, col_spread, df)
    std_norm = random_state.standard_normal(size=(dims[1], size, dims[0])).transpose(1, 2, 0)

    rowchol: F64[n_draws, n_rows, n_rows] | F64[1, n_rows, n_rows]
    colchol: F64[n_draws, n_cols, n_cols] | F64[1, n_cols, n_cols]
    if dims[0] <= dims[1]:
        rowchol = _cholesky_invwishart_rvs(df_f, row_f, size, random_state)
        colchol = np.linalg.cholesky(col_f)[np.newaxis, ...]
    else:
        rowchol = np.linalg.cholesky(row_f)[np.newaxis, ...]
        colchol = _cholesky_invwishart_rvs(df_f, col_f, size, random_state)

    t_raw = np.einsum("ijp,ipq,ikq->ijk", rowchol, std_norm, colchol, optimize=True)
    t_centered = mean_f[np.newaxis, ...] + t_raw
    if size == 1:
        return t_centered.reshape(mean_f.shape)
    return t_centered
