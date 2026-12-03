# MUTANT: CovViaPrecision.covariance: the two triangular solves use the transposed factor in the wrong order (square)
"""scipy.stats multivariate_normal, multivariate_t and the Covariance classes, annotated for the numty bug hunt.

Upstream: scipy v1.18.1 (commit e4e854eaa8f18d807cd3496028e257e36caa93cc)

- scipy/stats/_multivariate.py: _squeeze_output (60-68), _eigvalsh_to_eps
  (71-102), _pinv_1d (105-121), _validate_marginal_input (124-165), _PSD
  (168-253), multivariate_normal_gen (_process_parameters 459-481,
  _process_parameters_Covariance 483-492, _process_parameters_psd 494-547,
  _process_quantiles 549-564, _logpdf 566-591, logpdf 593-619, rvs 803-838,
  entropy 840-858, fit 860-923, marginal 925-952), multivariate_t_gen
  (logpdf 5179-5214, _logpdf 5216-5257, rvs 5388-5433, _process_parameters
  5450-5507, marginal 5509-5536).
- scipy/stats/_covariance.py: Covariance (whiten 341-390, colorize 392-441,
  the properties 443-469), CovViaPrecision (491-523), _dot_diag (526-530),
  CovViaDiagonal (533-565), CovViaCholesky (568-591),
  CovViaEigendecomposition (594-649), CovViaPSD (652-672).
- scipy.linalg.eigh is numpy's eigh; solve_triangular and cho_solve are
  np.linalg.solve; scipy.special.gammaln of a scalar is math.lgamma.

The methods of the ``*_gen`` classes are module functions (``mvn_*``,
``mvt_*``); ``marginal`` returns the parameters of the marginal instead of
a frozen distribution. The typed API takes float64 arrays: a 1-D mean, a
covariance that is a scalar, a 1-D diagonal, a 2-D matrix or a Covariance
object, and quantiles that are one point or a 2-D array of points. Sizes:
``dim`` (the event size), ``n_pts`` (quantiles), ``n_draws`` (size),
``n_keep`` (marginal variables).
"""

from __future__ import annotations

import math
from typing import Any, Generic, TypeVar, overload

import numpy as np

from numty import F64, I64, Bool

dim = TypeVar("dim", bound=int)
n_pts = TypeVar("n_pts", bound=int)
n_draws = TypeVar("n_draws", bound=int)
n_keep = TypeVar("n_keep", bound=int)

_LOG_2PI = float(np.log(2 * np.pi))


# ---------------------------------------------------------------- helpers


@overload
def _squeeze_output(out: F64[n_pts]) -> F64[n_pts] | np.float64: ...
@overload
def _squeeze_output(out: F64[n_pts, dim]) -> F64[n_pts, dim] | F64[n_pts] | F64[dim] | np.float64: ...
def _squeeze_output(
    out: F64[n_pts] | F64[n_pts, dim],
) -> F64[n_pts, dim] | F64[n_pts] | F64[dim] | np.float64:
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


def _validate_marginal_input(dimensions: I64[n_keep], multivariate_dims: int) -> I64[n_keep]:
    """Indices of the variables to keep, with negative ones wrapped."""
    dims = np.copy(dimensions)
    dims = np.atleast_1d(dims)

    if len(dims) == 0:
        msg = "Cannot marginalize all dimensions."
        raise ValueError(msg)

    if not np.issubdtype(dims.dtype, np.integer):
        msg = "Elements of `dimensions` must be integers - the indices of the marginal variables being retained."
        raise ValueError(msg)

    original_dims = np.copy(dims)

    dims[dims < 0] += multivariate_dims

    if len(np.unique(dims)) != len(dims):
        msg = "All elements of `dimensions` must be unique."
        raise ValueError(msg)

    i_invalid = (dims < 0) | (dims >= multivariate_dims)
    if np.any(i_invalid):
        msg = (
            f"Dimensions {original_dims[i_invalid]} are invalid "
            f"for a distribution in {multivariate_dims} dimensions."
        )
        raise ValueError(msg)

    return dims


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
        U: F64[dim, dim] = np.multiply(u, np.sqrt(s_pinv))

        self.eps = 1e3 * eps
        self.V: F64[dim, int] = u[:, s <= eps]

        self.rank = len(d)
        self.U = U
        self.log_pdet = float(np.sum(np.log(d)))

        self._pinv: F64[dim, dim] | None = None

    def _support_mask(self, x: F64[n_pts, dim]) -> Bool[n_pts]:
        """Whether each row of x lies in the support of the distribution."""
        residual = np.linalg.norm(x @ self.V, axis=-1)
        in_support = residual < self.eps
        return in_support

    @property
    def pinv(self) -> F64[dim, dim]:
        if self._pinv is None:
            self._pinv = np.dot(self.U, self.U.T)
        return self._pinv


# ------------------------------------------------------------- covariance


class Covariance(Generic[dim]):
    """Representation of a covariance matrix (scipy/stats/_covariance.py)."""

    _log_pdet: float
    _rank: int
    _shape: tuple[dim, dim]
    _allow_singular: bool

    @overload
    def whiten(self, x: F64[dim]) -> F64[dim]: ...
    @overload
    def whiten(self, x: F64[n_pts, dim]) -> F64[n_pts, dim]: ...
    def whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        """Whitening transformation: the squared norm of the result is the Mahalanobis distance."""
        return self._whiten(np.asarray(x))

    @overload
    def colorize(self, x: F64[dim]) -> F64[dim]: ...
    @overload
    def colorize(self, x: F64[n_pts, dim]) -> F64[n_pts, dim]: ...
    def colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        """Colorizing transformation: the inverse of whiten."""
        return self._colorize(np.asarray(x))

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        raise NotImplementedError

    def _colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        raise NotImplementedError

    def _support_mask(self, x: F64[n_pts, dim]) -> Bool[n_pts]:
        raise NotImplementedError

    @property
    def log_pdet(self) -> np.float64:
        """Log of the pseudo-determinant of the covariance matrix."""
        return np.array(self._log_pdet, dtype=float)[()]

    @property
    def rank(self) -> np.int_:
        """Rank of the covariance matrix."""
        return np.array(self._rank, dtype=int)[()]

    @property
    def covariance(self) -> F64[dim, dim]:
        """Explicit representation of the covariance matrix."""
        raise NotImplementedError

    @property
    def shape(self) -> tuple[dim, dim]:
        """Shape of the covariance array."""
        return self._shape


class CovViaPrecision(Covariance[dim]):
    def __init__(self, precision: F64[dim, dim], covariance: F64[dim, dim] | None = None) -> None:
        if covariance is not None:
            message = "`precision.shape` must equal `covariance.shape`."
            if precision.shape != covariance.shape:
                raise ValueError(message)

        self._chol_P = np.linalg.cholesky(precision)
        self._log_pdet = float(-2 * np.log(np.diag(self._chol_P)).sum(axis=-1))
        self._rank = precision.shape[-1]  # must be full rank if invertible
        self._precision = precision
        self._cov_matrix = covariance
        self._shape = precision.shape
        self._allow_singular = False

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return x @ self._chol_P

    @property
    def covariance(self) -> F64[dim, dim]:
        n = self._shape[-1]
        if self._cov_matrix is None:
            # linalg.cho_solve((self._chol_P, True), np.eye(n))
            return np.linalg.solve(self._chol_P, np.linalg.solve(self._chol_P.T, np.eye(n)))
        return self._cov_matrix

    def _colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        m = x.T.shape[0]
        res = np.linalg.solve(self._chol_P.T, x.T.reshape(m, -1))
        return res.reshape(x.T.shape).T


def _dot_diag(x: F64[dim] | F64[n_pts, dim], d: F64[dim]) -> F64[dim] | F64[n_pts, dim]:
    """``x @ diag(d)`` for one point or a 2-D array of points."""
    return x * d if x.ndim < 2 else x * np.expand_dims(d, -2)  # type: ignore[return-value]  # NUMTY: a test on .ndim does not narrow the union, so the 1-D member reaches the 2-D branch and gives (1, dim)


class CovViaDiagonal(Covariance[dim]):
    def __init__(self, diagonal: F64[dim]) -> None:
        i_zero = diagonal <= 0
        positive_diagonal = np.array(diagonal, dtype=np.float64)

        positive_diagonal[i_zero] = 1  # ones don't affect determinant
        self._log_pdet = float(np.sum(np.log(positive_diagonal), axis=-1))

        psuedo_reciprocals = 1 / np.sqrt(positive_diagonal)
        psuedo_reciprocals[i_zero] = 0

        self._sqrt_diagonal = np.sqrt(diagonal)
        self._LP = psuedo_reciprocals
        self._rank = int(positive_diagonal.shape[-1] - i_zero.sum(axis=-1))
        self._cov: F64[dim, dim] = np.apply_along_axis(np.diag, -1, diagonal)
        self._i_zero = i_zero
        self._shape = self._cov.shape
        self._allow_singular = True

    @property
    def covariance(self) -> F64[dim, dim]:
        return self._cov

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return _dot_diag(x, self._LP)

    def _colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return _dot_diag(x, self._sqrt_diagonal)

    def _support_mask(self, x: F64[n_pts, dim]) -> Bool[n_pts]:
        """Whether each row of x lies in the support of the distribution."""
        return ~np.any(x * np.expand_dims(self._i_zero, -2), axis=-1)


class CovViaCholesky(Covariance[dim]):
    def __init__(self, cholesky: F64[dim, dim]) -> None:
        L = cholesky
        self._factor = L
        self._log_pdet = float(2 * np.log(np.diag(self._factor)).sum(axis=-1))
        self._rank = L.shape[-1]  # must be full rank for cholesky
        self._shape = L.shape
        self._allow_singular = False

    @property
    def covariance(self) -> F64[dim, dim]:
        return self._factor @ self._factor.T

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        m = x.T.shape[0]
        res = np.linalg.solve(self._factor, x.T.reshape(m, -1))
        return res.reshape(x.T.shape).T

    def _colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return x @ self._factor.T


class CovViaEigendecomposition(Covariance[dim]):
    def __init__(self, eigendecomposition: tuple[F64[dim], F64[dim, dim]]) -> None:
        eigenvalues, eigenvectors = eigendecomposition
        message = "The shapes of `eigenvalues` and `eigenvectors` must be compatible."
        try:
            eigenvalues2 = np.expand_dims(eigenvalues, -2)
            eigenvectors, eigenvalues2 = np.broadcast_arrays(eigenvectors, eigenvalues2)
            eigenvalues = eigenvalues2[..., 0, :]
        except ValueError:
            raise ValueError(message)

        i_zero = eigenvalues <= 0
        positive_eigenvalues = np.array(eigenvalues, dtype=np.float64)

        positive_eigenvalues[i_zero] = 1  # ones don't affect determinant
        self._log_pdet = float(np.sum(np.log(positive_eigenvalues), axis=-1))

        psuedo_reciprocals = 1 / np.sqrt(positive_eigenvalues)
        psuedo_reciprocals[i_zero] = 0

        self._LP: F64[dim, dim] = eigenvectors * psuedo_reciprocals
        self._LA: F64[dim, dim] = eigenvectors * np.sqrt(eigenvalues)
        self._rank = int(positive_eigenvalues.shape[-1] - i_zero.sum(axis=-1))
        self._w = eigenvalues
        self._v = eigenvectors
        self._shape = eigenvectors.shape
        self._null_basis: F64[dim, dim] = eigenvectors * i_zero
        self._eps = _eigvalsh_to_eps(eigenvalues) * 10**3
        self._allow_singular = True

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return x @ self._LP

    def _colorize(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return x @ self._LA.T

    @property
    def covariance(self) -> F64[dim, dim]:
        return (self._v * self._w) @ self._v.T

    def _support_mask(self, x: F64[n_pts, dim]) -> Bool[n_pts]:
        """Whether each row of x lies in the support of the distribution."""
        residual = np.linalg.norm(x @ self._null_basis, axis=-1)
        in_support = residual < self._eps
        return in_support


class CovViaPSD(Covariance[dim]):
    """Representation of a covariance provided via an instance of PSD."""

    def __init__(self, psd: PSD[dim]) -> None:
        self._LP = psd.U
        self._log_pdet = psd.log_pdet
        self._rank = psd.rank
        self._cov = psd._M
        self._shape = psd._M.shape
        self._psd = psd
        self._allow_singular = False  # by default

    @property
    def covariance(self) -> F64[dim, dim]:
        return self._cov

    def _whiten(self, x: F64[dim] | F64[n_pts, dim]) -> F64[dim] | F64[n_pts, dim]:
        return x @ self._LP

    def _support_mask(self, x: F64[n_pts, dim]) -> Bool[n_pts]:
        return self._psd._support_mask(x)


# ----------------------------------------------------- multivariate_normal


def mvn_process_parameters_psd(
    mean: F64[dim] | None, cov: F64[dim, dim] | F64[dim] | float | None
) -> tuple[int, F64[dim], F64[dim, dim]]:
    """Infer the dimensionality from the mean or the covariance, return full arrays.

    Upstream's ``_process_parameters_psd(None, mean, cov)``.
    """
    # Try to infer dimensionality
    d: int
    if mean is None:
        if cov is None:
            d = 1
        else:
            cov = np.asarray(cov, dtype=float)
            if cov.ndim < 2:
                d = 1
            else:
                d = cov.shape[0]
    else:
        mean = np.asarray(mean, dtype=float)
        d = mean.size

    # Check input sizes and return full arrays for mean and cov if necessary
    if mean is None:
        mean = np.zeros(d)
    mean = np.asarray(mean, dtype=float)

    if cov is None:
        cov = 1.0
    cov_a = np.asarray(cov, dtype=float)

    if d == 1:
        mean = mean.reshape(1)  # type: ignore[assignment]  # NUMTY: dim is 1 only by the runtime test d == 1, and the (1,) result is refused where dim is declared
        cov_a = cov_a.reshape(1, 1)

    if mean.ndim != 1 or mean.shape[0] != d:
        raise ValueError(f"Array 'mean' must be a vector of length {d}.")
    cov2: F64[dim, dim]
    if cov_a.ndim == 0:
        cov2 = cov_a * np.eye(d)
    elif cov_a.ndim == 1:
        cov2 = np.diag(cov_a)
    elif cov_a.ndim == 2 and cov_a.shape != (d, d):
        rows, cols = cov_a.shape
        if rows != cols:
            msg = f"Array 'cov' must be square if it is two dimensional, but cov.shape = {str(cov_a.shape)}."
        else:
            msg = (
                f"Dimension mismatch: array 'cov' is of shape {cov_a.shape}, "
                f"but 'mean' is a vector of length {len(mean)}."
            )
        raise ValueError(msg)
    elif cov_a.ndim > 2:
        raise ValueError(f"Array 'cov' must be at most two-dimensional, but cov.ndim = {cov_a.ndim}")
    else:
        cov2 = cov_a  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D and 0-d members reach the 1-D branch

    return d, mean, cov2


def mvn_process_parameters_covariance(
    mean: F64[dim] | F64[1] | None, cov: Covariance[dim]
) -> tuple[int, F64[dim], Covariance[dim]]:
    """Broadcast the mean to the dimensionality of a Covariance object."""
    d = cov.shape[-1]
    mean1 = np.array([0.0]) if mean is None else mean
    message = (
        f"`cov` represents a covariance matrix in {d} dimensions,"
        f"and so `mean` must be broadcastable to shape {(d,)}"
    )
    try:
        mean_b = np.broadcast_to(mean1, d)
    except ValueError as e:
        raise ValueError(message) from e
    return d, mean_b, cov


def mvn_process_parameters(
    mean: F64[dim] | None,
    cov: F64[dim, dim] | F64[dim] | float | None | Covariance[dim],
    allow_singular: bool = True,
) -> tuple[int, F64[dim], Covariance[dim]]:
    """Infer the dimensionality from the mean or the covariance, wrap the covariance."""
    if isinstance(cov, Covariance):
        return mvn_process_parameters_covariance(mean, cov)
    else:
        # A plain array is validated as before the Covariance classes
        # existed, then wrapped so that every method sees one interface.
        d, mean_f, cov_f = mvn_process_parameters_psd(mean, cov)
        psd = PSD(cov_f, allow_singular=allow_singular)
        cov_object = CovViaPSD(psd)
        return d, mean_f, cov_object


@overload
def mvn_process_quantiles(x: F64[dim], d: int) -> F64[1, dim]: ...
@overload
def mvn_process_quantiles(x: F64[n_pts, dim], d: int) -> F64[n_pts, dim]: ...
def mvn_process_quantiles(x: F64[dim] | F64[n_pts, dim], d: int) -> F64[1, dim] | F64[n_pts, dim]:
    """Make the last axis label the components of each data point.

    With ``d == 1`` a 1-D ``x`` is ``n`` points of one component, and the
    result is ``(n, 1)``; the typed API reads a 1-D ``x`` as one point.
    """
    x = np.asarray(x, dtype=float)

    if x.ndim == 0:
        x = x[np.newaxis]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, and there is no 0-d member to lift
    elif x.ndim == 1:
        if d == 1:
            x = x[:, np.newaxis]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, and (n, 1) for dim == 1 has no spelling next to (1, dim)
        else:
            x = x[np.newaxis, :]  # type: ignore[assignment]  # NUMTY: a test on .ndim does not narrow the union, so the 2-D member is lifted too

    return x  # type: ignore[return-value]  # NUMTY: the lifted (1, dim) member is not tracked through the rebinding under the .ndim test


def mvn_logpdf_core(x: F64[n_pts, dim], mean: F64[dim], cov_object: Covariance[dim]) -> F64[n_pts]:
    """Log of the multivariate normal probability density function (upstream ``_logpdf``)."""
    log_det_cov, rank = cov_object.log_pdet, cov_object.rank
    dev = x - mean
    log_det_cov1 = np.asarray(log_det_cov)[..., np.newaxis]
    rank1 = np.asarray(rank)[..., np.newaxis]
    maha = np.sum(np.square(cov_object.whiten(dev)), axis=-1)
    return -0.5 * (rank1 * _LOG_2PI + log_det_cov1 + maha)


def mvn_logpdf(
    x: F64[dim] | F64[n_pts, dim],
    mean: F64[dim] | None = None,
    cov: F64[dim, dim] | F64[dim] | float | Covariance[dim] = 1,
    allow_singular: bool = False,
) -> F64[n_pts] | np.float64:
    """Log of the multivariate normal probability density function."""
    d, mean_f, cov_object = mvn_process_parameters(mean, cov, allow_singular)
    xq = mvn_process_quantiles(x, d)
    out = mvn_logpdf_core(xq, mean_f, cov_object)
    if np.any(cov_object.rank < d):
        out_of_bounds = ~cov_object._support_mask(xq - mean_f)
        out[out_of_bounds] = -np.inf
    return _squeeze_output(out)


def mvn_rvs(
    mean: F64[dim] | None,
    cov: F64[dim, dim] | F64[dim] | float | Covariance[dim],
    size: n_draws,
    random_state: np.random.RandomState,
) -> F64[n_draws, dim] | F64[n_draws] | F64[dim] | np.float64:
    """Draw random samples from a multivariate normal distribution."""
    d, mean_f, cov_object = mvn_process_parameters(mean, cov)

    if isinstance(cov_object, CovViaPSD):
        cov_m = cov_object.covariance
        out: F64[n_draws, dim] = random_state.multivariate_normal(mean_f, cov_m, size)
        return _squeeze_output(out)
    else:
        shape = (size, cov_object.shape[-1])
        x = random_state.normal(size=shape)
        return mean_f + cov_object.colorize(x)


def mvn_entropy(mean: F64[dim] | None, cov: F64[dim, dim] | F64[dim] | float | Covariance[dim] = 1) -> float:
    """Differential entropy of the multivariate normal."""
    d, mean_f, cov_object = mvn_process_parameters(mean, cov)
    return float(0.5 * (cov_object.rank * (_LOG_2PI + 1) + cov_object.log_pdet))


def mvn_fit(
    x: F64[n_pts, dim],
    fix_mean: F64[dim] | None = None,
    fix_cov: F64[dim, dim] | None = None,
) -> tuple[F64[dim], F64[dim, dim]]:
    """Maximum likelihood estimate of the mean and the covariance."""
    # input validation for data to be fitted
    if x.ndim != 2:
        raise ValueError("`x` must be two-dimensional.")

    n_vectors, d = x.shape

    # parameter estimation
    # reference: https://home.ttic.edu/~shubhendu/Slides/Estimation.pdf
    if fix_mean is not None:
        # input validation for `fix_mean`
        fix_mean = np.atleast_1d(fix_mean)
        if fix_mean.shape != (d,):
            msg = (
                "`fix_mean` must be a one-dimensional array the same "
                "length as the dimensionality of the vectors `x`."
            )
            raise ValueError(msg)
        mean = fix_mean
    else:
        mean = x.mean(axis=0)

    if fix_cov is not None:
        # input validation for `fix_cov`
        fix_cov = np.atleast_2d(fix_cov)
        # validate shape
        if fix_cov.shape != (d, d):
            msg = (
                "`fix_cov` must be a two-dimensional square array "
                "of same side length as the dimensionality of the "
                "vectors `x`."
            )
            raise ValueError(msg)
        # validate positive semidefiniteness
        # a trimmed down copy from _PSD
        s, u = np.linalg.eigh(fix_cov)
        eps = _eigvalsh_to_eps(s)
        if np.min(s) < -eps:
            msg = "`fix_cov` must be symmetric positive semidefinite."
            raise ValueError(msg)
        cov = fix_cov
    else:
        centered_data = x - mean
        cov = centered_data.T @ centered_data / n_vectors
    return mean, cov


def mvn_marginal(
    dimensions: I64[n_keep],
    mean: F64[dim] | None = None,
    cov: F64[dim, dim] | F64[dim] | float | Covariance[dim] = 1,
    allow_singular: bool = False,
) -> tuple[F64[n_keep], F64[n_keep, n_keep]]:
    """Mean and covariance of the marginal over the kept variables."""
    params = mvn_process_parameters(mean, cov, allow_singular)
    n, mean_f, cov_object = params
    dims = _validate_marginal_input(dimensions, n)

    mean_m = mean_f[dims]
    cov_m = cov_object.covariance[np.ix_(dims, dims)]

    return mean_m, cov_m


# ---------------------------------------------------------- multivariate_t


def mvt_process_parameters(
    loc: F64[dim] | None, shape: F64[dim, dim] | F64[dim] | float | None, df: float | None
) -> tuple[int, F64[dim], F64[dim, dim], float]:
    """Infer the dimensionality from the location or the shape matrix, return full arrays."""
    d: int
    loc_a: np.ndarray[Any, np.dtype[np.float64]]
    shape_a: np.ndarray[Any, np.dtype[np.float64]]
    if loc is None and shape is None:
        loc_a = np.asarray(0, dtype=float)
        shape_a = np.asarray(1, dtype=float)
        d = 1
    elif loc is None:
        shape_a = np.asarray(shape, dtype=float)
        if shape_a.ndim < 2:
            d = 1
        else:
            d = shape_a.shape[0]
        loc_a = np.zeros(d)
    elif shape is None:
        loc_a = np.asarray(loc, dtype=float)
        d = loc_a.size
        shape_a = np.eye(d)
    else:
        shape_a = np.asarray(shape, dtype=float)
        loc_a = np.asarray(loc, dtype=float)
        d = loc_a.size

    if d == 1:
        loc_a = loc_a.reshape(1)
        shape_a = shape_a.reshape(1, 1)

    if loc_a.ndim != 1 or loc_a.shape[0] != d:
        raise ValueError(f"Array 'loc' must be a vector of length {d}.")
    shape2: F64[dim, dim]
    if shape_a.ndim == 0:
        shape2 = shape_a * np.eye(d)
    elif shape_a.ndim == 1:
        shape2 = np.diag(shape_a)
    elif shape_a.ndim == 2 and shape_a.shape != (d, d):
        rows, cols = shape_a.shape
        if rows != cols:
            msg = f"Array 'cov' must be square if it is two dimensional, but cov.shape = {str(shape_a.shape)}."
        else:
            msg = "Dimension mismatch: array 'cov' is of shape %s, but 'loc' is a vector of length %d."
            msg = msg % (str(shape_a.shape), len(loc_a))
        raise ValueError(msg)
    elif shape_a.ndim > 2:
        raise ValueError(f"Array 'cov' must be at most two-dimensional, but cov.ndim = {shape_a.ndim}")
    else:
        shape2 = shape_a

    # Process degrees of freedom.
    if df is None:
        df = 1
    elif df <= 0:
        raise ValueError("'df' must be greater than zero.")
    elif np.isnan(df):
        raise ValueError("'df' is 'nan' but must be greater than zero or 'np.inf'.")

    return d, loc_a, shape2, df


def mvt_logpdf_core(
    x: F64[n_pts, dim],
    loc: F64[dim],
    prec_U: F64[dim, dim],
    log_pdet: float,
    df: float,
    d: int,
    rank: int,
    cov_object: Covariance[dim],
) -> F64[n_pts] | np.float64:
    """Log of the multivariate t probability density function (upstream ``_logpdf``).

    ``prec_U @ prec_U.T`` is the inverse of the shape matrix.
    """
    if df == np.inf:
        return mvn_logpdf_core(x, loc, cov_object)

    dev = x - loc
    maha = np.square(np.dot(dev, prec_U)).sum(axis=-1)

    t = 0.5 * (df + d)
    A = math.lgamma(t)
    B = math.lgamma(0.5 * df)
    C = d / 2.0 * np.log(df * np.pi)
    D = 0.5 * log_pdet
    E = -t * np.log(1 + (1.0 / df) * maha)

    return _squeeze_output(A - B - C - D + E)


def mvt_logpdf(
    x: F64[dim] | F64[n_pts, dim],
    loc: F64[dim] | None = None,
    shape: F64[dim, dim] | F64[dim] | float = 1,
    df: float | None = 1,
) -> F64[n_pts] | np.float64:
    """Log of the multivariate t probability density function."""
    d, loc_f, shape_f, df_f = mvt_process_parameters(loc, shape, df)
    xq = mvn_process_quantiles(x, d)
    shape_info = PSD(shape_f)
    cov_object = CovViaPSD(shape_info)
    return mvt_logpdf_core(
        xq, loc_f, shape_info.U, shape_info.log_pdet, df_f, d, shape_info.rank, cov_object
    )


def mvt_rvs(
    loc: F64[dim] | None,
    shape: F64[dim, dim] | F64[dim] | float,
    df: float | None,
    size: n_draws,
    rng: np.random.RandomState,
) -> F64[n_draws, dim] | F64[n_draws] | F64[dim] | np.float64:
    """Draw random samples from a multivariate t distribution."""
    # For the implementation see: Hofert, "On Sampling from the
    # Multivariate t Distribution", The R Journal 5(2), 2013.
    d, loc_f, shape_f, df_f = mvt_process_parameters(loc, shape, df)

    x: F64[n_draws]
    if np.isinf(df_f):
        x = np.ones(size)
    else:
        x = rng.chisquare(df_f, size=size) / df_f

    z: F64[n_draws, dim] = rng.multivariate_normal(np.zeros(d), shape_f, size=size)
    samples = loc_f + z / np.sqrt(x)[..., None]
    return _squeeze_output(samples)


def mvt_marginal(
    dimensions: I64[n_keep],
    loc: F64[dim] | None = None,
    shape: F64[dim, dim] | F64[dim] | float = 1,
    df: float | None = 1,
) -> tuple[F64[n_keep], F64[n_keep, n_keep], float]:
    """Location, shape matrix and df of the marginal over the kept variables."""
    params = mvt_process_parameters(loc, shape, df)
    n, loc_f, shape_f, df_f = params
    dims = _validate_marginal_input(dimensions, n)

    loc_m = loc_f[dims]
    shape_m = shape_f[np.ix_(dims, dims)]

    return loc_m, shape_m, df_f
