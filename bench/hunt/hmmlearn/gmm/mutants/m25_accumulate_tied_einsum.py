# MUTANT: _accumulate_sufficient_statistics, tied: einsum output 'klm' keeps the mixture axis instead of the state axis
"""GMMHMM emissions, sufficient statistics and M-step from hmmlearn, annotated for numty.

Extracted from hmmlearn 0.3.3 (commit e01a10e):

- src/hmmlearn/_emissions.py ``BaseGMMHMM`` (lines 184-307):
  ``_compute_log_weighted_gaussian_densities``, ``_compute_log_likelihood``,
  ``_initialize_sufficient_statistics``, ``_accumulate_sufficient_statistics``,
  ``_generate_sample_from_state``
- src/hmmlearn/hmm.py ``GMMHMM`` (lines 390-809): the weights and
  covariance part of ``_init``, ``_init_covar_priors``, ``_fix_priors_shape``,
  ``_check``, ``_do_mstep``
- src/hmmlearn/utils.py ``log_normalize`` (lines 32-55), ``fill_covars``
  (lines 58-71)
- src/hmmlearn/stats.py ``log_multivariate_normal_density`` and its helpers
  (lines 5-98), the same text as in the ``gaussian`` area

numpy only: ``scipy.special.logsumexp`` is written out,
``scipy.linalg.cholesky(lower=True)`` is ``np.linalg.cholesky``,
``scipy.linalg.solve_triangular`` is ``np.linalg.solve`` and
``scipy.linalg.eigvalsh`` is ``np.linalg.eigvalsh``.

Sizes: ``n_samples`` observations, ``n_components`` states, ``n_mix``
mixture components per state, ``n_features`` dimensions. ``covars_`` and
``covars_prior`` have one of four shapes, chosen by ``covariance_type``:

- ``"spherical"``: ``(n_components, n_mix)``
- ``"tied"``: ``(n_components, n_features, n_features)``
- ``"diag"``: ``(n_components, n_mix, n_features)``
- ``"full"``: ``(n_components, n_mix, n_features, n_features)``

``covars_weight`` is ``(n_components, n_mix)`` for "spherical" and "full",
``(n_components,)`` for "tied" and ``(n_components, n_mix, n_features)``
for "diag".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, overload

import numpy as np
from typing_extensions import TypeGuard, TypeIs

from numty import F64

n_samples = TypeVar("n_samples", bound=int)
n_components = TypeVar("n_components", bound=int)
n_mix = TypeVar("n_mix", bound=int)
n_features = TypeVar("n_features", bound=int)
n = TypeVar("n", bound=int)
k = TypeVar("k", bound=int)

CovType = Literal["spherical", "diag", "full", "tied"]
COVARIANCE_TYPES = frozenset(("spherical", "diag", "full", "tied"))

# The covariance (and covariance prior) of a GMMHMM with these sizes: one
# member per covariance type.
GmmCovars = (
    F64[n_components, n_mix]
    | F64[n_components, n_features, n_features]
    | F64[n_components, n_mix, n_features]
    | F64[n_components, n_mix, n_features, n_features]
)
# The covariance weight of a GMMHMM.
GmmCovWeight = F64[n_components, n_mix] | F64[n_components] | F64[n_components, n_mix, n_features]
# Covariances of one state, without size names, for the bodies that pick a
# member by ``covariance_type``.
AnyCovars = F64[int] | F64[int, int] | F64[int, int, int]


def _is_1d(a: AnyCovars) -> TypeIs[F64[int]]:
    return a.ndim == 1


def _is_2d(a: AnyCovars) -> TypeIs[F64[int, int]]:
    return a.ndim == 2


def _is_3d(a: AnyCovars) -> TypeIs[F64[int, int, int]]:
    return a.ndim == 3


# ---------------------------------------------------------------------------
# hmmlearn/stats.py
# ---------------------------------------------------------------------------


def _log_multivariate_normal_density_diag(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components, n_features],
) -> F64[n_samples, n_components]:
    """Compute Gaussian log-density at X for a diagonal model."""
    nc, nf = means.shape
    # Avoid 0 log 0 = nan in degenerate covariance case.
    covars = np.maximum(covars, np.finfo(float).tiny)
    with np.errstate(over="ignore"):
        return -0.5 * (
            nf * np.log(2 * np.pi)
            + np.log(covars).sum(axis=-1)
            + ((X[:, None, :] - means) ** 2 / covars).sum(axis=-1)
        )


def _log_multivariate_normal_density_spherical(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components] | F64[n_components, 1] | F64[n_components, n_features],
) -> F64[n_samples, n_components]:
    """Compute Gaussian log-density at X for a spherical model."""
    nc, nf = means.shape
    cv: F64[n_components, n_features] = np.broadcast_to(covars.reshape(nc, -1), (nc, nf))
    return _log_multivariate_normal_density_diag(X, means, cv)


def _log_multivariate_normal_density_tied(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_features, n_features],
) -> F64[n_samples, n_components]:
    """Compute Gaussian log-density at X for a tied model."""
    nc, nf = means.shape
    cv = np.broadcast_to(covars, (nc, nf, nf))
    return _log_multivariate_normal_density_full(X, means, cv)


def _log_multivariate_normal_density_full(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components, n_features, n_features],
    min_covar: float = 1.0e-7,
) -> F64[n_samples, n_components]:
    """Log probability for full covariance matrices."""
    nc, nf = means.shape
    log_prob = np.empty((nc, X.shape[0]))
    for c, (mu, cv) in enumerate(zip(means, covars)):
        try:
            cv_chol = np.linalg.cholesky(cv)
        except np.linalg.LinAlgError:
            # The model is most probably stuck in a component with too
            # few observations, we need to reinitialize this components
            try:
                cv_chol = np.linalg.cholesky(cv + min_covar * np.eye(nf))
            except np.linalg.LinAlgError:
                raise ValueError("'covars' must be symmetric, positive-definite")

        cv_log_det = 2 * np.sum(np.log(np.diagonal(cv_chol)))
        cv_sol = np.linalg.solve(cv_chol, (X - mu).T).T
        log_prob[c] = -0.5 * (nf * np.log(2 * np.pi) + (cv_sol**2).sum(axis=1) + cv_log_det)

    return np.transpose(log_prob)


@overload
def log_multivariate_normal_density(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components] | F64[n_components, 1] | F64[n_components, n_features],
    covariance_type: Literal["spherical"],
) -> F64[n_samples, n_components]: ...
@overload
def log_multivariate_normal_density(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components, n_features],
    covariance_type: Literal["diag"] = "diag",
) -> F64[n_samples, n_components]: ...
@overload
def log_multivariate_normal_density(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_features, n_features],
    covariance_type: Literal["tied"],
) -> F64[n_samples, n_components]: ...
@overload
def log_multivariate_normal_density(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: F64[n_components, n_features, n_features],
    covariance_type: Literal["full"],
) -> F64[n_samples, n_components]: ...
def log_multivariate_normal_density(
    X: F64[n_samples, n_features],
    means: F64[n_components, n_features],
    covars: AnyCovars,
    covariance_type: CovType = "diag",
) -> F64[n_samples, n_components]:
    """Compute the log probability under a multivariate Gaussian distribution.

    ``covars`` is ``(n_components,)`` if "spherical", ``(n_components,
    n_features)`` if "diag", ``(n_components, n_features, n_features)`` if
    "full" and ``(n_features, n_features)`` if "tied".
    """
    if covariance_type == "spherical" and not _is_3d(covars):
        return _log_multivariate_normal_density_spherical(X, means, covars)
    elif covariance_type == "tied" and _is_2d(covars):
        return _log_multivariate_normal_density_tied(X, means, covars)
    elif covariance_type == "diag" and _is_2d(covars):
        return _log_multivariate_normal_density_diag(X, means, covars)
    elif covariance_type == "full" and _is_3d(covars):
        return _log_multivariate_normal_density_full(X, means, covars)
    raise KeyError(covariance_type)


# ---------------------------------------------------------------------------
# hmmlearn/utils.py
# ---------------------------------------------------------------------------


@overload
def fill_covars(
    covars: F64[n_components, n_features, n_features],
    covariance_type: Literal["full"] = "full",
    n_components: int = 1,
    n_features: int = 1,
) -> F64[n_components, n_features, n_features]: ...
@overload
def fill_covars(
    covars: F64[n_components, n_features],
    covariance_type: Literal["diag"],
    n_components: int = 1,
    n_features: int = 1,
) -> F64[n_components, n_features, n_features]: ...
@overload
def fill_covars(
    covars: F64[n_features, n_features],
    covariance_type: Literal["tied"],
    n_components: n_components,
    n_features: int = 1,
) -> F64[n_components, n_features, n_features]: ...
@overload
def fill_covars(
    covars: F64[n_components],
    covariance_type: Literal["spherical"],
    n_components: int,
    n_features: n_features,
) -> F64[n_components, n_features, n_features]: ...
@overload
def fill_covars(
    covars: F64[n_components, n],
    covariance_type: Literal["spherical"],
    n_components: int,
    n_features: n_features,
) -> F64[int, n_features, n_features]: ...
def fill_covars(
    covars: AnyCovars,
    covariance_type: CovType = "full",
    n_components: int = 1,
    n_features: int = 1,
) -> AnyCovars:
    """Expand the stored covariance to one full matrix per row.

    A "spherical" input of shape ``(n_components, n)`` is flattened first
    and gives ``n_components * n`` matrices.
    """
    if covariance_type == "full":
        return covars
    elif covariance_type == "diag" and _is_2d(covars):
        return np.array([np.diag(cv) for cv in covars])
    elif covariance_type == "tied" and _is_2d(covars):
        return np.tile(covars, (n_components, 1, 1))
    elif covariance_type == "spherical":
        # Regardless of what is passed in, we flatten in
        # and then expand it to the correct shape
        flat = np.ravel(covars)
        eye = np.eye(n_features)[np.newaxis, :, :]
        return eye * flat[:, np.newaxis, np.newaxis]
    raise ValueError(covariance_type)


# ---------------------------------------------------------------------------
# hmmlearn/utils.py log_normalize, with scipy.special.logsumexp written out
# ---------------------------------------------------------------------------


def logsumexp_keepdims(a: F64[n, k], axis: int | None = None) -> F64[int, int]:
    """``scipy.special.logsumexp(a, axis, keepdims=True)`` for a real 2-d array."""
    a_max: F64[int, int] = np.amax(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.exp(a - a_max).sum(axis=axis, keepdims=True))
    return out + a_max


def logsumexp_rows(a: F64[n, k]) -> F64[n]:
    """``scipy.special.logsumexp(a, axis=1)``."""
    a_max = np.amax(a, axis=1, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - a_max), axis=1))
    return out + a_max[:, 0]


def log_normalize(a: F64[n, k], axis: int | None = None) -> None:
    """Normalize the input array so that ``sum(exp(a)) == 1``.

    Modifies the input **inplace**.
    """
    if axis is not None and a.shape[axis] == 1:
        # Handle single-state GMMHMM in the degenerate case normalizing a
        # single -inf to zero.
        a[:] = 0
    else:
        with np.errstate(under="ignore"):
            a_lse = logsumexp_keepdims(a, axis)
        a -= a_lse


# ---------------------------------------------------------------------------
# hmmlearn/hmm.py GMMHMM._init, the weights and covariance part
# ---------------------------------------------------------------------------


def init_weights(n_components: n_components, n_mix: n_mix) -> F64[n_components, n_mix]:
    return np.full((n_components, n_mix), 1 / n_mix)


@overload
def init_covars(
    X: F64[n_samples, n_features],
    covariance_type: Literal["spherical"],
    n_components: n_components,
    n_mix: n_mix,
    min_covar: float = 1e-3,
) -> F64[n_components, n_mix]: ...
@overload
def init_covars(
    X: F64[n_samples, n_features],
    covariance_type: Literal["tied"],
    n_components: n_components,
    n_mix: n_mix,
    min_covar: float = 1e-3,
) -> F64[n_components, n_features, n_features]: ...
@overload
def init_covars(
    X: F64[n_samples, n_features],
    covariance_type: Literal["diag"],
    n_components: n_components,
    n_mix: n_mix,
    min_covar: float = 1e-3,
) -> F64[n_components, n_mix, n_features]: ...
@overload
def init_covars(
    X: F64[n_samples, n_features],
    covariance_type: Literal["full"],
    n_components: n_components,
    n_mix: n_mix,
    min_covar: float = 1e-3,
) -> F64[n_components, n_mix, n_features, n_features]: ...
def init_covars(
    X: F64[n_samples, n_features],
    covariance_type: CovType,
    n_components: n_components,
    n_mix: n_mix,
    min_covar: float = 1e-3,
) -> GmmCovars[n_components, n_mix, n_features]:
    nc = n_components
    nm = n_mix
    nf = X.shape[1]
    cv = np.cov(X.T) + min_covar * np.eye(nf)
    if covariance_type == "tied":
        covars_tied = np.zeros((nc, nf, nf))
        covars_tied[:] = cv
        return covars_tied
    elif covariance_type == "full":
        covars_full = np.zeros((nc, nm, nf, nf))
        covars_full[:] = cv
        return covars_full
    elif covariance_type == "diag":
        covars_diag = np.zeros((nc, nm, nf))
        covars_diag[:] = np.diag(cv)
        return covars_diag
    elif covariance_type == "spherical":
        covars_sph = np.zeros((nc, nm))
        covars_sph[:] = cv.mean()
        return covars_sph
    raise ValueError(covariance_type)


# ---------------------------------------------------------------------------
# hmmlearn/_emissions.py BaseGMMHMM and hmmlearn/hmm.py GMMHMM
# ---------------------------------------------------------------------------


def outer_f(x: F64[n_components, n_mix, n_features]) -> F64[n_components, n_mix, n_features, n_features]:
    """Outer product over features (``_do_mstep``'s local helper)."""
    return x[..., :, None] * x[..., None, :]


def outer_f4(
    x: F64[n_samples, n_components, n_mix, n_features],
) -> F64[n_samples, n_components, n_mix, n_features, n_features]:
    """Outer product over features (``_accumulate_sufficient_statistics``'s local helper)."""
    return x[..., :, None] * x[..., None, :]


@dataclass
class GMMStats(Generic[n_components, n_mix, n_features]):
    """The emission part of the sufficient statistics dict.

    ``m_n`` is there when ``'m'`` is in ``params`` and ``c_n`` when ``'c'`` is.
    """

    nobs: int
    post_mix_sum: F64[n_components, n_mix]
    post_sum: F64[n_components]
    m_n: F64[n_components, n_mix, n_features] | None
    c_n: GmmCovars[n_components, n_mix, n_features] | None


class GMMHMM(Generic[n_components, n_mix, n_features]):
    """The emission model of ``hmmlearn.hmm.GMMHMM``.

    The model is built with its parameters set, which is upstream's
    ``init_params=""`` path, and the constructor runs ``_check``.
    """

    covars_prior: GmmCovars[n_components, n_mix, n_features]
    covars_weight: GmmCovWeight[n_components, n_mix, n_features]

    def __init__(
        self,
        weights: F64[n_components, n_mix],
        means: F64[n_components, n_mix, n_features],
        covars: GmmCovars[n_components, n_mix, n_features],
        covariance_type: CovType = "diag",
        min_covar: float = 1e-3,
        weights_prior: F64[n_components, n_mix] | float = 1.0,
        means_prior: F64[n_components, n_mix, n_features] | F64[n_features] | float = 0.0,
        means_weight: F64[n_components, n_mix] | float = 0.0,
        covars_prior: GmmCovars[n_components, n_mix, n_features] | float | None = None,
        covars_weight: GmmCovWeight[n_components, n_mix, n_features] | float | None = None,
        params: str = "stmcw",
    ) -> None:
        self.n_components: int = means.shape[0]
        self.n_mix: int = means.shape[1]
        self.n_features: int = means.shape[2]
        self.covariance_type: CovType = covariance_type
        self.min_covar = min_covar
        self.params = params
        self.weights_ = weights
        self.means_ = means
        self.covars_ = covars
        prior, weight = self._init_covar_priors(covars_prior, covars_weight)
        self._fix_priors_shape(weights_prior, means_prior, means_weight, prior, weight)
        self._check()

    # ``covars_``, ``covars_prior`` and the ``c_n`` statistic are unions;
    # these tell mypy which member a covariance type stores.
    def _is_spherical(
        self, cv: GmmCovars[n_components, n_mix, n_features]
    ) -> TypeGuard[F64[n_components, n_mix]]:
        return self.covariance_type == "spherical"

    def _is_tied(
        self, cv: GmmCovars[n_components, n_mix, n_features]
    ) -> TypeGuard[F64[n_components, n_features, n_features]]:
        return self.covariance_type == "tied"

    def _is_diag(
        self, cv: GmmCovars[n_components, n_mix, n_features]
    ) -> TypeGuard[F64[n_components, n_mix, n_features]]:
        return self.covariance_type == "diag"

    def _is_full(
        self, cv: GmmCovars[n_components, n_mix, n_features]
    ) -> TypeGuard[F64[n_components, n_mix, n_features, n_features]]:
        return self.covariance_type == "full"

    # The same for ``covars_weight``, which has three shapes of three ranks.
    def _is_per_mix(
        self, w: GmmCovWeight[n_components, n_mix, n_features]
    ) -> TypeIs[F64[n_components, n_mix]]:
        return w.ndim == 2

    def _is_per_state(self, w: GmmCovWeight[n_components, n_mix, n_features]) -> TypeIs[F64[n_components]]:
        return w.ndim == 1

    def _is_per_feature(
        self, w: GmmCovWeight[n_components, n_mix, n_features]
    ) -> TypeIs[F64[n_components, n_mix, n_features]]:
        return w.ndim == 3

    def _init_covar_priors(
        self,
        covars_prior: GmmCovars[n_components, n_mix, n_features] | float | None,
        covars_weight: GmmCovWeight[n_components, n_mix, n_features] | float | None,
    ) -> tuple[
        GmmCovars[n_components, n_mix, n_features] | float,
        GmmCovWeight[n_components, n_mix, n_features] | float,
    ]:
        if self.covariance_type == "full":
            if covars_prior is None:
                covars_prior = 0.0
            if covars_weight is None:
                covars_weight = -(1.0 + self.n_features + 1.0)
        elif self.covariance_type == "tied":
            if covars_prior is None:
                covars_prior = 0.0
            if covars_weight is None:
                covars_weight = -(self.n_mix + self.n_features + 1.0)
        elif self.covariance_type == "diag":
            if covars_prior is None:
                covars_prior = -1.5
            if covars_weight is None:
                covars_weight = 0.0
        elif self.covariance_type == "spherical":
            if covars_prior is None:
                covars_prior = -(self.n_mix + 2.0) / 2.0
            if covars_weight is None:
                covars_weight = 0.0
        if covars_prior is None or covars_weight is None:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
        return covars_prior, covars_weight

    def _fix_priors_shape(
        self,
        weights_prior: F64[n_components, n_mix] | float,
        means_prior: F64[n_components, n_mix, n_features] | F64[n_features] | float,
        means_weight: F64[n_components, n_mix] | float,
        covars_prior: GmmCovars[n_components, n_mix, n_features] | float,
        covars_weight: GmmCovWeight[n_components, n_mix, n_features] | float,
    ) -> None:
        nc, nm, nf = self.means_.shape

        # If priors are numbers, this function will make them into a
        # matrix of proper shape
        self.weights_prior: F64[n_components, n_mix] = np.broadcast_to(weights_prior, (nc, nm)).copy()
        self.means_prior: F64[n_components, n_mix, n_features] = np.broadcast_to(means_prior, (nc, nm, nf)).copy()
        self.means_weight: F64[n_components, n_mix] = np.broadcast_to(means_weight, (nc, nm)).copy()

        if self.covariance_type == "full":
            self.covars_prior = np.broadcast_to(covars_prior, (nc, nm, nf, nf)).copy()
            self.covars_weight = np.broadcast_to(covars_weight, (nc, nm)).copy()
        elif self.covariance_type == "tied":
            self.covars_prior = np.broadcast_to(covars_prior, (nc, nf, nf)).copy()
            self.covars_weight = np.broadcast_to(covars_weight, nc).copy()
        elif self.covariance_type == "diag":
            self.covars_prior = np.broadcast_to(covars_prior, (nc, nm, nf)).copy()
            self.covars_weight = np.broadcast_to(covars_weight, (nc, nm, nf)).copy()
        elif self.covariance_type == "spherical":
            self.covars_prior = np.broadcast_to(covars_prior, (nc, nm)).copy()
            self.covars_weight = np.broadcast_to(covars_weight, (nc, nm)).copy()

    def _check(self) -> None:
        nc, nm, nf = self.means_.shape

        # Checking covariance type
        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")

        # Checking mixture weights' shape
        if self.weights_.shape != (nc, nm):
            raise ValueError(
                f"weights_ must have shape (n_components, n_mix), actual shape: {self.weights_.shape}"
            )

        # Checking mixture weights' mathematical correctness
        s = self.weights_.sum(axis=-1)
        if not np.allclose(s, 1):
            raise ValueError(f"weights_ rows must sum to 1 (got row sums of {s})")

        # Checking covariances' shape
        covars_shape = self.covars_.shape
        needed_shapes: dict[str, tuple[int, ...]] = {
            "spherical": (nc, nm),
            "tied": (nc, nf, nf),
            "diag": (nc, nm, nf),
            "full": (nc, nm, nf, nf),
        }
        needed_shape = needed_shapes[self.covariance_type]
        if covars_shape != needed_shape:
            raise ValueError(
                f"{self.covariance_type!r} mixture covars must have shape "
                f"{needed_shape}, actual shape: {covars_shape}"
            )

        # Checking covariances' mathematical correctness
        covars = self.covars_
        if self.covariance_type == "spherical" or self.covariance_type == "diag":
            if np.any(covars < 0):
                raise ValueError(f"{self.covariance_type!r} mixture covars must be non-negative")
        elif self._is_tied(covars):
            for i, covar in enumerate(covars):
                if not np.allclose(covar, covar.T):
                    raise ValueError(f"Covariance of state #{i} is not symmetric")
                min_eigvalsh = np.linalg.eigvalsh(covar).min()
                if min_eigvalsh < 0:
                    raise ValueError(f"Covariance of state #{i} is not positive definite")
        elif self._is_full(covars):
            for i, mix_covars in enumerate(covars):
                for j, covar in enumerate(mix_covars):
                    if not np.allclose(covar, covar.T):
                        raise ValueError(f"Covariance of state #{i}, mixture #{j} is not symmetric")
                    min_eigvalsh = np.linalg.eigvalsh(covar).min()
                    if min_eigvalsh < 0:
                        raise ValueError(f"Covariance of state #{i}, mixture #{j} is not positive definite")

    def _compute_log_weighted_gaussian_densities(
        self, X: F64[n_samples, n_features], i_comp: int
    ) -> F64[n_samples, n_mix]:
        cur_means = self.means_[i_comp]
        covars = self.covars_
        log_cur_weights = np.log(self.weights_[i_comp])

        if self._is_spherical(covars):
            return (
                log_multivariate_normal_density(X, cur_means, covars[i_comp][:, None], "spherical")
                + log_cur_weights
            )
        elif self._is_tied(covars):
            return log_multivariate_normal_density(X, cur_means, covars[i_comp], "tied") + log_cur_weights
        elif self._is_diag(covars):
            return log_multivariate_normal_density(X, cur_means, covars[i_comp], "diag") + log_cur_weights
        elif self._is_full(covars):
            return log_multivariate_normal_density(X, cur_means, covars[i_comp], "full") + log_cur_weights
        raise KeyError(self.covariance_type)

    def _compute_log_likelihood(self, X: F64[n_samples, n_features]) -> F64[n_samples, n_components]:
        nc, nm, nf = self.means_.shape
        logprobs = np.empty((len(X), nc))
        for i in range(nc):
            log_denses = self._compute_log_weighted_gaussian_densities(X, i)
            with np.errstate(under="ignore"):
                logprobs[:, i] = logsumexp_rows(log_denses)
        return logprobs

    def _initialize_sufficient_statistics(self) -> GMMStats[n_components, n_mix, n_features]:
        nc, nm, nf = self.means_.shape
        m_n = None
        c_n = None
        if "m" in self.params:
            lambdas, mus = self.means_weight, self.means_prior
            m_n = lambdas[:, :, None] * mus
        if "c" in self.params:
            c_n = np.zeros_like(self.covars_)
        return GMMStats(
            nobs=0,
            post_mix_sum=np.zeros((nc, nm)),
            post_sum=np.zeros(nc),
            m_n=m_n,
            c_n=c_n,
        )

    def _accumulate_sufficient_statistics(
        self,
        stats: GMMStats[n_components, n_mix, n_features],
        X: F64[n_samples, n_features],
        post_comp: F64[n_samples, n_components],
    ) -> None:
        stats.nobs += 1
        nc, nm, nf = self.means_.shape
        n_samples, _ = X.shape

        # Statistics shapes:
        # post_comp_mix     (n_samples, n_components, n_mix)
        # samples           (n_samples, n_features)
        # centered          (n_samples, n_components, n_mix, n_features)

        post_mix = np.zeros((n_samples, nc, nm))
        for p in range(nc):
            log_denses = self._compute_log_weighted_gaussian_densities(X, p)
            log_normalize(log_denses, axis=-1)
            with np.errstate(under="ignore"):
                post_mix[:, p, :] = np.exp(log_denses)

        with np.errstate(under="ignore"):
            post_comp_mix = post_comp[:, :, None] * post_mix

        stats.post_mix_sum += post_comp_mix.sum(axis=0)
        stats.post_sum += post_comp.sum(axis=0)

        if stats.m_n is not None:  # means stats
            stats.m_n += np.einsum("ijk,il->jkl", post_comp_mix, X)

        if stats.c_n is not None:  # covariance stats
            centered = X[:, None, None, :] - self.means_
            c_n = stats.c_n

            if self._is_full(c_n):
                centered_dots = outer_f4(centered)
                c_n += np.einsum("ijk,ijklm->jklm", post_comp_mix, centered_dots)
            elif self._is_diag(c_n):
                centered2 = np.square(centered, out=centered)  # reuse
                c_n += np.einsum("ijk,ijkl->jkl", post_comp_mix, centered2)
            elif self._is_spherical(c_n):
                # Faster than (x**2).sum(-1).
                centered_norm2 = np.einsum("...i,...i", centered, centered)
                c_n += np.einsum("ijk,ijk->jk", post_comp_mix, centered_norm2)
            elif self._is_tied(c_n):
                centered_dots = outer_f4(centered)
                c_n += np.einsum("ijk,ijklm->klm", post_comp_mix, centered_dots)

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> F64[n_features]:
        nc, nm, nf = self.means_.shape
        cur_weights = self.weights_[state]
        i_gauss = int(random_state.choice(nm, p=cur_weights))
        covars = self.covars_
        if self._is_tied(covars):
            # self.covars_.shape == (n_components, n_features, n_features)
            # shouldn't that be (n_mix, ...)?
            covs = covars
        elif self._is_spherical(covars):
            covs = fill_covars(covars[:, i_gauss], "spherical", nc, nf)
        elif self._is_diag(covars):
            covs = fill_covars(covars[:, i_gauss], "diag", nc, nf)
        elif self._is_full(covars):
            covs = fill_covars(covars[:, i_gauss], "full", nc, nf)
        else:
            raise ValueError(self.covariance_type)
        return random_state.multivariate_normal(self.means_[state, i_gauss], covs[state])

    def _do_mstep(self, stats: GMMStats[n_components, n_mix, n_features]) -> None:
        nc, nm, nf = self.means_.shape

        # Maximizing weights
        if "w" in self.params:
            alphas_minus_one = self.weights_prior - 1
            w_n = stats.post_mix_sum + alphas_minus_one
            w_d = (stats.post_sum + alphas_minus_one.sum(axis=1))[:, None]
            self.weights_ = w_n / w_d

        # Maximizing means
        if stats.m_n is not None:
            m_n = stats.m_n
            m_d = stats.post_mix_sum + self.means_weight
            # If a componenent has zero weight, then replace nan (0/0?) means
            # by 0 (0/1).  The actual value is irrelevant as the component will
            # be unused.  This needs to be done before maximizing covariances
            # as nans would otherwise propagate to other components if
            # covariances are tied.
            m_d[(self.weights_ == 0) & (m_n == 0).all(axis=-1)] = 1
            self.means_ = m_n / m_d[:, :, None]

        # Maximizing covariances
        if stats.c_n is not None:
            lambdas, mus = self.means_weight, self.means_prior
            centered_means = self.means_ - mus
            stats_c_n = stats.c_n
            covars_prior = self.covars_prior
            covars_weight = self.covars_weight

            if self._is_full(covars_prior) and self._is_full(stats_c_n) and self._is_per_mix(covars_weight):
                centered_means_dots = outer_f(centered_means)

                psis_t = np.transpose(covars_prior, axes=(0, 1, 3, 2))
                nus = covars_weight

                c_n = psis_t + lambdas[:, :, None, None] * centered_means_dots
                c_n += stats_c_n
                c_d = (stats.post_mix_sum + 1 + nus + nf + 1)[:, :, None, None]
                self.covars_ = c_n / c_d

            elif self._is_diag(covars_prior) and self._is_diag(stats_c_n) and self._is_per_feature(covars_weight):
                alphas = covars_prior
                betas = covars_weight
                centered_means2 = centered_means**2

                c_n_diag = lambdas[:, :, None] * centered_means2 + 2 * betas
                c_n_diag += stats_c_n
                c_d_diag = stats.post_mix_sum[:, :, None] + 1 + 2 * (alphas + 1)
                self.covars_ = c_n_diag / c_d_diag

            elif (
                self._is_spherical(covars_prior)
                and self._is_spherical(stats_c_n)
                and self._is_per_mix(covars_weight)
            ):
                centered_means_norm2 = np.einsum(  # Faster than (x**2).sum(-1)
                    "...i,...i", centered_means, centered_means
                )

                alphas_sph = covars_prior
                betas_sph = covars_weight

                c_n_sph = lambdas * centered_means_norm2 + 2 * betas_sph
                c_n_sph += stats_c_n
                c_d_sph = nf * (stats.post_mix_sum + 1) + 2 * (alphas_sph + 1)
                self.covars_ = c_n_sph / c_d_sph

            elif self._is_tied(covars_prior) and self._is_tied(stats_c_n) and self._is_per_state(covars_weight):
                centered_means_dots = outer_f(centered_means)

                psis_tied = np.transpose(covars_prior, axes=(0, 2, 1))
                nus_tied = covars_weight

                c_n_tied = np.einsum("ij,ijkl->ikl", lambdas, centered_means_dots) + psis_tied
                c_n_tied += stats_c_n
                c_d_tied = (stats.post_sum + nm + nus_tied + nf + 1)[:, None, None]
                self.covars_ = c_n_tied / c_d_tied
