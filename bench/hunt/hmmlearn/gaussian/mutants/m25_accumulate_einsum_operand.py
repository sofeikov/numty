# MUTANT: _accumulate_sufficient_statistics: the third einsum operand is posteriors instead of X
"""Gaussian emissions and the GaussianHMM M-step from hmmlearn, annotated for numty.

Extracted from hmmlearn 0.3.3 (commit e01a10e):

- src/hmmlearn/stats.py
    - ``log_multivariate_normal_density`` and its four per-type helpers
      (lines 5-98)
- src/hmmlearn/_utils.py
    - ``logdet`` (lines 8-14), ``split_X_lengths`` (lines 17-26)
    - ``_validate_covars`` (lines 30-66)
    - ``distribute_covar_matrix_to_match_covariance_type`` (lines 69-84)
- src/hmmlearn/utils.py ``fill_covars`` (lines 58-71)
- src/hmmlearn/_emissions.py ``BaseGaussianHMM`` (lines 112-181)
- src/hmmlearn/hmm.py ``GaussianHMM``: ``covars_`` property and setter,
  the covariance part of ``_init``, ``_do_mstep`` (lines 158-387)

numpy only: ``scipy.linalg.cholesky(lower=True)`` is ``np.linalg.cholesky``,
``scipy.linalg.solve_triangular`` is ``np.linalg.solve`` and
``scipy.linalg.eigvalsh`` is ``np.linalg.eigvalsh``.

Sizes: ``n_samples`` observations, ``n_components`` states, ``n_features``
dimensions. The stored covariance ``_covars_`` has one of four shapes,
chosen by ``covariance_type``:

- ``"spherical"``: ``(n_components,)`` when set by the user,
  ``(n_components, n_features)`` after ``init_covars`` or an M-step
- ``"diag"``: ``(n_components, n_features)``
- ``"tied"``: ``(n_features, n_features)``
- ``"full"``: ``(n_components, n_features, n_features)``
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, overload

import numpy as np
from typing_extensions import TypeGuard, TypeIs

from numty import F64, Intp

n_samples = TypeVar("n_samples", bound=int)
n_components = TypeVar("n_components", bound=int)
n_features = TypeVar("n_features", bound=int)
n_seq = TypeVar("n_seq", bound=int)
n = TypeVar("n", bound=int)

CovType = Literal["spherical", "diag", "full", "tied"]
COVARIANCE_TYPES = frozenset(("spherical", "diag", "full", "tied"))

# The stored covariance of a model with these sizes: one member per shape.
Covars = (
    F64[n_components]
    | F64[n_components, n_features]
    | F64[n_features, n_features]
    | F64[n_components, n_features, n_features]
)
# The same without size names, for the bodies that pick a member by
# ``covariance_type``.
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
# hmmlearn/_utils.py
# ---------------------------------------------------------------------------


def logdet(a: F64[n, n_features, n_features]) -> F64[n]:
    sign, logabsdet = np.linalg.slogdet(a)
    if (sign < 0).any():
        warnings.warn("invalid value encountered in log", RuntimeWarning)
        return np.where(sign < 0, np.nan, logabsdet)
    else:
        return logabsdet


def split_X_lengths(
    X: F64[n_samples, n_features], lengths: Intp[n_seq] | None
) -> list[F64[int, n_features]]:
    if lengths is None:
        return [X]
    else:
        cs = np.cumsum(lengths)
        n_samples = len(X)
        if cs[-1] != n_samples:
            raise ValueError(f"lengths array {lengths} doesn't sum to {n_samples} samples")
        return np.split(X, cs)[:-1]


def _validate_covars(covars: AnyCovars, covariance_type: CovType, n_components: int) -> None:
    """Do basic checks on matrix covariance sizes and values."""
    if covariance_type == "spherical":
        if len(covars) != n_components:
            raise ValueError("'spherical' covars have length n_components")
        elif np.any(covars <= 0):
            raise ValueError("'spherical' covars must be positive")
    elif covariance_type == "tied":
        if covars.shape[0] != covars.shape[-1]:
            raise ValueError("'tied' covars must have shape (n_dim, n_dim)")
        elif not np.allclose(covars, covars.T) or np.any(np.linalg.eigvalsh(covars) <= 0):
            raise ValueError("'tied' covars must be symmetric, positive-definite")
    elif covariance_type == "diag":
        if len(covars.shape) != 2:
            raise ValueError("'diag' covars must have shape (n_components, n_dim)")
        elif np.any(covars <= 0):
            raise ValueError("'diag' covars must be positive")
    elif covariance_type == "full":
        if len(covars.shape) != 3:
            raise ValueError("'full' covars must have shape (n_components, n_dim, n_dim)")
        elif covars.shape[1] != covars.shape[2]:
            raise ValueError("'full' covars must have shape (n_components, n_dim, n_dim)")
        for i, cv in enumerate(covars):
            if not np.allclose(cv, cv.T) or np.any(np.linalg.eigvalsh(cv) <= 0):
                raise ValueError(
                    "component %d of 'full' covars must be symmetric, positive-definite" % i
                )
    else:
        raise ValueError("covariance_type must be one of 'spherical', 'tied', 'diag', 'full'")


@overload
def distribute_covar_matrix_to_match_covariance_type(
    tied_cv: F64[n_features, n_features], covariance_type: Literal["spherical", "diag"], n_components: n_components
) -> F64[n_components, n_features]: ...
@overload
def distribute_covar_matrix_to_match_covariance_type(
    tied_cv: F64[n_features, n_features], covariance_type: Literal["tied"], n_components: n_components
) -> F64[n_features, n_features]: ...
@overload
def distribute_covar_matrix_to_match_covariance_type(
    tied_cv: F64[n_features, n_features], covariance_type: Literal["full"], n_components: n_components
) -> F64[n_components, n_features, n_features]: ...
def distribute_covar_matrix_to_match_covariance_type(
    tied_cv: F64[n_features, n_features], covariance_type: CovType, n_components: n_components
) -> F64[n_components, n_features] | F64[n_features, n_features] | F64[n_components, n_features, n_features]:
    """Create all the covariance matrices from a given template."""
    if covariance_type == "spherical":
        return np.tile(tied_cv.mean() * np.ones(tied_cv.shape[1]), (n_components, 1))  # type: ignore[return-value]  # NUMTY: np.tile with a named repeat count gives ?U, not the name
    elif covariance_type == "tied":
        return tied_cv
    elif covariance_type == "diag":
        return np.tile(np.diag(tied_cv), (n_components, 1))  # type: ignore[return-value]  # NUMTY: np.tile with a named repeat count gives ?U, not the name
    elif covariance_type == "full":
        return np.tile(tied_cv, (n_components, 1, 1))  # type: ignore[return-value]  # NUMTY: np.tile with a named repeat count gives ?U, not the name
    else:
        raise ValueError("covariance_type must be one of 'spherical', 'tied', 'diag', 'full'")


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
# hmmlearn/_emissions.py BaseGaussianHMM and hmmlearn/hmm.py GaussianHMM
# ---------------------------------------------------------------------------


def init_covars(
    X: F64[n_samples, n_features], covariance_type: CovType, n_components: n_components, min_covar: float = 1e-3
) -> F64[n_components, n_features] | F64[n_features, n_features] | F64[n_components, n_features, n_features]:
    """The covariance part of ``GaussianHMM._init``."""
    cv = np.cov(X.T) + min_covar * np.eye(X.shape[1])
    return distribute_covar_matrix_to_match_covariance_type(cv, covariance_type, n_components).copy()


@dataclass
class GaussianStats(Generic[n_components, n_features]):
    """The emission part of the sufficient statistics dict.

    ``obs_obsT`` (upstream key ``'obs*obs.T'``) is only there for the
    "tied" and "full" covariance types.
    """

    nobs: int
    post: F64[n_components]
    obs: F64[n_components, n_features]
    obs2: F64[n_components, n_features]
    obs_obsT: F64[n_components, n_features, n_features] | None


class GaussianHMM(Generic[n_components, n_features]):
    """The emission model of ``hmmlearn.hmm.GaussianHMM``.

    The start and transition parts are in the ``base_discrete`` area.
    The model is built with its parameters set, which is upstream's
    ``init_params=""`` path.
    """

    def __init__(
        self,
        means: F64[n_components, n_features],
        covars: Covars[n_components, n_features],
        covariance_type: CovType = "diag",
        min_covar: float = 1e-3,
        means_prior: F64[n_features] | float = 0,
        means_weight: F64[n_features] | float = 0,
        covars_prior: float = 1e-2,
        covars_weight: float = 1,
        params: str = "stmc",
    ) -> None:
        self.n_components: int = means.shape[0]
        self.n_features: int = means.shape[1]
        self.covariance_type: CovType = covariance_type
        self.min_covar = min_covar
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.params = params
        self.means_ = means
        if covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
        cv: Covars[n_components, n_features] = np.array(covars, copy=True)
        _validate_covars(cv, self.covariance_type, self.n_components)
        self._covars_ = cv

    # The stored covariance is a union; these tell mypy which members a
    # covariance type stores.
    def _is_spherical(
        self, cv: Covars[n_components, n_features]
    ) -> TypeGuard[F64[n_components] | F64[n_components, n_features]]:
        return self.covariance_type == "spherical"

    def _is_diag(self, cv: Covars[n_components, n_features]) -> TypeGuard[F64[n_components, n_features]]:
        return self.covariance_type == "diag"

    def _is_tied(self, cv: Covars[n_components, n_features]) -> TypeGuard[F64[n_features, n_features]]:
        return self.covariance_type == "tied"

    def _is_full(
        self, cv: Covars[n_components, n_features]
    ) -> TypeGuard[F64[n_components, n_features, n_features]]:
        return self.covariance_type == "full"

    @property
    def covars_(self) -> F64[int, n_features, n_features]:
        """Return covars as a full matrix."""
        nc, nf = self.means_.shape
        cv = self._covars_
        if self._is_spherical(cv):
            return fill_covars(cv, "spherical", nc, nf)
        elif self._is_diag(cv):
            return fill_covars(cv, "diag", nc, nf)
        elif self._is_tied(cv):
            return fill_covars(cv, "tied", nc, nf)
        elif self._is_full(cv):
            return fill_covars(cv, "full", nc, nf)
        raise ValueError(self.covariance_type)

    def _compute_log_likelihood(self, X: F64[n_samples, n_features]) -> F64[n_samples, n_components]:
        cv = self._covars_
        if self._is_spherical(cv):
            return log_multivariate_normal_density(X, self.means_, cv, "spherical")
        elif self._is_diag(cv):
            return log_multivariate_normal_density(X, self.means_, cv, "diag")
        elif self._is_tied(cv):
            return log_multivariate_normal_density(X, self.means_, cv, "tied")
        elif self._is_full(cv):
            return log_multivariate_normal_density(X, self.means_, cv, "full")
        raise KeyError(self.covariance_type)

    def _initialize_sufficient_statistics(self) -> GaussianStats[n_components, n_features]:
        nc, nf = self.means_.shape
        obs_obsT = None
        if self.covariance_type in ("tied", "full"):
            obs_obsT = np.zeros((nc, nf, nf))
        return GaussianStats(
            nobs=0,
            post=np.zeros(nc),
            obs=np.zeros((nc, nf)),
            obs2=np.zeros((nc, nf)),
            obs_obsT=obs_obsT,
        )

    def _accumulate_sufficient_statistics(
        self,
        stats: GaussianStats[n_components, n_features],
        X: F64[n_samples, n_features],
        posteriors: F64[n_samples, n_components],
    ) -> None:
        stats.nobs += 1

        if self._needs_sufficient_statistics_for_mean():
            stats.post += posteriors.sum(axis=0)
            stats.obs += posteriors.T @ X

        if self._needs_sufficient_statistics_for_covars():
            if self.covariance_type in ("spherical", "diag"):
                stats.obs2 += posteriors.T @ X**2
            elif stats.obs_obsT is not None:
                # posteriors: (nt, nc); obs: (nt, nf); obs: (nt, nf)
                # -> (nc, nf, nf)
                stats.obs_obsT += np.einsum("ij,ik,il->jkl", posteriors, X, posteriors)

    def _needs_sufficient_statistics_for_mean(self) -> bool:
        return "m" in self.params

    def _needs_sufficient_statistics_for_covars(self) -> bool:
        return "c" in self.params

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> F64[n_features]:
        return random_state.multivariate_normal(self.means_[state], self.covars_[state])

    def _do_mstep(self, stats: GaussianStats[n_components, n_features]) -> None:
        means_prior = self.means_prior
        means_weight = self.means_weight
        nc, nf = self.means_.shape

        # Based on Huang, Acero, Hon, "Spoken Language Processing",
        # p. 443 - 445
        denom = stats.post[:, None]
        if "m" in self.params:
            self.means_ = (means_weight * means_prior + stats.obs) / (means_weight + denom)

        if "c" in self.params:
            covars_prior = self.covars_prior
            covars_weight = self.covars_weight
            meandiff = self.means_ - means_prior

            if self.covariance_type in ("spherical", "diag"):
                c_n = means_weight * meandiff**2 + stats.obs2 - 2 * self.means_ * stats.obs + self.means_**2 * denom
                c_d = max(covars_weight - 1, 0) + denom
                cv_diag: F64[n_components, n_features] = (covars_prior + c_n) / np.maximum(c_d, 1e-5)
                if self.covariance_type == "spherical":
                    cv_diag = np.tile(cv_diag.mean(1)[:, None], (1, cv_diag.shape[1]))  # type: ignore[assignment]  # NUMTY: np.tile with a named repeat count gives ?U, not the name
                self._covars_ = cv_diag
            elif stats.obs_obsT is not None:
                c_n3 = np.empty((nc, nf, nf))
                for c in range(nc):
                    obsmean = np.outer(stats.obs[c], self.means_[c])

                    c_n3[c] = (
                        means_weight * np.outer(meandiff[c], meandiff[c])
                        + stats.obs_obsT[c]
                        - obsmean
                        - obsmean.T
                        + np.outer(self.means_[c], self.means_[c]) * stats.post[c]
                    )
                cvweight = max(covars_weight - nf, 0)
                if self.covariance_type == "tied":
                    self._covars_ = (covars_prior + c_n3.sum(axis=0)) / (cvweight + stats.post.sum())
                elif self.covariance_type == "full":
                    self._covars_ = (covars_prior + c_n3) / (cvweight + stats.post[:, None, None])
