# MUTANT: _dirichlet_check_input: np.tile(alphalt1, n) instead of np.repeat(..., axis=-1) before the reshape (same shape, wrong layout)
"""scipy.stats multinomial, dirichlet_multinomial and dirichlet, annotated for the numty bug hunt.

Upstream: scipy v1.18.1 (commit e4e854eaa8f18d807cd3496028e257e36caa93cc)

- scipy/stats/_multivariate.py: _squeeze_output (60-68),
  _dirichlet_check_parameters (2190-2197), _dirichlet_check_input
  (2200-2241), _lnB (2244-2262), dirichlet_gen (_logpdf 2380-2397, logpdf
  2399-2418, mean 2441-2457, var 2459-2477, cov 2479-2497, entropy
  2499-2522, rvs 2524-2544), multinomial_gen (_process_parameters
  4004-4023, _process_quantiles 4025-4046, _checkresult 4048-4057, _logpmf
  4059-4060, logpmf 4062-4092, mean 4114-4128, cov 4130-4151, entropy
  4153-4191, rvs 4193-4218), _dirichlet_multinomial_check_parameters
  (6741-6771), dirichlet_multinomial_gen (logpmf 6889-6912, mean 6933-6948,
  var 6950-6966, cov 6968-6990).
- scipy.special gammaln / loggamma (real positive arguments), xlogy, entr
  and psi, and scipy.stats.binom.pmf, are written out below with numpy and
  math.lgamma.

The methods of the ``*_gen`` classes are module functions (``mnom_*``,
``dm_*``, ``dir_*``). The typed API takes arrays: the event size ``k`` is
the LAST axis of ``p``, ``alpha`` and ``x`` for multinomial and
dirichlet_multinomial, after any leading batch axes (``*batch``, shared by
``n``, ``p`` and ``x``). For dirichlet the event size is the FIRST axis of
``x`` and the points are on the last: ``(k, n_pts)``, and ``x`` may leave
out the last component (``(k-1, n_pts)``). Sizes: ``k``, ``n_pts``,
``n_draws``, ``n_arg`` (an elementwise helper's argument).
"""

from __future__ import annotations

import math
from typing import TypeVar, TypeVarTuple, overload

import numpy as np

from numty import F64, I64, Bool

k = TypeVar("k", bound=int)
n_pts = TypeVar("n_pts", bound=int)
n_draws = TypeVar("n_draws", bound=int)
batch = TypeVarTuple("batch")
shape = TypeVarTuple("shape")



def _lgamma_scalar(v: float) -> float:
    """math.lgamma, with ``inf`` at the poles as scipy.special.gammaln gives."""
    try:
        return math.lgamma(v)
    except ValueError:
        return math.inf


_lgamma = np.vectorize(_lgamma_scalar, otypes=[float])


# ---------------------------------------------------------------- helpers


def _squeeze_output(out: F64[*shape]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Remove single-dimensional entries and convert a 0-d result to a scalar.

    The rank of the result depends on which sizes are 1, so it has no
    static spelling.
    """
    sq = out.squeeze()
    if sq.ndim == 0:
        return sq[()]
    return sq


def _gammaln(x: F64[*shape] | I64[*shape]) -> F64[*shape]:
    """scipy.special.gammaln / loggamma for real positive arguments."""
    return _lgamma(x)


def _xlogy(x: F64[*shape] | I64[*shape], y: F64[*shape]) -> F64[*shape]:
    """scipy.special.xlogy: ``x * log(y)``, and 0 where ``x == 0``."""
    safe = np.where(x == 0, 1.0, y)
    return np.where(x == 0, 0.0, x * np.log(safe))


def _entr(x: F64[*shape]) -> F64[*shape]:
    """scipy.special.entr: ``-x * log(x)``, 0 at 0, ``-inf`` below."""
    safe = np.where(x > 0, x, 1.0)
    return np.where(x > 0, -x * np.log(safe), np.where(x == 0, 0.0, -np.inf))


def _psi(x: F64[*shape]) -> F64[*shape]:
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


def _binom_pmf(x: I64[*shape], n: I64[*shape], p: F64[*shape]) -> F64[*shape]:
    """scipy.stats.binom.pmf for arrays already broadcast to one shape; 0 outside ``0 <= x <= n``."""
    inside = (x >= 0) & (x <= n)
    xs = np.where(inside, x, 0)
    logc = _lgamma(n + 1) - _lgamma(xs + 1) - _lgamma(n - xs + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(xs == 0, 0.0, xs * np.log(p)) + np.where(n - xs == 0, 0.0, (n - xs) * np.log1p(-p))
    return np.where(inside, np.exp(logc + logp), 0.0)


# --------------------------------------------------------------- dirichlet


def _dirichlet_check_parameters(alpha: F64[k]) -> F64[k]:
    alpha = np.asarray(alpha)

    if np.min(alpha) <= 0:
        raise ValueError("All parameters must be greater than 0")
    elif alpha.ndim != 1:
        raise ValueError(f"Parameter vector 'a' must be one dimensional, but a.shape = {alpha.shape}.")
    return alpha


def _dirichlet_check_input(
    alpha: F64[k], x: F64[k] | F64["k-1"] | F64[k, n_pts] | F64["k-1", n_pts]
) -> F64[k] | F64[k, n_pts]:
    """Validate the points, and append the last component where it was left out."""
    x = np.asarray(x)

    if x.shape[0] + 1 != alpha.shape[0] and x.shape[0] != alpha.shape[0]:
        raise ValueError(
            "Vector 'x' must have either the same number "
            "of entries as, or one entry fewer than, "
            f"parameter vector 'a', but alpha.shape = {alpha.shape} "
            f"and x.shape = {x.shape}."
        )

    xf: F64[k] | F64[k, n_pts]
    if x.shape[0] != alpha.shape[0]:
        xk = np.array([1 - np.sum(x, 0)])
        if xk.ndim == 1:
            xf = np.append(x, xk)
        elif xk.ndim == 2:
            xf = np.vstack((x, xk))
        else:
            raise ValueError(
                "The input must be one dimensional or a two dimensional matrix containing the entries."
            )
    else:
        xf = x  # type: ignore[assignment]  # NUMTY: the test x.shape[0] != alpha.shape[0] does not drop the k-1 members of the union

    if np.min(xf) < 0:
        raise ValueError("Each entry in 'x' must be greater than or equal to zero.")

    if np.max(xf) > 1:
        raise ValueError("Each entry in 'x' must be smaller or equal one.")

    # Check x_i > 0 or alpha_i > 1
    xeq0 = xf == 0
    alphalt1 = alpha < 1
    if xf.shape != alpha.shape:
        alphalt1 = np.tile(alphalt1, xf.shape[-1]).reshape(xf.shape)
    chk = np.logical_and(xeq0, alphalt1)  # type: ignore[numty-names]  # NUMTY: the 1-D member of xeq0 is paired with the 2-D alphalt1 that only the 2-D branch builds

    if np.sum(chk):
        raise ValueError("Each entry in 'x' must be greater than zero if its alpha is less than one.")

    if (np.abs(np.sum(xf, 0) - 1.0) > 10e-10).any():
        raise ValueError(
            f"The input vector 'x' must lie within the normal simplex. but np.sum(x, 0) = {np.sum(xf, 0)}."
        )

    return xf


def _lnB(alpha: F64[k]) -> float:
    """Log of the Dirichlet normalization constant."""
    return float(np.sum(_gammaln(alpha)) - math.lgamma(float(np.sum(alpha))))


@overload
def dir_logpdf_core(x: F64[k], alpha: F64[k]) -> np.float64: ...
@overload
def dir_logpdf_core(x: F64[k, n_pts], alpha: F64[k]) -> F64[n_pts]: ...
def dir_logpdf_core(x: F64[k] | F64[k, n_pts], alpha: F64[k]) -> np.float64 | F64[n_pts]:
    """Log of the Dirichlet probability density function (upstream ``_logpdf``)."""
    lnB = _lnB(alpha)
    return -lnB + np.sum((_xlogy(alpha - 1, x.T)).T, 0)


def dir_logpdf(
    x: F64[k] | F64["k-1"] | F64[k, n_pts] | F64["k-1", n_pts], alpha: F64[k]
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Log of the Dirichlet probability density function, one value per point."""
    alpha = _dirichlet_check_parameters(alpha)
    xf: F64[k] | F64[k, n_pts] = _dirichlet_check_input(alpha, x)  # type: ignore[arg-type]  # NUMTY: a union parameter with F64[k] and F64[k-1] members is solved to Never for the k-1 members, so the same union is refused as an argument

    out = dir_logpdf_core(xf, alpha)
    return _squeeze_output(np.asarray(out))


def dir_mean(alpha: F64[k]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Mean of the Dirichlet distribution."""
    alpha = _dirichlet_check_parameters(alpha)

    out = alpha / (np.sum(alpha))
    return _squeeze_output(out)


def dir_var(alpha: F64[k]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Variance of each component of the Dirichlet distribution."""
    alpha = _dirichlet_check_parameters(alpha)

    alpha0 = np.sum(alpha)
    out = (alpha * (alpha0 - alpha)) / ((alpha0 * alpha0) * (alpha0 + 1))
    return _squeeze_output(out)


def dir_cov(alpha: F64[k]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]] | np.float64:
    """Covariance matrix of the Dirichlet distribution, ``(k, k)``."""
    alpha = _dirichlet_check_parameters(alpha)
    alpha0 = np.sum(alpha)
    a = alpha / alpha0

    cov: F64[k, k] = (np.diag(a) - np.outer(a, a)) / (alpha0 + 1)
    return _squeeze_output(cov)


def dir_entropy(alpha: F64[k]) -> float:
    """Differential entropy of the Dirichlet distribution."""
    alpha = _dirichlet_check_parameters(alpha)

    alpha0 = np.sum(alpha)
    lnB = _lnB(alpha)
    K = alpha.shape[0]

    out = lnB + (alpha0 - K) * _psi(np.asarray(alpha0)) - np.sum((alpha - 1) * _psi(alpha))
    return float(out)


def dir_rvs(alpha: F64[k], size: n_draws, random_state: np.random.RandomState) -> F64[n_draws, k]:
    """Draw random samples from a Dirichlet distribution."""
    alpha = _dirichlet_check_parameters(alpha)
    return random_state.dirichlet(alpha, size=size)


# ------------------------------------------------------------- multinomial


def mnom_process_parameters(
    n: I64[*batch], p: F64[*batch, k]
) -> tuple[I64[*batch], F64[*batch, k], Bool[*batch]]:
    """Copies of n and p, and a mask of the batch entries with invalid parameters."""
    eps = np.finfo(np.result_type(np.asarray(p), np.float32)).eps * 10
    p = np.array(p, dtype=np.float64, copy=True)

    # true for bad p
    pcond = np.abs(1 - p.sum(axis=-1)) > eps
    pcond |= np.any(p < 0, axis=-1)
    pcond |= np.any(p > 1, axis=-1)

    n = np.array(n, dtype=int, copy=True)

    # true for bad n
    ncond = n < 0

    return n, p, ncond | pcond


def mnom_process_quantiles(
    x: I64[*batch, k], n: I64[*batch], p: F64[*batch, k]
) -> tuple[I64[*batch, k], Bool[*batch]]:
    """The quantiles as integers, and a mask of the batch entries with invalid quantiles."""
    xx = np.asarray(x, dtype=int)

    if xx.ndim == 0:
        raise ValueError("x must be an array.")

    if xx.size != 0 and not xx.shape[-1] == p.shape[-1]:
        raise ValueError(
            f"Size of each quantile should be size of p: received {xx.shape[-1]}, but expected {p.shape[-1]}."
        )

    # true for x out of the domain
    cond = np.any(xx != x, axis=-1)
    cond |= np.any(xx < 0, axis=-1)
    cond = cond | (np.sum(xx, axis=-1) != n)

    return xx, cond


def _checkresult(
    result: F64[*batch], cond: Bool[*batch], bad_value: float
) -> F64[*batch] | float:
    """Write ``bad_value`` where ``cond`` holds (a 0-d result becomes the scalar itself)."""
    result = np.asarray(result)

    if cond.ndim != 0:
        result[cond] = bad_value
    elif cond:
        if result.ndim == 0:
            return bad_value
        result[...] = bad_value
    return result


def mnom_logpmf_core(x: I64[*batch, k], n: I64[*batch], p: F64[*batch, k]) -> F64[*batch]:
    return _gammaln(n + 1) + np.sum(_xlogy(x, p) - _gammaln(x + 1), axis=-1)


def mnom_logpmf(x: I64[*batch, k], n: I64[*batch], p: F64[*batch, k]) -> F64[*batch] | float:
    """Log of the multinomial probability mass function, one value per batch entry."""
    n, p, npcond = mnom_process_parameters(n, p)
    x, xcond = mnom_process_quantiles(x, n, p)

    result = mnom_logpmf_core(x, n, p)

    # replace values for which x was out of the domain; broadcast
    # xcond to the right shape
    xcond_ = xcond | np.zeros(npcond.shape, dtype=np.bool_)
    result1 = _checkresult(result, xcond_, -np.inf)

    # replace values bad for n or p; broadcast npcond to the right shape
    npcond_ = npcond | np.zeros(xcond.shape, dtype=np.bool_)
    return _checkresult(np.asarray(result1), npcond_, np.nan)


def mnom_mean(n: I64[*batch], p: F64[*batch, k]) -> F64[*batch, k]:
    """Mean of the multinomial distribution."""
    n, p, npcond = mnom_process_parameters(n, p)
    result = n[..., np.newaxis] * p
    result[npcond] = np.nan
    return result


def mnom_cov(n: I64[*batch], p: F64[*batch, k]) -> F64[*batch, k, k]:
    """Covariance matrix of the multinomial distribution."""
    n, p, npcond = mnom_process_parameters(n, p)

    nn = n[..., np.newaxis, np.newaxis]
    result: F64[*batch, k, k] = nn * np.einsum("...j,...k->...jk", -p, p)

    # change the diagonal
    for i in range(p.shape[-1]):
        result[..., i, i] += n * p[..., i]

    result[npcond] = np.nan
    return result


def mnom_entropy(n: I64[*batch], p: F64[*batch, k]) -> F64[*batch] | float:
    """Shannon entropy of the multinomial distribution."""
    n, p, npcond = mnom_process_parameters(n, p)

    x = np.r_[1 : np.max(n) + 1]

    term1 = n * np.sum(_entr(p), axis=-1)
    term1 -= _gammaln(n + 1)

    n1 = n[..., np.newaxis]
    new_axes_needed = max(p.ndim, n1.ndim) - x.ndim + 1
    new_shape = x.shape + (1,) * new_axes_needed
    x = x.reshape(new_shape)

    xb, nb, pb = np.broadcast_arrays(x, n1, p)
    term2 = np.sum(_binom_pmf(xb, nb, pb) * _gammaln(xb + 1), axis=(-1, -1 - new_axes_needed))

    return _checkresult(term1 + term2, npcond, np.nan)


def mnom_rvs(n: int, p: F64[k], size: n_draws, random_state: np.random.RandomState) -> I64[n_draws, k]:
    """Draw random samples from a multinomial distribution."""
    n_a, p_a, npcond = mnom_process_parameters(np.asarray(n), p)
    if np.any(npcond):
        message = "`multinomial.rvs` requires `n > 0`, `(p > 0).all()`, and`p.sum() == 1`."
        raise ValueError(message)
    return random_state.multinomial(n_a, p_a, size)


# --------------------------------------------------- dirichlet_multinomial


@overload
def _dm_check_parameters(
    alpha: F64[*batch, k], n: I64[*batch], x: None = None
) -> tuple[F64[*batch, k], F64[*batch], F64[*batch], None]: ...
@overload
def _dm_check_parameters(
    alpha: F64[*batch, k], n: I64[*batch], x: I64[*batch, k]
) -> tuple[F64[*batch, k], F64[*batch], F64[*batch], F64[*batch, k]]: ...
def _dm_check_parameters(
    alpha: F64[*batch, k], n: I64[*batch], x: I64[*batch, k] | None = None
) -> tuple[F64[*batch, k], F64[*batch], F64[*batch], F64[*batch, k] | None]:
    """Validated ``alpha``, its sum over the event axis, ``n`` and ``x`` (floored, as floats).

    Upstream returns three or four values; the typed tuple always has
    four, with ``None`` for a missing ``x``.
    """
    alpha = np.asarray(alpha)
    n = np.asarray(n)

    xf: F64[*batch, k] | None = None
    if x is not None:
        # Ensure that `x` and `alpha` are arrays. If the shapes are
        # incompatible, NumPy will raise an appropriate error.
        try:
            x_b, alpha = np.broadcast_arrays(x, alpha)
        except ValueError as e:
            msg = "`x` and `alpha` must be broadcastable."
            raise ValueError(msg) from e

        x_int = np.floor(x_b)
        if np.any(x_b < 0) or np.any(x_b != x_int):
            raise ValueError("`x` must contain only non-negative integers.")
        xf = x_int.astype(np.float64)

    if np.any(alpha <= 0):
        raise ValueError("`alpha` must contain only positive values.")

    n_int = np.floor(n)
    if np.any(n < 0) or np.any(n != n_int):
        raise ValueError("`n` must be a non-negative integer.")
    nf = n_int.astype(np.float64)

    sum_alpha = np.sum(alpha, axis=-1)
    sum_alpha, nf = np.broadcast_arrays(sum_alpha, nf)

    return alpha, sum_alpha, nf, xf


def dm_logpmf(x: I64[*batch, k], alpha: F64[*batch, k], n: I64[*batch]) -> F64[*batch] | np.float64:
    """Log of the Dirichlet multinomial probability mass function."""
    a, Sa, nf, xf = _dm_check_parameters(alpha, n, x)

    out = np.asarray(_gammaln(Sa) + _gammaln(nf + 1) - _gammaln(nf + Sa))
    out += (_gammaln(xf + a) - (_gammaln(a) + _gammaln(xf + 1))).sum(axis=-1)
    np.place(out, nf != xf.sum(axis=-1), -np.inf)
    return out[()]


def dm_mean(alpha: F64[*batch, k], n: I64[*batch]) -> F64[*batch, k]:
    """Mean of a Dirichlet multinomial distribution."""
    a, Sa, nf, _ = _dm_check_parameters(alpha, n)
    n1, Sa1 = nf[..., np.newaxis], Sa[..., np.newaxis]
    return n1 * a / Sa1


def dm_var(alpha: F64[*batch, k], n: I64[*batch]) -> F64[*batch, k]:
    """Variance of each component of a Dirichlet multinomial distribution."""
    a, Sa, nf, _ = _dm_check_parameters(alpha, n)
    n1, Sa1 = nf[..., np.newaxis], Sa[..., np.newaxis]
    return n1 * a / Sa1 * (1 - a / Sa1) * (n1 + Sa1) / (1 + Sa1)


def dm_cov(alpha: F64[*batch, k], n: I64[*batch]) -> F64[*batch, k, k]:
    """Covariance matrix of a Dirichlet multinomial distribution."""
    a, Sa, nf, _ = _dm_check_parameters(alpha, n)
    var = dm_var(a, n)

    n2, Sa2 = nf[..., np.newaxis, np.newaxis], Sa[..., np.newaxis, np.newaxis]
    aiaj = a[..., :, np.newaxis] * a[..., np.newaxis, :]
    cov = -n2 * aiaj / Sa2**2 * (n2 + Sa2) / (1 + Sa2)

    ii = np.arange(cov.shape[-1])
    cov[..., ii, ii] = var
    return cov

