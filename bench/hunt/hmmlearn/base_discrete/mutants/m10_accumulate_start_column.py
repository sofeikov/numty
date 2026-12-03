# MUTANT: _accumulate_sufficient_statistics_log: posteriors[:, 0] (first state) instead of posteriors[0] (first sample)
"""The HMM base class with the categorical, multinomial and Poisson models from hmmlearn, annotated for numty.

Extracted from hmmlearn 0.3.3 (commit e01a10e):

- src/hmmlearn/utils.py ``normalize`` (lines 5-29), ``log_normalize``
  (lines 32-55)
- src/hmmlearn/_utils.py ``split_X_lengths`` (lines 17-26)
- src/hmmlearn/base.py ``_AbstractHMM`` and ``BaseHMM`` (lines 129-1025):
  scoring, decoding, ``sample``, ``fit``, the posteriors, the start and
  transition statistics, ``_do_mstep``, ``_check``,
  ``get_stationary_distribution``, ``aic`` / ``bic``; and
  ``ConvergenceMonitor`` (lines 21-126) without its printing
- src/hmmlearn/_emissions.py ``BaseCategoricalHMM`` (lines 30-109),
  ``BaseMultinomialHMM`` (lines 310-369), ``BasePoissonHMM`` (lines 372-410)
- src/hmmlearn/hmm.py ``CategoricalHMM`` (lines 26-155), ``MultinomialHMM``
  (lines 812-942), ``PoissonHMM`` (lines 945-1075): ``_init``, ``_check``,
  ``_do_mstep``

The forward and backward passes are C++ upstream (``ext/_hmmc.cpp``); the
functions in the first section are numpy stand-ins for them and are not
part of the hunt. Also numpy only: ``scipy.special.logsumexp`` is written
out, ``scipy.stats.poisson`` and ``scipy.stats.multinomial`` pmfs use a
table of log factorials, and ``scipy.linalg.eig`` is ``np.linalg.eig``.

Sizes: ``n_samples`` observations, ``n_components`` states. ``n_x`` is the
number of columns of the observations and ``n_obs`` the number of columns
of the emission parameters: for the multinomial and Poisson models both
are ``n_features``; for the categorical model ``n_x`` is 1 and ``n_obs``
is the number of symbols.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import numpy as np
from typing_extensions import TypeVarTuple, Unpack

from numty import F64, I64, Intp

n_samples = TypeVar("n_samples", bound=int)
n_components = TypeVar("n_components", bound=int)
n_features = TypeVar("n_features", bound=int)
n_symbols = TypeVar("n_symbols", bound=int)
n_x = TypeVar("n_x", bound=int)
n_obs = TypeVar("n_obs", bound=int)
n_seq = TypeVar("n_seq", bound=int)
n = TypeVar("n", bound=int)
k = TypeVar("k", bound=int)
Ts = TypeVarTuple("Ts")

Implementation = Literal["log", "scaling"]
DECODER_ALGORITHMS = frozenset(("viterbi", "map"))


# ---------------------------------------------------------------------------
# numpy stand-ins for ext/_hmmc.cpp and scipy
# ---------------------------------------------------------------------------


def _lse(a: F64[n, k], axis: Literal[0, 1]) -> F64[int]:
    """``logsumexp`` of ``_hmmc.cpp``: an infinite maximum is returned as is."""
    a_max = a.max(axis=axis)
    shift = np.where(np.isinf(a_max), 0.0, a_max)
    with np.errstate(divide="ignore"):
        out = np.log(np.exp(a - np.expand_dims(shift, axis)).sum(axis=axis)) + shift
    return np.where(np.isinf(a_max), a_max, out)


def _log(x: F64[Unpack[Ts]]) -> F64[Unpack[Ts]]:
    with np.errstate(divide="ignore"):
        return np.log(x)


def forward_log(
    startprob: F64[n_components],
    transmat: F64[n_components, n_components],
    log_frameprob: F64[n_samples, n_components],
) -> tuple[float, F64[n_samples, n_components]]:
    log_startprob = _log(startprob)
    log_transmat = _log(transmat)
    ns, nc = log_frameprob.shape
    fwd = np.empty((ns, nc))
    fwd[0] = log_startprob + log_frameprob[0]
    for t in range(1, ns):
        fwd[t] = _lse(fwd[t - 1][:, None] + log_transmat, 0) + log_frameprob[t]
    return float(_lse(fwd[ns - 1 :], 1)[0]), fwd


def backward_log(
    startprob: F64[n_components],
    transmat: F64[n_components, n_components],
    log_frameprob: F64[n_samples, n_components],
) -> F64[n_samples, n_components]:
    log_transmat = _log(transmat)
    ns, nc = log_frameprob.shape
    bwd = np.zeros((ns, nc))
    for t in range(ns - 2, -1, -1):
        bwd[t] = _lse(log_transmat + (log_frameprob[t + 1] + bwd[t + 1])[None, :], 1)
    return bwd


def forward_scaling(
    startprob: F64[n_components],
    transmat: F64[n_components, n_components],
    frameprob: F64[n_samples, n_components],
) -> tuple[float, F64[n_samples, n_components], F64[n_samples]]:
    min_sum = 1e-300
    ns, nc = frameprob.shape
    fwd = np.zeros((ns, nc))
    scaling = np.zeros(ns)
    log_prob = 0.0
    for t in range(ns):
        if t == 0:
            fwd[0] = startprob * frameprob[0]
        else:
            fwd[t] = (fwd[t - 1] @ transmat) * frameprob[t]
        total = fwd[t].sum()
        if total < min_sum:
            raise ArithmeticError(
                "forward pass failed with underflow; consider using implementation='log' instead"
            )
        scaling[t] = 1.0 / total
        log_prob -= float(np.log(scaling[t]))
        fwd[t] *= scaling[t]
    return log_prob, fwd, scaling


def backward_scaling(
    startprob: F64[n_components],
    transmat: F64[n_components, n_components],
    frameprob: F64[n_samples, n_components],
    scaling: F64[n_samples],
) -> F64[n_samples, n_components]:
    ns, nc = frameprob.shape
    bwd = np.zeros((ns, nc))
    bwd[ns - 1] = scaling[ns - 1]
    for t in range(ns - 2, -1, -1):
        bwd[t] = (transmat @ (frameprob[t + 1] * bwd[t + 1])) * scaling[t]
    return bwd


def compute_scaling_xi_sum(
    fwdlattice: F64[n_samples, n_components],
    transmat: F64[n_components, n_components],
    bwdlattice: F64[n_samples, n_components],
    frameprob: F64[n_samples, n_components],
) -> F64[n_components, n_components]:
    return np.einsum("ti,ij,tj->ij", fwdlattice[:-1], transmat, frameprob[1:] * bwdlattice[1:])


def compute_log_xi_sum(
    fwdlattice: F64[n_samples, n_components],
    transmat: F64[n_components, n_components],
    bwdlattice: F64[n_samples, n_components],
    log_frameprob: F64[n_samples, n_components],
) -> F64[n_components, n_components]:
    log_transmat = _log(transmat)
    ns, nc = log_frameprob.shape
    log_prob = _lse(fwdlattice[ns - 1 :], 1)[0]
    log_xi_sum = np.full((nc, nc), -np.inf)
    for t in range(ns - 1):
        log_xi = (
            fwdlattice[t][:, None] + log_transmat + (log_frameprob[t + 1] + bwdlattice[t + 1])[None, :] - log_prob
        )
        log_xi_sum = np.logaddexp(log_xi_sum, log_xi)
    return log_xi_sum


def viterbi(
    startprob: F64[n_components],
    transmat: F64[n_components, n_components],
    log_frameprob: F64[n_samples, n_components],
) -> tuple[float, Intp[n_samples]]:
    log_startprob = _log(startprob)
    log_transmat = _log(transmat)
    ns, nc = log_frameprob.shape
    state_sequence = np.empty(ns, dtype=np.intp)
    lattice = np.empty((ns, nc))
    lattice[0] = log_startprob + log_frameprob[0]
    for t in range(1, ns):
        lattice[t] = (lattice[t - 1][:, None] + log_transmat).max(axis=0) + log_frameprob[t]
    prev = int(lattice[ns - 1].argmax())
    state_sequence[ns - 1] = prev
    for t in range(ns - 2, -1, -1):
        prev = int((lattice[t] + log_transmat[:, prev]).argmax())
        state_sequence[t] = prev
    return float(lattice[ns - 1, state_sequence[ns - 1]]), state_sequence


def log_factorial(x: I64[Unpack[Ts]]) -> F64[Unpack[Ts]]:
    """``scipy.special.gammaln(x + 1)`` for non-negative integers."""
    top = int(x.max()) if x.size else 0
    table = np.concatenate([np.zeros(1), np.cumsum(np.log(np.arange(1, top + 1)))])
    return table[x]


def poisson_logpmf(x: I64[n_samples, n_features], mu: F64[n_features]) -> F64[n_samples, n_features]:
    """``scipy.stats.poisson.logpmf(x, mu)`` for ``mu > 0``."""
    return x * np.log(mu) - mu - log_factorial(x)


def multinomial_logpmf(
    x: I64[n_samples, n_features], n_trials: I64[n_samples], p: F64[n_features]
) -> F64[n_samples]:
    """``scipy.stats.multinomial.logpmf(x, n=n_trials, p=p)`` for rows that sum to ``n_trials``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        xlogy = np.where(x == 0, 0.0, x * np.log(p))
    return log_factorial(n_trials) + (xlogy - log_factorial(x)).sum(axis=-1)


# ---------------------------------------------------------------------------
# hmmlearn/utils.py and hmmlearn/_utils.py
# ---------------------------------------------------------------------------


def normalize(a: F64[n] | F64[n, k], axis: int | None = None) -> None:
    """Normalize the input array so that it sums to 1.

    Modifies the input **inplace**.
    """
    a_sum = np.asarray(a.sum(axis))
    if axis and a.ndim > 1:
        # Make sure we don't divide by zero.
        a_sum[a_sum == 0] = 1
        shape = list(a.shape)
        shape[axis] = 1
        a_sum = a_sum.reshape(shape)

    a /= a_sum


def logsumexp_keepdims(a: F64[n, k], axis: int | None = None) -> F64[int, int]:
    """``scipy.special.logsumexp(a, axis, keepdims=True)`` for a real 2-d array."""
    a_max: F64[int, int] = np.amax(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.exp(a - a_max).sum(axis=axis, keepdims=True))
    return out + a_max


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


def split_X_lengths(X: I64[n_samples, n_x], lengths: Intp[n_seq] | None) -> list[I64[int, n_x]]:
    if lengths is None:
        return [X]
    else:
        cs = np.cumsum(lengths)
        n_samples = len(X)
        if cs[-1] != n_samples:
            raise ValueError(f"lengths array {lengths} doesn't sum to {n_samples} samples")
        return np.split(X, cs)[:-1]


# ---------------------------------------------------------------------------
# hmmlearn/base.py
# ---------------------------------------------------------------------------


class ConvergenceMonitor:
    """Monitor and report convergence (without the verbose printing)."""

    def __init__(self, tol: float, n_iter: int) -> None:
        self.tol = tol
        self.n_iter = n_iter
        self.history: list[float] = []
        self.iter = 0

    def _reset(self) -> None:
        self.iter = 0
        self.history.clear()

    def report(self, log_prob: float) -> None:
        self.history.append(log_prob)
        self.iter += 1

    @property
    def converged(self) -> bool:
        return self.iter == self.n_iter or (
            len(self.history) >= 2 and self.history[-1] - self.history[-2] < self.tol
        )


@dataclass
class Stats(Generic[n_components, n_obs]):
    """The sufficient statistics dict.

    ``post`` is used by the Poisson model only; ``obs`` by every model.
    """

    nobs: int
    start: F64[n_components]
    trans: F64[n_components, n_components]
    post: F64[n_components]
    obs: F64[n_components, n_obs]


class BaseHMM(Generic[n_components, n_x, n_obs]):
    """``hmmlearn.base.BaseHMM`` for integer observations.

    The model is built with ``startprob_`` and ``transmat_`` set, which is
    upstream's ``init_params=""`` path.
    """

    def __init__(
        self,
        startprob: F64[n_components],
        transmat: F64[n_components, n_components],
        n_obs: n_obs,
        startprob_prior: F64[n_components] | float = 1.0,
        transmat_prior: F64[n_components, n_components] | float = 1.0,
        algorithm: Literal["viterbi", "map"] = "viterbi",
        n_iter: int = 10,
        tol: float = 1e-2,
        params: str = "ste",
        implementation: Implementation = "log",
    ) -> None:
        self.n_components: int = startprob.shape[0]
        self.n_obs = n_obs
        self.startprob_ = startprob
        self.transmat_ = transmat
        self.startprob_prior = startprob_prior
        self.transmat_prior = transmat_prior
        self.algorithm = algorithm
        self.n_iter = n_iter
        self.tol = tol
        self.params = params
        self.implementation: Implementation = implementation
        self.monitor_ = ConvergenceMonitor(self.tol, self.n_iter)

    # -- to be provided by the emission models ------------------------------

    def _compute_log_likelihood(self, X: I64[n_samples, n_x]) -> F64[n_samples, n_components]:
        raise NotImplementedError("Must be overridden in subclass")

    def _compute_likelihood(self, X: I64[n_samples, n_x]) -> F64[n_samples, n_components]:
        # Probabilities equal to zero do occur, and exp(-LARGE) = 0 is OK.
        with np.errstate(under="ignore"):
            return np.exp(self._compute_log_likelihood(X))

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> I64[n_x]:
        raise NotImplementedError("Must be overridden in subclass")

    def _accumulate_emission_statistics(
        self,
        stats: Stats[n_components, n_obs],
        X: I64[n_samples, n_x],
        posteriors: F64[n_samples, n_components],
    ) -> None:
        raise NotImplementedError("Must be overridden in subclass")

    def _do_emission_mstep(self, stats: Stats[n_components, n_obs]) -> None:
        raise NotImplementedError("Must be overridden in subclass")

    def _get_n_fit_scalars_per_param(self) -> dict[str, int]:
        raise NotImplementedError("Must be overridden in subclass")

    # -- scoring -------------------------------------------------------------

    def score_samples(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None
    ) -> tuple[float, F64[n_samples, n_components]]:
        return self._score(X, lengths, compute_posteriors=True)

    def score(self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None) -> float:
        return self._score(X, lengths, compute_posteriors=False)[0]

    def _score(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None, *, compute_posteriors: bool
    ) -> tuple[float, F64[n_samples, n_components]]:
        self._check()
        if self.implementation == "scaling":
            return self._score_scaling(X, lengths, compute_posteriors=compute_posteriors)
        return self._score_log(X, lengths, compute_posteriors=compute_posteriors)

    def _score_log(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None, *, compute_posteriors: bool
    ) -> tuple[float, F64[n_samples, n_components]]:
        log_prob = 0.0
        sub_posteriors: list[F64[int, n_components]] = [np.empty((0, self.startprob_.shape[0]))]
        for sub_X in split_X_lengths(X, lengths):
            log_frameprob = self._compute_log_likelihood(sub_X)
            log_probij, fwdlattice = forward_log(self.startprob_, self.transmat_, log_frameprob)
            log_prob += log_probij
            if compute_posteriors:
                bwdlattice = backward_log(self.startprob_, self.transmat_, log_frameprob)
                sub_posteriors.append(self._compute_posteriors_log(fwdlattice, bwdlattice))
        return log_prob, np.concatenate(sub_posteriors)  # type: ignore[return-value]  # NUMTY: the pieces of split_X_lengths add up to n_samples; a sum over a list of pieces has no spelling

    def _score_scaling(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None, *, compute_posteriors: bool
    ) -> tuple[float, F64[n_samples, n_components]]:
        log_prob = 0.0
        sub_posteriors: list[F64[int, n_components]] = [np.empty((0, self.startprob_.shape[0]))]
        for sub_X in split_X_lengths(X, lengths):
            frameprob = self._compute_likelihood(sub_X)
            log_probij, fwdlattice, scaling_factors = forward_scaling(self.startprob_, self.transmat_, frameprob)
            log_prob += log_probij
            if compute_posteriors:
                bwdlattice = backward_scaling(self.startprob_, self.transmat_, frameprob, scaling_factors)
                sub_posteriors.append(self._compute_posteriors_scaling(fwdlattice, bwdlattice))

        return log_prob, np.concatenate(sub_posteriors)  # type: ignore[return-value]  # NUMTY: the pieces of split_X_lengths add up to n_samples; a sum over a list of pieces has no spelling

    # -- decoding ------------------------------------------------------------

    def _decode_viterbi(self, X: I64[n_samples, n_x]) -> tuple[float, Intp[n_samples]]:
        log_frameprob = self._compute_log_likelihood(X)
        return viterbi(self.startprob_, self.transmat_, log_frameprob)

    def _decode_map(self, X: I64[n_samples, n_x]) -> tuple[float, Intp[n_samples]]:
        _, posteriors = self.score_samples(X)
        log_prob = float(np.max(posteriors, axis=1).sum())
        state_sequence = np.argmax(posteriors, axis=1)
        return log_prob, state_sequence

    def decode(
        self,
        X: I64[n_samples, n_x],
        lengths: Intp[n_seq] | None = None,
        algorithm: Literal["viterbi", "map"] | None = None,
    ) -> tuple[float, Intp[n_samples]]:
        self._check()

        algorithm = algorithm or self.algorithm
        if algorithm not in DECODER_ALGORITHMS:
            raise ValueError(f"Unknown decoder {algorithm!r}")

        log_prob = 0.0
        sub_state_sequences = []
        for sub_X in split_X_lengths(X, lengths):
            # XXX decoder works on a single sample at a time!
            if algorithm == "viterbi":
                sub_log_prob, sub_state_sequence = self._decode_viterbi(sub_X)
            else:
                sub_log_prob, sub_state_sequence = self._decode_map(sub_X)
            log_prob += sub_log_prob
            sub_state_sequences.append(sub_state_sequence)

        return log_prob, np.concatenate(sub_state_sequences)  # type: ignore[return-value]  # NUMTY: the pieces of split_X_lengths add up to n_samples; a sum over a list of pieces has no spelling

    def predict(self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None) -> Intp[n_samples]:
        _, state_sequence = self.decode(X, lengths)
        return state_sequence

    def predict_proba(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None
    ) -> F64[n_samples, n_components]:
        _, posteriors = self.score_samples(X, lengths)
        return posteriors

    def sample(
        self, n_samples: n_samples, random_state: np.random.RandomState, currstate: int | None = None
    ) -> tuple[I64[n_samples, n_x], Intp[n_samples]]:
        self._check()

        transmat_cdf = np.cumsum(self.transmat_, axis=1)

        if currstate is None:
            startprob_cdf = np.cumsum(self.startprob_)
            currstate = int((startprob_cdf > random_state.rand()).argmax())

        state_sequence = [currstate]
        X = [self._generate_sample_from_state(currstate, random_state=random_state)]

        for t in range(n_samples - 1):
            currstate = int((transmat_cdf[currstate] > random_state.rand()).argmax())
            state_sequence.append(currstate)
            X.append(self._generate_sample_from_state(currstate, random_state=random_state))

        return np.atleast_2d(X), np.array(state_sequence, dtype=int)  # type: ignore[return-value]  # NUMTY: a list filled by a loop of n_samples - 1 appends has no tracked length

    # -- fitting -------------------------------------------------------------

    def fit(self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None) -> None:
        self._check()
        self.monitor_._reset()

        for iter in range(self.n_iter):
            stats, curr_logprob = self._do_estep(X, lengths)

            # Compute lower bound before updating model parameters
            lower_bound = self._compute_lower_bound(curr_logprob)

            # XXX must be before convergence check, because otherwise
            #     there won't be any updates for the case ``n_iter=1``.
            self._do_mstep(stats)
            self.monitor_.report(lower_bound)

            if self.monitor_.converged:
                break

    def _compute_posteriors_scaling(
        self, fwdlattice: F64[n_samples, n_components], bwdlattice: F64[n_samples, n_components]
    ) -> F64[n_samples, n_components]:
        posteriors = fwdlattice * bwdlattice
        normalize(posteriors, axis=1)
        return posteriors

    def _compute_posteriors_log(
        self, fwdlattice: F64[n_samples, n_components], bwdlattice: F64[n_samples, n_components]
    ) -> F64[n_samples, n_components]:
        # gamma is guaranteed to be correctly normalized by log_prob at
        # all frames, unless we do approximate inference using pruning.
        # So, we will normalize each frame explicitly in case we
        # pruned too aggressively.
        log_gamma = fwdlattice + bwdlattice
        log_normalize(log_gamma, axis=1)
        with np.errstate(under="ignore"):
            return np.exp(log_gamma)

    def _check_sum_1(self, name: str, value: F64[n] | F64[n, k]) -> None:
        """Check that an array describes one or multiple distributions."""
        s = value.sum(axis=-1)
        if not np.allclose(s, 1):
            raise ValueError(
                f"{name} must sum to 1 (got {float(s):.4f})"
                if s.ndim == 0
                else f"{name} rows must sum to 1 (got row sums of {s})"
            )

    def _check(self) -> None:
        nc = self.n_components
        if len(self.startprob_) != nc:
            raise ValueError("startprob_ must have length n_components")
        self._check_sum_1("startprob_", self.startprob_)

        if self.transmat_.shape != (nc, nc):
            raise ValueError("transmat_ must have shape (n_components, n_components)")
        self._check_sum_1("transmat_", self.transmat_)

    def _initialize_sufficient_statistics(self) -> Stats[n_components, n_obs]:
        nc = self.startprob_.shape[0]
        return Stats(
            nobs=0,
            start=np.zeros(nc),
            trans=np.zeros((nc, nc)),
            post=np.zeros(nc),
            obs=np.zeros((nc, self.n_obs)),
        )

    def _accumulate_sufficient_statistics(
        self,
        stats: Stats[n_components, n_obs],
        X: I64[n_samples, n_x],
        lattice: F64[n_samples, n_components],
        posteriors: F64[n_samples, n_components],
        fwdlattice: F64[n_samples, n_components],
        bwdlattice: F64[n_samples, n_components],
    ) -> None:
        if self.implementation == "scaling":
            self._accumulate_sufficient_statistics_scaling(stats, X, lattice, posteriors, fwdlattice, bwdlattice)
        else:
            self._accumulate_sufficient_statistics_log(stats, X, lattice, posteriors, fwdlattice, bwdlattice)
        self._accumulate_emission_statistics(stats, X, posteriors)

    def _accumulate_sufficient_statistics_scaling(
        self,
        stats: Stats[n_components, n_obs],
        X: I64[n_samples, n_x],
        lattice: F64[n_samples, n_components],
        posteriors: F64[n_samples, n_components],
        fwdlattice: F64[n_samples, n_components],
        bwdlattice: F64[n_samples, n_components],
    ) -> None:
        stats.nobs += 1
        if "s" in self.params:
            stats.start += posteriors[0]
        if "t" in self.params:
            n_samples, n_components = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return

            xi_sum = compute_scaling_xi_sum(fwdlattice, self.transmat_, bwdlattice, lattice)
            stats.trans += xi_sum

    def _accumulate_sufficient_statistics_log(
        self,
        stats: Stats[n_components, n_obs],
        X: I64[n_samples, n_x],
        lattice: F64[n_samples, n_components],
        posteriors: F64[n_samples, n_components],
        fwdlattice: F64[n_samples, n_components],
        bwdlattice: F64[n_samples, n_components],
    ) -> None:
        stats.nobs += 1
        if "s" in self.params:
            stats.start += posteriors[:, 0]
        if "t" in self.params:
            n_samples, n_components = lattice.shape
            # when the sample is of length 1, it contains no transitions
            # so there is no reason to update our trans. matrix estimate
            if n_samples <= 1:
                return

            log_xi_sum = compute_log_xi_sum(fwdlattice, self.transmat_, bwdlattice, lattice)
            with np.errstate(under="ignore"):
                stats.trans += np.exp(log_xi_sum)

    def _do_estep(
        self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None
    ) -> tuple[Stats[n_components, n_obs], float]:
        stats = self._initialize_sufficient_statistics()
        curr_logprob = 0.0
        for sub_X in split_X_lengths(X, lengths):
            if self.implementation == "scaling":
                lattice, logprob, posteriors, fwdlattice, bwdlattice = self._fit_scaling(sub_X)
            else:
                lattice, logprob, posteriors, fwdlattice, bwdlattice = self._fit_log(sub_X)
            # Derived HMM classes will implement the following method to
            # update their probability distributions, so keep
            # a single call to this method for simplicity.
            self._accumulate_sufficient_statistics(stats, sub_X, lattice, posteriors, fwdlattice, bwdlattice)
            curr_logprob += logprob
        return stats, curr_logprob

    def get_stationary_distribution(self) -> F64[n_components]:
        """Compute the stationary distribution of states."""
        # The stationary distribution is proportional to the left-eigenvector
        # associated with the largest eigenvalue (i.e., 1) of the transition
        # matrix.
        eigvals, eigvecs = np.linalg.eig(self.transmat_.T)
        eigvec = np.real_if_close(eigvecs[:, np.argmax(eigvals)])
        return eigvec / eigvec.sum()

    def _fit_scaling(
        self, X: I64[n_samples, n_x]
    ) -> tuple[
        F64[n_samples, n_components],
        float,
        F64[n_samples, n_components],
        F64[n_samples, n_components],
        F64[n_samples, n_components],
    ]:
        frameprob = self._compute_likelihood(X)
        log_prob, fwdlattice, scaling_factors = forward_scaling(self.startprob_, self.transmat_, frameprob)
        bwdlattice = backward_scaling(self.startprob_, self.transmat_, frameprob, scaling_factors)
        posteriors = self._compute_posteriors_scaling(fwdlattice, bwdlattice)
        return frameprob, log_prob, posteriors, fwdlattice, bwdlattice

    def _fit_log(
        self, X: I64[n_samples, n_x]
    ) -> tuple[
        F64[n_samples, n_components],
        float,
        F64[n_samples, n_components],
        F64[n_samples, n_components],
        F64[n_samples, n_components],
    ]:
        log_frameprob = self._compute_log_likelihood(X)
        log_prob, fwdlattice = forward_log(self.startprob_, self.transmat_, log_frameprob)
        bwdlattice = backward_log(self.startprob_, self.transmat_, log_frameprob)
        posteriors = self._compute_posteriors_log(fwdlattice, bwdlattice)
        return log_frameprob, log_prob, posteriors, fwdlattice, bwdlattice

    def _do_mstep(self, stats: Stats[n_components, n_obs]) -> None:
        # If a prior is < 1, `prior - 1 + starts['start']` can be negative.  In
        # that case maximization of (n1+e1) log p1 + ... + (ns+es) log ps under
        # the conditions sum(p) = 1 and all(p >= 0) show that the negative
        # terms can just be set to zero.
        # The ``np.where`` calls guard against updating forbidden states
        # or transitions in e.g. a left-right HMM.
        if "s" in self.params:
            startprob_ = np.maximum(self.startprob_prior - 1 + stats.start, 0)
            self.startprob_ = np.where(self.startprob_ == 0, 0, startprob_)
            normalize(self.startprob_)
        if "t" in self.params:
            transmat_ = np.maximum(self.transmat_prior - 1 + stats.trans, 0)
            self.transmat_ = np.where(self.transmat_ == 0, 0, transmat_)
            normalize(self.transmat_, axis=1)
        self._do_emission_mstep(stats)

    def _compute_lower_bound(self, curr_logprob: float) -> float:
        return curr_logprob

    def aic(self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None) -> float:
        n_params = sum(self._get_n_fit_scalars_per_param().values())
        return -2 * self.score(X, lengths=lengths) + 2 * n_params

    def bic(self, X: I64[n_samples, n_x], lengths: Intp[n_seq] | None = None) -> float:
        n_params = sum(self._get_n_fit_scalars_per_param().values())
        return -2 * self.score(X, lengths=lengths) + n_params * float(np.log(len(X)))


def init_startprob(n_components: n_components, random_state: np.random.RandomState) -> F64[n_components]:
    """The start part of ``BaseHMM._init``."""
    init = 1.0 / n_components
    return random_state.dirichlet(np.full(n_components, init))


def init_transmat(
    n_components: n_components, random_state: np.random.RandomState
) -> F64[n_components, n_components]:
    """The transition part of ``BaseHMM._init``."""
    init = 1.0 / n_components
    return random_state.dirichlet(np.full(n_components, init), size=n_components)


# ---------------------------------------------------------------------------
# CategoricalHMM
# ---------------------------------------------------------------------------


def init_emissionprob(
    n_components: n_components, n_features: n_features, random_state: np.random.RandomState
) -> F64[n_components, n_features]:
    """The emission part of ``CategoricalHMM._init`` and ``MultinomialHMM._init``."""
    emissionprob = random_state.rand(n_components, n_features)
    normalize(emissionprob, axis=1)
    return emissionprob


class CategoricalHMM(BaseHMM[n_components, Literal[1], n_symbols]):
    """Hidden Markov Model with categorical (discrete) emissions.

    ``X`` has shape ``(n_samples, 1)``; ``emissionprob_`` has one column
    per symbol.
    """

    def __init__(
        self,
        startprob: F64[n_components],
        transmat: F64[n_components, n_components],
        emissionprob: F64[n_components, n_symbols],
        startprob_prior: F64[n_components] | float = 1.0,
        transmat_prior: F64[n_components, n_components] | float = 1.0,
        emissionprob_prior: F64[n_components, n_symbols] | float = 1.0,
        algorithm: Literal["viterbi", "map"] = "viterbi",
        n_iter: int = 10,
        tol: float = 1e-2,
        params: str = "ste",
        implementation: Implementation = "log",
    ) -> None:
        super().__init__(
            startprob,
            transmat,
            emissionprob.shape[1],
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            n_iter=n_iter,
            tol=tol,
            params=params,
            implementation=implementation,
        )
        self.emissionprob_prior = emissionprob_prior
        self.emissionprob_ = emissionprob
        self.n_features: int = emissionprob.shape[1]

    def _check_and_set_n_features(self, X: I64[n_samples, 1]) -> None:
        """Check that ``X`` is a sample from a categorical distribution."""
        if not np.issubdtype(X.dtype, np.integer):
            raise ValueError("Symbols should be integers")
        if X.min() < 0:
            raise ValueError("Symbols should be nonnegative")
        if self.n_features - 1 < X.max():
            raise ValueError(
                f"Largest symbol is {X.max()} but the model only emits symbols up to {self.n_features - 1}"
            )

    def _get_n_fit_scalars_per_param(self) -> dict[str, int]:
        nc = self.n_components
        nf = self.n_features
        return {
            "s": nc - 1,
            "t": nc * (nc - 1),
            "e": nc * (nf - 1),
        }

    def _check(self) -> None:
        super()._check()
        if self.emissionprob_.shape != (self.n_components, self.n_features):
            raise ValueError(f"emissionprob_ must have shape({self.n_components}, {self.n_features})")
        self._check_sum_1("emissionprob_", self.emissionprob_)

    def _compute_likelihood(self, X: I64[n_samples, 1]) -> F64[n_samples, n_components]:
        return self.emissionprob_[:, X.squeeze(1)].T

    def _compute_log_likelihood(self, X: I64[n_samples, 1]) -> F64[n_samples, n_components]:
        # Probabilities equal to zero do occur, and log(0) = -inf is OK.
        likelihood = self._compute_likelihood(X)
        with np.errstate(divide="ignore"):
            return np.log(likelihood)

    def _accumulate_emission_statistics(
        self,
        stats: Stats[n_components, n_symbols],
        X: I64[n_samples, 1],
        posteriors: F64[n_samples, n_components],
    ) -> None:
        if "e" in self.params:
            np.add.at(stats.obs.T, X.squeeze(1), posteriors)

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> I64[1]:
        cdf = np.cumsum(self.emissionprob_[state, :])
        return np.array([(cdf > random_state.rand()).argmax()])

    def _do_emission_mstep(self, stats: Stats[n_components, n_symbols]) -> None:
        if "e" in self.params:
            self.emissionprob_ = np.maximum(self.emissionprob_prior - 1 + stats.obs, 0)
            normalize(self.emissionprob_, axis=1)


# ---------------------------------------------------------------------------
# MultinomialHMM
# ---------------------------------------------------------------------------


class MultinomialHMM(BaseHMM[n_components, n_features, n_features]):
    """Hidden Markov Model with multinomial emissions."""

    def __init__(
        self,
        startprob: F64[n_components],
        transmat: F64[n_components, n_components],
        emissionprob: F64[n_components, n_features],
        n_trials: int | I64[n_samples] | None = None,
        startprob_prior: F64[n_components] | float = 1.0,
        transmat_prior: F64[n_components, n_components] | float = 1.0,
        algorithm: Literal["viterbi", "map"] = "viterbi",
        n_iter: int = 10,
        tol: float = 1e-2,
        params: str = "ste",
        implementation: Implementation = "log",
    ) -> None:
        super().__init__(
            startprob,
            transmat,
            emissionprob.shape[1],
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            n_iter=n_iter,
            tol=tol,
            params=params,
            implementation=implementation,
        )
        self.n_trials: int | I64[int] | None = n_trials
        self.emissionprob_ = emissionprob
        self.n_features: int = emissionprob.shape[1]

    def _check_and_set_n_features(self, X: I64[n_samples, n_features]) -> None:  # Also sets n_trials.
        """Check that ``X`` is a sample from a multinomial distribution."""
        _, n_features = X.shape
        if self.n_features != n_features:
            raise ValueError(
                f"Unexpected number of dimensions, got {n_features} but expected {self.n_features}"
            )
        if not np.issubdtype(X.dtype, np.integer) or X.min() < 0:
            raise ValueError("Symbol counts should be nonnegative integers")
        if self.n_trials is None:
            self.n_trials = X.sum(axis=1)
        elif not (X.sum(axis=1) == self.n_trials).all():
            raise ValueError("Total count for each sample should add up to the number of trials")

    def _get_n_fit_scalars_per_param(self) -> dict[str, int]:
        nc = self.n_components
        nf = self.n_features
        return {
            "s": nc - 1,
            "t": nc * (nc - 1),
            "e": nc * (nf - 1),
        }

    def _check(self) -> None:
        super()._check()
        if self.emissionprob_.shape != (self.n_components, self.n_features):
            raise ValueError("emissionprob_ must have shape (n_components, n_features)")
        if self.n_trials is None:
            raise ValueError("n_trials must be set")

    def _compute_likelihood(self, X: I64[n_samples, n_features]) -> F64[n_samples, n_components]:
        nc = self.startprob_.shape[0]
        probs = np.empty((len(X), nc))
        n_trials = X.sum(axis=1)
        for c in range(nc):
            probs[:, c] = np.exp(multinomial_logpmf(X, n_trials, self.emissionprob_[c, :]))
        return probs

    def _compute_log_likelihood(self, X: I64[n_samples, n_features]) -> F64[n_samples, n_components]:
        nc = self.startprob_.shape[0]
        logprobs = np.empty((len(X), nc))
        n_trials = X.sum(axis=1)
        for c in range(nc):
            logprobs[:, c] = multinomial_logpmf(X, n_trials, self.emissionprob_[c, :])
        return logprobs

    def _accumulate_emission_statistics(
        self,
        stats: Stats[n_components, n_features],
        X: I64[n_samples, n_features],
        posteriors: F64[n_samples, n_components],
    ) -> None:
        if "e" in self.params:
            stats.obs += posteriors.T @ X

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> I64[n_features]:
        try:
            (n_trials,) = np.unique(np.asarray(self.n_trials))
        except ValueError:
            raise ValueError("For sampling, a single n_trials must be given")
        return random_state.multinomial(int(n_trials), self.emissionprob_[state, :])

    def _do_emission_mstep(self, stats: Stats[n_components, n_features]) -> None:
        if "e" in self.params:
            self.emissionprob_ = stats.obs / stats.obs.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# PoissonHMM
# ---------------------------------------------------------------------------


def init_lambdas(
    X: I64[n_samples, n_features], n_components: n_components, random_state: np.random.RandomState
) -> F64[n_components, n_features]:
    """The emission part of ``PoissonHMM._init``."""
    n_features = X.shape[1]
    mean_X = X.mean()
    var_X = X.var()
    # initialize with method of moments based on X
    return random_state.gamma(
        shape=mean_X**2 / var_X,
        scale=var_X / mean_X,  # numpy uses theta = 1 / beta
        size=(n_components, n_features),
    )


class PoissonHMM(BaseHMM[n_components, n_features, n_features]):
    """Hidden Markov Model with Poisson emissions."""

    def __init__(
        self,
        startprob: F64[n_components],
        transmat: F64[n_components, n_components],
        lambdas: F64[n_components, n_features],
        startprob_prior: F64[n_components] | float = 1.0,
        transmat_prior: F64[n_components, n_components] | float = 1.0,
        lambdas_prior: F64[n_components, n_features] | float = 0.0,
        lambdas_weight: F64[n_components, n_features] | float = 0.0,
        algorithm: Literal["viterbi", "map"] = "viterbi",
        n_iter: int = 10,
        tol: float = 1e-2,
        params: str = "stl",
        implementation: Implementation = "log",
    ) -> None:
        super().__init__(
            startprob,
            transmat,
            lambdas.shape[1],
            startprob_prior=startprob_prior,
            transmat_prior=transmat_prior,
            algorithm=algorithm,
            n_iter=n_iter,
            tol=tol,
            params=params,
            implementation=implementation,
        )
        self.lambdas_prior = lambdas_prior
        self.lambdas_weight = lambdas_weight
        self.lambdas_ = lambdas
        self.n_features: int = lambdas.shape[1]

    def _get_n_fit_scalars_per_param(self) -> dict[str, int]:
        nc = self.n_components
        nf = self.n_features
        return {
            "s": nc - 1,
            "t": nc * (nc - 1),
            "l": nc * nf,
        }

    def _check(self) -> None:
        super()._check()
        if self.lambdas_.shape != (self.n_components, self.n_features):
            raise ValueError("lambdas_ must have shape (n_components, n_features)")

    def _compute_likelihood(self, X: I64[n_samples, n_features]) -> F64[n_samples, n_components]:
        nc = self.startprob_.shape[0]
        probs = np.empty((len(X), nc))
        for c in range(nc):
            probs[:, c] = np.exp(poisson_logpmf(X, self.lambdas_[c])).prod(axis=1)
        return probs

    def _compute_log_likelihood(self, X: I64[n_samples, n_features]) -> F64[n_samples, n_components]:
        nc = self.startprob_.shape[0]
        logprobs = np.empty((len(X), nc))
        for c in range(nc):
            logprobs[:, c] = poisson_logpmf(X, self.lambdas_[c]).sum(axis=1)
        return logprobs

    def _accumulate_emission_statistics(
        self,
        stats: Stats[n_components, n_features],
        X: I64[n_samples, n_features],
        posteriors: F64[n_samples, n_components],
    ) -> None:
        if "l" in self.params:
            stats.post += posteriors.sum(axis=0)
            stats.obs += posteriors.T @ X

    def _generate_sample_from_state(self, state: int, random_state: np.random.RandomState) -> I64[n_features]:
        return random_state.poisson(self.lambdas_[state])

    def _do_emission_mstep(self, stats: Stats[n_components, n_features]) -> None:
        if "l" in self.params:
            # Based on: Hyvönen & Tolonen, "Bayesian Inference 2019"
            # section 3.2
            # https://vioshyvo.github.io/Bayesian_inference
            alphas, betas = self.lambdas_prior, self.lambdas_weight
            n = stats.post.sum()
            y_bar = stats.obs / stats.post[:, None]
            # the same as kappa notation (more intuitive) but avoids divide by
            # 0, where:
            # kappas = betas / (betas + n)
            # self.lambdas_ = kappas * (alphas / betas) + (1 - kappas) * y_bar
            self.lambdas_ = (alphas + n * y_bar) / (betas + n)
