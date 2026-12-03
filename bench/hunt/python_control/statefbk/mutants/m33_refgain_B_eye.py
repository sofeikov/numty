# MUTANT: _refgain_matrices: reference block eye(ninputs, ni) instead of eye(ni, ninputs)
"""State feedback design, extracted from python-control.

Upstream: python-control main (commit bfe9380):

* ``control/statefbk.py``: ``place_acker`` (211-255), ``lqr`` (258-401),
  ``dlqr`` (404-538), ``ctrb`` (1034-1074), ``obsv`` (1077-1117), and from
  ``create_statefbk_iosystem`` the integral-action setup (780-792), the
  nonlinear controller's update and output maps (893-935) and the linear
  controller matrices of the ``trajgen`` and ``refgain`` patterns
  (965-1011);
* ``control/mateqn.py``: ``lyap`` (84-246) without ``E``, ``dlyap``
  (249-451) without ``C`` and ``E``, ``care`` (458-615) and ``dare``
  (617-741) without ``E``, ``_check_shape`` (755-796), all on the
  ``method='scipy'`` path.

numpy-only replacements for scipy routines:

* ``scipy.linalg.solve_continuous_are`` -> ``_solve_care`` (stable
  invariant subspace of the Hamiltonian matrix, from its eigenvectors);
* ``scipy.linalg.solve_discrete_are`` -> ``_solve_dare`` (stable
  invariant subspace of the symplectic matrix; needs an invertible A);
* ``scipy.linalg.solve_continuous_lyapunov``, ``solve_discrete_lyapunov``
  and ``solve_sylvester`` -> Kronecker-product linear systems.

Left out: system objects as arguments (the matrices are passed), Slycot,
the generalized (``E``) equations, gain scheduling, signal names.
"""

from typing import Any, Literal, TypeVar, overload

import numpy as np
from numpy.linalg import eigvals, solve
from numpy.typing import ArrayLike

from numty import F64, Arr

C128 = np.complex128

# A string spec with a single name (``F64["n"]``) is a forward reference
# for mypy, so every size used alone is declared.
n = TypeVar("n", bound=int)
m = TypeVar("m", bound=int)
p = TypeVar("p", bound=int)
ni = TypeVar("ni", bound=int)


class ControlDimension(ValueError):
    """Raised when dimensions of system objects are not correct."""


class ControlArgument(TypeError):
    """Raised when arguments to a function are not correct."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _is_symmetric(M: F64["n n"]) -> bool:
    return bool(np.all(M == M.T))


def _check_shape(
    M: F64[int, int], n: int, m: int, square: bool = False,
    symmetric: bool = False, name: str = "??",
) -> None:
    """Check the shape and properties of a 2D array."""
    if (square or symmetric) and M.shape[0] != M.shape[1]:
        raise ControlDimension("%s must be a square matrix" % name)

    if symmetric and not _is_symmetric(M):
        raise ControlArgument("%s must be a symmetric matrix" % name)

    if M.shape[0] != n or M.shape[1] != m:
        raise ControlDimension(
            f"Incompatible dimensions of {name} matrix; "
            f"expected ({n}, {m}) but found {M.shape}")


def _column(B: F64["n m"] | F64["n"], rows: int, name: str) -> F64[int, int]:
    """``_ssmatrix(B, axis=0, rows=rows)``: a 1-D B becomes one column."""
    arr: np.ndarray[Any, np.dtype[np.float64]] = np.array(B, dtype=float)
    if arr.ndim == 1:
        mat = arr.reshape((arr.shape[0], 1))
    elif arr.ndim == 2:
        mat = arr.reshape((arr.shape[0], arr.shape[1]))
    else:
        raise ValueError(f"state-space matrix {name} must be 2-dimensional")
    if mat.shape[0] != rows:
        raise ControlDimension(
            f"state-space matrix {name} has the wrong number of rows; "
            f"expected {rows} instead of {mat.shape[0]}")
    return mat


# ---------------------------------------------------------------------------
# numpy stand-ins for scipy.linalg
# ---------------------------------------------------------------------------

def _solve_care(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    S: F64["n m"] | None = None,
) -> F64["n n"]:
    """Stabilizing X of A'X + XA - (XB + S) R^-1 (B'X + S') + Q = 0."""
    n = A.shape[0]
    if S is None:
        At = A
        Qt = Q
    else:
        At = A - B @ solve(R, S.T)
        Qt = Q - S @ solve(R, S.T)
    G = B @ solve(R, B.T)
    H = np.block([[At, -G], [-Qt, -At.T]])
    w, V = np.linalg.eig(H)
    order = np.argsort(w.real)
    if not (w.real[order[n - 1]] < 0 < w.real[order[n]]):
        raise np.linalg.LinAlgError("Failed to find a finite solution.")
    stable = V[:, order[:n]]
    U1 = stable[:n, :]
    U2 = stable[n:, :]
    X = np.real(solve(U1.T, U2.T).T)
    return (X + X.T) / 2


def _solve_dare(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    S: F64["n m"] | None = None,
) -> F64["n n"]:
    """Stabilizing X of the discrete-time algebraic Riccati equation."""
    n = A.shape[0]
    if S is None:
        At = A
        Qt = Q
    else:
        At = A - B @ solve(R, S.T)
        Qt = Q - S @ solve(R, S.T)
    G = B @ solve(R, B.T)
    AtinvT = np.linalg.inv(At).T
    Z = np.block([[At + G @ AtinvT @ Qt, -G @ AtinvT], [-AtinvT @ Qt, AtinvT]])
    w, V = np.linalg.eig(Z)
    order = np.argsort(np.abs(w))
    if not (np.abs(w[order[n - 1]]) < 1 < np.abs(w[order[n]])):
        raise np.linalg.LinAlgError("Failed to find a finite solution.")
    stable = V[:, order[:n]]
    U1 = stable[:n, :]
    U2 = stable[n:, :]
    X = np.real(solve(U1.T, U2.T).T)
    return (X + X.T) / 2


def _solve_sylvester(A: F64["n n"], B: F64["m m"], Q: F64["n m"]) -> F64["n m"]:
    """X of A X + X B = Q, from the (n*m, n*m) Kronecker system."""
    n = A.shape[0]
    m = B.shape[0]
    lhs = np.kron(np.eye(m), A) + np.kron(B.T, np.eye(n))
    x = solve(lhs, Q.reshape(n * m, order="F"))
    return x.reshape((n, m), order="F")


def _solve_discrete_lyapunov(A: F64["n n"], Q: F64["n n"]) -> F64["n n"]:
    """X of A X A' - X + Q = 0, from the (n*n, n*n) Kronecker system."""
    n = A.shape[0]
    lhs = np.eye(n * n) - np.kron(A, A)
    x = solve(lhs, Q.reshape(n * n))
    return x.reshape((n, n))


# ---------------------------------------------------------------------------
# control/mateqn.py
# ---------------------------------------------------------------------------

@overload
def lyap(A: F64["n n"], Q: F64["n n"]) -> F64["n n"]: ...
@overload
def lyap(A: F64["n n"], Q: F64["m m"], C: F64["n m"]) -> F64["n m"]: ...
def lyap(A: Any, Q: Any, C: Any = None) -> Any:
    """Solve A X + X A' + Q = 0, or the Sylvester equation A X + X Q + C = 0."""
    A = np.array(A, ndmin=2)
    Q = np.array(Q, ndmin=2)
    if C is not None:
        C = np.array(C, ndmin=2)

    # Determine main dimensions
    n = A.shape[0]
    m = Q.shape[0]

    # Check to make sure input matrices are the right shape and type
    _check_shape(A, n, n, square=True, name="A")

    # Solve standard Lyapunov equation
    if C is None:
        _check_shape(Q, n, n, square=True, symmetric=True, name="Q")
        return _lyap_symmetric(A, Q)

    # Solve the Sylvester equation
    _check_shape(Q, m, m, square=True, name="Q")
    _check_shape(C, n, m, name="C")
    return _solve_sylvester(A, Q, -C)


def _lyap_symmetric(A: F64["n n"], Q: F64["n n"]) -> F64["n n"]:
    """``scipy.linalg.solve_continuous_lyapunov(A, -Q)``."""
    return _solve_sylvester(A, A.T, -Q)


def dlyap(A: F64["n n"], Q: F64["n n"]) -> F64["n n"]:
    """Solve the discrete-time Lyapunov equation A X A' - X + Q = 0."""
    # Determine main dimensions
    n = A.shape[0]

    # Check to make sure input matrices are the right shape and type
    _check_shape(A, n, n, square=True, name="A")
    _check_shape(Q, n, n, square=True, symmetric=True, name="Q")
    return _solve_discrete_lyapunov(A, Q)


def care(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"],
    R: F64["m m"] | None = None, S: F64["n m"] | None = None,
    _As: str = "A", _Bs: str = "B", _Qs: str = "Q", _Rs: str = "R", _Ss: str = "S",
) -> tuple[F64["n n"], Arr[C128, "n"], F64["m n"]]:
    """Solve the continuous-time algebraic Riccati equation.

    Returns the solution X, the closed loop eigenvalues L and the gain
    G = R^-1 (B' X + S').
    """
    R_m = np.eye(B.shape[1]) if R is None else R

    # Determine main dimensions
    n = A.shape[0]
    m = B.shape[1]

    _check_shape(A, n, n, square=True, name=_As)
    _check_shape(B, n, m, name=_Bs)
    _check_shape(Q, n, n, square=True, symmetric=True, name=_Qs)
    _check_shape(R_m, m, m, square=True, symmetric=True, name=_Rs)

    # Solve the standard algebraic Riccati equation
    if S is None:
        X = _solve_care(A, B, Q, R_m)
        K = np.linalg.solve(R_m, B.T @ X)
        E, _ = np.linalg.eig(A - B @ K)
        return X, E.astype(C128), K

    # Solve the generalized algebraic Riccati equation
    else:
        _check_shape(S, n, m, name=_Ss)
        X2 = _solve_care(A, B, Q, R_m, S)
        K2 = np.linalg.solve(R_m, B.T @ X2 + S.T)
        eigs = eigvals(A - B @ K2)
        return X2, eigs.astype(C128), K2


def dare(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"],
    R: F64["m m"] | None = None, S: F64["n m"] | None = None,
    _As: str = "A", _Bs: str = "B", _Qs: str = "Q", _Rs: str = "R", _Ss: str = "S",
) -> tuple[F64["n n"], Arr[C128, "n"], F64["m n"]]:
    """Solve the discrete-time algebraic Riccati equation.

    Returns the solution X, the closed loop eigenvalues L and the gain
    G = (B' X B + R)^-1 (B' X A + S').
    """
    R_m = np.eye(B.shape[1]) if R is None else R

    # Determine main dimensions
    n = A.shape[0]
    m = B.shape[1]

    _check_shape(A, n, n, square=True, name=_As)
    _check_shape(B, n, m, name=_Bs)
    _check_shape(Q, n, n, square=True, symmetric=True, name=_Qs)
    _check_shape(R_m, m, m, square=True, symmetric=True, name=_Rs)
    if S is not None:
        _check_shape(S, n, m, name=_Ss)

    X = _solve_dare(A, B, Q, R_m, S)
    if S is None:
        G = solve(B.T @ X @ B + R_m, B.T @ X @ A)
    else:
        G = solve(B.T @ X @ B + R_m, B.T @ X @ A + S.T)
    L = eigvals(A - B @ G)

    return X, L.astype(C128), G


# ---------------------------------------------------------------------------
# control/statefbk.py
# ---------------------------------------------------------------------------

def ctrb(A: F64["n n"], B: F64["n m"] | F64["n"], t: int | None = None) -> F64["n", int]:
    """Controllability matrix [B, A B, ..., A^(t-1) B], ``(n, t*m)``."""
    # Convert input parameters to matrices (if they aren't already)
    n = A.shape[0]

    B_mat = _column(B, n, "B")
    m = B_mat.shape[1]

    if t is None or t > n:
        t = n

    # Construct the controllability matrix
    ctrb = np.zeros((n, t * m))
    ctrb[:, :m] = B_mat
    for k in range(1, t):
        ctrb[:, k * m:(k + 1) * m] = np.dot(A, ctrb[:, (k - 1) * m:k * m])

    return ctrb


def obsv(A: F64["n n"], C: F64["p n"], t: int | None = None) -> F64[int, "n"]:
    """Observability matrix [C; C A; ...; C A^(t-1)], ``(t*p, n)``."""
    # Convert input parameters to matrices (if they aren't already)
    n = A.shape[0]

    if C.shape[1] != n:
        raise ControlDimension(
            "state-space matrix C has the wrong number of columns; "
            f"expected {n} instead of {C.shape[1]}")
    p = C.shape[0]

    if t is None or t > n:
        t = n

    # Construct the observability matrix
    obsv = np.zeros((t * p, n))
    obsv[:p, :] = C

    for k in range(1, t):
        obsv[k * p:(k + 1) * p, :] = np.dot(obsv[(k - 1) * p:k * p, :], A)

    return obsv


def place_acker(
    A: F64["n n"], B: F64["n 1"] | F64["n"], poles: ArrayLike
) -> F64["1 n"]:
    """Pole placement using Ackermann's method (single input)."""
    # Make sure the system is controllable
    ct = ctrb(A, B)
    if np.linalg.matrix_rank(ct) != A.shape[0]:
        raise ValueError("System not reachable; pole placement invalid")

    # Compute the desired characteristic polynomial
    p: F64[int] = np.real(np.poly(poles))

    # Place the poles using Ackermann's method
    n = np.size(p)
    pmat = p[n-1] * np.linalg.matrix_power(A, 0)
    for i in np.arange(1, n):
        pmat = pmat + p[n-i-1] * np.linalg.matrix_power(A, i)
    K = np.linalg.solve(ct, pmat)

    K_last = K[-1:, :]               # Extract the last row
    return K_last


def _augment(
    A: F64["n n"], B: F64["n m"], integral_action: F64["ni n"], discrete: bool
) -> tuple[F64["n+ni n+ni"], F64["n+ni m"]]:
    """Add one integrator (or summer) state per row of integral_action."""
    nstates = A.shape[0]
    ninputs = B.shape[1]

    # Make sure that the integral action argument is the right type
    if not isinstance(integral_action, np.ndarray):
        raise ControlArgument("Integral action must pass an array")
    elif integral_action.shape[1] != nstates:
        raise ControlArgument(
            "Integral gain size must match system state size")

    # Process the states to be integrated
    nintegrators = integral_action.shape[0]
    C = integral_action

    # Augment the system with integrators
    if discrete:
        A_aug = np.block([
            [A, np.zeros((nstates, nintegrators))],
            [C, np.eye(nintegrators)]
        ])
    else:
        A_aug = np.block([
            [A, np.zeros((nstates, nintegrators))],
            [C, np.zeros((nintegrators, nintegrators))]
        ])
    B_aug = np.vstack([B, np.zeros((nintegrators, ninputs))])
    return A_aug, B_aug


def _lqr_plain(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    N: F64["n m"] | None,
) -> tuple[F64["m n"], F64["n n"], Arr[C128, "n"]]:
    # Compute the result (dimension and symmetry checking done in care())
    X, L, G = care(A, B, Q, R, N, _Ss="N")
    return G, X, L


def _lqr_integral(
    A: F64["n n"], B: F64["n m"], Q: F64["n+ni n+ni"], R: F64["m m"],
    N: F64["n+ni m"] | None, integral_action: F64["ni n"],
) -> tuple[F64["m n+ni"], F64["n+ni n+ni"], Arr[C128, "n+ni"]]:
    A_aug, B_aug = _augment(A, B, integral_action, discrete=False)
    X, L, G = care(A_aug, B_aug, Q, R, N, _Ss="N")
    return G, X, L


@overload
def lqr(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    N: F64["n m"] | None = None, *, integral_action: None = None,
) -> tuple[F64["m n"], F64["n n"], Arr[C128, "n"]]: ...
@overload
def lqr(
    A: F64["n n"], B: F64["n m"], Q: F64["n+ni n+ni"], R: F64["m m"],
    N: F64["n+ni m"] | None = None, *, integral_action: F64["ni n"],
) -> tuple[F64["m n+ni"], F64["n+ni n+ni"], Arr[C128, "n+ni"]]: ...
def lqr(A: Any, B: Any, Q: Any, R: Any, N: Any = None, *, integral_action: Any = None) -> Any:
    """Linear quadratic regulator design: returns the gain K, X and E.

    With ``integral_action`` (``ni`` rows of states to integrate), ``Q``
    and ``N`` are sized for the ``n + ni`` augmented states.
    """
    A = np.array(A, ndmin=2, dtype=float)
    B = np.array(B, ndmin=2, dtype=float)
    Q = np.array(Q, ndmin=2, dtype=float)
    R = np.array(R, ndmin=2, dtype=float)
    if N is not None:
        N = np.array(N, ndmin=2, dtype=float)
    if integral_action is not None:
        return _lqr_integral(A, B, Q, R, N, integral_action)
    return _lqr_plain(A, B, Q, R, N)


def _dlqr_plain(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    N: F64["n m"] | None,
) -> tuple[F64["m n"], F64["n n"], Arr[C128, "n"]]:
    N_m = np.zeros((Q.shape[0], R.shape[1])) if N is None else N
    # Compute the result (dimension and symmetry checking done in dare())
    S, E, K = dare(A, B, Q, R, N_m, _Ss="N")
    return K, S, E


def _dlqr_integral(
    A: F64["n n"], B: F64["n m"], Q: F64["n+ni n+ni"], R: F64["m m"],
    N: F64["n+ni m"] | None, integral_action: F64["ni n"],
) -> tuple[F64["m n+ni"], F64["n+ni n+ni"], Arr[C128, "n+ni"]]:
    N_m = np.zeros((Q.shape[0], R.shape[1])) if N is None else N
    A_aug, B_aug = _augment(A, B, integral_action, discrete=True)
    S, E, K = dare(A_aug, B_aug, Q, R, N_m, _Ss="N")
    return K, S, E


@overload
def dlqr(
    A: F64["n n"], B: F64["n m"], Q: F64["n n"], R: F64["m m"],
    N: F64["n m"] | None = None, *, integral_action: None = None,
) -> tuple[F64["m n"], F64["n n"], Arr[C128, "n"]]: ...
@overload
def dlqr(
    A: F64["n n"], B: F64["n m"], Q: F64["n+ni n+ni"], R: F64["m m"],
    N: F64["n+ni m"] | None = None, *, integral_action: F64["ni n"],
) -> tuple[F64["m n+ni"], F64["n+ni n+ni"], Arr[C128, "n+ni"]]: ...
def dlqr(A: Any, B: Any, Q: Any, R: Any, N: Any = None, *, integral_action: Any = None) -> Any:
    """Discrete-time linear quadratic regulator design."""
    A = np.array(A, ndmin=2, dtype=float)
    B = np.array(B, ndmin=2, dtype=float)
    Q = np.array(Q, ndmin=2, dtype=float)
    R = np.array(R, ndmin=2, dtype=float)
    if N is not None:
        N = np.array(N, ndmin=2, dtype=float)
    if integral_action is not None:
        return _dlqr_integral(A, B, Q, R, N, integral_action)
    return _dlqr_plain(A, B, Q, R, N)


# -- create_statefbk_iosystem: the controller for u = ud - K (x - xd) -------

def _check_gain(
    K: F64["m n+ni"], integral_action: F64["ni n"] | None, sys_nstates: int,
    sys_ninputs: int,
) -> F64[int, int]:
    """The integral-action setup: returns C, ``(ni, n)`` or ``(0, n)``."""
    nintegrators = 0
    C: F64[int, int]
    if integral_action is not None:
        if not isinstance(integral_action, np.ndarray):
            raise ControlArgument("Integral action must pass an array")

        C = np.atleast_2d(integral_action)
        if C.shape[1] != sys_nstates:
            raise ControlArgument(
                "Integral gain size must match system state size")
        nintegrators = C.shape[0]
    else:
        C = np.zeros((0, sys_nstates))

    if K.shape != (sys_ninputs, sys_nstates + nintegrators):
        raise ControlArgument(
            f'control gain must be an array of size {sys_ninputs}'
            f' x {sys_nstates}' +
            (f'+{nintegrators}' if nintegrators > 0 else ''))
    return C


def control_update(
    C: F64["ni n"], inputs: F64["2*n+m"], sys_nstates: int
) -> F64["ni"]:
    """Integrator dynamics of the nonlinear controller: C (x - xd)."""
    # Split input into desired state, nominal input, and current state
    xd_vec = inputs[0:sys_nstates]
    x_vec = inputs[-sys_nstates:]

    # Compute the integral error in the xy coordinates
    return C @ (x_vec - xd_vec)


def control_output(
    K: F64["m n+ni"], states: F64["ni"], inputs: F64["2*n+m"],
    sys_nstates: int, sys_ninputs: int,
) -> F64["m"]:
    """Output of the nonlinear controller: ud - K_p (x - xd) - K_i z.

    ``inputs`` stacks the desired state ``xd`` (n), the nominal input
    ``ud`` (m) and the current state ``x`` (n).
    """
    nintegrators = K.shape[1] - sys_nstates

    # Split input into desired state, nominal input, and current state
    xd_vec = inputs[0:sys_nstates]
    ud_vec = inputs[sys_nstates:sys_nstates + sys_ninputs]
    x_vec = inputs[-sys_nstates:]

    # Compute the control law
    u = ud_vec - K[:, 0:sys_nstates] @ (x_vec - xd_vec)
    if nintegrators > 0:
        u -= K[:, sys_nstates:] @ states

    return u


def _trajgen_matrices(
    K: F64["m n+ni"], C: F64["ni n"], continuous: bool
) -> tuple[F64["ni ni"], F64["ni 2*n+m"], F64["m ni"], F64["m 2*n+m"]]:
    """Controller with inputs [xd, ud, x], output u and ni integrators."""
    sys_nstates = C.shape[1]
    sys_ninputs = K.shape[0]

    # Create the matrices implementing the controller
    if continuous:
        # Continuous time: integrator
        A_lqr = np.zeros((C.shape[0], C.shape[0]))
    else:
        # Discrete time: summer
        A_lqr = np.eye(C.shape[0])
    B_lqr = np.hstack([-C, np.zeros((C.shape[0], sys_ninputs)), C])
    C_lqr = -K[:, sys_nstates:]
    D_lqr = np.hstack([
        K[:, 0:sys_nstates], np.eye(sys_ninputs), -K[:, 0:sys_nstates]
    ])
    return A_lqr, B_lqr, C_lqr, D_lqr


def _refgain_matrices(
    K: F64["m n+ni"], C: F64["ni n"], feedfwd_gain: F64["m m"], continuous: bool
) -> tuple[F64["ni ni"], F64["ni m+n"], F64["m ni"], F64["m m+n"]]:
    """Controller with inputs [r, x]: u = k_f r - K_p x - K_i int(C x - r)."""
    sys_nstates = C.shape[1]
    sys_ninputs = K.shape[0]

    # Check to make sure the reference gain is valid
    Kf = np.atleast_2d(feedfwd_gain)
    if Kf.ndim != 2 or Kf.shape[0] != sys_ninputs or \
       Kf.shape[1] != sys_ninputs:
        raise ControlArgument("feedfwd_gain is not the right shape")

    # Create the matrices implementing the controller
    if continuous:
        # Continuous time: integrator
        A_lqr = np.zeros((C.shape[0], C.shape[0]))
    else:
        # Discrete time: summer
        A_lqr = np.eye(C.shape[0])
    B_lqr = np.hstack([-np.eye(sys_ninputs, C.shape[0]), C])
    C_lqr = -K[:, sys_nstates:]                     # integral gain (opt)
    D_lqr = np.hstack([Kf, -K[:, :sys_nstates]])
    return A_lqr, B_lqr, C_lqr, D_lqr


def linear_controller(
    K: F64["m n+ni"],
    integral_action: F64["ni n"] | None,
    sys_nstates: int,
    sys_ninputs: int,
    feedfwd_pattern: Literal["trajgen", "refgain"] = "trajgen",
    feedfwd_gain: F64["m m"] | None = None,
    continuous: bool = True,
) -> tuple[F64[int, int], F64[int, int], F64[int, int], F64[int, int]]:
    """State-space matrices of the linear state feedback controller.

    ``trajgen``: inputs ``[xd, ud, x]`` (``2*n + m``), outputs ``u`` (m),
    states the ``ni`` integrators, so the matrices are ``(ni, ni)``,
    ``(ni, 2*n+m)``, ``(m, ni)`` and ``(m, 2*n+m)``.
    ``refgain``: inputs ``[r, x]`` (``m + n``): ``(ni, m+n)`` and
    ``(m, m+n)`` for B and D. Without integral action ``ni`` is 0.
    """
    C = _check_gain(K, integral_action, sys_nstates, sys_ninputs)

    if feedfwd_pattern == 'trajgen':
        return _trajgen_matrices(K, C, continuous)

    elif feedfwd_pattern == 'refgain':
        if feedfwd_gain is None:
            raise ControlArgument(
                "'feedfwd_gain' required for reference gain pattern")
        return _refgain_matrices(K, C, feedfwd_gain, continuous)

    else:
        raise ControlArgument(f"unknown pattern '{feedfwd_pattern}'")
