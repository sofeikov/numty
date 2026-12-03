# MUTANT: _process_frequency_response: squeeze(out, axis=0) instead of the frequency axis 2
"""MIMO state-space systems, extracted from python-control.

Upstream: python-control main (commit bfe9380), file ``control/statesp.py``:

* ``_ssmatrix`` (2274-2345) and the matrix normalisation of
  ``StateSpace.__init__`` (207-228, 262-272), here the factory ``ss``;
* ``StateSpace.__neg__``, ``__add__``, ``__radd__``, ``__sub__``,
  ``__mul__``, ``__rmul__``, ``__pow__`` with exponent -1 (556-771);
* ``horner`` (849-923), ``__call__`` with ``_process_frequency_response``
  (``control/lti.py`` 727-754) and ``dcgain`` (``lti.py`` 154-160);
* ``feedback`` (992-1059), ``lft`` (1061-1163), ``append`` (1246-1283),
  ``__getitem__`` (1285-1303) with ``_process_subsys_index``
  (``control/iosys.py`` 1341-1360);
* ``dynamics`` and ``output`` (1433-1528);
* ``_remove_useless_states`` (350-377), here a function over the matrices.

Left out: signal names, the ``NonlinearIOSystem`` base class, transfer
function operands, complex scalar gains, the Slycot path of ``horner``, and the promotion of a
SISO operand to a MIMO one (``bdalg.append``). Systems are real.
"""

from collections.abc import Sequence
from typing import Any, Generic, TypeVar, overload

import numpy as np
from numpy import concatenate, empty, eye, zeros
from numpy.linalg import LinAlgError, matrix_rank, solve
from numpy.typing import ArrayLike

from numty import F64, Arr

n_states = TypeVar("n_states", bound=int, covariant=True)
n_inputs = TypeVar("n_inputs", bound=int, covariant=True)
n_outputs = TypeVar("n_outputs", bound=int, covariant=True)
n_s2 = TypeVar("n_s2", bound=int)
n_in2 = TypeVar("n_in2", bound=int)
n_out2 = TypeVar("n_out2", bound=int)
n_io = TypeVar("n_io", bound=int)
k_cols = TypeVar("k_cols", bound=int)
k_rows = TypeVar("k_rows", bound=int)
n_freq = TypeVar("n_freq", bound=int)

Timebase = float | bool | None
Scalar = float
SubsysIndex = slice | list[int] | int


class ControlDimension(ValueError):
    """Raised when dimensions of system objects are not correct."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def common_timebase(dt1: Timebase, dt2: Timebase) -> Timebase:
    """Find the common timebase when interconnecting systems (namedio.py)."""
    if dt1 is None:
        return dt2
    if dt2 is None:
        return dt1
    if dt1 is True:
        if dt2 is True or dt2 > 0:
            return dt2
        raise ValueError("Systems have incompatible timebases")
    if dt2 is True:
        if dt1 > 0:
            return dt1
        raise ValueError("Systems have incompatible timebases")
    if np.isclose(dt1, dt2):
        return dt1
    raise ValueError("Systems have incompatible timebases")


def _check_shape(M: F64[int, int], n: int, m: int, name: str = "??") -> None:
    """The shape check of control/mateqn.py::_check_shape for a 2-D array."""
    if M.shape[0] != n or M.shape[1] != m:
        raise ControlDimension(
            f"Incompatible dimensions of {name} matrix; "
            f"expected ({n}, {m}) but found {M.shape}")


def _ssmatrix(
    data: ArrayLike,
    axis: int = 1,
    square: bool | None = None,
    rows: int | None = None,
    cols: int | None = None,
    name: str | None = None,
) -> F64[int, int]:
    """Convert argument to a (possibly empty) 2D state space matrix."""
    # Process the name of the object, if available
    label = "" if name is None else " " + name

    # Convert the data into an array (always making a copy)
    arr = np.array(data, dtype=float)
    ndim = arr.ndim
    shape = arr.shape

    # Change the shape of the array into a 2D array
    if ndim > 2:
        raise ValueError(f"state-space matrix{label} must be 2-dimensional")

    elif (ndim == 2 and shape == (0, 0)) or (ndim == 1 and shape == (0,)):
        # Passed a 0-by-0 matrix or empty vector; change shape to (0, 0)
        shape2 = (0, 0)

    elif ndim == 1:
        # Passed a row or column vector
        shape2 = (1, shape[0]) if axis == 1 else (shape[0], 1)

    elif ndim == 0:
        # Passed a constant; turn into a matrix
        shape2 = (1, 1)

    else:
        shape2 = (shape[0], shape[1])

    # Check to make sure any conditions are satisfied
    if square and shape2[0] != shape2[1]:
        raise ControlDimension(
            f"state-space matrix{label} must be a square matrix")

    if rows is not None and shape2[0] != rows:
        raise ControlDimension(
            f"state-space matrix{label} has the wrong number of rows; "
            f"expected {rows} instead of {shape2[0]}")

    if cols is not None and shape2[1] != cols:
        raise ControlDimension(
            f"state-space matrix{label} has the wrong number of columns; "
            f"expected {cols} instead of {shape2[1]}")

    #  Create the actual object used to store the result
    return arr.reshape(shape2)


def _process_subsys_index(idx: SubsysIndex) -> slice | list[int]:
    """Turn one index of ``sys[out, inp]`` into a slice or an index list."""
    if not isinstance(idx, slice | list | int):
        raise TypeError("system indices must be integers, slices, or lists")

    # Convert singleton lists to integers for proper slicing (below)
    if isinstance(idx, list) and len(idx) == 1:
        idx = idx[0]

    # Convert integers to slices so that numpy doesn't drop dimension
    if isinstance(idx, int):
        idx = slice(idx, idx + 1, 1)

    return idx


def remove_useless_states(
    A: F64["n_states n_states"],
    B: F64["n_states n_inputs"],
    C: F64["n_outputs n_states"],
) -> tuple[F64["n_kept n_kept"], F64["n_kept n_inputs"], F64["n_outputs n_kept"]]:
    """Drop the states that have no effect on the input-output dynamics.

    A state is useless when its row of A and B is zero, or its column of
    A and C is zero. The number of states kept, ``n_kept``, depends on the
    data.
    """
    # Search for useless states and get indices of these states.
    ax1_A = np.where(~A.any(axis=1))[0]
    ax1_B = np.where(~B.any(axis=1))[0]
    ax0_A = np.where(~A.any(axis=0))[-1]
    ax0_C = np.where(~C.any(axis=0))[-1]
    useless_1 = np.intersect1d(ax1_A, ax1_B, assume_unique=True)
    useless_2 = np.intersect1d(ax0_A, ax0_C, assume_unique=True)
    useless = np.union1d(useless_1, useless_2)

    # Remove the useless states.
    A_kept = np.delete(np.delete(A, useless, 0), useless, 1)
    B_kept = np.delete(B, useless, 0)
    C_kept = np.delete(C, useless, 1)
    # NUMTY: each np.delete gives its own unknown size; that the same index
    # array removes the same count from every axis cannot be stated.
    return A_kept, B_kept, C_kept  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# StateSpace
# ---------------------------------------------------------------------------

class StateSpace(Generic[n_states, n_inputs, n_outputs]):
    """dx/dt = A x + B u, y = C x + D u (or the discrete-time equivalent)."""

    __array_priority__ = 11.0
    __array_ufunc__ = None

    def __init__(
        self,
        A: F64["n_states n_states"],
        B: F64["n_states n_inputs"],
        C: F64["n_outputs n_states"],
        D: F64["n_outputs n_inputs"],
        dt: Timebase = 0,
    ) -> None:
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.dt = dt
        self.nstates = A.shape[0]
        self.ninputs = D.shape[1]
        self.noutputs = D.shape[0]

        # Check to make sure everything is consistent
        _check_shape(A, self.nstates, self.nstates, name="A")
        _check_shape(B, self.nstates, self.ninputs, name="B")
        _check_shape(C, self.noutputs, self.nstates, name="C")
        _check_shape(D, self.noutputs, self.ninputs, name="D")

    def issiso(self) -> bool:
        return self.ninputs == 1 and self.noutputs == 1

    def isctime(self) -> bool:
        return self.dt is None or self.dt == 0

    # -- negation, parallel connection --------------------------------------

    def __neg__(self) -> "StateSpace[n_states, n_inputs, n_outputs]":
        """Negate a state space system."""
        return StateSpace(self.A, self.B, -self.C, -self.D, self.dt)

    def _add_scalar(self, other: Scalar) -> "StateSpace[n_states, n_inputs, n_outputs]":
        # Just adding a scalar; put it in the D matrix
        A, B, C = self.A, self.B, self.C
        D = self.D + other
        return StateSpace(A, B, C, D, self.dt)

    def _add_array(
        self, other: F64["n_outputs n_inputs"]
    ) -> "StateSpace[n_states, n_inputs, n_outputs]":
        if self.ninputs != other.shape[0]:
            raise ValueError("array has incompatible shape")
        A, B, C = self.A, self.B, self.C
        D = self.D + other
        return StateSpace(A, B, C, D, self.dt)

    def _parallel(
        self, other: "StateSpace[n_s2, n_inputs, n_outputs]"
    ) -> "StateSpace[int, n_inputs, n_outputs]":
        # Check to make sure the dimensions are OK
        if ((self.ninputs != other.ninputs) or
                (self.noutputs != other.noutputs)):
            raise ValueError(
                "can't add systems with incompatible inputs and outputs")

        dt = common_timebase(self.dt, other.dt)

        # Concatenate the various arrays
        A = concatenate((
            concatenate((self.A, zeros((self.A.shape[0],
                                        other.A.shape[-1]))), axis=1),
            concatenate((zeros((other.A.shape[0], self.A.shape[-1])),
                         other.A), axis=1)), axis=0)
        B = concatenate((self.B, other.B), axis=0)
        C = concatenate((self.C, other.C), axis=1)
        D = self.D + other.D

        return StateSpace(A, B, C, D, dt)

    @overload
    def __add__(
        self, other: "StateSpace[n_s2, n_inputs, n_outputs]"
    ) -> "StateSpace[int, n_inputs, n_outputs]": ...
    @overload
    def __add__(
        self, other: F64["n_outputs n_inputs"] | float
    ) -> "StateSpace[n_states, n_inputs, n_outputs]": ...
    def __add__(self, other: Any) -> Any:
        """Add two LTI systems (parallel connection)."""
        if isinstance(other, int | float):
            return self._add_scalar(other)
        elif isinstance(other, np.ndarray):
            return self._add_array(np.atleast_2d(other))
        elif not isinstance(other, StateSpace):
            return NotImplemented
        return self._parallel(other)

    # Right addition - just switch the arguments
    def __radd__(self, other: Any) -> Any:
        """Right add two LTI systems (parallel connection)."""
        return self + other

    def __sub__(self, other: Any) -> Any:
        """Subtract two LTI systems."""
        return self + (-other)

    def __rsub__(self, other: Any) -> Any:
        """Right subtract two LTI systems."""
        return other + (-self)

    # -- series connection --------------------------------------------------

    def _mul_scalar(self, other: Scalar) -> "StateSpace[n_states, n_inputs, n_outputs]":
        # Just multiplying by a scalar; change the output
        A, C = self.A, self.C
        B = self.B * other
        D = self.D * other
        return StateSpace(A, B, C, D, self.dt)

    def _mul_array(
        self, other: F64["n_inputs k_cols"]
    ) -> "StateSpace[n_states, k_cols, n_outputs]":
        # Dimension check after broadcasting
        if self.ninputs != other.shape[0]:
            raise ValueError("array has incompatible shape")
        A, C = self.A, self.C
        B = self.B @ other
        D = self.D @ other
        return StateSpace(A, B, C, D, self.dt)

    def _series(
        self, other: "StateSpace[n_s2, n_in2, n_inputs]"
    ) -> "StateSpace[int, n_in2, n_outputs]":
        # Check to make sure the dimensions are OK
        if self.ninputs != other.noutputs:
            raise ValueError(
                "can't multiply systems with incompatible"
                " inputs and outputs")
        dt = common_timebase(self.dt, other.dt)

        # Concatenate the various arrays
        A = concatenate(
            (concatenate((other.A,
                          zeros((other.A.shape[0], self.A.shape[1]))),
                         axis=1),
             concatenate((self.B @ other.C, self.A), axis=1)),
            axis=0)
        B = concatenate((other.B, self.B @ other.D), axis=0)
        C = concatenate((self.D @ other.C, self.C), axis=1)
        D = self.D @ other.D

        return StateSpace(A, B, C, D, dt)

    @overload
    def __mul__(
        self, other: "StateSpace[n_s2, n_in2, n_inputs]"
    ) -> "StateSpace[int, n_in2, n_outputs]": ...
    @overload
    def __mul__(
        self, other: F64["n_inputs k_cols"]
    ) -> "StateSpace[n_states, k_cols, n_outputs]": ...
    @overload
    def __mul__(self, other: float) -> "StateSpace[n_states, n_inputs, n_outputs]": ...
    def __mul__(self, other: Any) -> Any:
        """Multiply two LTI objects (serial connection)."""
        if isinstance(other, int | float):
            return self._mul_scalar(other)
        elif isinstance(other, np.ndarray):
            return self._mul_array(np.atleast_2d(other))
        elif not isinstance(other, StateSpace):
            return NotImplemented
        return self._series(other)

    def _rmul_scalar(self, other: Scalar) -> "StateSpace[n_states, n_inputs, n_outputs]":
        # Just multiplying by a scalar; change the input
        B = other * self.B
        D = other * self.D
        return StateSpace(self.A, B, self.C, D, self.dt)

    def _rmul_array(
        self, other: F64["k_rows n_outputs"]
    ) -> "StateSpace[n_states, n_inputs, k_rows]":
        # Dimension check after broadcasting
        if self.noutputs != other.shape[1]:
            raise ValueError("array has incompatible shape")
        C = other @ self.C
        D = other @ self.D
        return StateSpace(self.A, self.B, C, D, self.dt)

    @overload
    def __rmul__(
        self, other: F64["k_rows n_outputs"]
    ) -> "StateSpace[n_states, n_inputs, k_rows]": ...
    @overload
    def __rmul__(self, other: float) -> "StateSpace[n_states, n_inputs, n_outputs]": ...
    def __rmul__(self, other: Any) -> Any:
        """Right multiply two LTI objects (serial connection)."""
        if isinstance(other, int | float):
            return self._rmul_scalar(other)
        elif isinstance(other, np.ndarray):
            return self._rmul_array(np.atleast_2d(other))
        return NotImplemented

    def inverse(
        self: "StateSpace[n_states, n_io, n_io]"
    ) -> "StateSpace[n_states, n_io, n_io]":
        """``self**-1``: the inverse system, for a nonsingular D."""
        if self.ninputs != self.noutputs:
            # System must have same number of inputs and outputs; upstream
            # returns NotImplemented from __pow__, which is a TypeError
            raise TypeError("system must be square")
        Di = np.linalg.inv(self.D)
        Ai = self.A - self.B @ Di @ self.C
        Bi = self.B @ Di
        Ci = -Di @ self.C
        return StateSpace(Ai, Bi, Ci, Di, self.dt)

    # -- frequency response -------------------------------------------------

    def horner(
        self, x: Arr[np.complex128, "n_freq"]
    ) -> Arr[np.complex128, "n_outputs n_inputs n_freq"]:
        """Evaluate the transfer function at each complex frequency in x."""
        # return fast on systems with 0 or 1 state
        if self.nstates == 0:
            return self.D[:, :, np.newaxis] \
                * np.ones_like(x, dtype=complex)
        elif self.nstates == 1:
            with np.errstate(divide='ignore', invalid='ignore'):
                # NUMTY: in this branch n_states is 1, so (n_outputs, 1, n_freq)
                # times (1, n_inputs, 1) broadcasts; the `nstates == 1` test
                # does not tell numty that the n_states axis has length 1.
                out1 = (self.C[:, :, np.newaxis]
                        / (x - self.A[0, 0])
                        * self.B[:, :, np.newaxis]  # type: ignore[numty-names]
                        + self.D[:, :, np.newaxis])
            out1[np.isnan(out1)] = complex(np.inf, np.nan)
            return out1

        # Preallocate
        out = empty((self.noutputs, self.ninputs, len(x)),
                    dtype=complex)

        for idx, x_idx in enumerate(x):
            try:
                xr = solve(x_idx * eye(self.nstates) - self.A, self.B)
                out[:, :, idx] = self.C @ xr + self.D
            except LinAlgError:
                # Evaluating at a pole.
                out[:, :, idx] = complex(np.inf, np.nan)

        return out

    def __call__(
        self, x: complex | Arr[np.complex128, "n_freq"], squeeze: bool | None = None
    ) -> Any:
        """Evaluate the transfer function at a point or an array of points.

        Returns ``(n_outputs, n_inputs)`` for a scalar x and
        ``(n_outputs, n_inputs, n_freq)`` for an array, with the two
        leading axes dropped for a SISO system unless ``squeeze=False``,
        and every length-1 axis dropped for ``squeeze=True``.
        """
        # Make sure the argument is a 1D array of complex numbers
        x_arr = np.atleast_1d(x).astype(complex, copy=False)
        if len(x_arr.shape) > 1:
            raise ValueError("input list must be 1D")
        out = self.horner(x_arr)
        return _process_frequency_response(self, x, out, squeeze=squeeze)

    def dcgain(self) -> Any:
        """Return the zero-frequency ("DC") gain."""
        zeroresp = self(0 if self.isctime() else 1)
        if np.all(np.logical_or(np.isreal(zeroresp), np.isnan(zeroresp.imag))):
            return zeroresp.real
        else:
            return zeroresp

    # -- feedback, LFT, append, indexing ------------------------------------

    def feedback(
        self, other: "StateSpace[n_s2, n_outputs, n_inputs]", sign: float = -1
    ) -> "StateSpace[int, n_inputs, n_outputs]":
        """Feedback interconnection between two LTI objects."""
        # Check to make sure the dimensions are OK
        if self.ninputs != other.noutputs or self.noutputs != other.ninputs:
            raise ValueError("State space systems don't have compatible "
                             "inputs/outputs for feedback.")
        dt = common_timebase(self.dt, other.dt)

        A1 = self.A
        B1 = self.B
        C1 = self.C
        D1 = self.D
        A2 = other.A
        B2 = other.B
        C2 = other.C
        D2 = other.D

        F = eye(self.ninputs) - sign * D2 @ D1
        if matrix_rank(F) != self.ninputs:
            raise ValueError(
                "I - sign * D2 * D1 is singular to working precision.")

        # Precompute F\D2 and F\C2 (E = inv(F))
        E_D2_C2 = solve(F, concatenate((D2, C2), axis=1))
        E_D2 = E_D2_C2[:, :other.ninputs]
        E_C2 = E_D2_C2[:, other.ninputs:]

        T1 = eye(self.noutputs) + sign * D1 @ E_D2
        T2 = eye(self.ninputs) + sign * E_D2 @ D1

        A = concatenate(
            (concatenate(
                (A1 + sign * B1 @ E_D2 @ C1,
                 sign * B1 @ E_C2), axis=1),
             concatenate(
                 (B2 @ T1 @ C1,
                  A2 + sign * B2 @ D1 @ E_C2), axis=1)),
            axis=0)
        B = concatenate((B1 @ T2, B2 @ D1 @ T2), axis=0)
        C = concatenate((T1 @ C1, sign * D1 @ E_C2), axis=1)
        D = D1 @ T2

        return StateSpace(A, B, C, D, dt)

    def lft(
        self, other: "StateSpace[n_s2, n_in2, n_out2]", nu: int = -1, ny: int = -1
    ) -> "StateSpace[int, int, int]":
        """Return the linear fractional transformation.

        The last ``nu`` inputs and ``ny`` outputs of self are connected to
        the first ``nu`` outputs and ``ny`` inputs of other.
        """
        # maximal values for nu, ny
        if ny == -1:
            ny = min(other.ninputs, self.noutputs)
        if nu == -1:
            nu = min(other.noutputs, self.ninputs)

        dt = common_timebase(self.dt, other.dt)

        # submatrices
        A = self.A
        B1 = self.B[:, :self.ninputs - nu]
        B2 = self.B[:, self.ninputs - nu:]
        C1 = self.C[:self.noutputs - ny, :]
        C2 = self.C[self.noutputs - ny:, :]
        D11 = self.D[:self.noutputs - ny, :self.ninputs - nu]
        D12 = self.D[:self.noutputs - ny, self.ninputs - nu:]
        D21 = self.D[self.noutputs - ny:, :self.ninputs - nu]
        D22 = self.D[self.noutputs - ny:, self.ninputs - nu:]

        # submatrices
        Abar = other.A
        Bbar1 = other.B[:, :ny]
        Bbar2 = other.B[:, ny:]
        Cbar1 = other.C[:nu, :]
        Cbar2 = other.C[nu:, :]
        Dbar11 = other.D[:nu, :ny]
        Dbar12 = other.D[:nu, ny:]
        Dbar21 = other.D[nu:, :ny]
        Dbar22 = other.D[nu:, ny:]

        # well-posed check
        F = np.block([[np.eye(ny), -D22], [-Dbar11, np.eye(nu)]])
        if matrix_rank(F) != ny + nu:
            raise ValueError("LFT not well-posed to working precision.")

        # solve for the resulting ss by solving the linear equation system
        TH = np.linalg.solve(F, np.block(
            [[C2, np.zeros((ny, other.nstates)),
              D21, np.zeros((ny, other.ninputs - ny))],
             [np.zeros((nu, self.nstates)), Cbar1,
              np.zeros((nu, self.ninputs - nu)), Dbar12]]
        ))
        T11 = TH[:ny, :self.nstates]
        T12 = TH[:ny, self.nstates: self.nstates + other.nstates]
        T21 = TH[ny:, :self.nstates]
        T22 = TH[ny:, self.nstates: self.nstates + other.nstates]
        H11 = TH[:ny, self.nstates + other.nstates:
                 self.nstates + other.nstates + self.ninputs - nu]
        H12 = TH[:ny, self.nstates + other.nstates + self.ninputs - nu:]
        H21 = TH[ny:, self.nstates + other.nstates:
                 self.nstates + other.nstates + self.ninputs - nu]
        H22 = TH[ny:, self.nstates + other.nstates + self.ninputs - nu:]

        Ares = np.block([
            [A + B2 @ T21, B2 @ T22],
            [Bbar1 @ T11, Abar + Bbar1 @ T12]]
        )

        Bres = np.block([
            [B1 + B2 @ H21, B2 @ H22],
            [Bbar1 @ H11, Bbar2 + Bbar1 @ H12]]
        )

        Cres = np.block([
            [C1 + D12 @ T21, D12 @ T22],
            [Dbar21 @ T11, Cbar2 + Dbar21 @ T12]]
        )

        Dres = np.block([
            [D11 + D12 @ H21, D12 @ H22],
            [Dbar21 @ H11, Dbar22 + Dbar21 @ H12]]
        )
        return StateSpace(Ares, Bres, Cres, Dres, dt)

    def append(
        self, other: "StateSpace[n_s2, n_in2, n_out2]"
    ) -> "StateSpace[int, int, int]":
        """Append a second model: inputs and outputs are stacked in order."""
        dt = common_timebase(self.dt, other.dt)

        n = self.nstates + other.nstates
        m = self.ninputs + other.ninputs
        p = self.noutputs + other.noutputs
        A = zeros((n, n))
        B = zeros((n, m))
        C = zeros((p, n))
        D = zeros((p, m))
        A[:self.nstates, :self.nstates] = self.A
        A[self.nstates:, self.nstates:] = other.A
        B[:self.nstates, :self.ninputs] = self.B
        B[self.nstates:, self.ninputs:] = other.B
        C[:self.noutputs, :self.nstates] = self.C
        C[self.noutputs:, self.nstates:] = other.C
        D[:self.noutputs, :self.ninputs] = self.D
        D[self.noutputs:, self.ninputs:] = other.D
        return StateSpace(A, B, C, D, dt)

    def __getitem__(
        self, key: tuple[SubsysIndex, SubsysIndex]
    ) -> "StateSpace[n_states, int, int]":
        """Array style access: ``sys[outputs, inputs]``."""
        if not isinstance(key, Sequence) or len(key) != 2:
            raise OSError("must provide indices of length 2 for state space")

        outdx = _process_subsys_index(key[0])
        inpdx = _process_subsys_index(key[1])

        return StateSpace(
            self.A, self.B[:, inpdx], self.C[outdx, :],
            self.D[outdx, :][:, inpdx], self.dt)

    # -- dynamics and output ------------------------------------------------

    def dynamics(
        self, t: float, x: F64["n_states"], u: F64["n_inputs"] | None = None
    ) -> F64["n_states"]:
        """The right hand side: dx/dt (or x[t+dt]) = A x + B u."""
        x_col = np.reshape(x, (-1, 1))  # force to a column in case matrix
        if np.size(x_col) != self.nstates:
            raise ValueError("len(x) must be equal to number of states")
        if u is None:
            return (self.A @ x_col).reshape((-1,))  # return as row vector
        else:  # received t, x, and u, ignore t
            u_col = np.reshape(u, (-1, 1))  # force to column in case matrix
            if np.size(u_col) != self.ninputs:
                raise ValueError("len(u) must be equal to number of inputs")
            return (self.A @ x_col).reshape((-1,)) \
                + (self.B @ u_col).reshape((-1,))  # return as row vector

    def output(
        self, t: float, x: F64["n_states"], u: F64["n_inputs"] | None = None
    ) -> F64["n_outputs"]:
        """The output: y = C x + D u."""
        x_col = np.reshape(x, (-1, 1))  # force to a column in case matrix
        if np.size(x_col) != self.nstates:
            raise ValueError("len(x) must be equal to number of states")

        if u is None:
            return (self.C @ x_col).reshape((-1,))  # return as row vector
        else:  # received t, x, and u, ignore t
            u_col = np.reshape(u, (-1, 1))  # force to a column in case matrix
            if np.size(u_col) != self.ninputs:
                raise ValueError("len(u) must be equal to number of inputs")
            return (self.C @ x_col).reshape((-1,)) \
                + (self.D @ u_col).reshape((-1,))  # return as row vector


def _process_frequency_response(
    sys: StateSpace[int, int, int],
    omega: complex | Arr[np.complex128, "n_freq"],
    out: Arr[np.complex128, "n_outputs n_inputs n_freq"],
    squeeze: bool | None = None,
) -> Any:
    """Apply the squeeze rules of ``sys(x)`` (control/lti.py)."""
    if np.asarray(omega).ndim < 1:
        # received a scalar x, squeeze down the array along last dim
        out2 = np.squeeze(out, axis=0)
        if squeeze is True:
            return np.squeeze(out2)
        elif squeeze is None and sys.issiso():
            return out2[0][0]
        elif squeeze is False or squeeze is None:
            return out2
        else:
            raise ValueError("unknown squeeze value")

    if squeeze is True:
        return np.squeeze(out)
    elif squeeze is None and sys.issiso():
        return out[0][0]
    elif squeeze is False or squeeze is None:
        return out
    else:
        raise ValueError("unknown squeeze value")


def ss(
    A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike, dt: Timebase = 0
) -> StateSpace[int, int, int]:
    """Create a system from array-likes, normalising them to 2-D matrices.

    The matrix normalisation of ``StateSpace.__init__``: 1-D ``B`` and
    ``C`` become a column and a row when their length is the state count,
    a scalar zero ``D`` is broadcast, and a static gain gets empty ``A``,
    ``B`` and ``C``.
    """
    # Convert all matrices to standard form (sizes checked later)
    A_m = _ssmatrix(A, square=True, name="A")
    B_m = _ssmatrix(
        B, axis=0 if np.asarray(B).ndim == 1 and np.size(B) == A_m.shape[0]
        else 1, name="B")
    C_m = _ssmatrix(
        C, axis=1 if np.asarray(C).ndim == 1 and np.size(C) == A_m.shape[0]
        else 0, name="C")
    if np.isscalar(D) and D == 0 and B_m.shape[1] > 0 and C_m.shape[0] > 0:
        # If D is a scalar zero, broadcast it to the proper size
        D = np.zeros((C_m.shape[0], B_m.shape[1]))
    D_m = _ssmatrix(D, name="D")

    # If only direct term is present, adjust sizes of C and D if needed
    if D_m.size > 0 and B_m.size == 0:
        B_m = np.zeros((0, D_m.shape[1]))
    if D_m.size > 0 and C_m.size == 0:
        C_m = np.zeros((D_m.shape[0], 0))

    # Reset shapes if the system is static
    if A_m.size == 0:
        A_m = A_m.reshape((0, 0))
        B_m = B_m.reshape((0, D_m.shape[1]))
        C_m = C_m.reshape((D_m.shape[0], 0))

    return StateSpace(A_m, B_m, C_m, D_m, dt)
