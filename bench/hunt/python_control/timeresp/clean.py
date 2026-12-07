"""Time responses of MIMO state-space systems, extracted from python-control.

Upstream: python-control main (commit bfe9380), file ``control/timeresp.py``:

* ``TimeResponseData.__init__`` (280-452) and its ``outputs``, ``states``
  and ``inputs`` properties (528-611), without signal labels;
* ``_check_convert_array`` (811-916);
* ``forced_response`` (920-1262), state-space systems only: the body up to
  the result arrays is ``_forced_response_arrays``, and
  ``forced_response`` wraps them in a ``TimeResponseData``;
* ``_process_time_response`` (1266-1331), the squeeze rules;
* ``step_response`` (1334-1531), ``initial_response`` (1765-1889) and
  ``impulse_response`` (1892-2093) for one system and a given time vector.

``step_response`` and ``impulse_response`` call ``forced_response`` once
per input upstream and read ``response.y`` and ``response.x`` back. Here
they call ``_forced_response_arrays``, so the ``(n_outputs, n_steps)`` and
``(n_states, n_steps)`` results keep their sizes on the way into the
``(n_outputs, n_inputs, n_steps)`` arrays.

numpy-only replacements for scipy routines:

* ``scipy.linalg.expm`` -> ``expm`` (Pade 13 scaling and squaring);
* ``scipy.signal.dlsim`` -> ``_dlsim`` (state-space input, a given ``t``).

Left out: transfer functions and nonlinear systems, lists of systems, the
default time vector, ``interpolate=True``, labels, plotting, ``step_info``.
"""

from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import ArrayLike

from numty import F64

n_states = TypeVar("n_states", bound=int, covariant=True)
n_inputs = TypeVar("n_inputs", bound=int, covariant=True)
n_outputs = TypeVar("n_outputs", bound=int, covariant=True)
n_steps = TypeVar("n_steps", bound=int)
n_out = TypeVar("n_out", bound=int)

Timebase = float | bool | None
AnyF64 = np.ndarray[Any, np.dtype[np.float64]]
LegalShape = tuple[int | str, ...]


class StateSpace(Generic[n_states, n_inputs, n_outputs]):
    """The four matrices and the timebase (the system class is statesp's)."""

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
        self.ninputs = B.shape[1]
        self.noutputs = C.shape[0]

    def issiso(self) -> bool:
        return self.ninputs == 1 and self.noutputs == 1

    def isctime(self, strict: bool = False) -> bool:
        if self.dt is None:
            return not strict
        return self.dt == 0

    def isdtime(self, strict: bool = False) -> bool:
        if self.dt is None:
            return not strict
        return self.dt is True or self.dt > 0


# ---------------------------------------------------------------------------
# numpy stand-ins for scipy.linalg.expm and scipy.signal.dlsim
# ---------------------------------------------------------------------------

_PADE13 = (64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
           1187353796428800.0, 129060195264000.0, 10559470521600.0,
           670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
           960960.0, 16380.0, 182.0, 1.0)


def expm(A: F64["k k"]) -> F64["k k"]:
    """Matrix exponential (stand-in for scipy.linalg.expm)."""
    b = _PADE13
    norm = float(np.linalg.norm(A, 1))
    s = 0
    if norm > 5.371920351148152:
        s = int(np.ceil(np.log2(norm / 5.371920351148152)))
    As = A / 2.0**s
    ident = np.eye(A.shape[0])
    A2 = As @ As
    A4 = A2 @ A2
    A6 = A4 @ A2
    U = As @ (A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2)
              + b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * ident)
    V = (A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2)
         + b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * ident)
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return R


def _dlsim(
    A: F64["n_states n_states"],
    B: F64["n_states n_inputs"],
    C: F64["n_outputs n_states"],
    D: F64["n_outputs n_inputs"],
    sys_dt: float,
    u: F64["n_steps n_inputs"],
    t: F64["n_steps"],
    x0: F64["n_states"],
) -> tuple[F64["n_out"], F64["n_out n_outputs"], F64["n_out n_states"]]:
    """scipy.signal.dlsim((A, B, C, D, dt), u, t, x0).

    The output has ``n_out = floor(t[-1] / dt) + 1`` samples, one every
    ``dt``; the input is interpolated linearly at those times.
    """
    stoptime = float(t[-1])
    out_samples = int(np.floor(stoptime / sys_dt)) + 1

    # Pre-build output arrays
    xout = np.zeros((out_samples, A.shape[0]))
    yout = np.zeros((out_samples, C.shape[0]))
    tout = np.linspace(0.0, stoptime, num=out_samples)

    # Check initial condition
    xout[0, :] = x0

    # Pre-interpolate inputs into the desired time steps
    u_dt = np.zeros((out_samples, B.shape[1]))
    for j in range(B.shape[1]):
        u_dt[:, j] = np.interp(tout, t, u[:, j])

    # Simulate the system
    for i in range(0, out_samples - 1):
        xout[i+1, :] = (np.dot(A, xout[i, :]) +
                        np.dot(B, u_dt[i, :]))
        yout[i, :] = (np.dot(C, xout[i, :]) +
                      np.dot(D, u_dt[i, :]))

    # Last point
    yout[out_samples-1, :] = (np.dot(C, xout[out_samples-1, :]) +
                              np.dot(D, u_dt[out_samples-1, :]))

    return tout, yout, xout


# ---------------------------------------------------------------------------
# TimeResponseData and the squeeze rules
# ---------------------------------------------------------------------------

def _process_time_response(
    signal: AnyF64, issiso: bool = False, transpose: bool | None = None,
    squeeze: bool | None = None,
) -> AnyF64:
    """Process time response signals.

    ``signal`` is indexed by output, input (optional) and time. With
    ``squeeze=True`` every length-1 axis is dropped; with ``None`` the
    output (and input) axes are dropped for a SISO system; with ``False``
    the array is returned as it is. ``transpose`` moves time to the front.
    The rank of the result depends on these flags and on the data.
    """
    # Figure out whether and how to squeeze output data
    if squeeze is True:
        signal = np.squeeze(signal)
    elif squeeze is False:
        pass
    elif squeeze is None:
        if issiso:
            if signal.ndim == 3:
                signal = signal[0][0]   # remove input and output
            else:
                signal = signal[0]      # remove input
    else:
        raise ValueError("Unknown squeeze value")

    # See if we need to transpose the data back into MATLAB form
    if transpose:
        # For signals, put the last index (time) into the first slot
        signal = np.transpose(signal, np.roll(range(signal.ndim), 1))

    # Return output
    return signal


class TimeResponseData:
    """Input/output system time response data.

    ``t`` is ``(n_steps,)``. ``y``, ``x`` and ``u`` are indexed by signal
    and time, ``(n_signals, n_steps)``, or by signal, trace and time,
    ``(n_signals, n_traces, n_steps)``, for a multi-trace response (step or
    impulse response of a multi-input system).
    """

    x: AnyF64 | None
    u: AnyF64 | None

    def __init__(
        self,
        time: F64["n_steps"],
        outputs: AnyF64,
        states: AnyF64 | None = None,
        inputs: AnyF64 | None = None,
        issiso: bool | None = None,
        transpose: bool = False,
        return_x: bool = False,
        squeeze: bool | None = None,
        multi_trace: bool = False,
    ) -> None:
        #
        # Process and store the basic input/output elements
        #

        # Time vector
        self.t = np.atleast_1d(time)
        if self.t.ndim != 1:
            raise ValueError("Time vector must be 1D array")

        # Output vector (and number of traces)
        self.y: AnyF64 = np.array(outputs)

        if self.y.ndim == 3:
            multi_trace = True
            self.noutputs = self.y.shape[0]
            self.ntraces = self.y.shape[1]

        elif multi_trace and self.y.ndim == 2:
            self.noutputs = 1
            self.ntraces = self.y.shape[0]

        elif not multi_trace and self.y.ndim == 2:
            self.noutputs = self.y.shape[0]
            self.ntraces = 0        # single trace

        elif not multi_trace and self.y.ndim == 1:
            self.noutputs = 1
            self.ntraces = 0        # single trace

            # Reshape the data to be 2D for consistency
            self.y = self.y.reshape(self.noutputs, -1)

        else:
            raise ValueError("Output vector is the wrong shape")

        # Make sure time dimension of output is the right length
        if self.t.shape[-1] != self.y.shape[-1]:
            raise ValueError("Output vector does not match time vector")

        # State vector
        if states is None:
            self.x = None
            self.nstates = 0
        else:
            self.x = np.array(states)
            self.nstates = self.x.shape[0]

            # Make sure the shape is OK
            if multi_trace and \
               (self.x.ndim != 3 or self.x.shape[1] != self.ntraces) or \
               not multi_trace and self.x.ndim != 2:
                raise ValueError("State vector is the wrong shape")

            # Make sure time dimension of state is the right length
            if self.t.shape[-1] != self.x.shape[-1]:
                raise ValueError("State vector does not match time vector")

        # Input vector (optional)
        if inputs is None:
            self.u = None
            self.ninputs = 0

        else:
            self.u = np.array(inputs)

            # Make sure the shape is OK and figure out the nuumber of inputs
            if multi_trace and self.u.ndim == 3 and \
               self.u.shape[1] == self.ntraces:
                self.ninputs = self.u.shape[0]

            elif multi_trace and self.u.ndim == 2 and \
                 self.u.shape[0] == self.ntraces:
                self.ninputs = 1

            elif not multi_trace and self.u.ndim == 2 and \
                 self.ntraces == 0:
                self.ninputs = self.u.shape[0]

            elif not multi_trace and self.u.ndim == 1:
                self.ninputs = 1

                # Reshape the data to be 2D for consistency
                self.u = self.u.reshape(self.ninputs, -1)

            else:
                raise ValueError("Input vector is the wrong shape")

            # Make sure time dimension of output is the right length
            if self.t.shape[-1] != self.u.shape[-1]:
                raise ValueError("Input vector does not match time vector")

        # Figure out if the system is SISO
        if issiso is None:
            # Figure out based on the data
            if self.ninputs == 1:
                issiso = (self.noutputs == 1)
            elif self.ninputs > 1:
                issiso = False
            else:
                # Missing input data => can't resolve
                raise ValueError("Can't determine if system is SISO")
        elif issiso is True and (self.ninputs > 1 or self.noutputs > 1):
            raise ValueError("Keyword `issiso` does not match data")

        # Set the value to be used for future processing
        self.issiso = issiso

        # Keep track of whether to squeeze inputs, outputs, and states
        if not (squeeze is True or squeeze is None or squeeze is False):
            raise ValueError("Unknown squeeze value")
        self.squeeze = squeeze

        # Keep track of whether to transpose for MATLAB/scipy.signal
        self.transpose = transpose

        # Store legacy keyword values (only needed for legacy interface)
        self.return_x = return_x

    @property
    def time(self) -> AnyF64:
        return self.t

    @property
    def outputs(self) -> AnyF64:
        """Time response output vector, after the squeeze rules."""
        return _process_time_response(
            self.y, issiso=self.issiso,
            transpose=self.transpose, squeeze=self.squeeze)

    @property
    def states(self) -> AnyF64 | None:
        """Time response state vector, after the squeeze rules."""
        if self.x is None:
            return None
        x = _process_time_response(
            self.x, transpose=self.transpose,
            squeeze=self.squeeze, issiso=False)

        # Special processing for SISO case: always retain state index
        if self.issiso and self.ntraces == 1 and x.ndim == 3 and \
             self.squeeze is not False:
            x = x[:, 0, :]
        return x

    @property
    def inputs(self) -> AnyF64 | None:
        """Time response input vector, after the squeeze rules."""
        if self.u is None:
            return None
        return _process_time_response(
            self.u, issiso=self.issiso,
            transpose=self.transpose, squeeze=self.squeeze)


# ---------------------------------------------------------------------------
# forced_response
# ---------------------------------------------------------------------------

def _check_convert_array(
    in_obj: ArrayLike, legal_shapes: list[LegalShape], err_msg_start: str,
    squeeze: bool = False, transpose: bool = False,
) -> AnyF64:
    """Convert to an array and check it against a list of legal shapes.

    A legal shape is a tuple of ints, with ``'any'`` for an axis of any
    length. A scalar is broadcast to the first legal shape without
    ``'any'``. With ``squeeze`` the result has its length-1 axes removed
    (but is at least 1-D), so its rank depends on the data.
    """
    # convert nearly everything to an array.
    out_array = np.asarray(in_obj)
    if (transpose):
        out_array = np.transpose(out_array)

    # Test element data type, elements must be numbers
    legal_kinds = set(("i", "f", "c"))  # integer, float, complex
    if out_array.dtype.kind not in legal_kinds:
        err_msg = "Wrong element data type: '{d}'. Array elements " \
                  "must be numbers.".format(d=str(out_array.dtype))
        raise TypeError(err_msg_start + err_msg)

    # If array is zero dimensional (in_obj is scalar):
    # create array with legal shape filled with the original value.
    if out_array.ndim == 0:
        for s_legal in legal_shapes:
            # search for shape that does not contain the special symbol any.
            if "any" in s_legal:
                continue
            the_val = out_array[()]
            out_array = np.empty(s_legal, 'd')
            out_array.fill(the_val)
            break

    # Test shape
    def shape_matches(s_legal: LegalShape, s_actual: tuple[int, ...]) -> bool:
        """Test if two shape tuples match"""
        # Array must have required number of dimensions
        if len(s_legal) != len(s_actual):
            return False
        # All dimensions must contain required number of elements. Joker: "all"
        for n_legal, n_actual in zip(s_legal, s_actual):
            if n_legal == "any":
                continue
            if n_legal != n_actual:
                return False
        return True

    # Iterate over legal shapes, and see if any matches out_array's shape.
    for s_legal in legal_shapes:
        if shape_matches(s_legal, out_array.shape):
            break
    else:
        legal_shape_str = " or ".join([str(s) for s in legal_shapes])
        err_msg = "Wrong shape (rows, columns): {a}. Expected: {e}." \
                  .format(e=legal_shape_str, a=str(out_array.shape))
        raise ValueError(err_msg_start + err_msg)

    # Convert shape
    if squeeze:
        out_array = np.squeeze(out_array)
        # We don't want zero dimensional arrays
        if out_array.shape == tuple():
            out_array = out_array.reshape((1,))

    return out_array


def _forced_response_arrays(
    sys: StateSpace[n_states, n_inputs, n_outputs],
    T: ArrayLike | None = None,
    U: ArrayLike = 0.,
    X0: ArrayLike = 0.,
    transpose: bool = False,
) -> tuple[
    F64["n_steps"], F64["n_outputs n_steps"], F64["n_states n_steps"],
    F64["n_inputs n_steps"],
]:
    """The arrays of ``forced_response``: time, outputs, states, inputs.

    ``T`` is ``(n_steps,)`` (or ``(1, n_steps)``), ``U`` is
    ``(n_inputs, n_steps)`` (``(n_steps,)`` is accepted for one input) or
    a scalar, ``X0`` is ``(n_states,)`` or a scalar. With ``transpose``
    the inputs are indexed by time first. ``n_steps`` is the number of
    time points, taken from ``T`` (or from ``U`` when ``T`` is None).
    """
    A, B, C, D = sys.A, sys.B, sys.C, sys.D
    # d_type = A.dtype
    n_states = A.shape[0]
    n_inputs = B.shape[1]
    n_outputs = C.shape[0]

    # Convert inputs to numpy arrays for easier shape checking
    U_in = np.asarray(U)
    T_in = None if T is None else np.asarray(T)

    # Set and/or check time vector in discrete-time case
    if sys.isdtime():
        if T_in is None:
            if U_in.ndim == 0 and U_in == 0.:
                raise ValueError('Parameters `T` and `U` can\'t both be '
                                 'zero for discrete-time simulation')
            # Set T to equally spaced samples with same length as U
            if U_in.ndim == 1:
                n_first = U_in.shape[0]
            else:
                n_first = U_in.shape[1]
            dt_first = 1. if sys.dt in [True, None] else sys.dt
            T_in = np.array(range(n_first)) * dt_first
        else:
            if U_in.ndim == 0:
                U_in = np.full((n_inputs, T_in.shape[0]), U_in)
    else:
        if T_in is None:
            raise ValueError('Parameter `T` is mandatory for continuous '
                             'time systems.')

    # Test if T has shape (n,) or (1, n);
    T_arr: F64["n_steps"] = _check_convert_array(
        T_in, [('any',), (1, 'any')], 'Parameter `T`: ',
        squeeze=True, transpose=transpose)

    n_steps = T_arr.shape[0]            # number of simulation steps

    # equally spaced also implies strictly monotonic increase,
    dt = float((T_arr[-1] - T_arr[0]) / (n_steps - 1))
    if not np.allclose(np.diff(T_arr), dt):
        raise ValueError("Parameter `T`: time values must be equally "
                         "spaced.")

    # create X0 if not given, test if X0 has correct shape
    X0_arr: F64["n_states"] = _check_convert_array(
        X0, [(n_states,), (n_states, 1)], 'Parameter `X0`: ', squeeze=True)

    # test if U has correct shape and type
    legal_shapes: list[LegalShape] = \
        [(n_steps,), (1, n_steps)] if n_inputs == 1 else [(n_inputs, n_steps)]
    U_chk = _check_convert_array(U_in, legal_shapes,
                                 'Parameter `U`: ', squeeze=False,
                                 transpose=transpose)
    # convert 1D array to 2D array with only one row
    # NUMTY: a 1-D U is only legal when n_inputs == 1 (see legal_shapes), so
    # the (1, n_steps) row is (n_inputs, n_steps); no test of n_inputs == 1
    # holds at this line, so numty does not read n_inputs as 1 here.
    U_arr: F64["n_inputs n_steps"] = (
        U_chk.reshape(1, -1) if U_chk.ndim == 1 else U_chk)  # type: ignore[assignment]

    xout = np.zeros((n_states, n_steps))
    xout[:, 0] = X0_arr
    yout = np.zeros((n_outputs, n_steps))

    # Separate out the discrete and continuous-time cases
    if sys.isctime(strict=True):
        # Solve the differential equation, copied from scipy.signal.ltisys.

        # Faster algorithm if U is zero
        if np.all(U_arr == 0):
            # Solve using matrix exponential
            expAdt = expm(A * dt)
            for i in range(1, n_steps):
                xout[:, i] = expAdt @ xout[:, i-1]
            yout = C @ xout

        # General algorithm that interpolates U in between output points
        else:
            # Algorithm: to integrate from time 0 to time dt, with linear
            # interpolation between inputs u(0) = u0 and u(dt) = u1, we solve
            #   xdot = A x + B u,        x(0) = x0
            #   udot = (u1 - u0) / dt,   u(0) = u0.
            #
            # Solution is
            #   [ x(dt) ]       [ A*dt  B*dt  0 ] [  x0   ]
            #   [ u(dt) ] = exp [  0     0    I ] [  u0   ]
            #   [u1 - u0]       [  0     0    0 ] [u1 - u0]

            M = np.block([[A * dt, B * dt, np.zeros((n_states, n_inputs))],
                          [np.zeros((n_inputs, n_states + n_inputs)),
                           np.identity(n_inputs)],
                          [np.zeros((n_inputs, n_states + 2 * n_inputs))]])
            expM = expm(M)
            Ad = expM[:n_states, :n_states]
            Bd1 = expM[:n_states, n_states+n_inputs:]
            Bd0 = expM[:n_states, n_states:n_states + n_inputs] - Bd1

            for i in range(1, n_steps):
                xout[:, i] = (Ad @ xout[:, i-1]
                              + Bd0 @ U_arr[:, i-1] + Bd1 @ U_arr[:, i])
            yout = C @ xout + D @ U_arr
        tout = T_arr

    else:
        # Discrete type system => use SciPy signal processing toolbox

        # sp.signal.dlsim assumes T[0] == 0
        spT = T_arr - T_arr[0]

        if sys.dt is not True and sys.dt is not None:
            # Make sure that the time increment is a multiple of sampling time

            # First make sure that time increment is bigger than sampling time
            # (with allowance for small precision errors)
            if dt < sys.dt and not np.isclose(dt, sys.dt):
                raise ValueError("Time steps `T` must match sampling time")

            # Now check to make sure it is a multiple (with check against
            # sys.dt because floating point mod can have small errors
            if not (np.isclose(dt % sys.dt, 0) or
                    np.isclose(dt % sys.dt, sys.dt)):
                raise ValueError("Time steps `T` must be multiples of "
                                 "sampling time")
            sys_dt = float(sys.dt)

            # sp.signal.dlsim returns not enough samples if
            # T[-1] - T[0] < sys_dt * decimation * (n_steps - 1)
            # due to rounding errors.
            # https://github.com/scipyscipy/blob/v1.6.1/scipy/signal/ltisys.py#L3462
            scipy_out_samples = int(np.floor(spT[-1] / sys_dt)) + 1
            if scipy_out_samples < n_steps:
                # parantheses: order of evaluation is important
                spT[-1] = spT[-1] * (n_steps / (spT[-1] / sys_dt + 1))

        else:
            sys_dt = dt         # For unspecified sampling time, use time incr

        # Discrete time simulation using signal processing toolbox
        tout_d, yout_d, xout_d = _dlsim(
            A, B, C, D, sys_dt, np.transpose(U_arr), spT, X0_arr)
        tout_d = tout_d + T_arr[0]

        # If dt is different from sys.dt, resample the output
        inc = int(round(dt / sys_dt))
        tout = T_arr            # Return exact list of time steps
        yout_s: F64["n_steps n_outputs"] = yout_d[::inc, :]
        xout_s: F64["n_steps n_states"] = xout_d[::inc, :]

        # Transpose the output and state vectors to match local convention
        xout = np.transpose(xout_s)
        yout = np.transpose(yout_s)

    return tout, yout, xout, U_arr


def forced_response(
    sys: StateSpace[n_states, n_inputs, n_outputs],
    T: ArrayLike | None = None,
    U: ArrayLike = 0.,
    X0: ArrayLike = 0.,
    transpose: bool = False,
    return_x: bool = False,
    squeeze: bool | None = None,
) -> TimeResponseData:
    """Compute the output of a linear system given the input."""
    tout, yout, xout, U_arr = _forced_response_arrays(sys, T, U, X0, transpose)
    return TimeResponseData(
        tout, yout, xout, U_arr, issiso=sys.issiso(),
        transpose=transpose, return_x=return_x, squeeze=squeeze)


# ---------------------------------------------------------------------------
# step, initial and impulse responses
# ---------------------------------------------------------------------------

def step_response(
    sys: StateSpace[n_states, n_inputs, n_outputs],
    T: ArrayLike,
    X0: ArrayLike = 0.,
    input: int | None = None,
    output: int | None = None,
    transpose: bool = False,
    return_x: bool = False,
    squeeze: bool | None = None,
) -> TimeResponseData:
    """Step response: one trace per input, ``(n_outputs, n_inputs, n_steps)``.

    With ``input`` (``output``) given, only that input (output) is kept
    and its axis has length 1.
    """
    T_arr: F64["n_steps"] = np.atleast_1d(T).reshape(-1)
    if T_arr.ndim != 1 and len(T_arr) < 2:
        raise ValueError("invalid value of T for this type of system")

    # Set up arrays to handle the output
    ninputs = sys.ninputs if input is None else 1
    noutputs = sys.noutputs if output is None else 1
    yout = np.empty((noutputs, ninputs, T_arr.size))
    xout = np.empty((sys.nstates, ninputs, T_arr.size))
    uout = np.empty((ninputs, ninputs, T_arr.size))

    # Simulate the response for each input
    for i in range(sys.ninputs):
        # If input keyword was specified, only simulate for that input
        if isinstance(input, int) and i != input:
            continue

        # Create a set of single inputs system for simulation
        U = np.zeros((sys.ninputs, T_arr.size))
        U[i, :] = np.ones_like(T_arr)

        _, y_c, x_c, _ = _forced_response_arrays(sys, T_arr, U, X0)
        # NUMTY: the call chooses its own n_steps (T_arr goes in as
        # ArrayLike); the time axis is T_arr's.
        y: F64["n_outputs n_steps"] = y_c  # type: ignore[assignment]
        x: F64["n_states n_steps"] = x_c  # type: ignore[assignment]
        inpidx = i if input is None else 0
        yout[:, inpidx, :] = y if output is None else y[output]
        xout[:, inpidx, :] = x
        uout[:, inpidx, :] = U if input is None else U[i]

    # Figure out if the system is SISO or not
    issiso = sys.issiso() or (input is not None and output is not None)

    return TimeResponseData(
        T_arr, yout, xout, uout, issiso=issiso,
        transpose=transpose, return_x=return_x, squeeze=squeeze)


def initial_response(
    sys: StateSpace[n_states, n_inputs, n_outputs],
    T: ArrayLike,
    X0: ArrayLike = 0,
    output: int | None = None,
    transpose: bool = False,
    return_x: bool = False,
    squeeze: bool | None = None,
) -> TimeResponseData:
    """Response to the initial state X0 with zero input."""
    T_arr: F64["n_steps"] = np.atleast_1d(T).reshape(-1)
    if T_arr.ndim != 1 and len(T_arr) < 2:
        raise ValueError("invalid value of T for this type of system")

    # Compute the forced response
    tout, y, x, _ = _forced_response_arrays(sys, T_arr, 0, X0)

    # Figure out if the system is SISO or not
    issiso = sys.issiso() or output is not None

    # Select only the given output, if any
    yout = y if output is None else y[output]

    # Store the response without an input
    return TimeResponseData(
        tout, yout, x, None, issiso=issiso,
        transpose=transpose, return_x=return_x, squeeze=squeeze)


def impulse_response(
    sys: StateSpace[n_states, n_inputs, n_outputs],
    T: ArrayLike,
    input: int | None = None,
    output: int | None = None,
    transpose: bool = False,
    return_x: bool = False,
    squeeze: bool | None = None,
) -> TimeResponseData:
    """Impulse response: one trace per input, ``(n_outputs, n_inputs, n_steps)``.

    For a continuous-time system the impulse is applied as the initial
    state ``B[:, i]``; for a discrete-time one as a pulse of area 1 in the
    first sample.
    """
    T_arr: F64["n_steps"] = np.atleast_1d(T).reshape(-1)
    if T_arr.ndim != 1 and len(T_arr) < 2:
        raise ValueError("invalid value of T for this type of system")

    # Set up arrays to handle the output
    ninputs = sys.ninputs if input is None else 1
    noutputs = sys.noutputs if output is None else 1
    yout = np.empty((noutputs, ninputs, np.asarray(T_arr).size))
    xout = np.empty((sys.nstates, ninputs, np.asarray(T_arr).size))
    # upstream: np.full(..., None), an object array; every entry is set below
    uout = np.empty((ninputs, ninputs, np.asarray(T_arr).size))

    # Simulate the response for each input
    for i in range(sys.ninputs):
        # If input keyword was specified, only handle that case
        if isinstance(input, int) and i != input:
            continue

        #
        # Compute new X0 that contains the impulse
        #
        # We can't put the impulse into U because there is no numerical
        # representation for it (infinitesimally short, infinitely high).
        # See also: https://www.mathworks.com/support/tech-notes/1900/1901.html
        #
        U = np.zeros((sys.ninputs, T_arr.size))
        if sys.isctime():
            X0: ArrayLike = sys.B[:, i]
        else:
            X0 = 0
            U[i, 0] = 1./float(sys.dt or 1.)    # unit area impulse

        # Simulate the impulse response fo this input
        _, y_c, x_c, _ = _forced_response_arrays(sys, T_arr, U, X0)
        # NUMTY: the call chooses its own n_steps (T_arr goes in as
        # ArrayLike); the time axis is T_arr's.
        y: F64["n_outputs n_steps"] = y_c  # type: ignore[assignment]
        x: F64["n_states n_steps"] = x_c  # type: ignore[assignment]

        # Store the output and input data
        inpidx = i if input is None else 0
        yout[:, inpidx, :] = y if output is None else y[output]
        xout[:, inpidx, :] = x
        uout[:, inpidx, :] = U if input is None else U[i]

    # Figure out if the system is SISO or not
    issiso = sys.issiso() or (input is not None and output is not None)

    return TimeResponseData(
        T_arr, yout, xout, uout, issiso=issiso,
        transpose=transpose, return_x=return_x, squeeze=squeeze)
