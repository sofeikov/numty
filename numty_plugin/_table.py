"""_table.py — the exact-fullname table of the numpy functions numty solves.

_hooks.py dispatches a numpy function call through _NUMPY_FUNCTION_HOOKS.
Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

from mypy.plugin import FunctionContext
from mypy.types import Type

from ._reshape import (
    expand_dims_function_hook, matrix_transpose_function_hook, moveaxis_function_hook, permute_dims_function_hook,
    reshape_function_hook, rollaxis_function_hook, squeeze_function_hook, swapaxes_function_hook,
    transpose_function_hook,
)
from ._builders import (
    ascontiguousarray_function_hook, column_stack_function_hook, copy_function_hook,
    dstack_function_hook, full_function_hook, hstack_function_hook, like_function_hook,
    tri_function_hook, vstack_function_hook, zeros_like_hook,
)
from ._joins import (
    block_function_hook, concatenate_function_hook, ix_function_hook, set_op_function_hook, stack_function_hook,
)
from ._arange import arange_function_hook, linspace_hook
from ._einsum import einsum_function_hook
from ._linalg import (
    cross_function_hook, linalg_cross_function_hook, linalg_function_hook, poly_function_hook, roots_function_hook,
)
from ._reductions import (
    allany_function_hook, arg_function_hook, average_function_hook, cumsum_function_hook,
    cumulative_function_hook, display_first_hook,
    diff_function_hook, percentile_function_hook, ravel_function_hook,
    reduction_function_hook,
)
from ._random import RNG_METHODS, legacy_rand_hook, rng_method_hook
from ._matmul import (
    dot_function_hook, inner_function_hook, kron_function_hook, matmul_hook, tensordot_function_hook,
    vdot_function_hook,
)
from ._ops import (
    argwhere_function_hook, array_split_function_hook, atleast_function_hook,
    bincount_function_hook, convolve_function_hook, correlate_function_hook,
    count_nonzero_function_hook, flip_function_hook, fliplr_function_hook,
    flipud_function_hook, gradient_function_hook,
    isin_function_hook, nonzero_function_hook, pad_function_hook, repeat_function_hook, roll_function_hook,
    rot90_function_hook, searchsorted_function_hook, sliding_window_view_function_hook, split_function_hook,
    tile_function_hook, trace_function_hook, tril_function_hook, unique_function_hook,
)
from ._matrix import (
    corrcoef_function_hook, cov_function_hook, diag_function_hook, diagflat_function_hook, diagonal_function_hook,
    eye_function_hook,
    identity_function_hook, linalg_diagonal_function_hook, linalg_outer_function_hook, linalg_trace_function_hook,
    linalg_tensorinv_function_hook, multi_dot_function_hook, outer_function_hook, vander_function_hook,
)
from ._broadcast import (
    angle_function_hook, broadcast_arrays_function_hook, broadcast_shapes_function_hook,
    broadcast_to_function_hook, clip_function_hook, i0_function_hook, isclose_function_hook,
    real_if_close_function_hook, round_function_hook, choose_function_hook, select_function_hook,
    ufunc_function_hook, where_function_hook,
)
from ._arrays import asarray_function_hook
from ._fft import (
    fft2_function_hook, fft_function_hook, fftfreq_function_hook, fftn_function_hook, fftshift_function_hook,
    irfft2_function_hook, irfft_function_hook, irfftn_function_hook, rfft2_function_hook, rfft_function_hook,
    rfftn_function_hook,
)
from ._interp import (
    digitize_function_hook, histogram2d_function_hook, histogram_bin_edges_function_hook, histogram_function_hook,
    histogramdd_function_hook, interp_function_hook, piecewise_function_hook, trapezoid_function_hook,
    unwrap_function_hook,
)
from ._shaped import (
    append_function_hook, delete_function_hook, insert_function_hook,
    as_strided_function_hook, diag_indices_from_function_hook, diag_indices_function_hook, ediff1d_function_hook,
    fill_diagonal_function_hook,
    fromiter_function_hook, indices_function_hook, lexsort_function_hook, mask_size_function_hook,
    put_along_axis_function_hook,
    meshgrid_function_hook, packbits_function_hook, put_function_hook, ravel_multi_index_function_hook,
    resize_function_hook,
    shape_function_hook, sort_complex_function_hook, tril_indices_from_function_hook, tril_indices_function_hook,
    unpackbits_function_hook, unravel_index_function_hook, unstack_function_hook, window_function_hook,
)
from ._poly import (
    polyadd_function_hook, polyder_function_hook, polyfit_function_hook, polyint_function_hook, polyval_function_hook,
)
from ._apply import apply_along_axis_function_hook
from ._indexing import (
    compress_function_hook, copyto_function_hook, extract_function_hook, flatnonzero_mask_hook,
    take_along_axis_function_hook, take_function_hook, trim_zeros_function_hook, unique_values_function_hook,
)


def _numpy_function_hooks() -> dict[str, Callable[[FunctionContext], Type]]:
    """Exact fullname -> hook for the numpy functions numty solves.

    mypy reports a re-exported function under its defining module
    (np.sum is numpy._core.fromnumeric.sum), so the keys are those
    canonical names; a stub alias assignment (`concat = concatenate` in
    numpy/__init__.pyi) is reported under its own name, numpy.concat.
    Matching on the name tail instead would also catch same-named twins
    with different semantics: numpy.ma (MaskedArray results),
    numpy.emath / numpy.lib.scimath (complex results), numpy.matlib
    (matrix results), numpy.char / numpy.strings and numpy.rec. Those
    keep their stub return types. numpy.linalg.outer (1-D only, where
    np.outer ravels) has a hook of its own.
    """
    by_module: dict[str, dict[str, Callable[[FunctionContext], Type]]] = {
        "numpy._core.einsumfunc": {"einsum": einsum_function_hook},
        "numpy._core._asarray": {
            # asanyarray with flags.
            "require": asarray_function_hook,
        },
        "numpy._core.fromnumeric": {
            "choose": choose_function_hook,
            "put": put_function_hook,
            "shape": shape_function_hook,
            "compress": compress_function_hook,
            "resize": resize_function_hook,
            "round": round_function_hook,
            "around": round_function_hook,
            "all": partial(allany_function_hook, op="all"),
            "any": partial(allany_function_hook, op="any"),
            "amax": partial(reduction_function_hook, op="amax"),
            "amin": partial(reduction_function_hook, op="amin"),
            "clip": clip_function_hook,
            "cumprod": partial(cumsum_function_hook, op="cumprod"),
            "cumsum": partial(cumsum_function_hook, op="cumsum"),
            "cumulative_prod": partial(cumulative_function_hook, op="cumulative_prod"),
            "cumulative_sum": cumulative_function_hook,
            "diagonal": diagonal_function_hook,
            "max": partial(reduction_function_hook, op="max"),
            "mean": partial(reduction_function_hook, op="mean"),
            "min": partial(reduction_function_hook, op="min"),
            "nonzero": nonzero_function_hook,
            "prod": partial(reduction_function_hook, op="prod"),
            "ptp": partial(reduction_function_hook, op="ptp"),
            "ravel": ravel_function_hook,
            "repeat": repeat_function_hook,
            "reshape": reshape_function_hook,
            "searchsorted": searchsorted_function_hook,
            "squeeze": squeeze_function_hook,
            "std": partial(reduction_function_hook, op="std"),
            "sum": partial(reduction_function_hook, op="sum"),
            "take": take_function_hook,
            "trace": trace_function_hook,
            "transpose": display_first_hook(transpose_function_hook),
            "swapaxes": swapaxes_function_hook,
            "matrix_transpose": matrix_transpose_function_hook,
            "var": partial(reduction_function_hook, op="var"),
            **{
                op: partial(arg_function_hook, op=op)
                for op in (
                    "argmax",
                    "argmin",
                    "argpartition",
                    "argsort",
                    "partition",
                    "sort",
                )
            },
        },
        "numpy._core.multiarray": {
            "putmask": partial(mask_size_function_hook, op="putmask"),
            "bincount": bincount_function_hook,
            "frombuffer": fromiter_function_hook,
            "fromiter": fromiter_function_hook,
            "packbits": packbits_function_hook,
            "unpackbits": unpackbits_function_hook,
            "arange": arange_function_hook,
            "array": asarray_function_hook,
            "asanyarray": asarray_function_hook,
            "asarray": asarray_function_hook,
            "ascontiguousarray": ascontiguousarray_function_hook,
            "asfortranarray": ascontiguousarray_function_hook,
            "concatenate": concatenate_function_hook,
            "copyto": copyto_function_hook,
            "dot": dot_function_hook,
            "empty": zeros_like_hook,
            "empty_like": like_function_hook,
            "inner": inner_function_hook,
            "lexsort": lexsort_function_hook,
            "ravel_multi_index": ravel_multi_index_function_hook,
            "unravel_index": unravel_index_function_hook,
            "vdot": vdot_function_hook,
            "where": where_function_hook,
            "zeros": zeros_like_hook,
        },
        "numpy._core.numeric": {
            "indices": indices_function_hook,
            "argwhere": argwhere_function_hook,
            "convolve": convolve_function_hook,
            "correlate": correlate_function_hook,
            "count_nonzero": count_nonzero_function_hook,
            "cross": cross_function_hook,
            "diagonal": diagonal_function_hook,
            "flatnonzero": flatnonzero_mask_hook,
            "full": full_function_hook,
            "full_like": like_function_hook,
            "identity": identity_function_hook,
            "isclose": isclose_function_hook,
            "ones": zeros_like_hook,
            "ones_like": like_function_hook,
            "outer": outer_function_hook,
            "roll": roll_function_hook,
            "moveaxis": moveaxis_function_hook,
            "rollaxis": rollaxis_function_hook,
            "swapaxes": swapaxes_function_hook,
            "matrix_transpose": matrix_transpose_function_hook,
            "tensordot": tensordot_function_hook,
            "trace": trace_function_hook,
            "zeros_like": like_function_hook,
        },
        "numpy._core.function_base": {
            "linspace": linspace_hook,
            "logspace": partial(linspace_hook, name="logspace"),
            "geomspace": partial(linspace_hook, name="geomspace"),
        },
        "numpy._core.shape_base": {
            "atleast_1d": partial(atleast_function_hook, rank=1),
            "atleast_2d": partial(atleast_function_hook, rank=2),
            "atleast_3d": partial(atleast_function_hook, rank=3),
            "block": block_function_hook,
            "hstack": hstack_function_hook,
            "stack": stack_function_hook,
            "vstack": vstack_function_hook,
            "unstack": unstack_function_hook,
        },
        "numpy.fft._pocketfft": {
            "fft": fft_function_hook,
            "fft2": fft2_function_hook,
            "fftn": fftn_function_hook,
            "ifft": fft_function_hook,
            "ifft2": fft2_function_hook,
            "ifftn": fftn_function_hook,
            "rfft": rfft_function_hook,
            "irfft": irfft_function_hook,
            "irfft2": irfft2_function_hook,
            "irfftn": irfftn_function_hook,
            "ihfft": partial(rfft_function_hook, op="ihfft"),
            "hfft": partial(irfft_function_hook, op="hfft"),
            "rfft2": rfft2_function_hook,
            "rfftn": rfftn_function_hook,
        },
        "numpy.fft._helper": {
            "fftshift": fftshift_function_hook,
            "ifftshift": partial(fftshift_function_hook, op="ifftshift"),
            "fftfreq": fftfreq_function_hook,
            "rfftfreq": partial(fftfreq_function_hook, op="rfftfreq"),
        },
        "numpy.lib._arraypad_impl": {"pad": pad_function_hook},
        "numpy.lib._index_tricks_impl": {
            "diag_indices": diag_indices_function_hook,
            "diag_indices_from": diag_indices_from_function_hook,
            "fill_diagonal": fill_diagonal_function_hook,
            "ix_": ix_function_hook,
        },
        "numpy.lib._arraysetops_impl": {
            "ediff1d": ediff1d_function_hook,
            "isin": isin_function_hook,
            "unique": unique_function_hook,
            "unique_values": unique_values_function_hook,
            **{op: partial(set_op_function_hook, op=op) for op in ("intersect1d", "setdiff1d", "setxor1d", "union1d")},
        },
        "numpy.lib._function_base_impl": {
            "place": partial(mask_size_function_hook, op="place"),
            # asarray with a finiteness check.
            "asarray_chkfinite": asarray_function_hook,
            "digitize": digitize_function_hook,
            "meshgrid": meshgrid_function_hook,
            **dict.fromkeys(("bartlett", "blackman", "hamming", "hanning", "kaiser"), window_function_hook),
            "angle": angle_function_hook,
            "average": average_function_hook,
            "copy": copy_function_hook,
            "corrcoef": corrcoef_function_hook,
            "cov": cov_function_hook,
            "diag": diag_function_hook,
            "interp": interp_function_hook,
            "piecewise": piecewise_function_hook,
            "select": select_function_hook,
            "extract": extract_function_hook,
            "trim_zeros": trim_zeros_function_hook,
            "diff": diff_function_hook,
            "flip": flip_function_hook,
            "gradient": gradient_function_hook,
            "median": partial(reduction_function_hook, op="median"),
            "percentile": percentile_function_hook,
            "quantile": percentile_function_hook,
            "rot90": rot90_function_hook,
            "append": append_function_hook,
            "insert": insert_function_hook,
            "delete": delete_function_hook,
            "sinc": partial(ufunc_function_hook, like="sin", integers="numpy.float64"),
            "i0": i0_function_hook,
            "trapezoid": trapezoid_function_hook,
            "unwrap": unwrap_function_hook,
            "sort_complex": sort_complex_function_hook,
        },
        "numpy.lib._histograms_impl": {
            "histogram": histogram_function_hook,
            "histogram_bin_edges": histogram_bin_edges_function_hook,
            "histogramdd": histogramdd_function_hook,
        },
        "numpy.lib._polynomial_impl": {
            "poly": poly_function_hook, "polyfit": polyfit_function_hook, "polyval": polyval_function_hook,
            "polyder": polyder_function_hook, "polyint": polyint_function_hook,
            "polyadd": partial(polyadd_function_hook, op="polyadd"),
            "polysub": partial(polyadd_function_hook, op="polysub"),
            "roots": roots_function_hook,
        },
        "numpy.lib._nanfunctions_impl": {
            "nanargmax": partial(arg_function_hook, op="nanargmax"),
            "nanargmin": partial(arg_function_hook, op="nanargmin"),
            "nancumprod": partial(cumsum_function_hook, op="nancumprod"),
            "nancumsum": partial(cumsum_function_hook, op="nancumsum"),
            "nanmax": partial(reduction_function_hook, op="nanmax"),
            "nanmean": partial(reduction_function_hook, op="nanmean"),
            "nanmedian": partial(reduction_function_hook, op="nanmedian"),
            "nanmin": partial(reduction_function_hook, op="nanmin"),
            "nanpercentile": percentile_function_hook,
            "nanprod": partial(reduction_function_hook, op="nanprod"),
            "nanquantile": percentile_function_hook,
            "nanstd": partial(reduction_function_hook, op="nanstd"),
            "nansum": partial(reduction_function_hook, op="nansum"),
            "nanvar": partial(reduction_function_hook, op="nanvar"),
        },
        "numpy.lib._shape_base_impl": {
            "apply_along_axis": apply_along_axis_function_hook,
            "array_split": array_split_function_hook,
            "column_stack": column_stack_function_hook,
            "dstack": dstack_function_hook,
            "expand_dims": expand_dims_function_hook,
            "kron": kron_function_hook,
            "split": split_function_hook,
            "vsplit": partial(split_function_hook, op="vsplit"),
            "hsplit": partial(split_function_hook, op="hsplit"),
            "dsplit": partial(split_function_hook, op="dsplit"),
            "take_along_axis": take_along_axis_function_hook,
            "put_along_axis": put_along_axis_function_hook,
            "tile": tile_function_hook,
        },
        "numpy.lib._stride_tricks_impl": {
            "broadcast_arrays": broadcast_arrays_function_hook,
            "broadcast_shapes": broadcast_shapes_function_hook,
            "broadcast_to": broadcast_to_function_hook,
            "sliding_window_view": sliding_window_view_function_hook,
            "as_strided": as_strided_function_hook,
        },
        "numpy.lib._twodim_base_impl": {
            "diag": diag_function_hook,
            "diagflat": diagflat_function_hook,
            "diagonal": diagonal_function_hook,
            "eye": eye_function_hook,
            "histogram2d": histogram2d_function_hook,
            "fliplr": fliplr_function_hook,
            "flipud": flipud_function_hook,
            "tri": tri_function_hook,
            "tril": tril_function_hook,
            "triu": partial(tril_function_hook, op="triu"),
            "tril_indices": tril_indices_function_hook,
            "triu_indices": partial(tril_indices_function_hook, op="triu_indices"),
            "tril_indices_from": tril_indices_from_function_hook,
            "triu_indices_from": partial(tril_indices_from_function_hook, op="triu_indices_from"),
            "vander": vander_function_hook,
        },
        "numpy.lib._type_check_impl": {
            "imag": partial(ufunc_function_hook, like="absolute"),
            "real": partial(ufunc_function_hook, like="absolute"),
            "nan_to_num": copy_function_hook,
            "real_if_close": real_if_close_function_hook,
        },
        "numpy.lib._ufunclike_impl": {
            "isneginf": partial(ufunc_function_hook, like="isinf"),
            "isposinf": partial(ufunc_function_hook, like="isinf"),
        },
        "numpy.linalg._linalg": {
            # numpy.linalg.tensordot is np.tensordot with keyword-only
            # axes; numpy.linalg.outer takes 1-D inputs only (np.outer
            # ravels), so it has its own hook.
            "tensordot": tensordot_function_hook,
            "matmul": matmul_hook,
            "outer": linalg_outer_function_hook,
            "multi_dot": multi_dot_function_hook,
            "tensorinv": linalg_tensorinv_function_hook,
            "cross": linalg_cross_function_hook,
            "diagonal": linalg_diagonal_function_hook,
            "trace": linalg_trace_function_hook,
            **{
                op: partial(linalg_function_hook, op=op)
                for op in (
                    "cholesky",
                    "cond",
                    "det",
                    "eig",
                    "eigh",
                    "eigvals",
                    "eigvalsh",
                    "inv",
                    "lstsq",
                    "matrix_norm",
                    "matrix_power",
                    "matrix_rank",
                    "norm",
                    "pinv",
                    "qr",
                    "slogdet",
                    "solve",
                    "svd",
                    "svdvals",
                    "tensorsolve",
                    "vector_norm",
                )
            },
        },
        "numpy.random.mtrand": {
            "rand": legacy_rand_hook,
            "randn": legacy_rand_hook,
            # np.random.sample and ranf are random_sample by other names.
            "sample": partial(rng_method_hook, op="random_sample"),
            "ranf": partial(rng_method_hook, op="random_sample"),
            # np.random.normal & co are the global RandomState's methods
            # (`integers` and `permuted` are Generator's alone).
            **{op: partial(rng_method_hook, op=op) for op in sorted(RNG_METHODS - {"integers", "permuted"})},
        },
        "numpy._core": {
            "moveaxis": moveaxis_function_hook,
            "swapaxes": swapaxes_function_hook,
            "rollaxis": rollaxis_function_hook,
            "matrix_transpose": matrix_transpose_function_hook,
            "permute_dims": permute_dims_function_hook,
        },
        "numpy": {
            "moveaxis": moveaxis_function_hook,
            "swapaxes": swapaxes_function_hook,
            "rollaxis": rollaxis_function_hook,
            "matrix_transpose": matrix_transpose_function_hook,
            "permute_dims": permute_dims_function_hook,
            "append": append_function_hook,
            "insert": insert_function_hook,
            "delete": delete_function_hook,
            "transpose": display_first_hook(transpose_function_hook),
            # `concat = concatenate` in numpy/__init__.pyi.
            "concat": concatenate_function_hook,
        },
    }
    return {
        f"{module}.{name}": hook
        for module, hooks in by_module.items()
        for name, hook in hooks.items()
    }


_NUMPY_FUNCTION_HOOKS = _numpy_function_hooks()
