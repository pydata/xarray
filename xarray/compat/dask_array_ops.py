from __future__ import annotations

import math

import numpy as np

from xarray.compat.dask_array_compat import reshape_blockwise
from xarray.core import dtypes, nputils
from xarray.namedarray.parallelcompat import get_chunked_array_type


def dask_rolling_wrapper(
    moving_func, a, window, min_count=None, axis=-1, input_dtype=None
):
    """Apply bottleneck moving window funcs on dask arrays."""
    if input_dtype is None:
        input_dtype = a.dtype
    if input_dtype.kind in "biufc":
        dtype = moving_func(
            np.empty((1,), dtype=input_dtype), window=1, min_count=1, axis=0
        ).dtype
    else:
        dtype, _ = dtypes.maybe_promote(a.dtype)

    def moving_block(
        block: np.ndarray, window: int, min_count: int | None, axis: int
    ) -> np.ndarray:
        # Only the first chunk, which isn't overlapped with a previous chunk, can be
        # shorter than the window, which bottleneck refuses. Its windows are cut off
        # by the start of the array, so a window of the chunk's size is equivalent.
        size = block.shape[axis]
        if size < window:
            if min_count is None or min_count > size:
                return np.full(block.shape, np.nan, dtype=dtype)
            window = size
        return moving_func(block, window=window, min_count=min_count, axis=axis)

    return a.data.map_overlap(
        moving_block,
        depth={axis: (window - 1, 0)},
        axis=axis,
        dtype=dtype,
        window=window,
        min_count=min_count,
    )


def dask_rolling_timedelta(moving_func, a, lengths, axis, dtype):
    """Apply a moving window func, whose windows vary in length, on dask arrays."""
    da = get_chunked_array_type(a).array_api
    depth = {axis: (int(lengths.max(initial=1)) - 1, 0)}
    shape = [1] * a.ndim
    shape[axis] = lengths.size
    chunks = [(1,)] * a.ndim
    chunks[axis] = a.chunks[axis]
    result = da.map_overlap(
        moving_func,
        a,
        da.from_array(lengths.reshape(shape), chunks=tuple(chunks)),
        depth=[depth, depth],
        boundary="none",
        dtype=dtype,
        meta=np.empty((0,) * a.ndim, dtype=dtype),
    )
    # chunks smaller than the longest window are merged by map_overlap
    return result.rechunk(a.chunks)


def least_squares(lhs, rhs, rcond=None, skipna=False):
    da = get_chunked_array_type(rhs).array_api

    # The trick here is that the core dimension is axis 0.
    # All other dimensions need to be reshaped down to one axis for `lstsq`
    # (which only accepts 2D input)
    # and this needs to be undone after running `lstsq`
    # The order of values in the reshaped axes is irrelevant.
    # There are big gains to be had by simply reshaping the blocks on a blockwise
    # basis, and then undoing that transform.
    # We use a specific `reshape_blockwise` method in dask for this optimization
    if rhs.ndim > 2:
        out_shape = rhs.shape
        reshape_chunks = rhs.chunks
        rhs = reshape_blockwise(rhs, (rhs.shape[0], math.prod(rhs.shape[1:])))
    else:
        out_shape = None

    lhs_da = da.from_array(lhs, chunks=(rhs.chunks[0], lhs.shape[1]))
    if skipna:
        added_dim = rhs.ndim == 1
        if added_dim:
            rhs = rhs.reshape(rhs.shape[0], 1)
        results = da.apply_along_axis(
            nputils._nanpolyfit_1d,
            0,
            rhs,
            lhs_da,
            dtype=float,
            shape=(lhs.shape[1] + 1,),
            rcond=rcond,
        )
        coeffs = results[:-1, ...]
        residuals = results[-1, ...]
        if added_dim:
            coeffs = coeffs.reshape(coeffs.shape[0])
            residuals = residuals.reshape(residuals.shape[0])
    else:
        # Residuals here are (1, 1) but should be (K,) as rhs is (N, K)
        # See issue dask/dask#6516
        coeffs, residuals, _, _ = da.linalg.lstsq(lhs_da, rhs)

    if out_shape is not None:
        coeffs = reshape_blockwise(
            coeffs,
            shape=(coeffs.shape[0], *out_shape[1:]),
            chunks=((coeffs.shape[0],), *reshape_chunks[1:]),
        )
        residuals = reshape_blockwise(
            residuals, shape=out_shape[1:], chunks=reshape_chunks[1:]
        )

    return coeffs, residuals


def _fill_with_last_one(a, b):
    import numpy as np

    # cumreduction apply the push func over all the blocks first so,
    # the only missing part is filling the missing values using the
    # last data of the previous chunk
    return np.where(np.isnan(b), a, b)


def _dtype_push(a, axis, dtype=None):
    from xarray.core.duck_array_ops import _push

    # Not sure why the blelloch algorithm force to receive a dtype
    return _push(a, axis=axis)


def push(array, n, axis, method="blelloch"):
    """Dask-aware bottleneck.push."""
    import numpy as np

    from xarray.core.duck_array_ops import _push
    from xarray.core.nputils import nanlast

    chunkmanager = get_chunked_array_type(array)
    da = chunkmanager.array_api

    if n is not None and all(n <= size for size in array.chunks[axis]):
        return array.map_overlap(_push, depth={axis: (n, 0)}, n=n, axis=axis)

    # TODO: Replace all this function
    #  once https://github.com/pydata/xarray/issues/9229 being implemented

    pushed_array = chunkmanager.scan(
        func=_dtype_push,
        binop=_fill_with_last_one,
        ident=np.nan,
        arr=array,
        axis=axis,
        dtype=array.dtype,
        method=method,
        preop=nanlast,
    )

    if n is not None and 0 < n < array.shape[axis] - 1:
        # The idea is to calculate a cumulative sum of a bitmask
        # created from the isnan method, but every time a False is found the sum
        # must be restarted, and the final result indicates the amount of contiguous
        # nan values found in the original array on every position
        nan_bitmask = da.isnan(array, dtype=int)
        cumsum_nan = nan_bitmask.cumsum(axis=axis, method=method)
        valid_positions = da.where(nan_bitmask == 0, cumsum_nan, np.nan)
        valid_positions = push(valid_positions, None, axis, method=method)
        # All the NaNs at the beginning are converted to 0
        valid_positions = da.nan_to_num(valid_positions)
        valid_positions = cumsum_nan - valid_positions
        valid_positions = valid_positions <= n
        pushed_array = da.where(valid_positions, pushed_array, np.nan)

    return pushed_array
