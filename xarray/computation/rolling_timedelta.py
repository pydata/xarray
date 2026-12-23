"""Moving window functions for timedelta windows, whose number of rows varies."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from xarray.core import duck_array_ops

REDUCTIONS = ("count", "sum", "mean", "prod", "min", "max", "var", "std")

# number of values to reduce at once
_BATCH_SIZE = 2**18

_UFUNCS: dict[str, tuple[np.ufunc, float]] = {
    "sum": (np.add, 0),
    "mean": (np.add, 0),
    "prod": (np.multiply, 1),
    "min": (np.minimum, np.inf),
    "max": (np.maximum, -np.inf),
}


def _reduce_windows(
    combine: Callable[[np.ndarray, np.ndarray], np.ndarray],
    blocks: np.ndarray,
    lengths: np.ndarray,
    identity: float,
) -> np.ndarray:
    """Reduce the ``lengths[i]`` rows up to and including row ``i``, for every ``i``.

    A window of 13 rows is the combination of blocks of 1, 4 and 8 rows. The blocks
    of each size are pairwise combinations of the previous size, so this takes
    O(rows * log(window)) operations and O(rows) memory. Unlike a running total that
    adds and removes values, no result depends on values outside its window.
    """
    result = np.full_like(blocks, identity)
    position = np.arange(1, len(blocks) + 1) - lengths
    longest = lengths.max(initial=0)
    size = 1
    while size <= longest:
        # ``blocks[i]`` is the reduction of ``size`` rows, starting with row ``i``
        rows = np.flatnonzero(lengths & size)
        result[rows] = combine(result[rows], blocks[position[rows]])
        position[rows] += size
        blocks = combine(blocks[:-size], blocks[size:])
        size *= 2
    return result


def _combine_moments(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Combine the count, mean and sum of squared deviations of two sets of values.

    See https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    """
    count_a, mean_a, squares_a = np.moveaxis(a, 1, 0)
    count_b, mean_b, squares_b = np.moveaxis(b, 1, 0)
    count = count_a + count_b
    delta = mean_b - mean_a
    weight = count_b / np.maximum(count, 1)
    return np.stack(
        [
            count,
            mean_a + delta * weight,
            squares_a + squares_b + delta**2 * count_a * weight,
        ],
        axis=1,
    )


def _move(
    values: np.ndarray,
    lengths: np.ndarray,
    reduction: str,
    min_count: int,
    skipna: bool,
    ddof: int,
) -> np.ndarray:
    """Reduce the windows of each column of a 2D array."""
    valid = duck_array_ops.notnull(values)
    cumulative_count = np.zeros((len(values) + 1, values.shape[1]), dtype=np.int64)
    np.cumsum(valid, axis=0, out=cumulative_count[1:])
    stops = np.arange(1, len(values) + 1)
    counts = cumulative_count[1:] - cumulative_count[stops - lengths]
    if reduction == "count":
        return counts

    if values.dtype.kind != "f":
        values = values.astype(np.float64)
    elif values.dtype.itemsize < 4:
        # the sum of a mean can exceed the maximum of float16
        values = values.astype(np.float32)

    if reduction in ("var", "std"):
        filled = np.where(valid, values, 0)
        moments = np.stack(
            [valid, filled, np.zeros_like(filled)], axis=1, dtype=np.float64
        )
        result = _reduce_windows(_combine_moments, moments, lengths, 0)[:, 2]
        result = result / np.where(counts > ddof, counts - ddof, np.nan)
        if reduction == "std":
            result = np.sqrt(result)
    else:
        ufunc, identity = _UFUNCS[reduction]
        filled = np.where(valid, values, identity)
        result = _reduce_windows(ufunc, filled, lengths, identity)
        if reduction == "mean":
            result = result / counts

    enough = counts >= min_count
    if not skipna:
        enough &= counts == lengths[:, np.newaxis]
    return np.where(enough, result, np.nan)


def result_dtype(reduction: str, dtype: np.dtype) -> np.dtype:
    if reduction == "count":
        return np.dtype(np.int64)
    return dtype if dtype.kind == "f" else np.dtype(np.float64)


def move_timedelta(
    values: np.ndarray,
    lengths: np.ndarray,
    *,
    reduction: str,
    axis: int,
    min_count: int,
    skipna: bool = True,
    ddof: int = 0,
) -> np.ndarray:
    """Reduce trailing windows of ``lengths`` rows along ``axis``.

    ``count`` returns the number of valid values in each window, all others return
    NaN for windows with less than ``min_count`` valid values.
    """
    values = np.moveaxis(values, axis, 0)
    # windows can reach beyond the overlap of a dask chunk, for rows that are trimmed
    lengths = np.minimum(lengths.ravel(), np.arange(1, len(values) + 1))
    result = np.empty(values.shape, dtype=result_dtype(reduction, values.dtype))

    # reduce a few columns at a time, to limit the memory of intermediate arrays
    columns = values.reshape(len(values), math.prod(values.shape[1:]))
    result_columns = result.reshape(columns.shape)
    step = max(_BATCH_SIZE // max(len(values), 1), 1)
    # infinite values are valid, but e.g. their variance is not
    with np.errstate(all="ignore"):
        for start in range(0, columns.shape[1], step):
            batch = slice(start, start + step)
            result_columns[:, batch] = _move(
                columns[:, batch], lengths, reduction, min_count, skipna, ddof
            )
    return np.moveaxis(result, 0, axis)
