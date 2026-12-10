"""Functions for handling chunked arrays."""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, overload

from xarray.core import utils
from xarray.core.variable import Variable
from xarray.namedarray.parallelcompat import (
    ChunkManagerEntrypoint,
    get_chunked_array_type,
    list_chunkmanagers,
)

if TYPE_CHECKING:
    from xarray.core.dataarray import DataArray
    from xarray.core.dataset import Dataset
    from xarray.core.types import T_ChunkDim
    from xarray.core.variable import Variable

    MissingCoreDimOptions = Literal["raise", "copy", "drop"]


@lru_cache(maxsize=512)
def _get_breaks_cached(
    *,
    size: int,
    chunk_sizes: tuple[int, ...],
    preferred_chunk_sizes: int | tuple[int, ...],
) -> int | None:
    if isinstance(preferred_chunk_sizes, int) and preferred_chunk_sizes == 1:
        # short-circuit for the trivial case
        return None
    # Determine the stop indices of the preferred chunks, but omit the last stop
    # (equal to the dim size).  In particular, assume that when a sequence
    # expresses the preferred chunks, the sequence sums to the size.
    preferred_stops = (
        range(preferred_chunk_sizes, size, preferred_chunk_sizes)
        if isinstance(preferred_chunk_sizes, int)
        else set(itertools.accumulate(preferred_chunk_sizes[:-1]))
    )

    # Gather any stop indices of the specified chunks that are not a stop index
    # of a preferred chunk. Again, omit the last stop, assuming that it equals
    # the dim size.
    actual_stops = itertools.accumulate(chunk_sizes[:-1])
    # This copy is required for parallel iteration
    actual_stops_2 = itertools.accumulate(chunk_sizes[:-1])

    disagrees = itertools.compress(
        actual_stops_2, (a not in preferred_stops for a in actual_stops)
    )
    try:
        return next(disagrees)
    except StopIteration:
        return None


def _maybe_chunk(
    name: Hashable,
    var: Variable,
    chunks: Mapping[Any, T_ChunkDim],
    chunkmanager: ChunkManagerEntrypoint,
    token=None,
    lock=None,
    name_prefix: str = "xarray-",
    overwrite_encoded_chunks: bool = False,
    inline_array: bool = False,
    from_array_kwargs=None,
    just_use_token=False,
) -> Variable:
    from xarray.namedarray.daskmanager import DaskManager

    chunks = {dim: chunks[dim] for dim in var.dims if dim in chunks}

    if var.ndim:
        if (
            var.shape
            and var.chunks
            and chunks
            and any(c == "preserve" for c in chunks.values())
        ):
            chunk_shape = chunkmanager.preserve_chunks(
                tuple(chunks.get(dim, ()) for dim in var.dims),
                shape=var.shape,
                target=chunkmanager.get_auto_chunk_size(),
                typesize=getattr(var.dtype, "itemsize", 8),
                previous_chunks=var.chunks,
            )
            chunks = {
                dim: chunk_shape[i] for i, dim in enumerate(var.dims) if dim in chunks
            }

        if isinstance(chunkmanager, DaskManager) or any(
            v is chunkmanager and k == "dask" for k, v in list_chunkmanagers().items()
        ):
            if not just_use_token:
                from dask.base import tokenize

                # when rechunking by different amounts, make sure dask names change
                # by providing chunks as an input to tokenize.
                # subtle bugs result otherwise. see GH3350
                # we use str() for speed, and use the name for the final array name on the next line
                token = tokenize(token or var._data, str(chunks))

            name2 = f"{name_prefix}{name}-{token}"

            from_array_kwargs = utils.consolidate_dask_from_array_kwargs(
                from_array_kwargs,
                name=name2,
                lock=lock,
                inline_array=inline_array,
            )

        var = var.chunk(
            chunks,
            chunked_array_type=chunkmanager,
            from_array_kwargs=from_array_kwargs,
        )

        if overwrite_encoded_chunks and var.chunks is not None:
            var.encoding["chunks"] = tuple(x[0] for x in var.chunks)
        return var
    else:
        return var


@overload
def unify_chunks[T: Dataset | DataArray](obj: T, /) -> tuple[T]: ...


@overload
def unify_chunks[T: Dataset | DataArray, U: Dataset | DataArray](
    obj1: T, obj2: U, /
) -> tuple[T, U]: ...


@overload
def unify_chunks[
    T: Dataset | DataArray,
    U: Dataset | DataArray,
    V: Dataset | DataArray,
](obj1: T, obj2: U, obj3: V, /) -> tuple[T, U, V]: ...


@overload
def unify_chunks(*objects: Dataset | DataArray) -> tuple[Dataset | DataArray, ...]: ...


def unify_chunks(*objects: Dataset | DataArray) -> tuple[Dataset | DataArray, ...]:
    """Unify the chunk sizes of any number of Dataset and/or DataArray objects.

    Given any number of Dataset and/or DataArray objects, returns
    new objects with unified chunk size along all chunked dimensions.

    Returns
    -------
    unified (DataArray or Dataset) – Tuple of objects with the same type as
    *objects with consistent chunk sizes for all dask-array variables

    See Also
    --------
    dask.array.core.unify_chunks

    Examples
    --------
    >>> da1 = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y")).chunk(x=1)
    >>> da2 = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y")).chunk(y=1)
    >>> da1.chunks
    ((1, 1), (3,))
    >>> da2.chunks
    ((2,), (1, 1, 1))

    Afterwards, both have the same chunks:

    >>> da1, da2 = xr.unify_chunks(da1, da2)
    >>> da1.chunks
    ((1, 1), (1, 1, 1))
    >>> da2.chunks
    ((1, 1), (1, 1, 1))
    """
    from xarray.core.dataarray import DataArray

    # Convert all objects to datasets
    datasets = [
        obj._to_temp_dataset() if isinstance(obj, DataArray) else obj.copy()
        for obj in objects
    ]

    # Get arguments to pass into dask.array.core.unify_chunks
    unify_chunks_args = []
    sizes: dict[Hashable, int] = {}
    for ds in datasets:
        for v in ds._variables.values():
            if v.chunks is not None:
                # Check that sizes match across different datasets
                for dim, size in v.sizes.items():
                    try:
                        if sizes[dim] != size:
                            raise ValueError(
                                f"Dimension {dim!r} size mismatch: {sizes[dim]} != {size}"
                            )
                    except KeyError:
                        sizes[dim] = size
                unify_chunks_args += [v._data, v._dims]

    # No dask arrays: Return inputs
    if not unify_chunks_args:
        return objects

    chunkmanager = get_chunked_array_type(*list(unify_chunks_args))
    _, chunked_data = chunkmanager.unify_chunks(*unify_chunks_args)
    chunked_data_iter = iter(chunked_data)
    out: list[Dataset | DataArray] = []
    for obj, ds in zip(objects, datasets, strict=True):
        for k, v in ds._variables.items():
            if v.chunks is not None:
                ds._variables[k] = v.copy(data=next(chunked_data_iter))
        out.append(obj._from_temp_dataset(ds) if isinstance(obj, DataArray) else ds)

    return tuple(out)
