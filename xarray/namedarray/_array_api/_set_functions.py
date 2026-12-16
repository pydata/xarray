from __future__ import annotations

from typing import Any, NamedTuple

from xarray.namedarray._array_api._data_type_functions import _promote_scalars
from xarray.namedarray._array_api._utils import (
    _atleast1d_dims,
    _flatten_dims,
    _get_data_namespace,
)
from xarray.namedarray.core import NamedArray


class UniqueAllResult(NamedTuple):
    values: NamedArray[Any, Any]
    indices: NamedArray[Any, Any]
    inverse_indices: NamedArray[Any, Any]
    counts: NamedArray[Any, Any]


class UniqueCountsResult(NamedTuple):
    values: NamedArray[Any, Any]
    counts: NamedArray[Any, Any]


class UniqueInverseResult(NamedTuple):
    values: NamedArray[Any, Any]
    inverse_indices: NamedArray[Any, Any]


def unique_all(x: NamedArray[Any, Any], /) -> UniqueAllResult:
    """Return all unique elements and the metadata to reconstruct ``x``.

    The returned namedtuple contains the unique elements of ``x``, the indices
    used to reconstruct ``x`` from the unique elements, the inverse indices used
    to do the same, and the counts for each unique element in ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x",), np.array([0, 1, 2, 2], dtype=int))
    >>> x_unique = unique_all(x)
    >>> x_unique.values
    <xarray.NamedArray (x: 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.indices
    <xarray.NamedArray (x: 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.inverse_indices
    <xarray.NamedArray (x: 4)> Size: 32B
    array([0, 1, 2, 2])
    >>> x_unique.counts
    <xarray.NamedArray (x: 3)> Size: 24B
    array([1, 1, 2])

    Multidimensional arrays keep the original dims for ``inverse_indices``:

    >>> x = NamedArray(("x", "y"), np.array([[0, 1], [2, 2]], dtype=int))
    >>> x_unique = unique_all(x)
    >>> x_unique.values
    <xarray.NamedArray (('x', 'y'): 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.inverse_indices
    <xarray.NamedArray (x: 2, y: 2)> Size: 32B
    array([[0, 1],
           [2, 2]])
    """
    xp = _get_data_namespace(x)
    values, indices, inverse_indices, counts = xp.unique_all(x._data)
    _dims = _flatten_dims(_atleast1d_dims(x.dims))
    return UniqueAllResult(
        NamedArray(_dims, values),
        NamedArray(_dims, indices),
        NamedArray(x.dims, inverse_indices),
        NamedArray(_dims, counts),
    )


def unique_counts(x: NamedArray[Any, Any], /) -> UniqueCountsResult:
    """Return the unique elements of an input array x and the corresponding counts for each unique element in x.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x",), np.array([0, 1, 2, 2], dtype=int))
    >>> x_unique = unique_counts(x)
    >>> x_unique.values
    <xarray.NamedArray (x: 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.counts
    <xarray.NamedArray (x: 3)> Size: 24B
    array([1, 1, 2])

    >>> x = NamedArray(("x", "y"), np.array([0, 1, 2, 2], dtype=int).reshape((2, 2)))
    >>> x_unique = unique_counts(x)
    >>> x_unique.values
    <xarray.NamedArray (('x', 'y'): 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.counts
    <xarray.NamedArray (('x', 'y'): 3)> Size: 24B
    array([1, 1, 2])
    """
    xp = _get_data_namespace(x)
    values, counts = xp.unique_counts(x._data)
    _dims = _flatten_dims(_atleast1d_dims(x.dims))
    return UniqueCountsResult(
        NamedArray(_dims, values),
        NamedArray(_dims, counts),
    )


def unique_inverse(x: NamedArray[Any, Any], /) -> UniqueInverseResult:
    """Return the unique elements of an input array x and the indices from the set of unique elements that reconstruct x.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x",), np.array([0, 1, 2, 2], dtype=int))
    >>> x_unique = unique_inverse(x)
    >>> x_unique.values
    <xarray.NamedArray (x: 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.inverse_indices
    <xarray.NamedArray (x: 4)> Size: 32B
    array([0, 1, 2, 2])

    >>> x = NamedArray(("x", "y"), np.array([0, 1, 2, 2], dtype=int).reshape((2, 2)))
    >>> x_unique = unique_inverse(x)
    >>> x_unique.values
    <xarray.NamedArray (('x', 'y'): 3)> Size: 24B
    array([0, 1, 2])
    >>> x_unique.inverse_indices
    <xarray.NamedArray (x: 2, y: 2)> Size: 32B
    array([[0, 1],
           [2, 2]])
    """
    xp = _get_data_namespace(x)
    values, inverse_indices = xp.unique_inverse(x._data)
    return UniqueInverseResult(
        NamedArray(_flatten_dims(_atleast1d_dims(x.dims)), values),
        NamedArray(x.dims, inverse_indices),
    )


def unique_values(x: NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
    """Return the unique elements of an input array x.

    The order of unique elements is unspecified and thus implementation
    defined per the array API, so the examples sort the data to be
    backend independent.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x",), np.array([0, 1, 2, 2], dtype=int))
    >>> out = unique_values(x)
    >>> out.dims, np.sort(out.data)
    (('x',), array([0, 1, 2]))
    >>> x = NamedArray(("x", "y"), np.array([0, 1, 2, 2], dtype=int).reshape((2, 2)))
    >>> out = unique_values(x)
    >>> out.dims, np.sort(out.data)
    ((('x', 'y'),), array([0, 1, 2]))

    # Scalars becomes 1-dimensional

    >>> x = NamedArray((), np.array(0, dtype=int))
    >>> unique_values(x)
    <xarray.NamedArray (dim_0: 1)> Size: 8B
    array([0])
    """
    xp = _get_data_namespace(x)
    _data = xp.unique_values(x._data)
    _dims = _flatten_dims(_atleast1d_dims(x.dims))
    return x._new(_dims, _data)


def isin(
    x1: NamedArray[Any, Any] | int,
    x2: NamedArray[Any, Any] | int,
    /,
    *,
    invert: bool = False,
) -> NamedArray[Any, Any]:
    """Test for each element in x1 whether the element is in x2.

    Examples
    --------
    >>> import numpy as np
    >>> x1 = NamedArray(("x",), np.array([1, 2, 3]))
    >>> x2 = NamedArray(("y",), np.array([2, 5]))
    >>> isin(x1, x2)
    <xarray.NamedArray (x: 3)> Size: 3B
    array([False,  True, False])

    Python scalars are promoted to the data type of the other argument:

    >>> isin(x1, 2)
    <xarray.NamedArray (x: 3)> Size: 3B
    array([False,  True, False])
    """
    x1_arr, x2_arr = _promote_scalars(x1, x2, "integer", "isin")

    xp = _get_data_namespace(x1_arr)
    _data = xp.isin(x1_arr._data, x2_arr._data, invert=invert)
    _dims = x1_arr.dims
    return x1_arr._new(_dims, _data)


if __name__ == "__main__":
    import doctest

    doctest.testmod()
