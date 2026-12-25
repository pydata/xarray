from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from xarray.namedarray._array_api._utils import (
    _broadcast_dims,
    _get_data_namespace,
    _infer_dims,
    _reduce_dims,
)
from xarray.namedarray._typing import Dims
from xarray.namedarray.core import NamedArray


def _matmul_batch_dims(dims1: Dims, dims2: Dims) -> Dims:
    """Broadcast the batch dims of two matmul operands positionally.

    Batch dims are aligned from the right, exactly like the shapes of the operands
    are by the data namespace, so a missing leading dim behaves like a size of one.
    The dims at the same position must have the same name, because the data is not
    broadcast by name: joining different names would add a dim that the data does
    not have.

    Examples
    --------
    >>> _matmul_batch_dims((), ())
    ()
    >>> _matmul_batch_dims(("b",), ())
    ('b',)
    >>> _matmul_batch_dims(("b1", "b2"), ("b2",))
    ('b1', 'b2')

    Errors

    >>> _matmul_batch_dims(("b1",), ("b2",))
    Traceback (most recent call last):
     ...
    ValueError: matmul requires matching dim names for its batch dimensions, but got ('b1',) and ('b2',)
    """
    ndims1, ndims2 = len(dims1), len(dims2)
    n_common = min(ndims1, ndims2)
    # number of leading batch dims beyond the right-aligned overlap (0 for the
    # shorter operand); also the index where each operand's overlap starts
    n_lead1, n_lead2 = ndims1 - n_common, ndims2 - n_common
    # the right-aligned overlapping positions
    tail1 = dims1[n_lead1:]
    tail2 = dims2[n_lead2:]
    if any(d1 != d2 for d1, d2 in zip(tail1, tail2, strict=True)):
        raise ValueError(
            "matmul requires matching dim names for its batch dimensions, "
            f"but got {dims1} and {dims2}"
        )
    # the longer operand's leading batch dims (those beyond the overlap)
    leading = dims1[:n_lead1] or dims2[:n_lead2]
    return leading + tail1


def _matmul_dims(x1: NamedArray[Any, Any], x2: NamedArray[Any, Any]) -> Dims:
    """Get the expected dims of ``matmul(x1, x2)``.

    The contraction follows the Array API (positional) rules: the last axis of
    ``x1`` is contracted with the second to last axis of ``x2`` (or the only axis
    when either operand is 1-dimensional), while the remaining (batch) dims are
    broadcast positionally from the right, and must match by name (see
    :py:func:`_matmul_batch_dims`).

    Examples
    --------
    >>> import numpy as np
    >>> x1 = NamedArray(("n", "k"), np.zeros((2, 3)))
    >>> x2 = NamedArray(("k", "m"), np.zeros((3, 4)))
    >>> _matmul_dims(x1, x2)
    ('n', 'm')

    Vectors are contracted away:

    >>> x1 = NamedArray(("n", "k"), np.zeros((2, 3)))
    >>> x2 = NamedArray(("k",), np.zeros((3,)))
    >>> _matmul_dims(x1, x2)
    ('n',)
    >>> x3 = NamedArray(("n",), np.zeros((2,)))
    >>> _matmul_dims(x3, x1)
    ('k',)
    >>> x4 = NamedArray(("k",), np.zeros((3,)))
    >>> _matmul_dims(x2, x4)
    ()

    Batch dims are broadcast:

    >>> x1 = NamedArray(("b", "n", "k"), np.zeros((5, 2, 3)))
    >>> x2 = NamedArray(("k", "m"), np.zeros((3, 4)))
    >>> _matmul_dims(x1, x2)
    ('b', 'n', 'm')
    >>> x3 = NamedArray(("b", "k", "m"), np.zeros((5, 3, 4)))
    >>> _matmul_dims(x1, x3)
    ('b', 'n', 'm')

    Errors

    Different batch dim names are rejected, rather than joined like the data
    cannot be:

    >>> x4 = NamedArray(("c", "k", "m"), np.zeros((5, 3, 4)))
    >>> _matmul_dims(x1, x4)
    Traceback (most recent call last):
     ...
    ValueError: matmul requires matching dim names for its batch dimensions, but got ('b',) and ('c',)
    """
    dims1, dims2 = x1.dims, x2.dims
    ndims1, ndims2 = len(dims1), len(dims2)
    if ndims1 < 1 or ndims2 < 1:
        raise ValueError("matmul requires its operands to have at least 1 dimension")

    if ndims1 == 1:
        if ndims2 == 1:
            return ()
        return dims2[:-2] + dims2[-1:]
    elif ndims2 == 1:
        return dims1[:-1]

    _dims = _matmul_batch_dims(dims1[:-2], dims2[:-2])
    return _dims + dims1[-2:-1] + dims2[-1:]


def matmul(
    x1: NamedArray[Any, Any], x2: NamedArray[Any, Any], /
) -> NamedArray[Any, Any]:
    """Matrix product of two arrays.

    Examples
    --------
    For 2-D arrays it is the matrix product:

    >>> import numpy as np
    >>> a = NamedArray(("y", "x"), np.array([[1, 0], [0, 1]]))
    >>> b = NamedArray(("y", "x"), np.array([[4, 1], [2, 2]]))
    >>> matmul(a, b)
    <xarray.NamedArray (y: 2, x: 2)> Size: 32B
    array([[4, 1],
           [2, 2]])

    For 2-D mixed with 1-D, the result is the usual. The contracted dim is
    dropped, and the dim of the vector is matched against the axis that is
    contracted: the last one on the right, the first one on the left.

    >>> x1 = NamedArray(("n", "k"), np.array([[1, 0, 0], [0, 1, 0]]))
    >>> x2 = NamedArray(("k",), np.array([1, 2, 3]))
    >>> matmul(x1, x2)
    <xarray.NamedArray (n: 2)> Size: 16B
    array([1, 2])
    >>> x3 = NamedArray(("k", "m"), np.array([[1, 2], [3, 4], [5, 6]]))
    >>> matmul(x2, x3)
    <xarray.NamedArray (m: 2)> Size: 16B
    array([22, 28])

    Two vectors are contracted to a 0-d array:

    >>> y1 = NamedArray(("k",), np.array([1, 2]))
    >>> y2 = NamedArray(("k",), np.array([3, 4]))
    >>> matmul(y1, y2)
    <xarray.NamedArray ()> Size: 8B
    np.int64(11)

    Broadcasting is conventional for stacks of arrays

    >>> a = NamedArray(("z", "y", "x"), np.arange(2 * 2 * 4).reshape((2, 2, 4)))
    >>> b = NamedArray(("z", "y", "x"), np.arange(2 * 2 * 4).reshape((2, 4, 2)))
    >>> matmul(a, b)
    <xarray.NamedArray (z: 2, y: 2, x: 2)> Size: 64B
    array([[[ 28,  34],
            [ 76,  98]],
    <BLANKLINE>
           [[428, 466],
            [604, 658]]])

    The batch dims are broadcast positionally from the right, so a stack without
    batch dims works with a stack that has them, and the batch dims of both
    operands must carry the same names. The result carries the batch dims, the
    rows of ``x1`` and the columns of ``x2``.

    >>> c = NamedArray(("batch", "n", "k"), np.arange(2 * 3 * 4).reshape((2, 3, 4)))
    >>> d = NamedArray(("k", "m"), np.arange(4 * 3).reshape((4, 3)))
    >>> matmul(c, d)
    <xarray.NamedArray (batch: 2, n: 3, m: 3)> Size: 144B
    array([[[ 42,  48,  54],
            [114, 136, 158],
            [186, 224, 262]],
    <BLANKLINE>
           [[258, 312, 366],
            [330, 400, 470],
            [402, 488, 574]]])

    Errors

    Different batch dim names are rejected, because joining them by name would
    describe dims that the positionally broadcast data does not have:

    >>> e = NamedArray(("other", "n", "k"), np.zeros((2, 3, 4)))
    >>> f = NamedArray(("other", "k", "m"), np.zeros((2, 4, 3)))
    >>> matmul(c, f)
    Traceback (most recent call last):
     ...
    ValueError: matmul requires matching dim names for its batch dimensions, but got ('batch',) and ('other',)
    """
    xp = _get_data_namespace(x1)
    _dims = _matmul_dims(x1, x2)
    _data = xp.matmul(x1._data, x2._data)
    return NamedArray(_dims, _data)


def tensordot(
    x1: NamedArray[Any, Any],
    x2: NamedArray[Any, Any],
    /,
    *,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
) -> NamedArray[Any, Any]:
    xp = _get_data_namespace(x1)
    _data = xp.tensordot(x1._data, x2._data, axes=axes)
    # TODO: Figure out a better way:
    _dims = _infer_dims(_data.shape)
    return NamedArray(_dims, _data)


def matrix_transpose(x: NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
    """Transposes a matrix (or a stack of matrices) x.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x", "y", "z"), np.zeros((1, 2, 3)))
    >>> matrix_transpose(x)
    <xarray.NamedArray (x: 1, z: 3, y: 2)> Size: 48B
    array([[[0., 0.],
            [0., 0.],
            [0., 0.]]])

    >>> x = NamedArray(("x", "y"), np.zeros((2, 3)))
    >>> matrix_transpose(x)
    <xarray.NamedArray (y: 3, x: 2)> Size: 48B
    array([[0., 0.],
           [0., 0.],
           [0., 0.]])
    """
    xp = _get_data_namespace(x)
    _data = xp.matrix_transpose(x._data)
    d = x.dims
    _dims = d[:-2] + d[-2:][::-1]  # (..., M, N) -> (..., N, M)
    return NamedArray(_dims, _data)


def vecdot(
    x1: NamedArray[Any, Any], x2: NamedArray[Any, Any], /, *, axis: int = -1
) -> NamedArray[Any, Any]:
    """Compute the (vector) dot product of two arrays.

    Examples
    --------
    >>> import numpy as np
    >>> v = NamedArray(
    ...     ("y", "x"),
    ...     np.array(
    ...         [[0.0, 5.0, 0.0], [0.0, 0.0, 10.0], [0.0, 6.0, 8.0], [0.0, 6.0, 8.0]]
    ...     ),
    ... )
    >>> n = NamedArray(("x",), np.array([0.0, 0.6, 0.8]))
    >>> vecdot(v, n)
    <xarray.NamedArray (y: 4)> Size: 32B
    array([ 3.,  8., 10., 10.])
    """
    xp = _get_data_namespace(x1)
    _data = xp.vecdot(x1._data, x2._data, axis=axis)
    d, _ = _broadcast_dims(x1, x2)
    _dims = _reduce_dims(d, axis=axis, keepdims=False)
    return NamedArray(_dims, _data)


if __name__ == "__main__":
    import doctest

    doctest.testmod()
