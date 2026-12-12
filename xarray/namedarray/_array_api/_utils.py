from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Iterator
from itertools import zip_longest
from types import ModuleType
from typing import Any, TypeGuard, cast

from xarray.namedarray._typing import (
    Axes,
    Axis,
    AxisLike,
    Default,
    Dim,
    Dims,
    DimsLike2,
    IndexKeys,
    IndexKeysDims,
    Shape,
    T,
    _default,
    arrayapi,
    dtype,
)
from xarray.namedarray.core import NamedArray


def _maybe_default_namespace(xp: ModuleType | None = None) -> ModuleType:
    if xp is None:
        # import array_api_strict as xpd

        # import array_api_compat.numpy as xpd

        import numpy as xpd

        return xpd
    else:
        return xp


def _get_namespace(x: Any) -> ModuleType:
    if isinstance(x, arrayapi):
        return x.__array_namespace__()

    return _maybe_default_namespace()


def _get_data_namespace(x: NamedArray[Any, Any]) -> ModuleType:
    return _get_namespace(x._data)


def _get_namespace_dtype(dtype: dtype[Any] | None = None) -> ModuleType:
    """Attempt to get the namespace from dtype.

    Examples
    --------
    >>> import numpy as np
    >>> _get_namespace_dtype(None) is np
    True
    >>> _get_namespace_dtype(np.int64) is np
    True
    """
    if dtype is None:
        return _maybe_default_namespace()

    try:
        xp = __import__(dtype.__module__)
    except AttributeError:
        # TODO: Fix this.
        #         FAILED array_api_tests/test_searching_functions.py::test_searchsorted - AttributeError: 'numpy.dtypes.Float64DType' object has no attribute '__module__'. Did you mean: '__mul__'?
        # Falsifying example: test_searchsorted(
        #     data=data(...),
        # )
        return _maybe_default_namespace()
    return xp


def _is_single_dim(dims: DimsLike2) -> TypeGuard[Dim]:
    # TODO: https://peps.python.org/pep-0742/
    return isinstance(dims, str) or not isinstance(dims, Iterable)


def _normalize_dimensions(dims: DimsLike2) -> Dims:
    """Normalize dimensions.

    Examples
    --------
    >>> _normalize_dimensions(None)
    (None,)
    >>> _normalize_dimensions(1)
    (1,)
    >>> _normalize_dimensions("2")
    ('2',)
    >>> _normalize_dimensions(("time",))
    ('time',)
    >>> _normalize_dimensions(["time"])
    ('time',)
    >>> _normalize_dimensions([("time", "x", "y")])
    (('time', 'x', 'y'),)
    """
    if _is_single_dim(dims):
        return (dims,)
    else:
        return tuple(cast(Dims, dims))


def _infer_dims(
    shape: Shape,
    dims: DimsLike2 | Default = _default,
) -> Dims:
    """Create default dim names if no dims were supplied.

    Examples
    --------
    >>> _infer_dims(())
    ()
    >>> _infer_dims((1,))
    ('dim_0',)
    >>> _infer_dims((3, 1))
    ('dim_1', 'dim_0')

    >>> _infer_dims((), ())
    ()
    >>> _infer_dims((1,), "x")
    ('x',)
    >>> _infer_dims((1,), None)
    (None,)
    >>> _infer_dims((1,), ("x",))
    ('x',)
    >>> _infer_dims((1, 3), ("x",))
    ('dim_0', 'x')
    >>> _infer_dims((1, 1, 3), ("x",))
    ('dim_1', 'dim_0', 'x')
    """
    if isinstance(dims, Default):
        ndim = len(shape)
        return tuple(f"dim_{ndim - 1 - n}" for n in range(ndim))

    _dims = _normalize_dimensions(dims)
    diff = len(shape) - len(_dims)
    if diff > 0:
        # TODO: Leads to ('dim_0', 'x'), should it be ('dim_1', 'x')?
        return _infer_dims(shape[:diff], _default) + _dims
    else:
        return _dims


def _normalize_axis_index(axis: int, ndim: int) -> int:
    """Normalize axis index to positive values.

    Parameters
    ----------
    axis : int
        The un-normalized index of the axis. Can be negative
    ndim : int
        The number of dimensions of the array that `axis` should be normalized
        against

    Returns
    -------
    normalized_axis : int
        The normalized axis index, such that `0 <= normalized_axis < ndim`


    Examples
    --------
    >>> _normalize_axis_index(0, ndim=3)
    0
    >>> _normalize_axis_index(1, ndim=3)
    1
    >>> _normalize_axis_index(2, ndim=3)
    2
    >>> _normalize_axis_index(-1, ndim=3)
    2
    >>> _normalize_axis_index(-2, ndim=3)
    1
    >>> _normalize_axis_index(-3, ndim=3)
    0

    Errors

    >>> _normalize_axis_index(3, ndim=3)
    Traceback (most recent call last):
     ...
    IndexError: axis 3 is out of bounds for array of dimension 3
    >>> _normalize_axis_index(-4, ndim=3)
    Traceback (most recent call last):
     ...
    IndexError: axis -4 is out of bounds for array of dimension 3
    """
    if -ndim > axis or axis >= ndim:
        raise IndexError(f"axis {axis} is out of bounds for array of dimension {ndim}")

    return axis % ndim


def _normalize_axes(axis: AxisLike) -> Axes:
    if isinstance(axis, tuple):
        return axis
    else:
        return (axis,)


def _normalize_axis_tuple(
    axis: AxisLike,
    ndim: int,
    argname: str | None = None,
    allow_duplicate: bool = False,
) -> Axes:
    """Normalize an axis argument into a tuple of non-negative integer axes.

    This handles shorthands such as ``1`` and converts them to ``(1,)``,
    as well as performing the handling of negative indices covered by
    `normalize_axis_index`.

    By default, this forbids axes from being specified multiple times.


    Parameters
    ----------
    axis : int, iterable of int
        The un-normalized index or indices of the axis.
    ndim : int
        The number of dimensions of the array that `axis` should be normalized
        against.
    argname : str, optional
        A prefix to put before the error message, typically the name of the
        argument.
    allow_duplicate : bool, optional
        If False, the default, disallow an axis from being specified twice.

    Returns
    -------
    normalized_axes : tuple of int
        The normalized axis index, such that `0 <= normalized_axis < ndim`

    Raises
    ------
    AxisError
        If any axis provided is out of range
    ValueError
        If an axis is repeated
    """
    _axis = _normalize_axes(axis)

    # Going via an iterator directly is slower than via list comprehension.
    _axis = tuple([_normalize_axis_index(ax, ndim) for ax in _axis])
    if not allow_duplicate and len(set(_axis)) != len(_axis):
        if argname:
            raise ValueError(f"repeated axis in `{argname}` argument")
        else:
            raise ValueError("repeated axis")
    return _axis


def _assert_either_dim_or_axis(
    dims: DimsLike2 | Default, axis: AxisLike | None
) -> None:
    if dims is not _default and axis is not None:
        raise ValueError("cannot supply both 'axis' and 'dim(s)' arguments")


def _assert_dim_and_axis_same_size(dims: Dims, axes: Axes) -> None:
    if len(dims) != len(axes):
        raise ValueError(
            f"dims and axes must have the same length, got {dims=}, {axes=}."
        )


# @overload
# def _dims_to_axis(x: NamedArray[Any, Any], dims: Default, axis: None) -> None: ...
# @overload
# def _dims_to_axis(x: NamedArray[Any, Any], dims: DimsLike2, axis: None) -> Axes: ...
# @overload
# def _dims_to_axis(x: NamedArray[Any, Any], dims: Default, axis: AxisLike) -> Axes: ...
def _dims_to_axis(
    x: NamedArray[Any, Any], dims: DimsLike2 | Default, axis: AxisLike | None
) -> Axes | None:
    """Convert dims to axis indices.

    Examples
    --------
    Convert to dims to axis values
    >>> import numpy as np
    >>> x = NamedArray(("x", "y", "z"), np.zeros((1, 2, 3)))
    >>> _dims_to_axis(x, ("y", "x"), None)
    (1, 0)
    >>> _dims_to_axis(x, ("y",), None)
    (1,)
    >>> _dims_to_axis(x, _default, 0)
    (0,)
    >>> type(_dims_to_axis(x, _default, None))
    <class 'NoneType'>

    Normalizes negative integers

    >>> _dims_to_axis(x, _default, -1)
    (2,)
    >>> _dims_to_axis(x, _default, (-2, -1))
    (1, 2)

    Using Hashable dims

    >>> x = NamedArray(("x", None), np.zeros((1, 2)))
    >>> _dims_to_axis(x, None, None)
    (1,)

    Defining both dims and axis raises an error

    >>> _dims_to_axis(x, "x", 1)
    Traceback (most recent call last):
     ...
    ValueError: cannot supply both 'axis' and 'dim(s)' arguments
    """
    _assert_either_dim_or_axis(dims, axis)
    if not isinstance(dims, Default):
        _dims = _normalize_dimensions(dims)

        axis = ()
        for dim in _dims:
            try:
                axis += (x.dims.index(dim),)
            except ValueError as err:
                raise ValueError(
                    f"{dim!r} not found in array dimensions {x.dims!r}"
                ) from err
        return axis

    if axis is None:
        return axis

    return _normalize_axis_tuple(axis, x.ndim)


def _dim_to_optional_axis(
    x: NamedArray[Any, Any], dim: Dim | Default, axis: int | None
) -> int | None:
    a = _dims_to_axis(x, dim, axis)
    if a is None:
        return a

    return a[0]


def _dim_to_axis(
    x: NamedArray[Any, Any],
    dim: Dim | Default,
    axis: int,
    *,
    axis_default: int | None = None,
) -> int:
    """Convert dim to axis.

    Examples
    --------
    >>> import numpy as np
    >>> x = NamedArray(("x", "y", "z"), np.zeros((1, 2, 3)))
    >>> _dim_to_axis(x, _default, 0)
    0
    >>> _dim_to_axis(x, _default, -1)
    2
    >>> _dim_to_axis(x, "x", -1)
    0
    >>> _dim_to_axis(x, "z", 0)
    2

    Add a default value

    >>> _dim_to_axis(x, _default, 0, axis_default=-1)
    0
    >>> _dim_to_axis(x, "z", -1, axis_default=-1)
    2

    Defining both dims and axis value different to the default raises an error

    >>> _dim_to_axis(x, "x", 0, axis_default=-1)
    Traceback (most recent call last):
     ...
    ValueError: cannot supply both 'axis' and 'dim(s)' arguments
    """
    if axis_default is not None:
        a = None if axis is axis_default else axis
        _assert_either_dim_or_axis(dim, a)

    _dim: Dim = x.dims[axis] if isinstance(dim, Default) else dim
    _axis = _dim_to_optional_axis(x, _dim, None)
    assert _axis is not None  # Not supposed to happen.
    return _axis


def _new_unique_dim_name(dims: Dims, i: int | None = None) -> Dim:
    """Get a new unique dimension name.

    Examples
    --------
    >>> _new_unique_dim_name(())
    'dim_0'
    >>> _new_unique_dim_name(("dim_0",))
    'dim_1'
    >>> _new_unique_dim_name(("dim_1", "dim_0"))
    'dim_2'
    >>> _new_unique_dim_name(("dim_0", "dim_2"))
    'dim_3'
    >>> _new_unique_dim_name(("dim_3", "dim_2"))
    'dim_4'
    """
    i = len(dims) if i is None else i
    _dim: Dim = f"dim_{i}"
    return _new_unique_dim_name(dims, i=i + 1) if _dim in dims else _dim


def _insert_dim(dims: Dims, dim: Dim | Default, axis: Axis) -> Dims:
    """Insert a single dim at an already normalized axis position.

    Examples
    --------
    >>> _insert_dim(("x", "y"), "z", 1)
    ('x', 'z', 'y')
    >>> _insert_dim(("x", "y"), _default, 2)
    ('x', 'y', 'dim_2')
    """
    if isinstance(dim, Default):
        _dim: Dim = _new_unique_dim_name(dims)
    else:
        _dim = dim

    d = list(dims)
    d.insert(axis, _dim)
    return tuple(d)


def _drop_repeats(predicate: Callable[..., bool], iterable: Iterable[T]) -> Iterator[T]:
    """Keep all elements, except those for which the predicate returned a false value for the second time onwards.

    Variant on itertools.filterfalse: the first false value of ``predicate``
    is kept, only the second and subsequent ones are filtered.

    Yields
    ------
    element
        Elements of ``iterable``, except the ones from the second false value of
        ``predicate`` onwards.

    Examples
    --------
    >>> tuple(_drop_repeats(lambda x: x is not None, (1, None, 3, None, 4)))
    (1, None, 3, 4)
    """
    predicate_has_been_false = False
    for x in iterable:
        if not predicate(x):
            if predicate_has_been_false:
                continue
            predicate_has_been_false = True
        yield x


def _replace_ellipsis(key: IndexKeysDims, ndim: int) -> IndexKeysDims:
    """Replace ... with slices, :, : ,:.

    Examples
    --------
    >>> _replace_ellipsis((3, Ellipsis, 2), 4)
    (3, slice(None, None, None), slice(None, None, None), 2)
    >>> _replace_ellipsis((Ellipsis, None), 2)
    (slice(None, None, None), slice(None, None, None), None)
    >>> _replace_ellipsis((Ellipsis, None, Ellipsis), 2)
    (slice(None, None, None), slice(None, None, None), None)
    >>> _replace_ellipsis((Ellipsis, ("x", "y")), 2)
    (slice(None, None, None), ('x', 'y'))
    """
    # https://github.com/dask/dask/blob/569abf8e8048cbfb1d750900468dda0de7c56358/dask/array/slicing.py#L701
    _key = tuple(_drop_repeats(lambda x: x is not Ellipsis, key))
    expanded_dims = sum(i is None for i in _key)
    extra_dimensions = ndim - (len(_key) - expanded_dims - 1)
    replaced_slices = (slice(None, None, None),) * extra_dimensions

    out: IndexKeysDims = ()
    for k in _key:
        if k is Ellipsis:
            out += replaced_slices
        else:
            out += (k,)
    return out


class _SubspaceSlot:
    """Slot marking the position of the dims contributed by indexing arrays.

    It is inserted into the dims of the result where the subspace dims of the
    indexing arrays go, and replaced by them once all indices are accounted
    for.
    """

    def __repr__(self) -> str:
        return "<subspace dims>"


_subspace_slot = _SubspaceSlot()


def _check_indexing_dims(
    original_dims: Dims, indexing_dims: Dims, /, *, stacklevel: int = 2
) -> None:
    """Check if dims do not match. If it does not, something is likely wrong.

    Normally NamedArray should raise an error when it doesn't match but since indexing
    arrays is also a Array API feature we only warn by default. With
    ``xr.set_options(namedarray_dim_mismatch="error")`` a ``ValueError`` is
    raised instead.

    Examples
    --------
    Matching dims stay quiet:

    >>> _check_indexing_dims(("x", "y"), ("x", "y"))

    Mismatched dims warn:

    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     _ = warnings.simplefilter("always")
    ...     _check_indexing_dims(("x", "y"), ("y", "x"))
    ...     print(caught[0].category.__name__)
    ...
    UserWarning

    Strict mode raises instead:

    >>> import xarray as xr
    >>> with xr.set_options(namedarray_dim_mismatch="error"):
    ...     _check_indexing_dims(("x", "y"), ("y", "x"))
    ...
    Traceback (most recent call last):
    ...
    ValueError: Dimension name of indexing array does not match.
    original_dims=('x', 'y') != indexing_dims=('y', 'x')
    """
    if original_dims != indexing_dims:
        from xarray.core.options import OPTIONS

        message = (
            "Dimension name of indexing array does not match.\n"
            f"{original_dims=} != {indexing_dims=}"
        )
        if OPTIONS["namedarray_dim_mismatch"] == "error":
            raise ValueError(message)
        warnings.warn(message, stacklevel=stacklevel)


def _dims_from_tuple_indexing(dims: Dims, key: IndexKeysDims) -> Dims:
    """Get the expected dims when using tuples in __getitem__.

    Examples
    --------
    >>> _dims_from_tuple_indexing(("x", "y", "z"), ())
    ('x', 'y', 'z')
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0,))
    ('y', 'z')
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, 0))
    ('z',)
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, 0, 0))
    ()
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, 0, 0, ...))
    ()
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, ...))
    ('y', 'z')
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, ..., 0))
    ('y',)
    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, slice(0)))
    ('y', 'z')
    >>> _dims_from_tuple_indexing(("x", "y"), (None,))
    ('dim_2', 'x', 'y')
    >>> _dims_from_tuple_indexing(("x", "y"), (0, None, None, 0))
    ('dim_1', 'dim_2')
    >>> _dims_from_tuple_indexing(("x",), (..., 0))
    ()

    Indexing array is converted to dims

    >>> import numpy as np
    >>> key = (0, NamedArray((), np.array(0, dtype=int)).dims)
    >>> _dims_from_tuple_indexing(("x", "y", "z"), key)
    ('z',)
    >>> key = (0, NamedArray(("y",), np.array([0], dtype=int)).dims)
    >>> _dims_from_tuple_indexing(("x", "y", "z"), key)
    ('y', 'z')
    >>> key = (NamedArray(("x",), np.array([0])).dims, 0)
    >>> _dims_from_tuple_indexing(("x", "y", "z"), key)
    ('x', 'z')
    >>> key = (NamedArray(("x", "y"), np.array([[0]])).dims,)
    >>> _dims_from_tuple_indexing(("x",), key)
    ('x', 'y')

    Multiple indexing arrays are broadcast against one another, and their dims
    replace the indexed dims. When the indexing arrays are separated by slices
    their dims come first. (The dim names of the indexing arrays do not match
    the indexed dims, which raises a warning that is ignored here):

    >>> import warnings
    >>> key = (
    ...     NamedArray(("i",), np.array([0])).dims,
    ...     slice(None),
    ...     NamedArray(("i",), np.array([0, 1])).dims,
    ... )
    >>> with warnings.catch_warnings():
    ...     _ = warnings.simplefilter("ignore")
    ...     _dims_from_tuple_indexing(("x", "y", "z"), key)
    ...
    ('i', 'y')
    >>> key = (
    ...     NamedArray(("i",), np.array([0])).dims,
    ...     NamedArray(("i",), np.array([0, 1])).dims,
    ...     slice(None),
    ... )
    >>> with warnings.catch_warnings():
    ...     _ = warnings.simplefilter("ignore")
    ...     _dims_from_tuple_indexing(("x", "y", "z"), key)
    ...
    ('i', 'z')

    Two indexing arrays with different dim names at the same position cannot
    describe a single broadcasted indexing subspace:

    >>> key = (
    ...     NamedArray(("i",), np.array([0])).dims,
    ...     slice(None),
    ...     NamedArray(("j",), np.array([0, 1])).dims,
    ... )
    >>> with warnings.catch_warnings():
    ...     _ = warnings.simplefilter("ignore")
    ...     _dims_from_tuple_indexing(("x", "y", "z"), key)
    ...
    Traceback (most recent call last):
    ...
    NotImplementedError: cannot index with arrays having different dim names at the same position: (('i',), ('j',))

    Too many indices, as numpy words it:

    >>> _dims_from_tuple_indexing(("x", "y", "z"), (0, 0, 0, 0))
    Traceback (most recent call last):
    ...
    IndexError: too many indices for array: array is 3-dimensional, but 4 were indexed

    Raw arrays are rejected, only NamedArray dims are accepted:

    >>> _dims_from_tuple_indexing(("x", "y"), (np.array([0]),))
    Traceback (most recent call last):
    ...
    NotImplementedError: indexing with a raw ndarray is not supported; wrap it in a NamedArray
    """
    key_no_ellipsis = _replace_ellipsis(key, len(dims))

    n_indexed = sum(1 for k in key_no_ellipsis if k is not None)
    if n_indexed > len(dims):
        raise IndexError(
            f"too many indices for array: array is {len(dims)}-dimensional, "
            f"but {n_indexed} were indexed"
        )

    # Dims of the result, in order. The dims of the indexing arrays are added
    # later, and are slotted in by _subspace_slot:
    new_dims: list[Dim] = []
    # Dims that have not been indexed yet:
    remaining_dims: list[Dim] = list(dims)
    # Dims of each indexing array (integer array), which are broadcast against
    # one another and replace the indexed dims in the result:
    index_dims_list: list[Dims] = []

    for k in key_no_ellipsis:
        if k is None:
            # None adds 1 dimension:
            _dims = (*new_dims, *remaining_dims)
            new_dims.append(_new_unique_dim_name(_dims))
        elif isinstance(k, int):
            # Integer removes 1 dimension:
            remaining_dims.pop(0)
        elif isinstance(k, slice):
            # Slice retains the dimension:
            new_dims.append(remaining_dims.pop(0))
        elif isinstance(k, tuple):
            index_dims = k
            if not index_dims:
                # A 0-dimensional indexing array removes 1 dimension:
                remaining_dims.pop(0)
            else:
                # An indexing array removes the indexed dimension, but adds its
                # own dims (broadcast with the other indexing arrays) instead:
                indexed_dim = remaining_dims.pop(0)
                # Warn only when the indexed dim is missing entirely: an
                # indexing array may carry the indexed dim among its own dims,
                # which _check_indexing_dims' strict equality would flag.
                if indexed_dim not in index_dims:
                    _check_indexing_dims((indexed_dim,), index_dims)
                index_dims_list.append(index_dims)
                new_dims.append(_subspace_slot)
        else:
            # TODO: the remaining index keys of the Array API indexing spec (for
            # example boolean and non-integer arrays) are not handled yet:
            raise NotImplementedError(
                f"indexing with a raw {type(k).__name__} is not supported;"
                " wrap it in a NamedArray"
            )

    # Dims that were not indexed are retained:
    new_dims.extend(remaining_dims)

    if index_dims_list:
        # Broadcast the indexing arrays against one another. Their dims are
        # aligned by their trailing dims, exactly like their shapes are:
        ndim = max(len(index_dims) for index_dims in index_dims_list)
        subspace_dims: list[Dim] = []
        for n in range(ndim):
            names: set[Dim] = set()
            for index_dims in index_dims_list:
                offset = len(index_dims) - ndim + n
                if offset >= 0:
                    names.add(index_dims[offset])
            if len(names) > 1:
                raise NotImplementedError(
                    "cannot index with arrays having different dim names at the same "
                    f"position: {tuple(index_dims_list)}"
                )
            subspace_dims.append(names.pop())

        slot_positions = [i for i, dim in enumerate(new_dims) if dim is _subspace_slot]
        slots_adjacent = slot_positions == list(
            range(slot_positions[0], slot_positions[-1] + 1)
        )
        new_dims = [dim for dim in new_dims if dim is not _subspace_slot]
        # Indexing arrays that are separated by slices contribute their dims
        # first, otherwise their dims are inserted where the indexed dims were:
        insert_at = slot_positions[0] if slots_adjacent else 0
        new_dims[insert_at:insert_at] = subspace_dims

    return tuple(new_dims)


def _atleast1d_dims(dims: Dims) -> Dims:
    """Set dims atleast 1-dimensional.

    Examples
    --------
    >>> _atleast1d_dims(())
    ('dim_0',)
    >>> _atleast1d_dims(("x",))
    ('x',)
    >>> _atleast1d_dims(("x", "y"))
    ('x', 'y')
    """
    return (_new_unique_dim_name(dims),) if len(dims) < 1 else dims


def _flatten_dims(dims: Dims) -> Dims:
    """Flatten multidimensional dims to 1-dimensional.

    Examples
    --------
    >>> _flatten_dims(())
    ()
    >>> _flatten_dims(("x",))
    ('x',)
    >>> _flatten_dims(("x", "y"))
    (('x', 'y'),)
    """
    return (dims,) if len(dims) > 1 else dims


def _move_dims(dims: Dims, source: AxisLike, destination: AxisLike) -> Dims:
    """Move dims position in source to the destination position.

    Examples
    --------
    >>> _move_dims(("x", "y", "z"), 0, -1)
    ('y', 'z', 'x')
    >>> _move_dims(("x", "y", "z"), -1, 0)
    ('z', 'x', 'y')
    >>> _move_dims(("x", "y", "z"), (0, 1), (-1, -2))
    ('z', 'y', 'x')
    >>> _move_dims(("x", "y", "z"), (0, 1, 2), (-1, -2, -3))
    ('z', 'y', 'x')
    >>> _move_dims(("x", "y", "z"), 0, 1)
    ('y', 'x', 'z')
    """
    _ndim = len(dims)
    _source = _normalize_axis_tuple(source, _ndim)
    _destination = _normalize_axis_tuple(destination, _ndim)
    order = [n for n in range(_ndim) if n not in _source]
    for dest, src in sorted(zip(_destination, _source, strict=True)):
        order.insert(dest, src)

    return tuple(dims[i] for i in order)


def _reduce_dims(dims: Dims, *, axis: AxisLike | None, keepdims: bool) -> Dims:
    """Reduce dims according to axis.

    Examples
    --------
    >>> _reduce_dims(("x", "y", "z"), axis=None, keepdims=False)
    ()
    >>> _reduce_dims(("x", "y", "z"), axis=1, keepdims=False)
    ('x', 'z')
    >>> _reduce_dims(("x", "y", "z"), axis=-1, keepdims=False)
    ('x', 'y')

    keepdims retains the same dims

    >>> _reduce_dims(("x", "y", "z"), axis=-1, keepdims=True)
    ('x', 'y', 'z')
    """
    if keepdims:
        return dims

    ndim = len(dims)
    if axis is None:
        _axis = tuple(v for v in range(ndim))
    else:
        _axis = _normalize_axis_tuple(axis, ndim)

    k: IndexKeys = (slice(None),) * ndim
    key = list(k)
    for v in _axis:
        key[v] = 0

    return _dims_from_tuple_indexing(dims, tuple(key))


def _squeeze_dims(dims: Dims, shape: Shape, axis: AxisLike) -> Dims:
    """Squeeze dims.

    Examples
    --------
    >>> _squeeze_dims(("x", "y", "z"), (0, 2, 1), (0, 2))
    ('y',)
    """
    sizes = dict(zip(dims, shape, strict=True))
    for a in _normalize_axis_tuple(axis, len(dims)):
        d = dims[a]
        if sizes[d] < 2:
            sizes.pop(d)

    return tuple(sizes.keys())


def _raise_if_any_duplicate_dimensions(
    dims: Dims, err_context: str = "This function"
) -> None:
    if len(set(dims)) < len(dims):
        repeated_dims = {d for d in dims if dims.count(d) > 1}
        raise ValueError(
            f"{err_context} cannot handle duplicate dimensions, "
            f"but dimensions {repeated_dims} appear more than once on this object's dims: {dims}"
        )


def _isunknown_size(size: int | float | None) -> bool:
    """Check if a size is unknown.

    Lazy chunk managers (e.g. dask) use nan for unknown chunk sizes, while
    ``None`` is used by the Array API for unknown sizes.

    Examples
    --------
    >>> _isunknown_size(2)
    False
    >>> _isunknown_size(None)
    True
    >>> import numpy as np
    >>> _isunknown_size(np.nan)
    True
    >>> _isunknown_size(math.nan)
    True
    """
    if size is None:
        return True
    # TODO: math.isnan should not be needed for array api, but dask still uses np.nan:
    return math.isnan(size)


def _broadcast_dims(*arrays: NamedArray[Any, Any]) -> tuple[Dims, Shape]:
    """Get the expected broadcasted dims.

    Examples
    --------
    >>> import numpy as np
    >>> a = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> _broadcast_dims(a)
    (('x', 'y', 'z'), (5, 3, 4))

    Broadcasting 0- and 1-sized dims

    >>> a = NamedArray(("x", "y", "z"), np.zeros((0, 3, 4)))
    >>> b = NamedArray(("x", "y", "z"), np.zeros((1, 3, 4)))
    >>> _broadcast_dims(a, b)
    (('x', 'y', 'z'), (0, 3, 4))
    >>> _broadcast_dims(b, a)
    (('x', 'y', 'z'), (0, 3, 4))

    >>> a = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> b = NamedArray(("x", "y", "z"), np.zeros((1, 3, 4)))
    >>> _broadcast_dims(a, b)
    (('x', 'y', 'z'), (5, 3, 4))

    >>> a = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> b = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> _broadcast_dims(a, b)
    (('x', 'y', 'z'), (5, 3, 4))

    Broadcasting different dims

    >>> a = NamedArray(("x",), np.zeros((5,)))
    >>> b = NamedArray(("y",), np.zeros((3,)))
    >>> _broadcast_dims(a, b)
    (('x', 'y'), (5, 3))

    >>> a = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> b = NamedArray(("y", "z"), np.zeros((3, 4)))
    >>> _broadcast_dims(a, b)
    (('x', 'y', 'z'), (5, 3, 4))
    >>> _broadcast_dims(b, a)
    (('x', 'y', 'z'), (5, 3, 4))


    # Errors

    >>> a = NamedArray(("x", "y", "z"), np.zeros((5, 3, 4)))
    >>> b = NamedArray(("x", "y", "z"), np.zeros((2, 3, 4)))
    >>> _broadcast_dims(a, b)
    Traceback (most recent call last):
     ...
    ValueError: operands could not be broadcast together with dims = (('x', 'y', 'z'), ('x', 'y', 'z')) and shapes = ((5, 3, 4), (2, 3, 4)): conflicting dim 'x' has sizes 2 and 5

    >>> b = NamedArray(("x", "y", "z"), np.zeros((0, 3, 4)))
    >>> _broadcast_dims(a, b)
    Traceback (most recent call last):
     ...
    ValueError: operands could not be broadcast together with dims = (('x', 'y', 'z'), ('x', 'y', 'z')) and shapes = ((5, 3, 4), (0, 3, 4)): conflicting dim 'x' has sizes 0 and 5
    """
    return _broadcast_dims_and_shapes(*((a.dims, a.shape) for a in arrays))


def _broadcast_dims_and_shapes(
    *dims_and_shapes: tuple[Dims, Shape],
) -> tuple[Dims, Shape]:
    """Broadcast ``(dims, shape)`` pairs against one another.

    Same as :py:func:`_broadcast_dims`, but takes dims and shapes instead of
    :py:class:`NamedArray <xarray.NamedArray>` objects.

    Examples
    --------
    >>> _broadcast_dims_and_shapes(
    ...     (("x", "y", "z"), (5, 3, 4)),
    ... )
    (('x', 'y', 'z'), (5, 3, 4))
    >>> _broadcast_dims_and_shapes((("x",), (5,)), (("y",), (3,)))
    (('x', 'y'), (5, 3))
    >>> _broadcast_dims_and_shapes((("x", "y", "z"), (5, 3, 4)), (("y", "z"), (3, 4)))
    (('x', 'y', 'z'), (5, 3, 4))
    >>> _broadcast_dims_and_shapes((("y", "z"), (3, 4)), (("x", "y", "z"), (5, 3, 4)))
    (('x', 'y', 'z'), (5, 3, 4))
    >>> _broadcast_dims_and_shapes((("x",), (0,)), (("x",), (1,)))
    (('x',), (0,))

    Unknown sizes (``None`` for the Array API, ``nan`` for lazy dask) never
    clash with known sizes. The known size then wins, since it pins the
    broadcast size, with one exception: a size of 1 does not pin it (the
    unknown size may be larger), so the result stays unknown -- as dask does:

    >>> _broadcast_dims_and_shapes((("x",), (None,)), (("x",), (5,)))
    (('x',), (5,))
    >>> _broadcast_dims_and_shapes((("x",), (None,)), (("x",), (1,)))
    (('x',), (None,))
    >>> _broadcast_dims_and_shapes((("x",), (1,)), (("x",), (None,)))
    (('x',), (None,))

    Errors

    >>> _broadcast_dims_and_shapes((("x",), (3,)), (("x",), (2,)))
    Traceback (most recent call last):
     ...
    ValueError: operands could not be broadcast together with dims = (('x',), ('x',)) and shapes = ((3,), (2,)): conflicting dim 'x' has sizes 2 and 3

    >>> _broadcast_dims_and_shapes((("x",), (0,)), (("x",), (5,)))
    Traceback (most recent call last):
     ...
    ValueError: operands could not be broadcast together with dims = (('x',), ('x',)) and shapes = ((0,), (5,)): conflicting dim 'x' has sizes 5 and 0
    """
    DEFAULT_SIZE = -1

    all_dims = tuple(dims for dims, _ in dims_and_shapes)
    all_shapes = tuple(shape for _, shape in dims_and_shapes)

    sizes: dict[Any, Any] = {}
    for dims, shape in zip(
        zip_longest(*map(reversed, all_dims), fillvalue=_default),
        zip_longest(*map(reversed, all_shapes), fillvalue=DEFAULT_SIZE),
        strict=False,
    ):
        for d, s in zip(reversed(dims), reversed(shape), strict=False):
            if isinstance(d, Default):
                continue

            s_prev = sizes.get(d, DEFAULT_SIZE)

            if s_prev == DEFAULT_SIZE:
                sizes[d] = s
            elif _isunknown_size(s):
                # Unknown (lazy dask / Array API) sizes never override known
                # sizes, nor an earlier unknown placeholder -- except a 1,
                # which can never pin the broadcast size: the unknown size may
                # be larger, so the result stays unknown (as dask propagates
                # its nan through size-1 operands):
                if s_prev == 1:
                    sizes[d] = s
            elif _isunknown_size(s_prev):
                # Known sizes replace unknown placeholders, unless the known
                # size is 1 (which does not pin the size, see above):
                if s != 1:
                    sizes[d] = s
            elif s_prev == 1:
                # A recorded 1 gives way to any known size:
                sizes[d] = s
            elif not (s in (s_prev, 1)):
                # Like numpy and the array API, size 0 is a real size, not a
                # broadcastable stand-in (0 vs 1 broadcasts to 0):
                raise ValueError(
                    "operands could not be broadcast together with "
                    f"dims = {all_dims} and shapes = {all_shapes}: "
                    f"conflicting dim {d!r} has sizes {s_prev} and {s}"
                )

    out_dims: Dims = tuple(reversed(sizes.keys()))
    out_shape: Shape = tuple(reversed(sizes.values()))
    return out_dims, out_shape


if __name__ == "__main__":
    import doctest

    doctest.testmod()
