from __future__ import annotations

import copy
import math
import operator
import warnings
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from itertools import starmap
from types import EllipsisType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Never,
    cast,
    overload,
    override,
)

import numpy as np

# TODO: get rid of this after migrating this class to array API
from xarray.core import dtypes, formatting, formatting_html
from xarray.core.indexing import (
    ExplicitlyIndexed,
    ImplicitToExplicitIndexingAdapter,
    OuterIndexer,
)
from xarray.namedarray._aggregations import NamedArrayAggregations
from xarray.namedarray._typing import (
    Default,
    DimType_co,
    DType_co,
    ErrorHandlingWithWarn,
    ShapeType_co,
    SupportsImag,
    SupportsReal,
    _arrayfunction_or_api,
    _default,
    _sparsearrayfunction_or_api,
    arrayapi,
    chunkedarray,
    duckarray,
)
from xarray.namedarray.parallelcompat import guess_chunkmanager
from xarray.namedarray.pycompat import to_numpy
from xarray.namedarray.utils import (
    either_dict_or_kwargs,
    infix_dims,
    is_dict_like,
    is_duck_dask_array,
    to_0d_object_array,
)

if TYPE_CHECKING:
    from enum import IntEnum
    from types import ModuleType

    from numpy.typing import ArrayLike, NDArray

    from xarray.core.types import T_Chunks
    from xarray.namedarray._typing import (
        AttrsLike,
        Chunks,
        Device,
        DimsLike,
        DType,
        IndexKey,
        IntOrUnknown,
        NestedList,
        Shape,
        duckarray,
    )
    from xarray.namedarray.parallelcompat import ChunkManagerEntrypoint

    try:
        from dask.typing import (
            Graph,
            NestedKeys,
            PostComputeCallable,
            PostPersistCallable,
            SchedulerGetCallable,
        )
    except ImportError:
        Graph: Any  # type: ignore[no-redef]
        NestedKeys: Any  # type: ignore[no-redef]
        SchedulerGetCallable: Any  # type: ignore[no-redef]
        PostComputeCallable: Any  # type: ignore[no-redef]
        PostPersistCallable: Any  # type: ignore[no-redef]

    from typing import Self


@overload
def _new[ShapeType_co, DType_co: np.dtype[Any], DimType_co: Hashable](
    x: NamedArray[ShapeType_co, DType_co, DimType_co],
    dims: Default = ...,
    data: Default = ...,
    attrs: AttrsLike | Default = ...,
) -> NamedArray[ShapeType_co, DType_co, DimType_co]: ...


@overload
def _new[
    ShapeType_co,
    DType_co: np.dtype[Any],
    DimType_co: Hashable,
    DimType: Hashable,
](
    x: NamedArray[ShapeType_co, DType_co, DimType_co],
    dims: Iterable[DimType] = ...,
    data: Default = ...,
    attrs: AttrsLike | Default = ...,
) -> NamedArray[ShapeType_co, DType_co, DimType]: ...


@overload
def _new[
    DType_co: np.dtype[Any],
    DimType_co: Hashable,
    ShapeType,
    DType: np.dtype[Any],
](
    x: NamedArray[Any, DType_co, DimType_co],
    dims: Default = ...,
    data: duckarray[ShapeType, DType] = ...,
    attrs: AttrsLike | Default = ...,
) -> NamedArray[ShapeType, DType, DimType_co]: ...


@overload
def _new[
    DType_co: np.dtype[Any],
    DimType_co: Hashable,
    DimType: Hashable,
    ShapeType,
    DType: np.dtype[Any],
](
    x: NamedArray[Any, DType_co, DimType_co],
    dims: Iterable[DimType] = ...,
    data: duckarray[ShapeType, DType] = ...,
    attrs: AttrsLike | Default = ...,
) -> NamedArray[ShapeType, DType, DimType]: ...


def _new[
    DType_co: np.dtype[Any],
    DimType_co: Hashable,
    DimType: Hashable,
    ShapeType,
    DType: np.dtype[Any],
](
    x: NamedArray[Any, DType_co, DimType_co],
    dims: Iterable[DimType] | Default = _default,
    data: duckarray[ShapeType, DType] | Default = _default,
    attrs: AttrsLike | Default = _default,
) -> (
    NamedArray[ShapeType, DType, DimType]
    | NamedArray[ShapeType, DType, DimType_co]
    | NamedArray[Any, DType_co, DimType_co]
    | NamedArray[Any, DType_co, DimType]
):
    """Create a new array with new typing information.

    Parameters
    ----------
    x : NamedArray
        Array to create a new array from
    dims : Iterable of Hashable, optional
        Name(s) of the dimension(s).
        Will copy the dims from x by default.
    data : duckarray, optional
        The actual data that populates the array. Should match the
        shape specified by `dims`.
        Will copy the data from x by default.
    attrs : dict, optional
        A dictionary containing any additional information or
        attributes you want to store with the array.
        Will copy the attrs from x by default.
    """
    dims_ = copy.copy(x._dims) if dims is _default else dims
    attrs_ = copy.copy(x._attrs) if attrs is _default else attrs
    data_ = copy.copy(x._data) if data is _default else data

    return type(x)(dims_, data_, attrs_)  # type: ignore[arg-type]


@overload
def from_array[DimType_co: Hashable, ShapeType, DType: np.dtype[Any]](
    dims: Iterable[DimType_co],
    data: duckarray[ShapeType, DType],
    attrs: AttrsLike = ...,
) -> NamedArray[ShapeType, DType, DimType_co]: ...


# Python scalars and lists, which numpy converts to arrays of a known dtype. They
# are tried in order, so e.g. a list literal of ints is not taken for a list of
# floats. An empty list becomes float64.
@overload
def from_array[DimType_co: Hashable](  # type: ignore[overload-overlap]
    dims: Iterable[DimType_co],
    data: list[Never],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.float64], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](  # type: ignore[overload-overlap]
    dims: Iterable[DimType_co],
    data: bool | NestedList[bool],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.bool_], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](
    dims: Iterable[DimType_co],
    data: int | NestedList[int],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.int_], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](
    dims: Iterable[DimType_co],
    data: float | NestedList[float],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.float64], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](
    dims: Iterable[DimType_co],
    data: complex | NestedList[complex],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.complex128], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](
    dims: Iterable[DimType_co],
    data: str | NestedList[str],
    attrs: AttrsLike = ...,
) -> NamedArray[Any, np.dtype[np.str_], DimType_co]: ...


@overload
def from_array[DimType_co: Hashable](
    dims: Iterable[DimType_co],
    data: ArrayLike,
    attrs: AttrsLike = ...,
) -> NamedArray[Any, Any, DimType_co]: ...


def from_array[DimType_co: Hashable, ShapeType, DType: np.dtype[Any]](
    dims: Iterable[DimType_co],
    data: duckarray[ShapeType, DType] | ArrayLike,
    attrs: AttrsLike = None,
) -> NamedArray[ShapeType, DType, DimType_co] | NamedArray[Any, Any, DimType_co]:
    """Create a Named array from an array-like object.

    Parameters
    ----------
    dims : str or iterable of str
        Name(s) of the dimension(s).
    data : T_DuckArray or ArrayLike
        The actual data that populates the array. Should match the
        shape specified by `dims`.
    attrs : dict, optional
        A dictionary containing any additional information or
        attributes you want to store with the array.
        Default is None, meaning no attributes will be stored.
    """
    if isinstance(data, NamedArray):
        raise TypeError(
            "Array is already a Named array. Use 'data.data' to retrieve the data array"
        )

    # TODO: dask.array.ma.MaskedArray also exists, better way?
    if isinstance(data, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(data)
        if mask.any():
            # TODO: requires refactoring/vendoring xarray.core.dtypes and
            # xarray.core.duck_array_ops
            raise NotImplementedError("MaskedArray is not supported yet")

        return NamedArray(dims, data, attrs)

    if isinstance(data, _arrayfunction_or_api) and not isinstance(data, np.generic):
        return NamedArray(dims, data, attrs)

    if isinstance(data, tuple):
        return NamedArray(dims, to_0d_object_array(data), attrs)

    # validate whether the data is valid data types.
    return NamedArray(dims, np.asarray(data), attrs)


# Variance of the type parameters:
# All three (shape, dtype, dims) are covariant, e.g. a
# NamedArray[Any, dtype[float64], Literal["x"]] is usable as a
# NamedArray[Any, dtype[Any], str]. This is the same as numpy's ndarray.
#
# This is not fully sound: the `data` and `dims` setters (and some methods, e.g.
# `get_axis_num`) take the type variables as input. Assigning through an upcast
# reference can therefore make the static type wrong. We accept this:
# - The setters are typed with the class type variables on purpose, so that
#   assigning e.g. int data to a NamedArray typed as float64 is still caught in
#   the common (non-upcast) case. Typing them loosely, as numpy does, would hide
#   these mistakes without making anything sound.
# - The shape and number of dims are checked at runtime by the setters anyway.
# - A fully sound alternative is an immutable NamedArray without setters, which
#   would be a breaking API change.
#
# PEP 695 type parameters are not used here, because their variance is inferred
# and the setters would make NamedArray invariant. Hence the explicitly covariant
# TypeVars with `Generic`.
class NamedArray(
    NamedArrayAggregations[DimType_co],
    Generic[ShapeType_co, DType_co, DimType_co],  # noqa: UP046
):
    """A wrapper around duck arrays with named dimensions and attributes.

    Together, the data, dimensions and attributes describe a single Array.
    Numeric operations on this object implement array broadcasting and
    dimension alignment based on dimension names,
    rather than axis order.


    Parameters
    ----------
    dims : str or iterable of hashable
        Name(s) of the dimension(s).
    data : array-like or duck-array
        The actual data that populates the array. Should match the
        shape specified by `dims`.
    attrs : dict, optional
        A dictionary containing any additional information or
        attributes you want to store with the array.
        Default is None, meaning no attributes will be stored.

    Raises
    ------
    ValueError
        If the `dims` length does not match the number of data dimensions (ndim).


    Examples
    --------
    >>> data = np.array([1.5, 2, 3], dtype=float)
    >>> narr = NamedArray(("x",), data, {"units": "m"})  # TODO: Better name than narr?
    """

    __slots__ = ("_attrs", "_data", "_dims")

    _data: duckarray[Any, DType_co]
    _dims: tuple[DimType_co, ...]
    _attrs: dict[Any, Any] | None

    def __init__(
        self,
        dims: Iterable[DimType_co],  # str = Iterable[str]
        data: duckarray[Any, DType_co],
        attrs: AttrsLike = None,
    ) -> None:
        self._data = data
        self._dims = self._parse_dimensions(dims)
        self._attrs = dict(attrs) if attrs else None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        if NamedArray in cls.__bases__ and (cls._new == NamedArray._new):
            # Type hinting does not work for subclasses unless _new is
            # overridden with the correct class.
            raise TypeError(
                "Subclasses of `NamedArray` must override the `_new` method."
            )
        super().__init_subclass__(**kwargs)

    @overload
    def _new(
        self,
        dims: Default = ...,
        data: Default = ...,
        attrs: AttrsLike | Default = ...,
    ) -> NamedArray[ShapeType_co, DType_co, DimType_co]: ...

    @overload
    def _new[DimType: Hashable](
        self,
        dims: Iterable[DimType] = ...,
        data: Default = ...,
        attrs: AttrsLike | Default = ...,
    ) -> NamedArray[ShapeType_co, DType_co, DimType]: ...

    @overload
    def _new[ShapeType, DType: np.dtype[Any]](
        self,
        dims: Default = ...,
        data: duckarray[ShapeType, DType] = ...,
        attrs: AttrsLike | Default = ...,
    ) -> NamedArray[ShapeType, DType, DimType_co]: ...

    @overload
    def _new[DimType: Hashable, ShapeType, DType: np.dtype[Any]](
        self,
        dims: Iterable[DimType] = ...,
        data: duckarray[ShapeType, DType] = ...,
        attrs: AttrsLike | Default = ...,
    ) -> NamedArray[ShapeType, DType, DimType]: ...

    def _new[DimType: Hashable, DType: np.dtype[Any], ShapeType](
        self,
        dims: Iterable[DimType] | Default = _default,
        data: duckarray[Any, DType] | Default = _default,
        attrs: AttrsLike | Default = _default,
    ) -> (
        NamedArray[ShapeType, DType, DimType_co]
        | NamedArray[ShapeType, DType, DimType]
        | NamedArray[ShapeType_co, DType_co, DimType_co]
        | NamedArray[ShapeType_co, DType_co, DimType]
    ):
        """Create a new array with new typing information.

        _new has to be reimplemented each time NamedArray is subclassed,
        otherwise type hints will not be correct. The same is likely true
        for methods that relied on _new.

        Parameters
        ----------
        dims : Iterable of Hashable, optional
            Name(s) of the dimension(s).
            Will copy the dims from x by default.
        data : duckarray, optional
            The actual data that populates the array. Should match the
            shape specified by `dims`.
            Will copy the data from x by default.
        attrs : dict, optional
            A dictionary containing any additional information or
            attributes you want to store with the array.
            Will copy the attrs from x by default.
        """
        return _new(self, dims, data, attrs)

    def _replace[DimType: Hashable](
        self,
        dims: Iterable[DimType] | Default = _default,
        data: duckarray[ShapeType_co, DType_co] | Default = _default,
        attrs: AttrsLike | Default = _default,
    ) -> Self:
        """Create a new array with the same typing information.

        The types for each argument cannot change,
        use self._new if that is a risk.

        Parameters
        ----------
        dims : Iterable of Hashable, optional
            Name(s) of the dimension(s).
            Will copy the dims from x by default.
        data : duckarray, optional
            The actual data that populates the array. Should match the
            shape specified by `dims`.
            Will copy the data from x by default.
        attrs : dict, optional
            A dictionary containing any additional information or
            attributes you want to store with the array.
            Will copy the attrs from x by default.
        """
        return cast("Self", self._new(dims, data, attrs))

    def _copy(
        self,
        deep: bool = True,
        data: duckarray[ShapeType_co, DType_co] | None = None,
        memo: dict[int, Any] | None = None,
    ) -> Self:
        if data is None:
            ndata = self._data
            if deep:
                ndata = copy.deepcopy(ndata, memo=memo)
        else:
            ndata = data
            self._check_shape(ndata)

        attrs = (
            copy.deepcopy(self._attrs, memo=memo) if deep else copy.copy(self._attrs)
        )

        return self._replace(data=ndata, attrs=attrs)

    def __copy__(self) -> Self:
        return self._copy(deep=False)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        return self._copy(deep=True, memo=memo)

    def copy(
        self,
        deep: bool = True,
        data: duckarray[ShapeType_co, DType_co] | None = None,
    ) -> Self:
        """Return a copy of this object.

        If `deep=True`, the data array is loaded into memory and copied onto
        the new object. Dimensions, attributes and encodings are always copied.

        Use `data` to create a new object with the same structure as
        original but entirely new data.

        Parameters
        ----------
        deep : bool, default: True
            Whether the data array is loaded into memory and copied onto
            the new object. Default is True.
        data : array_like, optional
            Data to use in the new object. Must have same shape as original.
            When `data` is used, `deep` is ignored.

        Returns
        -------
        object : NamedArray
            New object with dimensions, attributes, and optionally
            data copied from original.


        """
        return self._copy(deep=deep, data=data)

    @property
    def ndim(self) -> int:
        """Number of array dimensions.

        See Also
        --------
        numpy.ndarray.ndim
        """
        return len(self.shape)

    @property
    def size(self) -> IntOrUnknown:
        """Number of elements in the array.

        Equal to ``np.prod(a.shape)``, i.e., the product of the array’s dimensions.

        See Also
        --------
        numpy.ndarray.size
        """
        return math.prod(self.shape)

    def __len__(self) -> IntOrUnknown:
        try:
            return self.shape[0]
        except Exception as exc:
            raise TypeError("len() of unsized object") from exc

    # < Array api >

    # def _maybe_asarray(
    #     self, x: bool | int | float | complex | NamedArray[Any, Any]
    # ) -> NamedArray[Any, Any]:
    #     """
    #     If x is a scalar, use asarray with the same dtype as self.
    #     If it is namedarray already, respect the dtype and return it.

    #     Array API always promotes scalars to the same dtype as the other array.
    #     Arrays are promoted according to result_types.
    #     """
    #     from xarray.namedarray._array_api import asarray

    #     if isinstance(x, NamedArray):
    #         # x is proper array. Respect the chosen dtype.
    #         return x
    #     # x is a scalar. Use the same dtype as self.
    #     # TODO: Is this a good idea? x[Any, int] + 1.4 => int result then.
    #     return asarray(x, dtype=self.dtype)

    def _promote_scalar(
        self: NamedArray[Any, Any],
        scalar: bool | int | float | complex,
        dtype_category: str | None = None,
        func_name: str = "",
    ) -> NamedArray[Any, Any]:
        """Return a promoted version of a Python scalar appropriate for use with operations on x.

        This may raise an OverflowError in cases where the scalar is an
        integer that is too large to fit in a NumPy integer dtype, or
        TypeError when the scalar type is incompatible with the dtype of x.

        Examples
        --------
        >>> import numpy as np
        >>> x = NamedArray((), np.array(-2, dtype=np.int8))
        >>> x._promote_scalar(3)
        <xarray.NamedArray ()> Size: 1B
        array(3, dtype=int8)
        """
        from xarray.namedarray._array_api import asarray, iinfo
        from xarray.namedarray._array_api._dtypes import (
            _boolean_dtypes,
            _dtype_categories,
            _floating_dtypes,
            _integer_dtypes,
        )

        if dtype_category is not None:
            _allowed_dtypes = _dtype_categories[dtype_category]
            if self.dtype not in _allowed_dtypes:
                raise TypeError(
                    f"Only {dtype_category} dtypes are allowed in {func_name}. "
                    "Got {self.dtype}."
                )

        # Note: Only Python scalar types that match the array dtype are
        # allowed.
        if isinstance(scalar, bool):
            if self.dtype not in _boolean_dtypes:
                raise TypeError(
                    "Python bool scalars can only be promoted with bool arrays"
                )
        elif isinstance(scalar, int):
            if self.dtype in _boolean_dtypes:
                raise TypeError(
                    "Python int scalars cannot be promoted with bool arrays"
                )
            if self.dtype in _integer_dtypes:
                info = iinfo(self.dtype)
                if not (info.min <= scalar <= info.max):
                    raise OverflowError(
                        "Python int scalars must be within the bounds of the dtype for integer arrays"
                    )
            # int + array(floating) is allowed
        elif isinstance(scalar, float):
            if self.dtype not in _floating_dtypes:
                raise TypeError(
                    "Python float scalars can only be promoted with floating-point arrays."
                )
        elif isinstance(scalar, complex):
            if self.dtype not in _floating_dtypes:
                raise TypeError(
                    "Python complex scalars can only be promoted with floating-point arrays."
                )
        else:
            raise TypeError("'scalar' must be a Python scalar")

        # Note: scalars are unconditionally cast to the same dtype as the
        # array.

        # Note: the spec only specifies integer-dtype/int promotion
        # behavior for integers within the bounds of the integer dtype.
        # Outside of those bounds we use the default NumPy behavior (either
        # cast or raise OverflowError).
        # a dummy device cannot be handed to the data namespace:
        return asarray(scalar, dtype=self.dtype, device=self.device)

    def _inplace_op(
        self,
        op: Callable[
            [duckarray[Any, DType_co], duckarray[Any, Any]], duckarray[Any, DType_co]
        ],
        other: bool | int | float | complex | NamedArray[Any, Any],
    ) -> None:
        """Apply an in-place operator to the underlying data array.

        The other operand is promoted to a data array first, so that the
        operator is only ever handed duck arrays. Note that the duck array
        protocols do not cover the in-place operators: the signature keeps the
        dtype of the first operand (in-place ops keep it), while the second
        operand's shape and dtype genuinely change under promotion and so stay
        unknown.
        """
        _other = (
            other._data
            if isinstance(other, NamedArray)
            else self._promote_scalar(other)._data
        )
        self._data = op(self._data, _other)

    # Required methods below:

    def __abs__(self, /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import abs

        return abs(self)

    def __add__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import add

        return add(self, other)

    def __and__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_and

        return bitwise_and(self, other)

    def __array_namespace__(self, /, *, api_version: str | None = None) -> ModuleType:
        if api_version is not None and api_version not in (
            "2021.12",
            "2022.12",
            "2023.12",
            "2024.12",
        ):
            raise ValueError(f"Unrecognized array API version: {api_version!r}")
        import xarray.namedarray._array_api as array_api

        return array_api

    # Note: the conversions below are not part of the duck array protocols,
    # so the data array has to be cast before calling them:
    def __bool__(self, /) -> bool:
        return bool(cast(Any, self._data).__bool__())

    def __complex__(self, /) -> complex:
        return complex(cast(Any, self._data).__complex__())

    def __dlpack__(
        self,
        /,
        *,
        # the DLPack stream is a C-API capsule whose concrete type is
        # implementation-specific, so it has no static type to narrow to:
        stream: Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[IntEnum, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        return cast(Any, self._data).__dlpack__(
            stream=stream, max_version=max_version, dl_device=dl_device, copy=copy
        )

    def __dlpack_device__(self, /) -> tuple[IntEnum, int]:
        return cast("tuple[IntEnum, int]", cast(Any, self._data).__dlpack_device__())

    def __eq__(  # type: ignore[override]
        self, other: float | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import equal

        return equal(self, other)

    def __float__(self, /) -> float:
        return float(cast(Any, self._data).__float__())

    def __floordiv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import floor_divide

        return floor_divide(self, other)

    def __ge__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import greater_equal

        return greater_equal(self, other)

    def __getitem__(
        self,
        key: NamedArray[Any, Any]
        | IndexKey
        | tuple[NamedArray[Any, Any] | IndexKey, ...],
    ) -> NamedArray[Any, Any]:
        """Return self[key].

        Some rules:
        * Integer, removes the dim.
        * Slice and ellipsis, maintains same dim.
        * None, adds a dim.
        * integer array, removes the dim if 1 sized(?)
        * boolean array,
        * tuple follows above but on that specific axis.

        Examples
        --------
        Basic indexing:

        >>> x = NamedArray(("x",), np.array([3, 5, 7]))
        >>> x[0]
        <xarray.NamedArray ()> Size: 8B
        np.int64(3)
        >>> x[-1]
        <xarray.NamedArray ()> Size: 8B
        np.int64(7)
        >>> x[0:2]
        <xarray.NamedArray (x: 2)> Size: 16B
        array([3, 5])
        >>> x[None]
        <xarray.NamedArray (dim_1: 1, x: 3)> Size: 24B
        array([[3, 5, 7]])
        >>> x[...]
        <xarray.NamedArray (x: 3)> Size: 24B
        array([3, 5, 7])

        Indexing with integer array:

        >>> key = NamedArray(("x",), np.array([0, 0, 0, -1], dtype=int))
        >>> x[key]
        <xarray.NamedArray (x: 4)> Size: 32B
        array([3, 3, 3, 7])

        Indexing with boolean array:

        >>> key = NamedArray(("x",), np.array([1, 0, 1], dtype=bool))
        >>> x[key]
        <xarray.NamedArray (x: 2)> Size: 16B
        array([3, 7])
        >>> key = NamedArray(("x",), np.array([0, 0, 0], dtype=bool))
        >>> x[key]
        <xarray.NamedArray (x: 0)> Size: 0B
        array([], dtype=int64)

        Multidmensional basic indexing:

        >>> x = NamedArray(
        ...     ("z", "y", "x"), np.array([[[1], [2], [3]], [[4], [5], [6]]])
        ... )
        >>> x[0, 0, 0]
        <xarray.NamedArray ()> Size: 8B
        np.int64(1)
        >>> x[1:2]
        <xarray.NamedArray (z: 1, y: 3, x: 1)> Size: 24B
        array([[[4],
                [5],
                [6]]])
        >>> x[:, None, :, :]
        <xarray.NamedArray (z: 2, dim_3: 1, y: 3, x: 1)> Size: 48B
        array([[[[1],
                 [2],
                 [3]]],
        <BLANKLINE>
        <BLANKLINE>
               [[[4],
                 [5],
                 [6]]]])
        >>> x[..., 0]
        <xarray.NamedArray (z: 2, y: 3)> Size: 48B
        array([[1, 2, 3],
               [4, 5, 6]])

        Multidimensional indexing with integer array:

        >>> x = NamedArray(
        ...     ("z", "y", "x"), np.array([[[1], [2], [3]], [[4], [5], [6]]])
        ... )
        >>> key = NamedArray(("z",), np.array([1, -1]))
        >>> x[key]
        <xarray.NamedArray (z: 2, y: 3, x: 1)> Size: 48B
        array([[[4],
                [5],
                [6]],
        <BLANKLINE>
               [[4],
                [5],
                [6]]])
        >>> x[key, 0]
        <xarray.NamedArray (z: 2, x: 1)> Size: 16B
        array([[4],
               [4]])
        >>> key = NamedArray(("z", "i"), np.array([[1], [-1]]))
        >>> x[key]
        <xarray.NamedArray (z: 2, i: 1, y: 3, x: 1)> Size: 48B
        array([[[[4],
                 [5],
                 [6]]],
        <BLANKLINE>
        <BLANKLINE>
               [[[4],
                 [5],
                 [6]]]])

        Boolean arrays remove the indexed dimensions, and a 0-dimensional boolean
        array adds a dimension:

        >>> key = NamedArray(("z",), np.array([True, False]))
        >>> x[key]
        <xarray.NamedArray (z: 1, y: 3, x: 1)> Size: 24B
        array([[[1],
                [2],
                [3]]])
        >>> key = NamedArray((), np.array(False))
        >>> x[key]
        <xarray.NamedArray (dim_3: 0, z: 2, y: 3, x: 1)> Size: 0B
        array([], shape=(0, 2, 3, 1), dtype=int64)


        OLD

        ND array:

        >>> x = NamedArray(("x", "y"), np.arange(3 * 4).reshape((3, 4)))
        >>> xm = x[0]
        >>> xm.dims, xm.shape
        (('y',), (4,))
        >>> xm = x[slice(0)]
        >>> xm.dims, xm.shape
        (('x', 'y'), (0, 4))
        >>> xm = x[None]
        >>> xm.dims, xm.shape
        (('dim_2', 'x', 'y'), (1, 3, 4))
        >>> key = NamedArray(("x", "y"), np.ones((3, 4), dtype=bool))
        >>> xm = x[key]
        >>> xm.dims, xm.shape
        ((('x', 'y'),), (12,))

        0D array:

        >>> x = NamedArray((), np.array(False, dtype=np.bool))
        >>> key = NamedArray((), np.array(False, dtype=np.bool))
        >>> xm = x[key]
        >>> xm.dims, xm.shape
        (('dim_0',), (0,))

        Tuple keys with boolean or raw arrays are not supported yet:

        >>> x = NamedArray(("x", "y"), np.zeros((2, 3)))
        >>> mask = NamedArray(("x",), np.array([True, False]))
        >>> x[mask, :]
        Traceback (most recent call last):
        ...
        NotImplementedError: boolean array indexing inside a tuple key is not implemented yet
        >>> raw = np.array([0, 1])
        >>> x[raw, :]
        Traceback (most recent call last):
        ...
        NotImplementedError: indexing with a raw ndarray is not supported; wrap it in a NamedArray

        A boolean mask with mismatched dim names warns, and is applied
        positionally, as numpy does:

        >>> import warnings
        >>> x = NamedArray(("x", "y"), np.arange(6).reshape(2, 3))
        >>> mask = NamedArray(
        ...     ("y", "x"), np.array([[True, False, True], [False, True, False]])
        ... )
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     _ = warnings.simplefilter("always")
        ...     result = x[mask]
        ...     print(caught[0].category.__name__)
        UserWarning
        >>> result.shape, result.data.tolist()
        ((3,), [0, 2, 4])
        """
        from xarray.namedarray._array_api._data_type_functions import (
            isdtype,
        )
        from xarray.namedarray._array_api._utils import (
            _atleast1d_dims,
            _check_indexing_dims,
            _dims_from_tuple_indexing,
            _flatten_dims,
            _new_unique_dim_name,
        )

        if isinstance(key, NamedArray) and isdtype(key.dtype, "bool"):
            # Boolean array indexing follows the same rules as numpy: the mask
            # either has the same number of dimensions as this array (or fewer,
            # matching the leading dims), or is 0-dimensional, in which case a
            # new dimension is added.
            if key.ndim > self.ndim:
                raise IndexError(
                    f"too many indices for array: array is {self.ndim}-dimensional, "
                    f"but {key.ndim} were indexed"
                )
            # The mask is applied positionally, as numpy does, so mismatched dim
            # names mean the data indexed is not the data the names promise:
            _check_indexing_dims(self.dims[: key.ndim], key.dims)
            # Note: indexing a duck array with a duck array is not covered by
            # the array protocols, so the data array is cast here:
            _data = cast(Any, self._data)[key._data]
            if key.ndim == 0:
                _dims = (_new_unique_dim_name(self.dims),) + self.dims
            else:
                _dims = (
                    _flatten_dims(_atleast1d_dims(self.dims[: key.ndim]))
                    + self.dims[key.ndim :]
                )
            return self._new(_dims, _data)
        elif (
            isinstance(key, int | slice | tuple | NamedArray)
            or key is None
            or key is ...
        ):
            # TODO: __getitem__ not always available, use expand_dims
            _key_tuple = key if isinstance(key, tuple) else (key,)
            if any(
                isinstance(k, NamedArray) and isdtype(k.dtype, "bool")
                for k in _key_tuple
            ):
                raise NotImplementedError(
                    "boolean array indexing inside a tuple key is not implemented yet"
                )
            # _dims = _dims_from_tuple_indexing(self.dims, _key_tuple)

            try:
                _dims = _dims_from_tuple_indexing(
                    self.dims,
                    tuple(
                        k.dims if isinstance(k, NamedArray) else k for k in _key_tuple
                    ),
                )
            except IndexError:
                # too many indices, keep numpy's message:
                raise
            except NotImplementedError:
                # dims that cannot be resolved yet, keep the reason:
                raise
            except Exception:
                raise NotImplementedError(f"{self=}\n{key=}") from None

            _data = cast(Any, self._data)[
                tuple(k._data if isinstance(k, NamedArray) else k for k in _key_tuple)
            ]

            return self._new(_dims, _data)
        else:
            raise NotImplementedError(f"{key=} is not supported")

    def __gt__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import greater

        return greater(self, other)

    def __index__(self, /) -> int:
        return int(cast(Any, self._data).__index__())

    def __int__(self, /) -> int:
        return int(cast(Any, self._data).__int__())

    def __invert__(self, /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_invert

        return bitwise_invert(self)

    def __iter__(self: NamedArray[Any, Any], /) -> Iterator[NamedArray[Any, Any]]:
        from xarray.namedarray._array_api import asarray

        # TODO: smarter way to retain dims, xarray?
        # Note: duck arrays are iterable at runtime, but the array protocols
        # do not require __iter__, so this cannot be checked here:
        return (asarray(i) for i in cast(Any, self._data))

    def __le__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import less_equal

        return less_equal(self, other)

    def __lshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_left_shift

        return bitwise_left_shift(self, other)

    def __lt__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import less

        return less(self, other)

    def __matmul__(self, other: NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import matmul

        return matmul(self, other)

    def __mod__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import remainder

        return remainder(self, other)

    def __mul__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import multiply

        return multiply(self, other)

    def __ne__(  # type: ignore[override]
        self, other: float | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import not_equal

        return not_equal(self, other)

    def __neg__(self, /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import negative

        return negative(self)

    def __or__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_or

        return bitwise_or(self, other)

    def __pos__(self, /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import positive

        return positive(self)

    def __pow__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import pow

        return pow(self, other)

    def __rshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_right_shift

        return bitwise_right_shift(self, other)

    def __setitem__(
        self,
        key: NamedArray[Any, Any]
        | IndexKey
        | tuple[NamedArray[Any, Any] | IndexKey, ...],
        value: float | bool | NamedArray[Any, Any],
        /,
    ) -> None:
        """Set self[key] to value.

        Examples
        --------
        1D array

        >>> import numpy as np
        >>> x = NamedArray(("x",), np.array([1, 2, 3]))
        >>> key = NamedArray(("x",), np.array([0, 1, 2]))
        >>> x[key] = 7
        >>> x
        <xarray.NamedArray (x: 3)> Size: 24B
        array([7, 7, 7])

        ND array

        >>> x = NamedArray(("x", "y"), np.array([[1, 2, 3]]))
        >>> key = (
        ...     0,
        ...     NamedArray(("y",), np.array([1])),
        ... )
        >>> value = 7
        >>> x[key] = value
        >>> x
        <xarray.NamedArray (x: 1, y: 3)> Size: 24B
        array([[1, 7, 3]])
        """
        keys: list[object] = []
        for i, k in enumerate(key if isinstance(key, tuple) else (key,)):
            if isinstance(k, NamedArray):
                from xarray.namedarray._array_api._utils import (
                    _check_indexing_dims,
                )

                # stacklevel 3 to point at the user code, as the inline warn did:
                _check_indexing_dims(self.dims[i : i + 1], k.dims, stacklevel=3)
                keys.append(k._data)
            else:
                keys.append(k)
        _key = tuple(keys)

        _value = value._data if isinstance(value, NamedArray) else value

        cast(Any, self._data)[_key] = _value

    def __sub__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import subtract

        return subtract(self, other)

    def __truediv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import divide

        return divide(self, other)

    def __xor__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_xor

        return bitwise_xor(self, other)

    def __iadd__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.iadd, other)
        return self

    def __radd__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import add

        return add(other, self)

    def __iand__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        self._inplace_op(operator.iand, other)
        return self

    def __rand__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_and

        return bitwise_and(other, self)

    def __ifloordiv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        self._inplace_op(operator.ifloordiv, other)
        return self

    def __rfloordiv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import floor_divide

        return floor_divide(other, self)

    def __ilshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.ilshift, other)
        return self

    def __rlshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_left_shift

        return bitwise_left_shift(other, self)

    def __imatmul__(self, other: NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.imatmul, other)
        return self

    def __rmatmul__(self, other: NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import matmul

        return matmul(other, self)

    def __imod__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.imod, other)
        return self

    def __rmod__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import remainder

        return remainder(other, self)

    def __imul__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.imul, other)
        return self

    def __rmul__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import multiply

        return multiply(other, self)

    def __ior__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        self._inplace_op(operator.ior, other)
        return self

    def __ror__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_or

        return bitwise_or(other, self)

    def __ipow__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.ipow, other)
        return self

    def __rpow__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import pow

        return pow(other, self)

    def __irshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.irshift, other)
        return self

    def __rrshift__(self, other: int | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_right_shift

        return bitwise_right_shift(other, self)

    def __isub__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        self._inplace_op(operator.isub, other)
        return self

    def __rsub__(self, other: float | NamedArray[Any, Any], /) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import subtract

        return subtract(other, self)

    def __itruediv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        self._inplace_op(operator.itruediv, other)
        return self

    def __rtruediv__(
        self, other: float | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import divide

        return divide(other, self)

    def __ixor__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        self._inplace_op(operator.ixor, other)
        return self

    def __rxor__(
        self, other: int | bool | NamedArray[Any, Any], /
    ) -> NamedArray[Any, Any]:
        from xarray.namedarray._array_api import bitwise_xor

        return bitwise_xor(other, self)

    def to_device(self, device: Device, /, stream: None = None) -> Self:
        if isinstance(self._data, arrayapi):
            return self._replace(data=self._data.to_device(device, stream=stream))
        else:
            raise NotImplementedError("Only array api are valid.")

    @property
    def dtype(self) -> DType_co:
        """Data-type of the array’s elements.

        See Also
        --------
        ndarray.dtype
        numpy.dtype
        """
        return self._data.dtype

    @property
    def device(self) -> Device:
        """Device of the array’s elements.

        See Also
        --------
        ndarray.device
        """
        # Note: duck arrays that predate the array API (dask, pandas-backed
        # adapters) have no device, so the property returns None, which every
        # array API namespace accepts as the default device.
        return getattr(self._data, "device", None)

    @property
    def mT(self) -> NamedArray[Any, DType_co]:
        if isinstance(self._data, arrayapi):
            from xarray.namedarray._array_api._utils import _infer_dims

            _data = self._data.mT
            _dims = _infer_dims(_data.shape)
            return self._new(_dims, _data)
        else:
            raise NotImplementedError("self._data missing mT")

    @property
    def shape(self) -> Shape:
        """Get the shape of the array.

        Returns
        -------
        shape : tuple of ints
            Tuple of array dimensions.

        See Also
        --------
        numpy.ndarray.shape
        """
        return self._data.shape

    # </ Array api >

    @property
    def nbytes(self) -> IntOrUnknown:
        """Total bytes consumed by the elements of the data array.

        If the underlying data array does not include ``nbytes``, estimates
        the bytes consumed based on the ``size`` and ``dtype``.
        """
        from xarray.namedarray._array_api._utils import _get_data_namespace

        if hasattr(self._data, "nbytes"):
            return self._data.nbytes  # type: ignore[no-any-return]

        if hasattr(self.dtype, "itemsize"):
            itemsize = self.dtype.itemsize
        elif isinstance(self._data, arrayapi):
            xp = _get_data_namespace(self)

            if xp.isdtype(self.dtype, "bool"):
                itemsize = 1
            elif xp.isdtype(self.dtype, "integral"):
                itemsize = xp.iinfo(self.dtype).bits // 8
            else:
                itemsize = xp.finfo(self.dtype).bits // 8
        else:
            raise TypeError(
                "cannot compute the number of bytes (no array API nor nbytes / itemsize)"
            )

        return self.size * itemsize

    @property
    def dims(self) -> tuple[DimType_co, ...]:
        """Tuple of dimension names with which this NamedArray is associated."""
        return self._dims

    @dims.setter
    def dims(self, value: Iterable[DimType_co]) -> None:
        self._dims = self._parse_dimensions(value)

    def _parse_dimensions(self, dims: Iterable[DimType_co]) -> tuple[DimType_co, ...]:
        dims_tuple = cast(
            tuple[DimType_co, ...], (dims,) if isinstance(dims, str) else tuple(dims)
        )
        if len(dims_tuple) != self.ndim:
            raise ValueError(
                f"dimensions {dims} must have the same length as the "
                f"number of data dimensions, ndim={self.ndim}"
            )
        if len(set(dims_tuple)) < len(dims_tuple):
            repeated_dims = {d for d in dims_tuple if dims_tuple.count(d) > 1}
            warnings.warn(
                f"Duplicate dimension names present: dimensions {repeated_dims} appear more than once in dims={dims_tuple}. "
                "We do not yet support duplicate dimension names, but we do allow initial construction of the object. "
                "We recommend you rename the dims immediately to become distinct, as most xarray functionality is likely to fail silently if you do not. "
                "To rename the dimensions you will need to set the ``.dims`` attribute of each variable, ``e.g. var.dims=('x0', 'x1')``.",
                UserWarning,
                stacklevel=2,
            )
        return dims_tuple

    @property
    def attrs(self) -> dict[Any, Any]:
        """Dictionary of local attributes on this NamedArray."""
        if self._attrs is None:
            self._attrs = {}
        return self._attrs

    @attrs.setter
    def attrs(self, value: Mapping[Any, Any]) -> None:
        self._attrs = dict(value) if value else None

    def _check_shape(self, new_data: duckarray[Any, DType_co]) -> None:
        if new_data.shape != self.shape:
            raise ValueError(
                f"replacement data must match the {self.__class__.__name__}'s shape. "
                f"replacement data has shape {new_data.shape}; {self.__class__.__name__} has shape {self.shape}"
            )

    @property
    def data(self) -> duckarray[Any, DType_co]:
        """The NamedArray's data as an array.

        The underlying array type (e.g. dask, sparse, pint) is preserved.
        """
        return self._data

    @data.setter
    def data(self, data: duckarray[Any, DType_co]) -> None:
        self._check_shape(data)
        self._data = data

    @property
    def imag[ShapeType, ScalarType: np.generic](
        self: NamedArray[ShapeType, np.dtype[SupportsImag[ScalarType]], DimType_co],  # type: ignore[type-var]
    ) -> NamedArray[ShapeType, np.dtype[ScalarType], DimType_co]:
        """The imaginary part of the array.

        See Also
        --------
        numpy.ndarray.imag
        """
        if isinstance(self._data, arrayapi):
            from xarray.namedarray._array_api import imag

            # the array API function keeps the dims of the input:
            return cast(
                "NamedArray[ShapeType, np.dtype[ScalarType], DimType_co]", imag(self)
            )

        return self._new(data=self._data.imag)

    @property
    def real[ShapeType, ScalarType: np.generic](
        self: NamedArray[ShapeType, np.dtype[SupportsReal[ScalarType]], DimType_co],  # type: ignore[type-var]
    ) -> NamedArray[ShapeType, np.dtype[ScalarType], DimType_co]:
        """The real part of the array.

        See Also
        --------
        numpy.ndarray.real
        """
        if isinstance(self._data, arrayapi):
            from xarray.namedarray._array_api import real

            # the array API function keeps the dims of the input:
            return cast(
                "NamedArray[ShapeType, np.dtype[ScalarType], DimType_co]", real(self)
            )
        return self._new(data=self._data.real)

    @overload
    def __array__(
        self, dtype: None = ..., /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType_co]: ...
    @overload
    def __array__(
        self, dtype: DType, /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType]: ...
    def __array__(
        self, dtype: DType | None = None, /, *, copy: bool | None = None
    ) -> np.ndarray[Any, DType] | np.ndarray[Any, DType_co]:
        return cast(
            "np.ndarray[Any, DType] | np.ndarray[Any, DType_co]",
            np.asarray(self._data, dtype=dtype, copy=copy),
        )

    def __dask_tokenize__(self) -> object:
        # Use v.data, instead of v._data, in order to cope with the wrappers
        # around NetCDF and the like
        from dask.base import normalize_token

        return normalize_token((type(self), self._dims, self.data, self._attrs or None))

    def __dask_graph__(self) -> Graph | None:
        if is_duck_dask_array(self._data):
            return self._data.__dask_graph__()
        else:
            # TODO: Should this method just raise instead?
            # raise NotImplementedError("Method requires self.data to be a dask array")
            return None

    def __dask_exprs__(self) -> Sequence[Any] | None:
        try:
            from dask._expr import Expr
        except ImportError:
            return None

        expr = getattr(self._data, "expr", None)
        if isinstance(expr, Expr):
            return [expr]
        return None

    def __dask_keys__(self) -> NestedKeys:
        if is_duck_dask_array(self._data):
            return self._data.__dask_keys__()
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    def __dask_layers__(self) -> Sequence[str]:
        if is_duck_dask_array(self._data):
            return self._data.__dask_layers__()
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    @property
    def __dask_optimize__(
        self,
    ) -> Callable[..., dict[Any, Any]]:
        if is_duck_dask_array(self._data):
            return self._data.__dask_optimize__  # type: ignore[no-any-return]
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    @property
    def __dask_scheduler__(self) -> SchedulerGetCallable:
        if is_duck_dask_array(self._data):
            return self._data.__dask_scheduler__
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    def __dask_postcompute__(
        self,
    ) -> tuple[PostComputeCallable, tuple[Any, ...]]:
        if is_duck_dask_array(self._data):
            array_func, array_args = self._data.__dask_postcompute__()  # type: ignore[no-untyped-call]
            return self._dask_finalize, (array_func,) + array_args
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    def __dask_postpersist__(
        self,
    ) -> tuple[
        Callable[
            [Graph, PostPersistCallable[Any], Any, Any],
            Self,
        ],
        tuple[Any, ...],
    ]:
        if is_duck_dask_array(self._data):
            a: tuple[PostPersistCallable[Any], tuple[Any, ...]]
            a = self._data.__dask_postpersist__()  # type: ignore[no-untyped-call]
            array_func, array_args = a

            return self._dask_finalize, (array_func,) + array_args
        else:
            raise AttributeError("Method requires self.data to be a dask array.")

    def _dask_finalize(
        self,
        results: Graph,
        array_func: PostPersistCallable[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        data = array_func(results, *args, **kwargs)
        return type(self)(self._dims, data, attrs=self._attrs)

    @overload
    def get_axis_num(self, dim: str) -> int: ...  # type: ignore[overload-overlap]

    @overload
    def get_axis_num(self, dim: Iterable[DimType_co]) -> tuple[int, ...]: ...

    @overload
    def get_axis_num(self, dim: DimType_co) -> int: ...  # type: ignore[misc]

    def get_axis_num(
        self, dim: str | DimType_co | Iterable[DimType_co]
    ) -> int | tuple[int, ...]:
        """Return axis number(s) corresponding to dimension(s) in this array.

        Parameters
        ----------
        dim : str or iterable of str
            Dimension name(s) for which to lookup axes.

        Returns
        -------
        int or tuple of int
            Axis number or numbers corresponding to the given dimensions.
        """
        if not isinstance(dim, str) and isinstance(dim, Iterable):
            return tuple(self._get_axis_num(d) for d in dim)
        else:
            return self._get_axis_num(dim)

    def _get_axis_num(self, dim: Hashable) -> int:
        _raise_if_any_duplicate_dimensions(self.dims)
        try:
            return self.dims.index(dim)
        except ValueError as err:
            raise ValueError(
                f"{dim!r} not found in array dimensions {self.dims!r}"
            ) from err

    @property
    def chunks(self) -> Chunks | None:
        """Tuple of block lengths for this NamedArray's data, in order of dimensions.

        None if the underlying data is not a dask array.

        See Also
        --------
        NamedArray.chunk
        NamedArray.chunksizes
        xarray.unify_chunks
        """
        data = self._data
        if isinstance(data, chunkedarray):
            return data.chunks
        else:
            return None

    @property
    def chunksizes(
        self,
    ) -> Mapping[DimType_co, Shape]:
        """Mapping from dimension names to block lengths for this NamedArray's data.

        If this NamedArray does not contain chunked arrays, the mapping will be empty.

        Cannot be modified directly, but can be modified by calling .chunk().

        Differs from NamedArray.chunks because it returns a mapping of dimensions to chunk shapes
        instead of a tuple of chunk shapes.

        See Also
        --------
        NamedArray.chunk
        NamedArray.chunks
        xarray.unify_chunks
        """
        data = self._data
        if isinstance(data, chunkedarray):
            return dict(zip(self.dims, data.chunks, strict=True))
        else:
            return {}

    @property
    def sizes(self) -> dict[DimType_co, IntOrUnknown]:
        """Ordered mapping from dimension names to lengths."""
        return dict(zip(self.dims, self.shape, strict=True))

    def chunk(
        self,
        chunks: T_Chunks = {},  # noqa: B006  # even though it's unsafe, it is being used intentionally here (#4667)
        chunked_array_type: str | ChunkManagerEntrypoint[Any] | None = None,
        from_array_kwargs: Any = None,
        **chunks_kwargs: Any,
    ) -> Self:
        """Coerce this array's data into a dask array with the given chunks.

        If this variable is a non-dask array, it will be converted to dask
        array. If it's a dask array, it will be rechunked to the given chunk
        sizes.

        If neither chunks is not provided for one or more dimensions, chunk
        sizes along that dimension will not be updated; non-dask arrays will be
        converted into dask arrays with a single block.

        Parameters
        ----------
        chunks : int, tuple or dict, optional
            Chunk sizes along each dimension, e.g., ``5``, ``(5, 5)`` or
            ``{'x': 5, 'y': 5}``.
        chunked_array_type: str, optional
            Which chunked array type to coerce this datasets' arrays to.
            Defaults to 'dask' if installed, else whatever is registered via the `ChunkManagerEntrypoint` system.
            Experimental API that should not be relied upon.
        from_array_kwargs: dict, optional
            Additional keyword arguments passed on to the `ChunkManagerEntrypoint.from_array` method used to create
            chunked arrays, via whichever chunk manager is specified through the `chunked_array_type` kwarg.
            For example, with dask as the default chunked array type, this method would pass additional kwargs
            to :py:func:`dask.array.from_array`. Experimental API that should not be relied upon.
        **chunks_kwargs : {dim: chunks, ...}, optional
            The keyword arguments form of ``chunks``.
            One of chunks or chunks_kwargs must be provided.

        Returns
        -------
        chunked : xarray.Variable

        See Also
        --------
        Variable.chunks
        Variable.chunksizes
        xarray.unify_chunks
        dask.array.from_array
        """
        if from_array_kwargs is None:
            from_array_kwargs = {}

        if chunks is None:
            raise TypeError("chunks=None is not supported. Use chunks={} instead.")

        if isinstance(chunks, float | str | int | tuple | list):
            # TODO we shouldn't assume here that other chunkmanagers can handle these types
            # TODO should we call normalize_chunks here?
            pass  # dask.array.from_array can handle these directly
        else:
            chunks = either_dict_or_kwargs(chunks, chunks_kwargs, "chunk")

        if is_dict_like(chunks):
            # This method of iteration allows for duplicated dimension names, GH8579
            chunks = {
                dim_number: chunks[dim]
                for dim_number, dim in enumerate(self.dims)
                if dim in chunks
            }

        chunkmanager = guess_chunkmanager(chunked_array_type)

        data_old = self._data
        if chunkmanager.is_chunked_array(data_old):
            data_chunked = chunkmanager.rechunk(data_old, chunks)  # type: ignore[arg-type]
        else:
            ndata: duckarray[Any, Any]
            if not isinstance(data_old, ExplicitlyIndexed):
                ndata = data_old
            else:
                # Unambiguously handle array storage backends (like NetCDF4 and h5py)
                # that can't handle general array indexing. For example, in netCDF4 you
                # can do "outer" indexing along two dimensions independent, which works
                # differently from how NumPy handles it.
                # da.from_array works by using lazy indexing with a tuple of slices.
                # Using OuterIndexer is a pragmatic choice: dask does not yet handle
                # different indexing types in an explicit way:
                # https://github.com/dask/dask/issues/2883
                ndata = ImplicitToExplicitIndexingAdapter(data_old, OuterIndexer)  # type: ignore[assignment]

            if is_dict_like(chunks):
                chunks = tuple(starmap(chunks.get, enumerate(ndata.shape)))

            data_chunked = chunkmanager.from_array(ndata, chunks, **from_array_kwargs)  # type: ignore[arg-type]

        return self._replace(data=data_chunked)

    def to_numpy(self) -> np.ndarray[Any, Any]:
        """Coerces wrapped data to numpy and returns a numpy.ndarray."""
        # TODO an entrypoint so array libraries can choose coercion method?
        return to_numpy(self._data)

    def as_numpy(self) -> Self:
        """Coerces wrapped data into a numpy array, returning a Variable."""
        return self._replace(data=self.to_numpy())

    @override
    def reduce(
        self,
        func: Callable[..., Any],
        dim: DimsLike[DimType_co] = None,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        **kwargs: Any,
    ) -> NamedArray[Any, Any, DimType_co]:
        """Reduce this array by applying `func` along some dimension(s).

        Parameters
        ----------
        func : callable
            Function which can be called in the form
            `func(x, axis=axis, **kwargs)` to return the result of reducing an
            np.ndarray over an integer valued axis.
        dim : "...", str, Iterable of Hashable or None, optional
            Dimension(s) over which to apply `func`. By default `func` is
            applied over all dimensions.
        axis : int or Sequence of int, optional
            Axis(es) over which to apply `func`. Only one of the 'dim'
            and 'axis' arguments can be supplied. If neither are supplied, then
            the reduction is calculated over the flattened array (by calling
            `func(x)` without an axis argument).
        keepdims : bool, default: False
            If True, the dimensions which are reduced are left in the result
            as dimensions of size one
        **kwargs : dict
            Additional keyword arguments passed on to `func`.

        Returns
        -------
        reduced : Array
            Array with summarized data and the indicated dimension(s)
            removed.
        """
        if dim == ...:
            dim = None
        if dim is not None and axis is not None:
            raise ValueError("cannot supply both 'axis' and 'dim' arguments")

        if dim is not None:
            axis = self.get_axis_num(dim)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", r"Mean of empty slice", category=RuntimeWarning
            )
            if axis is not None:
                if isinstance(axis, tuple) and len(axis) == 1:
                    # unpack axis for the benefit of functions
                    # like np.argmin which can't handle tuple arguments
                    axis = axis[0]
                data = func(self.data, axis=axis, **kwargs)
            else:
                data = func(self.data, **kwargs)

        if getattr(data, "shape", ()) == self.shape:
            dims = self.dims
        else:
            removed_axes: Iterable[int]
            if axis is None:
                removed_axes = range(self.ndim)
            else:
                removed_axes = np.atleast_1d(axis) % self.ndim
            if keepdims:
                # Insert np.newaxis for removed dims
                slices = tuple(
                    np.newaxis if i in removed_axes else slice(None, None)
                    for i in range(self.ndim)
                )
                if getattr(data, "shape", None) is None:
                    # Reduce has produced a scalar value, not an array-like
                    data = np.asanyarray(data)[slices]
                else:
                    data = data[slices]
                dims = self.dims
            else:
                dims = tuple(
                    adim for n, adim in enumerate(self.dims) if n not in removed_axes
                )

        # Return NamedArray to handle IndexVariable when data is nD
        return from_array(dims, data, attrs=self._attrs)

    def _nonzero[T_NamedArrayInteger: _NamedArray[np.integer[Any], Any]](
        self: T_NamedArrayInteger,
    ) -> tuple[T_NamedArrayInteger, ...]:
        """Equivalent numpy's nonzero but returns a tuple of NamedArrays."""
        # TODO: we should replace dask's native nonzero
        # after https://github.com/dask/dask/issues/1076 is implemented.
        # TODO: cast to ndarray and back to T_DuckArray is a workaround
        nonzeros = np.nonzero(cast("NDArray[np.integer[Any]]", self.data))
        _attrs = self.attrs
        return tuple(
            cast("T_NamedArrayInteger", self._new((dim,), nz, _attrs))
            for nz, dim in zip(nonzeros, self.dims, strict=True)
        )

    def __repr__(self) -> str:
        return formatting.array_repr(self)

    def _repr_html_(self) -> str:
        return formatting_html.array_repr(self)

    def _as_sparse(
        self,
        sparse_format: Literal["coo"] | Default = _default,
        fill_value: ArrayLike | Default = _default,
    ) -> NamedArray[Any, DType_co, DimType_co]:
        """Use sparse-array as backend."""
        import sparse

        from xarray.namedarray._array_api import astype

        # TODO: what to do if dask-backended?
        if isinstance(fill_value, Default):
            dtype, fill_value = dtypes.maybe_promote(self.dtype)
        else:
            dtype = dtypes.result_type(self.dtype, fill_value)

        if isinstance(sparse_format, Default):
            sparse_format = "coo"
        try:
            as_sparse = getattr(sparse, f"as_{sparse_format.lower()}")
        except AttributeError as exc:
            raise ValueError(f"{sparse_format} is not a valid sparse format") from exc

        data = as_sparse(astype(self, dtype).data, fill_value=fill_value)
        return self._new(data=data)

    def _to_dense(self) -> NamedArray[Any, DType_co, DimType_co]:
        """Change backend from sparse to np.array."""
        if isinstance(self._data, _sparsearrayfunction_or_api):
            data_dense: np.ndarray[Any, DType_co] = self._data.todense()
            return self._new(data=data_dense)
        else:
            raise TypeError("self.data is not a sparse array")

    def permute_dims(
        self,
        *dim: DimType_co | EllipsisType,
        missing_dims: ErrorHandlingWithWarn = "raise",
    ) -> NamedArray[Any, DType_co, DimType_co]:
        """Return a new object with transposed dimensions.

        Parameters
        ----------
        *dim : Hashable, "...", optional
            By default, reverse the order of the dimensions. Otherwise, reorder the
            dimensions to this order.
        missing_dims : {"raise", "warn", "ignore"}, default: "raise"
            What to do if dimensions that should be selected from are not present in the
            NamedArray:
            - "raise": raise an exception
            - "warn": raise a warning, and ignore the missing dimensions
            - "ignore": ignore the missing dimensions

        Returns
        -------
        NamedArray
            The returned NamedArray has permuted dimensions and data with the
            same attributes as the original.


        See Also
        --------
        numpy.transpose
        """
        from xarray.namedarray._array_api import permute_dims

        if not dim:
            dims = self.dims[::-1]
        else:
            dims = tuple(infix_dims(dim, self.dims, missing_dims))

        if len(dims) < 2 or dims == self.dims:
            # no need to transpose if only one dimension
            # or dims are in same order
            return self.copy(deep=False)

        axes = self.get_axis_num(dims)
        assert isinstance(axes, tuple)

        # permute_dims only rearranges the existing dims:
        return cast("NamedArray[Any, DType_co, DimType_co]", permute_dims(self, axes))

    @property
    def T(self) -> NamedArray[Any, DType_co, DimType_co]:
        """Return a new object with transposed dimensions."""
        if self.ndim != 2:
            raise ValueError(
                f"x.T requires x to have 2 dimensions, got {self.ndim}. Use x.permute_dims() to permute dimensions."
            )

        return self.permute_dims()

    def broadcast_to(
        self, dim: Mapping[DimType_co, int] | None = None, **dim_kwargs: int
    ) -> NamedArray[Any, DType_co, DimType_co]:
        """Broadcast the NamedArray to a new shape. New dimensions are not allowed.

        This method allows for the expansion of the array's dimensions to a specified shape.
        It handles both positional and keyword arguments for specifying the dimensions to broadcast.
        An error is raised if new dimensions are attempted to be added.

        Parameters
        ----------
        dim : dict, str, sequence of str, optional
            Dimensions to broadcast the array to. If a dict, keys are dimension names and values are the new sizes.
            If a string or sequence of strings, existing dimensions are matched with a size of 1.

        **dim_kwargs : Any
            Additional dimensions specified as keyword arguments. Each keyword argument specifies the name of an existing dimension and its size.

        Returns
        -------
        NamedArray
            A new NamedArray with the broadcasted dimensions.

        Examples
        --------
        >>> data = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        >>> array = NamedArray(("x", "y"), data)
        >>> array.sizes
        {'x': 2, 'y': 2}

        >>> broadcasted = array.broadcast_to(x=2, y=2)
        >>> broadcasted.sizes
        {'x': 2, 'y': 2}
        """
        from xarray.core import duck_array_ops

        combined_dims = either_dict_or_kwargs(dim, dim_kwargs, "broadcast_to")

        # Check that no new dimensions are added
        if new_dims := set(combined_dims) - set(self.dims):
            raise ValueError(
                f"Cannot add new dimensions: {new_dims}. Only existing dimensions are allowed. "
                "Use `expand_dims` method to add new dimensions."
            )

        # Create a dictionary of the current dimensions and their sizes
        current_shape = self.sizes

        # Update the current shape with the new dimensions, keeping the order of the original dimensions
        broadcast_shape = {d: current_shape.get(d, 1) for d in self.dims}
        broadcast_shape |= combined_dims

        # Ensure the dimensions are in the correct order
        ordered_dims = list(broadcast_shape.keys())
        ordered_shape = tuple(broadcast_shape[d] for d in ordered_dims)
        data = duck_array_ops.broadcast_to(self._data, ordered_shape)  # type: ignore[no-untyped-call]  # TODO: use array-api-compat function
        return self._new(data=data, dims=ordered_dims)

    @overload
    def expand_dims(
        self,
        dim: DimType_co,  # type: ignore[misc]
    ) -> NamedArray[Any, DType_co, DimType_co]: ...

    @overload
    def expand_dims(
        self,
        dim: Default = ...,
    ) -> NamedArray[Any, DType_co, DimType_co | str]: ...

    def expand_dims(
        self,
        dim: DimType_co | Default = _default,
    ) -> (
        NamedArray[Any, DType_co, DimType_co]
        | NamedArray[Any, DType_co, DimType_co | str]
    ):
        """Expand the dimensions of the NamedArray.

        This method adds new dimensions to the object. The new dimensions are added at the beginning of the array.

        Parameters
        ----------
        dim : Hashable, optional
            Dimension name to expand the array to. This dimension will be added at the beginning of the array.

        Returns
        -------
        NamedArray
            A new NamedArray with expanded dimensions.


        Examples
        --------
        >>> data = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        >>> x = NamedArray(("x", "y"), data)
        >>> expanded = x.expand_dims(dim="z")
        >>> expanded.dims
        ('z', 'x', 'y')
        """
        from xarray.namedarray._array_api import expand_dims

        # expand_dims adds new (possibly auto-named) dims on top of the existing:
        return cast(
            "NamedArray[Any, DType_co, DimType_co | str]", expand_dims(self, dim=dim)
        )


type _NamedArray[ScalarType: np.generic, DimType: Hashable] = NamedArray[
    Any, np.dtype[ScalarType], DimType
]


def _raise_if_any_duplicate_dimensions[DimType_co: Hashable](
    dims: tuple[DimType_co, ...], err_context: str = "This function"
) -> None:
    if len(set(dims)) < len(dims):
        repeated_dims = {d for d in dims if dims.count(d) > 1}
        raise ValueError(
            f"{err_context} cannot handle duplicate dimensions, but dimensions {repeated_dims} appear more than once on this object's dims: {dims}"
        )


if __name__ == "__main__":
    import doctest

    doctest.testmod()
