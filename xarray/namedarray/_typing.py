from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from types import EllipsisType, ModuleType
from typing import (
    Any,
    Final,
    Literal,
    Never,
    Protocol,
    SupportsIndex,
    Union,
    overload,
    runtime_checkable,
)

import numpy as np
from numpy.typing import ArrayLike as _npArrayLike

_ArrayLike = _npArrayLike
if TYPE_CHECKING:
    from typing_extensions import TypeVar
else:
    from typing import TypeVar


class Default(list[Never]):
    """
    Non-Hashable default value.

    A replacement value for Optional None since it is Hashable.
    Same idea as https://github.com/python/typing/pull/240

    Examples
    --------

    Runtime checks:

    >>> _default = Default()
    >>> isinstance(_default, Hashable)
    False
    >>> _default == _default
    True
    >>> _default is _default
    True

    Typing usage:

    >>> x: Hashable | Default = _default
    >>> if isinstance(x, Default):
    ...     y: Default = x
    ... else:
    ...     h: Hashable = x
    ...

    TODO: if x is _default does not narrow typing, use isinstance check instead.
    """

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}>"


_default: Final[Default] = Default()

_T = TypeVar("_T")

# Type variables of NamedArray. It does not use PEP 695 type parameters, because
# their variance would be inferred as invariant, see the comment there.
DType_co = TypeVar("DType_co", covariant=True, bound=np.dtype[Any])
ShapeType_co = TypeVar("ShapeType_co", bound=Any, covariant=True)
# The default (PEP 696) makes a bare `Variable` mean `Variable[Any, Any, Hashable]`.
# TODO: remove the version check once Python 3.13 is the minimum.
if TYPE_CHECKING or sys.version_info >= (3, 13):
    DimType_co = TypeVar("DimType_co", bound=Hashable, covariant=True, default=Hashable)
else:
    DimType_co = TypeVar("DimType_co", bound=Hashable, covariant=True)

_ScalarType = TypeVar("_ScalarType", bound=np.generic)
_ScalarType_co = TypeVar("_ScalarType_co", bound=np.generic, covariant=True)

_dtype = np.dtype
_DType = TypeVar("_DType", bound=np.dtype[Any])
_DType_co = TypeVar("_DType_co", covariant=True, bound=np.dtype[Any])
# A subset of `npt.DTypeLike` that can be parametrized w.r.t. `np.generic`
dtype = np.dtype


# A protocol for anything with the dtype attribute
@runtime_checkable
class SupportsDType[DType: np.dtype[Any]](Protocol):
    @property
    def dtype(self) -> DType: ...


class _SupportsReal(Protocol[_T_co]):
    @property
    def real(self) -> _T_co: ...


class _SupportsImag(Protocol[_T_co]):
    @property
    def imag(self) -> _T_co: ...


_DTypeLike = Union[
    np.dtype[_ScalarType],
    type[_ScalarType],
    _SupportsDType[np.dtype[_ScalarType]],
]

# For unknown shapes Dask uses np.nan, array_api uses None:
_IntOrUnknown = int
_Shape = tuple[_IntOrUnknown, ...]
_ShapeLike = Union[SupportsIndex, Sequence[SupportsIndex]]
_ShapeType = TypeVar("_ShapeType", bound=Any)
_ShapeType_co = TypeVar("_ShapeType_co", bound=Any, covariant=True)
_Shape1D = tuple[int]
# A subset of `npt.DTypeLike` that can be parametrized w.r.t. `np.generic`
type DTypeLike[ScalarType: np.generic] = (
    np.dtype[ScalarType] | type[ScalarType] | SupportsDType[np.dtype[ScalarType]]
)

# For unknown shapes Dask uses np.nan, array_api uses None:
IntOrUnknown = int
Shape = tuple[IntOrUnknown, ...]
ShapeLike = Union[SupportsIndex, Sequence[SupportsIndex]]

Axis = int
Axes = tuple[Axis, ...]
AxisLike = Union[Axis, Axes]

Chunks = tuple[Shape, ...]
NormalizedChunks = tuple[tuple[int, ...], ...]
# FYI in some cases we don't allow `None`, which this doesn't take account of.
# # FYI the `str` is for a size string, e.g. "16MB", supported by dask.
type T_ChunkDim = str | int | Literal["auto"] | tuple[int, ...] | None
# A top-level `None` is not allowed (use `T_Chunks | None` where it means "don't
# chunk"), but `None` stays valid for single dimensions inside the mapping or tuple.
# We allow the tuple form of this (though arguably we could transition to named dims only)
type T_Chunks = (
    str
    | int
    | Literal["auto"]
    | tuple[int, ...]
    | Mapping[Any, T_ChunkDim]
    | tuple[T_ChunkDim, ...]
)

_Dim = Hashable
_Dims = tuple[_Dim, ...]
_DimsLike2 = Union[_Dim, _Dims]
_DimsLike = Union[str, Iterable[_Dim]]
# single str is also allowed, but luckily str = Iterable[str]
type DimsLike[DimType: Hashable] = Iterable[DimType] | EllipsisType | None

# https://data-apis.org/array-api/latest/API_specification/indexing.html
# TODO: np.array_api was bugged and didn't allow (None,), but should!
# https://github.com/numpy/numpy/pull/25022
# https://github.com/data-apis/array-api/pull/674
_IndexKeyNoEllipsis = Union[int, slice, None]
_IndexKey = Union[_IndexKeyNoEllipsis, EllipsisType]
_IndexKeysNoEllipsis = tuple[_IndexKeyNoEllipsis, ...]
_IndexKeys = tuple[_IndexKey, ...]  #  tuple[Union[_IndexKey, None], ...]
_IndexKeysDims = tuple[_IndexKey | _Dims, ...]
_IndexKeyLike = Union[_IndexKey, _IndexKeys]
IndexKey = Union[int, slice, EllipsisType]
IndexKeys = tuple[IndexKey, ...]  #  tuple[Union[_IndexKey, None], ...]
IndexKeyLike = Union[IndexKey, IndexKeys]

AttrsLike = Union[Mapping[Any, Any], None]

_Device = Any


class _IInfo(Protocol):
    bits: int
    max: int
    min: int
    dtype: _dtype[Any]


class _FInfo(Protocol):
    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: _dtype[Any]


_Capabilities = TypedDict(
    "_Capabilities",
    {
        "boolean indexing": bool,
        "data-dependent shapes": bool,
        "max dimensions": int | None,
    },
)

_DefaultDataTypes = TypedDict(
    "_DefaultDataTypes",
    {
        "real floating": _dtype[Any],
        "complex floating": _dtype[Any],
        "integral": _dtype[Any],
        "indexing": _dtype[Any],
    },
)


class _DataTypes(TypedDict, total=False):
    bool: _dtype[Any]
    float32: _dtype[Any]
    float64: _dtype[Any]
    complex64: _dtype[Any]
    complex128: _dtype[Any]
    int8: _dtype[Any]
    int16: _dtype[Any]
    int32: _dtype[Any]
    int64: _dtype[Any]
    uint8: _dtype[Any]
    uint16: _dtype[Any]
    uint32: _dtype[Any]
    uint64: _dtype[Any]


class SupportsReal[T](Protocol):
    @property
    def real(self) -> T: ...


class SupportsImag[T](Protocol):
    @property
    def imag(self) -> T: ...


@runtime_checkable
class array[ShapeType, DType: np.dtype[Any]](Protocol):
    """Minimal duck array named array uses.

    Corresponds to np.ndarray.
    """

    @property
    def shape(self) -> Shape: ...

    @property
    def dtype(self) -> DType: ...


@runtime_checkable
class arrayfunction[ShapeType, DType: np.dtype[Any]](array[ShapeType, DType], Protocol):
    """Duck array supporting NEP 18.

    Corresponds to np.ndarray.
    """

    @overload
    def __getitem__(
        self, key: arrayfunction[Any, Any] | tuple[arrayfunction[Any, Any], ...], /
    ) -> arrayfunction[Any, DType]: ...

    @overload
    def __getitem__(self, key: IndexKeyLike, /) -> Any: ...

    def __getitem__(
        self,
        key: (
            IndexKeyLike | arrayfunction[Any, Any] | tuple[arrayfunction[Any, Any], ...]
        ),
        /,
    ) -> arrayfunction[Any, DType] | Any: ...

    @overload
    def __array__(
        self, dtype: None = ..., /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType]: ...

    @overload
    def __array__[DType2: np.dtype[Any]](
        self, dtype: DType2, /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType2]: ...

    def __array__[DType2: np.dtype[Any]](
        self, dtype: DType2 | None = ..., /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType2] | np.ndarray[Any, DType]: ...

    # TODO: Should return the same subclass but with a new dtype generic.
    # https://github.com/python/typing/issues/548
    def __array_ufunc__(
        self,
        ufunc: Any,
        method: Any,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any: ...

    # TODO: Should return the same subclass but with a new dtype generic.
    # https://github.com/python/typing/issues/548
    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Iterable[type],
        args: Iterable[Any],
        kwargs: Mapping[str, Any],
    ) -> Any: ...

    @property
    def imag(self) -> arrayfunction[ShapeType, Any]: ...

    @property
    def real(self) -> arrayfunction[ShapeType, Any]: ...


@runtime_checkable
class arrayapi[ShapeType, DType: np.dtype[Any]](array[ShapeType, DType], Protocol):
    """Duck array supporting NEP 47.

    Corresponds to np.ndarray.
    """

    def __getitem__(
        self,
        key: (
            IndexKeyLike | Any
        ),  # TODO: Any should be _arrayapi[Any, _dtype[np.integer]]
        /,
    ) -> arrayapi[Any, Any]: ...

    def __array_namespace__(self) -> ModuleType: ...

    def to_device(
        self, device: _Device, /, stream: None = None
    ) -> _arrayapi[_ShapeType_co, _DType_co]: ...

    @property
    def device(self) -> _Device: ...

    @property
    def mT(self) -> _arrayapi[Any, _DType_co]: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_arrayfunction_or_api = (arrayfunction, arrayapi)

type duckarray[ShapeType, DType: np.dtype[Any]] = (  # noqa: PYI042
    arrayfunction[ShapeType, DType] | arrayapi[ShapeType, DType]
)

# Corresponds to np.typing.NDArray:
type DuckArray[ScalarType: np.generic] = arrayfunction[Any, np.dtype[ScalarType]]

# Lists of Python scalars, which numpy converts to arrays of a known dtype, e.g.
# list[float] to float64. Nested up to three levels: lists are invariant, so a
# recursive alias would not match e.g. list[list[int]].
type NestedList[T] = list[T] | list[list[T]] | list[list[list[T]]]


@runtime_checkable
class chunkedarray[ShapeType, DType: np.dtype[Any]](array[ShapeType, DType], Protocol):
    """Minimal chunked duck array.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


@runtime_checkable
class chunkedarrayfunction[ShapeType, DType: np.dtype[Any]](
    arrayfunction[ShapeType, DType], Protocol
):
    """Chunked duck array supporting NEP 18.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


@runtime_checkable
class chunkedarrayapi[ShapeType, DType: np.dtype[Any]](
    arrayapi[ShapeType, DType], Protocol
):
    """Chunked duck array supporting NEP 47.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_chunkedarrayfunction_or_api = (chunkedarrayfunction, chunkedarrayapi)
type chunkedduckarray[ShapeType, DType: np.dtype[Any]] = (  # noqa: PYI042
    chunkedarrayfunction[ShapeType, DType] | chunkedarrayapi[ShapeType, DType]
)


@runtime_checkable
class sparsearray[ShapeType, DType: np.dtype[Any]](array[ShapeType, DType], Protocol):
    """Minimal sparse duck array.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


@runtime_checkable
class sparsearrayfunction[ShapeType, DType: np.dtype[Any]](
    arrayfunction[ShapeType, DType], Protocol
):
    """Sparse duck array supporting NEP 18.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


@runtime_checkable
class sparsearrayapi[ShapeType, DType: np.dtype[Any]](
    arrayapi[ShapeType, DType], Protocol
):
    """Sparse duck array supporting NEP 47.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_sparsearrayfunction_or_api = (sparsearrayfunction, sparsearrayapi)
type sparseduckarray[ShapeType, DType: np.dtype[Any]] = (  # noqa: PYI042
    sparsearrayfunction[ShapeType, DType] | sparsearrayapi[ShapeType, DType]
)

ErrorHandling = Literal["raise", "ignore"]
ErrorHandlingWithWarn = Literal["raise", "warn", "ignore"]
