from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from types import EllipsisType, ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Never,
    Protocol,
    SupportsIndex,
    TypedDict,
    Union,
    overload,
    runtime_checkable,
)

import numpy as np

if TYPE_CHECKING:
    from enum import IntEnum

    from typing_extensions import TypeVar
else:
    from typing import TypeVar


class Default(list[Never]):
    """Non-Hashable default value.

    A replacement value for Optional None since it is Hashable. Subclasses
    ``list`` solely for its non-hashability; none of ``list``'s behavior is
    used.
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

# Type variables used by the array API functions, which are not generic in the PEP
# 695 sense:
T = TypeVar("T")
ScalarType = TypeVar("ScalarType", bound=np.generic)
DType = TypeVar("DType", bound=np.dtype[Any])
ShapeType = TypeVar("ShapeType", bound=Any)

# A shorter spelling of `np.dtype`, which is used a lot:
dtype = np.dtype


# A protocol for anything with the dtype attribute
@runtime_checkable
class SupportsDType[DType: dtype[Any]](Protocol):
    @property
    def dtype(self) -> DType: ...


# A subset of `npt.DTypeLike` that can be parametrized w.r.t. `np.generic`
type DTypeLike[ScalarType: np.generic] = (
    dtype[ScalarType] | type[ScalarType] | SupportsDType[dtype[ScalarType]]
)

# For unknown shapes Dask uses np.nan, array_api uses None:
IntOrUnknown = int
Shape = tuple[IntOrUnknown, ...]
ShapeLike = Union[SupportsIndex, Sequence[SupportsIndex]]
Shape1D = tuple[int]

Axis = int
Axes = tuple[Axis, ...]
AxisLike = Union[Axis, Axes]

Chunks = tuple[Shape, ...]
NormalizedChunks = tuple[tuple[int, ...], ...]
# FYI in some cases we don't allow `None`, which this doesn't take account of.
# # FYI the `str` is for a size string, e.g. "16MB", supported by dask.
type T_ChunkDim = str | int | Literal["auto", "preserve"] | tuple[int, ...] | None  # noqa: PYI051
# A top-level `None` is not allowed (use `T_Chunks | None` where it means "don't
# chunk"), but `None` stays valid for single dimensions inside the mapping or tuple.
# We allow the tuple form of this (though arguably we could transition to named dims only)
type T_Chunks = (
    str
    | int
    | Literal["auto", "preserve"]  # noqa: PYI051
    | tuple[int, ...]
    | Mapping[Any, T_ChunkDim]
    | tuple[T_ChunkDim, ...]
)

Dim = Hashable
Dims = tuple[Dim, ...]
# A single dim or a tuple of dims, unlike the more permissive `DimsLike` below:
DimsLike2 = Union[Dim, Dims]
# single str is also allowed, but luckily str = Iterable[str]
type DimsLike[DimType: Hashable] = Iterable[DimType] | EllipsisType | None

# https://data-apis.org/array-api/latest/API_specification/indexing.html
# TODO: np.array_api was bugged and didn't allow (None,), but should!
# https://github.com/numpy/numpy/pull/25022
# https://github.com/data-apis/array-api/pull/674
IndexKeyNoEllipsis = Union[int, slice, None]
IndexKey = Union[IndexKeyNoEllipsis, EllipsisType]
IndexKeysNoEllipsis = tuple[IndexKeyNoEllipsis, ...]
IndexKeys = tuple[IndexKey, ...]
IndexKeysDims = tuple[IndexKey | Dims, ...]
IndexKeyLike = Union[IndexKey, IndexKeys]

AttrsLike = Union[Mapping[Any, Any], None]

Device = Any


class IInfo(Protocol):
    bits: int
    max: int
    min: int
    dtype: dtype[Any]


class FInfo(Protocol):
    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: dtype[Any]


Capabilities = TypedDict(
    "Capabilities",
    {
        "boolean indexing": bool,
        "data-dependent shapes": bool,
        "max dimensions": int | None,
    },
)

DefaultDataTypes = TypedDict(
    "DefaultDataTypes",
    {
        "real floating": dtype[Any],
        "complex floating": dtype[Any],
        "integral": dtype[Any],
        "indexing": dtype[Any],
    },
)


class DataTypes(TypedDict, total=False):
    bool: dtype[Any]
    float32: dtype[Any]
    float64: dtype[Any]
    complex64: dtype[Any]
    complex128: dtype[Any]
    int8: dtype[Any]
    int16: dtype[Any]
    int32: dtype[Any]
    int64: dtype[Any]
    uint8: dtype[Any]
    uint16: dtype[Any]
    uint32: dtype[Any]
    uint64: dtype[Any]


class SupportsReal[T](Protocol):
    @property
    def real(self) -> T: ...


class SupportsImag[T](Protocol):
    @property
    def imag(self) -> T: ...


@runtime_checkable
class array[ShapeType, DType: dtype[Any]](Protocol):
    """Minimal duck array named array uses.

    Corresponds to np.ndarray.
    """

    @property
    def shape(self) -> Shape: ...

    @property
    def dtype(self) -> DType: ...


@runtime_checkable
class arrayfunction[ShapeType, DType: dtype[Any]](array[ShapeType, DType], Protocol):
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
    def __array__[DType2: dtype[Any]](
        self, dtype: DType2, /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType2]: ...

    def __array__[DType2: dtype[Any]](
        self, dtype: DType2 | None = ..., /, *, copy: bool | None = ...
    ) -> np.ndarray[Any, DType2] | np.ndarray[Any, DType]: ...

    # TODO: Should return the same subclass but with a new dtype generic.
    # https://github.com/python/typing/issues/548
    def __array_ufunc__(
        self,
        ufunc: Any,
        method: Any,
        /,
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
class arrayapi[ShapeType, DType: dtype[Any]](array[ShapeType, DType], Protocol):
    """Duck array supporting NEP 47.

    Corresponds to np.ndarray.

    The members are the array object of the array API standard, including the
    special methods (the operators and the conversions), which the array API
    test suite checks:

    https://data-apis.org/array-api/latest/API_specification/array_object.html

    Note that the *in-place* operators (``__iadd__`` and friends) are not part
    of this protocol: the standard lets a conforming array leave them out, in
    which case python falls back to the equivalent binary operator. Neither is
    ``__len__`` part of the standard, so iterating a duck array is not covered
    by these protocols either.
    """

    # Indexing:
    def __getitem__(
        self,
        key: (
            IndexKeyLike | Any
        ),  # TODO: Any should be arrayapi[Any, dtype[np.integer]]
        /,
    ) -> arrayapi[Any, Any]: ...

    def __setitem__(
        self,
        key: IndexKeyLike | Any,  # TODO: same as for __getitem__
        value: arrayapi[Any, Any] | bool | int | float | complex,
        /,
    ) -> None: ...

    # Introspection:
    def __array_namespace__(
        self, /, *, api_version: str | None = None
    ) -> ModuleType: ...

    def to_device(
        self, device: Device, /, stream: None = None
    ) -> arrayapi[ShapeType, DType]: ...

    @property
    def device(self) -> Device: ...

    @property
    def mT(self) -> arrayapi[Any, DType]: ...

    # DLPack interchange:
    def __dlpack__(
        self,
        /,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[IntEnum, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...

    def __dlpack_device__(self, /) -> tuple[IntEnum, int]: ...

    # Conversion to python scalars, only for 0-dimensional arrays:
    def __bool__(self, /) -> bool: ...

    def __complex__(self, /) -> complex: ...

    def __float__(self, /) -> float: ...

    def __index__(self, /) -> int: ...

    def __int__(self, /) -> int: ...

    # Unary elementwise operators:
    def __abs__(self, /) -> arrayapi[ShapeType, DType]: ...

    def __invert__(self, /) -> arrayapi[ShapeType, DType]: ...

    def __neg__(self, /) -> arrayapi[ShapeType, DType]: ...

    def __pos__(self, /) -> arrayapi[ShapeType, DType]: ...

    # Arithmetic operators:
    def __add__(self, other: arrayapi[Any, Any] | complex, /) -> arrayapi[Any, Any]: ...

    def __floordiv__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __mod__(self, other: arrayapi[Any, Any] | complex, /) -> arrayapi[Any, Any]: ...

    def __mul__(self, other: arrayapi[Any, Any] | complex, /) -> arrayapi[Any, Any]: ...

    def __pow__(self, other: arrayapi[Any, Any] | complex, /) -> arrayapi[Any, Any]: ...

    def __sub__(self, other: arrayapi[Any, Any] | complex, /) -> arrayapi[Any, Any]: ...

    def __truediv__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    # Array operators:
    def __matmul__(self, other: arrayapi[Any, Any], /) -> arrayapi[Any, Any]: ...

    # Bitwise operators:
    def __and__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __lshift__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __or__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __rshift__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __xor__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    # Comparison operators, which return boolean arrays:
    def __eq__(  # type: ignore[override]
        self, other: object, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    def __ge__(
        self, other: arrayapi[Any, Any] | float, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    def __gt__(
        self, other: arrayapi[Any, Any] | float, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    def __le__(
        self, other: arrayapi[Any, Any] | float, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    def __lt__(
        self, other: arrayapi[Any, Any] | float, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    def __ne__(  # type: ignore[override]
        self, other: object, /
    ) -> arrayapi[Any, dtype[np.bool_]]: ...

    # Reflected arithmetic operators:
    def __radd__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rfloordiv__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rmod__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rmul__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rpow__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rsub__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    def __rtruediv__(
        self, other: arrayapi[Any, Any] | complex, /
    ) -> arrayapi[Any, Any]: ...

    # Reflected array operator:
    def __rmatmul__(self, other: arrayapi[Any, Any], /) -> arrayapi[Any, Any]: ...

    # Reflected bitwise operators:
    def __rand__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __rlshift__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __ror__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __rrshift__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...

    def __rxor__(self, other: arrayapi[Any, Any] | int, /) -> arrayapi[Any, Any]: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_arrayfunction_or_api = (arrayfunction, arrayapi)

type duckarray[ShapeType, DType: dtype[Any]] = (  # noqa: PYI042
    arrayfunction[ShapeType, DType] | arrayapi[ShapeType, DType]
)

# Corresponds to np.typing.NDArray:
type DuckArray[ScalarType: np.generic] = arrayfunction[Any, dtype[ScalarType]]

# Lists of Python scalars, which numpy converts to arrays of a known dtype, e.g.
# list[float] to float64. Nested up to three levels: lists are invariant, so a
# recursive alias would not match e.g. list[list[int]].
type NestedList[T] = list[T] | list[list[T]] | list[list[list[T]]]


@runtime_checkable
class chunkedarray[ShapeType, DType: dtype[Any]](array[ShapeType, DType], Protocol):
    """Minimal chunked duck array.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


@runtime_checkable
class chunkedarrayfunction[ShapeType, DType: dtype[Any]](
    arrayfunction[ShapeType, DType], Protocol
):
    """Chunked duck array supporting NEP 18.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


@runtime_checkable
class chunkedarrayapi[ShapeType, DType: dtype[Any]](
    arrayapi[ShapeType, DType], Protocol
):
    """Chunked duck array supporting NEP 47.

    Corresponds to np.ndarray.
    """

    @property
    def chunks(self) -> Chunks: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_chunkedarrayfunction_or_api = (chunkedarrayfunction, chunkedarrayapi)
type chunkedduckarray[ShapeType, DType: dtype[Any]] = (  # noqa: PYI042
    chunkedarrayfunction[ShapeType, DType] | chunkedarrayapi[ShapeType, DType]
)


@runtime_checkable
class sparsearray[ShapeType, DType: dtype[Any]](array[ShapeType, DType], Protocol):
    """Minimal sparse duck array.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


@runtime_checkable
class sparsearrayfunction[ShapeType, DType: dtype[Any]](
    arrayfunction[ShapeType, DType], Protocol
):
    """Sparse duck array supporting NEP 18.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


@runtime_checkable
class sparsearrayapi[ShapeType, DType: dtype[Any]](
    arrayapi[ShapeType, DType], Protocol
):
    """Sparse duck array supporting NEP 47.

    Corresponds to np.ndarray.
    """

    def todense(self) -> np.ndarray[Any, DType]: ...


# NamedArray can most likely use both __array_function__ and __array_namespace__:
_sparsearrayfunction_or_api = (sparsearrayfunction, sparsearrayapi)
type sparseduckarray[ShapeType, DType: dtype[Any]] = (  # noqa: PYI042
    sparsearrayfunction[ShapeType, DType] | sparsearrayapi[ShapeType, DType]
)

ErrorHandling = Literal["raise", "ignore"]
ErrorHandlingWithWarn = Literal["raise", "warn", "ignore"]
