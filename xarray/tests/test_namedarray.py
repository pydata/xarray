from __future__ import annotations

import copy
import sys
import sysconfig
from abc import abstractmethod
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Generic, cast, overload

import numpy as np
import pytest
from packaging.version import Version

from xarray.core.indexing import ExplicitlyIndexed
from xarray.namedarray._typing import (
    Default,
    DimType_co,
    DType_co,
    IndexKeyLike,
    ShapeType_co,
    _arrayfunction_or_api,
    _default,
    arrayapi,
)
from xarray.namedarray.core import NamedArray, from_array
from xarray.namedarray.utils import fake_target_chunksize, module_available
from xarray.tests import requires_array_api_strict, requires_cftime

if TYPE_CHECKING:
    from enum import IntEnum
    from types import ModuleType

    from numpy.typing import ArrayLike, DTypeLike, NDArray

    from xarray.namedarray._typing import (
        AttrsLike,
        Device,
        DuckArray,
        IndexKeyLike,
        IntOrUnknown,
        Shape,
        ShapeLike,
        duckarray,
    )


class CustomArrayBase[ShapeType_co, DType_co: np.dtype[Any]]:
    def __init__(self, array: duckarray[Any, DType_co]) -> None:
        self.array: duckarray[Any, DType_co] = array

    @property
    def dtype(self) -> DType_co:
        return self.array.dtype

    @property
    def shape(self) -> Shape:
        return self.array.shape


class CustomArray[ShapeType_co, DType_co: np.dtype[Any]](
    CustomArrayBase[ShapeType_co, DType_co]
):
    def __array__(
        self, dtype: DTypeLike | None = None, /, *, copy: bool | None = None
    ) -> np.ndarray[Any, np.dtype[np.generic]]:
        if Version(np.__version__) >= Version("2.0.0"):
            return np.asarray(self.array, dtype=dtype, copy=copy)
        else:
            return np.asarray(self.array, dtype=dtype)


class CustomArrayIndexable[ShapeType_co, DType_co: np.dtype[Any]](
    CustomArrayBase[ShapeType_co, DType_co], ExplicitlyIndexed
):
    @property
    def _api(self) -> arrayapi[Any, DType_co]:
        # this fake only ever wraps NEP 47 arrays: narrow the union once here
        # and every forwarded member below needs no cast:
        if not isinstance(self.array, arrayapi):
            raise TypeError(
                f"this fake requires an array API (NEP 47) array, "
                f"got {type(self.array)}"
            )
        return self.array

    def __getitem__(
        self, key: IndexKeyLike | CustomArrayIndexable[Any, Any], /
    ) -> CustomArrayIndexable[Any, DType_co]:
        if isinstance(key, CustomArrayIndexable):
            if isinstance(key.array, type(self.array)):
                return type(self)(array=self._api[key.array])
            else:
                raise TypeError("key must have the same array type as self")
        else:
            return type(self)(array=self._api[key])

    def __array_namespace__(self, /, *, api_version: str | None = None) -> ModuleType:
        return np

    # Members required by the arrayapi protocol, matching numpy:
    def to_device(
        self, device: Device, /, stream: None = None
    ) -> CustomArrayIndexable[Any, DType_co]:
        # the wrapped array is always host-resident:
        return self

    @property
    def device(self) -> Device:
        return self._api.device

    @property
    def mT(self) -> CustomArrayIndexable[Any, DType_co]:
        return type(self)(array=self._api.mT)

    def __setitem__(
        self,
        key: IndexKeyLike | Any,  # same width as the arrayapi protocol
        value: arrayapi[Any, Any] | bool | int | float | complex,
        /,
    ) -> None:
        self._api[key] = value

    # DLPack:
    def __dlpack__(
        self,
        /,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[IntEnum, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        return self._api.__dlpack__(
            stream=stream, max_version=max_version, dl_device=dl_device, copy=copy
        )

    def __dlpack_device__(self, /) -> tuple[IntEnum, int]:
        return self._api.__dlpack_device__()

    # Conversion to python scalars, only for 0-dimensional arrays:
    def __bool__(self, /) -> bool:
        return bool(self._api)

    def __complex__(self, /) -> complex:
        return complex(self._api)

    def __float__(self, /) -> float:
        return float(self._api)

    def __index__(self, /) -> int:
        return int(self._api.__index__())

    def __int__(self, /) -> int:
        return int(self._api)

    # The operators required by the arrayapi protocol. They are forwarded to the
    # wrapped array and the result is wrapped back up; neither dims nor dtypes
    # are tracked, this fake only has to satisfy the protocol. The binary
    # operators return Any on purpose: the wrapped numpy operation is not
    # dtype-tracked here, and a self-referential return type would put mypy
    # into a recursive protocol check whenever this fake is matched against
    # the arrayapi protocol with a free dtype parameter.
    def __abs__(self, /) -> CustomArrayIndexable[Any, DType_co]:
        return type(self)(abs(self._api))

    def __invert__(self, /) -> CustomArrayIndexable[Any, DType_co]:
        return type(self)(~self._api)

    def __neg__(self, /) -> CustomArrayIndexable[Any, DType_co]:
        return type(self)(-self._api)

    def __pos__(self, /) -> CustomArrayIndexable[Any, DType_co]:
        return type(self)(+self._api)

    def __add__(self, other: Any, /) -> Any:
        return type(self)(self._api + other)

    def __floordiv__(self, other: Any, /) -> Any:
        return type(self)(self._api // other)

    def __mod__(self, other: Any, /) -> Any:
        return type(self)(self._api % other)

    def __mul__(self, other: Any, /) -> Any:
        return type(self)(self._api * other)

    def __pow__(self, other: Any, /) -> Any:
        return type(self)(self._api**other)

    def __sub__(self, other: Any, /) -> Any:
        return type(self)(self._api - other)

    def __truediv__(self, other: Any, /) -> Any:
        return type(self)(self._api / other)

    def __matmul__(self, other: Any, /) -> Any:
        return type(self)(self._api @ other)

    def __and__(self, other: Any, /) -> Any:
        return type(self)(self._api & other)

    def __lshift__(self, other: Any, /) -> Any:
        return type(self)(self._api << other)

    def __or__(self, other: Any, /) -> Any:
        return type(self)(self._api | other)

    def __rshift__(self, other: Any, /) -> Any:
        return type(self)(self._api >> other)

    def __xor__(self, other: Any, /) -> Any:
        return type(self)(self._api ^ other)

    def __eq__(self, other: Any, /) -> Any:
        return type(self)(self._api == other)

    def __ge__(self, other: Any, /) -> Any:
        return type(self)(self._api >= other)

    def __gt__(self, other: Any, /) -> Any:
        return type(self)(self._api > other)

    def __le__(self, other: Any, /) -> Any:
        return type(self)(self._api <= other)

    def __lt__(self, other: Any, /) -> Any:
        return type(self)(self._api < other)

    def __ne__(self, other: Any, /) -> Any:
        return type(self)(self._api != other)

    def __radd__(self, other: Any, /) -> Any:
        return type(self)(other + self._api)

    def __rfloordiv__(self, other: Any, /) -> Any:
        return type(self)(other // self._api)

    def __rmod__(self, other: Any, /) -> Any:
        return type(self)(other % self._api)

    def __rmul__(self, other: Any, /) -> Any:
        return type(self)(other * self._api)

    def __rpow__(self, other: Any, /) -> Any:
        return type(self)(other**self._api)

    def __rsub__(self, other: Any, /) -> Any:
        return type(self)(other - self._api)

    def __rtruediv__(self, other: Any, /) -> Any:
        return type(self)(other / self._api)

    def __rmatmul__(self, other: Any, /) -> Any:
        return type(self)(other @ self._api)

    def __rand__(self, other: Any, /) -> Any:
        return type(self)(other & self._api)

    def __rlshift__(self, other: Any, /) -> Any:
        return type(self)(other << self._api)

    def __ror__(self, other: Any, /) -> Any:
        return type(self)(other | self._api)

    def __rrshift__(self, other: Any, /) -> Any:
        return type(self)(other >> self._api)

    def __rxor__(self, other: Any, /) -> Any:
        return type(self)(other ^ self._api)


def check_duck_array_typevar[DType: np.dtype[Any]](
    a: duckarray[Any, DType],
) -> duckarray[Any, DType]:
    # Mypy checks a is valid:
    b: duckarray[Any, DType] = a

    # Runtime check if valid:
    if isinstance(b, _arrayfunction_or_api):
        return b
    else:
        missing_attrs = ""
        actual_attrs = set(dir(b))
        for t in _arrayfunction_or_api:
            if sys.version_info >= (3, 13):
                # https://github.com/python/cpython/issues/104873
                from typing import get_protocol_members

                expected_attrs = get_protocol_members(t)
            else:
                expected_attrs = t.__protocol_attrs__

            missing_attrs_ = expected_attrs - actual_attrs
            if missing_attrs_:
                missing_attrs += f"{t.__name__} - {missing_attrs_}\n"
        raise TypeError(
            f"a ({type(a)}) is not a valid _arrayfunction or _arrayapi. "
            "Missing following attrs:\n"
            f"{missing_attrs}"
        )


class NamedArraySubclassobjects:
    @pytest.fixture
    def target(self, data: np.ndarray[Any, Any]) -> Any:
        """Fixture that needs to be overridden."""
        raise NotImplementedError

    @abstractmethod
    def cls(self, *args: Any, **kwargs: Any) -> Any:
        """Create an instance of the class under test; needs to be overridden."""
        raise NotImplementedError

    @pytest.fixture
    def data(self) -> np.ndarray[Any, np.dtype[Any]]:
        return 0.5 * np.arange(10).reshape(2, 5)

    @pytest.fixture
    def random_inputs(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        return np.arange(3 * 4 * 5, dtype=np.float32).reshape((3, 4, 5))

    def test_properties(self, target: Any, data: Any) -> None:
        assert target.dims == ("x", "y")
        assert np.array_equal(target.data, data)
        assert target.dtype == float
        assert target.shape == (2, 5)
        assert target.ndim == 2
        assert target.sizes == {"x": 2, "y": 5}
        assert target.size == 10
        assert target.nbytes == 80
        assert len(target) == 2

    def test_attrs(self, target: Any) -> None:
        assert target.attrs == {}
        attrs = {"foo": "bar"}
        target.attrs = attrs
        assert target.attrs == attrs
        assert isinstance(target.attrs, dict)
        target.attrs["foo"] = "baz"
        assert target.attrs["foo"] == "baz"

    @pytest.mark.parametrize(
        "expected", [np.array([1, 2], dtype=np.dtype(np.int8)), [1, 2]]
    )
    def test_init(self, expected: Any) -> None:
        actual = self.cls(("x",), expected)
        assert np.array_equal(np.asarray(actual.data), expected)

        actual = self.cls(("x",), expected)
        assert np.array_equal(np.asarray(actual.data), expected)

    def test_data(self, random_inputs: Any) -> None:
        expected = self.cls(["x", "y", "z"], random_inputs)
        assert np.array_equal(np.asarray(expected.data), random_inputs)
        with pytest.raises(ValueError):
            expected.data = np.random.random((3, 4)).astype(np.float64)
        d2 = np.arange(3 * 4 * 5, dtype=np.float32).reshape((3, 4, 5))
        expected.data = d2
        assert np.array_equal(np.asarray(expected.data), d2)


class TestNamedArray(NamedArraySubclassobjects):
    def cls(self, *args: Any, **kwargs: Any) -> NamedArray[Any, Any, Any]:
        return NamedArray(*args, **kwargs)

    @pytest.fixture
    def target(self, data: np.ndarray[Any, Any]) -> NamedArray[Any, Any, Any]:
        return NamedArray(["x", "y"], data)

    @pytest.mark.parametrize(
        "expected",
        [
            np.array([1, 2], dtype=np.dtype(np.int8)),
            pytest.param(
                [1, 2],
                marks=pytest.mark.xfail(
                    reason="NamedArray only supports array-like objects"
                ),
            ),
        ],
    )
    def test_init(self, expected: Any) -> None:
        super().test_init(expected)

    @pytest.mark.parametrize(
        "dims, data, expected, raise_error",
        [
            (("x",), [1, 2, 3], np.array([1, 2, 3]), False),
            ((1,), np.array([4, 5, 6]), np.array([4, 5, 6]), False),
            ((), 2, np.array(2), False),
            # Fail:
            (
                ("x",),
                NamedArray("time", np.array([1, 2, 3], dtype=np.dtype(np.int64))),
                np.array([1, 2, 3]),
                True,
            ),
        ],
    )
    def test_from_array(
        self,
        dims: Iterable[Hashable],
        data: ArrayLike,
        expected: np.ndarray[Any, Any],
        raise_error: bool,
    ) -> None:
        actual: NamedArray[Any, Any, Any]
        if raise_error:
            with pytest.raises(TypeError, match="already a Named array"):
                actual = from_array(dims, data)

                # Named arrays are not allowed:
                from_array(actual)  # type: ignore[call-overload]
        else:
            actual = from_array(dims, data)

            assert np.array_equal(np.asarray(actual.data), expected)

    def test_from_array_with_masked_array(self) -> None:
        masked_array: np.ndarray[Any, np.dtype[np.generic]]
        masked_array = np.ma.array([1, 2, 3], mask=[False, True, False])
        with pytest.raises(NotImplementedError):
            from_array(("x",), masked_array)

    def test_from_array_with_0d_object(self) -> None:
        data = np.empty((), dtype=object)
        data[()] = (10, 12, 12)
        narr: NamedArray[Any, Any, Any] = from_array((), data)
        np.array_equal(np.asarray(narr.data), data)

    # TODO: Make xr.core.indexing.ExplicitlyIndexed pass as a subclass of_arrayfunction_or_api
    # and remove this test.
    def test_from_array_with_explicitly_indexed(
        self, random_inputs: np.ndarray[Any, Any]
    ) -> None:
        array: CustomArray[Any, Any]
        array = CustomArray(random_inputs)
        output: NamedArray[Any, Any, Any]
        output = from_array(("x", "y", "z"), array)
        assert isinstance(output.data, np.ndarray)

        array2: CustomArrayIndexable[Any, Any]
        array2 = CustomArrayIndexable(random_inputs)
        output2: NamedArray[Any, Any, Any]
        output2 = from_array(("x", "y", "z"), array2)
        assert isinstance(output2.data, CustomArrayIndexable)

    def test_real_and_imag(self) -> None:
        expected_real: np.ndarray[Any, np.dtype[np.float64]]
        expected_real = np.arange(3, dtype=np.float64)

        expected_imag: np.ndarray[Any, np.dtype[np.float64]]
        expected_imag = -np.arange(3, dtype=np.float64)

        arr: np.ndarray[Any, np.dtype[np.complex128]]
        arr = expected_real + 1j * expected_imag

        named_array: NamedArray[Any, np.dtype[np.complex128], Hashable]
        named_array = NamedArray(["x"], arr)

        actual_real: duckarray[Any, np.dtype[np.float64]] = named_array.real.data
        assert np.array_equal(np.asarray(actual_real), expected_real)
        assert actual_real.dtype == expected_real.dtype

        actual_imag: duckarray[Any, np.dtype[np.float64]] = named_array.imag.data
        assert np.array_equal(np.asarray(actual_imag), expected_imag)
        assert actual_imag.dtype == expected_imag.dtype

    # Additional tests as per your original class-based code
    @pytest.mark.parametrize(
        "data, dtype",
        [
            ("foo", np.dtype("U3")),
            (b"foo", np.dtype("S3")),
        ],
    )
    def test_from_array_0d_string(self, data: Any, dtype: DTypeLike | None) -> None:
        named_array: NamedArray[Any, Any, Any]
        named_array = from_array([], data)
        assert named_array.data == data
        assert named_array.dims == ()
        assert named_array.sizes == {}
        assert named_array.attrs == {}
        assert named_array.ndim == 0
        assert named_array.size == 1
        assert named_array.dtype == dtype

    def test_from_array_0d_object(self) -> None:
        named_array: NamedArray[Any, Any, Any]
        named_array = from_array([], (10, 12, 12))
        expected_data = np.empty((), dtype=object)
        expected_data[()] = (10, 12, 12)
        assert np.array_equal(np.asarray(named_array.data), expected_data)

        assert named_array.dims == ()
        assert named_array.sizes == {}
        assert named_array.attrs == {}
        assert named_array.ndim == 0
        assert named_array.size == 1
        assert named_array.dtype == np.dtype("O")

    def test_from_array_0d_datetime(self) -> None:
        named_array: NamedArray[Any, Any, Any]
        named_array = from_array([], np.datetime64("2000-01-01"))
        assert named_array.dtype == np.dtype("datetime64[D]")

    @pytest.mark.parametrize(
        "timedelta, expected_dtype",
        [
            (np.timedelta64(1, "D"), np.dtype("timedelta64[D]")),
            (np.timedelta64(1, "s"), np.dtype("timedelta64[s]")),
            (np.timedelta64(1, "m"), np.dtype("timedelta64[m]")),
            (np.timedelta64(1, "h"), np.dtype("timedelta64[h]")),
            (np.timedelta64(1, "us"), np.dtype("timedelta64[us]")),
            (np.timedelta64(1, "ns"), np.dtype("timedelta64[ns]")),
            (np.timedelta64(1, "ps"), np.dtype("timedelta64[ps]")),
            (np.timedelta64(1, "fs"), np.dtype("timedelta64[fs]")),
            (np.timedelta64(1, "as"), np.dtype("timedelta64[as]")),
        ],
    )
    def test_from_array_0d_timedelta(
        self, timedelta: np.timedelta64, expected_dtype: np.dtype[np.timedelta64]
    ) -> None:
        named_array: NamedArray[Any, Any, Any]
        named_array = from_array([], timedelta)
        assert named_array.dtype == expected_dtype
        assert named_array.data == timedelta

    @pytest.mark.parametrize(
        "dims, data_shape, new_dims, raises",
        [
            (["x", "y", "z"], (2, 3, 4), ["a", "b", "c"], False),
            (["x", "y", "z"], (2, 3, 4), ["a", "b"], True),
            (["x", "y", "z"], (2, 4, 5), ["a", "b", "c", "d"], True),
            ([], [], (), False),
            ([], [], ("x",), True),
        ],
    )
    def test_dims_setter(
        self, dims: Any, data_shape: Any, new_dims: Any, raises: bool
    ) -> None:
        named_array: NamedArray[Any, Any, Any]
        named_array = NamedArray(dims, np.asarray(np.random.random(data_shape)))
        assert named_array.dims == tuple(dims)
        if raises:
            with pytest.raises(ValueError):
                named_array.dims = new_dims
        else:
            named_array.dims = new_dims
            assert named_array.dims == tuple(new_dims)

    def test_duck_array_class(self) -> None:
        numpy_a: NDArray[np.int64]
        numpy_a = np.array([2.1, 4], dtype=np.dtype(np.int64))
        check_duck_array_typevar(numpy_a)

        masked_a: np.ma.MaskedArray[Any, np.dtype[np.int64]]
        masked_a = np.ma.asarray([2.1, 4], dtype=np.dtype(np.int64))
        check_duck_array_typevar(masked_a)

        custom_a: CustomArrayIndexable[Any, np.dtype[np.int64]]
        custom_a = CustomArrayIndexable(numpy_a)
        check_duck_array_typevar(custom_a)

    @requires_array_api_strict
    def test_duck_array_class_array_api(self) -> None:
        # Test numpy's array api:
        import array_api_strict as nxp

        # TODO: nxp doesn't use dtype typevars, so can only use Any for the moment:
        arrayapi_a = cast(
            "duckarray[Any, Any]",  #  duckarray[Any, np.dtype[np.int64]]
            nxp.asarray([2.1, 4], dtype=nxp.int64),
        )
        check_duck_array_typevar(arrayapi_a)

    def test_new_namedarray(self) -> None:
        dtype_float = np.dtype(np.float32)
        narr_float: NamedArray[Any, np.dtype[np.float32], Hashable]
        narr_float = NamedArray(("x",), np.array([1.5, 3.2], dtype=dtype_float))
        assert narr_float.dtype == dtype_float

        dtype_int = np.dtype(np.int8)
        narr_int: NamedArray[Any, np.dtype[np.int8], Hashable]
        narr_int = narr_float._new(("x",), np.array([1, 3], dtype=dtype_int))
        assert narr_int.dtype == dtype_int

        class Variable(
            NamedArray[ShapeType_co, DType_co, DimType_co],
            Generic[ShapeType_co, DType_co, DimType_co],
        ):
            @overload
            def _new(
                self,
                dims: Default = ...,
                data: Default = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[ShapeType_co, DType_co, DimType_co]: ...

            @overload
            def _new[DimType: Hashable](
                self,
                dims: Iterable[DimType] = ...,
                data: Default = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[ShapeType_co, DType_co, DimType]: ...

            @overload
            def _new[DType: np.dtype[Any]](
                self,
                dims: Default = ...,
                data: duckarray[Any, DType] = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[Any, DType, DimType_co]: ...

            @overload
            def _new[DimType: Hashable, DType: np.dtype[Any]](
                self,
                dims: Iterable[DimType] = ...,
                data: duckarray[Any, DType] = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[Any, DType, DimType]: ...

            def _new[DimType: Hashable, DType: np.dtype[Any]](
                self,
                dims: Iterable[DimType] | Default = _default,
                data: duckarray[Any, DType] | Default = _default,
                attrs: AttrsLike | Default = _default,
            ) -> (
                Variable[Any, DType, DimType_co]
                | Variable[Any, DType, DimType]
                | Variable[ShapeType_co, DType_co, DimType_co]
                | Variable[ShapeType_co, DType_co, DimType]
            ):
                dims_ = copy.copy(self._dims) if dims is _default else dims

                attrs_: Mapping[Any, Any] | None
                if isinstance(attrs, Default):
                    attrs_ = None if self._attrs is None else self._attrs.copy()
                else:
                    attrs_ = attrs

                if data is _default:
                    return type(self)(dims_, copy.copy(self._data), attrs_)  # type: ignore[arg-type]
                cls_ = cast("type[Variable[Any, DType, DimType]]", type(self))
                return cls_(dims_, data, attrs_)  # type: ignore[arg-type]

        var_float: Variable[Any, np.dtype[np.float32], Hashable]
        var_float = Variable(("x",), np.array([1.5, 3.2], dtype=dtype_float))
        assert var_float.dtype == dtype_float

        var_int: Variable[Any, np.dtype[np.int8], Hashable]
        var_int = var_float._new(("x",), np.array([1, 3], dtype=dtype_int))
        assert var_int.dtype == dtype_int

    def test_replace_namedarray(self) -> None:
        dtype_float = np.dtype(np.float32)
        np_val: np.ndarray[Any, np.dtype[np.float32]]
        np_val = np.array([1.5, 3.2], dtype=dtype_float)
        np_val2: np.ndarray[Any, np.dtype[np.float32]]
        np_val2 = 2 * np_val

        narr_float: NamedArray[Any, np.dtype[np.float32], Hashable]
        narr_float = NamedArray(("x",), np_val)
        assert narr_float.dtype == dtype_float

        narr_float2: NamedArray[Any, np.dtype[np.float32], Hashable]
        narr_float2 = NamedArray(("x",), np_val2)
        assert narr_float2.dtype == dtype_float

        class Variable(
            NamedArray[ShapeType_co, DType_co, DimType_co],
            Generic[ShapeType_co, DType_co, DimType_co],
        ):
            @overload
            def _new(
                self,
                dims: Default = ...,
                data: Default = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[ShapeType_co, DType_co, DimType_co]: ...

            @overload
            def _new[DimType: Hashable](
                self,
                dims: Iterable[DimType] = ...,
                data: Default = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[ShapeType_co, DType_co, DimType]: ...

            @overload
            def _new[DType: np.dtype[Any]](
                self,
                dims: Default = ...,
                data: duckarray[Any, DType] = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[Any, DType, DimType_co]: ...

            @overload
            def _new[DimType: Hashable, DType: np.dtype[Any]](
                self,
                dims: Iterable[DimType] = ...,
                data: duckarray[Any, DType] = ...,
                attrs: AttrsLike | Default = ...,
            ) -> Variable[Any, DType, DimType]: ...

            def _new[DimType: Hashable, DType: np.dtype[Any]](
                self,
                dims: Iterable[DimType] | Default = _default,
                data: duckarray[Any, DType] | Default = _default,
                attrs: AttrsLike | Default = _default,
            ) -> (
                Variable[Any, DType, DimType_co]
                | Variable[Any, DType, DimType]
                | Variable[ShapeType_co, DType_co, DimType_co]
                | Variable[ShapeType_co, DType_co, DimType]
            ):
                dims_ = copy.copy(self._dims) if dims is _default else dims

                attrs_: Mapping[Any, Any] | None
                if isinstance(attrs, Default):
                    attrs_ = None if self._attrs is None else self._attrs.copy()
                else:
                    attrs_ = attrs

                if data is _default:
                    return type(self)(dims_, copy.copy(self._data), attrs_)  # type: ignore[arg-type]
                cls_ = cast("type[Variable[Any, DType, DimType]]", type(self))
                return cls_(dims_, data, attrs_)  # type: ignore[arg-type]

        var_float: Variable[Any, np.dtype[np.float32], Hashable]
        var_float = Variable(("x",), np_val)
        assert var_float.dtype == dtype_float

        var_float2: Variable[Any, np.dtype[np.float32], Hashable]
        var_float2 = var_float._replace(("x",), np_val2)
        assert var_float2.dtype == dtype_float

    @pytest.mark.parametrize(
        "dim,expected_ndim,expected_shape,expected_dims",
        [
            (None, 3, (1, 2, 5), (None, "x", "y")),
            (_default, 3, (1, 2, 5), ("dim_2", "x", "y")),
            ("z", 3, (1, 2, 5), ("z", "x", "y")),
        ],
    )
    def test_expand_dims(
        self,
        target: NamedArray[Any, np.dtype[np.float32], Hashable],
        dim: Hashable | Default,
        expected_ndim: int,
        expected_shape: ShapeLike,
        expected_dims: tuple[Hashable, ...],
    ) -> None:
        result = target.expand_dims(dim=dim)
        assert result.ndim == expected_ndim
        assert result.shape == expected_shape
        assert result.dims == expected_dims

    @pytest.mark.parametrize(
        "dims, expected_sizes",
        [
            ((), {"y": 5, "x": 2}),
            (["y", "x"], {"y": 5, "x": 2}),
            (["y", ...], {"y": 5, "x": 2}),
        ],
    )
    def test_permute_dims(
        self,
        target: NamedArray[Any, np.dtype[np.float32], Hashable],
        dims: Sequence[Hashable],
        expected_sizes: dict[Hashable, IntOrUnknown],
    ) -> None:
        actual = target.permute_dims(*dims)
        assert actual.sizes == expected_sizes

    def test_permute_dims_errors(
        self,
        target: NamedArray[Any, np.dtype[np.float32], Hashable],
    ) -> None:
        with pytest.raises(ValueError, match=r"'y'.*permuted list"):
            dims = ["y"]
            target.permute_dims(*dims)

    @pytest.mark.parametrize(
        "broadcast_dims,expected_ndim",
        [
            ({"x": 2, "y": 5}, 2),
            ({"x": 2, "y": 5, "z": 2}, 3),
            ({"w": 1, "x": 2, "y": 5}, 3),
        ],
    )
    def test_broadcast_to(
        self,
        target: NamedArray[Any, np.dtype[np.float32], Hashable],
        broadcast_dims: Mapping[Hashable, int],
        expected_ndim: int,
    ) -> None:
        expand_dims = set(broadcast_dims.keys()) - set(target.dims)
        # loop over expand_dims and call .expand_dims(dim=dim) in a loop
        for dim in expand_dims:
            target = target.expand_dims(dim=dim)
        result = target.broadcast_to(broadcast_dims)
        assert result.ndim == expected_ndim
        assert result.sizes == broadcast_dims

    def test_broadcast_to_errors(
        self, target: NamedArray[Any, np.dtype[np.float32], Hashable]
    ) -> None:
        with pytest.raises(
            ValueError,
            match=r"operands could not be broadcast together with remapped shapes",
        ):
            target.broadcast_to({"x": 2, "y": 2})

        with pytest.raises(ValueError, match=r"Cannot add new dimensions"):
            target.broadcast_to({"x": 2, "y": 2, "z": 2})

    def test_warn_on_repeated_dimension_names(self) -> None:
        with pytest.warns(UserWarning, match="Duplicate dimension names"):
            NamedArray(("x", "x"), np.arange(4).reshape(2, 2))

    def test_aggregation(self) -> None:
        x: NamedArray[Any, np.dtype[np.int64], Hashable]
        x = NamedArray(("x", "y"), np.arange(4).reshape(2, 2))

        result = x.sum()
        assert isinstance(result.data, np.ndarray)


def test_repr() -> None:
    x: NamedArray[Any, np.dtype[np.uint64], Hashable]
    x = NamedArray(("x",), np.array([0], dtype=np.uint64))

    # Reprs should not crash:
    r = x.__repr__()
    x._repr_html_()

    # Basic comparison:
    assert r == "<xarray.NamedArray (x: 1)> Size: 8B\narray([0], dtype=uint64)"


@pytest.mark.parametrize(
    "input_array, expected_chunksize_faked, expected_dtype",
    [
        (np.arange(100, dtype=np.int64).reshape(10, 10), 1024, np.int64),
        (np.arange(100).reshape(10, 10).astype(np.float32), 1024, np.float32),
    ],
)
def test_fake_target_chunksize(
    input_array: DuckArray[Any],
    expected_chunksize_faked: int,
    expected_dtype: DTypeLike,
) -> None:
    """Check that `fake_target_chunksize` returns the expected chunksize and dtype.

    - It pretends to dask we are chunking an array with an 8-byte dtype, ie. a float64.
    As such, it will *double* the amount of memory a 4-byte dtype (like float32) would try to use,
    fooling it into actually using the correct amount of memory. For object dtypes, which are
    generally larger, it will reduce the effective dask configuration chunksize, reducing the size of
    the arrays per chunk such that we get the same amount of memory used.
    """
    target_chunksize = 1024

    faked_chunksize, dtype = fake_target_chunksize(input_array, target_chunksize)

    assert faked_chunksize == expected_chunksize_faked
    assert dtype == expected_dtype


@requires_cftime
def test_fake_target_chunksize_cftime() -> None:
    """Check that `fake_target_chunksize` returns the expected chunksize and dtype.

    - It pretends to dask we are chunking an array with an 8-byte dtype, ie. a float64.
    - This is the same as the above test, but specifically for a CFTime array case - split for testing reasons
    """
    import cftime

    target_chunksize = 1024

    input_array = np.array(
        [
            cftime.Datetime360Day(2000, month, day, 0, 0, 0, 0)
            for month in range(1, 11)
            for day in range(1, 11)
        ],
        dtype=object,
    ).reshape(10, 10)

    faked_chunksize, dtype = fake_target_chunksize(input_array, target_chunksize)  # type: ignore[arg-type,unused-ignore]

    # sys.getsizeof of the object array is smaller on 32-bit platforms and larger on
    # free-threaded builds, which have a larger object header
    if sys.maxsize <= 2**32:
        expected = 146
    elif sysconfig.get_config_var("Py_GIL_DISABLED"):
        expected = 64
    else:
        expected = 73
    assert faked_chunksize == expected
    assert dtype == np.float64


def test_module_available_version_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """module_available should return False gracefully when metadata.version returns None."""
    monkeypatch.setattr("importlib.metadata.version", lambda name: None)
    # module_available is cached, don't use or leave results with the patched version
    module_available.cache_clear()
    try:
        assert module_available("packaging", minversion="1.0.0") is False
    finally:
        module_available.cache_clear()


def test_module_available_valid() -> None:
    """module_available should return True for an installed module with version check."""
    assert module_available("packaging", minversion="0.0.1") is True


def test_module_available_missing_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    """module_available should return False for a submodule of a missing package."""
    # no finders, so the import system doesn't search any paths, and a package
    # faked as missing with a None entry, like the conftest does
    monkeypatch.setattr(sys, "modules", {"xarray_faked_missing_package": None})
    monkeypatch.setattr(sys, "meta_path", [])
    assert module_available("xarray_no_such_package.client") is False
    assert module_available("xarray_faked_missing_package.client") is False
