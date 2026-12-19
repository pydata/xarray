from __future__ import annotations

import operator
import pickle
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest

import xarray as xr
import xarray.ufuncs as xu
from xarray.tests import (
    assert_allclose,
    assert_array_equal,
    mock,
    requires_dask,
)
from xarray.tests import assert_identical as assert_identical_


def assert_identical(a, b):
    assert type(a) is type(b) or float(a) == float(b)
    if isinstance(a, xr.DataArray | xr.Dataset | xr.Variable):
        assert_identical_(a, b)
    else:
        assert_array_equal(a, b)


@pytest.mark.parametrize(
    "a",
    [
        xr.Variable(["x"], [0, 0]),
        xr.DataArray([0, 0], dims="x"),
        xr.Dataset({"y": ("x", [0, 0])}),
    ],
)
def test_unary(a):
    assert_allclose(a + 1, np.cos(a))


def test_binary():
    args: list[int | float | npt.NDArray | xr.Variable | xr.DataArray | xr.Dataset] = [
        0,
        np.zeros(2),
        xr.Variable(["x"], [0, 0]),
        xr.DataArray([0, 0], dims="x"),
        xr.Dataset({"y": ("x", [0, 0])}),
    ]
    for n, t1 in enumerate(args):
        for t2 in args[n:]:
            assert_identical(t2 + 1, np.maximum(t1, t2 + 1))
            assert_identical(t2 + 1, np.maximum(t2, t1 + 1))
            assert_identical(t2 + 1, np.maximum(t1 + 1, t2))
            assert_identical(t2 + 1, np.maximum(t2 + 1, t1))


def test_binary_out():
    args: list[int | float | npt.NDArray | xr.Variable | xr.DataArray | xr.Dataset] = [
        1,
        np.ones(2),
        xr.Variable(["x"], [1, 1]),
        xr.DataArray([1, 1], dims="x"),
        xr.Dataset({"y": ("x", [1, 1])}),
    ]
    for arg in args:
        actual_mantissa, actual_exponent = np.frexp(arg)
        assert_identical(actual_mantissa, 0.5 * arg)
        assert_identical(actual_exponent, arg)


def test_binary_coord_attrs():
    t = xr.Variable("t", np.arange(2, 4), attrs={"units": "s"})
    x = xr.DataArray(t.values**2, coords={"t": t}, attrs={"units": "s^2"})
    y = xr.DataArray(t.values**3, coords={"t": t}, attrs={"units": "s^3"})
    z1 = xr.apply_ufunc(np.add, x, y, keep_attrs=True)
    assert z1.coords["t"].attrs == {"units": "s"}
    z2 = xr.apply_ufunc(np.add, x, y, keep_attrs=False)
    assert z2.coords["t"].attrs == {}
    # Check also that input array's coordinate attributes weren't affected
    assert t.attrs == {"units": "s"}
    assert x.coords["t"].attrs == {"units": "s"}


def test_groupby():
    ds = xr.Dataset({"a": ("x", [0, 0, 0])}, {"c": ("x", [0, 0, 1])})
    ds_grouped = ds.groupby("c")
    group_mean = ds_grouped.mean("x")
    arr_grouped = ds["a"].groupby("c")

    assert_identical(ds, np.maximum(ds_grouped, group_mean))  # type: ignore[call-overload]
    assert_identical(ds, np.maximum(group_mean, ds_grouped))  # type: ignore[call-overload]

    assert_identical(ds, np.maximum(arr_grouped, group_mean))  # type: ignore[call-overload]
    assert_identical(ds, np.maximum(group_mean, arr_grouped))  # type: ignore[call-overload]

    assert_identical(ds, np.maximum(ds_grouped, group_mean["a"]))  # type: ignore[call-overload]
    assert_identical(ds, np.maximum(group_mean["a"], ds_grouped))  # type: ignore[call-overload]

    assert_identical(ds.a, np.maximum(arr_grouped, group_mean.a))  # type: ignore[call-overload]
    assert_identical(ds.a, np.maximum(group_mean.a, arr_grouped))  # type: ignore[call-overload]

    with pytest.raises(ValueError, match=r"mismatched lengths for dimension"):
        np.maximum(ds.a.variable, ds_grouped)  # type: ignore[call-overload]


def test_alignment():
    ds1 = xr.Dataset({"a": ("x", [1, 2])}, {"x": [0, 1]})
    ds2 = xr.Dataset({"a": ("x", [2, 3]), "b": 4}, {"x": [1, 2]})

    actual = np.add(ds1, ds2)
    expected = xr.Dataset({"a": ("x", [4])}, {"x": [1]})
    assert_identical_(actual, expected)

    with xr.set_options(arithmetic_join="outer"):
        actual = np.add(ds1, ds2)
        expected = xr.Dataset(
            {"a": ("x", [np.nan, 4, np.nan]), "b": np.nan}, coords={"x": [0, 1, 2]}
        )
        assert_identical_(actual, expected)


def test_kwargs():
    x = xr.DataArray(0)
    result = np.add(x, 1, dtype=np.float64)
    assert result.dtype == np.float64


def test_xarray_defers_to_unrecognized_type():
    class Other:
        def __array_ufunc__(self, *args, **kwargs):
            return "other"

    xarray_obj = xr.DataArray([1, 2, 3])
    other = Other()
    assert np.maximum(xarray_obj, other) == "other"  # type: ignore[call-overload]
    assert np.sin(xarray_obj, out=other) == "other"  # type: ignore[call-overload]


@requires_dask
def test_xarray_handles_dask():
    import dask.array as da

    x = xr.DataArray(np.ones((2, 2)), dims=["x", "y"])
    y = da.ones((2, 2), chunks=(2, 2))
    result = np.add(x, y)
    assert result.chunks == ((2,), (2,))
    assert isinstance(result, xr.DataArray)


@requires_dask
def test_dask_defers_to_xarray():
    import dask.array as da

    x = xr.DataArray(np.ones((2, 2)), dims=["x", "y"])
    y = da.ones((2, 2), chunks=(2, 2))
    result = np.add(y, x)
    assert result.chunks == ((2,), (2,))
    assert isinstance(result, xr.DataArray)


def test_gufunc_methods():
    xarray_obj = xr.DataArray([1, 2, 3])
    with pytest.raises(NotImplementedError, match=r"reduce method"):
        np.add.reduce(xarray_obj, 1)


def test_out():
    xarray_obj = xr.DataArray([1, 2, 3])

    # xarray out arguments should raise
    with pytest.raises(NotImplementedError, match=r"`out` argument"):
        np.add(xarray_obj, 1, out=xarray_obj)  # type: ignore[call-overload]

    # but non-xarray should be OK
    other = np.zeros((3,))
    np.add(other, xarray_obj, out=other)
    assert_identical(other, np.array([1, 2, 3]))


def test_gufuncs():
    xarray_obj = xr.DataArray([1, 2, 3])
    fake_gufunc = mock.Mock(signature="(n)->()", autospec=np.sin)
    with pytest.raises(NotImplementedError, match=r"generalized ufuncs"):
        xarray_obj.__array_ufunc__(fake_gufunc, "__call__", xarray_obj)


class DuckArray(np.ndarray):
    # Minimal subclassed duck array with its own self-contained namespace,
    # which implements a few ufuncs
    def __new__(cls, array):
        obj = np.asarray(array).view(cls)
        return obj

    def __array_namespace__(self, *, api_version=None):
        return DuckArray

    @staticmethod
    def sin(x):
        return np.sin(x)

    @staticmethod
    def add(x, y):
        return x + y


class DuckArray2(DuckArray):
    def __array_namespace__(self, *, api_version=None):
        return DuckArray2


class TestXarrayUfuncs:
    @pytest.fixture(autouse=True)
    def setUp(self):
        self.x = xr.DataArray([1, 2, 3])
        self.xd = xr.DataArray(DuckArray([1, 2, 3]))
        self.xd2 = xr.DataArray(DuckArray2([1, 2, 3]))
        self.xt = xr.DataArray(np.datetime64("2021-01-01", "ns"))

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.parametrize("name", xu.__all__)
    def test_ufuncs(self, name, request):
        xu_func = getattr(xu, name)
        np_func = getattr(np, name, None)

        if name == "isnat":
            args = (self.xt,)
        elif hasattr(np_func, "nin") and np_func.nin == 2:  # type: ignore[union-attr]
            args = (self.x, self.x)  # type: ignore[assignment]
        else:
            args = (self.x,)

        expected = np_func(*args)  # type: ignore[misc]
        actual = xu_func(*args)

        if name in ["angle", "iscomplex"]:
            np.testing.assert_equal(expected, actual.values)
        else:
            assert_identical(actual, expected)

    def test_ufunc_pickle(self):
        a = 1.0
        cos_pickled = pickle.loads(pickle.dumps(xu.cos))
        assert_identical(cos_pickled(a), xu.cos(a))

    def test_ufunc_datatree(self):
        tree = xr.DataTree.from_dict(
            {
                "/": xr.Dataset({"x": ("n", [0.0, np.pi])}),
                "/child": xr.Dataset({"x": ("n", [2 * np.pi, 3 * np.pi])}),
            }
        )
        expected = xr.DataTree.from_dict(
            {
                "/": xr.Dataset({"x": ("n", np.cos([0.0, np.pi]))}),
                "/child": xr.Dataset({"x": ("n", np.cos([2 * np.pi, 3 * np.pi]))}),
            }
        )

        actual = xu.cos(tree)

        assert expected.identical(actual)

    def test_ufunc_scalar(self):
        actual = xu.sin(1)
        assert isinstance(actual, float)

    def test_ufunc_duck_array_dataarray(self):
        actual = xu.sin(self.xd)
        assert isinstance(actual.data, DuckArray)

    def test_ufunc_duck_array_variable(self):
        actual = xu.sin(self.xd.variable)
        assert isinstance(actual.data, DuckArray)

    def test_ufunc_duck_array_dataset(self):
        ds = xr.Dataset({"a": self.xd})
        actual = xu.sin(ds)
        assert isinstance(actual.a.data, DuckArray)

    @requires_dask
    def test_ufunc_duck_dask(self):
        import dask.array as da

        x = xr.DataArray(da.from_array(DuckArray(np.array([1, 2, 3]))))
        actual = xu.sin(x)
        assert isinstance(actual.data._meta, DuckArray)

    @requires_dask
    @pytest.mark.xfail(reason="dask ufuncs currently dispatch to numpy")
    def test_ufunc_duck_dask_no_array_ufunc(self):
        import dask.array as da

        # dask ufuncs currently only preserve duck arrays that implement __array_ufunc__
        with patch.object(DuckArray, "__array_ufunc__", new=None, create=True):
            x = xr.DataArray(da.from_array(DuckArray(np.array([1, 2, 3]))))
            actual = xu.sin(x)
            assert isinstance(actual.data._meta, DuckArray)

    def test_ufunc_mixed_arrays_compatible(self):
        actual = xu.add(self.xd, self.x)
        assert isinstance(actual.data, DuckArray)

    def test_ufunc_mixed_arrays_incompatible(self):
        with pytest.raises(ValueError, match=r"Mixed array types"):
            xu.add(self.xd, self.xd2)


class ArrayAPIDuckArray:
    """Minimal duck array without ``__array_ufunc__`` (modeled after ``jax.Array``)."""

    __array_priority__ = 100

    def __init__(self, data: Any) -> None:
        self._data = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._data.dtype

    @property
    def size(self) -> int:
        return self._data.size

    def __array_namespace__(self, *, api_version: str | None = None) -> Any:
        return np

    def __array__(
        self, dtype: npt.DTypeLike | None = None, /, *, copy: bool | None = None
    ) -> np.ndarray[Any, Any]:
        return np.asarray(self._data, dtype=dtype)

    def _binary(
        self, other: Any, op: Callable[[Any, Any], Any], *, reflected: bool = False
    ) -> Any:
        other_data = other._data if isinstance(other, ArrayAPIDuckArray) else other
        lhs, rhs = (other_data, self._data) if reflected else (self._data, other_data)
        result = op(lhs, rhs)
        if isinstance(result, tuple):
            return tuple(type(self)(r) for r in result)
        return type(self)(result)

    def __lt__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.lt)

    def __le__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.le)

    def __eq__(self, other: object) -> ArrayAPIDuckArray:  # type: ignore[override]
        return self._binary(other, operator.eq)

    def __ne__(self, other: object) -> ArrayAPIDuckArray:  # type: ignore[override]
        return self._binary(other, operator.ne)

    def __gt__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.gt)

    def __ge__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.ge)

    def __add__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.add)

    def __radd__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.add, reflected=True)

    def __sub__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.sub)

    def __rsub__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.sub, reflected=True)

    def __mul__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.mul)

    def __rmul__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.mul, reflected=True)

    def __truediv__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.truediv, reflected=True)

    def __floordiv__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.floordiv)

    def __rfloordiv__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.floordiv, reflected=True)

    def __mod__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.mod)

    def __rmod__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.mod, reflected=True)

    def __divmod__(self, other: Any) -> tuple[ArrayAPIDuckArray, ArrayAPIDuckArray]:
        return self._binary(other, divmod)

    def __rdivmod__(self, other: Any) -> tuple[ArrayAPIDuckArray, ArrayAPIDuckArray]:
        return self._binary(other, divmod, reflected=True)

    def __pow__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.pow)

    def __rpow__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.pow, reflected=True)

    def __lshift__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.lshift)

    def __rlshift__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.lshift, reflected=True)

    def __rshift__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.rshift)

    def __rrshift__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.rshift, reflected=True)

    def __and__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.and_)

    def __rand__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.and_, reflected=True)

    def __xor__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.xor)

    def __rxor__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.xor, reflected=True)

    def __or__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.or_)

    def __ror__(self, other: Any) -> ArrayAPIDuckArray:
        return self._binary(other, operator.or_, reflected=True)

    def __neg__(self) -> ArrayAPIDuckArray:
        return type(self)(-self._data)

    def __pos__(self) -> ArrayAPIDuckArray:
        return type(self)(+self._data)

    def __abs__(self) -> ArrayAPIDuckArray:
        return type(self)(abs(self._data))

    def __invert__(self) -> ArrayAPIDuckArray:
        return type(self)(~self._data)


class NoUfuncDuckArray(ArrayAPIDuckArray):
    """Duck array that explicitly opts out of ``__array_ufunc__``."""

    __array_ufunc__ = None


class TestArrayUfuncOperatorDispatch:
    """Tests for GH9952: preserving duck-array precedence in ``__array_ufunc__``."""

    @pytest.mark.parametrize("duck_cls", [ArrayAPIDuckArray, NoUfuncDuckArray])
    @pytest.mark.parametrize(
        "op",
        [
            operator.add,
            operator.sub,
            operator.mul,
            operator.truediv,
            operator.floordiv,
            operator.mod,
            operator.pow,
            operator.lt,
            operator.le,
            operator.eq,
            operator.ne,
            operator.gt,
            operator.ge,
        ],
    )
    def test_numpy_lhs_binary_float_preserves_duck_array(
        self, duck_cls: type[ArrayAPIDuckArray], op: Callable[[Any, Any], Any]
    ) -> None:
        raw = np.array([2.0, 4.0])
        lhs = np.array(3.0)
        da = xr.DataArray(duck_cls(raw), dims="x")

        actual = op(lhs, da)
        assert isinstance(actual.data, duck_cls)
        assert_array_equal(np.asarray(actual.data), op(lhs, raw))

        actual_rhs = op(da, lhs)
        assert isinstance(actual_rhs.data, duck_cls)
        assert_array_equal(np.asarray(actual_rhs.data), op(raw, lhs))

    @pytest.mark.parametrize("duck_cls", [ArrayAPIDuckArray, NoUfuncDuckArray])
    @pytest.mark.parametrize(
        "op",
        [
            operator.lshift,
            operator.rshift,
            operator.and_,
            operator.xor,
            operator.or_,
        ],
    )
    def test_numpy_lhs_bitwise_preserves_duck_array(
        self, duck_cls: type[ArrayAPIDuckArray], op: Callable[[Any, Any], Any]
    ) -> None:
        raw = np.array([1, 2])
        lhs = np.array(6)
        da = xr.DataArray(duck_cls(raw), dims="x")

        actual = op(lhs, da)
        assert isinstance(actual.data, duck_cls)
        assert_array_equal(np.asarray(actual.data), op(lhs, raw))

    @pytest.mark.parametrize("duck_cls", [ArrayAPIDuckArray, NoUfuncDuckArray])
    def test_divmod_preserves_duck_array(
        self, duck_cls: type[ArrayAPIDuckArray]
    ) -> None:
        raw = np.array([2.0, 4.0])
        lhs = np.array(7.0)
        da = xr.DataArray(duck_cls(raw), dims="x")

        quot, rem = np.divmod(lhs, da)
        exp_quot, exp_rem = divmod(lhs, raw)
        assert isinstance(quot.data, duck_cls)
        assert isinstance(rem.data, duck_cls)
        assert_array_equal(np.asarray(quot.data), exp_quot)
        assert_array_equal(np.asarray(rem.data), exp_rem)

    @pytest.mark.parametrize("duck_cls", [ArrayAPIDuckArray, NoUfuncDuckArray])
    @pytest.mark.parametrize(
        ("ufunc", "op", "raw"),
        [
            (np.negative, operator.neg, np.array([-2.0, 3.0])),
            (np.positive, operator.pos, np.array([-2.0, 3.0])),
            (np.absolute, operator.abs, np.array([-2.0, 3.0])),
            (np.invert, operator.invert, np.array([1, 2])),
        ],
    )
    def test_unary_ufuncs_preserve_duck_array(
        self,
        duck_cls: type[ArrayAPIDuckArray],
        ufunc: np.ufunc,
        op: Callable[[Any], Any],
        raw: np.ndarray[Any, Any],
    ) -> None:
        da = xr.DataArray(duck_cls(raw), dims="x")
        actual = ufunc(da)
        assert isinstance(actual.data, duck_cls)
        assert_array_equal(np.asarray(actual.data), op(raw))

    @pytest.mark.parametrize("lhs", [np.array(2.0), np.float64(2.0)])
    def test_numpy_lhs_variable_dataarray_dataset(
        self, lhs: np.ndarray[Any, Any] | np.float64
    ) -> None:
        raw = np.array([1.0, 3.0])
        var = xr.Variable("x", ArrayAPIDuckArray(raw))
        da = xr.DataArray(ArrayAPIDuckArray(raw), dims="x")
        ds = xr.Dataset({"a": da})

        res_var = lhs * var
        res_da = lhs * da
        res_ds = lhs * ds

        assert isinstance(res_var.data, ArrayAPIDuckArray)
        assert isinstance(res_da.data, ArrayAPIDuckArray)
        assert isinstance(res_ds["a"].data, ArrayAPIDuckArray)
        assert_array_equal(np.asarray(res_var.data), lhs * raw)
        assert_array_equal(np.asarray(res_da.data), lhs * raw)
        assert_array_equal(np.asarray(res_ds["a"].data), lhs * raw)

    def test_ufunc_kwargs_still_forwarded(self) -> None:
        raw = np.array([1.0, 2.0])
        da = xr.DataArray(ArrayAPIDuckArray(raw), dims="x")
        result = np.add(da, 1, dtype=np.float32)
        assert isinstance(result, xr.DataArray)
        assert result.dtype == np.float32
        assert_array_equal(result.values, np.array([2.0, 3.0], dtype=np.float32))

    @requires_dask
    def test_dask_invert_float_via_ufunc_raises_type_error(self) -> None:
        import dask.array as da

        arr = xr.DataArray(da.ones((4,), chunks=2), dims="x")
        with pytest.raises(TypeError, match=r"unsupported operand type for invert"):
            np.invert(arr)
