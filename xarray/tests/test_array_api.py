from __future__ import annotations

from typing import Any

import pytest

import xarray as xr
from xarray.core import utils
from xarray.core.indexing import (
    ArrayApiIndexingAdapter,
    OuterIndexer,
    VectorizedIndexer,
)
from xarray.testing import assert_equal

np = pytest.importorskip("numpy", minversion="1.22")
xp = pytest.importorskip("array_api_strict")

from array_api_strict._array_object import Array  # isort:skip # type: ignore[no-redef]


@pytest.fixture
def arrays() -> tuple[xr.DataArray, xr.DataArray]:
    np_arr = xr.DataArray(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, np.nan]]),
        dims=("x", "y"),
        coords={"x": [10, 20]},
    )
    xp_arr = xr.DataArray(
        xp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, np.nan]]),
        dims=("x", "y"),
        coords={"x": [10, 20]},
    )
    assert isinstance(xp_arr.data, Array)
    return np_arr, xp_arr


def test_arithmetic(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr + 7
    actual = xp_arr + 7
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_aggregation(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.sum()
    actual = xp_arr.sum()
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_aggregation_skipna(arrays) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.sum(skipna=False)
    actual = xp_arr.sum(skipna=False)
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


# casting nan warns
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_astype(arrays) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.astype(np.int64)
    actual = xp_arr.astype(xp.int64)
    assert actual.dtype == xp.int64
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_broadcast(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    np_arr2 = xr.DataArray(np.array([1.0, 2.0]), dims="x")
    xp_arr2 = xr.DataArray(xp.asarray([1.0, 2.0]), dims="x")

    expected = xr.broadcast(np_arr, np_arr2)
    actual = xr.broadcast(xp_arr, xp_arr2)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert isinstance(a.data, Array)
        a_np = a.copy(data=np.asarray(a.data))
        assert_equal(a_np, e)


def test_broadcast_during_arithmetic(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    np_arr2 = xr.DataArray(np.array([1.0, 2.0]), dims="x")
    xp_arr2 = xr.DataArray(xp.asarray([1.0, 2.0]), dims="x")

    expected = np_arr * np_arr2
    actual = xp_arr * xp_arr2
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)

    expected = np_arr2 * np_arr
    actual = xp_arr2 * xp_arr
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_concat(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = xr.concat((np_arr, np_arr), dim="x")
    actual = xr.concat((xp_arr, xp_arr), dim="x")
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_indexing(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr[:, 0]
    actual = xp_arr[:, 0]
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


@pytest.mark.parametrize(
    "key",
    [
        pytest.param(([0, 2, 2], [1, 3]), id="outer"),
        pytest.param(([0, -1], slice(None)), id="outer-slice"),
        pytest.param((xr.DataArray(1), slice(1, 3)), id="0d-slice"),
        pytest.param(
            (xr.DataArray([0, 1], dims="x"), xr.DataArray([0, 1], dims="y")),
            id="outer-dataarray",
        ),
        pytest.param(([0, 1], xr.DataArray([0, 1], dims="x")), id="vectorized"),
        pytest.param(
            (
                xr.DataArray([[0, 2], [1, -1]], dims=["u", "v"]),
                xr.DataArray([[1, 3], [0, -2]], dims=["u", "v"]),
            ),
            id="vectorized-2d",
        ),
        pytest.param(
            (xr.DataArray([[0, 2], [1, -1]], dims=["u", "v"]), slice(1, 4)),
            id="vectorized-slice",
        ),
        pytest.param(
            (slice(None, None, -1), xr.DataArray([[1, 3], [0, -2]], dims=["u", "v"])),
            id="slice-vectorized",
        ),
    ],
)
def test_outer_and_vectorized_indexing(key: tuple[Any, Any]) -> None:
    np_arr = xr.DataArray(np.arange(12).reshape(3, 4), dims=["x", "y"])
    xp_arr = np_arr.copy(data=xp.reshape(xp.arange(12), (3, 4)))
    expected = np_arr[key]
    actual = xp_arr[key]
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_indexing_keeps_device() -> None:
    device = xp.Device("device1")
    xp_arr = xr.DataArray(xp.arange(3, device=device), dims="x")
    assert xp_arr[[0, 2]].data.device == device


@pytest.mark.parametrize("vectorized", [False, True], ids=["outer", "vectorized"])
def test_adapter_setitem_integer_arrays(vectorized: bool) -> None:
    # array_api_strict doesn't support integer array assignment, numpy does
    rows, cols = np.array([0, 2]), np.array([1, 3])
    actual = np.arange(12).reshape(3, 4)
    expected = actual.copy()
    adapter = ArrayApiIndexingAdapter(actual)
    if vectorized:
        adapter.vindex[VectorizedIndexer((rows, cols))] = -1
        expected[rows, cols] = -1
    else:
        adapter.oindex[OuterIndexer((rows, cols))] = -1
        expected[np.ix_(rows, cols)] = -1
    np.testing.assert_array_equal(actual, expected)


def test_properties(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays

    expected = np_arr.data.nbytes
    assert np_arr.nbytes == expected
    assert xp_arr.nbytes == expected


def test_reorganizing_operation(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.transpose()
    actual = xp_arr.transpose()
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_stack(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.stack(z=("x", "y"))
    actual = xp_arr.stack(z=("x", "y"))
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_unstack(arrays: tuple[xr.DataArray, xr.DataArray]) -> None:
    np_arr, xp_arr = arrays
    expected = np_arr.stack(z=("x", "y")).unstack()
    actual = xp_arr.stack(z=("x", "y")).unstack()
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_where() -> None:
    np_arr = xr.DataArray(np.array([1, 0]), dims="x")
    xp_arr = xr.DataArray(xp.asarray([1, 0]), dims="x")
    expected = xr.where(np_arr, 1, 0)
    actual = xr.where(xp_arr, 1, 0)
    assert isinstance(actual.data, Array)
    actual_np = actual.copy(data=np.asarray(actual.data))
    assert_equal(actual_np, expected)


def test_equivalent_attrs() -> None:
    # array_api_strict arrays are eager duck arrays, so they are compared by value
    # (GH11841)
    values = xp.asarray([1.0, 2.0, np.nan])
    assert utils.equivalent(values, xp.asarray([1.0, 2.0, np.nan]))
    assert not utils.equivalent(values, xp.asarray([1.0, 3.0, np.nan]))

    a = xr.DataArray(np.array([1, 2]), dims="x", attrs={"values": values})
    b = xr.DataArray(
        np.array([3, 4]), dims="x", attrs={"values": xp.asarray([1.0, 2.0, np.nan])}
    )
    actual = xr.concat([a, b], dim="x", combine_attrs="drop_conflicts")
    assert "values" in actual.attrs
