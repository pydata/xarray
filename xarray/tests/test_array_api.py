from __future__ import annotations

import pytest

import xarray as xr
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


def test_outer_and_vectorized_indexing() -> None:
    np_da = xr.DataArray(
        np.arange(12).reshape(3, 4),
        dims=["x", "y"],
        coords={"x": [0, 1, 2], "y": ["a", "b", "c", "d"]},
    )
    xp_da = xr.DataArray(
        xp.reshape(xp.arange(12), (3, 4)),
        dims=["x", "y"],
        coords={"x": [0, 1, 2], "y": ["a", "b", "c", "d"]},
    )

    ind_x = xr.DataArray([0, 1], dims=["x"])
    ind_y = xr.DataArray([0, 1], dims=["y"])
    ind_z0 = xr.DataArray([[0, 2], [1, -1]], dims=["u", "v"])
    ind_z1 = xr.DataArray([[1, 3], [0, -2]], dims=["u", "v"])

    cases = [
        ([0, 2, 2], [1, 3]),
        ([0, -1], slice(None)),
        (xr.DataArray(1), slice(1, 3)),
        (ind_x, ind_y),
        ([0, 1], ind_x),
        (ind_z0, ind_z1),
        (ind_z0, slice(1, 4)),
        (slice(None, None, -1), ind_z1),
    ]
    for idx0, idx1 in cases:
        expected = np_da[idx0, idx1]
        actual = xp_da[idx0, idx1]
        assert isinstance(actual.data, Array)
        assert_equal(actual.copy(data=np.asarray(actual.data)), expected)

    # Non-default device support
    dev = xp.Device("device1")
    xp_dev = xp_da.copy(data=xp.asarray(np.arange(12).reshape(3, 4), device=dev))
    actual_dev = xp_dev[[0, 1], ind_x]
    assert actual_dev.data.device == dev

    # Basic slice assignment with numpy array / scalar values
    xp_mut = xp_da.copy(data=xp.asarray(xp_da.data, copy=True))
    np_mut = np_da.copy(deep=True)
    xp_mut[0, 1:3] = np.array([99, 100])
    np_mut[0, 1:3] = np.array([99, 100])
    assert_equal(xp_mut.copy(data=np.asarray(xp_mut.data)), np_mut)

    # Array API < 2024.12 raises clear TypeError on vectorized indexing
    if hasattr(xp, "ArrayAPIStrictFlags"):
        with xp.ArrayAPIStrictFlags(api_version="2023.12"):
            with pytest.raises(TypeError, match=r"2024\.12"):
                _ = xp_da[[0, 1], ind_x]

    # Fancy __setitem__ raises clear TypeError on strict array API
    with pytest.raises(TypeError, match="Vectorized indexing assignment"):
        xp_mut[[0, 1], ind_x] = 0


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
