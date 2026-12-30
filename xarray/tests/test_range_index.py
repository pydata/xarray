import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray.indexes import PandasIndex, RangeIndex
from xarray.tests import assert_allclose, assert_equal, assert_identical


def create_dataset_arange(
    start: float, stop: float, step: float, dim: str = "x"
) -> xr.Dataset:
    index = RangeIndex.arange(start, stop, step, dim=dim)
    return xr.Dataset(coords=xr.Coordinates.from_xindex(index))


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((10.0,), {}),
        ((), {"stop": 10.0}),
        (
            (
                2.0,
                10.0,
            ),
            {},
        ),
        ((2.0,), {"stop": 10.0}),
        ((), {"start": 2.0, "stop": 10.0}),
        ((2.0, 10.0, 2.0), {}),
        ((), {"start": 2.0, "stop": 10.0, "step": 2.0}),
    ],
)
def test_range_index_arange(args, kwargs) -> None:
    index = RangeIndex.arange(*args, **kwargs, dim="x")
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.arange(*args, **kwargs)})
    assert_equal(actual, expected, check_default_indexes=False)


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [(0.0, 3.0, -1.0), (3.0, 0.0, 1.0)],
)
def test_range_index_arange_empty(start, stop, step) -> None:
    index = RangeIndex.arange(start, stop, step, dim="x")
    coords = xr.Coordinates.from_xindex(index)

    assert index.size == np.arange(start, stop, step).size == 0
    assert coords.sizes == {"x": 0}
    assert xr.DataArray([], dims="x", coords=coords).sizes == {"x": 0}


def test_range_index_arange_error() -> None:
    with pytest.raises(TypeError, match=r".*requires stop to be specified"):
        RangeIndex.arange(dim="x")


def test_range_index_arange_start_as_stop() -> None:
    # Weird although probably very unlikely case where only `start` is given
    # as keyword argument, which is interpreted as `stop`.
    # This has been fixed in numpy (https://github.com/numpy/numpy/pull/17878)
    # using Python C API. In pure Python it's more tricky as there's no easy way to know
    # whether a value has been passed as positional or keyword argument.
    # Note: `pandas.RangeIndex` constructor still has this weird behavior.
    index = RangeIndex.arange(start=10.0, dim="x")
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.arange(10.0)})
    assert_equal(actual, expected, check_default_indexes=False)


def test_range_index_arange_properties() -> None:
    index = RangeIndex.arange(0.0, 1.0, 0.1, dim="x")
    assert index.start == 0.0
    assert index.stop == 1.0
    assert index.step == 0.1


def test_range_index_arange_step_not_dividing_interval() -> None:
    # GH11325: when ``step`` does not evenly divide ``stop - start`` the
    # requested step must still be honored and the materialized values must
    # match ``numpy.arange`` (previously the step was silently re-derived from
    # ``(stop - start) / size``, e.g. 0.25 instead of the requested 0.3).
    index = RangeIndex.arange(0.0, 1.0, 0.3, dim="x")
    assert index.step == 0.3
    assert index.size == 4
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.arange(0.0, 1.0, 0.3)})
    assert_equal(actual, expected, check_default_indexes=False)


def test_range_index_linspace() -> None:
    index = RangeIndex.linspace(0.0, 1.0, num=10, endpoint=False, dim="x")
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.linspace(0.0, 1.0, num=10, endpoint=False)})
    assert_equal(actual, expected, check_default_indexes=False)
    assert index.start == 0.0
    assert index.stop == 1.0
    assert index.step == 0.1

    index = RangeIndex.linspace(0.0, 1.0, num=11, endpoint=True, dim="x")
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.linspace(0.0, 1.0, num=11, endpoint=True)})
    assert_allclose(actual, expected, check_default_indexes=False)
    assert index.start == 0.0
    assert index.stop == 1.1
    assert index.step == 0.1

    index = RangeIndex.linspace(0.0, 1.0, num=1, dim="x")
    actual = xr.Coordinates.from_xindex(index)
    expected = xr.Coordinates({"x": np.linspace(0.0, 1.0, num=1)})
    assert_equal(actual, expected, check_default_indexes=False)


def test_range_index_linspace_negative_num() -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        RangeIndex.linspace(0.0, 1.0, num=-1, dim="x")


def test_range_index_dtype() -> None:
    index = RangeIndex.arange(0.0, 1.0, 0.1, dim="x", dtype=np.float32)
    coords = xr.Coordinates.from_xindex(index)
    assert coords["x"].dtype == np.dtype(np.float32)


def test_range_index_set_xindex() -> None:
    coords = xr.Coordinates({"x": np.arange(0.0, 1.0, 0.1)}, indexes={})
    ds = xr.Dataset(coords=coords)

    with pytest.raises(
        NotImplementedError, match=r"cannot create.*RangeIndex.*existing coordinate"
    ):
        ds.set_xindex("x", RangeIndex)


def test_range_index_isel() -> None:
    ds = create_dataset_arange(0.0, 1.0, 0.1)

    # slicing
    actual = ds.isel(x=slice(None))
    assert_identical(actual, ds, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(1, None))
    expected = create_dataset_arange(0.1, 1.0, 0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(None, 2))
    expected = create_dataset_arange(0.0, 0.2, 0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(1, 3))
    expected = create_dataset_arange(0.1, 0.3, 0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(None, None, 2))
    expected = create_dataset_arange(0.0, 1.0, 0.2)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(None, None, -1))
    expected = create_dataset_arange(0.9, -0.1, -0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(None, 4, -1))
    expected = create_dataset_arange(0.9, 0.4, -0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(8, 4, -1))
    expected = create_dataset_arange(0.8, 0.4, -0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.isel(x=slice(8, None, -1))
    expected = create_dataset_arange(0.8, -0.1, -0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    # https://github.com/pydata/xarray/issues/10441
    ds2 = create_dataset_arange(0.0, 3.0, 0.1)
    actual = ds2.isel(x=slice(4, None, 3))
    expected = create_dataset_arange(0.4, 3.0, 0.3)
    assert actual.xindexes["x"].equals(expected.xindexes["x"])
    np.testing.assert_allclose(actual["x"].values, np.arange(0.0, 3.0, 0.1)[4::3])

    # scalar
    actual = ds.isel(x=0)
    expected = xr.Dataset(coords={"x": 0.0})
    assert_identical(actual, expected)

    # outer indexing with arbitrary array values
    actual = ds.isel(x=[0, 2])
    expected = xr.Dataset(coords={"x": [0.0, 0.2]})
    assert_identical(actual, expected)
    assert isinstance(actual.xindexes["x"], PandasIndex)

    # fancy indexing with 1-d Variable
    actual = ds.isel(x=xr.Variable("y", [0, 2]))
    expected = xr.Dataset(coords={"x": ("y", [0.0, 0.2])}).set_xindex("x")
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)
    assert isinstance(actual.xindexes["x"], PandasIndex)

    # fancy indexing with n-d Variable
    actual = ds.isel(x=xr.Variable(("u", "v"), [[0, 0], [2, 2]]))
    expected = xr.Dataset(coords={"x": (("u", "v"), [[0.0, 0.0], [0.2, 0.2]])})
    assert_identical(actual, expected)


def test_range_index_isel_negative_positions() -> None:
    ds = create_dataset_arange(0.0, 5.0, 1.0)
    ds["v"] = ("x", np.arange(5) * 10)

    actual = ds.isel(x=[-1, -2])
    expected = xr.Dataset({"v": ("x", [40, 30])}, coords={"x": [4.0, 3.0]})
    assert_identical(actual, expected)
    assert isinstance(actual.xindexes["x"], PandasIndex)


def test_range_index_isel_negative_positions_new_dim() -> None:
    ds = create_dataset_arange(0.0, 5.0, 1.0)
    ds["v"] = ("x", np.arange(5) * 10)

    actual = ds.isel(x=xr.Variable("y", [-1, 0]))
    expected = xr.Dataset(
        {"v": ("y", [40, 0])}, coords={"x": ("y", [4.0, 0.0])}
    ).set_xindex("x")
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(np.array([False, True, False, True, True]), id="numpy"),
        pytest.param(
            xr.DataArray([False, True, False, True, True], dims="x"), id="DataArray"
        ),
    ],
)
def test_range_index_isel_boolean_mask(mask: np.ndarray | xr.DataArray) -> None:
    ds = create_dataset_arange(0.0, 5.0, 1.0)
    ds["v"] = ("x", np.arange(5) * 10)

    actual = ds.isel(x=mask)
    expected = xr.Dataset({"v": ("x", [10, 30, 40])}, coords={"x": [1.0, 3.0, 4.0]})
    assert_identical(actual, expected)


def test_range_index_empty_slice() -> None:
    """Test that empty slices of RangeIndex are printable and preserve step.

    Regression test for https://github.com/pydata/xarray/issues/10547
    """
    # Test with linspace
    n = 30
    step = 1
    da = xr.DataArray(np.zeros(n), dims=["x"])
    da = da.assign_coords(
        xr.Coordinates.from_xindex(RangeIndex.linspace(0, (n - 1) * step, n, dim="x"))
    )

    # This should not raise ZeroDivisionError
    sub = da.isel(x=slice(0))
    assert sub.sizes["x"] == 0

    # Test that it's printable
    repr_str = repr(sub)
    assert "RangeIndex" in repr_str
    assert "step=1" in repr_str

    # Test with different step values
    index = RangeIndex.arange(0, 10, 2.5, dim="y")
    da2 = xr.DataArray(np.zeros(4), dims=["y"])
    da2 = da2.assign_coords(xr.Coordinates.from_xindex(index))
    empty = da2.isel(y=slice(0))

    # Should preserve step
    assert empty.sizes["y"] == 0
    range_index_y = empty._indexes["y"]
    assert isinstance(range_index_y, RangeIndex)
    assert range_index_y.step == 2.5

    # Test that it's printable
    repr_str2 = repr(empty)
    assert "RangeIndex" in repr_str2
    assert "step=2.5" in repr_str2

    # Test negative step
    index3 = RangeIndex.arange(10, 0, -1, dim="z")
    da3 = xr.DataArray(np.zeros(10), dims=["z"])
    da3 = da3.assign_coords(xr.Coordinates.from_xindex(index3))
    empty3 = da3.isel(z=slice(0))

    assert empty3.sizes["z"] == 0
    range_index_z = empty3._indexes["z"]
    assert isinstance(range_index_z, RangeIndex)
    assert range_index_z.step == -1.0

    # Test that it's printable
    repr_str3 = repr(empty3)
    assert "RangeIndex" in repr_str3
    assert "step=-1" in repr_str3


def test_range_index_sel() -> None:
    ds = create_dataset_arange(0.0, 1.0, 0.1)

    # start-stop slice
    actual = ds.sel(x=slice(0.12, 0.28), method="nearest")
    expected = create_dataset_arange(0.1, 0.3, 0.1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    # start-stop-step slice
    actual = ds.sel(x=slice(0.0, 1.0, 0.2), method="nearest")
    expected = ds.isel(x=range(0, 10, 2))
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    # basic indexing
    actual = ds.sel(x=0.52, method="nearest")
    expected = xr.Dataset(coords={"x": 0.5})
    assert_allclose(actual, expected)

    actual = ds.sel(x=0.58, method="nearest")
    expected = xr.Dataset(coords={"x": 0.6})
    assert_allclose(actual, expected)

    # 1-d array indexing
    actual = ds.sel(x=[0.52, 0.58], method="nearest")
    expected = xr.Dataset(coords={"x": [0.5, 0.6]})
    assert_allclose(actual, expected)

    actual = ds.sel(x=xr.Variable("y", [0.52, 0.58]), method="nearest")
    expected = xr.Dataset(coords={"x": ("y", [0.5, 0.6])}).set_xindex("x")
    assert_allclose(actual, expected, check_default_indexes=False)

    actual = ds.sel(x=xr.DataArray([0.52, 0.58], dims="y"), method="nearest")
    expected = xr.Dataset(coords={"x": ("y", [0.5, 0.6])}).set_xindex("x")
    assert_allclose(actual, expected, check_default_indexes=False)

    with pytest.raises(ValueError, match=r"RangeIndex only supports.*method.*nearest"):
        ds.sel(x=0.1)

    with pytest.raises(ValueError, match=r"RangeIndex doesn't support.*tolerance"):
        ds.sel(x=0.1, method="nearest", tolerance=1e-3)


def test_range_index_sel_nearest_out_of_bounds() -> None:
    ds = create_dataset_arange(0.0, 1.0, 0.1)

    # Labels past the coordinate bounds select the nearest edge, like they do
    # with a PandasIndex, instead of raising IndexError.
    actual = ds.sel(x=1.6, method="nearest")
    expected = ds.isel(x=-1)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    # Negative labels must not wrap around to the other end of the coordinate.
    actual = ds.sel(x=-0.4, method="nearest")
    expected = ds.isel(x=0)
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    # Same for array labels.
    actual = ds.sel(x=[-0.4, 0.42, 1.6], method="nearest")
    expected = ds.isel(x=[0, 4, 9])
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)


@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize(
    "descending,label_slice,expected_labels",
    [
        # ascending coordinate (labels 0, 1, ..., 9)
        # entirely below: a negative stop position must not count from the end
        (False, slice(-5, -2), []),
        (False, slice(-3, -1), []),
        # entirely above
        (False, slice(12, 15), []),
        # partially overlapping (the stop label is excluded, like in other
        # RangeIndex slices)
        (False, slice(-5, 3), [0, 1, 2]),
        (False, slice(7, 15), [7, 8, 9]),
        (False, slice(-5, 15), list(range(10))),
        (False, slice(3, np.inf), list(range(3, 10))),
        # descending coordinate (labels 9, 8, ..., 0)
        # entirely above: a negative stop position must not count from the end
        (True, slice(15, 11), []),
        # entirely below
        (True, slice(-2, -5), []),
        # partially overlapping
        (True, slice(12, 7), [9, 8]),
        (True, slice(3, -5), [3, 2, 1, 0]),
        (True, slice(15, -5), list(range(9, -1, -1))),
        (True, slice(3, -np.inf), [3, 2, 1, 0]),
    ],
)
def test_range_index_sel_slice_out_of_bounds(
    as_dataset: bool,
    descending: bool,
    label_slice: slice,
    expected_labels: list[int],
) -> None:
    index = RangeIndex.arange(0, 10, 1, dim="x")
    obj: xr.DataArray | xr.Dataset = xr.DataArray(
        np.arange(10), coords=xr.Coordinates.from_xindex(index), dims="x", name="v"
    )
    if descending:
        obj = obj.isel(x=slice(None, None, -1))
    if as_dataset:
        obj = obj.to_dataset()

    actual = obj.sel(x=label_slice, method="nearest")

    assert actual.sizes["x"] == len(expected_labels)
    assert isinstance(actual.xindexes["x"], RangeIndex)
    np.testing.assert_array_equal(actual["x"].values, expected_labels)
    # data values are equal to the labels
    data = actual["v"] if isinstance(actual, xr.Dataset) else actual
    np.testing.assert_array_equal(data.values, expected_labels)


def test_range_index_to_pandas_index() -> None:
    ds = create_dataset_arange(0.0, 1.0, 0.1)

    actual = ds.indexes["x"]
    expected = pd.Index(np.arange(0.0, 1.0, 0.1))
    assert actual.equals(expected)


def test_range_index_rename() -> None:
    index = RangeIndex.arange(0.0, 1.0, 0.1, dim="x")
    ds = xr.Dataset(coords=xr.Coordinates.from_xindex(index))

    actual = ds.rename_vars(x="y")
    idx = RangeIndex.arange(0.0, 1.0, 0.1, coord_name="y", dim="x")
    expected = xr.Dataset(coords=xr.Coordinates.from_xindex(idx))
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)

    actual = ds.rename_dims(x="y")
    idx = RangeIndex.arange(0.0, 1.0, 0.1, coord_name="x", dim="y")
    expected = xr.Dataset(coords=xr.Coordinates.from_xindex(idx))
    assert_identical(actual, expected, check_default_indexes=False, check_indexes=True)


def test_range_index_repr() -> None:
    index = RangeIndex.arange(0.0, 1.0, 0.1, dim="x")
    actual = repr(index)
    expected = (
        "RangeIndex (start=0, stop=1, step=0.1, size=10, coord_name='x', dim='x')"
    )
    assert actual == expected


def test_range_index_repr_inline() -> None:
    index = RangeIndex.arange(0.0, 1.0, 0.1, dim="x")
    actual = index._repr_inline_(max_width=70)
    expected = "RangeIndex (start=0, stop=1, step=0.1)"
    assert actual == expected


def test_range_index_equals_floating_point_tolerance() -> None:
    ds1 = create_dataset_arange(0.3, 1.0, 0.1)
    ds2 = create_dataset_arange(0.0, 1.0, 0.1).isel(x=slice(3, None))
    index1 = ds1.xindexes["x"]
    index2 = ds2.xindexes["x"]

    assert index1.equals(index2)
    assert index2.equals(index1)
    assert ds1["x"].values[0] != ds2["x"].values[0]
    assert np.allclose(ds1["x"].values, ds2["x"].values)
    xr.align(ds1, ds2, join="exact")


@pytest.mark.parametrize("size", [0, 1, 10])
def test_range_index_equals_sliced_large_offset(size: int) -> None:
    ds = create_dataset_arange(1_000_000_000.1, 1_000_000_100.1, 0.1)
    sliced = ds.isel(x=slice(32, 32 - 3 * size, -3))
    start = 1_000_000_003.3
    fresh = create_dataset_arange(start, start - (size - 0.5) * 0.3, -0.3)

    assert sliced.xindexes["x"].equals(fresh.xindexes["x"])
    assert fresh.xindexes["x"].equals(sliced.xindexes["x"])
    xr.align(sliced, fresh, join="exact")


def test_range_index_equals_large_offset_different_start() -> None:
    start = float(2**52)
    index1 = RangeIndex.arange(start, start + 10, 1.0, dim="x")
    index2 = RangeIndex.arange(start + 1, start + 11, 1.0, dim="x")

    assert not index1.equals(index2)


def test_range_index_equals_different_sizes() -> None:
    """Test that equals() returns False for indexes with different sizes."""
    index1 = RangeIndex.arange(0.0, 0.3, 0.1, dim="x")
    index2 = RangeIndex.arange(0.0, 0.4, 0.1, dim="x")

    assert not index1.equals(index2)
    assert not index2.equals(index1)


def test_range_index_equals_different_start() -> None:
    """Test that equals() returns False for indexes with significantly different start values."""
    index1 = RangeIndex.arange(0.0, 0.3, 0.1, dim="x")
    index2 = RangeIndex.arange(0.1, 0.4, 0.1, dim="x")

    assert not index1.equals(index2)
    assert not index2.equals(index1)


def test_range_index_equals_different_stop() -> None:
    """Test that equals() returns False for indexes with significantly different stop values."""
    index1 = RangeIndex.arange(0.0, 0.3, 0.1, dim="x")
    index2 = RangeIndex.arange(0.0, 0.5, 0.1, dim="x")

    assert not index1.equals(index2)
    assert not index2.equals(index1)


def test_range_index_equals_different_type() -> None:
    """Test that equals() returns False when comparing with a different index type."""
    index1 = RangeIndex.arange(0.0, 0.3, 0.1, dim="x")
    index2 = PandasIndex(pd.Index([0.0, 0.1, 0.2]), dim="x")

    assert not index1.equals(index2)
    # Note: we don't test index2.equals(index1) because PandasIndex.equals()
    # has its own logic


def test_range_index_equals_exact() -> None:
    index1 = RangeIndex.arange(1.0, 1.0000095, 1e-6, dim="x")
    index2 = RangeIndex.arange(1.0, 1.0000095, np.nextafter(1e-6, 1.0), dim="x")
    assert index1.equals(index2)
    assert not index1.equals(index2, exact=True)

    index3 = RangeIndex.arange(1.0, 1.0000095, 1e-6, dim="x")
    assert index1.equals(index3, exact=True)


def test_range_index_equals_linspace_arange() -> None:
    # linspace computes the step from start and stop, which loses precision at
    # large offsets, but the values still only differ by rounding errors
    index1 = RangeIndex.linspace(1000.0, 1001.0, 11, dim="x")
    index2 = RangeIndex.arange(1000.0, 1001.05, 0.1, dim="x")
    assert index1.step != index2.step

    assert index1.equals(index2)
    assert index2.equals(index1)


@pytest.mark.parametrize(
    ("stop1", "step1", "stop2", "step2"),
    [(1.0, 0.1, 1.0, 0.1 * (1 + 9e-6)), (1e-8, 1e-9, 2e-8, 2e-9)],
)
def test_range_index_equals_different_steps(
    stop1: float, step1: float, stop2: float, step2: float
) -> None:
    index1 = RangeIndex.arange(0.0, stop1, step1, dim="x")
    index2 = RangeIndex.arange(0.0, stop2, step2, dim="x")

    assert not index1.equals(index2)
    assert not index2.equals(index1)


def test_range_index_align_different_steps() -> None:
    ds1 = create_dataset_arange(0.0, 1.0, 0.1)
    ds2 = create_dataset_arange(0.0, 1.0, 0.100001)

    with pytest.raises(
        xr.AlignmentError, match="cannot align objects with join='exact'"
    ):
        xr.align(ds1, ds2, join="exact")
    with pytest.raises(NotImplementedError, match="doesn't support alignment"):
        xr.align(ds1, ds2, join="inner")
