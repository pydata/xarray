from __future__ import annotations

import warnings
from collections.abc import Iterable
from types import EllipsisType
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray import DataArray, Dataset
from xarray.tests import (
    assert_allclose,
    assert_equal,
    assert_identical,
    raise_if_dask_computes,
    requires_cftime,
    requires_dask,
)


@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_non_DataArray_weights(as_dataset: bool) -> None:
    data: DataArray | Dataset = DataArray([1, 2])
    if as_dataset:
        data = data.to_dataset(name="data")

    with pytest.raises(ValueError, match=r"`weights` must be a DataArray"):
        data.weighted([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("values", "retained"),
    (
        pytest.param([1.0, 3.0], True, id="float"),
        pytest.param(pd.array([1, 3], dtype="Int64"), True, id="nullable-int"),
        pytest.param(np.array([1, 3], dtype="timedelta64[ns]"), True, id="timedelta"),
        pytest.param(pd.date_range("2000", periods=2), False, id="datetime"),
        pytest.param(["a", "b"], False, id="string"),
        pytest.param(pd.Categorical(["a", "b"]), False, id="categorical"),
    ),
)
def test_dataset_weighted_dtype_filter(values: Any, retained: bool) -> None:
    ds = Dataset({"numeric": ("x", [1.0, 3.0]), "candidate": ("x", values)})
    weights = DataArray([1.0, 2.0], dims="x")
    weighted = ds.weighted(weights)

    assert_identical(
        weighted.sum_of_weights(), Dataset({"numeric": 3.0, "candidate": 3.0})
    )

    # Quantile also accepts timedeltas, unlike some of the other reductions.
    expected = {"numeric", "candidate"} if retained else {"numeric"}
    assert set(weighted.quantile(0.5).data_vars) == expected


@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_nullable_data_and_weights(as_dataset: bool) -> None:
    data: DataArray | Dataset = DataArray(
        pd.array([100, 200], dtype="Int64"), dims="x", name="values"
    )
    weights = DataArray(pd.array([True, True], dtype="boolean"), dims="x")
    if as_dataset:
        data = data.to_dataset()

    expected_sum: DataArray | Dataset = DataArray(300, name="values")
    expected_mean: DataArray | Dataset = DataArray(150, name="values")
    if as_dataset:
        expected_sum = expected_sum.to_dataset()
        expected_mean = expected_mean.to_dataset()

    assert_equal(data.weighted(weights).sum(), expected_sum)
    assert_equal(data.weighted(weights).mean(), expected_mean)


@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("weights", ([np.nan, 2], [np.nan, np.nan]))
def test_weighted_weights_nan_raises(as_dataset: bool, weights: list[float]) -> None:
    data: DataArray | Dataset = DataArray([1, 2])
    if as_dataset:
        data = data.to_dataset(name="data")

    with pytest.raises(ValueError, match=r"`weights` cannot contain missing values."):
        data.weighted(DataArray(weights))


@requires_dask
@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("weights", ([np.nan, 2], [np.nan, np.nan]))
def test_weighted_weights_nan_raises_dask(as_dataset, weights):
    data: DataArray | Dataset = DataArray([1, 2]).chunk({"dim_0": -1})
    if as_dataset:
        data = data.to_dataset(name="data")

    weights = DataArray(weights).chunk({"dim_0": -1})

    with raise_if_dask_computes():
        weighted = data.weighted(weights)

    with pytest.raises(ValueError, match=r"`weights` cannot contain missing values."):
        weighted.sum().load()


@requires_cftime
@requires_dask
@pytest.mark.parametrize("time_chunks", (1, 5))
@pytest.mark.parametrize("resample_spec", ("1YS", "5YS", "10YS"))
def test_weighted_lazy_resample(time_chunks, resample_spec):
    # https://github.com/pydata/xarray/issues/4625

    # simple customized weighted mean function
    def mean_func(ds):
        return ds.weighted(ds.weights).mean("time")

    # example dataset
    t = xr.date_range(start="2000", periods=20, freq="1YS", use_cftime=True)
    weights = xr.DataArray(np.random.rand(len(t)), dims=["time"], coords={"time": t})
    data = xr.DataArray(
        np.random.rand(len(t)), dims=["time"], coords={"time": t, "weights": weights}
    )
    ds = xr.Dataset({"data": data}).chunk({"time": time_chunks})

    with raise_if_dask_computes():
        ds.resample(time=resample_spec).map(mean_func)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 3), ([2, 0], 2), ([0, 0], np.nan), ([-1, 1], np.nan)),
)
def test_weighted_sum_of_weights_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 2), ([2, 0], np.nan), ([0, 0], np.nan), ([-1, 1], 1)),
)
def test_weighted_sum_of_weights_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(expected)

    assert_equal(expected, result)


def test_weighted_sum_of_weights_bool():
    # https://github.com/pydata/xarray/issues/4074

    da = DataArray([1, 2])
    weights = DataArray([True, True])
    result = da.weighted(weights).sum_of_weights()

    expected = DataArray(2)

    assert_equal(expected, result)


@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan], [np.nan, np.nan]))
@pytest.mark.parametrize("factor", [0, 1, 3.14])
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_sum_equal_weights(da, factor, skipna):
    # if all weights are 'f'; weighted sum is f times the ordinary sum

    da = DataArray(da)
    weights = xr.full_like(da, factor)

    expected = da.sum(skipna=skipna) * factor
    result = da.weighted(weights).sum(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([1, 2], 5), ([0, 2], 4), ([0, 0], 0))
)
def test_weighted_sum_no_nan(weights, expected):
    da = DataArray([1, 2])

    weights = DataArray(weights)
    result = da.weighted(weights).sum()
    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([1, 2], 4), ([0, 2], 4), ([1, 0], 0), ([0, 0], 0))
)
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_sum_nan(weights, expected, skipna):
    da = DataArray([np.nan, 2])

    weights = DataArray(weights)
    result = da.weighted(weights).sum(skipna=skipna)

    if skipna:
        expected = DataArray(expected)
    else:
        expected = DataArray(np.nan)

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan], [np.nan, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_mean_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as mean

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.mean(skipna=skipna)
    result = da.weighted(weights).mean(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 1.6), ([1, 0], 1.0), ([0, 0], np.nan))
)
def test_weighted_mean_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).mean()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (
        (
            [0.25, 0.05, 0.15, 0.25, 0.15, 0.1, 0.05],
            [1.554595, 2.463784, 3.000000, 3.518378],
        ),
        (
            [0.05, 0.05, 0.1, 0.15, 0.15, 0.25, 0.25],
            [2.840000, 3.632973, 4.076216, 4.523243],
        ),
    ),
)
def test_weighted_quantile_no_nan(weights, expected):
    # Expected values were calculated by running the reference implementation
    # proposed in https://aakinshin.net/posts/weighted-quantiles/

    da = DataArray([1, 1.9, 2.2, 3, 3.7, 4.1, 5])
    q = [0.2, 0.4, 0.6, 0.8]
    weights = DataArray(weights)

    expected = DataArray(expected, coords={"quantile": q})
    result = da.weighted(weights).quantile(q)

    assert_allclose(expected, result)


def test_weighted_quantile_zero_weights():
    da = DataArray([0, 1, 2, 3])
    weights = DataArray([1, 0, 1, 0])
    q = 0.75

    result = da.weighted(weights).quantile(q)
    expected = DataArray([0, 2]).quantile(0.75)

    assert_allclose(expected, result)


@pytest.mark.parametrize("q", (0.5, [0.5], [0.25, 0.75]))
def test_weighted_quantile_preserves_singleton_dims(q: float | list[float]) -> None:
    da = DataArray(
        [[1.0, 3.0, 5.0]], dims=("station", "time"), coords={"station": ["A"]}
    )
    weights = DataArray([1.0, 1.0, 1.0], dims="time")
    actual = da.weighted(weights).quantile(q, dim="time")
    assert_allclose(actual, da.quantile(q, dim="time"))


def test_weighted_quantile_simple():
    # Check that weighted quantiles return the same value as numpy quantiles
    da = DataArray([0, 1, 2, 3])
    w = DataArray([1, 0, 1, 0])

    w_eps = DataArray([1, 0.0001, 1, 0.0001])
    q = 0.75

    expected = DataArray(np.quantile([0, 2], q), coords={"quantile": q})  # 1.5

    assert_equal(expected, da.weighted(w).quantile(q))
    assert_allclose(expected, da.weighted(w_eps).quantile(q), rtol=0.001)


@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_quantile_nan(skipna):
    # Check skipna behavior
    da = DataArray([0, 1, 2, 3, np.nan])
    w = DataArray([1, 0, 1, 0, 1])
    q = [0.5, 0.75]

    result = da.weighted(w).quantile(q, skipna=skipna)

    if skipna:
        expected = DataArray(np.quantile([0, 2], q), coords={"quantile": q})
    else:
        expected = DataArray(np.full(len(q), np.nan), coords={"quantile": q})

    assert_allclose(expected, result)


@pytest.mark.parametrize(
    "da",
    (
        pytest.param([1, 1.9, 2.2, 3, 3.7, 4.1, 5], id="nonan"),
        pytest.param([1, 1.9, 2.2, 3, 3.7, 4.1, np.nan], id="singlenan"),
        pytest.param(
            [np.nan, np.nan, np.nan],
            id="allnan",
            marks=pytest.mark.filterwarnings(
                "ignore:All-NaN slice encountered:RuntimeWarning"
            ),
        ),
    ),
)
@pytest.mark.parametrize("q", (0.5, (0.2, 0.8)))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 3.14])
def test_weighted_quantile_equal_weights(
    da: list[float], q: float | tuple[float, ...], skipna: bool, factor: float
) -> None:
    # if all weights are equal (!= 0), should yield the same result as quantile

    data = DataArray(da)
    weights = xr.full_like(data, factor)

    expected = data.quantile(q, skipna=skipna)
    result = data.weighted(weights).quantile(q, skipna=skipna)

    assert_allclose(expected, result)


@pytest.mark.skip(reason="`method` argument is not currently exposed")
@pytest.mark.parametrize(
    "da",
    (
        [1, 1.9, 2.2, 3, 3.7, 4.1, 5],
        [1, 1.9, 2.2, 3, 3.7, 4.1, np.nan],
        [np.nan, np.nan, np.nan],
    ),
)
@pytest.mark.parametrize("q", (0.5, (0.2, 0.8)))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize(
    "method",
    [
        "linear",
        "interpolated_inverted_cdf",
        "hazen",
        "weibull",
        "median_unbiased",
        "normal_unbiased2",
    ],
)
def test_weighted_quantile_equal_weights_all_methods(da, q, skipna, factor, method):
    # If all weights are equal (!= 0), should yield the same result as numpy quantile

    da = DataArray(da)
    weights = xr.full_like(da, 3.14)

    expected = da.quantile(q, skipna=skipna, method=method)
    result = da.weighted(weights).quantile(q, skipna=skipna, method=method)

    assert_allclose(expected, result)


def test_weighted_quantile_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    q = 0.5

    expected = DataArray([1], coords={"quantile": [q]}).squeeze()
    result = da.weighted(weights).quantile(q)

    assert_equal(expected, result)


@pytest.mark.parametrize("q", (-1, 1.1, (0.5, 1.1), ((0.2, 0.4), (0.6, 0.8))))
def test_weighted_quantile_with_invalid_q(q):
    da = DataArray([1, 1.9, 2.2, 3, 3.7, 4.1, 5])
    q = np.asarray(q)
    weights = xr.ones_like(da)

    if q.ndim <= 1:
        with pytest.raises(ValueError, match="q values must be between 0 and 1"):
            da.weighted(weights).quantile(q)
    else:
        with pytest.raises(ValueError, match="q must be a scalar or 1d"):
            da.weighted(weights).quantile(q)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 2.0), ([1, 0], np.nan), ([0, 0], np.nan))
)
@pytest.mark.parametrize("skipna", (True, False))
def test_weighted_mean_nan(weights, expected, skipna):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)

    if skipna:
        expected = DataArray(expected)
    else:
        expected = DataArray(np.nan)

    result = da.weighted(weights).mean(skipna=skipna)

    assert_equal(expected, result)


def test_weighted_mean_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(1)

    result = da.weighted(weights).mean()

    assert_equal(expected, result)


@pytest.mark.parametrize("dtype", ["uint8", "int8", "bool"])
@pytest.mark.parametrize("n", [255, 256, 300])
def test_weighted_small_int_weights_no_overflow(
    dtype: str, n: int, use_dask: bool
) -> None:
    # https://github.com/pydata/xarray/issues/11867
    da = DataArray(np.ones(n), dims="x")
    weights = DataArray(np.ones(n, dtype=dtype), dims="x")
    if use_dask:
        da = da.chunk()
        weights = weights.chunk()

    weighted = da.weighted(weights)

    assert_equal(weighted.sum_of_weights(), DataArray(n))
    assert_equal(weighted.mean(), DataArray(1))


def test_weighted_small_int_data_no_overflow(use_dask: bool) -> None:
    # https://github.com/pydata/xarray/issues/11867
    da = DataArray(np.array([100, 200], dtype="uint8"), dims="x")
    weights = DataArray([True, True], dims="x")
    if use_dask:
        da = da.chunk()
        weights = weights.chunk()

    weighted = da.weighted(weights)

    assert_equal(weighted.sum(), DataArray(300))
    assert_equal(weighted.mean(), DataArray(150))


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 2 / 3), ([2, 0], 0), ([0, 0], 0), ([-1, 1], 0)),
)
def test_weighted_sum_of_squares_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_squares()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"),
    (([1, 2], 0), ([2, 0], 0), ([0, 0], 0), ([-1, 1], 0)),
)
def test_weighted_sum_of_squares_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    result = da.weighted(weights).sum_of_squares()

    expected = DataArray(expected)

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_var_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as var

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.var(skipna=skipna)
    result = da.weighted(weights).var(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("operation", "expected"),
    (("sum_of_squares", 6.0), ("var", 1.5), ("std", np.sqrt(1.5))),
)
def test_weighted_complex_variance(operation: str, expected: float) -> None:
    da = DataArray([1 + 1j, 3 + 3j], dims="x")
    weights = DataArray([1.0, 3.0], dims="x")
    result = getattr(da.weighted(weights), operation)()
    assert_allclose(result, DataArray(expected))
    assert result.dtype.kind == "f"


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0.24), ([1, 0], 0.0), ([0, 0], np.nan))
)
def test_weighted_var_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0), ([1, 0], np.nan), ([0, 0], np.nan))
)
def test_weighted_var_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


def test_weighted_var_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(0)

    result = da.weighted(weights).var()

    assert_equal(expected, result)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("da", ([1.0, 2], [1, np.nan]))
@pytest.mark.parametrize("skipna", (True, False))
@pytest.mark.parametrize("factor", [1, 2, 3.14])
def test_weighted_std_equal_weights(da, skipna, factor):
    # if all weights are equal (!= 0), should yield the same result as std

    da = DataArray(da)

    # all weights as 1.
    weights = xr.full_like(da, factor)

    expected = da.std(skipna=skipna)
    result = da.weighted(weights).std(skipna=skipna)

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], np.sqrt(0.24)), ([1, 0], 0.0), ([0, 0], np.nan))
)
def test_weighted_std_no_nan(weights, expected):
    da = DataArray([1, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


@pytest.mark.parametrize(
    ("weights", "expected"), (([4, 6], 0), ([1, 0], np.nan), ([0, 0], np.nan))
)
def test_weighted_std_nan(weights, expected):
    da = DataArray([np.nan, 2])
    weights = DataArray(weights)
    expected = DataArray(expected)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


def test_weighted_std_bool():
    # https://github.com/pydata/xarray/issues/4074
    da = DataArray([1, 1])
    weights = DataArray([True, True])
    expected = DataArray(0)

    result = da.weighted(weights).std()

    assert_equal(expected, result)


def expected_weighted(da, weights, dim, skipna, operation):
    """Generate expected result using ``*`` and ``sum``.

    This is checked against the result of da.weighted which uses ``dot``.
    """
    weighted_sum = (da * weights).sum(dim=dim, skipna=skipna)

    if operation == "sum":
        return weighted_sum

    masked_weights = weights.where(da.notnull())
    sum_of_weights = masked_weights.sum(dim=dim, skipna=True)
    valid_weights = sum_of_weights != 0
    sum_of_weights = sum_of_weights.where(valid_weights)

    if operation == "sum_of_weights":
        return sum_of_weights

    weighted_mean = weighted_sum / sum_of_weights

    if operation == "mean":
        return weighted_mean

    demeaned = da - weighted_mean
    sum_of_squares = ((demeaned**2) * weights).sum(dim=dim, skipna=skipna)

    if operation == "sum_of_squares":
        return sum_of_squares

    var = sum_of_squares / sum_of_weights

    if operation == "var":
        return var

    if operation == "std":
        return np.sqrt(var)


def check_weighted_operations(data, weights, dim, skipna):
    # check sum of weights
    result = data.weighted(weights).sum_of_weights(dim)
    expected = expected_weighted(data, weights, dim, skipna, "sum_of_weights")
    assert_allclose(expected, result)

    # check weighted sum
    result = data.weighted(weights).sum(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "sum")
    assert_allclose(expected, result)

    # check weighted mean
    result = data.weighted(weights).mean(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "mean")
    assert_allclose(expected, result)

    # check weighted sum of squares
    result = data.weighted(weights).sum_of_squares(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "sum_of_squares")
    assert_allclose(expected, result)

    # check weighted var
    result = data.weighted(weights).var(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "var")
    assert_allclose(expected, result)

    # check weighted std
    result = data.weighted(weights).std(dim, skipna=skipna)
    expected = expected_weighted(data, weights, dim, skipna, "std")
    assert_allclose(expected, result)


@pytest.mark.parametrize("dim", ("a", "b", "c", ("a", "b"), ("a", "b", "c"), None))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_weighted_operations_3D(dim, add_nans, skipna):
    dims = ("a", "b", "c")
    coords = dict(a=[0, 1, 2, 3], b=[0, 1, 2, 3], c=[0, 1, 2, 3])

    weights = DataArray(np.random.randn(4, 4, 4), dims=dims, coords=coords)

    data_values = np.random.randn(4, 4, 4)

    # add approximately 25 % NaNs (https://stackoverflow.com/a/32182680/3010700)
    if add_nans:
        c = int(data_values.size * 0.25)
        data_values.ravel()[np.random.choice(data_values.size, c, replace=False)] = (
            np.nan
        )

    data = DataArray(data_values, dims=dims, coords=coords)

    check_weighted_operations(data, weights, dim, skipna)

    ds = data.to_dataset(name="data")
    check_weighted_operations(ds, weights, dim, skipna)


@pytest.mark.parametrize("dim", ("a", "b", "c", ("a", "b"), ("a", "b", "c"), None))
@pytest.mark.parametrize("q", (0.5, (0.1, 0.9), (0.2, 0.4, 0.6, 0.8)))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
def test_weighted_quantile_3D(dim, q, add_nans, skipna):
    dims = ("a", "b", "c")
    coords = dict(a=[0, 1, 2], b=[0, 1, 2, 3], c=[0, 1, 2, 3, 4])

    data = np.arange(60).reshape(3, 4, 5).astype(float)

    # add approximately 25 % NaNs (https://stackoverflow.com/a/32182680/3010700)
    if add_nans:
        c = int(data.size * 0.25)
        data.ravel()[np.random.choice(data.size, c, replace=False)] = np.nan

    da = DataArray(data, dims=dims, coords=coords)

    # Weights are all ones, because we will compare against DataArray.quantile (non-weighted)
    weights = xr.ones_like(da)

    result = da.weighted(weights).quantile(q, dim=dim, skipna=skipna)
    expected = da.quantile(q, dim=dim, skipna=skipna)

    assert_allclose(expected, result)

    ds = da.to_dataset(name="data")
    result2 = ds.weighted(weights).quantile(q, dim=dim, skipna=skipna)

    assert_allclose(expected, result2.data)


@pytest.mark.parametrize(
    ("q", "dims", "shape"),
    [
        pytest.param(0.5, ("station",), (0,), id="scalar_q"),
        pytest.param([0.25, 0.75], ("quantile", "station"), (2, 0), id="list_q"),
        pytest.param([], ("quantile", "station"), (0, 0), id="empty_q"),
    ],
)
def test_weighted_quantile_empty_unreduced_dimension(
    q: float | list[float],
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    use_dask: bool,
) -> None:
    station = np.array([], dtype=str)
    data = DataArray(
        np.empty((0, 3)),
        dims=("station", "time"),
        coords={"station": station, "time": [1, 2, 3]},
    )
    weights = DataArray([1, 1, 1], dims="time")
    expected = DataArray(
        np.empty(shape), dims=dims, coords={"station": station, "quantile": q}
    )
    if use_dask:
        data = data.chunk()
        weights = weights.chunk()

    with raise_if_dask_computes():
        actual = data.weighted(weights).quantile(q, dim="time")

    assert_identical(actual.compute(), expected)


@pytest.mark.parametrize(
    "coords_weights, coords_data, expected_value_at_weighted_quantile",
    [
        ([0, 1, 2, 3], [1, 2, 3, 4], 2.5),  # no weights for coord a == 4
        ([0, 1, 2, 3], [2, 3, 4, 5], 1.8),  # no weights for coord a == 4 or 5
        ([2, 3, 4, 5], [0, 1, 2, 3], 3.8),  # no weights for coord a == 0 or 1
    ],
)
def test_weighted_operations_nonequal_coords(
    coords_weights: Iterable[Any],
    coords_data: Iterable[Any],
    expected_value_at_weighted_quantile: float,
) -> None:
    """Check that weighted operations work with unequal coords.

    Parameters
    ----------
    coords_weights : Iterable[Any]
        The coords for the weights.
    coords_data : Iterable[Any]
        The coords for the data.
    expected_value_at_weighted_quantile : float
        The expected value for the quantile of the weighted data.
    """
    da_weights = DataArray(
        [0.5, 1.0, 1.0, 2.0], dims=("a",), coords=dict(a=coords_weights)
    )
    da_data = DataArray([1, 2, 3, 4], dims=("a",), coords=dict(a=coords_data))
    check_weighted_operations(da_data, da_weights, dim="a", skipna=None)

    quantile = 0.5
    da_actual = da_data.weighted(da_weights).quantile(quantile, dim="a")
    da_expected = DataArray(
        [expected_value_at_weighted_quantile], coords={"quantile": [quantile]}
    ).squeeze()
    assert_allclose(da_actual, da_expected)

    ds_data = da_data.to_dataset(name="data")
    check_weighted_operations(ds_data, da_weights, dim="a", skipna=None)

    ds_actual = ds_data.weighted(da_weights).quantile(quantile, dim="a")
    assert_allclose(ds_actual, da_expected.to_dataset(name="data"))


@pytest.mark.parametrize("shape_data", ((4,), (4, 4), (4, 4, 4)))
@pytest.mark.parametrize("shape_weights", ((4,), (4, 4), (4, 4, 4)))
@pytest.mark.parametrize("add_nans", (True, False))
@pytest.mark.parametrize("skipna", (None, True, False))
@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt")
def test_weighted_operations_different_shapes(
    shape_data, shape_weights, add_nans, skipna
):
    weights = DataArray(np.random.randn(*shape_weights))

    data_values = np.random.randn(*shape_data)

    # add approximately 25 % NaNs
    if add_nans:
        c = int(data_values.size * 0.25)
        data_values.ravel()[np.random.choice(data_values.size, c, replace=False)] = (
            np.nan
        )

    data = DataArray(data_values)

    check_weighted_operations(data, weights, "dim_0", skipna)
    check_weighted_operations(data, weights, None, skipna)

    ds = data.to_dataset(name="data")
    check_weighted_operations(ds, weights, "dim_0", skipna)
    check_weighted_operations(ds, weights, None, skipna)


@pytest.mark.parametrize(
    "operation",
    ("sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std", "quantile"),
)
@pytest.mark.parametrize("as_dataset", (True, False))
@pytest.mark.parametrize("keep_attrs", (True, False, None))
def test_weighted_operations_keep_attr(operation, as_dataset, keep_attrs):
    weights = DataArray(np.random.randn(2, 2), attrs=dict(attr="weights"))
    data: DataArray | Dataset = DataArray(np.random.randn(2, 2))

    if as_dataset:
        data = data.to_dataset(name="data")

    data.attrs = dict(attr="weights")

    kwargs = {"keep_attrs": keep_attrs}
    if operation == "quantile":
        kwargs["q"] = 0.5

    result = getattr(data.weighted(weights), operation)(**kwargs)

    # When keep_attrs is None, it defaults to True
    expected_keep = keep_attrs if keep_attrs is not None else True

    if operation == "sum_of_weights":
        assert result.attrs == (weights.attrs if expected_keep else {})
    else:
        assert result.attrs == (data.attrs if expected_keep else {})


@pytest.mark.parametrize(
    "operation",
    ("sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std", "quantile"),
)
def test_weighted_operations_keep_attr_da_in_ds(operation):
    # GH #3595

    weights = DataArray(np.random.randn(2, 2))
    da = DataArray(np.random.randn(2, 2), attrs=dict(attr="data"))
    data = da.to_dataset(name="a")

    kwargs: dict[str, Any] = {"keep_attrs": True}
    if operation == "quantile":
        kwargs["q"] = 0.5

    result = getattr(data.weighted(weights), operation)(**kwargs)

    assert data.a.attrs == result.a.attrs


def test_weighted_mean_keep_attrs_ds():
    weights = DataArray(np.random.randn(2))
    data = Dataset(
        {"a": (["dim_0", "dim_1"], np.random.randn(2, 2), dict(attr="data"))},
        coords={"dim_1": ("dim_1", ["a", "b"], {"attr1": "value1"})},
    )

    result = data.weighted(weights).mean(dim="dim_0", keep_attrs=True)
    assert data.coords["dim_1"].attrs == result.coords["dim_1"].attrs


@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_operations_drop_coord_attrs(as_dataset):
    # Test that coord attrs are cleared when keep_attrs=False
    weights = DataArray(np.random.randn(2))
    ds = Dataset(
        {"a": (["dim_0", "dim_1"], np.random.randn(2, 2), {"attr": "data"})},
        coords={"dim_1": ("dim_1", ["a", "b"], {"coord_attr": "value"})},
    )

    data: DataArray | Dataset = ds if as_dataset else ds["a"]

    result = data.weighted(weights).mean(dim="dim_0", keep_attrs=False)

    # All attrs should be cleared
    assert result.attrs == {}
    assert result.coords["dim_1"].attrs == {}


@pytest.mark.parametrize("operation", ("sum_of_weights", "sum", "mean", "quantile"))
@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_bad_dim(operation, as_dataset):
    data_array = DataArray(np.random.randn(2, 2))
    weights = xr.ones_like(data_array)
    data: DataArray | Dataset = data_array
    if as_dataset:
        data = data_array.to_dataset(name="data")

    kwargs: dict[str, Any] = {"dim": "bad_dim"}
    if operation == "quantile":
        kwargs["q"] = 0.5

    with pytest.raises(
        ValueError,
        match=(
            f"Dimensions \\('bad_dim',\\) not found in {data.__class__.__name__}Weighted "
            # the order of (dim_0, dim_1) varies
            "dimensions \\(('dim_0', 'dim_1'|'dim_1', 'dim_0')\\)"
        ),
    ):
        getattr(data.weighted(weights), operation)(**kwargs)


@pytest.mark.parametrize(
    "operation", ["sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std"]
)
@pytest.mark.parametrize(
    "coords",
    [
        pytest.param({"t": [0, 1]}, id="index"),
        pytest.param({"lbl": ("t", ["p", "q"])}, id="non-index"),
        pytest.param({"c2": (("t", "s"), np.zeros((2, 3)))}, id="2d"),
        pytest.param(
            {"xt": (("x", "t"), np.zeros((2, 2))), "t": [5, 6]}, id="reduced-dim"
        ),
    ],
)
@pytest.mark.parametrize("dim", [None, ..., "x"])
def test_dataset_weighted_keeps_unreduced_coords(
    operation: str, coords: dict[str, Any], dim: str | EllipsisType | None
) -> None:
    data = Dataset({"a": ("x", [1.0, 2.0])}, coords=coords)
    weights = DataArray([1.0, 2.0], dims="x")

    result = getattr(data.weighted(weights), operation)(dim=dim)
    unweighted_op = (
        "sum" if operation in ("sum_of_weights", "sum_of_squares") else operation
    )
    expected = getattr(data, unweighted_op)(dim=dim)

    assert_identical(result.coords.to_dataset(), expected.coords.to_dataset())


@pytest.mark.parametrize(
    "coords",
    [
        pytest.param({"t": [0, 1]}, id="index"),
        pytest.param({"lbl": ("t", ["p", "q"])}, id="non-index"),
        pytest.param({"c2": (("t", "s"), np.zeros((2, 3)))}, id="2d"),
        pytest.param(
            {"xt": (("x", "t"), np.zeros((2, 2))), "t": [5, 6]}, id="reduced-dim"
        ),
    ],
)
def test_dataset_weighted_none_ellipsis_equiv(coords: dict[str, Any]) -> None:
    data = Dataset({"a": ("x", [1.0, 2.0])}, coords=coords)
    weights = DataArray([1.0, 2.0], dims="x")

    result_none = data.weighted(weights).quantile(0.5, dim=None)
    result_ellipsis = data.weighted(weights).quantile(0.5, dim=...)

    assert_identical(result_none, result_ellipsis)


@pytest.mark.parametrize("as_dataset", (True, False))
def test_weighted_no_shared_dims_warns(as_dataset: bool) -> None:
    # regression test for GH6952: weights on unrelated dimensions are broadcast
    # and silently have no effect, so warn about the likely dimension mismatch
    data: DataArray | Dataset = DataArray([0.0, 1.0, 2.0], dims="x")
    if as_dataset:
        data = data.to_dataset(name="a")
    weights = DataArray([1.0, 50.0, 100.0], dims="y")

    with pytest.warns(UserWarning, match=r"do not overlap with the dimensions"):
        data.weighted(weights)


@pytest.mark.parametrize(
    "data",
    (
        pytest.param(DataArray([0.0, 1.0, 2.0], dims="x"), id="matching"),
        pytest.param(
            Dataset({"a": ("x", [0.0, 1.0, 2.0]), "scalar": 1.0}),
            id="dataset-with-scalar",
        ),
    ),
)
def test_weighted_shared_dims_no_warning(data: DataArray | Dataset) -> None:
    weights = DataArray([1.0, 50.0, 100.0], dims="x")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data.weighted(weights).mean()


def expand_to_size_one(var: DataArray, weights: DataArray, dims: list) -> DataArray:
    """Give ``var`` the reduced dimensions it lacks, broadcast against the weights."""
    for d in dims:
        if d not in var.dims:
            var = var.expand_dims({d: weights.sizes.get(d, 1)})
    return var


@pytest.mark.parametrize(
    "operation",
    ("sum_of_weights", "sum", "mean", "sum_of_squares", "var", "std", "quantile"),
)
@pytest.mark.parametrize(
    "dim", ("x", "y", "z", ["x", "y"], ["y", "z"], ["x", "y", "z"], None)
)
@pytest.mark.filterwarnings("ignore:`weights` dimensions:UserWarning")
def test_dataset_weighted_variables_without_reduced_dims(
    operation: str, dim: str | list[str] | None
) -> None:
    # GH7027, GH8583, GH8679: variables are reduced as if they had size 1 along
    # the reduced dimensions they don't have
    ds = Dataset(
        {
            "a": (("x", "y"), np.arange(6.0).reshape(2, 3)),
            "b": ("y", [1.0, np.nan, 3.0]),
            "i": ("y", [1, 2, 3]),
            "c": 5.0,
        }
    )
    # the weights sum to zero along x for z=0
    weights = DataArray([[0.0, 1.0], [0.0, 2.0]], dims=("x", "z"))
    kwargs = {"q": 0.5} if operation == "quantile" else {}

    result = getattr(ds.weighted(weights), operation)(dim=dim, **kwargs)

    dims = ["x", "y", "z"] if dim is None else [dim] if isinstance(dim, str) else dim
    for name, var in ds.data_vars.items():
        expanded = expand_to_size_one(var, weights, dims)
        expected = getattr(expanded.weighted(weights), operation)(dim=dims, **kwargs)
        assert_allclose(result[name], expected.transpose(*result[name].dims))


def test_dataset_weighted_mean_without_reduced_dims_is_exact() -> None:
    ds = Dataset({"a": ("x", [1.0, 2.0]), "b": ("y", [0.1, 0.7]), "i": ("y", [1, 2])})
    weights = DataArray([1.0, 3.0], dims="x")

    result = ds.weighted(weights).mean("x")

    assert_identical(result.b, ds.b)
    assert_identical(result.i, ds.i.astype(float))


@pytest.mark.parametrize("operation", ("sum", "mean", "var", "std", "quantile"))
def test_dataset_weighted_non_numeric(operation: str) -> None:
    # GH9322
    ds = Dataset(
        {
            "a": ("x", [1.0, 2.0, 3.0]),
            "text": ("x", ["a", "b", "c"]),
            "time": ("x", np.array(["2000-01-01"] * 3, dtype="datetime64[ns]")),
            "scalar_text": "a",
        }
    )
    weights = DataArray([1.0, 2.0, 3.0], dims="x")
    kwargs = {"q": 0.5} if operation == "quantile" else {}

    result = getattr(ds.weighted(weights), operation)(dim="x", **kwargs)

    expected_vars = ["a", "time"] if operation == "mean" else ["a"]
    expected = getattr(ds[expected_vars].weighted(weights), operation)(
        dim="x", **kwargs
    )
    assert_identical(result, expected)


def test_dataset_weighted_non_numeric_sum_of_weights() -> None:
    ds = Dataset({"a": ("x", [1.0, np.nan]), "text": ("x", ["a", "b"])})
    weights = DataArray([1.0, 2.0], dims="x")

    result = ds.weighted(weights).sum_of_weights("x")

    assert_identical(result, Dataset({"a": 1.0, "text": 3.0}))


@pytest.mark.parametrize("kind", ["timedelta64", "datetime64"])
@pytest.mark.parametrize("unit", ["s", "ns", "D"])
def test_weighted_mean_datetime_like(
    kind: str, unit: Literal["s", "ns", "D"], use_dask: bool
) -> None:
    base = np.array([10, 20, "NaT", 40], dtype=f"timedelta64[{unit}]")
    origin = np.datetime64("2000-01-01", unit)
    values = base + origin if kind == "datetime64" else base
    da = DataArray(values, dims="x", coords={"x": np.arange(4.0)})
    equal_weights = DataArray(np.ones(4), dims="x", coords={"x": np.arange(4.0)})
    non_uniform_weights = DataArray(
        [1.0, 3.0, 5.0, 0.0], dims="x", coords={"x": np.arange(4.0)}
    )
    if use_dask:
        da = da.chunk({"x": 2})
        equal_weights = equal_weights.chunk({"x": 2})
        non_uniform_weights = non_uniform_weights.chunk({"x": 2})

    # Equal weights match regular mean bit-for-bit
    actual_eq = da.weighted(equal_weights).mean("x").compute()
    expected_eq = da.mean("x").compute()
    assert actual_eq.dtype == da.dtype
    assert_identical(actual_eq, expected_eq)

    # Non-uniform weights: (1 * 10 + 3 * 20) / 4 = 17.5 in `unit`
    actual_w = da.weighted(non_uniform_weights).mean("x").compute()
    actual_unit = np.datetime_data(da.dtype)[0]
    td_dtype = f"timedelta64[{actual_unit}]"
    step = (
        (
            np.timedelta64(20, unit).astype(td_dtype)
            - np.timedelta64(10, unit).astype(td_dtype)
        )
        * 3
        // 4
    )
    expected_td = np.timedelta64(10, unit).astype(td_dtype) + step
    expected_val = (
        origin.astype(da.dtype) + expected_td if kind == "datetime64" else expected_td
    )
    assert actual_w.dtype == da.dtype
    assert_identical(actual_w, DataArray(expected_val))

    # skipna=False propagates NaT
    actual_noskip = da.weighted(equal_weights).mean("x", skipna=False).compute()
    assert actual_noskip.dtype == da.dtype
    assert np.isnat(actual_noskip.values)

    # Zero weights return NaT
    zero_weights = DataArray(np.zeros(4), dims="x", coords={"x": np.arange(4.0)})
    actual_zero = da.weighted(zero_weights).mean("x").compute()
    assert actual_zero.dtype == da.dtype
    assert np.isnat(actual_zero.values)


def test_weighted_mean_datetime_like_edge_cases(use_dask: bool) -> None:
    # Wide range crossing epoch (pre-1970 and post-2100) without overflow
    dt_wide = DataArray(
        np.array(["1900-01-01", "2200-01-01"], dtype="datetime64[s]"),
        dims="x",
    )
    w_eq = DataArray([1.0, 1.0], dims="x")
    if use_dask:
        dt_wide = dt_wide.chunk({"x": 1})
        w_eq = w_eq.chunk({"x": 1})
    actual_wide = dt_wide.weighted(w_eq).mean("x").compute()
    assert_identical(actual_wide, dt_wide.mean("x").compute())

    # Negative weights producing a result below the slice minimum
    td_neg = DataArray(np.array([10, 20], dtype="timedelta64[s]"), dims="x")
    w_neg = DataArray([2.0, -1.0], dims="x")  # (2*10 - 1*20) / 1 = 0s
    actual_neg = td_neg.weighted(w_neg).mean("x").compute()
    assert_identical(actual_neg, DataArray(np.timedelta64(0, "s")))

    # All-NaT slice and empty array return NaT with original dtype
    all_nat = DataArray(np.array(["NaT", "NaT"], dtype="datetime64[s]"), dims="x")
    assert np.isnat(all_nat.weighted(w_eq).mean("x").compute().values)

    empty = DataArray(np.array([], dtype="timedelta64[s]"), dims="x")
    w_empty = DataArray(np.array([], dtype=float), dims="x")
    actual_empty = empty.weighted(w_empty).mean("x").compute()
    assert actual_empty.dtype == empty.dtype
    assert np.isnat(actual_empty.values)

    # 2D data and weights with an extra broadcast dimension
    td_2d = DataArray(
        np.array([[10, 30], ["NaT", "NaT"]], dtype="timedelta64[s]"),
        dims=("y", "x"),
    )
    actual_2d = td_2d.weighted(w_eq).mean("x").compute()
    expected_2d = DataArray(np.array([20, "NaT"], dtype="timedelta64[s]"), dims="y")
    assert_identical(actual_2d, expected_2d)

    # Mixed Dataset keeps float, timedelta64, and datetime64, drops string
    ds = Dataset(
        {
            "f": ("x", [1.0, 3.0]),
            "td": td_neg,
            "dt": dt_wide,
            "s": ("x", ["a", "b"]),
        }
    )
    ds_res = ds.weighted(w_eq).mean("x").compute()
    assert set(ds_res.data_vars) == {"f", "td", "dt"}
    assert_identical(ds_res["td"], DataArray(np.timedelta64(15, "s"), name="td"))
    assert_identical(ds_res["dt"], dt_wide.mean("x").compute().rename("dt"))
