from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

import xarray as xr
from xarray import DataArray, Dataset, set_options
from xarray.computation import rolling_timedelta
from xarray.tests import (
    assert_allclose,
    assert_equal,
    assert_identical,
    dask_array_api,
    raise_if_dask_computes,
    requires_bottleneck,
    requires_cftime,
    requires_dask,
    requires_numbagg,
)

pytestmark = [
    pytest.mark.filterwarnings("error:Mean of empty slice"),
    pytest.mark.filterwarnings("error:All-NaN (slice|axis) encountered"),
]


@pytest.mark.parametrize("func", ["mean", "sum"])
@pytest.mark.parametrize("min_periods", [1, 10])
def test_cumulative(d, func, min_periods) -> None:
    # One dim
    result = getattr(d.cumulative("z", min_periods=min_periods), func)()
    expected = getattr(d.rolling(z=d["z"].size, min_periods=min_periods), func)()
    assert_identical(result, expected)

    # Multiple dim
    result = getattr(d.cumulative(["z", "x"], min_periods=min_periods), func)()
    expected = getattr(
        d.rolling(z=d["z"].size, x=d["x"].size, min_periods=min_periods),
        func,
    )()
    assert_identical(result, expected)


@pytest.mark.parametrize("func", ["argmin", "argmax"])
def test_cumulative_argminmax(func) -> None:
    # GH11336
    da = DataArray([1, 2, 1.5, 3.5, 4], dims="time")
    result = getattr(da.cumulative("time"), func)()
    expected = {"argmin": [0, 0, 0, 0, 0], "argmax": [0, 1, 1, 3, 4]}[func]
    np.testing.assert_array_equal(result.values, expected)

    result = getattr(da.to_dataset(name="a").cumulative("time"), func)()
    np.testing.assert_array_equal(result["a"].values, expected)


@pytest.mark.parametrize(
    "func, data",
    [
        ("argmin", [True, True, False, True]),
        ("argmin", [np.inf, np.inf, 0.0, np.inf]),
        ("argmax", [-np.inf, -np.inf, 0.0, -np.inf]),
        ("argmin", np.array([2**63 - 1] * 2 + [0, 2**63 - 1], dtype="int64")),
        ("argmax", np.array([-(2**63)] * 2 + [0, -(2**63)], dtype="int64")),
    ],
    ids=["bool-argmin", "float-argmin", "float-argmax", "int-argmin", "int-argmax"],
)
@pytest.mark.parametrize("use_numbagg", [True, False])
def test_rolling_argminmax_ties_with_padding(
    func: str, data: list | np.ndarray, use_numbagg: bool
) -> None:
    # GH11899: real values equal to the padding sentinel must not give negative indices
    da = DataArray(data, dims="t")
    with set_options(use_numbagg=use_numbagg, use_bottleneck=False):
        for obj in (da.rolling(t=3, min_periods=1), da.cumulative("t")):
            result = getattr(obj, func)()
            expected = [getattr(window, func)("t").item() for _, window in obj]
            np.testing.assert_array_equal(result.values, expected)


@requires_numbagg
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize("window", [4, 7])
@pytest.mark.parametrize("min_periods", [None, 1])
def test_rolling_window_larger_than_array_numbagg(
    name: str, window: int, center: bool, min_periods: int | None
) -> None:
    # numbagg raises "window not in valid range" for windows larger than the array
    da = DataArray([1.0, 2.0, 3.0], dims="x")
    rolling = da.rolling(x=window, center=center, min_periods=min_periods)
    with set_options(use_numbagg=True, use_bottleneck=False):
        result = getattr(rolling, name)()
    with set_options(use_numbagg=False, use_bottleneck=False):
        expected = getattr(rolling, name)()
    assert_identical(result, expected)


@requires_numbagg
@pytest.mark.parametrize("dim", ["x", "y"])
@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize("window", [4, 7])
def test_rolling_window_larger_than_array_numbagg_2d(
    dim: str, name: str, window: int
) -> None:
    # the window is compared with the size of the rolled dimension, not the array size
    da = DataArray(np.arange(6.0).reshape(2, 3), dims=("y", "x"))
    rolling = da.rolling({dim: window}, min_periods=1)
    with set_options(use_numbagg=True, use_bottleneck=False):
        result = getattr(rolling, name)()
    with set_options(use_numbagg=False, use_bottleneck=False):
        expected = getattr(rolling, name)()
    assert_identical(result, expected)


def test_cumulative_vs_cum(d) -> None:
    result = d.cumulative("z").sum()
    expected = d.cumsum("z")
    # cumsum drops the coord of the dimension; cumulative doesn't
    expected = expected.assign_coords(z=result["z"])
    assert_identical(result, expected)


class TestDataArrayRolling:
    @pytest.mark.parametrize("da", (1, 2), indirect=True)
    @pytest.mark.parametrize("center", [True, False])
    @pytest.mark.parametrize("size", [1, 2, 3, 7])
    def test_rolling_iter(self, da: DataArray, center: bool, size: int) -> None:
        rolling_obj = da.rolling(time=size, center=center)
        rolling_obj_mean = rolling_obj.mean()

        assert len(rolling_obj.window_labels) == len(da["time"])
        assert_identical(rolling_obj.window_labels, da["time"])

        for i, (label, window_da) in enumerate(rolling_obj):
            assert label == da["time"].isel(time=i)

            actual = rolling_obj_mean.isel(time=i)
            expected = window_da.mean("time")

            np.testing.assert_allclose(actual.values, expected.values)

    @pytest.mark.parametrize("name", ["argmin", "argmax"])
    @pytest.mark.parametrize("center", [True, False])
    @pytest.mark.parametrize("size", [1, 2, 3, 4, 10])
    @pytest.mark.parametrize(
        "backend",
        [
            "numpy",
            pytest.param("bottleneck", marks=requires_bottleneck),
            pytest.param("dask", marks=requires_dask),
        ],
    )
    def test_rolling_argminmax_vs_iter(
        self, name: str, center: bool, size: int, backend: str
    ) -> None:
        # GH11336: the index is relative to the part of the window within the array
        da = DataArray([3.0, 1, 4, 1.5, 5, 9, 2, 6, 5.5, 3.5, 8, 7], dims="time")
        rolling_obj = da.rolling(time=size, center=center, min_periods=1)
        expected = [getattr(window, name)("time").item() for _, window in rolling_obj]

        if backend == "dask":
            rolling_obj = da.chunk(time=6).rolling(
                time=size, center=center, min_periods=1
            )
        with set_options(use_bottleneck=backend != "numpy", use_numbagg=False):
            actual = getattr(rolling_obj, name)()
        np.testing.assert_array_equal(actual.values, expected)

    @pytest.mark.parametrize("da", (1,), indirect=True)
    def test_rolling_repr(self, da) -> None:
        rolling_obj = da.rolling(time=7)
        assert repr(rolling_obj) == "DataArrayRolling [time->7]"
        rolling_obj = da.rolling(time=7, center=True)
        assert repr(rolling_obj) == "DataArrayRolling [time->7(center)]"
        rolling_obj = da.rolling(time=7, x=3, center=True)
        assert repr(rolling_obj) == "DataArrayRolling [time->7(center),x->3(center)]"

    @requires_dask
    def test_repeated_rolling_rechunks(self) -> None:
        # regression test for GH3277, GH2514
        dat = DataArray(np.random.rand(7653, 300), dims=("day", "item"))
        dat_chunk = dat.chunk({"item": 20})
        dat_chunk.rolling(day=10).mean().rolling(day=250).std()

    def test_rolling_doc(self, da) -> None:
        rolling_obj = da.rolling(time=7)

        # argument substitution worked
        assert "`mean`" in rolling_obj.mean.__doc__

    def test_rolling_properties(self, da) -> None:
        rolling_obj = da.rolling(time=4)

        assert rolling_obj.obj.get_axis_num("time") == 1

        # catching invalid args
        with pytest.raises(ValueError, match="window must be > 0"):
            da.rolling(time=-2)

        with pytest.raises(ValueError, match="min_periods must be greater than zero"):
            da.rolling(time=2, min_periods=0)

        with pytest.raises(
            KeyError,
            match=r"\('foo',\) not found in DataArray dimensions",
        ):
            da.rolling(foo=2)

    @requires_bottleneck
    @pytest.mark.parametrize(
        "name", ("sum", "mean", "std", "min", "max", "median", "argmin", "argmax")
    )
    @pytest.mark.parametrize("center", (True, False, None))
    @pytest.mark.parametrize("min_periods", (1, None))
    def test_rolling_wrapped_bottleneck(
        self, da, name, center, min_periods, compute_backend
    ) -> None:
        import bottleneck as bn

        # Test all bottleneck functions
        rolling_obj = da.rolling(time=7, min_periods=min_periods)

        func_name = f"move_{name}"
        actual = getattr(rolling_obj, name)()
        window = 7
        expected = getattr(bn, func_name)(
            da.values, window=window, axis=1, min_count=min_periods
        )
        # bottleneck counts from the rightmost edge of the window, xarray from the
        # first value of the window within the array (GH #8541, GH #11336)
        if func_name in ["move_argmin", "move_argmax"]:
            i = np.arange(da.sizes["time"])[:, np.newaxis]
            expected = np.minimum(i, window - 1) - expected

        # Using assert_allclose because we get tiny (1e-17) differences in numbagg.
        np.testing.assert_allclose(actual.values, expected)

        with pytest.warns(FutureWarning, match="Reductions are applied"):
            getattr(rolling_obj, name)(dim="time")

        # Test center
        rolling_obj = da.rolling(time=7, center=center)
        actual = getattr(rolling_obj, name)()["time"]
        # Using assert_allclose because we get tiny (1e-17) differences in numbagg.
        assert_allclose(actual, da["time"])

    @requires_dask
    @pytest.mark.parametrize("name", ("sum", "mean", "count"))
    def test_rolling_dask_keeps_chunks(self, name) -> None:
        # these reductions don't copy the windows, so dask doesn't need to split
        # the chunks to limit the memory of the window views
        da = DataArray(np.ones((40, 20)), dims=("x", "y")).chunk({"x": 10, "y": 10})
        with set_options(use_bottleneck=False, use_numbagg=False):
            actual = getattr(da.rolling(x=4), name)()
        assert actual.chunksizes["y"] == da.chunksizes["y"]
        assert len(actual.chunksizes["x"]) == len(da.chunksizes["x"])

    @requires_dask
    @pytest.mark.parametrize("name", ("mean", "count"))
    @pytest.mark.parametrize("center", (True, False, None))
    @pytest.mark.parametrize("min_periods", (1, None))
    @pytest.mark.parametrize("window", (7, 8))
    def test_rolling_wrapped_dask(
        self, da_numpy, name, center, min_periods, window
    ) -> None:
        da = da_numpy.chunk()
        # dask version
        rolling_obj = da.rolling(time=window, min_periods=min_periods, center=center)
        actual = getattr(rolling_obj, name)().load()
        if name != "count":
            with pytest.warns(FutureWarning, match="Reductions are applied"):
                getattr(rolling_obj, name)(dim="time")
        # numpy version
        rolling_obj = da.load().rolling(
            time=window, min_periods=min_periods, center=center
        )
        expected = getattr(rolling_obj, name)()

        # using all-close because rolling over ghost cells introduces some
        # precision errors
        assert_allclose(actual, expected)

        # with zero chunked array GH:2113
        rolling_obj = da.chunk().rolling(
            time=window, min_periods=min_periods, center=center
        )
        actual = getattr(rolling_obj, name)().load()
        assert_allclose(actual, expected)

    @requires_dask
    @pytest.mark.parametrize("center", (True, None))
    def test_rolling_wrapped_dask_nochunk(self, center) -> None:
        # GH:2113
        da_day_clim = xr.DataArray(
            np.arange(1, 367), coords=[np.arange(1, 367)], dims="dayofyear"
        )
        expected = da_day_clim.rolling(dayofyear=31, center=center).mean()
        actual = da_day_clim.chunk().rolling(dayofyear=31, center=center).mean()
        assert_allclose(actual, expected)

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1, 2, 3))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    def test_rolling_pandas_compat(
        self, center, window, min_periods, compute_backend
    ) -> None:
        s = pd.Series(np.arange(10))
        da = DataArray.from_series(s)

        if min_periods is not None and window < min_periods:
            min_periods = window

        s_rolling = s.rolling(window, center=center, min_periods=min_periods).mean()
        da_rolling = da.rolling(
            index=window, center=center, min_periods=min_periods
        ).mean()
        da_rolling_np = da.rolling(
            index=window, center=center, min_periods=min_periods
        ).reduce(np.nanmean)

        np.testing.assert_allclose(np.asarray(s_rolling.values), da_rolling.values)
        np.testing.assert_allclose(s_rolling.index, da_rolling["index"])
        np.testing.assert_allclose(np.asarray(s_rolling.values), da_rolling_np.values)
        np.testing.assert_allclose(s_rolling.index, da_rolling_np["index"])

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    def test_rolling_construct(self, center: bool, window: int) -> None:
        s = pd.Series(np.arange(10))
        da = DataArray.from_series(s)

        s_rolling = s.rolling(window, center=center, min_periods=1).mean()
        da_rolling = da.rolling(index=window, center=center, min_periods=1)

        da_rolling_mean = da_rolling.construct("window").mean("window")
        np.testing.assert_allclose(np.asarray(s_rolling.values), da_rolling_mean.values)
        np.testing.assert_allclose(s_rolling.index, da_rolling_mean["index"])

        # with stride
        da_rolling_mean = da_rolling.construct("window", stride=2).mean("window")
        np.testing.assert_allclose(
            np.asarray(s_rolling.values[::2]), da_rolling_mean.values
        )
        np.testing.assert_allclose(s_rolling.index[::2], da_rolling_mean["index"])

        # with fill_value
        da_rolling_mean = da_rolling.construct("window", stride=2, fill_value=0.0).mean(
            "window"
        )
        assert da_rolling_mean.isnull().sum() == 0
        assert (da_rolling_mean == 0.0).sum() >= 0

    @pytest.mark.parametrize("da", (1, 2), indirect=True)
    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1, 2, 3))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    @pytest.mark.parametrize("name", ("sum", "mean", "std", "max"))
    def test_rolling_reduce(
        self, da, center, min_periods, window, name, compute_backend
    ) -> None:
        if min_periods is not None and window < min_periods:
            min_periods = window

        if da.isnull().sum() > 1 and window == 1:
            # this causes all nan slices
            window = 2

        rolling_obj = da.rolling(time=window, center=center, min_periods=min_periods)

        # add nan prefix to numpy methods to get similar # behavior as bottleneck
        actual = rolling_obj.reduce(getattr(np, f"nan{name}"))
        expected = getattr(rolling_obj, name)()
        assert_allclose(actual, expected)
        assert actual.sizes == expected.sizes

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1, 2, 3))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    @pytest.mark.parametrize("name", ("sum", "max"))
    def test_rolling_reduce_nonnumeric(
        self, center, min_periods, window, name, compute_backend
    ) -> None:
        da = DataArray(
            [0, np.nan, 1, 2, np.nan, 3, 4, 5, np.nan, 6, 7], dims="time"
        ).isnull()

        if min_periods is not None and window < min_periods:
            min_periods = window

        rolling_obj = da.rolling(time=window, center=center, min_periods=min_periods)

        # add nan prefix to numpy methods to get similar behavior as bottleneck
        actual = rolling_obj.reduce(getattr(np, f"nan{name}"))
        expected = getattr(rolling_obj, name)()
        assert_allclose(actual, expected)
        assert actual.sizes == expected.sizes

    def test_rolling_count_correct(self, compute_backend) -> None:
        da = DataArray([0, np.nan, 1, 2, np.nan, 3, 4, 5, np.nan, 6, 7], dims="time")

        kwargs: list[dict[str, Any]] = [
            {"time": 11, "min_periods": 1},
            {"time": 11, "min_periods": None},
            {"time": 7, "min_periods": 2},
        ]
        expecteds = [
            DataArray([1, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8], dims="time"),
            DataArray(
                [
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                dims="time",
            ),
            DataArray([np.nan, np.nan, 2, 3, 3, 4, 5, 5, 5, 5, 5], dims="time"),
        ]

        for kwarg, expected in zip(kwargs, expecteds, strict=True):
            result = da.rolling(**kwarg).count()
            assert_equal(result, expected)

            result = da.to_dataset(name="var1").rolling(**kwarg).count()["var1"]
            assert_equal(result, expected)

    @pytest.mark.parametrize("name", ("std", "var", "median"))
    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1))
    @pytest.mark.parametrize(
        "windows, array_ndim",
        (({"x": 3}, 1), ({"x": 3}, 2), ({"x": 3, "y": 2}, 2)),
    )
    def test_rolling_reduce_bool(
        self,
        name: str,
        center: bool,
        min_periods: int | None,
        windows: dict[str, int],
        array_ndim: int,
        compute_backend: str | None,
    ) -> None:
        # booleans were promoted to object without bottleneck; centered
        # bottleneck std/median also failed on multi-dimensional arrays
        values = np.array(
            [
                [True, False, True, True, False, False],
                [False, False, True, True, True, False],
            ]
        )
        if array_ndim == 1:
            da = DataArray(values[0], dims="x", attrs={"foo": "bar"})
        else:
            da = DataArray(values, dims=("y", "x"), attrs={"foo": "bar"})
        kwargs: dict[str, Any] = dict(center=center, min_periods=min_periods)

        actual = getattr(da.rolling(windows, **kwargs), name)(keep_attrs=True)
        expected = getattr(da.astype(np.float64).rolling(windows, **kwargs), name)(
            keep_attrs=True
        )
        assert actual.dtype == np.float64
        # bottleneck's move_std is only accurate to about 1e-8 for floats
        assert_allclose(actual, expected, atol=1e-7)
        assert actual.attrs == expected.attrs

        ds = da.to_dataset(name="a")
        actual_ds = getattr(ds.rolling(windows, **kwargs), name)(keep_attrs=True)
        assert actual_ds["a"].dtype == np.float64
        assert_allclose(actual_ds["a"], expected, atol=1e-7)
        assert actual_ds["a"].attrs == expected.attrs

    @pytest.mark.parametrize("da", (1,), indirect=True)
    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1))
    @pytest.mark.parametrize("name", ("sum", "mean", "max"))
    def test_ndrolling_reduce(
        self, da, center, min_periods, name, compute_backend
    ) -> None:
        rolling_obj = da.rolling(time=3, x=2, center=center, min_periods=min_periods)

        actual = getattr(rolling_obj, name)()
        expected = getattr(
            getattr(
                da.rolling(time=3, center=center, min_periods=min_periods), name
            )().rolling(x=2, center=center, min_periods=min_periods),
            name,
        )()

        assert_allclose(actual, expected)
        assert actual.sizes == expected.sizes

        if name == "mean":
            # test our reimplementation of nanmean using np.nanmean
            expected = getattr(rolling_obj.construct({"time": "tw", "x": "xw"}), name)(
                ["tw", "xw"]
            )
            count = rolling_obj.count()
            if min_periods is None:
                min_periods = 1
            assert_allclose(actual, expected.where(count >= min_periods))

    @pytest.mark.parametrize("center", (True, False, (True, False)))
    @pytest.mark.parametrize("fill_value", (np.nan, 0.0))
    def test_ndrolling_construct(self, center, fill_value) -> None:
        da = DataArray(
            np.arange(5 * 6 * 7).reshape(5, 6, 7).astype(float),
            dims=["x", "y", "z"],
            coords={"x": ["a", "b", "c", "d", "e"], "y": np.arange(6)},
        )
        actual = da.rolling(x=3, z=2, center=center).construct(
            x="x1", z="z1", fill_value=fill_value
        )
        if not isinstance(center, tuple):
            center = (center, center)
        expected = (
            da.rolling(x=3, center=center[0])
            .construct(x="x1", fill_value=fill_value)
            .rolling(z=2, center=center[1])
            .construct(z="z1", fill_value=fill_value)
        )
        assert_allclose(actual, expected)

    @pytest.mark.parametrize(
        "funcname, argument",
        [
            ("reduce", (np.mean,)),
            ("mean", ()),
            ("construct", ("window_dim",)),
            ("count", ()),
        ],
    )
    def test_rolling_keep_attrs(self, funcname, argument) -> None:
        attrs_da = {"da_attr": "test"}

        data = np.linspace(10, 15, 100)
        coords = np.linspace(1, 10, 100)

        da = DataArray(
            data, dims=("coord"), coords={"coord": coords}, attrs=attrs_da, name="name"
        )

        # attrs are kept by default
        func = getattr(da.rolling(dim={"coord": 5}), funcname)
        result = func(*argument)
        assert result.attrs == attrs_da
        assert result.name == "name"

        # discard attrs
        func = getattr(da.rolling(dim={"coord": 5}), funcname)
        result = func(*argument, keep_attrs=False)
        assert result.attrs == {}
        assert result.name == "name"

        # test discard attrs using global option
        func = getattr(da.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=False):
            result = func(*argument)
        assert result.attrs == {}
        assert result.name == "name"

        # keyword takes precedence over global option
        func = getattr(da.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=False):
            result = func(*argument, keep_attrs=True)
        assert result.attrs == attrs_da
        assert result.name == "name"

        func = getattr(da.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=True):
            result = func(*argument, keep_attrs=False)
        assert result.attrs == {}
        assert result.name == "name"

    @requires_dask
    @pytest.mark.parametrize("dtype", ["int", "float32", "float64"])
    def test_rolling_dask_dtype(self, dtype) -> None:
        data = DataArray(
            np.array([1, 2, 3], dtype=dtype), dims="x", coords={"x": [1, 2, 3]}
        )
        unchunked_result = data.rolling(x=3, min_periods=1).mean()
        chunked_result = data.chunk({"x": 1}).rolling(x=3, min_periods=1).mean()
        assert chunked_result.dtype == unchunked_result.dtype

    @requires_bottleneck
    @requires_dask
    @pytest.mark.parametrize(
        "name",
        ("sum", "mean", "std", "var", "min", "max", "median", "argmin", "argmax"),
    )
    @pytest.mark.parametrize("center", (False, True))
    @pytest.mark.parametrize("dtype", (bool, np.int8, np.int64))
    def test_rolling_bottleneck_dask_dtype_matches_numpy(
        self, name, center, dtype
    ) -> None:
        raw = np.arange(100 * 4).reshape(100, 4)
        data = raw % 3 == 0 if dtype is bool else raw.astype(dtype)
        unchunked = DataArray(data, dims=("t", "a")).rolling(
            t=72, min_periods=72, center=center
        )
        chunked = (
            DataArray(data, dims=("t", "a"))
            .chunk({"t": 40})
            .rolling(t=72, min_periods=72, center=center)
        )

        with set_options(use_numbagg=False, use_bottleneck=True):
            expected = getattr(unchunked, name)()
            actual = getattr(chunked, name)()
        actual_block = actual.data.blocks[0, 0].compute()
        computed = actual.compute()

        assert actual.dtype == expected.dtype
        assert actual.data._meta.dtype == expected.dtype
        assert actual_block.dtype == expected.dtype
        assert computed.dtype == expected.dtype
        assert_allclose(computed, expected)

    @requires_bottleneck
    @pytest.mark.parametrize("window", [3, 4, 8])
    def test_rolling_bottleneck_vs_numpy(self, window: int, use_dask: bool) -> None:
        # bottleneck failed for windows larger than the array, or with dask than its
        # first chunk, and named the result after the dask array
        da = DataArray(np.arange(7.0), dims="x")
        if use_dask:
            da = da.chunk(x=3)
        rolling_obj = da.rolling(x=window, min_periods=1)
        with set_options(use_bottleneck=False, use_numbagg=False):
            expected = rolling_obj.max()
        with set_options(use_bottleneck=True, use_numbagg=False):
            actual = rolling_obj.max()
        assert_identical(actual, expected)

    def test_rolling_mean_bool(self) -> None:
        bool_raster = DataArray(
            data=[0, 1, 1, 0, 1, 0],
            dims=("x"),
        ).astype(bool)

        expected = DataArray(
            data=[np.nan, 2 / 3, 2 / 3, 2 / 3, 1 / 3, np.nan],
            dims=("x"),
        )

        result = bool_raster.rolling(x=3, center=True).mean()
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "name", ("sum", "mean", "std", "var", "min", "max", "median")
    )
    @pytest.mark.parametrize("dtype", (bool, np.int8, np.int16, np.uint8, np.uint16))
    @pytest.mark.parametrize("center", (True, False))
    def test_rolling_reduce_small_dtype_float64(
        self,
        name: str,
        dtype: type[np.generic | bool],
        center: bool,
        compute_backend: str | None,
    ) -> None:
        # the result was float32 or float64 depending on the compute backend
        raw = np.array([3, 0, 7, 1, 1, 12, 5, 0, 9, 2])
        da = DataArray(raw > 2 if dtype is bool else raw.astype(dtype), dims="x")

        actual = getattr(da.rolling(x=5, center=center), name)()
        expected = getattr(da.astype(np.float64).rolling(x=5, center=center), name)()
        assert actual.dtype == np.float64
        # bottleneck's move_std is only accurate to about 1e-8 for floats
        assert_allclose(actual, expected, atol=1e-7)

        ds = da.to_dataset(name="a")
        actual_ds = getattr(ds.rolling(x=5, center=center), name)()
        assert actual_ds["a"].dtype == np.float64
        assert_allclose(actual_ds["a"], expected, atol=1e-7)

    @pytest.mark.parametrize("center", (True, False))
    def test_rolling_small_int_precision(
        self, center: bool, compute_backend: str | None
    ) -> None:
        # numbagg reduced int16 as float32, which cannot hold the sum exactly
        data = np.array([32767, 32767, 32767, 1] * 300, dtype="int16")
        rolling_obj = DataArray(data, dims="x").rolling(x=1001, center=center)
        # the last complete window is data[-1001:], whether centered or not
        actual_sum = rolling_obj.sum().dropna("x")[-1]
        actual_mean = rolling_obj.mean().dropna("x")[-1]
        assert actual_sum.dtype == actual_mean.dtype == np.float64
        assert actual_sum.item() == 24575501
        assert actual_mean.item() == 24575501 / 1001

        ds_rolling = (
            DataArray(data, dims="x")
            .to_dataset(name="a")
            .rolling(x=1001, center=center)
        )
        assert ds_rolling.sum().dropna("x")["a"][-1].item() == 24575501
        assert ds_rolling.mean().dropna("x")["a"][-1].item() == 24575501 / 1001

    @pytest.mark.parametrize("func", ["mean", "sum", "std"])
    def test_rolling_keepdims_warns(self, func) -> None:
        da = DataArray(np.arange(10), dims="x")
        with pytest.warns(
            FutureWarning,
            match="Passing the 'keepdims' kwarg to reduction is not supported and will be ignored.",
        ):
            getattr(da.rolling(x=3), func)(keepdims=True)


class TestTimedeltaRolling:
    # GH3216
    @pytest.fixture
    def da(self) -> DataArray:
        # irregular and repeated time steps, and a gap longer than the windows
        minutes = [0, 10, 10, 10, 35, 60, 61, 90, 300, 301, 330, 361]
        time = pd.Timestamp("2000-01-01") + pd.to_timedelta(minutes, "min")
        rng = np.random.default_rng(0)
        data = rng.normal(size=(3, len(time)))
        data[0, [1, 4, 5, 8]] = np.nan
        data[1] = np.nan
        return DataArray(
            data, dims=("x", "time"), coords={"time": time}, attrs={"a": 1}, name="foo"
        )

    @pytest.mark.parametrize(
        "name", ["sum", "mean", "min", "max", "count", "std", "var"]
    )
    @pytest.mark.parametrize("window", ["1min", "30min", "1h", "10h"])
    @pytest.mark.parametrize("min_periods", [None, 1, 3])
    def test_pandas_compat(
        self,
        da: DataArray,
        name: str,
        window: str,
        min_periods: int | None,
        use_dask: bool,
    ) -> None:
        kwargs = {"ddof": 1} if name in ["std", "var"] else {}
        df = pd.DataFrame(da.values.T, index=da["time"].to_index())
        rolling = df.rolling(window, min_periods=min_periods)
        values = getattr(rolling, name)(**kwargs).to_numpy().T
        if name == "count":
            # pandas doesn't mask windows without any valid value by default
            values = np.where(values >= (min_periods or 1), values, np.nan)
        expected = da.copy(data=values)

        if use_dask:
            # includes chunks that are smaller than the windows
            da = da.chunk(x=2, time=(1, 2, 5, 4))
        rolling_obj = da.rolling(time=window, min_periods=min_periods)
        actual = getattr(rolling_obj, name)(**kwargs)
        assert actual.chunks == da.chunks
        assert_allclose(actual, expected)
        assert actual.name == da.name
        assert actual.attrs == da.attrs

        ds = da.to_dataset(name="a").assign(b=("y", [10, 20]))
        rolling_ds = ds.rolling(time=window, min_periods=min_periods)
        actual_ds = getattr(rolling_ds, name)(**kwargs)
        assert_identical(actual_ds["a"].variable, actual.variable)
        assert_equal(actual_ds["b"], ds["b"])

    @pytest.mark.parametrize("name", ["sum", "mean", "min", "max", "prod", "var"])
    @pytest.mark.parametrize(
        "calendar", [None, pytest.param("noleap", marks=requires_cftime)]
    )
    def test_vs_iter(self, name: str, calendar: str | None, use_dask: bool) -> None:
        # unlike in pandas, infinite values are not missing
        data = [1e16, 1.0, np.nan, 2.0, np.inf, 3.0, -np.inf, 4.0, 5.0, 6.0, 7.0]
        time = xr.date_range(
            "2001-02-25", periods=11, calendar=calendar or "standard", use_cftime=None
        )
        da = DataArray(data, coords={"time": time})
        windows = [window for _, window in da.rolling(time="3D")]
        assert [window.sizes["time"] for window in windows] == [1, 2] + [3] * 9
        with np.errstate(invalid="ignore"):
            expected = [getattr(window, name)("time").item() for window in windows]

        if use_dask:
            da = da.chunk(time=3)
        actual = getattr(da.rolling(time="3D"), name)()
        np.testing.assert_allclose(actual, expected)

    @requires_dask
    def test_lazy(self, da: DataArray) -> None:
        with raise_if_dask_computes():
            actual = da.chunk(time=2).rolling(time="1h").mean()
        # each window is reduced on its own, so the chunks don't matter
        assert_identical(actual.compute(), da.rolling(time="1h").mean())

    @pytest.mark.parametrize(
        "window",
        [
            timedelta(hours=1),
            np.timedelta64(1, "h"),
            pd.Timedelta(hours=1),
            pd.offsets.Hour(1),
            "60min",
            "h",
        ],
    )
    def test_window_types(self, da: DataArray, window: Any) -> None:
        expected = da.rolling(time="1h").sum()
        assert_identical(da.rolling(time=window).sum(), expected)
        assert_identical(da.rolling({"time": window}).sum(), expected)
        assert repr(da.rolling(time=window)) == (
            "DataArrayRolling [time->0 days 01:00:00]"
        )

    def test_timedelta_coord(self, da: DataArray) -> None:
        expected = da.rolling(time="1h").sum()
        lead_time = da["time"] - da["time"][0]
        actual = da.assign_coords(time=lead_time).rolling(time="1h").sum()
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        "window, expected", [("1ns", 1), ("1100ms", 2), ("1500ms", 2), ("2s", 2)]
    )
    def test_window_finer_than_coord(self, window: str, expected: int) -> None:
        time = np.arange(4).astype("datetime64[s]")
        da = DataArray(np.ones(4), coords={"time": time})
        assert da.rolling(time=window).count()[-1] == expected

    @pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[ns]"])
    @pytest.mark.parametrize(
        "days, expected",
        [
            (1, [1, 2, 3, 4]),
            (10950, [1, 3, 3, 4]),
            # longer than the largest timedelta64[ns]
            (180000, [1, 3, 6, 7]),
            (365000, [1, 3, 6, 10]),
        ],
    )
    def test_window_out_of_bounds(
        self, dtype: str, days: int, expected: list[int]
    ) -> None:
        # the first and last labels are the smallest and largest valid integers
        day = 86400 * 10**9
        ticks = np.array([-(2**63) + 1, -(2**63) + 366 * day, 0, 2**63 - 1])
        da = DataArray([1.0, 2.0, 3.0, 4.0], coords={"time": ticks.astype(dtype)})
        actual = da.rolling(time=timedelta(days=days)).sum()
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("name", ["count", "mean", "std"])
    @pytest.mark.parametrize("dims", [("time", "x"), ("x", "time"), ("x", "time", "y")])
    @pytest.mark.parametrize("batch_size", [1, 40])
    def test_batches(
        self,
        name: str,
        dims: tuple[str, ...],
        batch_size: int,
        use_dask: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sizes = {"time": 12, "x": 7, "y": 5}
        data = np.random.default_rng(0).normal(size=[sizes[dim] for dim in dims])
        time = pd.date_range("2000-01-01", periods=12, freq="25min")
        da = DataArray(data, dims=dims, coords={"time": time})
        chunked = da.chunk(time=5) if use_dask else da
        with monkeypatch.context() as m:
            m.setattr(rolling_timedelta, "_BATCH_SIZE", batch_size)
            # compute this first, as uninitialized memory could contain earlier results
            actual = getattr(chunked.rolling(time="1h"), name)().compute()
        assert_identical(actual, getattr(da.rolling(time="1h"), name)())

    @pytest.mark.parametrize(
        "dtype, expected",
        [(bool, "f8"), ("i2", "f8"), ("i8", "f8"), ("f4", "f4"), ("f8", "f8")],
    )
    @pytest.mark.parametrize("name", ["sum", "mean", "max", "std"])
    def test_dtype(
        self, da: DataArray, dtype: Any, expected: str, name: str, use_dask: bool
    ) -> None:
        da = (da.fillna(0) * 10).astype(dtype)
        if use_dask:
            da = da.chunk(time=5)
        actual = getattr(da.rolling(time="1h"), name)()
        assert actual.dtype == actual.compute().dtype == np.dtype(expected)

    def test_float16(self, da: DataArray, use_dask: bool) -> None:
        # the sum of each window is larger than the maximum of float16
        da = da.copy(data=np.full(da.shape, 40000, dtype="f2"))
        obj = da.chunk(time=5) if use_dask else da
        assert_identical(obj.rolling(time="10h").mean().compute(), da)

    def test_ddof(self) -> None:
        time = pd.date_range("2000-01-01", periods=4)
        da = DataArray([1.0, 2.0, 4.0, 8.0], coords={"time": time})
        actual = da.rolling(time="3D").var(ddof=2)
        expected = da.to_series().rolling("3D").var(ddof=2)
        np.testing.assert_allclose(actual, expected)

    @pytest.mark.parametrize("name", ["mean", "count"])
    def test_keep_attrs(self, da: DataArray, name: str) -> None:
        da.encoding = {"scale_factor": 10}
        for obj in (da, da.to_dataset(name="a").assign_attrs(b=2)):
            rolling_obj = obj.rolling(time="1h")
            assert getattr(rolling_obj, name)().attrs == obj.attrs
            assert getattr(rolling_obj, name)(keep_attrs=False).attrs == {}
            with set_options(keep_attrs=False):
                assert getattr(rolling_obj, name)().attrs == {}
        assert da.rolling(time="1h").max().encoding == {}

    @pytest.mark.parametrize(
        ["name", "kwarg"],
        [
            ("sum", "dim"),
            ("sum", "ddof"),
            ("mean", "min_count"),
            ("max", "min_count"),
            ("std", "min_count"),
        ],
    )
    def test_invalid_kwargs(
        self, da: DataArray, name: str, kwarg: str, use_dask: bool
    ) -> None:
        # without computing dask arrays
        da = da.chunk() if use_dask else da
        with pytest.raises(TypeError, match=f"unexpected keyword arguments: {kwarg}"):
            getattr(da.rolling(time="1h"), name)(**{kwarg: 1})

    @pytest.mark.parametrize("name", ["sum", "prod"])
    @pytest.mark.parametrize("min_count", [None, 0, 2, 4])
    @pytest.mark.parametrize("skipna", [None, True, False])
    @pytest.mark.parametrize("data", [[1.0, np.nan, 3.0, 4.0, np.nan], [1, 2, 3, 4, 5]])
    def test_min_count(
        self,
        name: str,
        min_count: int | None,
        skipna: bool | None,
        data: list[float],
        use_dask: bool,
    ) -> None:
        time = pd.date_range("2000-01-01", periods=5)
        da = DataArray(data, coords={"time": time})
        kwargs = {"min_count": min_count, "skipna": skipna}
        expected = [
            getattr(window, name)("time", **kwargs).item()
            for _, window in da.rolling(time="3D")
        ]

        if use_dask:
            da = da.chunk(time=2)
        actual = getattr(da.rolling(time="3D"), name)(**kwargs)
        np.testing.assert_array_equal(actual, expected)
        actual_ds = getattr(da.to_dataset(name="a").rolling(time="3D"), name)(**kwargs)
        assert_equal(actual_ds["a"].variable, actual.variable)

    def test_min_count_and_min_periods(self) -> None:
        # windows need enough valid values for both
        time = pd.date_range("2000-01-01", periods=4)
        da = DataArray([1.0, 2.0, 3.0, 4.0], coords={"time": time})
        nan = np.nan
        for min_periods, min_count, expected in [
            (1, 2, [nan, 3, 6, 9]),
            (3, 2, [nan, nan, 6, 9]),
            (2, 3, [nan, nan, 6, 9]),
        ]:
            rolling_obj = da.rolling(time="3D", min_periods=min_periods)
            np.testing.assert_array_equal(
                rolling_obj.sum(min_count=min_count), expected
            )

    def test_skipna(self) -> None:
        time = pd.date_range("2000-01-01", periods=4)
        da = DataArray([1.0, np.nan, 3.0, 4.0], coords={"time": time})
        rolling_obj = da.rolling(time="2D")
        np.testing.assert_array_equal(rolling_obj.sum(skipna=True), [1, 1, 3, 7])
        for skipna in [False, np.False_]:
            np.testing.assert_array_equal(
                rolling_obj.sum(skipna=skipna), [1, np.nan, np.nan, 7]
            )

    @pytest.mark.parametrize("size", [0, 1])
    def test_small(self, da: DataArray, size: int, use_dask: bool) -> None:
        da = da.isel(time=slice(size))
        if use_dask:
            da = da.chunk()
        assert_identical(da.rolling(time="1h").mean().compute(), da.compute())

    @pytest.mark.parametrize("window", ["0h", "-1h", np.timedelta64("NaT", "s")])
    def test_not_positive(self, da: DataArray, window: Any) -> None:
        with pytest.raises(ValueError, match="window must be > 0"):
            da.rolling(time=window)

    @pytest.mark.parametrize("window", ["5ME", "foo", "3", pd.offsets.MonthEnd(1)])
    def test_not_a_fixed_duration(self, da: DataArray, window: Any) -> None:
        with pytest.raises(ValueError, match=f"window {window!r} can't be converted"):
            da.rolling(time=window)

    def test_invalid_coord(self, da: DataArray) -> None:
        for obj in (da, da.to_dataset()):
            with pytest.raises(ValueError, match="to be sorted in increasing order"):
                obj.isel(time=slice(None, None, -1)).rolling(time="1h")
            with pytest.raises(TypeError, match="datetime-like coordinate along 'x'"):
                obj.rolling(x="1h")
        missing = da["time"].where(da["time"] != da["time"][-1])
        with pytest.raises(ValueError, match="without missing values"):
            da.assign_coords(time=missing).rolling(time="1h")

    def test_not_implemented(self, da: DataArray) -> None:
        with pytest.raises(NotImplementedError, match="along one dimension"):
            da.rolling(time="1h", x=2)
        with pytest.raises(NotImplementedError, match="center=True"):
            da.rolling(time="1h", center=True)
        rolling_obj = da.rolling(time="1h")
        with pytest.raises(NotImplementedError, match="median doesn't support"):
            rolling_obj.median()
        with pytest.raises(NotImplementedError, match="Iterate over the rolling"):
            rolling_obj.construct("window")
        with pytest.raises(NotImplementedError, match="Iterate over the rolling"):
            rolling_obj.reduce(np.nansum)
        with pytest.raises(NotImplementedError, match="dtype datetime64"):
            da["time"].rolling(time="1h").max()


@requires_numbagg
class TestDataArrayRollingExp:
    @pytest.mark.parametrize("dim", ["time", "x"])
    @pytest.mark.parametrize(
        "window_type, window",
        [["span", 5], ["alpha", 0.5], ["com", 0.5], ["halflife", 5]],
    )
    @pytest.mark.parametrize("func", ["mean", "sum", "var", "std"])
    def test_rolling_exp_runs(self, da_numpy, dim, window_type, window, func) -> None:
        da = da_numpy.where(da_numpy > 0.2)

        rolling_exp = da.rolling_exp(window_type=window_type, **{dim: window})
        result = getattr(rolling_exp, func)()
        assert isinstance(result, DataArray)

    @pytest.mark.parametrize("dim", ["time", "x"])
    @pytest.mark.parametrize(
        "window_type, window",
        [["span", 5], ["alpha", 0.5], ["com", 0.5], ["halflife", 5]],
    )
    def test_rolling_exp_mean_pandas(self, da_numpy, dim, window_type, window) -> None:
        da = da_numpy.isel(a=0).where(lambda x: x > 0.2)

        result = da.rolling_exp(window_type=window_type, **{dim: window}).mean()
        assert isinstance(result, DataArray)

        pandas_array = da.to_pandas()
        assert pandas_array.index.name == "time"
        if dim == "x":
            pandas_array = pandas_array.T
        expected = xr.DataArray(
            pandas_array.ewm(**{window_type: window}).mean()
        ).transpose(*da.dims)

        assert_allclose(expected.variable, result.variable)

    @pytest.mark.parametrize("func", ["mean", "sum"])
    def test_rolling_exp_keep_attrs(self, da_numpy, func) -> None:
        attrs = {"attrs": "da"}
        da_numpy.attrs = attrs

        # Equivalent of `da_numpy.rolling_exp(time=10).mean`
        rolling_exp_func = getattr(da_numpy.rolling_exp(time=10), func)

        # attrs are kept per default
        result = rolling_exp_func()
        assert result.attrs == attrs

        # discard attrs
        result = rolling_exp_func(keep_attrs=False)
        assert result.attrs == {}

        # test discard attrs using global option
        with set_options(keep_attrs=False):
            result = rolling_exp_func()
        assert result.attrs == {}

        # keyword takes precedence over global option
        with set_options(keep_attrs=False):
            result = rolling_exp_func(keep_attrs=True)
        assert result.attrs == attrs

        with set_options(keep_attrs=True):
            result = rolling_exp_func(keep_attrs=False)
        assert result.attrs == {}

        with pytest.warns(
            UserWarning,
            match="Passing ``keep_attrs`` to ``rolling_exp`` has no effect.",
        ):
            da_numpy.rolling_exp(time=10, keep_attrs=True)


class TestDatasetRolling:
    @pytest.mark.parametrize(
        "funcname, argument",
        [
            ("reduce", (np.mean,)),
            ("mean", ()),
            ("construct", ("window_dim",)),
            ("count", ()),
        ],
    )
    def test_rolling_keep_attrs(self, funcname, argument) -> None:
        global_attrs = {"units": "test", "long_name": "testing"}
        da_attrs = {"da_attr": "test"}
        da_not_rolled_attrs = {"da_not_rolled_attr": "test"}

        data = np.linspace(10, 15, 100)
        coords = np.linspace(1, 10, 100)

        ds = Dataset(
            data_vars={"da": ("coord", data), "da_not_rolled": ("no_coord", data)},
            coords={"coord": coords},
            attrs=global_attrs,
        )
        ds.da.attrs = da_attrs
        ds.da_not_rolled.attrs = da_not_rolled_attrs

        # attrs are kept by default
        func = getattr(ds.rolling(dim={"coord": 5}), funcname)
        result = func(*argument)
        assert result.attrs == global_attrs
        assert result.da.attrs == da_attrs
        assert result.da_not_rolled.attrs == da_not_rolled_attrs
        assert result.da.name == "da"
        assert result.da_not_rolled.name == "da_not_rolled"

        # discard attrs
        func = getattr(ds.rolling(dim={"coord": 5}), funcname)
        result = func(*argument, keep_attrs=False)
        assert result.attrs == {}
        assert result.da.attrs == {}
        assert result.da_not_rolled.attrs == {}
        assert result.da.name == "da"
        assert result.da_not_rolled.name == "da_not_rolled"

        # test discard attrs using global option
        func = getattr(ds.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=False):
            result = func(*argument)

        assert result.attrs == {}
        assert result.da.attrs == {}
        assert result.da_not_rolled.attrs == {}
        assert result.da.name == "da"
        assert result.da_not_rolled.name == "da_not_rolled"

        # keyword takes precedence over global option
        func = getattr(ds.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=False):
            result = func(*argument, keep_attrs=True)

        assert result.attrs == global_attrs
        assert result.da.attrs == da_attrs
        assert result.da_not_rolled.attrs == da_not_rolled_attrs
        assert result.da.name == "da"
        assert result.da_not_rolled.name == "da_not_rolled"

        func = getattr(ds.rolling(dim={"coord": 5}), funcname)
        with set_options(keep_attrs=True):
            result = func(*argument, keep_attrs=False)

        assert result.attrs == {}
        assert result.da.attrs == {}
        assert result.da_not_rolled.attrs == {}
        assert result.da.name == "da"
        assert result.da_not_rolled.name == "da_not_rolled"

    def test_rolling_properties(self, ds) -> None:
        # catching invalid args
        with pytest.raises(ValueError, match="window must be > 0"):
            ds.rolling(time=-2)
        with pytest.raises(ValueError, match="min_periods must be greater than zero"):
            ds.rolling(time=2, min_periods=0)
        with pytest.raises(KeyError, match="time2"):
            ds.rolling(time2=2)
        with pytest.raises(
            KeyError,
            match=r"\('foo',\) not found in Dataset dimensions",
        ):
            ds.rolling(foo=2)

    @requires_dask
    def test_rolling_construct_automatic_rechunk(self):
        da = dask_array_api

        # Construct dataset with chunk size of (400, 400, 1) or 1.22 MiB
        array = DataArray(
            dims=["latitude", "longitude", "time"],
            data=da.random.random((400, 400, 400), chunks=(-1, -1, 1)),
            name="foo",
        )

        for obj in [array, array.to_dataset()]:
            # Dataset now has chunks of size (400, 400, 100 100) or 11.92 GiB
            rechunked = obj.rolling(time=100, center=True).construct(
                "window",
                sliding_window_view_kwargs=dict(
                    automatic_rechunk=True, writeable=False
                ),
            )
            not_rechunked = obj.rolling(time=100, center=True).construct(
                "window",
                sliding_window_view_kwargs=dict(
                    automatic_rechunk=False, writeable=True
                ),
            )
            assert rechunked.chunksizes != not_rechunked.chunksizes

            roller = obj.isel(time=slice(30)).rolling(time=10, center=True)
            one = roller.reduce(
                np.sum, sliding_window_view_kwargs=dict(automatic_rechunk=True)
            )
            two = roller.reduce(
                np.sum, sliding_window_view_kwargs=dict(automatic_rechunk=False)
            )
            assert_identical(one, two)

    @requires_bottleneck
    @pytest.mark.parametrize(
        "name", ("sum", "mean", "std", "var", "min", "max", "median")
    )
    @pytest.mark.parametrize("center", (True, False, None))
    @pytest.mark.parametrize("min_periods", (1, None))
    @pytest.mark.parametrize("key", ("z1", "z2"))
    def test_rolling_wrapped_bottleneck(
        self, ds_numpy, name, center, min_periods, key, compute_backend
    ) -> None:
        import bottleneck as bn

        # Test all bottleneck functions
        rolling_obj = ds_numpy.rolling(time=7, min_periods=min_periods)

        func_name = f"move_{name}"
        actual = getattr(rolling_obj, name)()
        if key == "z1":  # z1 does not depend on 'Time' axis. Stored as it is.
            expected = ds_numpy[key]
        elif key == "z2":
            expected = getattr(bn, func_name)(
                ds_numpy[key].values, window=7, axis=0, min_count=min_periods
            )
        else:
            raise ValueError
        np.testing.assert_allclose(actual[key].values, expected)

        # Test center
        rolling_obj = ds_numpy.rolling(time=7, center=center)
        actual = getattr(rolling_obj, name)()["time"]
        assert_allclose(actual, ds_numpy["time"])

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1, 2, 3))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    def test_rolling_pandas_compat(self, center, window, min_periods) -> None:
        df = pd.DataFrame(
            {
                "x": np.random.randn(20),
                "y": np.random.randn(20),
                "time": np.linspace(0, 1, 20),
            }
        )
        ds = Dataset.from_dataframe(df)

        if min_periods is not None and window < min_periods:
            min_periods = window

        df_rolling = df.rolling(window, center=center, min_periods=min_periods).mean()
        ds_rolling = ds.rolling(
            index=window, center=center, min_periods=min_periods
        ).mean()

        np.testing.assert_allclose(
            np.asarray(df_rolling["x"].values), ds_rolling["x"].values
        )
        np.testing.assert_allclose(df_rolling.index, ds_rolling["index"])

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    def test_rolling_construct(self, center: bool, window: int) -> None:
        df = pd.DataFrame(
            {
                "x": np.random.randn(20),
                "y": np.random.randn(20),
                "time": np.linspace(0, 1, 20),
            }
        )

        ds = Dataset.from_dataframe(df)
        df_rolling = df.rolling(window, center=center, min_periods=1).mean()
        ds_rolling = ds.rolling(index=window, center=center)

        ds_rolling_mean = ds_rolling.construct("window").mean("window")
        np.testing.assert_allclose(
            np.asarray(df_rolling["x"].values), ds_rolling_mean["x"].values
        )
        np.testing.assert_allclose(df_rolling.index, ds_rolling_mean["index"])

        # with fill_value
        ds_rolling_mean = ds_rolling.construct("window", stride=2, fill_value=0.0).mean(
            "window"
        )
        assert (ds_rolling_mean.isnull().sum() == 0).to_dataarray(dim="vars").all()
        assert (ds_rolling_mean["x"] == 0.0).sum() >= 0

    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("window", (1, 2, 3, 4))
    def test_rolling_construct_stride(self, center: bool, window: int) -> None:
        df = pd.DataFrame(
            {
                "x": np.random.randn(20),
                "y": np.random.randn(20),
                "time": np.linspace(0, 1, 20),
            }
        )
        ds = Dataset.from_dataframe(df)
        df_rolling_mean = df.rolling(window, center=center, min_periods=1).mean()

        # With an index (dimension coordinate)
        ds_rolling = ds.rolling(index=window, center=center)
        ds_rolling_mean = ds_rolling.construct("w", stride=2).mean("w")
        np.testing.assert_allclose(
            np.asarray(df_rolling_mean["x"][::2].values), ds_rolling_mean["x"].values
        )
        np.testing.assert_allclose(df_rolling_mean.index[::2], ds_rolling_mean["index"])

        # Without index (https://github.com/pydata/xarray/issues/7021)
        ds2 = ds.drop_vars("index")
        ds2_rolling = ds2.rolling(index=window, center=center)
        ds2_rolling_mean = ds2_rolling.construct("w", stride=2).mean("w")
        np.testing.assert_allclose(
            np.asarray(df_rolling_mean["x"][::2].values), ds2_rolling_mean["x"].values
        )

        # Mixed coordinates, indexes and 2D coordinates
        ds3 = xr.Dataset(
            {"x": ("t", range(20)), "x2": ("y", range(5))},
            {
                "t": range(20),
                "y": ("y", range(5)),
                "t2": ("t", range(20)),
                "y2": ("y", range(5)),
                "yt": (["t", "y"], np.ones((20, 5))),
            },
        )
        ds3_rolling = ds3.rolling(t=window, center=center)
        ds3_rolling_mean = ds3_rolling.construct("w", stride=2).mean("w")
        for coord in ds3.coords:
            assert coord in ds3_rolling_mean.coords

    @pytest.mark.slow
    @pytest.mark.parametrize("ds", (1, 2), indirect=True)
    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1, 2, 3))
    @pytest.mark.parametrize(
        "name, window",
        [
            pytest.param(
                name,
                window,
                marks=pytest.mark.skip(
                    reason="std with window == 1 is unstable in bottleneck"
                )
                if name == "std" and window == 1
                else (),
            )
            for name in ("sum", "mean", "std", "var", "min", "max", "median")
            for window in (1, 2, 3, 4)
        ],
    )
    def test_rolling_reduce(self, ds, center, min_periods, window, name) -> None:
        if min_periods is not None and window < min_periods:
            min_periods = window

        rolling_obj = ds.rolling(time=window, center=center, min_periods=min_periods)

        # add nan prefix to numpy methods to get similar behavior as bottleneck
        actual = rolling_obj.reduce(getattr(np, f"nan{name}"))
        expected = getattr(rolling_obj, name)()
        assert_allclose(actual, expected)
        assert ds.sizes == actual.sizes
        # make sure the order of data_var are not changed.
        assert list(ds.data_vars.keys()) == list(actual.data_vars.keys())

        # Make sure the dimension order is restored
        for key, src_var in ds.data_vars.items():
            assert src_var.dims == actual[key].dims

    @pytest.mark.parametrize("ds", (2,), indirect=True)
    @pytest.mark.parametrize("center", (True, False))
    @pytest.mark.parametrize("min_periods", (None, 1))
    @pytest.mark.parametrize("name", ("sum", "max"))
    def test_ndrolling_reduce(self, ds, center, min_periods, name, use_dask) -> None:
        if use_dask:
            ds = ds.chunk({"x": 4})

        rolling_obj = ds.rolling(time=4, x=3, center=center, min_periods=min_periods)

        actual = getattr(rolling_obj, name)()
        expected = getattr(
            getattr(
                ds.rolling(time=4, center=center, min_periods=min_periods), name
            )().rolling(x=3, center=center, min_periods=min_periods),
            name,
        )()
        assert_allclose(actual, expected)
        assert actual.sizes == expected.sizes

        # Do it in the opposite order
        expected = getattr(
            getattr(
                ds.rolling(x=3, center=center, min_periods=min_periods), name
            )().rolling(time=4, center=center, min_periods=min_periods),
            name,
        )()

        assert_allclose(actual, expected)
        assert actual.sizes == expected.sizes

    @pytest.mark.parametrize("center", (True, False, (True, False)))
    @pytest.mark.parametrize("fill_value", (np.nan, 0.0))
    def test_ndrolling_construct(self, center, fill_value, use_dask) -> None:
        da = DataArray(
            np.arange(5 * 6 * 7).reshape(5, 6, 7).astype(float),
            dims=["x", "y", "z"],
            coords={"x": ["a", "b", "c", "d", "e"], "y": np.arange(6)},
        )
        ds = xr.Dataset({"da": da})
        if use_dask:
            ds = ds.chunk({"x": 4})

        actual = ds.rolling(x=3, z=2, center=center).construct(
            x="x1", z="z1", fill_value=fill_value
        )
        if not isinstance(center, tuple):
            center = (center, center)
        expected = (
            ds.rolling(x=3, center=center[0])
            .construct(x="x1", fill_value=fill_value)
            .rolling(z=2, center=center[1])
            .construct(z="z1", fill_value=fill_value)
        )
        assert_allclose(actual, expected)

    @requires_dask
    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("ds", (2,), indirect=True)
    @pytest.mark.parametrize("name", ("mean", "max"))
    def test_raise_no_warning_dask_rolling_assert_close(self, ds, name) -> None:
        """Test that no warning is raised by assert_allclose on rolling dask data.

        This is a puzzle — I can't easily find the source of the warning. It
        requires `assert_allclose` to be run, for the `ds` param to be 2, and is
        different for `mean` and `max`. `sum` raises no warning.
        """
        ds = ds.chunk({"x": 4})

        rolling_obj = ds.rolling(time=4, x=3)

        actual = getattr(rolling_obj, name)()
        expected = getattr(getattr(ds.rolling(time=4), name)().rolling(x=3), name)()
        assert_allclose(actual, expected)

    @pytest.mark.parametrize("func", ["mean", "sum", "std"])
    def test_rolling_keepdims_warns(self, func) -> None:
        ds = Dataset({"da": ("x", np.arange(10))})
        with pytest.warns(
            FutureWarning,
            match="Passing the 'keepdims' kwarg to reduction is not supported and will be ignored.",
        ):
            getattr(ds.rolling(x=3), func)(keepdims=True)


@requires_numbagg
class TestDatasetRollingExp:
    def test_rolling_exp(self, ds) -> None:
        result = ds.rolling_exp(time=10, window_type="span").mean()
        assert isinstance(result, Dataset)

    def test_rolling_exp_keep_attrs(self, ds_numpy) -> None:
        attrs_global = {"attrs": "global"}
        attrs_z1 = {"attr": "z1"}

        ds_numpy.attrs = attrs_global
        ds_numpy.z1.attrs = attrs_z1

        # attrs are kept per default
        result = ds_numpy.rolling_exp(time=10).mean()
        assert result.attrs == attrs_global
        assert result.z1.attrs == attrs_z1

        # discard attrs
        result = ds_numpy.rolling_exp(time=10).mean(keep_attrs=False)
        assert result.attrs == {}
        # TODO: from #8114 — this arguably should be empty, but `apply_ufunc` doesn't do
        # that at the moment. We should change in `apply_func` rather than
        # special-case it here.
        #
        # assert result.z1.attrs == {}

        # test discard attrs using global option
        with set_options(keep_attrs=False):
            result = ds_numpy.rolling_exp(time=10).mean()
        assert result.attrs == {}
        # See above
        # assert result.z1.attrs == {}

        # keyword takes precedence over global option
        with set_options(keep_attrs=False):
            result = ds_numpy.rolling_exp(time=10).mean(keep_attrs=True)
        assert result.attrs == attrs_global
        assert result.z1.attrs == attrs_z1

        with set_options(keep_attrs=True):
            result = ds_numpy.rolling_exp(time=10).mean(keep_attrs=False)
        assert result.attrs == {}
        # See above
        # assert result.z1.attrs == {}

        with pytest.warns(
            UserWarning,
            match="Passing ``keep_attrs`` to ``rolling_exp`` has no effect.",
        ):
            ds_numpy.rolling_exp(time=10, keep_attrs=True)
