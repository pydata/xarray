from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import xarray as xr
from xarray import DataArray, Dataset, open_dataset
from xarray.tests import (
    assert_array_equal,
    assert_identical,
    dask_array_api,
    requires_cftime,
    requires_dask,
    requires_h5netcdf,
    requires_netCDF4,
    requires_scipy,
)

if TYPE_CHECKING:
    from xarray.backends.api import T_NetcdfEngine

FORMATS = [
    pytest.param(
        {"engine": "netcdf4", "format": "NETCDF4"},
        marks=requires_netCDF4,
        id="netcdf4-NETCDF4",
    ),
    pytest.param(
        {"engine": "netcdf4", "format": "NETCDF4_CLASSIC"},
        marks=requires_netCDF4,
        id="netcdf4-NETCDF4_CLASSIC",
    ),
    pytest.param(
        {"engine": "netcdf4", "format": "NETCDF3_CLASSIC"},
        marks=requires_netCDF4,
        id="netcdf4-NETCDF3_CLASSIC",
    ),
    pytest.param(
        {"engine": "h5netcdf", "format": "NETCDF4"},
        marks=requires_h5netcdf,
        id="h5netcdf-NETCDF4",
    ),
    pytest.param(
        {"engine": "scipy", "format": "NETCDF3_64BIT"},
        marks=requires_scipy,
        id="scipy-NETCDF3_64BIT",
    ),
]
GROUP_ENGINES = [
    pytest.param("netcdf4", marks=requires_netCDF4),
    pytest.param("h5netcdf", marks=requires_h5netcdf),
]

DATES = np.array(
    ["2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04"], dtype="datetime64[ns]"
)


@pytest.fixture(params=FORMATS)
def netcdf_kwargs(request: pytest.FixtureRequest) -> dict[str, Any]:
    return request.param


def open_raw(path: Path, engine: T_NetcdfEngine) -> Dataset:
    with open_dataset(path, engine=engine, decode_cf=False) as ds:
        return ds.load()


@pytest.mark.parametrize("compute", [True, pytest.param(False, marks=requires_dask)])
def test_write_region(
    tmp_path: Path, netcdf_kwargs: dict[str, Any], use_dask: bool, compute: bool
) -> None:
    zeros = Dataset({"u": ("x", np.zeros(10)), "v": (("y", "x"), np.zeros((2, 10)))})
    expected = Dataset(
        {"u": ("x", np.arange(10.0)), "v": (("y", "x"), np.arange(20.0).reshape(2, 10))}
    )
    path = tmp_path / "out.nc"
    zeros.to_netcdf(path, **netcdf_kwargs)

    if use_dask:
        expected = expected.chunk(x=2)
    for start in range(0, 10, 5):
        region = {"x": slice(start, start + 5)}
        delayed = expected.isel(region).to_netcdf(
            path, mode="a", region=region, compute=compute, **netcdf_kwargs
        )
        if delayed is not None:
            delayed.compute()

    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_identical(actual, expected)


@requires_dask
@requires_netCDF4
def test_write_region_after_template(tmp_path: Path) -> None:
    # The workflow of GH11012: write the metadata first, then fill in the values.
    path = tmp_path / "out.nc"
    template = Dataset(
        {"foo": ("time", dask_array_api.zeros(4, dtype="f4", chunks=2))},
        coords={"time": DATES},
        attrs={"title": "original"},
    )
    with xr.set_options(warn_for_unclosed_files=False):
        template.to_netcdf(path, engine="netcdf4", compute=False)

    for i in range(4):
        step = Dataset(
            {"foo": ("time", np.array([i], dtype="f4"))}, coords={"time": DATES[[i]]}
        )
        step.to_netcdf(path, engine="netcdf4", mode="a", region="auto")

    import netCDF4 as nc4

    with nc4.Dataset(path) as f:
        assert_array_equal(f["foo"][:], [0.0, 1.0, 2.0, 3.0])
        assert f.title == "original"
    with open_dataset(path, engine="netcdf4") as actual:
        assert_array_equal(actual["time"], DATES)


@pytest.mark.parametrize(
    "values, encoding",
    [
        pytest.param(
            [1.23, np.nan, -4.56, 7.0],
            {"dtype": "int16", "scale_factor": 0.1, "add_offset": 5, "_FillValue": -99},
            id="packed",
        ),
        pytest.param(
            np.array([0, 100, 200, 255], dtype="u1"),
            {"dtype": "i1", "_Unsigned": "true", "_FillValue": np.int8(-2)},
            id="unsigned",
        ),
        pytest.param([1.1, 2.2, np.nan, 4.4], {"dtype": "float32"}, id="float32"),
        pytest.param([True, False, True, False], {}, id="bool"),
        pytest.param(
            DATES,
            {"units": "hours since 1999-12-31 12:00", "dtype": "int32"},
            id="datetime",
        ),
        pytest.param(
            DATES,
            {"units": "days since 1900-01-01", "calendar": "noleap", "dtype": "f8"},
            id="calendar",
        ),
        pytest.param(
            DATES - DATES[0], {"units": "hours", "dtype": "int32"}, id="timedelta"
        ),
        pytest.param(np.array(["a", "bcd", "", "ef"]), {}, id="string"),
        pytest.param(np.array([b"a", b"bcd", b"", b"ef"]), {}, id="bytes"),
    ],
)
def test_write_region_encoding(
    tmp_path: Path,
    netcdf_kwargs: dict[str, Any],
    use_dask: bool,
    values: Any,
    encoding: dict[str, Any],
) -> None:
    values = np.asarray(values)
    full = Dataset({"u": ("x", values)})
    save_kwargs = {"encoding": {"u": encoding}, **netcdf_kwargs}
    full.to_netcdf(tmp_path / "expected.nc", **save_kwargs)

    # start from a file with the same encoding and other values
    path = tmp_path / "out.nc"
    Dataset({"u": ("x", values[[1, 1, 1, 1]])}).to_netcdf(path, **save_kwargs)
    for region in [{"x": slice(1)}, {"x": slice(1, 4)}]:
        part = full.isel(region)
        if values.dtype.kind in "US":
            # the parts have a shorter string dtype than the existing variable
            part = Dataset({"u": ("x", np.array(values[region["x"]].tolist()))})
        if use_dask:
            part = part.chunk(x=2)
        part.to_netcdf(path, mode="a", region=region, **netcdf_kwargs)

    engine = netcdf_kwargs["engine"]
    assert_identical(open_raw(path, engine), open_raw(tmp_path / "expected.nc", engine))


@requires_h5netcdf
def test_write_region_h5netcdf_classic(tmp_path: Path) -> None:
    kwargs: dict[str, Any] = {"engine": "h5netcdf", "format": "NETCDF4_CLASSIC"}
    path = tmp_path / "out.nc"
    original = Dataset({"u": ("x", np.zeros(4)), "s": ("x", np.array(list("abcd")))})
    original.to_netcdf(path, **kwargs)
    new = Dataset({"u": ("x", [1.0]), "s": ("x", ["z"])})
    region = {"x": slice(1, 2)}
    with pytest.raises(NotImplementedError, match="string variable 's'"):
        new.to_netcdf(path, engine="h5netcdf", mode="a", region=region)
    new[["u"]].to_netcdf(path, engine="h5netcdf", mode="a", region=region)
    with open_dataset(path, engine="h5netcdf") as actual:
        assert_array_equal(actual["u"], [0, 1, 0, 0])
        assert_array_equal(actual["s"], original["s"])


@requires_cftime
def test_write_region_cftime(tmp_path: Path, netcdf_kwargs: dict[str, Any]) -> None:
    times = xr.date_range("2000-02-28", periods=4, calendar="360_day", use_cftime=True)
    full = Dataset({"t": ("x", times.values)})
    path = tmp_path / "out.nc"
    full.isel(x=[0, 0, 0, 0]).to_netcdf(path, **netcdf_kwargs)
    region = {"x": slice(1, 4)}
    full.isel(region).to_netcdf(path, mode="a", region=region, **netcdf_kwargs)
    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_identical(actual, full)


def test_write_region_time_bounds(
    tmp_path: Path, netcdf_kwargs: dict[str, Any]
) -> None:
    # bounds variables do not have their own units in the file
    bounds = np.stack([DATES, DATES + np.timedelta64(1, "D")], axis=1)
    full = Dataset(
        {"time_bnds": (("time", "nv"), bounds)},
        coords={"time": ("time", DATES, {"bounds": "time_bnds"})},
    )
    full["time"].encoding["units"] = "hours since 1990-01-01"
    path = tmp_path / "out.nc"
    full.assign(time_bnds=full["time_bnds"].isel(time=[0, 0, 0, 0]).variable).to_netcdf(
        path, **netcdf_kwargs
    )
    part = full.isel(time=slice(2, 4)).drop_encoding()
    part.to_netcdf(path, mode="a", region="auto", **netcdf_kwargs)
    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_array_equal(actual["time_bnds"][:, 0], DATES[[0, 0, 2, 3]])


def test_write_region_preserves_metadata(
    tmp_path: Path, netcdf_kwargs: dict[str, Any]
) -> None:
    original = Dataset(
        {"u": ("x", np.zeros(4), {"variable": "original"})},
        coords={"x": ("x", [1, 2, 3, 4], {"coord": "original"})},
        attrs={"global": "original"},
    )
    modified = Dataset(
        {"u": ("x", np.ones(4), {"variable": "modified"})},
        coords={"x": ("x", [5, 6, 7, 8], {"coord": "modified"})},
        attrs={"global": "modified"},
    )
    path = tmp_path / "out.nc"
    original.to_netcdf(path, **netcdf_kwargs)
    modified.to_netcdf(path, mode="a", region={"x": slice(None)}, **netcdf_kwargs)
    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_identical(actual, original.assign(u=original["u"] + 1))


def test_write_region_transposes(tmp_path: Path, netcdf_kwargs: dict[str, Any]) -> None:
    full = Dataset({"u": (("x", "y"), np.arange(12.0).reshape(3, 4))})
    path = tmp_path / "out.nc"
    (full * 0).to_netcdf(path, **netcdf_kwargs)
    region = {"y": slice(-2, None), "x": slice(1, 3)}
    full.isel(region).transpose("y", "x").to_netcdf(
        path, mode="a", region=region, **netcdf_kwargs
    )
    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_array_equal(actual["u"], [[0, 0, 0, 0], [0, 0, 6, 7], [0, 0, 10, 11]])


def test_write_region_unlimited_dim(
    tmp_path: Path, netcdf_kwargs: dict[str, Any]
) -> None:
    path = tmp_path / "out.nc"
    ds = Dataset({"u": ("x", np.zeros(3))})
    ds.to_netcdf(path, unlimited_dims=["x"], **netcdf_kwargs)
    part = Dataset({"u": ("x", [1.0, 2.0])})
    part.to_netcdf(path, mode="a", region={"x": slice(1, 3)}, **netcdf_kwargs)
    # a region outside of the current size does not grow the dimension
    with pytest.raises(ValueError, match="the region to write has shape"):
        part.to_netcdf(path, mode="a", region={"x": slice(3, 5)}, **netcdf_kwargs)
    with open_dataset(path, engine=netcdf_kwargs["engine"]) as actual:
        assert_array_equal(actual["u"], [0.0, 1.0, 2.0])


@requires_netCDF4
def test_write_region_scalar(tmp_path: Path) -> None:
    path = tmp_path / "out.nc"
    Dataset({"u": 0}).to_netcdf(path)
    Dataset({"u": 1}).to_netcdf(path, mode="a", region={})
    with open_dataset(path) as actual:
        assert_identical(actual, Dataset({"u": 1}))


@requires_netCDF4
def test_write_region_dataarray(tmp_path: Path) -> None:
    path = tmp_path / "out.nc"
    DataArray([0, 0, 0], dims="x").to_netcdf(path)
    DataArray([1, 2], dims="x").to_netcdf(path, mode="a", region={"x": slice(1, 3)})
    with xr.open_dataarray(path) as actual:
        assert_array_equal(actual, [0, 1, 2])


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("h5netcdf", marks=requires_h5netcdf),
        pytest.param("scipy", marks=requires_scipy),
    ],
)
def test_write_region_file_object(engine: Literal["h5netcdf", "scipy"]) -> None:
    file = BytesIO()
    Dataset({"u": ("x", [0, 0, 0])}).to_netcdf(file, engine=engine)
    Dataset({"u": ("x", [1, 2])}).to_netcdf(
        file, engine=engine, mode="a", region={"x": slice(1, 3)}
    )
    with open_dataset(file, engine=engine) as actual:
        assert_array_equal(actual["u"], [0, 1, 2])


@pytest.mark.parametrize("engine", GROUP_ENGINES)
def test_write_region_group(
    tmp_path: Path, engine: Literal["netcdf4", "h5netcdf"]
) -> None:
    path = tmp_path / "out.nc"
    zeros = Dataset({"u": ("x", [0, 0, 0])})
    ones = Dataset({"u": ("x", [1])})
    region = {"x": slice(1)}
    zeros.to_netcdf(path, engine=engine)
    zeros.to_netcdf(path, engine=engine, mode="a", group="a/b")
    ones.to_netcdf(path, engine=engine, mode="a", group="a/b", region=region)

    with pytest.raises(OSError, match="group not found"):
        ones.to_netcdf(path, engine=engine, mode="a", group="a/c", region=region)

    tree = xr.load_datatree(path, engine=engine)
    assert set(tree.groups) == {"/", "/a", "/a/b"}
    assert_array_equal(tree["/u"], [0, 0, 0])
    assert_array_equal(tree["/a/b/u"], [1, 0, 0])


def test_write_region_missing_file(
    tmp_path: Path, netcdf_kwargs: dict[str, Any]
) -> None:
    path = tmp_path / "missing.nc"
    with pytest.raises(FileNotFoundError, match="requires an existing file"):
        Dataset({"u": ("x", [1])}).to_netcdf(
            path, mode="a", region={"x": slice(1)}, **netcdf_kwargs
        )
    assert not path.exists()


REGION = {"x": slice(2)}


@pytest.mark.parametrize(
    "ds, kwargs, error, match",
    [
        pytest.param({}, {"mode": "w"}, ValueError, "must be 'a'", id="mode"),
        pytest.param(
            {}, {"encoding": {"u": {"dtype": "i2"}}}, ValueError, "encoding", id="enc"
        ),
        pytest.param({}, {"unlimited_dims": ["x"]}, ValueError, "unlimited", id="unl"),
        pytest.param({}, {"region": slice(2)}, TypeError, "must be a dict", id="dict"),
        pytest.param(
            {}, {"region": {"x": [0, 1]}}, TypeError, "must be slice objects", id="list"
        ),
        pytest.param(
            {}, {"region": {"x": slice(0, 4, 2)}}, ValueError, "step on all", id="step"
        ),
        pytest.param(
            {}, {"region": {"y": slice(2)}}, ValueError, "all keys in", id="dim"
        ),
        pytest.param(
            {}, {"region": {"x": slice(3)}}, ValueError, "has shape (3,)", id="size"
        ),
        pytest.param({"s": 1}, {}, ValueError, ".drop_vars(['s'])", id="scalar"),
        pytest.param(
            {"new": ("x", [1, 2])}, {}, ValueError, "non-pre-existing", id="new"
        ),
        pytest.param(
            {"v": (("x", "y"), [[1], [2]])}, {}, ValueError, "dimension names", id="nd"
        ),
        pytest.param({"v": ("x", DATES[:2])}, {}, ValueError, "time units", id="units"),
        pytest.param(
            {"t": ("x", DATES[:2] + np.timedelta64(1, "h"))},
            {},
            ValueError,
            "cannot be represented",
            id="time",
        ),
        pytest.param(
            {"s1": ("x", np.array([b"abcd", b"a"]))}, {}, ValueError, "too long", id="s"
        ),
        pytest.param({"s1": ("x", [1, 2])}, {}, ValueError, "with dtype", id="char"),
        pytest.param({"i": ("x", [1, 2**20])}, {}, ValueError, "do not fit", id="int"),
    ],
)
@pytest.mark.filterwarnings("ignore:Times can't be serialized faithfully")
def test_write_region_errors(
    tmp_path: Path,
    netcdf_kwargs: dict[str, Any],
    ds: dict[str, Any],
    kwargs: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    path = tmp_path / "out.nc"
    original = Dataset(
        {
            "u": ("x", np.zeros(4)),
            "v": ("x", np.zeros(4)),
            "t": ("x", DATES, {}, {"units": "days since 2000-01-01", "dtype": "i4"}),
            "i": ("x", np.zeros(4, dtype="i2")),
            "s1": ("x", np.array([b"abc", b"a", b"b", b"c"])),
        }
    )
    original.to_netcdf(path, **netcdf_kwargs)
    before = open_raw(path, netcdf_kwargs["engine"])

    # "u" is valid, but must not be written if another variable is not
    new = Dataset({"u": ("x", [1.0, 2.0]), **ds})
    with pytest.raises(error, match=re.escape(match)):
        new.to_netcdf(
            path, **{"mode": "a", "region": REGION, **netcdf_kwargs, **kwargs}
        )

    assert_identical(open_raw(path, netcdf_kwargs["engine"]), before)


@requires_scipy
def test_write_region_in_memory() -> None:
    with pytest.raises(ValueError, match="path of an existing file"):
        Dataset({"u": ("x", [1])}).to_netcdf(mode="a", region="auto")


@requires_netCDF4
def test_write_region_auto(tmp_path: Path) -> None:
    path = tmp_path / "out.nc"
    coords = {"x": [10, 20, 30, 40]}
    Dataset({"u": ("x", [0, 0, 0, 0])}, coords=coords).to_netcdf(path)
    new = Dataset({"u": ("x", [1, 2, 3, 4])}, coords=coords)

    new.isel(x=slice(1, 3)).to_netcdf(path, mode="a", region={"x": "auto"})
    with open_dataset(path) as actual:
        assert_array_equal(actual["u"], [0, 2, 3, 0])

    with pytest.raises(ValueError, match="non-contiguous"):
        new.isel(x=[0, 2]).to_netcdf(path, mode="a", region="auto")
    with pytest.raises(KeyError, match="Not all values of coordinate 'x'"):
        new.assign_coords(x=[1, 2, 3, 4]).to_netcdf(path, mode="a", region="auto")
