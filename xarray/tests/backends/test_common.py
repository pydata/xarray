from __future__ import annotations

import io
import pickle
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

import xarray as xr
from xarray.backends import file_manager
from xarray.backends.common import (
    ArrayWriter,
    _AbortableTarget,
    _infer_dtype,
    _WriteGate,
    robust_getitem,
)
from xarray.tests import (
    dask_array_api,
    requires_dask,
    requires_h5netcdf,
    requires_netCDF4,
    requires_pydap,
    requires_scipy,
    requires_zarr,
)


class DummyFailure(Exception):
    pass


class DummyArray:
    def __init__(self, failures):
        self.failures = failures

    def __getitem__(self, key):
        if self.failures:
            self.failures -= 1
            raise DummyFailure
        return "success"


def test_robust_getitem() -> None:
    array = DummyArray(failures=2)
    with pytest.raises(DummyFailure):
        array[...]
    result = robust_getitem(array, ..., catch=DummyFailure, initial_delay=1)
    assert result == "success"

    array = DummyArray(failures=3)
    with pytest.raises(DummyFailure):
        robust_getitem(array, ..., catch=DummyFailure, initial_delay=1, max_retries=2)


@pytest.mark.parametrize(
    "data",
    [
        np.array([["ab", "cdef", b"X"], [1, 2, "c"]], dtype=object),
        np.array([["x", 1], ["y", 2]], dtype="object"),
    ],
)
def test_infer_dtype_error_on_mixed_types(data):
    with pytest.raises(ValueError, match="unable to infer dtype on variable"):
        _infer_dtype(data, "test")


@requires_scipy
def test_encoding_failure_note():
    # Create an arbitrary value that cannot be encoded in netCDF3
    ds = xr.Dataset({"invalid": np.array([2**63 - 1], dtype=np.int64)})
    f = io.BytesIO()
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Raised while encoding variable 'invalid' with value <xarray.Variable"
        ),
    ):
        ds.to_netcdf(f, engine="scipy")


@requires_scipy
def test_encoding_failure_note_invalid_attribute():
    # Attributes are encoded eagerly; data coercion is deferred until writing.
    ds = xr.Dataset(
        {"invalid": xr.Variable((), 0, {"invalid_attribute": np.int64(2**63 - 1)})}
    )
    f = io.BytesIO()
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Raised while encoding variable 'invalid' with value <xarray.Variable"
        ),
    ):
        ds.to_netcdf(f, engine="scipy")


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("netcdf4", marks=requires_netCDF4),
        pytest.param("h5netcdf", marks=requires_h5netcdf),
        pytest.param("scipy", marks=requires_scipy),
    ],
)
def test_set_dataset_attribute_failure_note(
    tmp_path: Path, engine: Literal["netcdf4", "h5netcdf", "scipy"]
) -> None:
    ds = xr.Dataset({"x": ("a", [1, 2])}, attrs={"creator_name": "calf\udce9"})
    path = tmp_path / "test.nc"
    with pytest.raises(
        UnicodeEncodeError,
        match=re.escape(
            "Raised while setting attribute 'creator_name' with value 'calf\\udce9'"
        ),
    ):
        ds.to_netcdf(path, engine=engine)


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("netcdf4", marks=requires_netCDF4),
        pytest.param("h5netcdf", marks=requires_h5netcdf),
        pytest.param("scipy", marks=requires_scipy),
    ],
)
def test_set_variable_attribute_failure_note(
    tmp_path: Path, engine: Literal["netcdf4", "h5netcdf", "scipy"]
) -> None:
    ds = xr.Dataset({"x": ("a", [1, 2], {"creator_name": "calf\udce9"})})
    path = tmp_path / "test.nc"
    with pytest.raises(UnicodeEncodeError) as exc_info:
        ds.to_netcdf(path, engine=engine)
    notes = "\n".join(getattr(exc_info.value, "__notes__", []))
    assert "'creator_name'" in notes
    assert "'x'" in notes


class TestCommon:
    def test_robust_getitem(self) -> None:
        class UnreliableArrayFailure(Exception):
            pass

        class UnreliableArray:
            def __init__(self, array, failures=1):
                self.array = array
                self.failures = failures

            def __getitem__(self, key):
                if self.failures > 0:
                    self.failures -= 1
                    raise UnreliableArrayFailure
                return self.array[key]

        array = UnreliableArray([0])
        with pytest.raises(UnreliableArrayFailure):
            array[0]
        assert array[0] == 0

        actual = robust_getitem(array, 0, catch=UnreliableArrayFailure, initial_delay=0)
        assert actual == 0


def _memory_store() -> Any:
    from zarr.storage import MemoryStore

    return MemoryStore()


def _store_path() -> Any:
    from zarr.storage import MemoryStore, StorePath

    return StorePath(MemoryStore())


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("netcdf4", marks=requires_netCDF4),
        pytest.param("h5netcdf", marks=requires_h5netcdf),
        pytest.param("scipy", marks=requires_scipy),
        pytest.param("pydap", marks=requires_pydap),
    ],
)
@pytest.mark.parametrize(
    "make_store",
    [
        pytest.param(dict, id="dict"),
        pytest.param(_memory_store, id="MemoryStore", marks=requires_zarr),
        pytest.param(_store_path, id="StorePath", marks=requires_zarr),
    ],
)
def test_open_zarr_store_with_other_engine(
    engine: str, make_store: Callable[[], Any]
) -> None:
    with pytest.raises(TypeError, match=r"cannot open zarr stores.*engine='zarr'"):
        xr.open_dataset(make_store(), engine=engine)
    if engine != "scipy":
        with pytest.raises(TypeError, match=r"cannot open zarr stores.*engine='zarr'"):
            xr.open_datatree(make_store(), engine=engine)


@requires_dask
@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("netcdf4", marks=requires_netCDF4),
        pytest.param("h5netcdf", marks=requires_h5netcdf),
        pytest.param("scipy", marks=requires_scipy),
    ],
)
def test_to_netcdf_dask_error_closes_file(
    tmp_path: Path, engine: Literal["netcdf4", "h5netcdf", "scipy"]
) -> None:
    def load(block: np.ndarray, block_id: tuple[int, ...]) -> np.ndarray:
        if block_id == (1,):
            raise RuntimeError("loading failed")
        time.sleep(0.05 * block_id[0])
        return block

    zeros = dask_array_api.zeros(8, chunks=1)
    bad = xr.Dataset({"a": ("x", zeros.map_blocks(load, dtype=float))})
    good = xr.Dataset({"a": ("x", zeros)})
    path = tmp_path / f"{engine}.nc"
    before_keys = set(file_manager.FILE_CACHE)

    with pytest.raises(RuntimeError, match="loading failed"):
        bad.to_netcdf(path, engine=engine, compute=True)

    time.sleep(0.3)
    assert set(file_manager.FILE_CACHE) == before_keys
    good.to_netcdf(path, engine=engine)
    assert set(file_manager.FILE_CACHE) == before_keys


def test_array_writer_sync_gate_and_pickle() -> None:
    writes: list[tuple[Any, Any]] = []

    class DummyTarget(dict[Any, Any]):
        def __setitem__(self, key: Any, value: Any) -> None:
            writes.append((key, value))
            super().__setitem__(key, value)

    gate = _WriteGate()
    raw = {"existing": 1}
    wrapped = _AbortableTarget(raw, gate)
    wrapped["a"] = 2
    assert raw["a"] == 2
    gate.close()
    wrapped["b"] = 3
    assert "b" not in raw

    unpickled = pickle.loads(pickle.dumps(wrapped))
    assert unpickled == raw

    writer = ArrayWriter()
    dummy = DummyTarget()
    writer.add([1, 2], dummy, region=slice(None))
    assert writes == [(slice(None), [1, 2])]
