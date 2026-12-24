from __future__ import annotations

import gzip
import io
import os
import stat
from collections.abc import Iterable, Mapping
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    overload,
    override,
)

import numpy as np

from xarray.backends.common import (
    BACKEND_ENTRYPOINTS,
    BackendArray,
    BackendEntrypoint,
    BytesIOProxy,
    T_PathFileOrDataStore,
    WritableCFDataStore,
    _normalize_path,
    _raise_if_zarr_store,
)
from xarray.backends.file_manager import (
    _EVICTED_PINNED,
    _PIN_LOCK,
    FILE_CACHE,
    CachingFileManager,
    DummyFileManager,
    _file_identity,
)
from xarray.backends.locks import ensure_lock, get_write_lock
from xarray.backends.netcdf3 import (
    encode_nc3_attr_value,
    encode_nc3_variable,
    is_valid_nc3_name,
)
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.types import Lock
from xarray.core.utils import (
    Frozen,
    FrozenDict,
    close_on_error,
    try_read_magic_number_from_file_or_path,
)
from xarray.core.variable import Variable

if TYPE_CHECKING:
    import scipy.io

    from xarray.backends.common import AbstractDataStore
    from xarray.backends.file_manager import FileManager
    from xarray.core.dataset import Dataset
    from xarray.core.types import ReadBuffer


@overload
def _decode_string(s: bytes) -> str: ...


@overload
def _decode_string[T](s: T) -> T: ...


def _decode_string[T](s: bytes | T) -> str | T:
    if isinstance(s, bytes):
        return s.decode("utf-8", "replace")
    return s


def _force_native_endianness_attr(value: Any) -> Any:
    # scipy returns numeric attribute arrays in netCDF3's big-endian byte order
    if isinstance(value, np.ndarray) and not value.dtype.isnative:
        value = value.astype(value.dtype.newbyteorder("="))
    return value


def _decode_attrs[K, V](d: Mapping[K, V]) -> dict[K, V]:
    # don't decode _FillValue from bytes -> unicode, because we want to ensure
    # that its type matches the data exactly
    return {
        k: _force_native_endianness_attr(v if k == "_FillValue" else _decode_string(v))
        for (k, v) in d.items()
    }


class ScipyArrayWrapper(BackendArray):
    datastore: ScipyDataStore
    variable_name: str
    shape: tuple[int, ...]
    dtype: np.dtype

    def __init__(self, variable_name: str, datastore: ScipyDataStore) -> None:
        self.datastore = datastore
        self.variable_name = variable_name
        array = self.get_variable().data
        self.shape = array.shape
        self.dtype = np.dtype(array.dtype.kind + str(array.dtype.itemsize))

    def get_variable(self, needs_lock: bool = True) -> scipy.io.netcdf_variable:
        ds = self.datastore._manager.acquire(needs_lock)
        return ds.variables[self.variable_name]

    def _getitem(self, key):
        with (
            self.datastore.lock,
            self.datastore._manager.acquire_context(needs_lock=False) as ds,
        ):
            source = ds.variables[self.variable_name].data
            data = indexing.NumpyIndexingAdapter(source).oindex[
                indexing.OuterIndexer(key)
            ]
            # Copy data if it is a view into a mmapped file. This makes things
            # consistent with the netCDF4 library by ensuring we can safely read
            # arrays even after closing associated files. Copy while the file is
            # pinned, so that another thread evicting it from the file cache
            # cannot close it while a view into its memory map is still alive.
            # Advanced indexing already returns a copy, so skip copying twice.
            if ds.use_mmap and np.may_share_memory(data, source):
                data = np.array(data, copy=True)
            # Unpinning may close the file, so drop our view into the memory
            # map before leaving this block.
            del source
            return data

    def __getitem__(self, key):
        data = indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.OUTER_1VECTOR, self._getitem
        )
        return np.asarray(data, dtype=self.dtype)

    def __setitem__(self, key, value):
        with self.datastore.lock:
            data = self.get_variable(needs_lock=False)
            try:
                data[key] = value
            except TypeError:
                if key is Ellipsis:
                    # workaround for GH: scipy/scipy#6880
                    data[:] = value
                else:
                    raise


# This is a dirty workaround to allow pickling of the netcdf_file subclasses.
# https://stackoverflow.com/questions/72766345/attributeerror-cant-pickle-local-object-in-multiprocessing
# TODO: Remove this once the minimum scipy version closes netcdf files without
# these workarounds (https://github.com/scipy/scipy/issues/27292).
class _PickleWorkaround:
    safe_close_netcdf_file: type[scipy.io.netcdf_file]
    flush_only_netcdf_file: type[scipy.io.netcdf_file]

    @classmethod
    def add_cls(cls, new_class: type[Any]) -> None:
        # Only set each class once to ensure pickling stability.
        # Each call to _open_scipy_netcdf creates new classes, but we only need
        # the first ones. Subsequent calls would overwrite the class definitions,
        # breaking pickle's class-identity check for instances created earlier.
        if new_class.__name__ not in vars(cls):
            setattr(cls, new_class.__name__, new_class)
            new_class.__qualname__ = cls.__qualname__ + "." + new_class.__name__


def _unlink_if_mmapped(filename: str) -> None:
    """Unlink ``filename`` if an open, memory-mapped scipy file reads from it.

    ``netcdf_file(mode="w")`` truncates the file in place, which corrupts open
    memory-mapped readers or crashes them with SIGBUS. After unlinking, they keep
    reading the old file and the new file is written to a new inode.
    """
    import scipy.io

    identity = _file_identity(filename)
    if identity is None:
        return
    with _PIN_LOCK:
        open_files = [*FILE_CACHE.values(), *_EVICTED_PINNED.values()]
    for file in open_files:
        if isinstance(file, scipy.io.netcdf_file) and file.use_mmap:
            file_stat = os.fstat(file.fp.fileno())
            if (file_stat.st_dev, file_stat.st_ino) == identity:
                # unlink the target of a symlink, so that writing through the
                # symlink still creates the new file at the target
                path = os.path.realpath(filename)
                permissions = stat.S_IMODE(file_stat.st_mode)
                os.unlink(path)
                # recreate the file with its permissions, which netcdf_file then
                # truncates, instead of creating it with the default permissions
                os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                os.chmod(path, permissions)
                return


def _open_scipy_netcdf(
    filename: str | os.PathLike[Any] | IO[bytes],
    mode: Literal["r", "w", "a"],
    mmap: bool | None,
    version: Literal[1, 2],
    flush_only: bool = False,
) -> scipy.io.netcdf_file:
    import scipy.io

    # TODO: Remove these subclasses once the minimum scipy version contains the
    # fixes for https://github.com/scipy/scipy/issues/27292.
    class safe_close_netcdf_file(scipy.io.netcdf_file):
        def close(self) -> None:
            try:
                super().close()
            except BufferError:
                # Without the GIL, the memory-mapped buffer of a file opened in
                # another thread may still be in the middle of being freed by that
                # thread, so the mmap cannot be closed yet. Leave it to be closed
                # once the buffer is freed and close the file itself.
                self._mm = None
                self.fp.close()

        # scipy aliases __del__ to its close()
        __del__ = close

    _PickleWorkaround.add_cls(safe_close_netcdf_file)

    class flush_only_netcdf_file(safe_close_netcdf_file):
        # scipy.io.netcdf_file.close() incorrectly closes file objects that
        # were passed in as constructor arguments:
        # https://github.com/scipy/scipy/issues/27292

        # Instead of closing such files, only call flush(), which is
        # equivalent as long as the netcdf_file object is not mmapped.
        # This suffices to keep BytesIO objects open long enough to read
        # their contents from to_netcdf(), but underlying files still get
        # closed when the netcdf_file is garbage collected (via __del__),
        # and will need to be fixed upstream in scipy.
        def close(self):
            if hasattr(self, "fp") and not self.fp.closed:
                self.flush()
                self.fp.seek(0)  # allow file to be read again

        def __del__(self):
            # Remove the __del__ method, which in scipy is aliased to close().
            # These files need to be closed explicitly by xarray.
            pass

    _PickleWorkaround.add_cls(flush_only_netcdf_file)

    netcdf_file = (
        _PickleWorkaround.flush_only_netcdf_file
        if flush_only
        else _PickleWorkaround.safe_close_netcdf_file
    )

    # if the string ends with .gz, then gunzip and open as netcdf file
    if isinstance(filename, str) and filename.endswith(".gz"):
        try:
            return netcdf_file(
                gzip.open(filename),  # type: ignore[arg-type]  # not sure if gzip issue or scipy-stubs issue
                mode=mode,
                mmap=mmap,
                version=version,
            )
        except TypeError as e:
            # TODO: gzipped loading only works with NetCDF3 files.
            errmsg = e.args[0]
            if "is not a valid NetCDF 3 file" in errmsg:
                raise ValueError(
                    "gzipped file loading only supports NetCDF 3 files."
                ) from e
            else:
                raise

    if mode == "w" and isinstance(filename, str):
        _unlink_if_mmapped(filename)

    try:
        return netcdf_file(filename, mode=mode, mmap=mmap, version=version)
    except TypeError as e:  # netcdf3 message is obscure in this case
        errmsg = e.args[0]
        if "is not a valid NetCDF 3 file" in errmsg:
            msg = """
            If this is a NetCDF4 file, you may need to install the
            netcdf4 library, e.g.,

            $ pip install netcdf4
            """
            errmsg += msg
            raise TypeError(errmsg) from e
        else:
            raise


class ScipyDataStore(WritableCFDataStore):
    """Store for reading and writing data via scipy.io.netcdf_file.

    This store has the advantage of being able to be initialized with a
    StringIO object, allow for serialization without writing to disk.

    It only supports the NetCDF3 file-format.
    """

    lock: Lock
    _manager: FileManager[scipy.io.netcdf_file]

    def __init__(
        self,
        filename_or_obj: T_PathFileOrDataStore,
        mode: Literal["r", "w", "a"] = "r",
        format: str | None = None,
        group: str | None = None,
        mmap: bool | None = None,
        lock: Lock | Literal[False] | None = None,
    ) -> None:
        if group is not None:
            raise ValueError("cannot save to a group with the scipy.io.netcdf backend")

        version: Literal[1, 2]
        if format is None or format == "NETCDF3_64BIT":
            version = 2
        elif format == "NETCDF3_CLASSIC":
            version = 1
        else:
            raise ValueError(f"invalid format for scipy.io.netcdf backend: {format!r}")

        # a relative path made absolute, like by open_dataset, so that reopening
        # the file doesn't depend on the working directory
        filename_or_obj = _normalize_path(filename_or_obj)
        if lock is None and mode != "r" and isinstance(filename_or_obj, str):
            lock = get_write_lock(filename_or_obj)

        self.lock = ensure_lock(lock)

        if isinstance(filename_or_obj, BytesIOProxy):
            source = filename_or_obj
            filename_or_obj = io.BytesIO()
            source.getvalue = filename_or_obj.getbuffer

        manager: FileManager
        if isinstance(filename_or_obj, str):  # path
            manager = CachingFileManager(
                _open_scipy_netcdf,
                filename_or_obj,
                mode=mode,
                lock=lock,
                kwargs=dict(mmap=mmap, version=version),
            )
        elif hasattr(filename_or_obj, "seek"):  # file object
            # Note: checking for .seek matches the check for file objects
            # in scipy.io.netcdf_file
            scipy_dataset = _open_scipy_netcdf(
                filename_or_obj,  # type: ignore[arg-type]  # unsupported cases are caught above
                mode=mode,
                mmap=mmap,
                version=version,
                flush_only=True,
            )
            assert not scipy_dataset.use_mmap  # no mmap for file objects
            manager = DummyFileManager(scipy_dataset)
        else:
            raise ValueError(
                f"cannot open {filename_or_obj=} with scipy.io.netcdf_file"
            )

        self._manager = manager

    def __dask_tokenize__(self) -> object:
        """Token for dask, identifying the data by the type and file manager.

        dask would otherwise pickle the store, including the random id of its
        file manager, and so give every store a different token (GH11814).
        Subclasses with state that changes the data need to add it.
        """
        from dask.base import normalize_token

        return normalize_token((type(self), self._manager))

    @property
    def ds(self) -> scipy.io.netcdf_file:
        return self._manager.acquire()

    def open_store_variable(self, name: str, var: scipy.io.netcdf_variable) -> Variable:
        return Variable(
            var.dimensions,
            indexing.LazilyIndexedArray(ScipyArrayWrapper(name, self)),
            _decode_attrs(var._attributes),  # type: ignore[attr-defined]  # using private attribute
        )

    @override
    def get_variables(self) -> Frozen[str, Variable]:
        return FrozenDict(
            (k, self.open_store_variable(k, v)) for k, v in self.ds.variables.items()
        )

    @override
    def get_attrs(self) -> Frozen[str, Any]:
        return Frozen(_decode_attrs(self.ds._attributes))  # type: ignore[attr-defined]  # using private attribute

    @override
    def get_dimensions(self) -> Frozen[str, int | None]:
        return Frozen(self.ds.dimensions)

    @override
    def get_encoding(self) -> dict[Literal["unlimited_dims"], set[str]]:
        return {
            "unlimited_dims": {k for k, v in self.ds.dimensions.items() if v is None}
        }

    @override
    def set_dimension(self, name: str, length: int, is_unlimited: bool = False) -> None:
        if name in self.ds.dimensions:
            raise ValueError(
                f"{type(self).__name__} does not support modifying dimensions"
            )
        dim_length = length if not is_unlimited else None
        self.ds.createDimension(name, dim_length)

    def _validate_attr_key(self, key: Any) -> None:
        if not is_valid_nc3_name(key):
            raise ValueError("Not a valid attribute name")

    @override
    def set_attribute(self, key: str, value: Any) -> None:
        self._validate_attr_key(key)
        value = encode_nc3_attr_value(value)
        setattr(self.ds, key, value)

    @override
    def encode_variable(self, variable: Variable, name: str | None = None) -> Variable:
        variable = encode_nc3_variable(variable, name=name)
        return variable

    @override
    def prepare_variable(
        self,
        name: str,
        variable: Variable,
        check_encoding: bool = False,
        unlimited_dims: set[str] | None = None,
    ) -> tuple[ScipyArrayWrapper, Any]:
        if (
            check_encoding
            and variable.encoding
            and variable.encoding != {"_FillValue": None}
        ):
            raise ValueError(
                f"unexpected encoding for scipy backend: {list(variable.encoding)}"
            )

        data = variable.data
        # nb. this still creates a numpy array in all memory, even though we
        # don't write the data yet; scipy.io.netcdf does not support incremental
        # writes.
        if name not in self.ds.variables:
            self.ds.createVariable(name, data.dtype, [str(v) for v in variable.dims])
        scipy_var = self.ds.variables[name]
        for k, v in variable.attrs.items():
            self._validate_attr_key(k)
            setattr(scipy_var, k, v)

        target = ScipyArrayWrapper(name, self)

        return target, data

    @override
    def sync(self) -> None:
        self.ds.sync()

    @override
    def close(self) -> None:
        self._manager.close()


def _normalize_filename_or_obj(
    filename_or_obj: T_PathFileOrDataStore,
) -> str | ReadBuffer | AbstractDataStore:
    if isinstance(filename_or_obj, bytes | memoryview):
        return io.BytesIO(filename_or_obj)
    _raise_if_zarr_store(filename_or_obj, "scipy")
    return cast(
        "str | ReadBuffer | AbstractDataStore", _normalize_path(filename_or_obj)
    )


class ScipyBackendEntrypoint(BackendEntrypoint):
    """Backend for netCDF files based on the scipy package.

    It can open ".nc", ".cdf", and "nc..gz" files but will only be
    selected as the default if the "netcdf4" and "h5netcdf" engines are
    not available. It has the advantage that is is a lightweight engine
    that has no system requirements (unlike netcdf4 and h5netcdf).

    Additionally it can open gzip compressed (".gz") files.

    For more information about the underlying library, visit:
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.netcdf_file.html

    See Also
    --------
    backends.ScipyDataStore
    backends.NetCDF4BackendEntrypoint
    backends.H5netcdfBackendEntrypoint
    """

    description = "Open netCDF files (.nc, .cdf and .nc.gz) using scipy in Xarray"
    url = "https://docs.xarray.dev/en/stable/generated/xarray.backends.ScipyBackendEntrypoint.html"

    @override
    def guess_can_open(
        self,
        filename_or_obj: T_PathFileOrDataStore,
    ) -> bool:
        from xarray.core.utils import is_remote_uri

        filename_or_obj = _normalize_filename_or_obj(filename_or_obj)

        # scipy can only handle local files - check this before trying to read magic number
        if isinstance(filename_or_obj, str) and is_remote_uri(filename_or_obj):
            return False

        magic_number = try_read_magic_number_from_file_or_path(filename_or_obj)
        if magic_number is not None and magic_number.startswith(b"\x1f\x8b"):
            with gzip.open(filename_or_obj) as f:  # type: ignore[arg-type]
                magic_number = try_read_magic_number_from_file_or_path(f)
        if magic_number is not None:
            return magic_number.startswith(b"CDF")

        if isinstance(filename_or_obj, str | os.PathLike):
            from pathlib import Path

            suffix = "".join(Path(filename_or_obj).suffixes)
            return suffix in {".nc", ".cdf", ".nc.gz"}

        return False

    @override
    def open_dataset(
        self,
        filename_or_obj: T_PathFileOrDataStore,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: str | Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        mode: Literal["r", "w", "a"] = "r",
        format: str | None = None,
        group: str | None = None,
        mmap: bool | None = None,
        lock: Lock | Literal[False] | None = None,
    ) -> Dataset:
        filename_or_obj = _normalize_filename_or_obj(filename_or_obj)
        store = ScipyDataStore(
            filename_or_obj, mode=mode, format=format, group=group, mmap=mmap, lock=lock
        )

        store_entrypoint = StoreBackendEntrypoint()
        with close_on_error(store), store._manager.acquire_context():
            ds = store_entrypoint.open_dataset(
                store,
                mask_and_scale=mask_and_scale,
                decode_times=decode_times,
                concat_characters=concat_characters,
                decode_coords=decode_coords,
                drop_variables=drop_variables,
                use_cftime=use_cftime,
                decode_timedelta=decode_timedelta,
            )
        return ds


BACKEND_ENTRYPOINTS["scipy"] = ("scipy", ScipyBackendEntrypoint)
