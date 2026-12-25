from __future__ import annotations

import contextlib
import logging
import os
import reprlib
import sys
import time
import traceback
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from glob import glob
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Self,
    Union,
    overload,
    override,
)

import numpy as np
import pandas as pd

from xarray.coding import strings, times, variables
from xarray.coding.variables import SerializationWarning
from xarray.conventions import (
    _update_bounds_attributes,
    cf_encoder,
    decode_cf_variable,
)
from xarray.core import indexing
from xarray.core.common import _contains_datetime_like_objects, full_like
from xarray.core.datatree import DataTree, Variable
from xarray.core.types import ReadBuffer
from xarray.core.utils import (
    FrozenDict,
    NdimSizeLenMixin,
    attempt_import,
    emit_user_level_warning,
    is_remote_uri,
)
from xarray.namedarray.parallelcompat import get_chunked_array_type
from xarray.namedarray.pycompat import is_chunked_array
from xarray.namedarray.utils import is_duck_dask_array

if TYPE_CHECKING:
    from xarray.core.dataset import Dataset
    from xarray.core.types import NestedSequence, ZarrStoreLike

    T_Name = Union[Hashable, None]

# Create a logger object, but don't add any handlers. Leave that to user code.
logger = logging.getLogger(__name__)


NONE_VAR_NAME = "__values__"


def _raise_if_zarr_store(filename_or_obj: object, engine: str) -> None:
    """Raise a helpful error if a backend other than zarr gets a zarr store."""
    # zarr stores can only exist if zarr has been imported already
    zarr_store = sys.modules.get("zarr.abc.store")
    zarr_storage = sys.modules.get("zarr.storage")
    if (
        isinstance(filename_or_obj, Mapping)
        or (zarr_store is not None and isinstance(filename_or_obj, zarr_store.Store))
        or (
            zarr_storage is not None
            and isinstance(filename_or_obj, zarr_storage.StorePath)
        )
    ):
        raise TypeError(
            f"the {engine} backend cannot open zarr stores, got {filename_or_obj!r}. "
            "Use engine='zarr' instead."
        )


@overload
def _normalize_path(path: os.PathLike) -> str: ...


@overload
def _normalize_path(path: str) -> str: ...


@overload
def _normalize_path[T](path: T) -> T: ...


def _normalize_path[T](path: os.PathLike | str | T) -> str | T:
    """Normalize pathlikes to string.

    Parameters
    ----------
    path :
        Path to file.

    Examples
    --------
    >>> from pathlib import Path

    >>> directory = Path(xr.backends.common.__file__).parent
    >>> paths_path = Path(directory).joinpath("comm*n.py")
    >>> paths_str = xr.backends.common._normalize_path(paths_path)
    >>> print([type(p) for p in (paths_str,)])
    [<class 'str'>]
    """
    if isinstance(path, os.PathLike):
        path = os.fspath(path)

    if isinstance(path, str) and not is_remote_uri(path):
        path = os.path.abspath(os.path.expanduser(path))

    return path  # type: ignore[return-value]


def _get_file_stamp(filename_or_obj: Any) -> tuple[int, ...] | None:
    """Return a stamp of the file at ``filename_or_obj`` for dask tokens.

    The modification time alone does not identify the contents of a file, as
    tools like ``cp -p`` or ``rsync -t`` keep it when replacing a file. A file
    replaced by renaming another one has another inode, and on POSIX the change
    time (ctime) changes whenever a file is written to and cannot be set. The
    size also covers files overwritten in place on Windows, where ctime is the
    creation time.
    """
    stamp = None

    try:
        path = os.fspath(filename_or_obj)
    except TypeError:
        path = None

    # bytes are the contents of a file, not a path
    if isinstance(path, str) and not is_remote_uri(path):
        with contextlib.suppress(OSError):
            stat = os.stat(os.path.expanduser(path))
            stamp = (
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_size,
                stat.st_dev,
                stat.st_ino,
            )

    return stamp


@overload
def _find_absolute_paths(
    paths: str | os.PathLike | Sequence[str | os.PathLike],
    **kwargs,
) -> list[str]: ...


@overload
def _find_absolute_paths(
    paths: ReadBuffer | Sequence[ReadBuffer],
    **kwargs,
) -> list[ReadBuffer]: ...


@overload
def _find_absolute_paths(
    paths: NestedSequence[str | os.PathLike], **kwargs
) -> NestedSequence[str]: ...


@overload
def _find_absolute_paths(
    paths: NestedSequence[ReadBuffer], **kwargs
) -> NestedSequence[ReadBuffer]: ...


@overload
def _find_absolute_paths(
    paths: str
    | os.PathLike
    | ReadBuffer
    | NestedSequence[str | os.PathLike | ReadBuffer],
    **kwargs,
) -> NestedSequence[str | ReadBuffer]: ...


def _find_absolute_paths(
    paths: str
    | os.PathLike
    | ReadBuffer
    | NestedSequence[str | os.PathLike | ReadBuffer],
    **kwargs,
) -> NestedSequence[str | ReadBuffer]:
    """Find absolute paths from the pattern.

    Parameters
    ----------
    paths :
        Path(s) to file(s). Can include wildcards like * .
    **kwargs :
        Extra kwargs. Mainly for fsspec.

    Examples
    --------
    >>> from pathlib import Path

    >>> directory = Path(xr.backends.common.__file__).parent
    >>> paths = str(Path(directory).joinpath("comm*n.py"))  # Find common with wildcard
    >>> paths = xr.backends.common._find_absolute_paths(paths)
    >>> [Path(p).name for p in paths]
    ['common.py']
    """
    if isinstance(paths, str):
        if is_remote_uri(paths) and kwargs.get("engine") == "zarr":
            if TYPE_CHECKING:
                import fsspec
            else:
                fsspec = attempt_import("fsspec")

            fs, _, _ = fsspec.core.get_fs_token_paths(
                paths,
                mode="rb",
                storage_options=kwargs.get("backend_kwargs", {}).get(
                    "storage_options", {}
                ),
                expand=False,
            )
            tmp_paths = fs.glob(fs._strip_protocol(paths))  # finds directories
            return [fs.get_mapper(path) for path in tmp_paths]
        elif is_remote_uri(paths):
            raise ValueError(
                "cannot do wild-card matching for paths that are remote URLs "
                f"unless engine='zarr' is specified. Got paths: {paths}. "
                "Instead, supply paths as an explicit list of strings."
            )
        else:
            return sorted(glob(_normalize_path(paths)))
    elif isinstance(paths, os.PathLike):
        return [_normalize_path(paths)]
    elif isinstance(paths, ReadBuffer):
        return [paths]

    def _normalize_path_list(
        lpaths: NestedSequence[str | os.PathLike | ReadBuffer],
    ) -> NestedSequence[str | ReadBuffer]:
        paths = []
        for p in lpaths:
            if isinstance(p, str | os.PathLike):
                paths.append(_normalize_path(p))
            elif isinstance(p, list):
                paths.append(_normalize_path_list(p))  # type: ignore[arg-type]
            else:
                paths.append(p)  # type: ignore[arg-type]
        return paths

    return _normalize_path_list(paths)


@dataclass
class BytesIOProxy:
    """Proxy object for a write that a memoryview."""

    getvalue: Callable[[], memoryview] | None = None

    def getbuffer(self) -> memoryview:
        """Get the value of this write as bytes or memory."""
        if self.getvalue is None:
            raise ValueError("must set getvalue before fetching value")
        return self.getvalue()


def _open_remote_file(file, mode, storage_options=None, open_kwargs=None):
    import fsspec

    fs, _, paths = fsspec.get_fs_token_paths(
        file, mode=mode, storage_options=storage_options
    )

    open_kwargs = open_kwargs or {}

    return fs.open(paths[0], mode=mode, **open_kwargs)


def _encode_variable_name(name):
    if name is None:
        name = NONE_VAR_NAME
    return name


def _decode_variable_name(name):
    if name == NONE_VAR_NAME:
        name = None
    return name


def _iter_nc_groups(root, parent="/"):
    from xarray.core.treenode import NodePath

    parent = NodePath(parent)
    yield str(parent)
    for path, group in root.groups.items():
        gpath = parent / path
        yield from _iter_nc_groups(group, parent=gpath)


def find_root_and_group(ds):
    """Find the root and group name of a netCDF4/h5netcdf dataset."""
    hierarchy = ()
    while ds.parent is not None:
        hierarchy = (ds.name.split("/")[-1],) + hierarchy
        ds = ds.parent
    group = "/" + "/".join(hierarchy)
    return ds, group


def collect_ancestor_dimensions(group) -> dict[str, int]:
    """Return dimensions defined in parent groups.

    If dimensions are defined in multiple ancestors, use the size of the closest
    ancestor.
    """
    dims = {}
    while (group := group.parent) is not None:
        for k, v in group.dimensions.items():
            if k not in dims:
                dims[k] = len(v)
    return dims


def datatree_from_dict_with_io_cleanup(groups_dict: Mapping[str, Dataset]) -> DataTree:
    """DataTree.from_dict with file clean-up."""
    try:
        tree = DataTree.from_dict(groups_dict)
    except Exception:
        for ds in groups_dict.values():
            ds.close()
        raise
    for path, ds in groups_dict.items():
        tree[path].set_close(ds._close)
    return tree


def robust_getitem(array, key, catch=Exception, max_retries=6, initial_delay=500):
    """Robustly index an array, using retry logic with exponential backoff.

    The retry logic is used if any of the errors ``catch`` are raised. The
    initial_delay is measured in ms.

    With the default settings, the maximum delay will be in the range of 32-64
    seconds.
    """
    assert max_retries >= 0
    for n in range(max_retries + 1):
        try:
            return array[key]
        except catch:
            if n == max_retries:
                raise
            base_delay = initial_delay * 2**n
            next_delay = base_delay + np.random.randint(base_delay)
            msg = (
                f"getitem failed, waiting {next_delay} ms before trying again "
                f"({max_retries - n} tries remaining). Full traceback: {traceback.format_exc()}"
            )
            logger.debug(msg)
            time.sleep(1e-3 * next_delay)


class BackendArray(NdimSizeLenMixin, indexing.ExplicitlyIndexed):
    __slots__ = ()

    async def async_getitem(self, key: indexing.ExplicitIndexer) -> np.typing.ArrayLike:
        raise NotImplementedError("Backend does not support asynchronous loading")

    @override
    def get_duck_array(self, dtype: np.typing.DTypeLike | None = None):
        key = indexing.BasicIndexer((slice(None),) * self.ndim)
        return self[key]  # type: ignore[index]

    async def async_get_duck_array(self, dtype: np.typing.DTypeLike | None = None):
        key = indexing.BasicIndexer((slice(None),) * self.ndim)
        return await self.async_getitem(key)


class AbstractDataStore:
    __slots__ = ()

    def get_child_store(self, group: str) -> Self:  # pragma: no cover
        """Get a store corresponding to the indicated child group."""
        raise NotImplementedError()

    def get_dimensions(self):  # pragma: no cover
        raise NotImplementedError()

    def get_parent_dimensions(self):  # pragma: no cover
        return {}

    def get_attrs(self):  # pragma: no cover
        raise NotImplementedError()

    def get_variables(self):  # pragma: no cover
        raise NotImplementedError()

    def get_encoding(self):
        return {}

    def load(self):
        """Load the variables and attributes simultaneously.

        A centralized loading function makes it easier to create
        data stores that do automatic encoding/decoding.

        For example::

            class SuffixAppendingDataStore(AbstractDataStore):
                def load(self):
                    variables, attributes = AbstractDataStore.load(self)
                    variables = {"%s_suffix" % k: v for k, v in variables.items()}
                    attributes = {"%s_suffix" % k: v for k, v in attributes.items()}
                    return variables, attributes

        This function will be called anytime variables or attributes
        are requested, so care should be taken to make sure its fast.
        """
        variables = FrozenDict(
            (_decode_variable_name(k), v) for k, v in self.get_variables().items()
        )
        attributes = FrozenDict(self.get_attrs())
        return variables, attributes

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        self.close()


type T_PathFileOrDataStore = (
    str
    | os.PathLike[Any]
    | ReadBuffer
    | bytes
    | memoryview
    | AbstractDataStore
    | ZarrStoreLike
)


class ArrayWriter:
    __slots__ = ("lock", "regions", "sources", "targets")

    def __init__(self, lock=None):
        self.sources = []
        self.targets = []
        self.regions = []
        self.lock = lock

    def add(self, source, target, region=None):
        if is_chunked_array(source):
            self.sources.append(source)
            self.targets.append(target)
            self.regions.append(region)
        elif region:
            target[region] = source
        else:
            target[...] = source

    def sync(self, compute=True, chunkmanager_store_kwargs=None):
        if self.sources:
            chunkmanager = get_chunked_array_type(*self.sources)

            # TODO: consider wrapping targets with dask.delayed, if this makes
            # for any discernible difference in performance, e.g.,
            # targets = [dask.delayed(t) for t in self.targets]

            if chunkmanager_store_kwargs is None:
                chunkmanager_store_kwargs = {}

            delayed_store = chunkmanager.store(
                self.sources,
                self.targets,
                lock=self.lock,
                compute=compute,
                flush=True,
                regions=self.regions,
                **chunkmanager_store_kwargs,
            )
            self.sources = []
            self.targets = []
            self.regions = []
            return delayed_store


def _attribute_note(name: Hashable, value: Any) -> str:
    """Note for errors raised while setting or encoding an attribute."""
    return f"Raised while setting attribute {name!r} with value {reprlib.repr(value)}"


def validate_and_autodetect_region(
    ds: Dataset,
    region: Mapping[Any, slice | Literal["auto"]] | Literal["auto"],
    open_store_variable: Callable[[Hashable], Variable],
    func_name: str,
) -> dict[Hashable, slice]:
    """Check ``region`` against ``ds`` and resolve ``"auto"`` to integer slices."""
    if region == "auto":
        region = dict.fromkeys(ds.dims, "auto")

    if not isinstance(region, dict):
        raise TypeError(f"``region`` must be a dict, got {type(region)}")

    region = {
        dim: _autodetect_region_slice(ds, dim, open_store_variable)
        if val == "auto"
        else val
        for dim, val in region.items()
    }

    for k, v in region.items():
        if k not in ds.dims:
            raise ValueError(
                f"all keys in ``region`` are not in Dataset dimensions, got "
                f"{list(region)} and {list(ds.dims)}"
            )
        if not isinstance(v, slice):
            raise TypeError(
                f"all values in ``region`` must be slice objects, got region={region}"
            )
        if v.step not in {1, None}:
            raise ValueError(
                "step on all slices in ``region`` must be 1 or None, got "
                f"region={region}"
            )

    non_matching_vars = [
        k for k, v in ds.variables.items() if not set(region).intersection(v.dims)
    ]
    if region and non_matching_vars:
        raise ValueError(
            f"when setting `region` explicitly in {func_name}(), all "
            f"variables in the dataset to write must have at least "
            f"one dimension in common with the region's dimensions "
            f"{list(region.keys())}, but that is not "
            f"the case for some variables here. To drop these variables "
            f"from this dataset before exporting, write: "
            f".drop_vars({non_matching_vars!r})"
        )

    return region


def _autodetect_region_slice(
    ds: Dataset,
    dim: Hashable,
    open_store_variable: Callable[[Hashable], Variable],
) -> slice:
    if dim not in ds._variables:
        # unindexed dimension
        return slice(0, ds.sizes[dim])

    variable = decode_cf_variable(dim, open_store_variable(dim).compute())
    assert variable.dims == (dim,)
    index = pd.Index(variable.data)
    idxs = index.get_indexer(ds[dim].data)
    if (idxs == -1).any():
        raise KeyError(
            f"Not all values of coordinate '{dim}' in the new array were"
            " found in the original store. Writing to a region"
            " requires that no dimensions or metadata are changed by the write."
        )

    if (np.diff(idxs) != 1).any():
        raise ValueError(
            f"The auto-detected region of coordinate '{dim}' for writing new data"
            " to the original store had non-contiguous indices. Writing to a"
            " region requires that the new data constitute a contiguous subset"
            " of the original store."
        )
    return slice(idxs[0], idxs[-1] + 1)


class AbstractWritableDataStore(AbstractDataStore):
    __slots__ = ()

    def encode(self, variables, attributes):
        """Encode the variables and attributes in this store.

        Parameters
        ----------
        variables : dict-like
            Dictionary of key/value (variable name / xr.Variable) pairs
        attributes : dict-like
            Dictionary of key/value (attribute name / attribute) pairs

        Returns
        -------
        variables : dict-like
        attributes : dict-like

        """
        encoded_variables = {}
        for k, v in variables.items():
            try:
                encoded_variables[k] = self.encode_variable(v)
            except Exception as e:
                e.add_note(f"Raised while encoding variable {k!r} with value {v!r}")
                raise

        encoded_attributes = {}
        for k, v in attributes.items():
            try:
                encoded_attributes[k] = self.encode_attribute(v)
            except Exception as e:
                e.add_note(f"Raised while encoding attribute {k!r} with value {v!r}")
                raise

        return encoded_variables, encoded_attributes

    def encode_variable(self, v, name=None):
        """Encode one variable."""
        return v

    def encode_attribute(self, a):
        """Encode one attribute."""
        return a

    def prepare_variable(self, name, variable, check_encoding, unlimited_dims):
        raise NotImplementedError()

    def set_dimension(self, dim, length, is_unlimited):  # pragma: no cover
        raise NotImplementedError()

    def set_attribute(self, k, v):  # pragma: no cover
        raise NotImplementedError()

    def set_variable(self, k, v):  # pragma: no cover
        raise NotImplementedError()

    def store_dataset(self, dataset):
        """Store a whole dataset in this store.

        In stores, variables are all variables AND coordinates
        in xarray.Dataset variables are variables NOT coordinates,
        so here we pass the whole dataset in instead of doing
        dataset.variables.
        """
        self.store(dataset, dataset.attrs)

    def store(
        self,
        variables,
        attributes,
        check_encoding_set=frozenset(),
        writer=None,
        unlimited_dims=None,
    ):
        """Put data on this store.

        Top level method for putting data on this store, this method:

          - encodes variables/attributes
          - sets dimensions
          - sets variables

        Parameters
        ----------
        variables : dict-like
            Dictionary of key/value (variable name / xr.Variable) pairs
        attributes : dict-like
            Dictionary of key/value (attribute name / attribute) pairs
        check_encoding_set : list-like
            List of variables that should be checked for invalid encoding
            values
        writer : ArrayWriter
        unlimited_dims : list-like
            List of dimension names that should be treated as unlimited
            dimensions.
        """
        if writer is None:
            writer = ArrayWriter()

        variables, attributes = self.encode(variables, attributes)

        self.set_attributes(attributes)
        self.set_dimensions(variables, unlimited_dims=unlimited_dims)
        self.set_variables(
            variables, check_encoding_set, writer, unlimited_dims=unlimited_dims
        )

    def set_attributes(self, attributes: Mapping[Any, Any]) -> None:
        """Set the dataset attributes on the data store.

        This provides a centralized method to set the dataset attributes on the
        data store.

        Parameters
        ----------
        attributes : dict-like
            Dictionary of key/value (attribute name / attribute) pairs
        """
        for k, v in attributes.items():
            try:
                self.set_attribute(k, v)
            except Exception as e:
                e.add_note(_attribute_note(k, v))
                raise

    def set_variables(self, variables, check_encoding_set, writer, unlimited_dims=None):
        """Set the variables on the data store.

        This provides a centralized method to set the variables on the data
        store.

        Parameters
        ----------
        variables : dict-like
            Dictionary of key/value (variable name / xr.Variable) pairs
        check_encoding_set : list-like
            List of variables that should be checked for invalid encoding
            values
        writer : ArrayWriter
        unlimited_dims : list-like
            List of dimension names that should be treated as unlimited
            dimensions.
        """
        for vn, v in variables.items():
            name = _encode_variable_name(vn)
            check = vn in check_encoding_set
            try:
                target, source = self.prepare_variable(
                    name, v, check, unlimited_dims=unlimited_dims
                )
            except Exception as e:
                e.add_note(f"Raised while preparing variable {vn!r}")
                raise

            writer.add(source, target)

    def set_dimensions(self, variables, unlimited_dims=None):
        """Set the dimensions on the data store.

        This provides a centralized method to set the dimensions on the data
        store.

        Parameters
        ----------
        variables : dict-like
            Dictionary of key/value (variable name / xr.Variable) pairs
        unlimited_dims : list-like
            List of dimension names that should be treated as unlimited
            dimensions.
        """
        if unlimited_dims is None:
            unlimited_dims = set()

        parent_dims = self.get_parent_dimensions()
        existing_dims = self.get_dimensions()

        dims = {}
        for v in unlimited_dims:  # put unlimited_dims first
            dims[v] = None
        for v in variables.values():
            dims |= v.sizes

        for dim, length in dims.items():
            if dim in existing_dims and length != existing_dims[dim]:
                raise ValueError(
                    "Unable to update size for existing dimension"
                    f"{dim!r} ({length} != {existing_dims[dim]})"
                )
            elif dim not in existing_dims and length != parent_dims.get(dim):
                is_unlimited = dim in unlimited_dims
                self.set_dimension(dim, length, is_unlimited)

    def sync(self):
        """Write all buffered data to disk."""
        raise NotImplementedError()


def _infer_dtype(array, name=None):
    """Given an object array with no missing values, infer its dtype from all elements."""
    if array.dtype.kind != "O":
        raise TypeError("infer_type must be called on a dtype=object array")

    if array.size == 0:
        return np.dtype(float)

    native_dtypes = set(np.vectorize(type, otypes=[object])(array.ravel()))
    if len(native_dtypes) > 1 and native_dtypes != {bytes, str}:
        native_dtype_names = ", ".join(x.__name__ for x in native_dtypes)
        raise ValueError(
            f"unable to infer dtype on variable {name!r}; object array "
            f"contains mixed native types: {native_dtype_names}"
        )

    element = array[(0,) * array.ndim]
    # We use the base types to avoid subclasses of bytes and str (which might
    # not play nice with e.g. hdf5 datatypes), such as those from numpy
    if isinstance(element, bytes):
        return strings.create_vlen_dtype(bytes)
    elif isinstance(element, str):
        return strings.create_vlen_dtype(str)

    dtype = np.array(element).dtype
    if dtype.kind != "O":
        return dtype

    raise ValueError(
        f"unable to infer dtype on variable {name!r}; xarray "
        "cannot serialize arbitrary Python objects"
    )


def _copy_with_dtype(data, dtype: np.typing.DTypeLike | None):
    """Create a copy of an array with the given dtype.

    We use this instead of np.array() to ensure that custom object dtypes end
    up on the resulting array.
    """
    result = np.empty(data.shape, dtype)
    result[...] = data
    return result


def ensure_dtype_not_object(var: Variable, name: T_Name = None) -> Variable:
    if var.dtype.kind == "O":
        dims, data, attrs, encoding = variables.unpack_for_encoding(var)

        # leave vlen dtypes unchanged
        if strings.check_vlen_dtype(data.dtype) is not None:
            return var

        if is_duck_dask_array(data):
            emit_user_level_warning(
                f"variable {name} has data in the form of a dask array with "
                "dtype=object, which means it is being loaded into memory "
                "to determine a data type that can be safely stored on disk. "
                "To avoid this, coerce this variable to a fixed-size dtype "
                "with astype() before saving it.",
                category=SerializationWarning,
            )
            data = data.compute()

        missing = pd.isnull(data)
        if missing.any():
            # nb. this will fail for dask.array data
            non_missing_values = data[~missing]
            inferred_dtype = _infer_dtype(non_missing_values, name)

            # There is no safe bit-pattern for NA in typical binary string
            # formats, we so can't set a fill_value. Unfortunately, this means
            # we can't distinguish between missing values and empty strings.
            fill_value: bytes | str
            if strings.is_bytes_dtype(inferred_dtype):
                fill_value = b""
            elif strings.is_unicode_dtype(inferred_dtype):
                fill_value = ""
            else:
                # insist on using float for numeric values
                if not np.issubdtype(inferred_dtype, np.floating):
                    inferred_dtype = np.dtype(float)
                fill_value = inferred_dtype.type(np.nan)

            data = _copy_with_dtype(data, dtype=inferred_dtype)
            data[missing] = fill_value
        else:
            data = _copy_with_dtype(data, dtype=_infer_dtype(data, name))

        assert data.dtype.kind != "O" or data.dtype.metadata
        var = Variable(dims, data, attrs, encoding, fastpath=True)
    return var


class WritableCFDataStore(AbstractWritableDataStore):
    __slots__ = ()

    @override
    def encode(self, variables, attributes):
        # All NetCDF files get CF encoded by default, without this attempting
        # to write times, for example, would fail.
        variables, attributes = cf_encoder(variables, attributes)
        variables = {
            k: ensure_dtype_not_object(v, name=k) for k, v in variables.items()
        }
        return super().encode(variables, attributes)

    def store_region(
        self,
        dataset: Dataset,
        region: Mapping[Any, slice | Literal["auto"]] | Literal["auto"],
        writer: ArrayWriter,
    ) -> None:
        """Write a dataset into a region of variables that already exist.

        Only array values are written, encoded like the existing variables. The
        dimensions and attributes of the store are never modified.
        """
        existing = dict(self.load()[0])
        region = validate_and_autodetect_region(
            dataset, region, existing.__getitem__, "to_netcdf"
        )
        # can't modify indexes with region writes
        dataset = dataset.drop_vars(dataset.indexes)

        if new_names := [k for k in dataset.variables if k not in existing]:
            raise ValueError(
                f"dataset contains non-pre-existing variables {new_names!r}, "
                "which is not allowed when setting ``region`` in to_netcdf()"
            )

        # bounds variables take their time units from the variable they belong to
        _update_bounds_attributes(existing)

        # prepare all variables first, so that an error leaves the store unchanged
        writes = [
            self._prepare_region_write(name, var, existing[name], region)
            for name, var in dataset.variables.items()
        ]
        for source, target, key in writes:
            writer.add(source, target, key)

    def _prepare_region_write(
        self,
        name: Hashable,
        var: Variable,
        existing: Variable,
        region: Mapping[Any, slice],
    ) -> tuple[Any, Any, tuple[slice, ...]]:
        # Times are not decoded, because that reads values which may not have been
        # written yet. Only their units and calendar are needed.
        decoded = decode_cf_variable(name, existing, decode_times=False)

        if set(var.dims) != set(decoded.dims):
            raise ValueError(
                f"variable {name!r} already exists with different dimension names "
                f"{decoded.dims} != {var.dims}"
            )
        var = var.transpose(*decoded.dims)

        # normalize the slices, because dask does not support negative ones here
        key = tuple(
            slice(*region.get(dim, slice(None)).indices(size))
            for dim, size in decoded.sizes.items()
        )
        region_shape = tuple(len(range(s.start, s.stop)) for s in key)
        if var.shape != region_shape:
            raise ValueError(
                f"variable {name!r} has shape {var.shape} along dimensions "
                f"{var.dims}, but the region to write has shape {region_shape}"
            )

        encoding = decoded.encoding
        encoding.pop("char_dim_name", None)
        units = None
        if _contains_datetime_like_objects(var):
            units = decoded.attrs.get("units")
            if units is None:
                raise ValueError(
                    f"cannot write {var.dtype} values to variable {name!r}, which "
                    "already exists without time units"
                )
            if "since" in units:
                units = times._cleanup_netcdf_time_units(units)
                encoding["calendar"] = decoded.attrs.get("calendar", "standard")
            encoding["units"] = units

        var = var.copy(deep=False)
        var.encoding = encoding
        encoded = self.encode({name: var}, {})[0][name]

        # eagerly encoded times get other units if the existing ones do not fit
        if units is not None and encoded.attrs["units"] not in {units, units.encode()}:
            raise ValueError(
                f"values of variable {name!r} cannot be represented as "
                f"{existing.dtype} with the units {units!r} of the existing variable"
            )

        if encoded.ndim != existing.ndim:
            raise ValueError(
                f"cannot write {var.dtype} values to variable {name!r}, which "
                f"already exists with dtype {existing.dtype}"
            )
        if (
            var.dtype.kind in "iu"
            and encoded.dtype.kind in "iu"
            and not is_chunked_array(var._data)
            and not {"scale_factor", "add_offset", "_Unsigned"} & existing.attrs.keys()
            and not np.array_equal(encoded.values, var.values)
        ):
            raise ValueError(
                f"values of variable {name!r} do not fit in the {existing.dtype} "
                "dtype of the existing variable"
            )
        if encoded.ndim > len(key):
            # strings are stored as fixed-width character arrays
            char_dim = encoded.dims[-1]
            padding = existing.shape[-1] - encoded.shape[-1]
            if padding < 0:
                raise ValueError(
                    f"strings of variable {name!r} are too long for the existing "
                    f"variable: {encoded.shape[-1]} > {existing.shape[-1]}"
                )
            if padding:
                empty = full_like(encoded.isel({char_dim: [0] * padding}), b"")
                encoded = Variable.concat([encoded, empty], dim=char_dim)
            key += (slice(0, existing.shape[-1]),)

        return encoded.data, existing._data.array, key  # type: ignore[union-attr]


class BackendEntrypoint:
    """Main interface for the backend plugins.

    ``BackendEntrypoint`` is a class container and it is the main interface
    for the backend plugins, see :ref:`rst-backend-entrypoint`.
    It shall implement:

    - ``open_dataset`` method: it shall implement reading from file, variables
      decoding and it returns an instance of :py:class:`~xarray.Dataset`.
      It shall take in input at least ``filename_or_obj`` argument and
      ``drop_variables`` keyword argument.
      For more details see :ref:`rst-open-dataset`.
    - ``guess_can_open`` method: it shall return ``True`` if the backend is able to open
      ``filename_or_obj``, ``False`` otherwise. The implementation of this
      method is not mandatory.
    - ``open_datatree`` method: it shall implement reading from file, variables
      decoding and it returns an instance of :py:class:`~xarray.DataTree`.
      It shall take in input at least ``filename_or_obj`` argument. The
      implementation of this method is not mandatory. For more details see
      :ref:`rst-open-datatree`.

    Attributes
    ----------
    open_dataset_parameters : tuple, default: None
        A list of ``open_dataset`` method parameters.
        The setting of this attribute is not mandatory.
    description : str, default: ""
        A short string describing the engine.
        The setting of this attribute is not mandatory.
    url : str, default: ""
        A string with the URL to the backend's documentation.
        The setting of this attribute is not mandatory.
    supports_groups : bool, default: False
        Whether the backend supports opening groups (via open_datatree and
        open_groups_as_dict) or not.
    """

    open_dataset_parameters: ClassVar[tuple | None] = None
    description: ClassVar[str] = ""
    url: ClassVar[str] = ""
    supports_groups: ClassVar[bool] = False

    def __repr__(self) -> str:
        txt = f"<{type(self).__name__}>"
        if self.description:
            txt += f"\n  {self.description}"
        if self.url:
            txt += f"\n  Learn more at {self.url}"
        return txt

    def open_dataset(
        self,
        filename_or_obj: T_PathFileOrDataStore,
        *,
        drop_variables: str | Iterable[str] | None = None,
    ) -> Dataset:
        """Backend open_dataset method used by :py:func:`~xarray.open_dataset`."""
        raise NotImplementedError()

    def guess_can_open(
        self,
        filename_or_obj: T_PathFileOrDataStore,
    ) -> bool:
        """Backend guess_can_open method used by :py:func:`~xarray.open_dataset`."""
        return False

    def open_datatree(
        self,
        filename_or_obj: T_PathFileOrDataStore,
        *,
        drop_variables: str | Iterable[str] | None = None,
    ) -> DataTree:
        """Backend open_datatree method used by Xarray in :py:func:`~xarray.open_datatree`.

        If implemented, set the class variable supports_groups to True.
        """
        raise NotImplementedError()

    def open_groups_as_dict(
        self,
        filename_or_obj: T_PathFileOrDataStore,
        *,
        drop_variables: str | Iterable[str] | None = None,
    ) -> dict[str, Dataset]:
        """Open a dictionary mapping from group names to Datasets.

        Called by :py:func:`~xarray.open_groups`.
        This function exists to provide a universal way to open all groups in a file,
        before applying any additional consistency checks or requirements necessary
        to create a `DataTree` object (typically done using :py:meth:`~xarray.DataTree.from_dict`).

        If implemented, set the class variable supports_groups to True.
        """
        raise NotImplementedError()


# mapping of engine name to (module name, BackendEntrypoint Class)
BACKEND_ENTRYPOINTS: dict[str, tuple[str | None, type[BackendEntrypoint]]] = {}


def _is_likely_dap_url(url: str) -> bool:
    """Determine if a URL is likely an OPeNDAP (DAP) endpoint.

    The decision is based on known protocols, server software path patterns,
    and file extensions.

    Parameters
    ----------
    url : str

    Returns
    -------
        True if the URL matches common DAP patterns, False otherwise.
    """
    if not url:
        return False

    url_lower = url.lower()

    # For remote URIs, check for DAP server software path patterns
    if is_remote_uri(url_lower):
        dap_path_patterns = (
            "/dodsc/",  # THREDDS Data Server (TDS) DAP endpoint (case-insensitive)
            "/dods/",  # GrADS Data Server (GDS) DAP endpoint
            "/opendap/",  # Generic OPeNDAP/Hyrax server
            "/erddap/",  # ERDDAP data server
            "/dap2/",  # Explicit DAP2 version in path
            "/dap4/",  # Explicit DAP4 version in path
            "/dap/",
        )
        return any(pattern in url_lower for pattern in dap_path_patterns)

    return False
