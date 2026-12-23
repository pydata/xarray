from __future__ import annotations

import atexit
import os
import threading
import uuid
from collections.abc import Callable, Hashable, Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, suppress
from typing import Any, Literal, cast, override

from xarray.backends.common import _get_file_stamp
from xarray.backends.locks import acquire
from xarray.backends.lru_cache import LRUCache
from xarray.core import utils
from xarray.core.options import OPTIONS
from xarray.core.types import Closable, Lock

# Files are pinned while in use inside CachingFileManager.acquire_context().
# A pinned file evicted from FILE_CACHE by another thread is not closed right
# away, as that thread may still be reading from it. Instead it is parked in
# _EVICTED_PINNED until it is acquired again or the last user unpins it.
_PIN_COUNTS: dict[Any, int] = {}
_EVICTED_PINNED: dict[Any, Closable] = {}


def _close_unless_pinned(key: Any, file: Closable) -> None:
    with _PIN_LOCK:
        if _PIN_COUNTS.get(key):
            _EVICTED_PINNED[key] = file
            return
    file.close()


# Global cache for storing open files.
FILE_CACHE: LRUCache[Any, Closable] = LRUCache(
    maxsize=OPTIONS["file_cache_maxsize"], on_evict=_close_unless_pinned
)
assert FILE_CACHE.maxsize, "file cache must be at least size one"

# Guards the pin state. It is the reentrant lock of FILE_CACHE, as evicting a
# file from the cache updates the pin state while holding the cache's lock, and
# garbage collection can run a manager's __del__, which closes its file and
# removes it from the cache, while a thread holds either. Separate locks could
# deadlock there.
_PIN_LOCK = FILE_CACHE._lock

# Number of managers that have not closed each cache entry.
REF_COUNTS: dict[Any, int] = {}

_OMIT_MODE = utils.ReprObject("<omitted>")


def _file_identity(path: Any) -> tuple[int, int] | None:
    """(device, inode) of a local path, or None if it cannot be stat'ed."""
    if not isinstance(path, str) or utils.is_remote_uri(path):
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino)


def _close_cached_file[T: Closable](cache: MutableMapping[Any, T], key: Any) -> None:
    """Close the file cached under ``key``, also if it was evicted while pinned.

    The caller must hold the lock of the file's manager.
    """
    file = cache.pop(key, None)
    with _PIN_LOCK:
        evicted = _EVICTED_PINNED.pop(key, None)
    for f in (file, evicted):
        if f is not None:
            f.close()


def _close_when_unlocked[T: Closable](
    cache: MutableMapping[Any, T],
    key: Any,
    lock: Lock,
    ref_counts: Mapping[Any, int],
) -> None:
    """Close the file cached under ``key`` once ``lock`` is free.

    Runs in a separate thread, see ``CachingFileManager.__del__``.
    """
    with lock:
        # a new manager for the same file, e.g. unpickled, may use it by now
        with _PIN_LOCK:
            if key not in ref_counts:
                _close_cached_file(cache, key)


class FileManager[T_File: Closable]:
    """Manager for acquiring and closing a file object.

    Use FileManager subclasses (CachingFileManager in particular) on backend
    storage classes to automatically handle issues related to keeping track of
    many open files and transferring them between multiple processes.
    """

    def acquire(self, needs_lock: bool = True) -> T_File:
        """Acquire the file object from this manager."""
        raise NotImplementedError()

    def acquire_context(
        self, needs_lock: bool = True
    ) -> AbstractContextManager[T_File]:
        """Context manager for acquiring a file. Yields a file object.

        The context manager unwinds any actions taken as part of acquisition
        (i.e., removes it from any cache) if an exception is raised from the
        context. It *does not* automatically close the file.
        """
        raise NotImplementedError()

    def close(self, needs_lock: bool = True) -> None:
        """Close the file object associated with this manager, if needed."""
        raise NotImplementedError()

    def prevent_reopen(self) -> None:
        """Make acquiring the file fail instead of opening it again.

        Does nothing for managers that never open a file again.
        """


class CachingFileManager[T_File: Closable](FileManager[T_File]):
    """Wrapper for automatically opening and closing file objects.

    Unlike files, CachingFileManager objects can be safely pickled and passed
    between processes. They should be explicitly closed to release resources,
    but a per-process least-recently-used cache for open files ensures that you
    can safely create arbitrarily large numbers of FileManager objects.

    Don't directly close files acquired from a FileManager. Instead, call
    FileManager.close(), which ensures that closed files are removed from the
    cache as well.

    Example usage::

        manager = FileManager(open, "example.txt", mode="w")
        f = manager.acquire()
        f.write(...)
        manager.close()  # ensures file is closed

    Note that as long as previous files are still cached, acquiring a file
    multiple times from the same FileManager is essentially free::

        f1 = manager.acquire()
        f2 = manager.acquire()
        assert f1 is f2

    """

    def __init__(
        self,
        opener: Callable[..., T_File],
        *args: Any,
        mode: Any = _OMIT_MODE,
        kwargs: Mapping[str, Any] | None = None,
        lock: Lock | Literal[False] | None = None,
        cache: MutableMapping[Any, T_File] | None = None,
        manager_id: Hashable | None = None,
        ref_counts: dict[Any, int] | None = None,
        share: bool = False,
    ):
        """Initialize a CachingFileManager.

        The cache, manager_id and ref_counts arguments exist solely to
        facilitate dependency injection, and should only be set for tests.

        Parameters
        ----------
        opener : callable
            Function that when called like ``opener(*args, **kwargs)`` returns
            an open file object. The file object must implement a ``close()``
            method.
        *args
            Positional arguments for opener. A ``mode`` argument should be
            provided as a keyword argument (see below). All arguments must be
            hashable.
        mode : optional
            If provided, passed as a keyword argument to ``opener`` along with
            ``**kwargs``. ``mode='w' `` has special treatment: after the first
            call it is replaced by ``mode='a'`` in all subsequent function to
            avoid overriding the newly created file.
        kwargs : dict, optional
            Keyword arguments for opener, excluding ``mode``. All values must
            be hashable.
        lock : duck-compatible threading.Lock, optional
            Lock to use when modifying the cache inside acquire() and close().
            By default, uses a new threading.Lock() object. If set, this object
            should be pickleable.
        cache : MutableMapping, optional
            Mapping to use as a cache for open files. By default, uses xarray's
            global LRU file cache. Because ``cache`` typically points to a
            global variable and contains non-picklable file objects, an
            unpickled FileManager objects will be restored with the default
            cache.
        manager_id : hashable, optional
            Identifier for this CachingFileManager.
        ref_counts : dict, optional
            Optional dict to use for keeping track the number of references to
            the same file.
        share : bool, optional
            Share a cached file with other managers using the same opener and
            arguments until the last manager closes. Shared managers must use
            the same lock. Only use for read-only files where sharing a live
            handle is safe.
        """
        self._opener = opener
        self._args = args
        self._mode = mode
        self._kwargs = {} if kwargs is None else dict(kwargs)

        if lock is None or lock is False:
            self._use_default_lock = True
            self._lock: Lock = _PIN_LOCK if share else threading.Lock()
        else:
            self._use_default_lock = False
            self._lock = lock

        # cache[self._key] stores the file associated with this object.
        if cache is None:
            cache = cast(MutableMapping[Any, T_File], FILE_CACHE)
        self._cache: MutableMapping[Any, T_File] = cache
        if manager_id is None:
            # Shared managers use the same cache entry; other managers open
            # separate files, including after a previous manager closes.
            manager_id = "shared" if share else str(uuid.uuid4())
        self._manager_id = manager_id
        self._share = share
        self._key = self._make_key()
        self._joined = False
        self._can_reopen = True

        # ref_counts[self._key] stores the number of managers that have not
        # closed this file. A closed manager joins again if it acquires a file.
        if ref_counts is None:
            ref_counts = REF_COUNTS
        self._ref_counter = _RefCounter(ref_counts)
        self._join()

    def _join(self) -> None:
        """Count this manager as a user of its file until it closes."""
        if self._joined:
            return
        with _PIN_LOCK:
            if not self._joined:
                self._ref_counter.increment(self._key)
                self._joined = True

    def _leave(self) -> int | None:
        """Stop using the file and return its remaining manager count.

        The caller must hold _PIN_LOCK through any resulting cache removal.
        """
        if not self._joined:
            return None
        self._joined = False
        return self._ref_counter.decrement(self._key)

    def _make_key(self) -> _HashedSequence:
        """Make a key for caching files in the LRU cache."""
        value = (
            self._opener,
            self._args,
            "a" if self._mode == "w" else self._mode,
            tuple(sorted(self._kwargs.items())),
            self._manager_id,
            # A shared manager must not hand out a handle opened for a file
            # that has since been replaced at the same path (GH12034).
            _file_identity(self._args[0]) if self._share and self._args else None,
        )
        return _HashedSequence(value)

    @contextmanager
    def _optional_lock(self, needs_lock: bool):
        """Context manager for optionally acquiring a lock."""
        if needs_lock:
            with self._lock:
                yield
        else:
            yield

    @override
    def acquire(self, needs_lock: bool = True) -> T_File:
        """Acquire a file object from the manager.

        A new file is only opened if it has expired from the
        least-recently-used cache.

        This method uses a lock, which ensures that it is thread-safe. You can
        safely acquire a file in multiple threads at the same time, as long as
        the underlying file object is thread-safe.

        Returns
        -------
        file-like
            An open file object, as returned by ``opener(*args, **kwargs)``.
        """
        file, _ = self._acquire_with_cache_info(needs_lock)
        return file

    @contextmanager
    @override
    def acquire_context(self, needs_lock: bool = True) -> Iterator[T_File]:
        """Context manager for acquiring a file.

        The file stays open until the context exits, even if it is evicted
        from the cache in the meantime.

        Yields
        ------
        file
            The acquired file.
        """
        with self._pinned():
            file, cached = self._acquire_with_cache_info(needs_lock)
            try:
                yield file
            except Exception:
                if not cached:
                    self.close(needs_lock)
                raise

    @contextmanager
    def _pinned(self) -> Iterator[None]:
        """Keep the file open while in use, even if it is evicted meanwhile."""
        with _PIN_LOCK:
            _PIN_COUNTS[self._key] = _PIN_COUNTS.get(self._key, 0) + 1
        try:
            yield
        finally:
            with _PIN_LOCK:
                count = _PIN_COUNTS.pop(self._key) - 1
                if count:
                    _PIN_COUNTS[self._key] = count
                    file = None
                else:
                    file = _EVICTED_PINNED.pop(self._key, None)
            if file is not None:
                file.close()

    def _acquire_with_cache_info(self, needs_lock: bool = True) -> tuple[T_File, bool]:
        """Acquire a file, returning the file and whether it was cached."""
        with self._optional_lock(needs_lock):
            if not self._can_reopen:
                raise RuntimeError("cannot reopen a file after its write failed")
            self._join()
            try:
                file = self._cache[self._key]
            except KeyError:
                with _PIN_LOCK:
                    evicted = _EVICTED_PINNED.pop(self._key, None)
                if evicted is not None:
                    # still open because it is in use, so reuse it
                    file = cast(T_File, evicted)
                    self._cache[self._key] = file
                    return file, True
                kwargs = self._kwargs
                if self._mode is not _OMIT_MODE:
                    kwargs = kwargs.copy()
                    kwargs["mode"] = self._mode
                file = self._opener(*self._args, **kwargs)
                if self._mode == "w":
                    # ensure file doesn't get overridden when opened again
                    self._mode = "a"
                self._cache[self._key] = file
                return file, False
            else:
                return file, True

    @override
    def close(self, needs_lock: bool = True) -> None:
        """Explicitly close any associated file object (if necessary)."""
        # TODO: remove needs_lock if/when we have a reentrant lock in
        # dask.distributed: https://github.com/dask/dask/issues/3832
        with self._optional_lock(needs_lock):
            with _PIN_LOCK:
                count = self._leave()
                if count is not None and (not self._share or count == 0):
                    _close_cached_file(self._cache, self._key)

    @override
    def prevent_reopen(self) -> None:
        """Make acquiring the file fail instead of opening it again."""
        self._can_reopen = False

    def __del__(self) -> None:
        # If we're the only CachingFileManager referencing an unclosed file,
        # remove it from the cache upon garbage collection.
        #
        # We keep track of our own reference count because we don't want to
        # close files if another identical file manager needs it. This can
        # happen if a CachingFileManager is pickled and unpickled without
        # closing the original file.
        with _PIN_LOCK:
            can_close = self._leave() == 0
            has_file = can_close and self._key in self._cache
            if has_file:
                if acquire(self._lock, blocking=False):
                    try:
                        _close_cached_file(self._cache, self._key)
                    finally:
                        self._lock.release()
                else:
                    # Another thread holds the lock. Waiting here could deadlock
                    # because garbage collection can run __del__ anywhere.
                    # Close in a separate thread once the lock is free (GH11088).
                    with suppress(RuntimeError):
                        threading.Thread(
                            target=_close_when_unlocked,
                            args=(
                                self._cache,
                                self._key,
                                self._lock,
                                self._ref_counter._counts,
                            ),
                            name="xarray-close-file",
                            daemon=True,
                        ).start()

        if has_file and OPTIONS["warn_for_unclosed_files"]:
            utils.emit_user_level_warning(
                f"deallocating {self}, but file is not already closed. "
                "This may indicate a bug.",
                RuntimeWarning,
            )

    def __getstate__(self):
        """State for pickling."""
        # cache is intentionally omitted: we don't want to try to serialize
        # these global objects.
        lock = None if self._use_default_lock else self._lock
        return (
            self._opener,
            self._args,
            self._mode,
            self._kwargs,
            lock,
            self._manager_id,
            self._share,
        )

    def __setstate__(self, state) -> None:
        """Restore from a pickle."""
        opener, args, mode, kwargs, lock, manager_id, share = state
        self.__init__(  # type: ignore[misc]
            opener,
            *args,
            mode=mode,
            kwargs=kwargs,
            lock=lock,
            manager_id=manager_id,
            share=share,
        )

    def __dask_tokenize__(self) -> object:
        """Token for dask so arrays with the same token are treated as the same data.

        A file opened for reading is identified by what is opened (the opener,
        its arguments, the mode, and the keyword arguments) and by the
        modification time of a local file, so that managers opening the same
        file the same way get the same token. The
        manager id and the lock are left out, as they don't change the data
        (GH11814).

        Files opened in any other mode, and instances of subclasses of
        ``CachingFileManager``, get a random token: a file opened for writing
        may change at any time, and a subclass may have state that changes the
        data.

        """
        from dask.base import normalize_token

        if type(self) is not CachingFileManager or self._mode != "r":
            return uuid.uuid4().hex
        stamp = _get_file_stamp(self._args[0]) if self._args else None
        return normalize_token(
            (type(self), self._opener, self._args, self._mode, self._kwargs, stamp)
        )

    def __repr__(self) -> str:
        args_string = ", ".join(map(repr, self._args))
        if self._mode is not _OMIT_MODE:
            args_string += f", mode={self._mode!r}"
        return (
            f"{type(self).__name__}({self._opener!r}, {args_string}, "
            f"kwargs={self._kwargs}, manager_id={self._manager_id!r})"
        )


class _RefCounter:
    """Class for keeping track of reference counts."""

    def __init__(self, counts):
        self._counts = counts
        self._lock = threading.Lock()

    def increment(self, name):
        with self._lock:
            count = self._counts[name] = self._counts.get(name, 0) + 1
        return count

    def decrement(self, name):
        with self._lock:
            count = self._counts[name] - 1
            if count:
                self._counts[name] = count
            else:
                del self._counts[name]
        return count


class _HashedSequence(list):
    """Speedup repeated look-ups by caching hash values.

    Based on what Python uses internally in functools.lru_cache.

    Python doesn't perform this optimization automatically:
    https://bugs.python.org/issue1462796
    """

    def __init__(self, tuple_value):
        self[:] = tuple_value
        self.hashvalue = hash(tuple_value)

    def __hash__(self) -> int:  # type: ignore[override]
        return self.hashvalue


def _get_none() -> None:
    return None


class PickleableFileManager[T_File: Closable](FileManager[T_File]):
    """File manager that supports pickling by reopening a file object.

    Use PickleableFileManager for wrapping file-like objects that do not natively
    support pickling (e.g., netCDF4.Dataset and h5netcdf.File) in cases where a
    global cache is not desirable (e.g., for netCDF files opened from bytes in
    memory, or from existing file objects).
    """

    def __init__(
        self,
        opener: Callable[..., T_File],
        *args: Any,
        mode: Any = _OMIT_MODE,
        lock: Lock | Literal[False] | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ):
        kwargs = {} if kwargs is None else dict(kwargs)
        self._opener = opener
        self._args = args
        self._mode = "a" if mode == "w" else mode
        self._kwargs = kwargs
        self._lock = lock

        # Note: No need for locking with PickleableFileManager, because all
        # opening of files happens in the constructor.
        if mode != _OMIT_MODE:
            kwargs = kwargs | {"mode": mode}
        self._file: T_File | None = opener(*args, **kwargs)

    @property
    def _closed(self) -> bool:
        # If opener() raised an error in the constructor, _file may not be set
        return getattr(self, "_file", None) is None

    def _get_unclosed_file(self) -> T_File:
        if self._closed:
            raise RuntimeError("file is closed")
        file = self._file
        assert file is not None
        return file

    @override
    def acquire(self, needs_lock: bool = True) -> T_File:
        del needs_lock  # unused
        return self._get_unclosed_file()

    @contextmanager
    @override
    def acquire_context(self, needs_lock: bool = True) -> Iterator[T_File]:
        del needs_lock  # unused
        yield self._get_unclosed_file()

    @override
    def close(self, needs_lock: bool = True) -> None:
        if not self._closed:
            file = self._get_unclosed_file()
            if needs_lock and self._lock:
                with self._lock:
                    file.close()
            else:
                file.close()
            self._file = None
            # Remove all references to opener arguments, so they can be garbage
            # collected.
            self._args = ()
            self._mode = _OMIT_MODE
            self._kwargs = {}

    def __del__(self) -> None:
        if not self._closed:
            self.close()

            if OPTIONS["warn_for_unclosed_files"]:
                utils.emit_user_level_warning(
                    f"deallocating {self}, but file is not already closed. "
                    "This may indicate a bug.",
                    RuntimeWarning,
                )

    def __getstate__(self):
        # file is intentionally omitted: we want to open it again
        opener = _get_none if self._closed else self._opener
        return (opener, self._args, self._mode, self._lock, self._kwargs)

    def __setstate__(self, state) -> None:
        opener, args, mode, lock, kwargs = state
        self.__init__(opener, *args, mode=mode, lock=lock, kwargs=kwargs)  # type: ignore[misc]

    def __repr__(self) -> str:
        if self._closed:
            return f"<closed {type(self).__name__}>"
        args_string = ", ".join(map(repr, self._args))
        if self._mode is not _OMIT_MODE:
            args_string += f", mode={self._mode!r}"
        kwargs = (
            self._kwargs | {"memory": utils.ReprObject("...")}
            if "memory" in self._kwargs
            else self._kwargs
        )
        return f"{type(self).__name__}({self._opener!r}, {args_string}, {kwargs=})"


@atexit.register
def _remove_del_methods():
    # We don't need to close unclosed files at program exit, and may not be able
    # to, because Python is cleaning up imports / globals.
    del CachingFileManager.__del__
    del PickleableFileManager.__del__


class DummyFileManager[T_File: Closable](FileManager[T_File]):
    """FileManager that simply wraps an open file in the FileManager interface."""

    def __init__(
        self,
        value: T_File,
        *,
        close: Callable[[], None] | None = None,
        lock: Lock | Literal[False] | None = None,
    ):
        if close is None:
            close = value.close
        self._lock = lock
        self._value = value
        self._close = close

    @override
    def acquire(self, needs_lock: bool = True) -> T_File:
        del needs_lock  # unused
        return self._value

    @contextmanager
    @override
    def acquire_context(self, needs_lock: bool = True) -> Iterator[T_File]:
        del needs_lock  # unused
        yield self._value

    @override
    def close(self, needs_lock: bool = True) -> None:
        if needs_lock and self._lock:
            with self._lock:
                self._close()
        else:
            self._close()
