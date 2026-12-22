"""Portable shared (reader) / exclusive (writer) inter-process file locks.

* POSIX: ``fcntl.flock`` with ``LOCK_SH`` / ``LOCK_EX``.
* Windows: ``LockFileEx`` (shared unless ``LOCKFILE_EXCLUSIVE_LOCK``) via ctypes.
* Fallback (neither available): ``filelock.FileLock`` -- exclusive for readers
  too, i.e. correct but without reader parallelism (the legacy behaviour).

Locks are advisory and block until acquired. They protect a cache entry while a
reader has the published file open (Windows cannot ``os.replace`` an open file)
and serialise writers so an entry is built once.

Shared filesystems: ``flock`` locks are released by the kernel when the holder dies
(a killed Slurm task leaves the ``.lock`` file but never a held lock). On Lustre they
are coherent across nodes only with the ``flock`` mount option; with ``localflock``
they are node-local, and with ``noflock`` ``flock`` fails with ENOSYS/EOPNOTSUPP. In
that last case the lock degrades to a no-op with a one-time warning: cache entries are
still published atomically (temp file + ``os.replace``), so readers never see partial
data; at worst two tasks build the same entry.
"""

from __future__ import annotations

import contextlib
import errno
import os
import warnings
from pathlib import Path
from typing import Iterator

try:  # POSIX
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

_WINDOWS = os.name == "nt"
# flock not supported by the filesystem (e.g. Lustre mounted with noflock, some NFS setups)
_UNSUPPORTED_ERRNOS = {errno.ENOSYS, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.ENOLCK}
_warned_unsupported: set[str] = set()


def _flock_unsupported(error: OSError, path: Path) -> bool:
    if error.errno not in _UNSUPPORTED_ERRNOS:
        return False
    directory = str(path.parent)
    if directory not in _warned_unsupported:
        _warned_unsupported.add(directory)
        warnings.warn(f"file locks are not supported under {directory} ({error}); continuing without locks "
                      "(entries are still published atomically, an entry may be built twice)", RuntimeWarning,
                      stacklevel=3)
    return True


def _windows_lock(fd: int, exclusive: bool) -> None:  # pragma: no cover - platform specific
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wt.HANDLE(msvcrt.get_osfhandle(fd))
    flags = 0x2 if exclusive else 0x0   # LOCKFILE_EXCLUSIVE_LOCK
    overlapped = _Overlapped()
    if not kernel32.LockFileEx(handle, wt.DWORD(flags), wt.DWORD(0), wt.DWORD(1), wt.DWORD(0),
                               ctypes.byref(overlapped)):
        raise OSError(ctypes.get_last_error(), "LockFileEx failed")


def _windows_unlock(fd: int) -> None:  # pragma: no cover - platform specific
    import ctypes
    import ctypes.wintypes as wt
    import msvcrt

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wt.HANDLE(msvcrt.get_osfhandle(fd))
    overlapped = _Overlapped()
    kernel32.UnlockFileEx(handle, wt.DWORD(0), wt.DWORD(1), wt.DWORD(0), ctypes.byref(overlapped))


class ReadWriteFileLock:
    """``with lock.shared(): ...`` for readers, ``with lock.exclusive(): ...`` for writers."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    @property
    def backend(self) -> str:
        if fcntl is not None:
            return "fcntl.flock"
        if _WINDOWS:
            return "LockFileEx"
        return "filelock.FileLock(exclusive)"

    @contextlib.contextmanager
    def _acquire(self, exclusive: bool) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fcntl is None and not _WINDOWS:  # pragma: no cover - exotic platforms
            from filelock import FileLock

            with FileLock(str(self.path)):
                yield
            return
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            locked = True
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                except OSError as error:
                    if not _flock_unsupported(error, self.path):
                        raise
                    locked = False
            else:
                _windows_lock(fd, exclusive)
            try:
                yield
            finally:
                if locked:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    else:
                        _windows_unlock(fd)
        finally:
            os.close(fd)

    def shared(self) -> contextlib.AbstractContextManager[None]:
        return self._acquire(False)

    def exclusive(self) -> contextlib.AbstractContextManager[None]:
        return self._acquire(True)
