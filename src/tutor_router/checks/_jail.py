"""Process lockdown used by the code sandbox and the math checker.

This file uses only the standard library because the code sandbox copies its source
into the generated runner script, which starts with ``python -I -S`` (no site-packages,
no script directory on ``sys.path``).

Layers, from strongest to weakest:

1. Resource limits (address space, CPU seconds, file size, open files).
2. A fresh user + network namespace, when the kernel allows it, so the process has
   no network interface but a down loopback.
3. A ``sys.addaudithook`` hook that refuses sockets, new processes, ctypes, signals,
   rewriting function code, and file access outside the allowed roots.

The parent adds a wall-clock timeout, an empty environment and a fresh temp dir.
None of this is a hardened security boundary; run untrusted public traffic inside a
container with ``--network none`` as well.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable

_BLOCKED_PREFIXES = (
    "socket.",
    "subprocess.",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
    "os.forkpty",
    "pty.",
    "ctypes.",
    "winreg.",
    "webbrowser.",
)
_BLOCKED_EVENTS = {
    "os.system",
    "os.kill",
    "os.killpg",
    "signal.pthread_kill",
    "os.setxattr",
    "os.removexattr",
    "urllib.Request",
    "http.client.connect",
    "ftplib.connect",
    "smtplib.connect",
    "imaplib.open",
    "poplib.connect",
    "telnetlib.Telnet.open",
    "mmap.__new__",
}
_BLOCKED_IMPORTS = {"ctypes", "_ctypes", "_posixsubprocess", "_testcapi", "_xxsubinterpreters"}
_PATH_EVENTS_WRITE = {
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.symlink",
    "os.link",
    "os.truncate",
    "os.utime",
    "shutil.rmtree",
    "shutil.copyfile",
    "shutil.copymode",
    "shutil.copystat",
    "shutil.move",
}
_PATH_EVENTS_READ = {"os.listdir", "os.scandir", "glob.glob", "os.walk"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_DEV_READ_OK = ("/dev/null", "/dev/urandom", "/dev/random", "/dev/zero")


def _real(path: object) -> str | None:
    if isinstance(path, int):
        return None  # already-open descriptor; access was checked when it was opened
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        return None
    return os.path.realpath(path)


def _inside(path: str, roots: Iterable[str]) -> bool:
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def _limit(resource_id: int, value: int) -> None:
    import resource

    _soft, hard = resource.getrlimit(resource_id)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(resource_id, (value, value if hard == resource.RLIM_INFINITY else hard))


def isolate_network() -> str:
    """Move into a new user and network namespace. Returns the isolation actually got."""
    unshare = getattr(os, "unshare", None)
    flags = getattr(os, "CLONE_NEWUSER", 0) | getattr(os, "CLONE_NEWNET", 0)
    if unshare is None or not flags:
        return "audit-hook"
    try:
        unshare(flags)
    except OSError:
        return "audit-hook"
    return "namespace+audit-hook"


def lockdown(
    *,
    memory_mb: int,
    cpu_seconds: int,
    write_root: str,
    read_roots: Iterable[str] = (),
    max_file_mb: int = 8,
) -> str:
    """Apply every layer to the current process. Returns a short isolation label."""
    import resource
    import sysconfig

    _limit(resource.RLIMIT_AS, memory_mb * 1024 * 1024)
    _limit(resource.RLIMIT_CPU, max(1, cpu_seconds))
    _limit(resource.RLIMIT_FSIZE, max_file_mb * 1024 * 1024)
    _limit(resource.RLIMIT_NOFILE, 64)
    _limit(resource.RLIMIT_CORE, 0)

    isolation = isolate_network()

    write_roots = {os.path.realpath(write_root)}
    readable = set(write_roots)
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        path = sysconfig.get_paths().get(key)
        if path:
            readable.add(os.path.realpath(path))
    for path in read_roots:
        readable.add(os.path.realpath(path))
    readable_roots = tuple(sorted(readable))
    writable_roots = tuple(sorted(write_roots))

    def hook(event: str, args: tuple[object, ...]) -> None:
        if event in _BLOCKED_EVENTS or event.startswith(_BLOCKED_PREFIXES):
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "import" and args and str(args[0]).split(".")[0] in _BLOCKED_IMPORTS:
            raise PermissionError(f"sandbox: importing {args[0]} is not allowed")
        if (
            event == "object.__setattr__"
            and len(args) > 1
            and args[1] in {"__code__", "__globals__"}
        ):
            raise PermissionError("sandbox: rewriting function code is not allowed")
        if event == "open":
            path = _real(args[0])
            if path is None:
                return
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if writing:
                if not _inside(path, writable_roots):
                    raise PermissionError(f"sandbox: writing {path} is not allowed")
            elif not (_inside(path, readable_roots) or path in _DEV_READ_OK):
                raise PermissionError(f"sandbox: reading {path} is not allowed")
            return
        if event in _PATH_EVENTS_WRITE:
            for arg in args[:2]:
                if isinstance(arg, (str, bytes, os.PathLike)):
                    path = _real(arg)
                    if path is not None and not _inside(path, writable_roots):
                        raise PermissionError(f"sandbox: {event} on {path} is not allowed")
            return
        if event in _PATH_EVENTS_READ and args:
            arg = args[0]
            if isinstance(arg, (str, bytes, os.PathLike)):
                path = _real(arg)
                if path is not None and not _inside(path, readable_roots):
                    raise PermissionError(f"sandbox: listing {path} is not allowed")

    sys.addaudithook(hook)
    return isolation
