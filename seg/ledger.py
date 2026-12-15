"""Append-only JSONL ledger shared by all arms. Locks are released on process exit."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

if os.name == "nt":
    import errno
    import msvcrt
else:
    import fcntl


@contextmanager
def _guard(stream, *, writing):
    """Lock the open ledger itself, including on first append to an empty file."""
    fd = stream.fileno()
    if os.name == "nt":
        # _locking uses the current offset. Always use byte zero, including on unlock.
        stream.seek(0)
        mode = msvcrt.LK_NBLCK if writing else msvcrt.LK_NBRLCK
        while True:
            try:
                msvcrt.locking(fd, mode, 1)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(.025)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX if writing else fcntl.LOCK_SH)
    try:
        yield
    finally:
        if os.name == "nt":
            stream.seek(0)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _writer(runs_dir: str | Path):
    p = Path(runs_dir) / "ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+b") as stream, _guard(stream, writing=True):
        yield stream


@contextmanager
def locked(runs_dir: str | Path):
    """Serialize a short protocol update with ledger access. Non-reentrant: do not call read/append inside."""
    with _writer(runs_dir):
        yield


def append(runs_dir: str | Path, rec: dict) -> None:
    with _writer(runs_dir) as stream:
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
        stream.seek(0, os.SEEK_END)
        stream.write((json.dumps(row, default=float) + "\n").encode("utf-8"))
        stream.flush()  # Flush while locked so readers never observe a buffered partial line.


def read(runs_dir: str | Path) -> list[dict]:
    p = Path(runs_dir) / "ledger.jsonl"
    try:
        stream = p.open("rb")
    except FileNotFoundError:
        return []
    with stream, _guard(stream, writing=False):
        snapshot = stream.read()
    return [json.loads(line) for line in snapshot.splitlines() if line.strip()]
