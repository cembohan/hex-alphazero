"""Append-only text files with one JSON record per line."""
import json
import math
import os
from pathlib import Path


def _clean(x):
    """Plain Python values only. NaN and infinity become text, because JSON has no way to write them."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if x is None or isinstance(x, (bool, str, int)):
        return x
    if hasattr(x, "item"):  # numpy and torch scalars
        return _clean(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    raise TypeError(f"cannot record a {type(x).__name__}")


def dumps(record):
    return json.dumps(_clean(record), separators=(",", ":"), allow_nan=False)


class Writer:
    """Appends records. Each line reaches the operating system at once, so a crash of ours loses nothing."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _drop_unfinished_line(self.path)
        self._file = open(self.path, "ab")

    def write(self, record):
        self.write_many([record])

    def write_many(self, records):
        self._file.write(b"".join(dumps(r).encode() + b"\n" for r in records))
        self._file.flush()

    def sync(self):
        """Wait until everything is really on the disk, safe even from a power cut."""
        os.fsync(self._file.fileno())

    def close(self):
        if not self._file.closed:
            os.fsync(self._file.fileno())
            self._file.close()


def _drop_unfinished_line(path):
    """After a power cut the last line can be cut short. Remove it so the next record starts cleanly."""
    if not path.exists():
        return
    with open(path, "rb+") as f:
        end = f.seek(0, os.SEEK_END)
        keep, block = end, b""
        while keep > 0 and b"\n" not in block:
            start = max(0, keep - 65536)
            f.seek(start)
            block = f.read(keep - start)
            keep = start
        good = keep + block.rfind(b"\n") + 1
        if good != end:
            f.truncate(good)


class Reader:
    """Reads new complete lines each time `read` is called, so a file can be followed while it grows."""

    def __init__(self, path):
        self.path, self._at = Path(path), 0

    def read(self):
        if not self.path.exists():
            return []
        with open(self.path, "rb") as f:
            f.seek(self._at)
            data = f.read()
        data = data[: data.rfind(b"\n") + 1]
        self._at += len(data)
        return [json.loads(line) for line in data.splitlines()]


def read(path):
    return Reader(path).read()
