"""Records a training run as raw facts, in its own folder:

    config.json       every setting, the exact code and the computer
    sessions.jsonl    one line per start or resume
    metrics.jsonl     one line per minute
    games.jsonl       every self-play game
    checkpoints/      networks that are kept for good, listed with their hashes in checkpoints.jsonl
    ratings.jsonl     their strength, written by rate.py
    latest.pt         where to resume, and latest-previous.pt, the one before

After a crash a run goes back to its last save. What the logs got since then is cut off, because that work is done again,
and is kept in `redone/`. So the logs always read as if nothing had happened.
"""
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import jsonl, metrics
from .match import now
from .network import file_hash

FORMAT = 1
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOGS = ("metrics", "games", "checkpoints")


@dataclasses.dataclass
class Counters:
    """How much work has been done. On every line, so that runs can be compared at equal work."""

    games: int = 0  # self-play games finished
    positions: int = 0  # decisions in them, each made by a search
    steps: int = 0  # training steps
    evaluations: int = 0  # positions evaluated by the network in self-play
    seconds: float = 0.0  # time spent training, without ratings and stops


class Run:
    def __init__(self, folder, session):
        """Use `Run.create` or `Run.resume` instead."""
        self.folder, self.name, self.session = folder, folder.name, session
        self._logs = {name: jsonl.Writer(folder / f"{name}.jsonl") for name in LOGS}

    @classmethod
    def create(cls, name, config, root=RUNS, **more):
        """`more` is also written to config.json."""
        if not name or not all(c.isalnum() or c in "-_." for c in name) or name.startswith("."):
            raise ValueError("use only letters, digits, '-', '_' and '.' in a run name")
        folder = Path(root) / name
        if folder.exists():
            raise ValueError(f"{folder} exists already. Add --resume to go on with it, or choose another name")
        (folder / "checkpoints").mkdir(parents=True)
        run = cls(folder, session=1)
        setup = run._start(Counters(), config, {})
        about = {"format": FORMAT, "name": name, "config": config, **more, "setup": setup, "metrics": metrics.METRICS}
        (folder / "config.json").write_text(json.dumps(about, indent=2) + "\n", "utf-8")
        return run

    @classmethod
    def resume(cls, folder, counters, config, sizes):
        """Go on from a save. `sizes` is what `sync` returned for it."""
        folder = Path(folder)
        session = len(jsonl.read(folder / "sessions.jsonl")) + 1
        for name in LOGS:
            _cut(folder / f"{name}.jsonl", sizes[name], folder / "redone" / f"{session}-{name}.jsonl")
        run = cls(folder, session)
        run._start(counters, config, sizes)
        return run

    def _start(self, counters, config, sizes):
        setup = describe_setup(self.folder / f"code-{self.session}")
        out = jsonl.Writer(self.folder / "sessions.jsonl")
        out.write({"session": self.session, "time": now(), **dataclasses.asdict(counters), "config": config, "setup": setup,
                   "log_sizes": sizes})
        out.close()
        return setup

    def _line(self, counters, **fields):
        return {"session": self.session, "time": now(), **dataclasses.asdict(counters), **fields}

    def log(self, counters, values):
        metrics.check(values)
        self._logs["metrics"].write(self._line(counters, values=values))

    def log_games(self, records):
        self._logs["games"].write_many(records)

    def keep(self, counters, save):
        """Keep a checkpoint for good. `save(path)` must write it. Returns the path. The name has the training steps, and
        the session, because after a crash another network can reach the same number."""
        path = self.folder / "checkpoints" / f"step-{counters.steps:07d}-s{self.session}.pt"
        if path.exists():
            raise FileExistsError(path)
        save(path)
        _force_to_disk(path)
        self._logs["checkpoints"].write(self._line(counters, file=path.name, sha256=file_hash(path)))
        return path

    def sync(self):
        """Wait until the logs would survive a power cut. Returns their sizes, for `resume`."""
        for log in self._logs.values():
            log.sync()
        return {name: log.path.stat().st_size for name, log in self._logs.items()}

    def save_latest(self, save):
        """Replace the resume point; `save(path)` must write it. Read it back with `load_latest`."""
        path, part = self.folder / "latest.pt", self.folder / "latest.pt.part"
        save(part)
        with open(part, "ab") as f:
            f.write(bytes.fromhex(file_hash(part)))
        _force_to_disk(part)
        if path.exists():
            os.replace(path, self.folder / "latest-previous.pt")
        os.replace(part, path)

    def close(self):
        for log in self._logs.values():
            log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_latest(folder):
    """The bytes of the newest undamaged resume point, and its file name."""
    for name in ("latest.pt", "latest-previous.pt"):
        path = Path(folder) / name
        if path.exists():
            data = path.read_bytes()
            if len(data) > 32 and hashlib.sha256(data[:-32]).digest() == data[-32:]:
                return data[:-32], name
    raise FileNotFoundError(f"no usable resume point in {folder}")


def _cut(path, size, rest):
    """Shorten a log to `size` bytes and put the lines after that into `rest`."""
    if path.stat().st_size < size:
        raise ValueError(f"{path} is shorter than when the run was saved")
    with open(path, "rb+") as f:
        f.seek(size)
        if tail := f.read():
            rest.parent.mkdir(exist_ok=True)
            rest.write_bytes(tail)
            f.truncate(size)


def _force_to_disk(path):
    """Windows keeps new data in memory for a while. After a power cut a new name could belong to an empty file."""
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def describe_setup(code_folder):
    """The exact code, engine and computer. Uncommitted code is copied into `code_folder`."""
    commit = _git("rev-parse", "HEAD")
    diff = _git("diff", "HEAD", "--binary") or b""
    new = (_git("ls-files", "--others", "--exclude-standard", "-z") or b"").decode().split("\0")
    new = [n for n in new if n and (ROOT / n).stat().st_size < 1_000_000]
    if diff or new:
        code_folder.mkdir()
        (code_folder / "uncommitted.patch").write_bytes(diff)
        for name in new:
            to = code_folder / "new_files" / name
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, to)
    return {
        "git_commit": commit.decode().strip() if commit else None,
        "uncommitted_code": bool(diff or new),
        "engine_sha256": _engine_hash(),  # it can be older than its source if someone forgot to rebuild
        "command": sys.argv,
        "python": platform.python_version(),
        "packages": {package: importlib.metadata.version(package) for package in ("torch", "numpy")},
        "system": platform.platform(),
        "cpu_threads": os.cpu_count(),
        "gpu": _gpu(),
    }


def _engine_hash():
    import hexgame

    return file_hash(next(Path(hexgame.__file__).parent.glob("*.pyd")))


def _gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


class Stopwatch:
    """Seconds for `Counters.seconds`. It is paused during ratings."""

    def __init__(self, already=0.0):
        self._total, self._since = already, time.perf_counter()

    def seconds(self):
        return self._total + (time.perf_counter() - self._since if self._since is not None else 0.0)

    def pause(self):
        self._total, self._since = self.seconds(), None

    def start(self):
        if self._since is None:
            self._since = time.perf_counter()
