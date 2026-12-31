"""Show runs in TensorBoard:   python -m hex_lab.view      then open http://localhost:6007

Builds TensorBoard's files from metrics.jsonl and ratings.jsonl, and keeps them up to date while training runs. They live
in `runs/.tensorboard`, hold nothing original, and are made again every time this starts.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from . import jsonl

RUNS = Path(__file__).resolve().parents[1] / "runs"
AXES = ("evaluations", "steps", "games", "positions", "seconds")


class Feed:
    """Copies one run's numbers into TensorBoard files."""

    def __init__(self, folder, out, axis):
        self.out, self.axis = Path(out), axis
        self.sessions, self.metrics, self.ratings = (jsonl.Reader(folder / f"{n}.jsonl") for n in ("sessions", "metrics", "ratings"))
        self.writer = self._open()
        self.writer.add_custom_scalars_marginchart(["strength/elo", "strength/elo_low", "strength/elo_high"], "strength", "Elo with 95% range")

    def _open(self, **more):
        return SummaryWriter(self.out, **more)

    def update(self):
        for session in self.sessions.read():
            size = session["log_sizes"].get("metrics", 0)
            if self.metrics._at > size:  # the run went back to its last save, and we had shown more than that
                self.metrics._at = size
                self.writer.close()
                time.sleep(1.1)  # its file names only have one-second resolution
                self.writer = self._open(purge_step=int(session[self.axis]) + 1)
        for r in self.metrics.read() + self.ratings.read():
            simulations = r.get("simulations", 200)
            for name, value in r["values"].items():
                name = name if simulations == 200 else f"{name}_n{simulations}"
                self.writer.add_scalar(name, float(value), int(r[self.axis]))
        self.writer.flush()

    def close(self):
        self.writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--x", choices=AXES, default="evaluations", help="what the horizontal axis counts")
    p.add_argument("--port", type=int, default=6007)
    a = p.parse_args()
    out, feeds = a.runs / ".tensorboard", {}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    def update():
        for path in sorted(a.runs.glob("*/metrics.jsonl")):
            if path.parent not in feeds:
                feeds[path.parent] = Feed(path.parent, out / path.parent.name, a.x)
            feeds[path.parent].update()

    update()
    board = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(out), "--port", str(a.port),
                              "--reload_interval", "5"])
    print(f"{len(feeds)} run(s), horizontal axis: {a.x}. Open http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        while board.poll() is None:
            time.sleep(5)
            update()
    except KeyboardInterrupt:
        pass
    finally:
        board.terminate()
        for feed in feeds.values():
            feed.close()


if __name__ == "__main__":
    main()
