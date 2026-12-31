"""Train several runs one after another, unattended:

    python -m hex_lab.sweep my-runs.toml            # start or go on
    python -m hex_lab.sweep my-runs.toml --show     # only say what is done

Ctrl+C once saves and stops everything; the same command goes on later. Finished runs are skipped. The file says:

    runs = "runs/p2-9x9"                       # their folder, so that they get a TensorBoard of their own
    needs = ["openings/9x9-dev.jsonl"]         # refuse to start without these files

    [[run]]
    name = "p2-9x9-scratch-s1"
    init_from = "runs/run1/checkpoints/X.pt"   # optional
    stop_steps = 20000                         # optional: pause here. Remove it later to go on
    set = { size = 9, steps = 50000, seed = 1 }   # or evaluations = 630000000
"""
import argparse
import json
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

from . import jsonl
from .recorder import ROOT

KEYS = {"name", "init_from", "stop_steps", "set"}


def read(path):
    """(folder, runs) of a sweep file. Exits if it makes no sense."""
    sweep = tomllib.loads(Path(path).read_text("utf-8"))
    if unknown := sweep.keys() - {"runs", "needs", "run"}:
        sys.exit(f"{path}: unknown {', '.join(sorted(unknown))}")
    names = [r["name"] for r in sweep["run"]]
    if len(set(names)) < len(names):
        sys.exit(f"{path}: two runs have the same name")
    for run in sweep["run"]:
        if unknown := run.keys() - KEYS:
            sys.exit(f"{path}: unknown {', '.join(sorted(unknown))} in {run['name']}")
        if bool(run.get("set", {}).get("steps")) == bool(run.get("set", {}).get("evaluations")):
            sys.exit(f"{path}: {run['name']} needs its length in `set`: steps or evaluations, not both")
    if missing := [f for f in sweep.get("needs", []) if not (ROOT / f).exists()]:
        sys.exit(f"{path} needs {', '.join(missing)} first")
    return ROOT / sweep["runs"], sweep["run"]


def progress(folder, run):
    """(how far the last kept network is, where the run should end or pause, the unit). A run always keeps a network there."""
    unit = "steps" if run.get("stop_steps") or run["set"].get("steps") else "evaluations"
    goal = min(n for n in (run.get("stop_steps"), run["set"].get(unit)) if n)
    return max((r[unit] for r in jsonl.read(folder / "checkpoints.jsonl")), default=-1), goal, unit


def finished(folder, run):
    done, goal, _ = progress(folder, run)
    return done >= goal


def changed(folder, run):
    """Settings in which a run that was already started differs from the sweep file."""
    about = json.loads((folder / "config.json").read_text("utf-8"))
    out = [k for k, v in run["set"].items() if json.dumps(about["config"].get(k)) != json.dumps(v)]
    if Path(run.get("init_from", "")).name != (about.get("started_from") or {}).get("file", ""):
        out.append("init_from")
    return out


def command(runs, run):
    args = [sys.executable, "-u", "-m", "hex_lab.train", "--runs", str(runs), "--name", run["name"]]
    if (runs / run["name"]).exists():
        args.append("--resume")
    else:
        args += ["--set", *(f"{k}={json.dumps(v)}" for k, v in run["set"].items())]
        if "init_from" in run:
            args += ["--init-from", str(ROOT / run["init_from"])]
    return args + (["--stop-steps", str(run["stop_steps"])] if "stop_steps" in run else [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--show", action="store_true", help="train nothing")
    a = p.parse_args()
    runs, todo = read(a.file)
    for run in todo:  # look at all of them first: better to stop now than in the middle of the night
        folder = runs / run["name"]
        if folder.exists() and (different := changed(folder, run)):
            sys.exit(f"{run['name']} was started with other settings than {a.file} has now: {', '.join(different)}")
        done, goal, unit = progress(folder, run)
        print(f"{run['name']:<28}{max(0, done):>13,} of {goal:,} {unit}", flush=True)
    if a.show:
        return
    # Ctrl+C reaches the training program too. That one saves; we only wait for it.
    signal.signal(signal.SIGINT, lambda *_: None)
    signal.signal(signal.SIGBREAK, lambda *_: None)
    for run in todo:
        if finished(runs / run["name"], run):
            continue
        print(f"\n--- {run['name']}", flush=True)
        code = subprocess.run(command(runs, run), cwd=ROOT).returncode
        if code or not finished(runs / run["name"], run):
            sys.exit(f"{run['name']} {'failed' if code else 'was stopped'}. The same command goes on from there")
    print("\nAll runs are done.")


if __name__ == "__main__":
    main()
