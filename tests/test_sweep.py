import json
import subprocess
import sys

import pytest

from hex_lab import jsonl, sweep
from hex_lab.recorder import ROOT
from test_train import TINY


def write(folder, runs, **more):
    """A sweep file. JSON values are also TOML values."""
    lines = [f"runs = {json.dumps(str(folder / 'runs'))}"] + [f"{k} = {json.dumps(v)}" for k, v in more.items()]
    for run in runs:
        lines.append("[[run]]")
        for k, v in run.items():
            lines.append(f"{k} = " + ("{ " + ", ".join(f"{a} = {json.dumps(b)}" for a, b in v.items()) + " }" if isinstance(v, dict) else json.dumps(v)))
    path = folder / "sweep.toml"
    path.write_text("\n".join(lines), "utf-8")
    return path


def go(path, *more):
    p = subprocess.run([sys.executable, "-m", "hex_lab.sweep", str(path), *more], cwd=ROOT, capture_output=True, text=True, timeout=100)
    return p.returncode, p.stdout + p.stderr


def test_two_runs_a_pause_and_going_on(tmp_path):
    """The second starts from the first one's network, on a larger board. It pauses, then goes on when the file says so."""
    small = {k: v for k, v in TINY.items() if k != "evaluations"} | {"steps": 20, "seed": 1}
    first = {"name": "a", "set": small}
    second = {"name": "b", "init_from": str(tmp_path / "runs/a/checkpoints/step-0000020-s1.pt"), "stop_steps": 10, "set": small | {"size": 5}}
    code, out = go(write(tmp_path, [first, second]))
    assert code == 0 and "All runs are done" in out, out
    steps = lambda name: [r["steps"] for r in jsonl.read(tmp_path / "runs" / name / "checkpoints.jsonl")]
    assert (steps("a"), steps("b")) == ([0, 20], [0, 10])
    origin = json.loads((tmp_path / "runs/b/config.json").read_text())["started_from"]
    assert (origin["run"], origin["size"], origin["count"]["steps"]) == ("a", 4, 20)
    del second["stop_steps"]
    path = write(tmp_path, [first, second])
    assert "10 of 20 steps" in " ".join(go(path, "--show")[1].split())
    code, out = go(path)
    assert code == 0 and "--- a" not in out and steps("b") == [0, 10, 20], out
    # A changed file is refused instead of quietly going on with the old settings.
    second["set"]["seed"] = 2
    code, out = go(write(tmp_path, [first, second]))
    assert code and "b was started with other settings" in out and "seed" in out


def test_mistakes_are_found_before_training(tmp_path):
    good = {"name": "a", "set": {"steps": 5}}
    for runs, more, message in (([good, good], {}, "same name"), ([{"name": "a", "set": {}}], {}, "needs its length"),
                                ([good | {"sedd": 1}], {}, "unknown sedd"), ([good], {"needs": ["openings/none.jsonl"]}, "needs openings/none.jsonl")):
        with pytest.raises(SystemExit, match=message):
            sweep.read(write(tmp_path, runs, **more))


def test_the_length_in_evaluations(tmp_path):
    """Equal compute is given in positions. A run ends just after them, and is then skipped."""
    small = {k: v for k, v in TINY.items() if k != "evaluations"} | {"evaluations": 15_000, "seed": 1}
    path = write(tmp_path, [{"name": "a", "set": small}])
    code, out = go(path)
    last = jsonl.read(tmp_path / "runs/a/checkpoints.jsonl")[-1]
    assert code == 0 and 15_000 <= last["evaluations"] < 16_000, out
    code, out = go(path)
    assert code == 0 and "--- a" not in out
    with pytest.raises(SystemExit, match="needs its length"):
        sweep.read(write(tmp_path, [{"name": "a", "set": small | {"steps": 5}}]))


def test_the_sweeps_of_this_project_only_name_real_settings():
    import tomllib

    from hex_lab.train import Config

    for path in (ROOT / "sweeps").glob("*.toml"):
        for run in tomllib.loads(path.read_text("utf-8"))["run"]:
            Config(**run["set"])
