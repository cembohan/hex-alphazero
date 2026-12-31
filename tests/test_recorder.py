import json
import math
import re
import subprocess
import sys

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hex_lab import jsonl, metrics, recorder, view
from hex_lab.recorder import Counters, Run


@pytest.fixture
def run(tmp_path):
    with Run.create("test", {"seed": 1}, tmp_path, avoided_openings={}) as r:
        yield r


def at(step):
    return Counters(games=step, positions=step * 27, steps=step, evaluations=step * 1000, seconds=step / 2)


def lines(folder):
    return [(r["steps"], r["values"]["train/policy_loss"]) for r in jsonl.read(folder / "metrics.jsonl")]


def test_config_says_what_ran(run):
    about = json.loads((run.folder / "config.json").read_text("utf-8"))
    assert about["config"] == {"seed": 1} and "train/policy_loss" in about["metrics"]
    assert len(about["setup"]["git_commit"]) == 40 and len(about["setup"]["engine_sha256"]) == 64
    assert about["setup"]["uncommitted_code"] == (run.folder / "code-1").is_dir()


def test_a_name_is_used_once(run, tmp_path):
    with pytest.raises(ValueError, match="exists already"):
        Run.create("test", {}, tmp_path)
    with pytest.raises(ValueError, match="only letters"):
        Run.create("../x", {}, tmp_path)


def test_unknown_metrics_are_refused(run):
    run.log(at(1), {"swap/r3c4": 0.5, "strength/score_d8": 1})
    with pytest.raises(KeyError, match="train/polcy_loss"):
        run.log(at(1), {"train/polcy_loss": 1.0})


def test_every_line_has_all_counters(run):
    run.log(at(3), {"train/policy_loss": math.nan})
    (line,) = jsonl.read(run.folder / "metrics.jsonl")
    assert {k: line[k] for k in ("games", "positions", "steps", "evaluations", "seconds")} == vars(at(3))
    assert line["values"] == {"train/policy_loss": "nan"}  # recorded, not fatal


def test_after_a_crash_the_logs_go_back_to_the_save(run):
    for step in (1, 2, 3):
        run.log(at(step), {"train/policy_loss": step})
        run.log_games([{"id": step}])
    sizes = run.sync()
    for step in (4, 5):
        run.log(at(step), {"train/policy_loss": step})
        run.log_games([{"id": step}])
    run.close()
    with open(run.folder / "metrics.jsonl", "ab") as f:
        f.write(b'{"steps":6,"val')  # and a power cut in the middle of a line
    with Run.resume(run.folder, at(3), {"seed": 1}, sizes) as again:
        assert again.session == 2
        again.log(at(4), {"train/policy_loss": 40})
        again.log_games([{"id": "4b"}])
    assert lines(run.folder) == [(1, 1), (2, 2), (3, 3), (4, 40)]
    assert [g["id"] for g in jsonl.read(run.folder / "games.jsonl")] == [1, 2, 3, "4b"]
    assert [g["id"] for g in jsonl.read(run.folder / "redone" / "2-games.jsonl")] == [4, 5]  # nothing is destroyed
    assert [s["steps"] for s in jsonl.read(run.folder / "sessions.jsonl")] == [0, 3]
    with pytest.raises(ValueError, match="shorter"):
        Run.resume(run.folder, at(3), {}, {**sizes, "games": 10**6})


def test_checkpoints_are_never_overwritten(run):
    path = run.keep(at(10), lambda p: p.write_bytes(b"weights"))
    with pytest.raises(FileExistsError):
        run.keep(at(10), lambda p: p.write_bytes(b"other"))
    assert path.read_bytes() == b"weights"
    (line,) = jsonl.read(run.folder / "checkpoints.jsonl")
    assert (line["file"], line["sha256"], line["evaluations"]) == (path.name, recorder.file_hash(path), 10_000)


def test_a_failed_save_keeps_the_resume_point(run):
    run.save_latest(lambda p: p.write_bytes(b"good"))

    def fails(p):
        p.write_bytes(b"ha")
        raise OSError("disk full")

    with pytest.raises(OSError):
        run.save_latest(fails)
    assert recorder.load_latest(run.folder) == (b"good", "latest.pt")


@pytest.mark.parametrize("damage", [b"", b"new", b"\0" * 100])
def test_a_damaged_resume_point_falls_back_to_the_one_before(run, damage):
    for content in (b"oldest", b"old", b"new"):
        run.save_latest(lambda p: p.write_bytes(content))
    assert recorder.load_latest(run.folder) == (b"new", "latest.pt")
    (run.folder / "latest.pt").write_bytes(damage)
    assert recorder.load_latest(run.folder) == (b"old", "latest-previous.pt")
    (run.folder / "latest.pt").unlink()  # a crash between the two renames
    assert recorder.load_latest(run.folder)[0] == b"old"


def charts(folder):
    seen = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    return {t: [(e.step, e.value) for e in seen.Scalars(t)] for t in seen.Tags()["scalars"]}


def test_tensorboard_follows_a_run_and_can_be_rebuilt(run, tmp_path):
    live = view.Feed(run.folder, tmp_path / "live", "steps")
    for step in (1, 2, 3):
        run.log(at(step), {"train/policy_loss": step})
    sizes = run.sync()
    run.log(at(4), {"train/policy_loss": 4})
    live.update()
    run.close()
    out = jsonl.Writer(run.folder / "ratings.jsonl")
    out.write({"simulations": 200, "values": {"strength/elo": 700}, **vars(at(2))})
    out.write({"simulations": 800, "values": {"strength/elo": 900}, **vars(at(2))})
    out.close()
    with Run.resume(run.folder, at(3), {}, sizes) as again:
        for step in (4, 5):
            again.log(at(step), {"train/policy_loss": step * 10})
    live.update()
    live.close()
    rebuilt = view.Feed(run.folder, tmp_path / "rebuilt", "steps")
    rebuilt.update()
    rebuilt.close()
    assert charts(tmp_path / "live") == charts(tmp_path / "rebuilt")
    assert charts(tmp_path / "live") == {"train/policy_loss": [(1, 1), (2, 2), (3, 3), (4, 40), (5, 50)],
                                        "strength/elo": [(2, 700)], "strength/elo_n800": [(2, 900)]}


def test_the_viewer_does_not_load_the_engine():
    """A viewer left open would stop Windows from replacing the engine when it is rebuilt."""
    code = "import sys, hex_lab.view; sys.exit('hexgame' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=recorder.ROOT, timeout=60).returncode == 0


def test_metric_names_are_only_defined_in_one_place():
    """Every name in the code is one of METRICS."""
    prefixes = "|".join(sorted({n.split("/")[0] for n in metrics.METRICS}))
    for file in ("train", "selfplay", "rate"):
        text = (recorder.ROOT / "hex_lab" / f"{file}.py").read_text("utf-8")
        names = [n for n in re.findall(rf'"((?:{prefixes})/[a-z_]+)"', text)]
        assert names and not set(names) - set(metrics.METRICS), file
