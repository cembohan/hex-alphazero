import dataclasses
import io
import json
import signal
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest
import torch

from hex_lab import jsonl, network, openings, rate, recorder, train
from hex_lab.recorder import Counters, Run
from hex_lab.search import Player
from hex_lab.selfplay import replayed
from hex_lab.train import Config, Trainer, learning_rate

TINY = dict(size=4, blocks=1, channels=16, games=32, threads=2, full_simulations=12, quick_simulations=4, batch=32, window_first=100,
            window_min=400, window_max=5000, heldout_every=5, evaluations=10**9, checkpoint_steps=10**6, rate_every=0,
            log_seconds=1, save_seconds=1)
never = lambda: False


@pytest.fixture
def trainer(tmp_path):
    with make(tmp_path) as t:
        yield t


class make:
    """A small run and its trainer."""

    def __init__(self, folder, reserved=frozenset(), weights=None, **changes):
        self.config = Config(**TINY | changes)
        self.run = Run.create("t", dataclasses.asdict(self.config), folder, avoided_openings={})
        self.trainer = Trainer(self.run, self.config, reserved, weights=weights)

    def __enter__(self):
        return self.trainer

    def __exit__(self, *_):
        self.run.close()


def latest(folder):
    return torch.load(io.BytesIO(recorder.load_latest(folder)[0]), map_location="cpu", weights_only=True)


def resume(folder, reserved=frozenset()):
    saved = latest(folder)
    config = Config(**saved["config"])
    run = Run.resume(folder, Counters(**saved["count"]), dataclasses.asdict(config), saved["log_sizes"])
    return Trainer(run, config, reserved, saved)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


def test_reuse_is_training_rows_per_new_row(trainer):
    """4 rows in training batches for every row added since learning began. Held-out games are never drawn."""
    drawn, sample = [], trainer.window.sample
    trainer.window.sample = lambda rng, n, limit: drawn.append(n) or sample(rng, n, limit)
    trainer.heldout.sample = None  # would raise
    while trainer.count.steps < 200:
        trainer.round()
    new = trainer.window.rows - trainer.learned_from
    assert 100 <= trainer.window.full and sum(drawn) == 32 * trainer.count.steps
    assert 0 <= 4 * new - sum(drawn) < 32 + 4 * 16 * 3  # what is still owed: less than a batch and the last games
    records = jsonl.read(trainer.run.folder / "games.jsonl")
    held_out = [r for r in records if zlib.crc32(r["id"].encode()) % 5 == 0]
    count = lambda games: sum(len(r["moves"]) - r["first"] for r in games)
    assert trainer.heldout.rows == count(held_out) > 0 and trainer.window.rows == count(records) - count(held_out)
    assert trainer.count.positions == count(records) and trainer.count.games == len(records)


def test_self_play_uses_the_newest_weights_and_stays_in_evaluation_mode(trainer):
    before = network.Network(network.Shape(1, 16)).to(trainer.device)
    before.load_state_dict(trainer.net.state_dict())
    while trainer.count.steps < 3:
        trainer.round()
    assert same(trainer.net, trainer.playing) and not same(trainer.net, before)
    assert not trainer.playing.training and all(g.evaluator.net is trainer.playing for g in trainer.groups)


def test_the_learning_rate_is_fixed_by_progress():
    c = Config(evaluations=1000)
    assert [learning_rate(c, 10**6, e) for e in (0, 599, 600, 849, 850, 2000)] == pytest.approx([1e-3, 1e-3, 3e-4, 3e-4, 1e-4, 1e-4])
    assert learning_rate(c, 0, 0) == pytest.approx(1e-3 / 200) and learning_rate(c, 99, 0) == pytest.approx(5e-4)


def test_the_length_can_be_given_in_steps():
    """Then the drops come at the right steps, however many evaluations a step takes."""
    c = Config(steps=50_000, evaluations=1000)
    assert [learning_rate(c, s, 10**12) for s in (29_999, 30_000, 42_499, 42_500)] == pytest.approx([1e-3, 3e-4, 3e-4, 1e-4])


def test_an_old_run_keeps_its_schedule():
    """run1 was saved before `steps` existed."""
    old = {k: v for k, v in dataclasses.asdict(Config(evaluations=1_600_000_000)).items() if k not in ("steps", "rate_depths")}
    c = Config(**old)
    assert [learning_rate(c, 67_501, e) for e in (853_300_739, 960_000_000)] == pytest.approx([1e-3, 3e-4]) and c.rate_depths == (4, 8)


def test_pausing_at_a_step_and_going_on(tmp_path):
    """A paused run stops exactly there, keeps its network once, and goes on to its real end."""
    with make(tmp_path, steps=50, checkpoint_steps=20) as a:
        a.pause_at = 30
        a.go(never)
        assert a.count.steps == 30 and a.paused and not a.done
    kept = lambda: [r["steps"] for r in jsonl.read(tmp_path / "t" / "checkpoints.jsonl")]
    assert kept() == [0, 20, 30]
    b = resume(tmp_path / "t")
    with b.run:
        assert b.count.steps == 30 and learning_rate(b.c, 30, 0) == pytest.approx(0.3e-3 * 31 / 200)
        b.go(never)
        assert b.count.steps == 50 and b.done and kept() == [0, 20, 30, 40, 50]


def test_starting_from_the_network_of_a_smaller_board(tmp_path):
    with make(tmp_path / "small", steps=20) as small:
        small.go(never)
    path = tmp_path / "small" / "t" / "checkpoints" / "step-0000020-s1.pt"
    before = network.file_hash(path)
    weights, origin = train.starting_weights(path, Config(**TINY | {"size": 5}))
    assert origin["size"] == 4 and origin["sha256"] == before and origin["count"]["steps"] == 20
    with make(tmp_path / "big", weights=weights, size=5, steps=20) as big:
        assert same(big.net.cpu(), small.net.cpu()) and same(big.playing.cpu(), small.net.cpu())
        big.net.to(big.device), big.playing.to(big.device)
        assert big.count == Counters(seconds=big.count.seconds) and not big.adam.state and big.window.rows == 0
        big.go(never)
        assert big.count.steps == 20 and not same(big.net.cpu(), small.net.cpu())
    # The first kept checkpoint is the smaller board's network, so it can be rated before any training.
    first = network.load(tmp_path / "big" / "t" / "checkpoints" / "step-0000000-s1.pt")
    assert all(torch.equal(v, weights[k]) for k, v in first[0].state_dict().items()) and first[1]["size"] == 5
    assert network.file_hash(path) == before
    with pytest.raises(SystemExit, match="another network shape"):
        train.starting_weights(path, Config(**TINY | {"channels": 24}))
    with pytest.raises(SystemExit, match="not a kept checkpoint"):
        train.starting_weights(tmp_path / "small" / "t" / "latest.pt", Config(**TINY))


def test_resuming_restores_everything(tmp_path):
    with make(tmp_path) as a:
        while a.count.steps < 30:
            a.round()
        a.save()
        expected = [g.state() for g in a.groups]
        rows, count = (a.window.rows, a.heldout.rows), dataclasses.replace(a.count)
        batches = [w.take(range(w.oldest(10**9), w.rows)) for w in (a.window, a.heldout)]
        weights, moments, scale = [{k: v.clone() for k, v in x.items()} for x in (a.net.state_dict(), a.adam.state_dict()["state"][0])] + [a.scaler.state_dict()]
        a.log()
        while a.count.games < count.games + 20:  # lost in the crash
            a.round()
    b = resume(tmp_path / "t")
    with b.run:
        assert b.count == count and (b.window.rows, b.heldout.rows) == rows and b.learned_from == a.learned_from
        assert all(torch.equal(v, b.net.state_dict()[k]) for k, v in weights.items()) and same(b.net, b.playing)
        assert all(torch.equal(v, b.adam.state_dict()["state"][0][k]) for k, v in moments.items()) and b.scaler.state_dict() == scale
        for x, w in zip(batches, (b.window, b.heldout)):
            y = w.take(range(w.oldest(10**9), w.rows))
            assert all((x[k] == y[k]).all() for k in x)
        for state, group in zip(expected, b.groups):
            for i in range(32):  # the unfinished games go on
                n = state["turns"][i]
                assert (group.moves[i, :n] == state["moves"][i, :n]).all() and group.turns[i] >= n > 0 or n == 0
        assert (b.replies, b.begun) == (type(b.replies)(list(a.replies)[:len(b.replies)]), type(b.begun)(list(a.begun)[:len(b.begun)]))
        assert not jsonl.read(tmp_path / "t" / "metrics.jsonl")  # that line came after the save
        while b.count.games < count.games + 60:
            b.round()
        b.save()
    records = jsonl.read(tmp_path / "t" / "games.jsonl")
    assert len(records) == b.count.games == len({r["id"] for r in records})
    for r in records:
        assert replayed(4, r["moves"], r["swap_rule"]).winner == r["winner"]


def test_checkpoints_at_fixed_steps_and_a_final_one(tmp_path):
    with make(tmp_path, evaluations=34_000, checkpoint_steps=30) as t:
        untrained = {k: v.cpu().clone() for k, v in t.net.state_dict().items()}
        t.go(never)
        assert t.done and "learning_rate" in dataclasses.asdict(t.c)
    kept = jsonl.read(tmp_path / "t" / "checkpoints.jsonl")
    steps = [r["steps"] for r in kept]
    assert len(kept) > 4 and steps == [*range(0, t.count.steps, 30), t.count.steps] and kept[-1]["file"] == f"step-{steps[-1]:07d}-s1.pt"
    for r in kept:
        path = tmp_path / "t" / "checkpoints" / r["file"]
        assert network.file_hash(path) == r["sha256"]
        net, saved = network.load(path)
        assert saved["count"] == {k: r[k] for k in saved["count"]}
        assert (r is kept[0]) == all(torch.equal(v, untrained[k]) for k, v in net.state_dict().items())
    with resume(tmp_path / "t").run as run:  # nothing is left to do, and nothing is kept twice
        assert run.session == 2
    b = resume(tmp_path / "t")
    with b.run:
        b.go(never)
    assert len(jsonl.read(tmp_path / "t" / "checkpoints.jsonl")) == len(kept)


DEV = {openings.start(7, o["moves"]).key for o in openings.load(7)}


def test_ratings_take_no_training_time_and_leave_no_trace_in_the_data(tmp_path, monkeypatch, capsys):
    calls = []

    def slow(folder, file, games, depths, matches, stop):
        calls.append(file)
        time.sleep(0.5)
        if len(calls) == 2:
            raise RuntimeError("another match is running")
        return {"strength/elo_high": 100.0, "strength/score_d1": 0.0}

    monkeypatch.setattr(rate, "rate_checkpoint", slow)
    with make(tmp_path, DEV, size=7, rate_every=2, checkpoint_steps=10, evaluations=18_000) as t:
        seconds, rows = [], []
        real = t.rate

        def watched(stop):
            before = t.watch.seconds(), t.window.rows, t.count.games
            real(stop)
            assert t.watch.seconds() - before[0] < 0.1 and before[1:] == (t.window.rows, t.count.games)

        t.rate = watched
        t.go(never)
        kept = [r["file"] for r in jsonl.read(t.run.folder / "checkpoints.jsonl")]
        # Every second one and the last. The one that failed was tried again.
        due = [f for i, f in enumerate(kept) if i % 2 == 0 or f == kept[-1]]
        assert len(due) > 3 and calls == [*due[:2], *due[1:]] and not t.unrated
    assert "This rating failed" in capsys.readouterr().out


def test_a_seven_by_seven_run_needs_both_opening_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(openings, "FOLDER", tmp_path)
    with pytest.raises(FileNotFoundError):
        train.rating_openings(7)
    (tmp_path / "7x7-dev.jsonl").write_text('{"moves":[1,2]}\n')
    with pytest.raises(FileNotFoundError, match="7x7-final"):
        train.rating_openings(7)
    (tmp_path / "7x7-final.jsonl").write_text('{"moves":[1,3]}\n')
    keys, files = train.rating_openings(7)
    assert len(keys) == 2 and set(files) == {"7x7-dev.jsonl", "7x7-final.jsonl"}
    assert train.rating_openings(5) == (frozenset(), {})


PURE = r"""
import dataclasses, io, sys, tempfile
from pathlib import Path
opened, started, rating = [], [], [False]

def watch(event, args):
    if event == "open" and not rating[0]:
        opened.append(str(args[0]))
    elif event == "subprocess.Popen":
        started.append(args[1] if isinstance(args[1], str) else " ".join(args[1]))

sys.addaudithook(watch)
sys.path.insert(0, "tests")
import test_train as t
from test_rate import ladder_games
from hex_lab import rate
real = rate.rate_checkpoint

def noted(*a, **k):
    rating[0] = True
    try:
        return real(*a, **k)
    finally:
        rating[0] = False

rate.rate_checkpoint = noted
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    with t.make(folder, t.DEV, size=7, rate_every=1, rate_games=40, checkpoint_steps=5) as a:
        a.matches = folder / "ladder"
        a.matches.mkdir()
        rating[0] = True
        ladder_games(a.matches)
        rating[0] = False
        while a.count.steps < 5 or not a.unrated and a.kept_at < 5:
            a.go(t.never, 1)
    done = len(rate.ratings(folder / "t"))
    b = t.resume(folder / "t", t.DEV)
    with b.run:
        while b.count.steps < 10:
            b.round()
words = ("mohex", "solve", "external", "matches", "ladder", "reference", "benzene", "docker")
root = str(Path.cwd()).lower()
bad = [p for p in opened if any(w in p.lower().replace(root, "").replace("ladder.py", "").replace("ladder.cpython", "") for w in words)
       and "site-packages" not in p.lower() and "python313" not in p.lower()]
print("BAD", bad)
print("RATED", done)
print("BAD", [m for m in sys.modules if any(w in m.lower() for w in ("mohex", "benzene", "docker"))])
print("BAD", [s for s in started if not s.startswith(("git ", "nvidia-smi "))])
print("OPENED", sum("games.jsonl" in p for p in opened), sum("7x7-" in p for p in opened))
"""


def test_training_is_pure_self_play():
    """Watches every file that a real run opens (start, ratings, resume). None belongs to MoHex, its solver, the ladder bots
    or saved matches, except while a rating is played."""
    p = subprocess.run([sys.executable, "-c", PURE], cwd=recorder.ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    out = p.stdout.splitlines()
    assert [line for line in out if line.startswith("BAD")] == ["BAD []"] * 3, p.stdout + p.stderr
    assert int(next(line for line in out if line.startswith("RATED")).split()[1]) >= 2, p.stdout + p.stderr
    games, books = map(int, next(line for line in out if line.startswith("OPENED")).split()[1:])
    assert games > 0 and books > 0  # the watch does see files


def test_the_learning_code_cannot_reach_other_players():
    """What makes and reads training data doesn't even import the match code."""
    code = "import sys, hex_lab.selfplay, hex_lab.window, hex_lab.network; print([m for m in sys.modules if m.startswith('hex_lab.')])"
    out = subprocess.run([sys.executable, "-c", code], cwd=recorder.ROOT, capture_output=True, text=True, timeout=60).stdout
    assert sorted(eval(out)) == ["hex_lab.network", "hex_lab.selfplay", "hex_lab.window"]


def score(a, b, size, seed=0, simulations=30):
    """Share of games that network `a` wins against `b` (None: random play), from random 2-stone openings, both ways round."""
    rng = np.random.default_rng(seed)
    starts = [rng.choice(size * size, 2, replace=False).tolist() for _ in range(100)]
    games = [replayed(size, m, False) for m in starts for _ in range(2)]
    sides = [net and Player([g.copy() for g in games], network.Evaluator(net), simulations) for net in (a, b)]
    while live := [i for i, g in enumerate(games) if g.winner is None]:
        for k, side in enumerate(sides):
            mine = [i for i in live if (games[i].to_act + i) % 2 == k and games[i].winner is None]
            if mine:
                picks = side.move([games[i] for i in mine], mine)[0] if side else [rng.choice(games[i].actions()) for i in mine]
                for i, action in zip(mine, picks):
                    games[i].play(int(action))
    return np.mean([(g.winner + i) % 2 == 0 for i, g in enumerate(games)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_it_learns(tmp_path):
    """A few seconds of 4x4 beat the untrained start and random play."""
    learn = dict(blocks=2, channels=32, games=256, threads=4, full_simulations=60, quick_simulations=15, batch=256, window_first=1000,
                 window_min=20_000, window_max=100_000, heldout_every=50, evaluations=500_000, checkpoint_steps=10**6, save_seconds=60)
    with make(tmp_path, **learn) as t:
        t.go(never)
        files = [r["file"] for r in jsonl.read(t.run.folder / "checkpoints.jsonl")]
        first, last = (network.load(t.run.folder / "checkpoints" / f)[0] for f in files)
    assert score(last, None, 4) > 0.85 and score(last, first, 4) > 0.65


def start(folder, *more):
    changes = [f"{k}={json.dumps(v)}" for k, v in TINY.items() if k != "evaluations"]
    return subprocess.Popen([sys.executable, "-u", "-m", "hex_lab.train", "--name", "t", "--runs", str(folder), *more]
                            + ([] if "--resume" in more else ["--evaluations", "1e9", "--set", *changes]),
                            cwd=recorder.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)


def wait_for(process, text):
    lines = []
    for line in process.stdout:
        lines.append(line)
        if text in line:
            return line
    raise AssertionError("".join(lines))


def check_logs(folder):
    """Everything in the logs fits the counters of the last save, with nothing twice."""
    count = latest(folder)["count"]
    records, lines = jsonl.read(folder / "games.jsonl"), jsonl.read(folder / "metrics.jsonl")
    assert len({r["id"] for r in records}) == len(records) >= count["games"]
    for name in ("games", "steps", "evaluations", "seconds"):
        values = [r[name] for r in lines]
        assert values == sorted(values)
    assert len({r["evaluations"] for r in lines}) == len(lines)
    return count


def test_stopping_politely_and_being_killed(tmp_path):
    folder = tmp_path / "t"
    p = start(tmp_path)
    wait_for(p, "Started")
    wait_for(p, "positions/s")
    p.send_signal(signal.CTRL_BREAK_EVENT)
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and "Saved." in out, out
    count = check_logs(folder)
    assert len(jsonl.read(folder / "games.jsonl")) == count["games"] and jsonl.read(folder / "metrics.jsonl")[-1]["games"] == count["games"]

    again = start(tmp_path)  # the same name can't be started twice
    assert "exists already" in again.communicate(timeout=60)[0]
    other = start(tmp_path, "--resume", "--evaluations", "2e9")
    assert "started with evaluations=1000000000" in other.communicate(timeout=60)[0] and other.returncode != 0

    p = start(tmp_path, "--resume")
    line = wait_for(p, "Resumed")
    assert int(line.split(" at ")[1].split(" games")[0].replace(",", "")) == count["games"]
    # It can't be trained by two programs at once.
    assert "already being trained" in start(tmp_path, "--resume").communicate(timeout=60)[0]
    time.sleep(1)
    p.kill()
    p.communicate()
    check_logs(folder)
    p = start(tmp_path, "--resume", "--evaluations", "2e9", "--change-settings", "--minutes", "0.02")
    assert "Saved." in p.communicate(timeout=60)[0]
    assert latest(folder)["config"]["evaluations"] == 2 * 10**9
    assert len(jsonl.read(folder / "games.jsonl")) == check_logs(folder)["games"]
