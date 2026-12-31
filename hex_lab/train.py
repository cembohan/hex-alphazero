"""Train by self-play. See docs/TRAINING.md.

    python -m hex_lab.train --name run1 --evaluations 1e9 --seed 1     # a new run in runs/run1
    python -m hex_lab.train --name run1 --resume                       # go on with it
    python -m hex_lab.train --name big --steps 50000 --init-from runs/run1/checkpoints/X.pt --set size=9

Stop with Ctrl+C at any time: it saves and ends within seconds. After a crash or a power cut, --resume goes back to the
last save, at most a few minutes earlier.

The network learns from its own games only. Ratings are played by `rate.py`, which gives nothing back but numbers.
"""
import argparse
import contextlib
import copy
import ctypes
import dataclasses
import io
import json
import msvcrt
import os
import signal
import sys
import time
import traceback
import zlib
from collections import deque
from pathlib import Path

import hexgame
import numpy as np
import psutil
import torch

from . import match, openings, rate
from .network import Evaluator, Network, Shape, file_hash, legal_actions, load, losses, optimiser, save
from .recorder import RUNS, Counters, Run, Stopwatch, load_latest
from .selfplay import Group, calibration, summary, swapped
from .window import Window, tensors


@dataclasses.dataclass
class Config:
    """Every setting. Each is explained in docs/TRAINING.md."""

    seed: int = 1
    evaluations: int = 1_000_000_000  # the length of the run, unless `steps` is set
    steps: int = 0  # the length in training steps. If set, the learning rate follows them too, and `evaluations` has no effect
    size: int = 7
    # Network
    blocks: int = 6
    channels: int = 96
    # Self-play
    games: int = 1024  # in each group
    groups: int = 2
    threads: int = 8
    full_simulations: int = 300
    quick_simulations: int = 40
    full_share: float = 0.25
    c_puct: float = 1.25
    noise_alpha: float = 0.3
    noise_weight: float = 0.25
    temperature_end: float = 0.25
    temperature_half: float = 4.0
    stone_share: float = 0.25
    stones_share: float = 0.25
    # Learning
    batch: int = 512
    reuse: float = 4.0
    learning_rate: float = 1e-3
    learning_rate_drops: tuple = ((0.6, 0.3), (0.85, 0.1))  # (share of the run done, factor from then on)
    warmup_steps: int = 200
    weight_decay: float = 1e-4
    clip: float = 5.0
    # Window, in full searches
    window_first: int = 10_000
    window_min: int = 250_000
    window_share: float = 0.5
    window_max: int = 2_000_000
    heldout_every: int = 50
    # Rhythm
    log_seconds: float = 60
    save_seconds: float = 180
    checkpoint_steps: int = 5_000  # training steps
    rate_every: int = 1  # checkpoints; 0 turns ratings off
    rate_games: int = 100  # against each depth
    rate_depths: tuple = rate.DEPTHS  # of alpha-beta


# These are built into the network, the games in progress or the meaning of the run.
FIXED = {"seed", "size", "blocks", "channels", "games", "groups", "window_max", "heldout_every"}


def progress(c, steps, evaluations):
    """The share of the run that is done."""
    return steps / c.steps if c.steps else evaluations / c.evaluations


def learning_rate(c, steps, evaluations):
    """Fixed in advance: it depends only on how far the run is."""
    factor, at = 1.0, progress(c, steps, evaluations)
    for share, drop in c.learning_rate_drops:
        if at >= share:
            factor = drop
    return c.learning_rate * factor * min(1, (steps + 1) / c.warmup_steps)


class Trainer:
    matches = match.MATCHES  # where ratings are played

    def __init__(self, run, config, reserved, saved=None, weights=None):
        """`reserved`: keys of the openings that no game may start from. `saved`: the content of a resume point.
        `weights`: start a new run from this network, of any board size. Everything else starts fresh."""
        self.run, self.c = run, config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(config.seed)
        self.net = Network(Shape(config.blocks, config.channels)).to(self.device)
        if weights:
            self.net.load_state_dict(weights)
        self.pause_at = float("inf")  # training steps
        # Self-play has a copy of its own, always in evaluation mode. It gets the new weights after every step.
        self.playing = copy.deepcopy(self.net)
        self.adam = optimiser(self.net, config.learning_rate, config.weight_decay)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")
        self.count = Counters()
        self.learned_from = None  # rows in the window when learning began
        self.kept_at = -1  # training steps at the last kept checkpoint
        self.unrated = []  # kept checkpoints whose rating is due
        self.window = Window(config.size, config.window_max)
        self.heldout = Window(config.size, max(100, config.window_max // (config.heldout_every - 1)))
        self.replies, self.begun = deque(maxlen=5000), deque(maxlen=1000)  # see `_openings`
        if saved:
            self._restore(saved)
        self.refresh()
        self.clock = [] if self.device.type == "cuda" else None  # (begin, end) events of everything the GPU does
        pool, self.groups = hexgame.Pool(config.threads), []
        for i in range(config.groups):
            evaluator = Evaluator(self.playing, config.games, config.size, self.device, clock=self.clock)
            state = saved and {k: v.numpy() for k, v in saved["groups"][i].items()}
            self.groups.append(Group(config, evaluator, pool, f"{run.session}-{i}", [config.seed, run.session, i], reserved, state))
        self.rng = np.random.default_rng([config.seed, run.session, config.groups])
        self.evaluations_before = self.count.evaluations
        for group in self.groups:
            group.steps = self.count.steps
            group.begin()
        self.watch, self.process = Stopwatch(self.count.seconds), psutil.Process()
        self._clear()

    def _restore(self, saved):
        self.net.load_state_dict(saved["net"])
        self.adam.load_state_dict(saved["adam"])
        self.adam.param_groups[0]["weight_decay"] = self.c.weight_decay  # in case the setting was changed
        self.scaler.load_state_dict(saved["scaler"])
        self.count = Counters(**saved["count"])
        self.learned_from, self.kept_at, self.unrated = saved["learned_from"], saved["kept_at"], saved["unrated"]
        with open(self.run.folder / "games.jsonl", "rb") as games:
            for line in games:
                self._remember(json.loads(line))
        if [self.window.rows, self.heldout.rows] != saved["rows"]:
            raise ValueError("games.jsonl doesn't have the games that this run was saved with")

    def _remember(self, record):
        """Put a game into the window. One in `heldout_every` is never trained on; that depends only on its ID.
        Returns the number of decisions."""
        if record["swap_rule"]:
            self.replies.append((record["moves"][0], swapped(record)))
        if record["start"] == "empty":
            self.begun.append(tuple(record["moves"][:4]))
        held_out = zlib.crc32(record["id"].encode()) % self.c.heldout_every == 0
        return (self.heldout if held_out else self.window).add(record)

    def limit(self):
        """How many of the newest full searches to learn from. It grows during the run: early games are poor and should
        be forgotten quickly, later ones stay useful for longer."""
        return int(min(self.c.window_max, max(self.c.window_min, self.c.window_share * self.window.full)))

    # Work

    def round(self):
        """Every group evaluates one batch, and the network learns as much as the finished games have earned."""
        for group in self.groups:
            group.end()
            if group.finished:
                self._take(group)
            group.begin()
            self.count.evaluations = self.evaluations_before + sum(g.evaluations for g in self.groups)
            # The GPU now has two batches to work on, a good moment to prepare training steps. Not many at once, so that
            # self-play never waits long.
            began = time.perf_counter()
            due = (max(0, self.kept_at) // self.c.checkpoint_steps + 1) * self.c.checkpoint_steps - self.count.steps  # to the next checkpoint
            due = min(due, self.pause_at - self.count.steps, self.c.steps - self.count.steps if self.c.steps else due)
            for _ in range(min(4, due, self.owed())):
                self.learn()
            self.seconds["learn"] += time.perf_counter() - began

    def _take(self, group):
        """Record the finished games of a group and put them into the window."""
        began = time.perf_counter()
        self.run.log_games(group.finished)
        self.count.positions += sum(map(self._remember, group.finished))
        self.count.games += len(group.finished)
        self.records += group.finished
        group.finished = []
        self.seconds["record"] += time.perf_counter() - began

    def owed(self):
        """Training steps that are due. Every row that is added to the window after learning began, from a full or a quick
        search, pays for drawing `reuse` rows into training batches. The rows before that and held-out games pay nothing.
        So on average a row is drawn about `reuse` times before it is forgotten."""
        if self.learned_from is None:
            if self.window.full < self.c.window_first:
                return 0
            self.learned_from = self.window.rows
        return int(self.c.reuse * (self.window.rows - self.learned_from) / self.c.batch) - self.count.steps

    def learn(self):
        batch = self.window.sample(self.rng, self.c.batch, self.limit())
        batch = tensors(batch, self.device, self.rng.random(self.c.batch) < 0.5)
        for group in self.adam.param_groups:
            group["lr"] = learning_rate(self.c, self.count.steps, self.count.evaluations)
        with self._timed():
            self.net.train()
            policy, value, _ = self._losses(self.net, *batch)
            self.adam.zero_grad(set_to_none=True)
            self.scaler.scale(policy + value).backward()
            self.scaler.unscale_(self.adam)
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.c.clip)
            self.scaler.step(self.adam)
            self.scaler.update()
            self.refresh()
        self.count.steps += 1
        for group in self.groups:
            group.steps = self.count.steps
        self.losses.append(torch.stack([policy.detach(), value.detach(), norm]))

    def _losses(self, net, planes, target, won, weight):
        """Policy loss, value loss, and the win logits."""
        with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
            policy, win = net(planes)
        return *losses(policy, win, target, legal_actions(planes), won, weight), win

    @torch.no_grad()
    def refresh(self):
        """Give the weights to self-play. Batches that were already sent to the GPU still use the old ones."""
        torch._foreach_copy_(list(self.playing.state_dict().values()), list(self.net.state_dict().values()))

    @contextlib.contextmanager
    def _timed(self):
        if self.clock is None:
            yield
            return
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        yield
        end.record()
        self.clock.append((begin, end))

    # Recording

    def _clear(self):
        """Start collecting for the next metrics line."""
        self.records, self.losses, self.since = [], [], time.perf_counter()
        self.seconds, self.before = {"record": 0.0, "learn": 0.0}, dataclasses.replace(self.count)
        self.batches, self.cpu = sum(g.batches for g in self.groups), sum(self.process.cpu_times()[:2])
        for group in self.groups:
            group.clear()
            group.seconds = dict.fromkeys(group.seconds, 0.0)

    def _gpu_seconds(self):
        """How long the GPU has worked since the last call."""
        done = [pair for pair in self.clock if pair[1].query()]
        del self.clock[:len(done)]  # they finish in order
        return sum(begin.elapsed_time(end) for begin, end in done) / 1000

    @torch.inference_mode()
    def _compare(self):
        """The network's losses on games it trains on and on games it doesn't, equally old."""
        out, limit = {}, self.limit()
        for name, window, limit in (("seen", self.window, limit), ("heldout", self.heldout, limit // (self.c.heldout_every - 1) + 1)):
            if window.full:
                batch = tensors(window.sample(self.rng, 2048, limit), self.device)
                policy, value, win = self._losses(self.playing, *batch)
                out |= {f"check/policy_loss_{name}": policy.item(), f"check/value_loss_{name}": value.item()}
                if name == "heldout":
                    out["check/value_calibration_heldout"] = calibration(win.float().sigmoid().cpu().numpy(), batch[2].cpu().numpy())
        return out

    def _openings(self):
        """How varied the first moves are, and which of them get swapped."""
        size, out, cells = self.c.size, {}, {}
        if self.begun:
            out["selfplay/distinct_openings"] = len(set(self.begun)) / len(self.begun)
        for cell, swap in self.replies:
            cells.setdefault(min(cell, size * size - 1 - cell), []).append(swap)  # the opposite cell is the same opening
        return out | {f"swap/r{cell // size + 1}c{cell % size + 1}": np.mean(swaps) for cell, swaps in sorted(cells.items())}

    def log(self):
        self.count.seconds = self.watch.seconds()
        took, count, new = time.perf_counter() - self.since, self.count, lambda name: getattr(self.count, name) - getattr(self.before, name)
        values = summary(self.groups, self.records) | self._openings()
        values |= {"speed/evaluations_per_s": new("evaluations") / took, "speed/games_per_s": new("games") / took,
                   "speed/steps_per_s": new("steps") / took, "speed/moves_per_s": sum(g.searches for g in self.groups) / took,
                   "speed/batch": new("evaluations") / max(1, sum(g.batches for g in self.groups) - self.batches),
                   "speed/cpu_cores": (sum(self.process.cpu_times()[:2]) - self.cpu) / took,
                   "memory/program_gb": self.process.memory_info().rss / 2**30,
                   "memory/trees_gb": sum(g.search.memory for g in self.groups) / 2**30}
        values |= {f"time/{name}": s / took for name, s in self.seconds.items()}
        values |= {f"time/{name}": sum(g.seconds[name] for g in self.groups) / took for name in self.groups[0].seconds}
        if self.clock is not None:
            values |= {"speed/gpu_waits": max(0.0, 1 - self._gpu_seconds() / took), "memory/gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
        if self.window.full:
            values |= {"window/full_searches": min(self.window.full, self.limit()),
                       "window/rows": self.window.rows - self.window.oldest(self.limit()),
                       "window/mean_age_games": self.window.mean_age(self.limit())}
            values |= self._compare()
        if self.losses:
            seen = torch.stack(self.losses).float().cpu().numpy()
            values |= {"train/policy_loss": seen[:, 0].mean(), "train/value_loss": seen[:, 1].mean(),
                       "train/learning_rate": self.adam.param_groups[0]["lr"], "train/loss_scale": self.scaler.get_scale(),
                       "window/reuse": count.steps * self.c.batch / max(1, self.window.rows - self.learned_from)}
            norms = seen[np.isfinite(seen[:, 2]), 2]  # infinite if 16 bits were not enough; that step was skipped
            if len(norms):
                values["train/gradient"] = norms.mean()
        self.run.log(count, values)
        self._clear()
        show = lambda name: f"{values[name]:.3f}" if name in values else "-"
        print(f"{count.seconds / 3600:6.2f} h {progress(self.c, count.steps, count.evaluations):6.1%}  games {count.games:>9,}  steps {count.steps:>7,}  "
              f"loss {show('train/policy_loss')} + {show('train/value_loss')}  {values['speed/evaluations_per_s']:>8,.0f} positions/s  "
              f"GPU waits {values.get('speed/gpu_waits', 0):.0%}", flush=True)

    def save(self):
        self.count.seconds = self.watch.seconds()
        state = {"net": self.net.state_dict(), "adam": self.adam.state_dict(), "scaler": self.scaler.state_dict(),
                 "count": dataclasses.asdict(self.count), "learned_from": self.learned_from, "kept_at": self.kept_at,
                 "unrated": self.unrated, "rows": [self.window.rows, self.heldout.rows], "config": dataclasses.asdict(self.c),
                 "groups": [{k: torch.from_numpy(v) for k, v in g.state().items()} for g in self.groups],
                 "log_sizes": self.run.sync()}
        self.run.save_latest(lambda path: torch.save(state, path))

    def keep(self):
        """Keep the network for good."""
        self.count.seconds = self.watch.seconds()
        path = self.run.keep(self.count, lambda path: save(path, self.net, size=self.c.size, count=dataclasses.asdict(self.count)))
        number, self.kept_at = self.count.steps // self.c.checkpoint_steps, self.count.steps
        if ratable(self.c) and (number % self.c.rate_every == 0 or self.done or self.paused):
            self.unrated.append(path.name)
        self.save()

    def rate(self, stop):
        """Play the ratings that are due. Self-play and the clock stand still meanwhile."""
        self.watch.pause()
        paused = time.perf_counter()
        while self.unrated and not stop():
            try:
                values = rate.rate_checkpoint(self.run.folder, self.unrated[0], self.c.rate_games, self.c.rate_depths, matches=self.matches, stop=stop)
            except Exception:  # for example if other matches are being played. Training is worth more than a rating
                traceback.print_exc()
                print("This rating failed. It is tried again at the next one, or do it later with hex_lab.rate", flush=True)
                break
            if values:
                print(f"        {self.unrated.pop(0)}: Elo {rate.describe(values)}, took {time.perf_counter() - paused:.0f} s", flush=True)
        self.since += time.perf_counter() - paused
        self.watch.start()

    @property
    def done(self):
        return progress(self.c, self.count.steps, self.count.evaluations) >= 1

    @property
    def paused(self):
        return self.count.steps >= self.pause_at

    def go(self, stop, seconds=float("inf")):
        """Work until the end of the run, until `stop()` is true, until `pause_at`, or for this many seconds. Always ends
        with a save. At the end and at a pause the network is kept."""
        every = self.c.checkpoint_steps
        saved = logged = self.watch.seconds()
        end = saved + seconds
        if self.unrated:  # it was stopped during a rating
            self.rate(stop)
        while not (stop() or self.done or self.paused or self.watch.seconds() >= end):
            if self.count.steps // every > self.kept_at // every:
                self.keep()  # the first one is the untrained network
                saved = self.watch.seconds()
                self.rate(stop)
            self.round()
            at = self.watch.seconds()
            if at - logged >= self.c.log_seconds:
                self.log()
                logged = at
            if at - saved >= self.c.save_seconds:
                self.save()
                saved = at
        if self.records:
            self.log()
        if (self.done or self.paused) and self.kept_at < self.count.steps:
            self.keep()
            self.rate(stop)
        self.save()


def rating_openings(size):
    """(their `Game.key`s, {file: hash}) of the openings that no self-play game may start from. Only 7x7 has any."""
    files = [p for which in openings.SIZES if (p := openings.path(size, which)).exists()]
    if not files and size != 7:
        return frozenset(), {}
    return openings.reserved(size), {p.name: file_hash(p) for p in files}  # raises if one of the two sets is missing


def ratable(config):
    return config.rate_every > 0 and openings.path(config.size, "dev").exists()  # only 7x7 has openings


class StopRequest:
    """Turns the first Ctrl+C into a polite request. The second one ends the program at once."""

    def __init__(self):
        self.asked = False
        for name in (signal.SIGINT, signal.SIGTERM, signal.SIGBREAK):
            signal.signal(name, self._ask)

    def _ask(self, *_):
        if self.asked:
            print("Stopped without saving. --resume goes back to the last save.", flush=True)
            os._exit(1)
        self.asked = True
        print("\nStopping: finishing this step and saving. (Ctrl+C again to stop without saving.)", flush=True)

    def __call__(self):
        return self.asked


@contextlib.contextmanager
def only_one(folder):
    """Refuse to train the same run twice at once. Windows releases the lock even if we crash."""
    with open(folder / "lock", "a+b") as f:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit(f"{folder} is already being trained by another program")
        yield


def stay_awake():
    """Ask Windows not to sleep while this program runs. It ends by itself with the program."""
    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(continuous | system_required))


def starting_weights(path, config):
    """(weights, where they come from) of a kept checkpoint that a new run can start from, whatever its board size."""
    path = Path(path).resolve()
    if not path.is_file():
        sys.exit(f"{path} doesn't exist")
    if path.parent.name != "checkpoints":  # latest.pt has another format, and changes while its run goes on
        sys.exit(f"{path} is not a kept checkpoint. They are in runs/<name>/checkpoints")
    net, saved = load(path)
    if net.shape != (wanted := Shape(config.blocks, config.channels)):
        sys.exit(f"{path.name} has another network shape: {net.shape}, this run wants {wanted}")
    return net.state_dict(), {"run": path.parents[1].name, "file": path.name, "sha256": file_hash(path), "size": saved["size"],
                              "count": saved["count"]}


def settings(arguments):
    """The settings named on the command line."""
    changes = {k: int(v) for k in ("evaluations", "steps", "seed") if (v := getattr(arguments, k)) is not None}
    types = {f.name: type(f.default) for f in dataclasses.fields(Config)}
    try:
        return changes | {k: types[k](json.loads(v)) for k, v in (item.split("=", 1) for item in arguments.set)}
    except (KeyError, ValueError, TypeError) as e:
        sys.exit(f"bad --set: {e}. Settings: {', '.join(types)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="the run's folder in runs/")
    p.add_argument("--evaluations", type=float, help="length of the run in network evaluations, for example 1e9")
    p.add_argument("--steps", type=int, help="or in training steps. Then the learning rate follows the steps as well")
    p.add_argument("--seed", type=int)
    p.add_argument("--init-from", type=Path, metavar="CHECKPOINT", help="start a new run from this kept network, of any board size")
    p.add_argument("--stop-steps", type=int, help="pause at this many training steps. --resume goes on from there")
    p.add_argument("--resume", action="store_true", help="go on with this run, with the settings it was started with")
    p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="other settings, for example games=512")
    p.add_argument("--change-settings", action="store_true", help="with --resume: really go on with other settings")
    p.add_argument("--minutes", type=float, default=float("inf"), help="stop by itself after this much training")
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--matches", type=Path, default=Trainer.matches)
    a = p.parse_args()
    if a.steps and a.evaluations:
        p.error("say the length in --steps or in --evaluations, not both")
    if a.resume and a.init_from:
        p.error("--init-from is only for new runs")
    changes, stop, folder, saved = settings(a), StopRequest(), a.runs / a.name, None
    if a.resume:
        try:
            data, file = load_latest(folder)
        except FileNotFoundError as e:
            sys.exit(str(e))
        if file != "latest.pt":
            print(f"latest.pt is missing or damaged, so using {file}")
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        old = Config(**saved["config"])
        config = dataclasses.replace(old, **changes)
        if different := {k for k, v in dataclasses.asdict(config).items() if json.dumps(v) != json.dumps(getattr(old, k))}:
            if fixed := FIXED & different:
                sys.exit(f"can't change within a run: {', '.join(sorted(fixed))}")
            if not a.change_settings:
                sys.exit(f"this run was started with {', '.join(f'{k}={getattr(old, k)}' for k in sorted(different))}. "
                         "Leave that out, or add --change-settings to really change it")
    else:
        config = Config(**changes)
    weights, origin = starting_weights(a.init_from, config) if a.init_from else (None, None)
    reserved, avoided = rating_openings(config.size)
    if ratable(config):  # better to stop now than to find out at the first rating
        try:
            rate.check_ladder(config.size, a.matches)
        except FileNotFoundError as e:
            sys.exit(f"{e}. Or train without ratings: --set rate_every=0")
    if saved:
        if (before := json.loads((folder / "config.json").read_text("utf-8"))["avoided_openings"]) != avoided:
            sys.exit(f"this run avoided other rating openings: {before}, now {avoided}")
    else:
        try:
            run = Run.create(a.name, dataclasses.asdict(config), a.runs, avoided_openings=avoided, started_from=origin)
        except ValueError as e:
            sys.exit(str(e))
    with only_one(folder):
        if saved:
            run = Run.resume(folder, Counters(**saved["count"]), dataclasses.asdict(config), saved["log_sizes"])
        with run:
            trainer = Trainer(run, config, reserved, saved, weights)
            trainer.pause_at = a.stop_steps or trainer.pause_at
            trainer.matches = a.matches
            if not saved:
                trainer.save()
            stay_awake()
            print(f"{'Resumed' if saved else 'Started'} {folder} at {trainer.count.games:,} games, {trainer.count.evaluations:,} "
                  f"evaluations. Ctrl+C saves and stops.", flush=True)
            trainer.go(stop, 60 * a.minutes)
            print("Saved. The run is complete." if trainer.done else
                  f"Saved. Go on with:  python -m hex_lab.train --name {a.name} --resume", flush=True)


if __name__ == "__main__":
    main()
