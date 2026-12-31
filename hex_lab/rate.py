"""How strong are saved networks? Matches against the alpha-beta ladder on the development openings.

    python -m hex_lab.rate --run run1                         # every kept checkpoint that has no rating yet
    python -m hex_lab.rate --run run1 --depths 1 2 6          # later on: also against the other depths
    python -m hex_lab.rate --run run1 --every 4 --simulations 800
    python -m hex_lab.rate --run run1 --files step-0005000-s1.pt --games 1000
    python -m hex_lab.rate --old 10 100 233                   # the network of the old project after these epochs
    python -m hex_lab.rate --run run1 --show                  # only the table, from saved games

A fixed number of simulations per move, no noise, always the most visited action. Each network plays 100 games against
depth 4 and 100 against depth 8. Depth 8 thinks long, so a network that wins less than 10% of the first 20 games against it
doesn't play the rest. All games go to `matches/games.jsonl` and are
never played twice, so this can be stopped and started again. Nothing here ever reaches the training data.

Training does the same by itself at its checkpoints (settings `rate_every` and `rate_games`).
"""
import argparse
import dataclasses
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import hexgame
import numpy as np

from . import elo, jsonl, match, metrics, network, old_network, openings
from .players import ALPHA_BETA, LADDER, AlphaBeta
from .recorder import RUNS

SIMULATIONS, GAMES, DEPTHS = 200, 100, (4, 8)  # games against each depth
SLOW, FIRST_LOOK, HOPELESS = 8, 20, 0.10  # below this score in the first games against this depth, the rest are skipped


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """A network kept by `train.py`, as a match player."""

    run: str
    file: str
    sha256: str
    simulations: int

    @property
    def id(self):
        return f"{self.run}/{self.file.removesuffix('.pt')}-n{self.simulations}"

    @classmethod
    def at(cls, path, simulations=SIMULATIONS):
        path = Path(path).resolve()
        return cls(path.parents[1].name, path.name, network.file_hash(path), simulations)


@dataclasses.dataclass(frozen=True)
class Old:
    """The network of the old project after `epoch` epochs, in the new search."""

    epoch: int
    sha256: str
    simulations: int

    @property
    def id(self):
        return f"old-{self.epoch}-n{self.simulations}"

    @classmethod
    def at(cls, epoch, simulations=SIMULATIONS):
        return cls(epoch, network.file_hash(old_network.old_checkpoint(epoch)), simulations)


class _Game:
    def __init__(self, pair, number):
        self.id, *self.players = pair.games()[number]
        self.opening, self.game = pair.opening, openings.start(pair.size, pair.opening["moves"])
        self.bots, self.seconds, self.work = [None, None], [0.0, 0.0], [0, 0]

    def reply(self):
        """The move of a player that needs no GPU: (action, work, seconds)."""
        who, began = self.game.to_act, time.perf_counter()
        action, work = self._bot(who)(self.game)
        return action, work, time.perf_counter() - began

    def _bot(self, who):
        player = self.players[who]
        if isinstance(player, AlphaBeta):  # it has a large table but remembers nothing, so each thread needs only one
            bots = _own.__dict__.setdefault("bots", {})
            if player not in bots:
                bots[player] = player.bot(0)
            return bots[player]
        self.bots[who] = self.bots[who] or player.bot(match.bot_seed(self.id, ("red", "blue")[who]))
        return self.bots[who]

    def play(self, action, work, seconds):
        who = self.game.to_act
        self.work[who] += work
        self.seconds[who] += seconds
        self.game.play(action)

    def record(self):
        return match.game_record(self.id, *self.players, self.opening, self.game, self.seconds, self.work)


_own = threading.local()


class _Side:
    """A network's part in many games. All that wait for its move are searched together."""

    def __init__(self, player, evaluate, games):
        self.player, self.evaluate, self.games = player, evaluate, games
        self.slot = {g.id: i for i, g in enumerate(games)}
        self.search = hexgame.Search([g.game for g in games], [0] * len(games))  # seeds only matter for noise
        self.planes = np.empty((self.search.max_batch, hexgame.INPUT_PLANES, games[0].game.size, games[0].game.size), np.float32)
        self.asked, self.took = set(), np.zeros(len(games))

    def ask(self, game):
        i = self.slot[game.id]
        self.search.follow([i], [game.game])
        self.search.start([i], self.player.simulations, noise=False)
        self.asked.add(i)

    def step(self):
        """Evaluate one batch. Returns (game, action, work, seconds) for every search that is done."""
        if not self.asked:
            return []
        began = time.perf_counter()
        if n := self.search.collect(self.planes):
            self.search.deliver(*self.evaluate(self.planes[:n]))
        self.took[list(self.asked)] += (time.perf_counter() - began) / len(self.asked)
        done = [i for i in self.search.ready().tolist() if i in self.asked]
        if not done:
            return []
        self.asked -= set(done)
        actions = self.search.results(done).visits.argmax(1).tolist()
        out = [(self.games[i], a, self.player.simulations, self.took[i]) for i, a in zip(done, actions)]
        self.took[done] = 0
        return out


def play_with_networks(pairs, networks, stop=lambda: False, threads=match.PROCESSES):
    """For `match.run_matches`: play all pairs at once and yield each when it is finished. `networks`: from a player's ID to
    its evaluator; the others play on the CPU. They need threads only, because the engine lets them run at the same time."""
    games = [[_Game(pair, k) for k in range(2)] for pair in pairs]
    pair_of = {g.id: both for both in games for g in both}
    by_player = defaultdict(list)
    for both in games:
        for g in both:
            for player in g.players:
                if player.id in networks:
                    by_player[player].append(g)
    sides = {player.id: _Side(player, networks[player.id], some) for player, some in by_player.items()}
    replies = {}
    pool = ThreadPoolExecutor(threads)

    def ask(g):
        player = g.players[g.game.to_act]
        if player.id in sides:
            sides[player.id].ask(g)
        else:
            replies[pool.submit(g.reply)] = g

    try:
        for both in games:
            for g in both:
                ask(g)
        while (busy := any(s.asked for s in sides.values())) or replies:
            if stop():
                return
            moved = [m for side in sides.values() for m in side.step()]
            for reply in wait(replies, 0 if busy else None, FIRST_COMPLETED).done:
                moved.append((replies.pop(reply), *reply.result()))
            for g, action, work, seconds in moved:
                g.play(action, work, seconds)
                if g.game.winner is None:
                    ask(g)
                elif all(other.game.winner is not None for other in pair_of[g.id]):
                    yield [other.record() for other in pair_of[g.id]]
    finally:
        pool.shutdown(cancel_futures=True)


def strength(player, size=7, folder=match.MATCHES):
    """Metric values from all saved games of this player against the ladder, {} without any. Someone who never won, or
    never lost, only has a limit: then `strength/elo` is missing, and one end of the range too."""
    ladder, games = {p.id for p in LADDER}, match.rated_games(size, folder)
    mine = [r for r in games if player.id in (r["red"], r["blue"]) and {r["red"], r["blue"]} & ladder]
    if not mine:
        return {}
    out = {}
    for p in ALPHA_BETA:
        if some := [r["winner"] == player.id for r in mine if p.id in (r["red"], r["blue"])]:
            out[f"strength/score_d{p.depth}"] = sum(some) / len(some)
    # The ladder's own games fix the scale. Other networks are left out, so that a rating never changes later.
    rating = next(r for r in elo.rate([r for r in games if {r["red"], r["blue"]} <= ladder] + mine, resamples=300) if r.id == player.id)
    if rating.wins:
        out["strength/elo_low"] = rating.low
    if rating.wins < rating.games:
        out["strength/elo_high"] = rating.high
    if 0 < rating.wins < rating.games:
        out["strength/elo"] = rating.elo
    return out


def check_ladder(size=7, folder=match.MATCHES):
    """Raise if the ladder's own games are missing. `matches/` is not in git."""
    if not any({r["red"], r["blue"]} == {"ab-d4", "ab-d6"} for r in match.rated_games(size, folder)):
        raise FileNotFoundError(f"{folder} has no games of the ladder, so nothing can be rated. Copy its games.jsonl and "
                                "players.jsonl from where they were played, or play them with python -m hex_lab.ladder")


def rate(player, evaluate, games=GAMES, depths=DEPTHS, size=7, folder=match.MATCHES, stop=lambda: False, progress=None):
    """Play `games` games against alpha-beta of each depth, and return `strength`; None if stopped."""
    def meet(depth, count):
        match.run_matches([(player, AlphaBeta(depth), count // 2)], size, folder, progress=progress,
                          play=lambda pairs: play_with_networks(pairs, {player.id: evaluate}, stop))

    for depth in sorted(depths):
        if depth == SLOW and games > FIRST_LOOK:
            meet(depth, FIRST_LOOK)
            if stop():
                return None
            if strength(player, size, folder)[f"strength/score_d{depth}"] < HOPELESS:
                continue
        meet(depth, games)
        if stop():
            return None
    return strength(player, size, folder)


def evaluator(player, folder=None):
    if isinstance(player, Old):
        return network.Evaluator(old_network.load_old(player.epoch))
    return network.Evaluator(network.load(folder / "checkpoints" / player.file)[0])


def rate_checkpoint(folder, file, games=GAMES, depths=DEPTHS, simulations=SIMULATIONS, matches=match.MATCHES, stop=lambda: False,
                    progress=None):
    """Rate a kept checkpoint of the run in `folder` and add the result to its ratings.jsonl. Returns the values, or None
    if stopped."""
    began, folder = time.perf_counter(), Path(folder)
    about = next(r for r in jsonl.read(folder / "checkpoints.jsonl") if r["file"] == file)
    player = Checkpoint.at(folder / "checkpoints" / file, simulations)
    if player.sha256 != about["sha256"]:
        raise ValueError(f"{file} has changed since it was kept")
    size = network.load(folder / "checkpoints" / file)[1]["size"]
    values = rate(player, evaluator(player, folder), games, depths, size, matches, stop, progress)
    if values is None:
        return None
    metrics.check(values)
    out = jsonl.Writer(folder / "ratings.jsonl")
    counters = {k: about[k] for k in ("games", "positions", "steps", "evaluations", "seconds")}
    out.write({"player": player.id, "file": file, "simulations": simulations, "asked_games": games, "depths": sorted(depths), **counters, "time": match.now(),
               "rating_seconds": round(time.perf_counter() - began, 1), "values": values})
    out.close()
    return values


def ratings(folder):
    """The newest rating of every player of a run, by player ID."""
    return {r["player"]: r for r in jsonl.read(Path(folder) / "ratings.jsonl")}


def describe(values):
    """A rating as text."""
    low, high = (f"{values[k]:.0f}" if k in values else None for k in ("strength/elo_low", "strength/elo_high"))
    if "strength/elo" in values:
        text = f"{values['strength/elo']:>5.0f}  ({low} to {high})"
    else:
        text = f"above {low}, never lost" if low else f"below {high}, never won"
    scores = [f"{k.rsplit('_', 1)[1]} {v:.0%}" for k, v in values.items() if "score" in k]
    return f"{text:<28}{'  '.join(scores)}"


def show(folder):
    print(f"\n{folder}\n{'steps':>9}{'evaluations':>15}{'simulations':>13}  Elo (95% range), then the share of games won against each depth")
    for r in sorted(ratings(folder).values(), key=lambda r: (r["simulations"], r["evaluations"])):
        print(f"{r['steps']:>9,}{r['evaluations']:>15,}{r['simulations']:>13}  {describe(r['values'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="a run's name")
    p.add_argument("--files", nargs="+", help="only these checkpoints of the run")
    p.add_argument("--every", type=int, default=1, help="only every so many checkpoints, and the last one")
    p.add_argument("--old", nargs="+", type=int, metavar="EPOCH", help="networks of the old project: 10, 20 ... 230, 233")
    p.add_argument("--simulations", type=int, nargs="+", default=[SIMULATIONS], help="per move")
    p.add_argument("--games", type=int, default=GAMES, help="against each depth")
    p.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS), choices=[a.depth for a in ALPHA_BETA], help="of alpha-beta")
    p.add_argument("--show", action="store_true", help="play nothing")
    p.add_argument("--runs", type=Path, default=RUNS)
    a = p.parse_args()
    if not (a.run or a.old):
        p.error("say what to rate: --run or --old")
    check_ladder()
    from .ladder import progress_printer
    for simulations in a.simulations:
        for epoch in a.old or []:
            player = Old.at(epoch, simulations)
            values = strength(player) if a.show else rate(player, evaluator(player), a.games, a.depths, progress=progress_printer())
            print(f"{player.id:<16}{describe(values) if values else 'no games'}", flush=True)
        if a.run and not a.show:
            files = [r["file"] for r in jsonl.read(a.runs / a.run / "checkpoints.jsonl")]
            files = a.files or list(dict.fromkeys(files[::a.every] + files[-1:]))
            done = {(r["file"], r["simulations"], depth) for r in jsonl.read(a.runs / a.run / "ratings.jsonl")
                    if r["asked_games"] >= a.games for depth in r["depths"]}
            for file in files:
                if depths := [d for d in a.depths if (file, simulations, d) not in done]:
                    values = rate_checkpoint(a.runs / a.run, file, a.games, depths, simulations, progress=progress_printer())
                    print(f"{file} with {simulations} simulations: {describe(values)}", flush=True)
    if a.run:
        show(a.runs / a.run)


if __name__ == "__main__":
    main()
