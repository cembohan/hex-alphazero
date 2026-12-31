"""Networks of two runs against each other, at chosen training steps.

    python -m hex_lab.compare runs/p2-9x9/a runs/p2-9x9/b                         # the same steps, wherever both kept a network
    python -m hex_lab.compare runs/p2-9x9/a runs/p2-9x9/b --at 5000:10000 5000:15000    # a at 5,000 against b at 10,000 ...
    python -m hex_lab.compare runs/run1 runs/run1 --at 10000:50000                # two ages of one run
    python -m hex_lab.compare ... --show                                          # only the table, from saved games

Development openings, each played from both sides without the swap rule. A fixed number of simulations, no noise. Games go to
`matches/games.jsonl` and are never played twice, so this can be stopped and started again. They don't change any Elo, which
only uses games against the ladder.
"""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from . import jsonl, match, rate
from .ladder import progress_printer


@dataclasses.dataclass
class Score:
    games: int
    share: float  # won by the first network
    margin: float  # half of the 95% range
    split: float  # share of openings where each won one game


def score(records, a, b):
    """How `a` did against `b`, both player IDs, or None without games. The two games of an opening are alike, so the
    opening is the unit for the error."""
    openings = {}
    for r in records:
        if {r["red"], r["blue"]} == {a, b}:
            openings.setdefault(r["opening_id"], []).append(r["winner"] == a)
    if not openings:
        return None
    each, games = np.array([np.mean(v) for v in openings.values()]), sum(map(len, openings.values()))
    # Without any variation the usual formula would claim certainty. 3 / n is the 95% limit for something never seen in n tries.
    margin = 1.96 * each.std(ddof=1) / len(each) ** 0.5 if len(each) > 1 and each.std() > 0 else min(1, 3 / len(each))
    share = sum(map(sum, openings.values())) / games
    return Score(games, share, float(margin), float(np.mean([0 < s < 1 for s in each])))


def kept(folder):
    """{steps: file} of a run. After a crash two networks can have the same steps; the later one counts."""
    return {r["steps"]: r["file"] for r in jsonl.read(folder / "checkpoints.jsonl")}


def pairs_to_play(a, b, wanted):
    """[(steps of a, steps of b)]"""
    ours, theirs = kept(a), kept(b)
    if not wanted:
        if a.resolve() == b.resolve():
            raise SystemExit("this is one run: say which steps with --at")
        return [(s, s) for s in sorted(ours.keys() & theirs.keys())]
    pairs = [tuple(map(int, w.split(":"))) for w in wanted]
    for x, y in pairs:
        for folder, files, steps in ((a, ours, x), (b, theirs, y)):
            if steps not in files:
                raise SystemExit(f"{folder.name} kept no network at {steps} steps. It has: {', '.join(map(str, files))}")
    return pairs


def run_size(folder):
    return json.loads((folder / "config.json").read_text("utf-8"))["config"]["size"]


def compare(a, b, steps, games=1000, simulations=rate.SIMULATIONS, size=None, folder=match.MATCHES, show=False, progress=None):
    """Play what is missing and yield (steps of a, steps of b, Score) for each pair of steps."""
    size = size or run_size(b)
    for x, y in steps:
        players = [rate.Checkpoint.at(f / "checkpoints" / kept(f)[s], simulations) for f, s in ((a, x), (b, y))]
        if not show:
            def play(pairs, players=players):
                if not pairs:
                    return
                networks = {p.id: rate.evaluator(p, f) for p, f in zip(players, (a, b))}
                yield from rate.play_with_networks(pairs, networks)

            match.run_matches([(*players, games // 2)], size, folder, play=play, progress=progress)
        yield x, y, score(match.rated_games(size, folder), *(p.id for p in players))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path, help="folder of a run")
    p.add_argument("b", type=Path, help="folder of a run, may be the same")
    p.add_argument("--at", nargs="+", metavar="A:B", help="training steps of the two networks")
    p.add_argument("--games", type=int, default=1000, help="per pair of networks")
    p.add_argument("--simulations", type=int, default=rate.SIMULATIONS, help="per move")
    p.add_argument("--size", type=int, help="board. Networks can play on any; default: the one b was trained on")
    p.add_argument("--show", action="store_true", help="play nothing")
    a = p.parse_args()
    size = a.size or run_size(a.b)
    print(f"{size}x{size}, {a.simulations} simulations. A = {a.a.name}, B = {a.b.name}\n"
          f"{'A steps':>9}{'B steps':>9}{'games':>7}  A wins (95% range)   openings split")
    for x, y, s in compare(a.a, a.b, pairs_to_play(a.a, a.b, a.at), a.games, a.simulations, size, show=a.show,
                           progress=None if a.show else progress_printer()):
        text = f"{s.games:>7}  {s.share:6.1%} +/-{s.margin:5.1%}{s.split:>16.0%}" if s else "      0  not played"
        print(f"{x:>9,}{y:>9,}{text}", flush=True)


if __name__ == "__main__":
    main()
