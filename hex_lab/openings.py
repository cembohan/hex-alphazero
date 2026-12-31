"""Frozen openings for matches that are hard for either side, kept in `openings/`.

* `dev`: 500 per board size, for everyday measurements.
* `final`: 1,000 per board size, only for final results. Never tune anything on these. Loading them needs
  `allow_final=True`.

They are made once with `python -m hex_lab.openings`, which continues where it was stopped, and must not change: every rating depends on them.

An opening is 2 to 4 random stones, red and blue in turn with red first, so red is to move after 2 or 4 and blue
after 3. Openings that are equal after turning the board, or after mirroring it with the colours exchanged, count
as the same one.

Without draws every position is won for one side, so no opening is really even. We keep those that two
middle rungs of the ladder, each playing itself with fresh random numbers, win 35 to 65% of the time as the side to
move. The tests go from cheap to expensive, and an opening is dropped at the first one it fails:

1. `value`: the stronger rung's own guess, averaged over 4 searches, is in `VALUES`. This only saves time. The range
   comes from a trial with 160 other openings.
2. `WEAK` wins 35 to 65% of 40 games.
3. `STRONG` wins 25 to 75% of 12 games, and 35 to 65% after 20 more.

32 games give a rough estimate (+/-17 points), so some kept openings are really outside the range.
`python -m hex_lab.openings --check` measures how many, with new games.
"""
import argparse
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hexgame

from . import jsonl

FOLDER = Path(__file__).resolve().parents[1] / "openings"
SIZES = {"dev": 500, "final": 1000}
STONES = (2, 3, 4)
WEAK, STRONG = 1_000, 10_000  # playouts per move of the two g8 rungs
VALUES = (0.48, 0.56)
STAGES = ("value", "weak", "strong", "kept")  # where a candidate stopped


def path(size, which):
    return FOLDER / f"{size}x{size}-{which}.jsonl"


def load(size=7, which="dev", allow_final=False):
    if which != "dev" and not allow_final:
        raise PermissionError("the final openings are only for final results; pass allow_final=True if this is one")
    return jsonl.read(path(size, which))


def start(size, moves):
    """The game after these actions, without the swap rule."""
    game = hexgame.Game(size, False)
    for move in moves:
        game.play(move)
    return game


def reserved(size=7):
    """`Game.key` of every opening in both sets. Training must never start a game from one of these."""
    if missing := [path(size, which).name for which in SIZES if not path(size, which).exists()]:
        raise FileNotFoundError(f"{missing} not made yet, so its openings can't be avoided: "
                                f"run python -m hex_lab.openings --size {size}")
    return {start(size, o["moves"]).key for which in SIZES for o in load(size, which, allow_final=True)}


def candidates(size):
    """Random openings without end, all different, always the same ones in the same order."""
    rng, seen = random.Random(f"openings-{size}"), set()
    while True:
        moves = rng.sample(range(size * size), rng.choice(STONES))
        key = start(size, moves).key
        if key not in seen:
            seen.add(key)
            yield moves


def wins(size, moves, playouts, seeds):
    """How often the side to move wins when g8 plays itself, one game per seed."""
    won = 0
    for seed in seeds:
        game, bot = start(size, moves), hexgame.G8(playouts, seed)
        mover = game.to_act
        while game.winner is None:
            game.play(bot.search(game)[0])
        won += game.winner == mover
    return won


def within(won, games, low=0.35):
    return low <= won / games <= 1 - low


def judge(job):
    """Put one candidate through the tests. `job` is (size, number, moves)."""
    size, number, moves = job
    seed = number * 1000  # every game of every candidate gets its own
    game = start(size, moves)
    out = {"number": number, "moves": moves, "to_move": "red" if game.red_to_move else "blue"}
    values = [hexgame.G8(STRONG, seed + i).search(game)[1] for i in range(4)]
    out["value"] = round(sum(values) / 4, 4)
    if not VALUES[0] <= out["value"] <= VALUES[1]:
        return {**out, "stopped": "value"}
    out["weak"] = [wins(size, moves, WEAK, range(seed + 100, seed + 140)), 40]
    if not within(*out["weak"]):
        return {**out, "stopped": "weak"}
    won = wins(size, moves, STRONG, range(seed + 200, seed + 212))
    out["strong"] = [won, 12]
    if within(won, 12, low=0.25):
        out["strong"] = [won + wins(size, moves, STRONG, range(seed + 212, seed + 232)), 32]
        if within(*out["strong"]):
            return {**out, "stopped": "kept"}
    return {**out, "stopped": "strong"}


def make(size, processes, sets=SIZES):
    """Make the given sets. `dev` is the first 500 candidates that pass and `final` the 1,000 after them, so it makes no
    difference whether they are made in one go."""
    # Every tested candidate is saved, so that this can be stopped and continued.
    log = FOLDER.parent / "matches" / f"openings-{size}x{size}-tested.jsonl"
    tested, source, began = jsonl.read(log), candidates(size), time.time()
    for record in tested:
        if next(source) != record["moves"]:
            raise ValueError("the saved candidates are not from this version")
    out = jsonl.Writer(log)
    with ProcessPoolExecutor(processes) as pool:
        first = 0
        for which, count in SIZES.items():
            if which in sets:
                while (kept := sum(r["stopped"] == "kept" for r in tested)) < first + count:
                    print(f"{time.time() - began:.0f} s: tested {len(tested)}, kept {kept} of {first + count}", flush=True)
                    batch = list(pool.map(judge, [(size, len(tested) + i, next(source)) for i in range(40 * processes)]))
                    out.write_many(batch)
                    tested += batch
                _freeze(size, which, [r for r in tested if r["stopped"] == "kept"][first:first + count])
            first += count
    out.close()
    show_rates(tested)


def _freeze(size, which, kept):
    records = []
    for i, r in enumerate(kept):
        stats = {f"g8-{p}": {"wins": r[k][0], "games": r[k][1]} for k, p in (("weak", WEAK), ("strong", STRONG))}
        records.append({"id": f"{size}x{size}-{which}-{i:04d}", "moves": r["moves"], "to_move": r["to_move"],
                        "value": r["value"], "side_to_move": stats})
    if not path(size, which).exists():
        out = jsonl.Writer(path(size, which))
        out.write_many(records)
        out.close()
    elif load(size, which, allow_final=True) != records:
        raise ValueError(f"{path(size, which)} is frozen, but the saved candidates give other openings")


def show_rates(tested):
    """How many candidates reached each test and passed it, by number of stones."""
    print("stones  tested" + "".join(f"  passed {s:<6}" for s in STAGES[:-1]))
    for stones in (*STONES, "all"):
        ends = Counter(STAGES.index(r["stopped"]) for r in tested if stones in ("all", len(r["moves"])))
        left = total = sum(ends.values())
        line = f"{stones:>6}{total:>8}"
        for i in range(len(STAGES) - 1):
            left -= ends[i]
            line += f"{left:>8} {left / total:>5.0%}"
        print(line)


def check(size, processes, sets=SIZES, count=120, games=40):
    """Measure some of the kept openings again with new games. The filter picked lucky estimates, these are not."""
    book = [o for which in sets for o in load(size, which, allow_final=True)]
    book = random.Random("check").sample(book, count)
    jobs = [(size, o["moves"], STRONG, range(10**9 + 1000 * i, 10**9 + 1000 * i + games)) for i, o in enumerate(book)]
    with ProcessPoolExecutor(processes) as pool:
        rates = [w / games for w in pool.map(wins, *zip(*jobs))]
    mean = sum(rates) / count
    spread = sum((r - mean) ** 2 for r in rates) / (count - 1)
    chance = sum(r * (1 - r) for r in rates) / count / (games - 1)
    print(f"{count} kept openings, {games} new games each by g8-{STRONG}: the side to move wins {mean:.1%} on average; "
          f"{sum(within(r, 1) for r in rates) / count:.0%} are measured within 35 to 65%, "
          f"{sum(within(r, 1, 0.3) for r in rates) / count:.0%} within 30 to 70%.\nThe real rates spread by "
          f"+/-{max(0, spread - chance) ** 0.5:.1%} (standard deviation, chance removed).")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--size", type=int, default=7)
    a.add_argument("--processes", type=int, default=8)
    a.add_argument("--set", choices=SIZES, help="only this set (default: both); to be made in this order")
    a.add_argument("--check", action="store_true", help="measure a sample of the frozen openings again")
    a = a.parse_args()
    (check if a.check else make)(a.size, a.processes, [a.set] if a.set else list(SIZES))
