"""Rate the fixed opponents against each other:

    python -m hex_lab.ladder                 # play what is missing, about 30 minutes, then print the table
    python -m hex_lab.ladder --show          # only print the table from saved games

Finished games are never replayed, so this can be stopped and started again.
"""
import argparse
import time

from .elo import report
from .match import PROCESSES, play_on_cpu, rated_games, run_matches
from .players import ALPHA_BETA, G8, GROUP8, LADDER, AlphaBeta, Random

# Links between the two families, so that both are on one scale. Chosen after a few quick games: closer than
# about 95 to 5, because more lopsided matches say little.
LINKS = [(AlphaBeta(d), G8(p)) for d, p in
         ((1, 100), (1, 1_000), (2, 1_000), (2, 10_000), (4, 10_000), (4, 100_000), (6, 10_000), (6, 100_000), (8, 100_000))]
# Random never wins. These few games only prove that.
FLOOR = [(AlphaBeta(1), Random()), (G8(100), Random())]
FLOOR_OPENINGS = 100


def pairings(openings=500):
    """(player, player, number of openings): neighbours within each family, the links, and random."""
    neighbours = [pair for family in (ALPHA_BETA, GROUP8) for pair in zip(family, family[1:])]
    return ([(a, b, openings) for a, b in neighbours + LINKS]
            + [(a, b, min(openings, FLOOR_OPENINGS)) for a, b in FLOOR])


def progress_printer(seconds=30):
    began = last = time.time()

    def show(done, total):
        nonlocal last
        if time.time() - last > seconds or done == total:
            last = time.time()
            print(f"{last - began:.0f} s: {done} of {total} pairs", flush=True)

    return show


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--size", type=int, default=7)
    a.add_argument("--openings", type=int, default=500)
    a.add_argument("--processes", type=int, default=PROCESSES)
    a.add_argument("--without", nargs="+", default=[], metavar="PLAYER", help="leave these out, for example ab-d8 where it is too slow")
    a.add_argument("--show", action="store_true")
    a.add_argument("--final", action="store_true", help="use the final openings: ONLY for final results")
    a = a.parse_args()
    if unknown := set(a.without) - {p.id for p in LADDER}:
        raise SystemExit(f"not on the ladder: {', '.join(sorted(unknown))}")
    which = "final" if a.final else "dev"
    if not a.show:
        chosen = [m for m in pairings(a.openings) if not {m[0].id, m[1].id} & set(a.without)]
        new = run_matches(chosen, a.size, which=which, allow_final=a.final,
                          play=lambda pairs: play_on_cpu(pairs, a.processes), progress=progress_printer())
        print(f"played {new} new games")
    ladder = {p.id for p in LADDER}
    games = [r for r in rated_games(a.size, which=which) if {r["red"], r["blue"]} <= ladder]
    print(f"\n{a.size}x{a.size}, {which} openings\n{report(games)}")


if __name__ == "__main__":
    main()
