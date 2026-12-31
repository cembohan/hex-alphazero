"""One course agent in a process of its own, for `hex_lab.tournament`. Not for use by hand.

    python opponent.py <folder of the old project> <agent folder, e.g. Group8> <red|blue>

Runs the agent's own, unchanged code with the old project as working directory, as the old referee did. One JSON line
per move in, one out. Only the call of `make_move` is timed, as there.
"""
import importlib
import json
import os
import sys
import time
import traceback


def main():
    project, folder, colour = sys.argv[1:]
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever the agent prints goes to the log, not between our answers
    sys.stdout = sys.stderr
    os.chdir(project)
    sys.path[0] = project  # instead of the folder of this file

    from src.Board import Board
    from src.Colour import Colour
    from src.Move import Move

    module, name = open(f"agents/{folder}/cmd.txt", encoding="utf-8").readline().split()
    agent = getattr(importlib.import_module(module), name)(Colour[colour.upper()])

    def say(answer):
        answers.write(json.dumps(answer) + "\n")
        answers.flush()

    say({"ready": True})
    for line in sys.stdin:
        ask = json.loads(line)
        if ask["swapped"]:  # the referee tells both agents their new colour after a swap
            agent.colour = Colour[ask["colour"].upper()]
        board = Board(ask["size"])
        for stones, owner in ((ask["red"], Colour.RED), (ask["blue"], Colour.BLUE)):
            for x, y in stones:
                board.set_tile_colour(x, y, owner)
        last = None if ask["last"] is None else Move(*ask["last"])
        began = time.perf_counter_ns()
        try:
            move, error = agent.make_move(ask["turn"], board, last), None
        except Exception:
            move, error = None, traceback.format_exc()
        seconds = (time.perf_counter_ns() - began) / 1e9
        valid = type(move) is Move and type(move.x) is int and type(move.y) is int
        say({"move": [move.x, move.y] if valid else None, "said": repr(move)[:200], "error": error, "seconds": seconds})


if __name__ == "__main__":
    main()
