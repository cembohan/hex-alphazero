"""The final tournament: our finished agent against the course agents, each running its original code.

    python -m hex_lab.tournament                    # play what is missing, then show the table
    python -m hex_lab.tournament --show             # only the table
    python -m hex_lab.tournament --only Group8      # only these opponents (also: swap, mirror)
    python -m hex_lab.tournament --test             # one pair per opponent on DEVELOPMENT openings, in a separate folder

Games go to `matches/course-tournament/games.jsonl`, never
to the rated games. A stopped tournament continues; a game that was cut off is played again from its start.

The opponents think against a clock, so nothing else heavy may run meanwhile. The referee's rules are those of the old
project (`src/Game.py`): 5 minutes per player and game; an illegal move or running out of time loses.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import hexgame
import numpy as np
import psutil
import torch

from . import jsonl, match, network, openings
from .search import Player

SIZE, SIMULATIONS, LIMIT = 7, 800, 300.0
GRACE = 30  # seconds after its limit before a silent opponent is stopped
PROJECT = Path(os.environ.get("HEX_COURSE_PROJECT", "course"))  # the course simulator with the agents, not part of this repository
WEIGHTS = match.MATCHES / "group8-test" / "run1" / "checkpoints" / "step-0067501.pt"
SHA256 = "f1298c02508e069b3b7a94e78e14dbb2dea71889cde8dbb2353b3616b9687ec0"
FOLDER = match.MATCHES / "course-tournament"
# The paper's group numbers and the folders of the old project. `Group3` is our own old agent.
GROUPS = {1: "Group2", 2: "Group4", 3: "Group5", 4: "Group7", 5: "Group8", 6: "Group9", 7: "Group10", 8: "Group12",
          9: "Group101", 10: "Group123"}
STRONG = ("Group8", "Group101", "Group123")
CUT = {"Group101": 10, "Group123": 10, "mirror": 10}  # openings in the first block
# Whoever wins a game in the first block of 20 plays a second one, on openings nobody else gets. EXTRA: position of the first extra
# opening in the final set. Group8 had played 100 games before this rule; the paper counts its first 40.
BLOCK, MOST = 20, 40
EXTRA = {"Group5": 230, "Group101": 130}
SWAP = ("Group5", *STRONG)  # with the swap rule: everyone who won a paired game, and Group123
AT_ONCE, ALONE = 4, ("Group123",)  # games at the same time; this one uses 8 threads itself


class _Play(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, planes):
        policy, win = self.net(planes)
        return torch.cat([policy, torch.tanh(win / 2)[:, None]], 1)


class Network:
    """Our side's network. Up to `AT_ONCE` games ask at the same time, one position each, and are answered together. The
    batch always has the same shape and full 32-bit precision, so that a move doesn't depend on the other games."""

    def __init__(self):
        if network.file_hash(WEIGHTS) != SHA256:
            raise ValueError(f"{WEIGHTS} is not the network this tournament is about")
        torch.backends.cudnn.benchmark = False  # the same algorithm in every session
        self.batch = torch.zeros(AT_ONCE, hexgame.INPUT_PLANES, SIZE, SIZE)
        net = _Play(network.load(WEIGHTS)[0]).cuda().eval()
        with torch.inference_mode():
            self.net = torch.jit.freeze(torch.jit.trace(net, self.batch.cuda()))  # half the delay of the plain network
            for _ in range(20):
                self.net(self.batch.cuda())
        self.asked = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def __call__(self, planes):
        answer = queue.Queue(1)
        self.asked.put((planes.copy(), answer))
        out = answer.get()
        if isinstance(out, Exception):
            raise out
        return out[None, :-1].copy(), out[-1:].copy()

    @torch.inference_mode()
    def _run(self):
        while True:
            some = [self.asked.get()]
            while len(some) < AT_ONCE and not self.asked.empty():
                some.append(self.asked.get())
            try:
                self.batch.zero_()
                for row, (planes, _) in enumerate(some):
                    self.batch[row] = torch.from_numpy(planes[0])
                out = self.net(self.batch.cuda()).cpu().numpy()
            except Exception as e:
                out = [e] * len(some)
            for row, (_, answer) in enumerate(some):
                answer.put(out[row])


class Ours:
    def __init__(self, evaluate, game):
        self.player = Player([game], evaluate, SIMULATIONS, pool=hexgame.Pool(1))
        self.searches = []

    def move(self, game, swapped):
        began = time.perf_counter()
        actions, found = self.player.move([game])
        seconds = time.perf_counter() - began
        self.searches.append({"turn": len(game.history) + 1, "value": round(float(found.value[0]), 4),
                              "network_value": round(float(found.network_value[0]), 4), "finished": int(found.finished[0]),
                              "simulations": int(found.simulations[0]), "visits": found.visits[0].tolist()})
        return int(actions[0]), seconds, None

    def close(self):
        pass


class Theirs:
    def __init__(self, folder, colour, log):
        self.log = open(log, "wb")
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).with_name("opponent.py")), str(PROJECT), folder, colour],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, creationflags=subprocess.CREATE_NO_WINDOW)
        self.answers, self.used, self.searches = queue.Queue(), 0.0, None
        threading.Thread(target=self._listen, daemon=True).start()
        if self.answers.get(timeout=120) != {"ready": True}:
            raise RuntimeError(f"{folder} did not start, see {log}")

    def _listen(self):
        for line in self.process.stdout:
            self.answers.put(json.loads(line))
        self.answers.put(None)

    def move(self, game, swapped):
        red, blue = ([divmod(c, SIZE) for c in range(SIZE**2) if bits >> c & 1] for bits in game.bits)
        last = None
        if game.history:
            last = [-1, -1] if game.history[-1] == SIZE**2 else divmod(game.history[-1], SIZE)
        ask = {"size": SIZE, "turn": len(game.history) + 1, "colour": "red" if game.red_to_move else "blue", "swapped": swapped,
               "red": red, "blue": blue, "last": last}
        try:
            self.process.stdin.write(json.dumps(ask).encode() + b"\n")
            self.process.stdin.flush()
            answer = self.answers.get(timeout=LIMIT - self.used + GRACE)
        except queue.Empty:
            return None, LIMIT - self.used + GRACE, "timeout"
        except OSError:
            answer = None
        if answer is None:
            return None, 0.0, "crash"
        self.used += answer["seconds"]
        if answer["error"]:
            return None, answer["seconds"], "crash"
        if answer["move"] is None:
            return None, answer["seconds"], "illegal"
        x, y = answer["move"]
        if (x, y) == (-1, -1):
            return SIZE**2, answer["seconds"], None
        return x * SIZE + y if 0 <= x < SIZE and 0 <= y < SIZE else None, answer["seconds"], None

    def close(self):
        for process in [*psutil.Process(self.process.pid).children(recursive=True)] if self.process.poll() is None else []:
            process.kill()  # Group123 starts a Java program
        self.process.kill()
        self.process.wait()
        self.log.close()


class Load:
    """How busy the whole computer is, in %, sampled once a second: to see afterwards if something disturbed a game."""

    def __init__(self):
        self.samples = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.samples.append(psutil.cpu_percent(1))

    def since(self, start):
        some = self.samples[start:]
        return round(sum(some) / len(some), 1) if some else None


def schedule(which, played=()):
    """Every game of the tournament as (game ID, opponent, opening or None, whether our agent acts first). `played`: the records
    so far, which decide about the extra blocks."""
    book, games = iter(openings.load(SIZE, which, allow_final=which == "final")), []
    if which == "dev":  # the harness test: one pair each, and one swap pair
        for folder in GROUPS.values():
            opening = next(book)
            games += [(f"test|{folder}|{opening['id']}|{k}", folder, opening, k == 1) for k in (1, 2)]
        return games + [(f"test|swap|{folder}|{k}", folder, None, k == 1) for folder in STRONG for k in (1, 2)]
    for folder in GROUPS.values():
        for i in range(50 if folder in STRONG else 10):
            opening = next(book)  # also those of CUT are used up, so that all other openings stay where they were planned
            if folder in CUT and i >= CUT[folder]:
                continue
            games += [(f"{folder}|{opening['id']}|{k}", folder, opening, k == 1) for k in (1, 2)]
    for folder in STRONG:
        games += [(f"swap|{folder}|{k}", folder, None, k % 2 == 1) for k in range(1, 21)]
    for _ in range(CUT["mirror"]):
        opening = next(book)
        games += [(f"mirror|{opening['id']}|{k}", "mirror", opening, k == 1) for k in (1, 2)]
    won = {r["id"]: r["won"] for r in played}
    book = openings.load(SIZE, which, allow_final=True)
    for folder, at in EXTRA.items():
        block, count = [g[0] for g in games if g[1] == folder and g[2]], BLOCK
        while count < MOST and all(i in won for i in block) and not all(won[i] for i in block):
            more = [(f"{folder}|{o['id']}|{k}", folder, o, k == 1) for o in book[at:at + BLOCK // 2] for k in (1, 2)]
            games, block, count, at = games + more, [g[0] for g in more], count + BLOCK, at + BLOCK // 2
    return games + [(f"swap|{folder}|{k}", folder, None, k % 2 == 1) for folder in SWAP if folder not in STRONG for k in range(1, 21)]


def play(job, evaluate, folder, load):
    """One game. Our agent is player 0 of the record if `first`: the player who put down (or was given) the first stone."""
    name, opponent, opening, first = job
    game = openings.start(SIZE, opening["moves"]) if opening else hexgame.Game(SIZE, True)
    ours, load_from = Ours(evaluate, game), len(load.samples)
    if opponent == "mirror":
        theirs = Ours(evaluate, game)
    else:
        theirs = Theirs(opponent, "blue" if first else "red", folder / "logs" / (name.replace("|", "-") + ".log"))
    players = (ours, theirs) if first else (theirs, ours)
    used, turns, end, swapped, said = [0.0, 0.0], [], "connection", False, None
    try:
        while game.winner is None:
            who = game.to_act
            action, seconds, problem = players[who].move(game, swapped)
            used[who] += seconds
            turns.append(round(seconds, 4))
            if used[who] > LIMIT:
                problem = "timeout"
            elif problem is None and (action is None or action not in game.actions()):
                problem, said = "illegal", action
            if problem:
                end, winner = problem, 1 - who
                break
            game.play(action)
            swapped |= action == SIZE**2
        else:
            winner = game.winner
    finally:
        theirs.close()
    moves = list(game.history)
    red = 1 if swapped else 0  # the player who has red at the end
    return {"format": 1, "id": name, "opponent": opponent, "opening_id": opening["id"] if opening else None,
            "opening_stones": len(opening["moves"]) if opening else 0, "swap_rule": opening is None, "ours_first": first,
            "ours_red": (red == 0) == first, "swapped": swapped, "moves": moves, "turns": len(moves), "end": end, "illegal": said,
            "won": (winner == 0) == first, "winner_red": winner == red, "seconds": [round(s, 3) for s in used],
            "turn_seconds": turns, "searches": ours.searches, "computer_load": load.since(load_from), "time": match.now()}


def about(folder):
    """Write down once what was played with what, and refuse to continue with something else."""
    files = {str(p.relative_to(PROJECT)): network.file_hash(p) for g in GROUPS.values() for p in sorted((PROJECT / "agents" / g).rglob("*"))
             if p.suffix in (".py", ".java", ".class", ".txt")}
    files |= {str(p.relative_to(PROJECT)): network.file_hash(p) for p in sorted((PROJECT / "src").glob("*.py"))}
    now = {"weights": str(WEIGHTS), "sha256": SHA256, "simulations": SIMULATIONS, "limit": LIMIT, "at_once": AT_ONCE,
           "alone": list(ALONE), "groups": {str(k): v for k, v in GROUPS.items()}, "opponent_files": files,
           "python": sys.version, "engine": network.file_hash(hexgame.__file__ if hexgame.__file__.endswith("pyd") else next(Path(hexgame.__file__).parent.glob("*.pyd")))}
    path = folder / "about.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != now:
            raise ValueError(f"{path} describes another tournament")
    else:
        path.write_text(json.dumps(now, indent=1), encoding="utf-8")


def run(folder, which, only, once=False):
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    about(folder)
    with match._only_one(folder):
        def missing():
            played = jsonl.read(folder / "games.jsonl")
            done = {r["id"] for r in played}
            return [g for g in schedule(which, played) if g[0] not in done and (not only or g[1] in only or g[0].split("|")[0] in only)]

        todo = missing()
        out, load, evaluate, began = jsonl.Writer(folder / "games.jsonl"), Load(), Network(), time.time()
        time.sleep(1.5)
        count = 0
        try:
            # Opponents one after another, so that each meets the same conditions in all its games. After each, look again:
            # its games may have led to an extra block.
            while todo:
                key = todo[0][1], todo[0][2] is None
                some = [g for g in todo if (g[1], g[2] is None) == key]
                with ThreadPoolExecutor(1 if key[0] in ALONE else AT_ONCE) as pool:
                    try:
                        for finished in as_completed([pool.submit(play, g, evaluate, folder, load) for g in some]):
                            r = finished.result()
                            out.write(r)
                            count += 1
                            print(f"{count}  {(time.time() - began) / 60:6.1f} min  {r['id']:<24} {'won ' if r['won'] else 'LOST'} "
                                  f"{r['end']:<10} {r['turns']} turns, {r['seconds']} s, load {r['computer_load']}%", flush=True)
                    except BaseException:
                        pool.shutdown(cancel_futures=True)
                        raise
                todo = [g for g in todo if g not in some] if once else missing()
        finally:
            out.close()


def show(folder):
    games = jsonl.read(folder / "games.jsonl")
    for key in dict.fromkeys((r["opponent"], r["swap_rule"]) for r in games):
        some = [r for r in games if (r["opponent"], r["swap_rule"]) == key]
        won = sum(r["won"] for r in some)
        print(f"{key[0]:<10}{'swap' if key[1] else '':<6}{won:>4}/{len(some):<4}{won / len(some):>7.1%}  turns {np.mean([r['turns'] for r in some]):.1f}  "
              f"{dict(Counter(r['end'] for r in some))}  distinct {len({tuple(r['moves']) for r in some})}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--show", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--only", nargs="+", default=[])
    p.add_argument("--once", action="store_true", help="play what is due now, but no further block that follows from it")
    a = p.parse_args()
    folder = FOLDER.with_name("course-tournament-test") if a.test else FOLDER
    if not a.show:
        run(folder, "dev" if a.test else "final", set(a.only), a.once)
    show(folder)


if __name__ == "__main__":
    main()
