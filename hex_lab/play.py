"""Play against the saved networks in the browser, or watch two players meet:

    python -m hex_lab.play            then open http://localhost:5000

Either side can be you, any kept checkpoint of any run, a network of the old project, Group8, alpha-beta or random.
Networks search as in the ratings, without noise. Two players can also play 100 games at once for a score, without a board:
50 random balanced openings, each from both sides, where networks always play their best move. Games played here are not saved and never reach ratings or training.
A run's `latest.pt` is not offered: reading it while training saves could make that save fail.
"""
import argparse
import dataclasses
import logging
import queue
import random
import re
import threading
import traceback
from pathlib import Path

import hexgame
import numpy as np
from flask import Flask, jsonify, request

from . import jsonl, match, network, old_network, openings, rate
from .players import ALPHA_BETA, GROUP8, Random
from .recorder import RUNS
from .search import Player

SIZE = 7  # what the networks were trained on, and the only size with openings
SIMULATIONS = (1, 100_000)
OPENINGS = 50  # in a match, each played from both sides


def network_bot(net, game, simulations, temperature):
    """A function from the game to (action, the bot's own estimate of its chance to win)."""
    player = Player([game], network.Evaluator(net, size=SIZE), simulations, pool=hexgame.Pool(1))

    def move(game):
        best, found = player.move([game])
        action, visits = int(best[0]), found.visits[0].astype(float)
        if temperature > 0:
            weights = (visits / visits.max()) ** (1 / temperature)
            action = int(np.random.default_rng().choice(len(weights), p=weights / weights.sum()))
        return action, (float(found.value[0]) + 1) / 2

    return move


def simple_bot(player):
    bot = player.bot(random.getrandbits(64))
    return lambda game: (bot(game)[0], None)


def _checkpoints(folder):
    """(steps, file, Elo or None) of every network in a run's folder, the newest first."""
    steps = {r["file"]: r["steps"] for r in jsonl.read(folder / "checkpoints.jsonl")}
    elo = {r["file"]: r["values"].get("strength/elo") for r in jsonl.read(folder / "ratings.jsonl") if r["simulations"] == 200}
    out = []
    for file in (folder / "checkpoints").glob("*.pt"):
        named = re.match(r"step-(\d+)", file.name)
        count = steps.get(file.name, int(named[1]) if named else None)
        if count is not None:
            out.append((count, file, elo.get(file.name)))
    return sorted(out, key=lambda c: c[0], reverse=True)


def list_players(runs=RUNS, matches=match.MATCHES):
    """{key: about}, in the order of the menus. `make(game, simulations, temperature)` gives a bot; a human has None.
    `rated(simulations)` gives the player for a match, and `load()` a network."""
    out = {"human": {"group": "", "label": "Human", "network": False, "make": None}}

    def add(key, group, label, player):
        out[key] = {"group": group, "label": label, "network": False, "make": lambda *_: simple_bot(player), "rated": lambda _: player}

    def add_network(key, group, label, load, rated):
        out[key] = {"group": group, "label": label, "network": True, "load": load, "rated": rated,
                    "make": lambda game, simulations, temperature: network_bot(load(), game, simulations, temperature)}

    # Networks set aside for one match are in matches/<match>/<run>/checkpoints.
    for root, pattern in ((runs, "*/checkpoints"), (matches, "*/*/checkpoints")):
        for folder in sorted(p.parent for p in root.glob(pattern)):
            name = folder.relative_to(root).as_posix()
            for steps, file, elo in _checkpoints(folder):
                add_network(f"{root.name}/{name}/{file.name}", name, f"{name}: {steps:,} steps" + (f" (Elo {elo:.0f})" if elo else ""),
                            lambda file=file: network.load(file)[0],
                            lambda sims, file=file, name=name: dataclasses.replace(rate.Checkpoint.at(file, sims), run=name))
    for player in GROUP8:
        add(player.id, "Group8", f"Group8: {player.playouts:,} playouts", player)
    for player in ALPHA_BETA:
        add(player.id, "Alpha-beta", f"Alpha-beta: depth {player.depth}", player)
    add("random", "Random", "Random moves", Random())
    for epoch in reversed(old_network.EPOCHS):
        if old_network.old_checkpoint(epoch).exists():
            add_network(f"old-{epoch}", "Old project", f"Old project: epoch {epoch}",
                        lambda epoch=epoch: old_network.load_old(epoch), lambda sims, epoch=epoch: rate.Old.at(epoch, sims))
    return out


class Table:
    """One game, played in a thread of its own."""

    def __init__(self, number, game, players, simulations, temperature):
        self.number, self.game, self.players = number, game, players
        self.simulations, self.temperature = simulations, temperature
        self.opening = len(game.history)
        self.chances = [None] * self.opening  # for each action, the chance to win that its player saw
        self.waiting = self.stopped = False  # waiting: for a human
        self.error, self.lock, self.clicks = None, threading.Lock(), queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            bots = [p["make"] and p["make"](self.game.copy(), n, self.temperature) for p, n in zip(self.players, self.simulations)]
            while self.game.winner is None and not self.stopped:
                bot = bots[self.game.to_act]
                if bot:
                    action, chance = bot(self.game.copy())
                else:
                    with self.lock:
                        self.waiting = True
                    action, chance = self.clicks.get(), None
                if self.stopped:
                    return
                with self.lock:
                    self.game.play(action)
                    self.chances.append(chance)
        except Exception as e:
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"

    def click(self, action):
        """A human's move. False if it isn't their turn or the move is illegal."""
        with self.lock:
            if not self.waiting or action not in self.game.actions():
                return False
            self.waiting = False
            self.clicks.put(action)
            return True

    def stop(self):
        """A bot that is thinking finishes its move first, but it is no longer played."""
        self.stopped = True
        self.clicks.put(None)

    def state(self):
        with self.lock:
            return {"number": self.number, "size": self.game.size, "moves": self.game.history, "opening": self.opening,
                    "chances": self.chances[:], "to_act": self.game.to_act, "winner": self.game.winner, "waiting": self.waiting,
                    "swap_legal": self.game.swap_legal, "names": [p["label"] for p in self.players],
                    "humans": [p["make"] is None for p in self.players], "error": self.error}


class Match:
    """Many games at once between two players, in a thread of its own. Only the score is kept."""

    def __init__(self, number, players, simulations):
        self.number, self.names = number, [p["label"] for p in players]
        self.simulations = [n if p["network"] else None for p, n in zip(players, simulations)]
        self.sides = [p["rated"](n) for p, n in zip(players, simulations)]
        if self.sides[0].id == self.sides[1].id:
            raise ValueError("A match needs two different players, or different simulations.")
        self.wins, self.finished, self.stopped, self.error = [0, 0], False, False, None
        threading.Thread(target=self._run, args=(players,), daemon=True).start()

    def _run(self, players):
        try:
            networks = {side.id: network.Evaluator(p["load"](), size=SIZE) for side, p in zip(self.sides, players) if p["network"]}
            pairs = [match.Pair(*self.sides, SIZE, opening) for opening in random.sample(openings.load(SIZE), OPENINGS)]
            for records in rate.play_with_networks(pairs, networks, lambda: self.stopped):
                won = sum(r["winner"] == self.sides[0].id for r in records)
                self.wins = [self.wins[0] + won, self.wins[1] + len(records) - won]
        except Exception as e:
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"
        self.finished = True

    def stop(self):
        self.stopped = True

    def state(self):
        return {"number": self.number, "names": self.names, "simulations": self.simulations, "wins": self.wins,
                "games": 2 * OPENINGS, "finished": self.finished, "stopped": self.stopped, "error": self.error}


def create_app(runs=RUNS, matches=match.MATCHES):
    app = Flask(__name__, static_folder="web", static_url_path="/web")
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    table, contest, starting = None, None, threading.Lock()

    def chosen(data):
        """(players, simulations) of a request. Raises if they make no sense."""
        known, (low, high) = list_players(runs, matches), SIMULATIONS
        try:
            players, simulations = [known[key] for key in data["players"]], [int(n) for n in data["simulations"]]
            if len(players) == len(simulations) == 2 and all(low <= n <= high for n in simulations):
                return players, simulations
        except (KeyError, TypeError, ValueError):
            pass
        raise ValueError(f"Needs two known players and {low} to {high:,} simulations.")

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/players")
    def players():
        return jsonify([{"key": key, **{k: p[k] for k in ("group", "label", "network")}} for key, p in list_players(runs, matches).items()])

    @app.post("/start")
    def start():
        nonlocal table
        data = request.get_json()
        try:
            players, simulations = chosen(data)
            temperature = float(data["temperature"])
            if not 0 <= temperature <= 1:
                raise ValueError("The temperature goes from 0 to 1.")
        except (KeyError, TypeError, ValueError) as e:
            return jsonify(error=str(e)), 400
        if data.get("start") == "opening":
            game = openings.start(SIZE, random.choice(openings.load(SIZE))["moves"])
        else:
            game = hexgame.Game(SIZE, bool(data.get("swap", True)))
        with starting:
            if table:
                table.stop()
            table = Table(table.number + 1 if table else 1, game, players, simulations, temperature)
            return jsonify(table.state())

    @app.get("/state")
    def state():
        return jsonify(table.state() if table else None)

    @app.post("/match")
    def start_match():
        nonlocal contest
        try:
            players, simulations = chosen(request.get_json())
            if any(p["make"] is None for p in players):
                raise ValueError("A match is only for two computer players.")
            with starting:
                new = Match(contest.number + 1 if contest else 1, players, simulations)
                if contest:
                    contest.stop()
                contest = new
                return jsonify(contest.state())
        except ValueError as e:
            return jsonify(error=str(e)), 400

    @app.get("/match")
    def match_state():
        return jsonify(contest.state() if contest else None)

    @app.post("/match/stop")
    def stop_match():
        if contest:
            contest.stop()
        return jsonify(status="ok")

    @app.post("/move")
    def move():
        data, now = request.get_json(), table
        if not now or data.get("number") != now.number or not now.click(data.get("action")):
            return jsonify(error="That move is not possible now."), 400
        return jsonify(status="ok")

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--runs", type=Path, default=RUNS)
    a = p.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Open http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    create_app(a.runs).run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
