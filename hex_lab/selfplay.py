"""Self-play: many games at once, each move chosen by the tree search.

Two kinds of search, an idea from KataGo. A full one, with noise, is worth learning a policy from. A quick one only moves
the game along, so that more games finish and there are more results to learn from.

The games are in groups that take turns: the GPU evaluates one while the CPU walks the trees of the other.
"""
import time

import hexgame
import numpy as np

from .window import mover_won

STARTS = ("empty", "stone", "stones")


def random_start(rng, size, stone_share, stones_share, reserved):
    """(kind, moves, swap rule) of a new game:

    empty    the normal start, with the swap rule
    stone    one random stone, with the swap rule: so that the reply learns to judge every first move
    stones   2 to 4 random stones, red first, without the swap rule. Never a rating opening (`reserved`)
    """
    kind = rng.choice(3, p=[1 - stone_share - stones_share, stone_share, stones_share])
    if kind == 0:
        return 0, [], True
    if kind == 1:
        return 1, [int(rng.integers(size * size))], True
    while True:
        moves = rng.choice(size * size, rng.integers(2, 5), replace=False).tolist()
        game = replayed(size, moves, False)
        if game.winner is None and game.key not in reserved:
            return 2, moves, False


def replayed(size, moves, swap_rule):
    game = hexgame.Game(size, swap_rule)
    for move in moves:
        game.play(move)
    return game


def choose(rng, visits, turns, end, half):
    """An action for each row of `visits`. Early moves follow the visit shares, for variety; later ones lean towards the
    most visited. The temperature starts at 1 and gets half as far from `end` every `half` turns."""
    temperature = end + (1 - end) * 0.5 ** (np.asarray(turns) / half)
    # Drawing in proportion to visits ** (1 / t) is the same as taking the largest log(visits) / t plus Gumbel noise.
    with np.errstate(divide="ignore"):
        chances = np.log(visits) / temperature[:, None] + rng.gumbel(size=visits.shape)
    return chances.argmax(1)


class Group:
    """Games that are searched together. `begin` sends a batch to the GPU, `end` waits for it."""

    # What is known about each game in progress: enough to go on with it after a restart.
    SAVED = ("moves", "turns", "first", "kind", "began", "full", "visits", "value", "network_value")

    def __init__(self, config, evaluator, pool, name, seed, reserved=frozenset(), saved=None):
        """`name` is part of every game's ID. `saved`: `state()` of an earlier group. Its games go on, but a search in
        progress is done again."""
        self.c, self.evaluator, self.name, self.reserved = config, evaluator, name, reserved
        self.rng = np.random.default_rng(seed)
        games, size = config.games, config.size
        turns = size * size + 1  # the longest game: every cell and a swap
        self.moves, self.full = np.zeros((games, turns), np.uint8), np.zeros((games, turns), bool)
        self.visits = np.zeros((games, turns, size * size + 1), np.uint16)
        self.value, self.network_value = (np.zeros((games, turns), np.float32) for _ in range(2))
        self.turns, self.first, self.kind, self.began, self.number = (np.zeros(games, np.int64) for _ in range(5))
        self.searching_full = np.zeros(games, bool)
        self.steps = 0  # training steps so far, noted in every game
        self.evaluations = self.batches = self.started = 0
        self.finished = []  # records of games that ended since the caller last emptied this
        self.seconds = dict.fromkeys(["moves", "collect", "submit", "wait", "deliver"], 0.0)
        self.clear()
        if saved:
            for key in self.SAVED:
                getattr(self, key)[:] = saved[key]
            self.started = games
            self.number[:] = np.arange(games)
            begun = [replayed(size, self.moves[i, :self.turns[i]].tolist(), self.kind[i] != 2) for i in range(games)]
        else:
            begun = [self._new(i) for i in range(games)]
        self.search = hexgame.Search(begun, self._seeds(games), pool=pool, c_puct=config.c_puct,
                                     noise_alpha=config.noise_alpha, noise_weight=config.noise_weight)
        self._start(np.arange(games))

    def state(self):
        return {key: getattr(self, key).copy() for key in self.SAVED}

    def clear(self):
        """Forget the sums over searches; see `summary`."""
        self.searches = self.full_searches = 0
        self.sums = dict.fromkeys(["simulations", "depth", "finished", "kl", "visit_entropy", "policy_entropy", "agree",
                                   "change", "value_change"], 0.0)

    def _seeds(self, count):
        return self.rng.integers(2**63, size=count, dtype=np.uint64)

    def _new(self, i):
        self.kind[i], moves, swap_rule = random_start(self.rng, self.c.size, self.c.stone_share, self.c.stones_share, self.reserved)
        self.first[i] = self.turns[i] = len(moves)
        self.moves[i, :len(moves)] = moves
        self.full[i], self.began[i], self.number[i] = False, self.steps, self.started
        self.started += 1
        return replayed(self.c.size, moves, swap_rule)

    def _start(self, slots):
        full = self.rng.random(len(slots)) < self.c.full_share
        self.searching_full[slots] = full
        self.search.start(slots, np.where(full, self.c.full_simulations, self.c.quick_simulations), noise=full)

    def _advance(self):
        """Play a move in every game whose search is done, and start the next search."""
        slots = self.search.ready()
        if not len(slots):
            return
        found, turns, full = self.search.results(slots), self.turns[slots], self.searching_full[slots]
        self._note(found, full)
        self.full[slots, turns] = full
        self.visits[slots, turns] = np.minimum(found.visits, 65535)
        self.value[slots, turns], self.network_value[slots, turns] = found.value, found.network_value
        actions = choose(self.rng, found.visits, turns, self.c.temperature_end, self.c.temperature_half)
        over = slots[self.search.play(slots, actions)]
        self.moves[slots, turns] = actions
        self.turns[slots] += 1
        if len(over):
            self.finished += [self._record(i) for i in over]
            self.search.replace(over, [self._new(i) for i in over], self._seeds(len(over)))
        self._start(slots)

    def _note(self, found, full):
        self.searches += len(full)
        self.sums["simulations"] += found.simulations.sum()
        self.sums["depth"] += (found.simulations * found.depth).sum()
        self.sums["finished"] += found.finished.sum()
        if not full.any():
            return
        self.full_searches += int(full.sum())
        visits, prior = found.visits[full], found.priors[full]
        share = visits / visits.sum(1, keepdims=True)
        log_share, log_prior = (np.log(np.maximum(x, 1e-9)) for x in (share, prior))
        self.sums["kl"] += (share * (log_share - log_prior)).sum()
        self.sums["visit_entropy"] -= (share * log_share).sum()
        self.sums["policy_entropy"] -= (prior * log_prior).sum()
        self.sums["agree"] += (visits.argmax(1) == prior.argmax(1)).sum()
        self.sums["change"] += np.abs(share - prior).sum() / 2
        self.sums["value_change"] += np.abs(found.value - found.network_value)[full].sum()

    def _record(self, i):
        """A finished game as it is saved. `full`: the turns with a full search, and `visits` their counts for every
        action. `value`: what each search said, in hundredths, for the player to move. Turns before `first` were random."""
        n, first = int(self.turns[i]), int(self.first[i])
        full = np.flatnonzero(self.full[i, :n])
        return {"id": f"{self.name}-{self.number[i]}", "size": self.c.size, "start": STARTS[self.kind[i]], "first": first,
                "swap_rule": bool(self.kind[i] != 2), "moves": self.moves[i, :n].tolist(), "winner": (n - 1) % 2,
                "full": full.tolist(), "visits": self.visits[i, full].tolist(),
                "value": np.rint(100 * self.value[i, first:n]).astype(int).tolist(),
                "network_value": np.rint(100 * self.network_value[i, first:n]).astype(int).tolist(),
                "steps": [int(self.began[i]), self.steps]}

    def begin(self):
        """Go on until there is something to evaluate, and send it off."""
        while True:
            t0 = time.perf_counter()
            self._advance()
            t1 = time.perf_counter()
            n = self.search.collect(self.evaluator.planes)  # 0 if all games that go on have just become ready
            t2 = time.perf_counter()
            self.seconds["moves"] += t1 - t0
            self.seconds["collect"] += t2 - t1
            if n:
                break
        self.evaluator.submit(n)
        self.seconds["submit"] += time.perf_counter() - t2
        self.evaluations += n
        self.batches += 1

    def end(self):
        t0 = time.perf_counter()
        results = self.evaluator.wait()
        t1 = time.perf_counter()
        self.search.deliver(*results)
        self.seconds["wait"] += t1 - t0
        self.seconds["deliver"] += time.perf_counter() - t1


def calibration(expected, won, bins=10):
    """Mean gap between the expected and the real share of wins, over equal bins of the expected one."""
    at = np.minimum((expected * bins).astype(int), bins - 1)
    count = np.bincount(at, minlength=bins)
    gaps = np.abs(np.bincount(at, expected, bins) - np.bincount(at, won, bins))
    return float(gaps.sum() / count.sum())


def summary(groups, records):
    """Metrics of the searches in `groups` since `clear`, and of the finished games in `records`."""
    out, total = {}, lambda key: float(sum(g.sums[key] for g in groups))
    if n := sum(g.searches for g in groups):
        out |= {"search/simulations": total("simulations") / n, "search/depth": total("depth") / total("simulations"),
                "search/finished_share": total("finished") / total("simulations")}
    if n := sum(g.full_searches for g in groups):
        names = {"kl": "policy_kl", "visit_entropy": "visit_entropy", "policy_entropy": "policy_entropy",
                 "agree": "top_move_agreement", "change": "policy_change", "value_change": "value_change"}
        out |= {f"search/{name}": total(key) / n for key, name in names.items()}
    if not records:
        return out
    out["selfplay/game_length"] = np.mean([len(r["moves"]) for r in records])
    for start in STARTS:
        some = [r for r in records if r["start"] == start]
        if some:
            out[f"selfplay/first_player_wins_{start}"] = np.mean([r["winner"] == 0 for r in some])
            out[f"selfplay/red_wins_{start}"] = np.mean([red_won(r) for r in some])
    for start in STARTS[:2]:
        if replies := [swapped(r) for r in records if r["start"] == start]:
            out[f"selfplay/swap_share_{start}"] = np.mean(replies)
    won = np.concatenate([mover_won(len(r["moves"]))[r["first"]:] for r in records])
    for key, name in (("value", "search"), ("network_value", "network")):
        expected = (1 + np.concatenate([r[key] for r in records]) / 100) / 2
        out[f"value/{name}_error"] = np.square(expected - won).mean()
        out[f"value/{name}_calibration"] = calibration(expected, won)
    return out


def swapped(record):
    """Was the second action a swap?"""
    return record["moves"][1] == record["size"] ** 2


def red_won(record):
    """Did the red stones win? Player 0 has red, unless they were swapped."""
    return (record["winner"] == 0) != swapped(record)
