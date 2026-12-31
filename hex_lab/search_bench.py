"""How fast is self-play?

    python -m hex_lab.search_bench              # the search alone by number of threads, then with a network on the GPU
    python -m hex_lab.search_bench --only gpu --threads 8 --seconds 20

Search alone: a pretend network answers at once with random numbers. With the GPU: an untrained network of the
planned size, with one group of games, or with two that take turns (the GPU evaluates one while the CPU walks the
other). Budgets, noise and temperature are those planned for training, but nothing is recorded or learned.
Speeds depend on what else the computer is doing, so note that with them.
"""
import argparse
import time

import hexgame
import numpy as np
import torch

from hex_lab.network import Evaluator, Network, inference_speed, parameters

FULL, QUICK, FULL_SHARE = 300, 40, 0.25


def some_game(size, rng):
    """A game at any stage, so that from the start some are about to end."""
    while True:
        game = hexgame.Game(size)
        for _ in range(rng.integers(size * size // 2)):
            if game.winner is None:
                game.play(rng.choice(game.actions()))
        if game.winner is None:
            return game


class Pretend:
    """Answers at once, with different random numbers each time. The more the policy numbers `spread`, the fewer
    moves look good, and the deeper the trees get. A trained network is somewhere above an untrained one."""

    def __init__(self, rows, size, spread, seed=0):
        rng = np.random.default_rng(seed)
        self.rows, self.turn = rows, 0
        self.policy = rng.normal(0, spread, (rows + 997, size * size + 1)).astype(np.float32)
        self.values = np.tanh(rng.normal(0, 0.5, rows + 997)).astype(np.float32)
        self.planes = np.empty((rows, hexgame.INPUT_PLANES, size, size), np.float32)

    def submit(self, n):
        self.n, self.turn = n, (self.turn + 101) % 997

    def wait(self):
        part = slice(self.turn, self.turn + self.n)
        return self.policy[part], self.values[part]


class Group:
    """Self-play of `games` games."""

    def __init__(self, games, size, seed, network, pool):
        self.size, self.network, self.seed = size, network, seed
        self.rng = np.random.default_rng(seed)
        self.search = hexgame.Search([some_game(size, self.rng) for _ in range(games)], range(seed, seed + games), pool=pool)
        self.rows = 0
        self.reset()
        self.start(self.search.ready())

    def reset(self):
        self.evaluations = self.batches = self.moves = self.games = 0
        self.simulations = self.depth = 0.0
        self.seconds = dict.fromkeys(["collect", "deliver", "moves", "submit", "wait"], 0.0)

    def start(self, slots):
        full = self.rng.random(len(slots)) < FULL_SHARE
        self.search.start(slots, np.where(full, FULL, QUICK), noise=full)

    def advance(self):
        slots = self.search.ready()
        if not len(slots):
            return
        found = self.search.results(slots)
        self.simulations += found.simulations.sum()
        self.depth += (found.simulations * found.depth).sum()
        # Drawing in proportion to visits ** (1 / t) is the same as taking the largest log(visits) / t plus Gumbel noise.
        with np.errstate(divide="ignore"):
            chances = np.log(found.visits) / 0.5 + self.rng.gumbel(size=found.visits.shape)
        over = slots[self.search.play(slots, chances.argmax(1))]
        if len(over):
            self.seed += 1_000_003
            self.search.replace(over, [hexgame.Game(self.size)] * len(over), range(self.seed, self.seed + len(over)))
        self.moves += len(slots)
        self.games += len(over)
        self.start(slots)

    def begin(self):
        """Walk until there is something to evaluate, and send it off."""
        while True:
            t0 = time.perf_counter()
            self.advance()
            t1 = time.perf_counter()
            n = self.search.collect(self.network.planes)
            t2 = time.perf_counter()
            self.seconds["moves"] += t1 - t0
            self.seconds["collect"] += t2 - t1
            if n:
                break
        self.network.submit(n)
        self.seconds["submit"] += time.perf_counter() - t2
        self.evaluations += n
        self.batches += 1

    def end(self):
        t0 = time.perf_counter()
        results = self.network.wait()
        t1 = time.perf_counter()
        self.search.deliver(*results)
        self.seconds["wait"] += t1 - t0
        self.seconds["deliver"] += time.perf_counter() - t1


def run(groups, seconds, clock=None):
    """Self-play with these groups taking turns. Returns speeds, measured after a warm-up."""
    for g in groups:
        g.begin()
    began, warm = time.perf_counter(), False
    while True:
        for g in groups:
            g.end()
            g.begin()
        now = time.perf_counter()
        if not warm and now - began > max(2, seconds / 3):  # by now the games are at different stages
            began, warm = now, True
            [g.reset() for g in groups]
            if clock is not None:
                clock.clear()
        elif warm and now - began > seconds:
            break
    took, total = now - began, lambda name: sum(getattr(g, name) for g in groups)
    batches = total("batches")
    out = {"positions/s": total("evaluations") / took, "simulations/s": total("simulations") / took, "moves/s": total("moves") / took,
           "games/s": total("games") / took, "batch": total("evaluations") / batches, "depth": total("depth") / total("simulations"),
           "MB in trees": sum(g.search.memory for g in groups) / 2**20}
    out |= {f"ms {k}": 1000 * sum(g.seconds[k] for g in groups) / batches for k in groups[0].seconds}
    if clock is not None:
        torch.cuda.synchronize()
        out["GPU waits %"] = 100 * (1 - sum(a.elapsed_time(b) for a, b in clock) / 1000 / took)
    return out


def show(name, r):
    print(f"{name}: " + ", ".join(f"{k} {v:,.0f}" if v >= 100 else f"{k} {v:.2f}" for k, v in r.items()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["search", "gpu"])
    p.add_argument("--size", type=int, default=7)
    p.add_argument("--games", type=int, default=1024, help="in each group")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8], help="the GPU part uses the last number")
    p.add_argument("--groups", type=int, nargs="+", default=[1, 2])
    p.add_argument("--spread", type=float, nargs="+", default=[2], help="how sharp the pretend network's policy is")
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--compile", action="store_true", help="try torch.compile")
    a = p.parse_args()
    if a.only != "gpu":
        for spread in a.spread:
            for threads in a.threads:
                group = Group(a.games, a.size, 0, Pretend(a.games, a.size, spread), hexgame.Pool(threads))
                show(f"search alone, spread {spread:g}, {threads} threads", run([group], a.seconds))
    if a.only != "search" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        net, dtype, pool = Network(), getattr(torch, a.dtype), hexgame.Pool(a.threads[-1])
        if a.compile:
            net.compile()
        print(f"network: {parameters(net):,} parameters, {a.dtype}")
        # The most the GPU can do, with the next batch always waiting.
        print(f"GPU alone, {a.games} at once: {inference_speed(net, a.games, a.size, a.seconds, dtype):,.0f} positions/s", flush=True)
        for count in a.groups:
            clock = []
            groups = [Group(a.games, a.size, k * 500_000_000, Evaluator(net, a.games, a.size, "cuda", dtype, clock), pool) for k in range(count)]
            show(f"with GPU, {count} group{'s' * (count > 1)}, {a.threads[-1]} threads", run(groups, a.seconds, clock))


if __name__ == "__main__":
    main()
