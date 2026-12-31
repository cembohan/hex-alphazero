"""Search positions with a network, for evaluation: without noise, and always the same for the same positions.

`evaluate(planes)` is the network: it takes float32 planes (n, INPUT_PLANES, size, size) and returns the policy
(n, size * size + 1) before softmax and the values (n,), the mover's chance to win mapped to -1..1, both float32.
"""
import hexgame
import numpy as np


def buffer(search, size):
    """Memory for `search.collect`."""
    return np.empty((search.max_batch, hexgame.INPUT_PLANES, size, size), np.float32)


def finish(search, evaluate, planes):
    """Run all simulations that were started."""
    while n := search.collect(planes):
        search.deliver(*evaluate(planes[:n]))


class Player:
    """One side of many games: a network with trees of its own.

    Both sides of a match need a `Player` each. A tree shared by two networks mixes their opinions, and then
    a player's moves depend on who the opponent is.
    """

    def __init__(self, games, evaluate, simulations, **settings):
        """`games`: any positions of one size. `settings` go to `hexgame.Search`, for example pool or leaves."""
        self.evaluate, self.simulations = evaluate, simulations
        self.search = hexgame.Search(games, [0] * len(games), **settings)  # seeds only matter for noise
        self.planes = buffer(self.search, games[0].size)

    def move(self, games, slots=None):
        """Search these games as they are now, `slots` saying which of the original ones they are.
        Returns (the most visited action of each, `hexgame.Results`). The actions are not played here:
        the next call sees them in the games."""
        slots = np.arange(len(games)) if slots is None else slots
        self.search.follow(slots, games)
        self.search.start(slots, self.simulations, noise=False)
        finish(self.search, self.evaluate, self.planes)
        found = self.search.results(slots)
        return found.visits.argmax(1), found


def search_positions(games, evaluate, simulations, **settings):
    """Search unrelated positions of one size once. Returns the same as `Player.move`."""
    return Player(games, evaluate, simulations, **settings).move(games)
