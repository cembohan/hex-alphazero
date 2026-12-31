"""Players for matches. A player's `id` fully describes how it plays, and is what gets recorded.

`bot(seed)` makes the player for one game: a function from the game to (action, work done). All randomness
comes from the seed. A player that needs the GPU, such as a network, will have an `id` like these but no
`bot`; `match.run_matches` then gets a `play` function that moves many games at once.
"""
import dataclasses
import random

import hexgame


@dataclasses.dataclass(frozen=True)
class Random:
    """Picks uniformly among the legal actions."""

    @property
    def id(self):
        return "random"

    def bot(self, seed):
        rng = random.Random(seed)
        return lambda game: (rng.choice(game.actions()), 0)


@dataclasses.dataclass(frozen=True)
class AlphaBeta:
    """Looks `depth` actions ahead and has no randomness. Its work is the number of positions looked at."""

    depth: int

    @property
    def id(self):
        return f"ab-d{self.depth}"

    def bot(self, seed):
        engine = hexgame.AlphaBeta(self.depth)

        def move(game):
            action, _, positions = engine.search(game)
            return action, positions

        return move


@dataclasses.dataclass(frozen=True)
class G8:
    """The student agent Group8. Its work is the number of playouts, 0 where a fixed rule decided."""

    playouts: int  # per move

    @property
    def id(self):
        return f"g8-{self.playouts}"

    def bot(self, seed):
        engine = hexgame.G8(self.playouts, seed)

        def move(game):
            action, _, visits = engine.search(game)
            return action, sum(visits)

        return move


# The fixed opponents every model is measured against. FROZEN: a change, here or in Rust, would make every earlier
# rating meaningless. A test checks that they still play the same moves.
ALPHA_BETA = [AlphaBeta(d) for d in (1, 2, 4, 6, 8)]
GROUP8 = [G8(p) for p in (100, 1_000, 10_000, 100_000)]
LADDER = [Random(), *ALPHA_BETA, *GROUP8]
