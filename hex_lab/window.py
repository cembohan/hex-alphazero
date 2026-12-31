"""The replay window: the recent self-play positions that the network learns from.

A row is one decision of a finished game. After a full search it teaches the policy (the visit shares) and the value
(did the player to move win?). After a quick search it only teaches the value: its policy weight is 0.

How far back the window reaches is counted in full searches only. "The newest 250,000" means: from the 250,000th newest
full search on, with all quick searches made since then. With a quarter of the searches full, that is about 1 million
rows. Training picks rows evenly, whatever their kind, so a batch of 512 has about 128 that teach the policy.

Nothing here is saved. After a restart the window is filled again from the game file.
"""
import hexgame
import numpy as np
import torch

ROWS_PER_FULL = 5  # room for this many rows per full search; with more quick ones, it just holds a bit less


def mover_won(count):
    """For each of the `count` actions of a finished game: did the player who chose it win? Whoever made the last move
    has won, and every action passes the turn, swap too. So it follows from counting, and colours never matter."""
    return (count - 1 - np.arange(count)) % 2 == 0


class Window:
    def __init__(self, size, capacity):
        """`capacity`: full searches."""
        rows, actions = capacity * ROWS_PER_FULL, size * size + 1
        self.size, self.capacity, self.max_rows = size, capacity, rows
        # Rows and full searches are numbered from the start of the run. Number i lies at i % (length of the array).
        self.rows = self.full = self.games = 0
        self._stones = np.zeros((rows, 2, 1 if size <= 8 else 2), np.uint64)
        self._blue, self._swap, self._won = (np.zeros(rows, bool) for _ in range(3))
        self._game = np.zeros(rows, np.uint32)
        self._search = np.full(rows, -1, np.int64)  # the number of the row's full search, -1 for a quick one
        self._visits = np.zeros((capacity, actions), np.uint16)
        self._row = np.zeros(capacity, np.int64)  # the row of each full search

    @property
    def memory(self):
        """Bytes, when full."""
        return sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))

    def add(self, record):
        """Add the decisions of a finished game (see `selfplay.py`). Returns how many. Random stones at the start were
        nobody's decision, so they give no rows."""
        moves, first = record["moves"], record["first"]
        stones, blue, swap = hexgame.replay(self.size, record["swap_rule"], moves)
        n, k = len(moves) - first, len(record["full"])
        if n > self.max_rows or k > self.capacity:
            raise ValueError("the window is smaller than one game")
        self.games += 1
        rows = np.arange(self.rows, self.rows + n)
        at = rows % self.max_rows
        self._stones[at], self._blue[at], self._swap[at] = stones[first:], blue[first:], swap[first:]
        self._won[at], self._game[at], self._search[at] = mover_won(len(moves))[first:], self.games, -1
        if k:
            searches, where = np.arange(self.full, self.full + k), rows[np.asarray(record["full"]) - first]
            self._search[where % self.max_rows] = searches
            self._visits[searches % self.capacity], self._row[searches % self.capacity] = record["visits"], where
        self.rows += n
        self.full += k
        return n

    def oldest(self, limit):
        """The first row in use when the newest `limit` full searches count."""
        kept = max(0, self.rows - self.max_rows)
        reach = min(limit, self.capacity)
        return kept if self.full <= reach else max(kept, int(self._row[(self.full - reach) % self.capacity]))

    def mean_age(self, limit):
        """Mean number of games finished since the rows in use were added."""
        rows = np.arange(self.oldest(limit), self.rows, max(1, self.rows // 10_000))  # a sample is enough
        return float(self.games - self._game[rows % self.max_rows].mean()) if len(rows) else 0.0

    def sample(self, rng, n, limit):
        """`n` random rows of those in use, for `tensors`."""
        return self.take(rng.integers(self.oldest(limit), self.rows, n))

    def take(self, rows):
        at = np.asarray(rows) % self.max_rows
        search = self._search[at]
        full = search >= 0
        visits = np.zeros((len(at), self._visits.shape[1]), np.uint16)
        visits[full] = self._visits[search[full] % self.capacity]
        return {"stones": self._stones[at], "blue": self._blue[at], "swap": self._swap[at], "visits": visits,
                "full": full, "won": self._won[at]}


def tensors(batch, device, turned=None):
    """(planes, policy target, won, policy weight) on `device`. `turned`, a bool per row: turn it by 180 degrees, which
    is the same game. The legal actions follow from the planes, see `network.legal_actions`."""
    n, actions = batch["visits"].shape
    size, cuda = int((actions - 1) ** 0.5), torch.device(device).type == "cuda"
    planes = torch.empty((n, hexgame.INPUT_PLANES, size, size), pin_memory=cuda)  # pinned: copied without waiting
    target = torch.empty((n, actions), pin_memory=cuda)
    turned = np.zeros(n, bool) if turned is None else turned
    hexgame.fill_batch(batch["stones"], batch["blue"], batch["swap"], batch["visits"], turned, planes.numpy(), target.numpy())
    won, weight = (torch.from_numpy(batch[k].astype(np.float32)) for k in ("won", "full"))
    return tuple(x.to(device, non_blocking=True) for x in (planes, target, won, weight))
