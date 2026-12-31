"""Play matches between players. Every opening is played twice, with sides exchanged and the swap rule off.

All rated games are kept in `matches/games.jsonl` and are never played twice: asking for a match that is partly
done only plays what is missing, so an interrupted match simply continues.

`run_matches` decides which games are needed and saves them. How they are played is up to `play`, which takes
the pairs and yields each one's two records in any order. `play_on_cpu` is the one for players with a `bot`.
"""
import dataclasses
import hashlib
import msvcrt
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import hexgame

from . import jsonl, openings

FORMAT = 1
MATCHES = Path(__file__).resolve().parents[1] / "matches"
PROCESSES = 8  # the real cores of this computer


@dataclasses.dataclass(frozen=True)
class Pair:
    """One opening to be played both ways round by `a` and `b`, in the order of their IDs."""

    a: object
    b: object
    size: int
    opening: dict

    def games(self):
        """(game ID, Red, Blue) of both games. The ID is also the seed, so a game can always be repeated."""
        name = f"{self.a.id}|{self.b.id}|{self.opening['id']}"
        return [(f"{name}|1", self.a, self.b), (f"{name}|2", self.b, self.a)]


def bot_seed(game_id, colour):
    """A 64-bit seed for one player in one game."""
    return int.from_bytes(hashlib.sha256(f"{game_id}|{colour}".encode()).digest()[:8], "little")


def game_record(game_id, red, blue, opening, game, seconds, work):
    """A finished game as it is saved. `seconds` and `work` are for (Red, Blue). `winner` is a player's ID."""
    # Player 0 of the engine placed the first stone of the opening, which is a red one.
    if game.winner is None:
        raise ValueError("the game is not finished")
    return {"format": FORMAT, "id": game_id, "size": game.size, "swap": False, "opening_id": opening["id"],
            "opening_stones": len(opening["moves"]), "red": red.id, "blue": blue.id,
            "winner": (red, blue)[game.winner].id, "won_by": ("red", "blue")[game.winner], "moves": game.history,
            "seconds": [round(s, 4) for s in seconds], "work": list(work)}


def play_game(game_id, red, blue, size, opening):
    game = openings.start(size, opening["moves"])
    bots = [player.bot(bot_seed(game_id, colour)) for player, colour in ((red, "red"), (blue, "blue"))]
    seconds, work = [0.0, 0.0], [0, 0]
    while game.winner is None:
        began, player = time.perf_counter(), game.to_act
        action, done = bots[player](game)
        seconds[player] += time.perf_counter() - began
        work[player] += done
        game.play(action)
    return game_record(game_id, red, blue, opening, game, seconds, work)


def play_pair(pair):
    return [play_game(*game, pair.size, pair.opening) for game in pair.games()]


def play_on_cpu(pairs, processes=PROCESSES):
    """Play pairs on several cores and yield each as soon as it is finished."""
    pool = ProcessPoolExecutor(processes)
    try:
        for done in as_completed([pool.submit(play_pair, pair) for pair in pairs]):
            yield done.result()
    finally:
        pool.shutdown(cancel_futures=True)  # when stopped, finish only the games already begun


def replay(record):
    """The finished `hexgame.Game` of a record. Raises if a move or the winner is wrong."""
    game = openings.start(record["size"], record["moves"])
    if game.winner is None or record["winner"] != (record["red"], record["blue"])[game.winner]:
        raise ValueError(f"replaying {record['id']} gives another result")
    return game


def rated_games(size=7, folder=MATCHES, which="dev"):
    """Every saved game on this board size played from the given opening set."""
    return [r for r in jsonl.read(folder / "games.jsonl") if r["size"] == size and r["set"] == which]


def run_matches(pairings, size=7, folder=MATCHES, which="dev", allow_final=False, play=play_on_cpu, progress=None):
    """Play every (player, player, number of openings) in `pairings`, as far as not done yet. Returns how many
    games were new. `progress(finished pairs, all pairs)` is called after each pair."""
    book = openings.load(size, which, allow_final)
    pairs = []
    for a, b, count in pairings:
        if a.id == b.id:
            raise ValueError("a player cannot be rated against itself")
        if count > len(book):
            raise ValueError(f"the {which} set has only {len(book)} openings")
        a, b = sorted((a, b), key=lambda p: p.id)  # so that it doesn't matter who was named first
        pairs += [Pair(a, b, size, opening) for opening in book[:count]]
    with _only_one(folder):
        _describe({p.id: p for pair in pairs for p in (pair.a, pair.b)}.values(), folder)
        done = {r["id"] for r in jsonl.read(folder / "games.jsonl")}
        # The dict drops pairs that were asked for twice.
        pairs = list({pair.games()[0][0]: pair for pair in pairs if any(g[0] not in done for g in pair.games())}.values())
        new, out = 0, jsonl.Writer(folder / "games.jsonl")
        try:
            for i, records in enumerate(play(pairs), 1):
                # A power cut can save half a pair. The other half is then played again, but only it is added.
                records = [{"set": which, "time": now(), **r} for r in records if r["id"] not in done]
                out.write_many(records)
                new += len(records)
                if progress:
                    progress(i, len(pairs))
        finally:
            out.close()
    return new


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _only_one(folder):
    """Two programs adding to the same file could play the same games. Windows frees the lock if we crash."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "lock", "wb") as f:
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError(f"another match is running in {folder}") from None
        yield


def _describe(players, folder):
    """Write down what each new ID means, and refuse one that used to mean something else."""
    known = {r["id"]: r for r in jsonl.read(folder / "players.jsonl")}
    out = jsonl.Writer(folder / "players.jsonl")
    try:
        for p in players:
            meaning = {"id": p.id, "type": type(p).__name__, **dataclasses.asdict(p)}
            if p.id not in known:
                out.write({**meaning, "time": now()})
            elif {k: v for k, v in known[p.id].items() if k != "time"} != meaning:
                raise ValueError(f"{p.id} was recorded with another definition: {known[p.id]}")
    finally:
        out.close()
