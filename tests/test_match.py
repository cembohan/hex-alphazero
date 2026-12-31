import dataclasses
import hashlib
import itertools

import pytest

from hex_lab import jsonl, match, openings
from hex_lab.ladder import LINKS, pairings
from hex_lab.players import ALPHA_BETA, G8, GROUP8, LADDER, AlphaBeta, Random

OPENINGS = [{"id": f"t{i}", "moves": m} for i, m in enumerate(itertools.islice(openings.candidates(7), 1000, 1012))]


@dataclasses.dataclass(frozen=True)
class Cell45:
    """Takes cell 45 if it is free, and otherwise the first free cell."""

    id: str

    def bot(self, seed):
        return lambda game: (45 if 45 in game.actions() else game.actions()[0], 1)


def without_times(records):
    return [{k: v for k, v in r.items() if k not in ("seconds", "time")} for r in records]


def test_the_right_player_gets_the_win():
    """Red has column 3 and Blue the bottom row, both without cell 45, so whoever is to move wins at once."""
    red, blue = [3, 10, 17, 24, 31, 38, 0], [42, 43, 44, 46, 47, 48]
    a, b = Cell45("a"), Cell45("b")
    even = [m for pair in zip(red, blue) for m in pair]
    odd = even + red[-1:]
    first, second = match.play_pair(match.Pair(a, b, 7, {"id": "red to move", "moves": even}))
    assert (first["red"], first["blue"], first["winner"], first["won_by"]) == ("a", "b", "a", "red")
    assert (second["red"], second["blue"], second["winner"], second["won_by"]) == ("b", "a", "b", "red")
    first, second = match.play_pair(match.Pair(a, b, 7, {"id": "blue to move", "moves": odd}))
    assert first["moves"] == odd + [45] and first["won_by"] == second["won_by"] == "blue"
    assert (first["blue"], first["winner"]) == ("b", "b") and (second["blue"], second["winner"]) == ("a", "a")


def test_the_stronger_player_wins_with_either_colour_and_either_first_move():
    records = [r for o in OPENINGS for r in match.play_pair(match.Pair(AlphaBeta(2), Random(), 7, o))]
    assert {len(o["moves"]) % 2 for o in OPENINGS} == {0, 1}
    assert {(r["red"], r["winner"]) for r in records} == {("ab-d2", "ab-d2"), ("random", "ab-d2")}
    for r in records:
        assert match.replay(r).red_to_move == (r["won_by"] == "blue")  # the loser would be next


def test_games_repeat_exactly_in_any_process():
    pairs = [match.Pair(a, b, 7, o) for o in OPENINGS[:6] for a, b in ((G8(100), Random()), (AlphaBeta(1), G8(100)))]
    one = {r["id"]: r for p in pairs for r in without_times(match.play_pair(p))}
    many = {r["id"]: r for records in match.play_on_cpu(pairs, 3) for r in without_times(records)}
    assert one == many and len(one) == 24
    assert len({tuple(r["moves"]) for r in one.values()}) == 24


def test_seeds_differ_by_player_side_and_opening():
    a, b, c = G8(100), Random(), G8(1000)
    names = [g[0] for x, y in ((a, b), (b, c)) for o in OPENINGS for g in match.Pair(x, y, 7, o).games()]
    seeds = {match.bot_seed(n, colour) for n in names for colour in ("red", "blue")}
    assert len(seeds) == 2 * len(names) == 2 * 4 * len(OPENINGS)


def test_matches_continue_and_are_never_replayed(tmp_path):
    a, b = AlphaBeta(1), Random()
    assert match.run_matches([(a, b, 5)], folder=tmp_path) == 10
    assert match.run_matches([(b, a, 8), (a, b, 8)], folder=tmp_path) == 6  # only the missing openings, once
    asked = []
    assert match.run_matches([(a, b, 8)], folder=tmp_path, play=lambda pairs: asked.append(pairs) or []) == 0
    assert asked == [[]]  # not even played again and thrown away
    games = match.rated_games(folder=tmp_path)
    assert len({r["id"] for r in games}) == len({(r["red"], r["opening_id"]) for r in games}) == len(games) == 16
    assert [r["id"] for r in jsonl.read(tmp_path / "players.jsonl")] == [a.id, b.id]
    assert match.rated_games(size=9, folder=tmp_path) == match.rated_games(folder=tmp_path, which="final") == []


def test_a_stopped_match_continues_where_it_was(tmp_path):
    a, b, file = AlphaBeta(1), G8(100), tmp_path / "games.jsonl"
    assert match.run_matches([(a, b, 6)], folder=tmp_path) == 12
    whole = without_times(jsonl.read(file))

    def crash(pairs):
        yield match.play_pair(pairs[0])
        raise KeyboardInterrupt

    file.unlink()
    with pytest.raises(KeyboardInterrupt):
        match.run_matches([(a, b, 6)], folder=tmp_path, play=crash)
    # A power cut in the middle of writing: one game of a pair is whole, the other is cut off.
    pair = match.play_pair(match.Pair(a, b, 7, openings.load(7)[3]))
    with open(file, "a", newline="\n") as f:
        f.write(jsonl.dumps({"set": "dev", **pair[0]}) + "\n" + jsonl.dumps(pair[1])[:80])
    assert match.run_matches([(a, b, 6)], folder=tmp_path) == 9
    assert sorted(without_times(jsonl.read(file)), key=lambda r: r["id"]) == sorted(whole, key=lambda r: r["id"])


def test_only_one_program_at_a_time(tmp_path):
    def nested(pairs):
        with pytest.raises(RuntimeError, match="another match"):
            match.run_matches([(AlphaBeta(1), Random(), 1)], folder=tmp_path)
        yield from match.play_on_cpu(pairs, 1)

    assert match.run_matches([(AlphaBeta(1), Random(), 1)], folder=tmp_path, play=nested) == 2


def test_what_is_refused(tmp_path):
    a, b = AlphaBeta(1), Random()
    with pytest.raises(PermissionError):
        match.run_matches([(a, b, 1)], folder=tmp_path, which="final")
    with pytest.raises(ValueError, match="against itself"):
        match.run_matches([(a, a, 1)], folder=tmp_path)
    with pytest.raises(ValueError, match="only 500"):
        match.run_matches([(a, b, 501)], folder=tmp_path)
    match.run_matches([(Cell45("x"), b, 1)], folder=tmp_path)
    with pytest.raises(ValueError, match="another definition"):  # the same ID for something else
        match.run_matches([(dataclasses.make_dataclass("Other", [("id", str)])("x"), b, 1)], folder=tmp_path)


def test_the_ladder():
    assert [p.id for p in LADDER] == ["random", "ab-d1", "ab-d2", "ab-d4", "ab-d6", "ab-d8",
                                      "g8-100", "g8-1000", "g8-10000", "g8-100000"]
    played = [{a.id, b.id} for a, b, _ in pairings()]
    assert all({a.id, b.id} in played for f in (ALPHA_BETA, GROUP8) for a, b in zip(f, f[1:]))
    assert len({frozenset(p) for p in played}) == len(played) and all({a.id, b.id} in played for a, b in LINKS)


def test_the_ladder_still_plays_the_same_moves():
    """The rungs are frozen. If this fails, a change to the engine has made all saved ratings meaningless."""
    moves = []
    for player in LADDER:
        if player in (AlphaBeta(8), G8(100_000)):  # slow, and the same code as the others
            continue
        for number, opening in enumerate([[24, 10], [3, 45, 20], [30, 8, 19, 33]]):
            game, bot = openings.start(7, opening), player.bot(number)
            for _ in range(8):
                if game.winner is None:
                    game.play(bot(game)[0])
            moves.append(game.history)
    assert hashlib.sha256(repr(moves).encode()).hexdigest() == \
        "afa94c6d82e664d4c59905f206cf11725888bd1745a4769504888e590d228220"
