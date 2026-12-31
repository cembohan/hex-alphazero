import dataclasses

import hexgame
import numpy as np
import pytest

from hex_lab import jsonl, match, network, old_network, openings, rate
from hex_lab.network import Network, Shape
from hex_lab.players import ALPHA_BETA, G8, AlphaBeta, Random
from hex_lab.recorder import Counters, Run

BOOK = openings.load(7)


def opinion(planes):
    """An arbitrary but repeatable network."""
    mix = np.random.default_rng(0).normal(0, 1, (hexgame.INPUT_PLANES * 49, 51)).astype(np.float32)
    out = np.sin(planes.reshape(len(planes), -1) @ mix)
    return np.ascontiguousarray(out[:, :-1]), np.ascontiguousarray(out[:, -1])


def neutral(planes):
    return np.zeros((len(planes), 50), np.float32), np.zeros(len(planes), np.float32)


def player(name="a", simulations=8):
    return rate.Checkpoint("run", f"{name}.pt", "0", simulations)


def played(pairs, networks, **options):
    return {r["id"]: r for pair in rate.play_with_networks(pairs, networks, **options) for r in pair}


def test_games_are_right_and_do_not_depend_on_what_else_is_played():
    me, other = player(), player("b", 5)
    rivals = [AlphaBeta(1), AlphaBeta(2), G8(100), Random(), other]
    pairs = [match.Pair(*sorted((me, rival), key=lambda p: p.id), 7, o) for rival in rivals for o in BOOK[:3]]
    networks = {me.id: opinion, other.id: neutral}
    together = played(pairs, networks)
    assert len(together) == 2 * len(pairs)
    for r in together.values():
        match.replay(r)
        assert me.id in (r["red"], r["blue"]) and r["work"][r["blue"] == me.id] % 8 == 0
    plain = lambda r: {k: v for k, v in r.items() if k != "seconds"}
    for pair in pairs:
        alone = played([pair], networks, threads=1)
        assert all(plain(r) == plain(together[i]) for i, r in alone.items())


def test_the_bots_play_as_they_do_on_the_ladder():
    pairs = [match.Pair(AlphaBeta(2), G8(100), 7, o) for o in BOOK[:4]]
    for pair in rate.play_with_networks(pairs, {}):
        expected = {r["id"]: r["moves"] for p in pairs for r in match.play_pair(p)}
        assert all(r["moves"] == expected[r["id"]] for r in pair)


def ladder_games(folder):
    """A made-up ladder in which every rung beats the one below in 3 of 4 games."""
    out, records = jsonl.Writer(folder / "games.jsonl"), []
    for a, b in zip(ALPHA_BETA, ALPHA_BETA[1:]):
        for i, o in enumerate(BOOK[:40]):
            for k, (red, blue) in enumerate(((a, b), (b, a))):
                records.append({"id": f"{a.id}{b.id}{i}{k}", "size": 7, "set": "dev", "opening_id": o["id"], "red": red.id, "blue": blue.id,
                                "winner": (a if i % 4 == 0 else b).id})
    out.write_many(records)
    out.close()


def test_a_weak_player_skips_depth_8_and_nothing_is_played_twice(tmp_path):
    ladder_games(tmp_path)
    before = len(jsonl.read(tmp_path / "games.jsonl"))
    calls = iter(range(10**9))
    assert rate.rate(player(), neutral, games=40, folder=tmp_path, stop=lambda: next(calls) > 60) is None
    values = rate.rate(player(), neutral, games=40, folder=tmp_path)
    games = jsonl.read(tmp_path / "games.jsonl")[before:]
    assert len({g["id"] for g in games}) == len(games) and values == rate.strength(player(), folder=tmp_path)
    against = lambda depth: sum(f"ab-d{depth}" in (g["red"], g["blue"]) for g in jsonl.read(tmp_path / "games.jsonl")[before:])
    assert (against(4), against(8)) == (40, 20) and values["strength/score_d8"] < 0.1 and values["strength/elo_high"] < 1000
    if not any(g["winner"] == player().id for g in games):
        assert set(values) & {"strength/elo", "strength/elo_low"} == set() and "never won" in rate.describe(values)
    assert rate.rate(player(), neutral, games=40, folder=tmp_path) == values and against(8) == 20
    # Coming back later for another depth adds its games and keeps the old ones.
    later = rate.rate(player(), neutral, games=40, depths=[1], folder=tmp_path)
    assert (against(1), against(4), against(8)) == (40, 40, 20) and later["strength/score_d4"] == values["strength/score_d4"]
    assert rate.strength(player("unknown"), folder=tmp_path) == {}


@pytest.mark.parametrize("first_wins, expected", [(1, 20), (2, 100)])
def test_depth_8_is_skipped_only_below_10_percent(tmp_path, monkeypatch, first_wins, expected):
    ladder_games(tmp_path)

    def play(pairs, networks, stop):  # the player wins this many of the first 20 games, and all later ones
        for pair in pairs:
            number = BOOK.index(pair.opening)
            wins = [2 * number + k < first_wins or number >= 10 for k in range(2)]
            yield [{"id": i, "size": 7, "opening_id": pair.opening["id"], "red": a.id, "blue": b.id,
                    "winner": player().id if win else "ab-d8"} for (i, a, b), win in zip(pair.games(), wins)]

    monkeypatch.setattr(rate, "play_with_networks", play)
    rate.rate(player(), None, depths=[8], folder=tmp_path)
    assert sum(player().id in (r["red"], r["blue"]) for r in match.rated_games(7, tmp_path)) == expected


def test_a_winner_without_losses_gets_a_limit(tmp_path):
    ladder_games(tmp_path)
    out = jsonl.Writer(tmp_path / "games.jsonl")
    out.write_many({"id": f"{i}", "size": 7, "set": "dev", "opening_id": o["id"], "red": player().id, "blue": "ab-d8", "winner": player().id}
                   for i, o in enumerate(BOOK[:20]))
    out.close()
    values = rate.strength(player(), folder=tmp_path)
    assert "strength/elo" not in values and "strength/elo_high" not in values and values["strength/elo_low"] > 1200
    assert "never lost" in rate.describe(values)


def test_rating_a_kept_checkpoint(tmp_path):
    matches = tmp_path / "matches"
    matches.mkdir()
    ladder_games(matches)
    with Run.create("r", {}, tmp_path) as run:
        path = run.keep(Counters(steps=5, evaluations=7), lambda p: network.save(p, Network(Shape(1, 8, 8)), size=7))
    values = rate.rate_checkpoint(run.folder, path.name, games=40, simulations=4, matches=matches)
    (saved,) = rate.ratings(run.folder).values()
    assert saved["values"] == values and saved["steps"] == 5 and saved["player"] == "r/step-0000005-s1-n4" and saved["depths"] == [4, 8]
    path.write_bytes(b"x" + path.read_bytes())
    with pytest.raises(ValueError, match="has changed"):
        rate.rate_checkpoint(run.folder, path.name, matches=matches)


@pytest.mark.skipif(not old_network.old_checkpoint(10).exists(), reason="the old checkpoints are not on this computer")
def test_the_old_network_can_be_rated():
    old = rate.Old.at(10, 4)
    assert old.id == "old-10-n4" and dataclasses.asdict(old)["sha256"]
    records = played([match.Pair(AlphaBeta(1), old, 7, o) for o in BOOK[:3]], {old.id: rate.evaluator(old)})
    assert len(records) == 6 and [match.replay(r) for r in records.values()]
