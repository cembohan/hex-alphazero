import dataclasses

import pytest

from hex_lab import compare, jsonl, match, network
from hex_lab.network import Network, Shape
from hex_lab.recorder import Counters, Run


def make_run(folder, name, steps, size=7):
    with Run.create(name, {"size": size}, folder) as run:
        for s in steps:
            run.keep(Counters(steps=s), lambda p: network.save(p, Network(Shape(1, 8, 8)), size=size))
    return run.folder


def games(*wins):
    """Two games per opening, as (first won by a, second won by a)."""
    return [{"opening_id": i, "red": p, "blue": q, "winner": "a" if won else "b"}
            for i, pair in enumerate(wins) for won, (p, q) in zip(pair, (("a", "b"), ("b", "a")))]


def test_the_score():
    s = compare.score(games((1, 1), (1, 0), (1, 0), (0, 0)) + [{"opening_id": 9, "red": "a", "blue": "c", "winner": "a"}], "a", "b")
    assert (s.games, s.share, s.split) == (8, 0.5, 0.5) and s.margin == pytest.approx(1.96 * (1 / 6) ** 0.5 / 2)
    other = compare.score(games((1, 1), (1, 0), (1, 1)), "b", "a")
    assert other.share == pytest.approx(1 / 6)
    assert compare.score([], "a", "b") is None
    # Winning everything is not certainty.
    assert compare.score(games(*[(1, 1)] * 100), "a", "b").margin == pytest.approx(0.03)


def test_which_steps_meet(tmp_path):
    a, b = make_run(tmp_path, "a", [0, 5, 10, 15]), make_run(tmp_path, "b", [0, 5, 10])
    assert compare.pairs_to_play(a, b, None) == [(0, 0), (5, 5), (10, 10)]
    assert compare.pairs_to_play(a, b, ["15:5"]) == [(15, 5)]
    with pytest.raises(SystemExit, match="b kept no network at 15"):
        compare.pairs_to_play(a, b, ["5:15"])
    with pytest.raises(SystemExit, match="one run"):
        compare.pairs_to_play(a, a, None)


def test_matches_are_saved_and_not_played_twice(tmp_path):
    a, b = make_run(tmp_path, "a", [0]), make_run(tmp_path, "b", [0, 5])
    go = lambda **more: list(compare.compare(a, b, [(0, 0), (0, 5)], games=6, simulations=2, folder=tmp_path / "m", **more))
    first = go()
    saved = jsonl.read(tmp_path / "m" / "games.jsonl")
    assert len(saved) == 12 and [match.replay(r) for r in saved] and [s.games for _, _, s in first] == [6, 6]
    share = sum(r["winner"].startswith("a/") for r in saved[:6]) / 6
    assert first[0][2].share == pytest.approx(share)
    assert go() == first == go(show=True) and len(jsonl.read(tmp_path / "m" / "games.jsonl")) == 12
    assert dataclasses.asdict(first[0][2]).keys() == {"games", "share", "margin", "split"}
