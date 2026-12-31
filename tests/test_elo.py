import numpy as np
import pytest

from hex_lab import elo


def tournament(rng, true, openings, opening_effect=0.0):
    """Simulated games between neighbours. `opening_effect` favours one colour, differently per opening."""
    ids, out = list(true), []
    for o in range(openings):
        tilt = rng.normal(0, opening_effect) if opening_effect else 0
        for x, a in enumerate(ids):
            for b in ids[x + 1:x + 3]:
                for red, blue in ((a, b), (b, a)):
                    p = 1 / (1 + 10 ** ((true[blue] - true[red] - tilt) / 400))
                    winner = red if rng.random() < p else blue
                    out.append({"red": red, "blue": blue, "winner": winner, "opening_id": o})
    return out


def games(a, b, winners):
    """One game per winner, two to an opening, with sides exchanged."""
    return [{"red": (a, b)[i % 2], "blue": (b, a)[i % 2], "winner": w, "opening_id": i // 2} for i, w in enumerate(winners)]


TRUE = {"a": 600.0, "b": 850.0, "anchor": 1000.0, "c": 1100.0, "d": 1350.0}


def test_recovers_known_ratings():
    records = tournament(np.random.default_rng(1), TRUE, 4000)
    for r in elo.rate(records, anchor="anchor", resamples=50):
        assert abs(r.elo - TRUE[r.id]) < 20, r


def test_error_bars_contain_the_truth_about_95_percent_of_the_time():
    rng, inside, n = np.random.default_rng(2), 0, 0
    for i in range(150):
        for r in elo.rate(tournament(rng, TRUE, 120), anchor="anchor", resamples=300, seed=i):
            if r.id != "anchor":
                inside += r.low <= TRUE[r.id] <= r.high
                n += 1
    assert 0.92 < inside / n < 0.975, inside / n


def test_perfect_score_gives_a_finite_rating():
    top, bottom = elo.rate(games("anchor", "x", ["anchor"] * 100), anchor="anchor", resamples=20)
    assert top.id == "anchor" and 400 < top.elo - bottom.elo < 2000
    # ...but it is shown as a limit, not as if it had been measured.
    assert bottom.span.startswith("below") and top.span.startswith("above")


def test_players_without_a_link_to_the_anchor_are_refused():
    records = games("anchor", "b", ["b", "anchor"]) + games("x", "y", ["x", "y"])
    with pytest.raises(ValueError, match="not linked.*x.*y"):
        elo.rate(records, anchor="anchor")


def test_match_table_checked_by_hand():
    # Openings: a wins both, a wins both, one each, b wins both. So a has 5 of 8 and 1 of 4 pairs is split.
    records = games("a", "b", ["a", "a", "a", "a", "a", "b", "b", "b"])
    (m,) = elo.matches(records, elo.rate(records, anchor="b", resamples=20))
    assert (m.a, m.b, m.games, m.score, m.split) == ("a", "b", 8, 5 / 8, 1 / 4)
    # Two players leave Elo nothing to disagree with, apart from the half win added to each side.
    assert m.expected == pytest.approx(5.5 / 9)
    # Points per pair are 1, 1, 0.5, 0.
    assert m.margin == pytest.approx(1.96 * np.std([1, 1, 0.5, 0], ddof=1) / 2)
    assert "a v b" in elo.report(records, anchor="b", resamples=20)
