import json
import random

import hexgame
import numpy as np
import pytest
import torch

from hex_lab import metrics, openings, window as window_module
from hex_lab.network import legal_actions
from hex_lab.selfplay import Group, calibration, choose, random_start, red_won, replayed, summary, swapped
from hex_lab.train import Config
from hex_lab.window import Window, mover_won, tensors

TINY = dict(size=5, games=24, full_simulations=12, quick_simulations=4)


def record(size, moves, swap_rule=True, first=0, full=None, seed=0):
    """A finished game with invented visit counts."""
    rng, game, visits = random.Random(seed), hexgame.Game(size, swap_rule), []
    full = list(range(first, len(moves))) if full is None else full
    for turn, move in enumerate(moves):
        if turn in full:
            legal = game.actions()
            visits.append([rng.randrange(1, 400) * (a in legal) for a in range(size * size + 1)])
        game.play(move)
    return {"id": str(seed), "size": size, "moves": list(moves), "first": first, "swap_rule": swap_rule, "winner": game.winner,
            "full": full, "visits": visits}


def random_record(size, seed):
    rng = random.Random(seed)
    swap_rule, first = seed % 3 > 0, seed % 4
    game = hexgame.Game(size, swap_rule)
    while game.winner is None:
        swap = swap_rule and len(game.history) == 1 and seed % 2
        game.play(size * size if swap else rng.choice(game.actions()))
    moves = game.history
    return record(size, moves, swap_rule, first, [t for t in range(first, len(moves)) if rng.random() < 0.3], seed)


# Four games on 3 x 3, checked by hand. Cells: 0 1 2 / 3 4 5 / 6 7 8, and 9 is swap. Red joins top and bottom, blue the
# sides. For every action: did the PLAYER who chose it win?
SCRIPTED = [
    # Red, player 0, fills the middle column.
    ([1, 0, 4, 3, 7], [1, 0, 1, 0, 1]),
    # Blue, player 1, fills the middle row.
    ([0, 3, 1, 4, 8, 5], [0, 1, 0, 1, 0, 1]),
    # Player 1 swaps, now has the red stone on 1, and fills the middle column. Player 0's first stone was a mistake,
    # although red won it, and swapping was right.
    ([1, 9, 0, 4, 3, 7], [0, 1, 0, 1, 0, 1]),
    # Player 1 swaps. Player 0 is blue from then on and fills the middle row. So the first stone was good.
    ([0, 9, 3, 1, 4, 8, 5], [1, 0, 1, 0, 1, 0, 1]),
]


def labels():
    out = []
    for moves, _ in SCRIPTED:
        w = Window(3, 20)
        w.add(record(3, moves))
        out.append(w.take(range(len(moves)))["won"].astype(int).tolist())
    return out


def test_results_belong_to_players():
    assert labels() == [expected for _, expected in SCRIPTED]


def test_the_old_mistake_would_be_noticed(monkeypatch):
    """The old project gave results to colours. That is the same without a swap, and wrong for turns 1 and 2 with one."""
    def by_colour(count):
        moves = next(m for m, _ in SCRIPTED if len(m) == count and (count != 6 or (9 in m) == by_colour.swap))
        _, blue, _ = hexgame.replay(3, True, moves)
        return blue == blue[-1]  # the colour that made the last move won

    monkeypatch.setattr(window_module, "mover_won", by_colour)
    found = []
    for moves, _ in SCRIPTED:
        by_colour.swap = 9 in moves
        w = Window(3, 20)
        w.add(record(3, moves))
        found.append(w.take(range(len(moves)))["won"].astype(int).tolist())
    expected = [e for _, e in SCRIPTED]
    assert found[:2] == expected[:2]
    for wrong, right in zip(found[2:], expected[2:]):
        assert [a == b for a, b in zip(wrong, right)] == [False, False] + [True] * (len(right) - 2)


@pytest.mark.parametrize("size", [4, 7, 9])
def test_rows_are_what_the_search_sees(size):
    """Planes, targets and results of every row against the engine's own encoding of the replayed game."""
    records = [random_record(size, seed) for seed in range(40)]
    w = Window(size, 2000)
    assert sum(w.add(r) for r in records) == w.rows and w.full == sum(len(r["full"]) for r in records) > 100
    planes, target, won, weight = tensors(w.take(range(w.rows)), "cpu")
    legal = legal_actions(planes)
    row = blues = swaps = 0
    for r in records:
        game, visits = hexgame.Game(size, r["swap_rule"]), dict(zip(r["full"], r["visits"]))
        for turn, move in enumerate(r["moves"]):
            if turn >= r["first"]:
                assert (planes[row].numpy() == hexgame.encode([game])[0]).all()
                assert set(np.flatnonzero(legal[row])) == {game.view(a) for a in game.actions()}
                assert won[row] == (game.to_act == r["winner"]) and weight[row] == (turn in visits)
                if turn in visits:
                    for a in game.actions():
                        assert target[row, game.view(a)] == pytest.approx(visits[turn][a] / sum(visits[turn]))
                assert target[row].sum() == pytest.approx(weight[row].item())
                row, blues, swaps = row + 1, blues + (not game.red_to_move), swaps + game.swap_legal
            game.play(move)
    assert row == w.rows and blues > 100 and swaps > 5


def test_turned_rows_equal_the_turned_game():
    size = 5
    plain, turned = Window(size, 2000), Window(size, 2000)
    for seed in range(30):
        r = random_record(size, seed)
        turn = lambda actions: [hexgame.rotate_action(size, a) for a in actions]
        plain.add(r)
        turned.add({**r, "moves": turn(r["moves"]), "visits": [[v[a] for a in turn(range(size * size + 1))] for v in r["visits"]]})
    n = plain.rows
    some = np.arange(n) % 2 == 0  # only every other row, so that a mix-up of rows would show
    a, b, mixed = (tensors(w.take(range(n)), "cpu", t) for w, t in ((plain, None), (turned, None), (plain, some)))
    for x, y, z in zip(a, b, mixed):
        assert torch.equal(z[some], y[some]) and torch.equal(z[~some], x[~some])
    assert not torch.equal(a[0], b[0])
    assert torch.equal(legal_actions(mixed[0])[some], legal_actions(b[0])[some])


def test_batches_that_do_not_fit_are_refused():
    w = Window(5, 100)
    w.add(random_record(5, 1))
    batch = w.take(range(4))
    with pytest.raises(ValueError, match="fit together"):
        tensors({**batch, "blue": batch["blue"][:3]}, "cpu")
    with pytest.raises(ValueError, match="not finished"):
        hexgame.replay(5, True, [0, 1])
    with pytest.raises(ValueError, match="illegal"):
        hexgame.replay(5, True, [0, 0])


def test_the_window_counts_full_searches_and_takes_the_quick_ones_along():
    records = [random_record(5, seed) for seed in range(100)]
    w = Window(5, 100_000)
    kinds = []
    for r in records:
        w.add(r)
        kinds += [t in r["full"] for t in range(r["first"], len(r["moves"]))]
    for limit in (1, 10, 57):
        first = w.oldest(limit)
        assert kinds[first] and sum(kinds[first:]) == limit
        rows = w.take(range(first, w.rows))
        assert rows["full"].sum() == limit and len(rows["full"]) > limit
    assert w.oldest(10**9) == 0
    drawn = np.random.default_rng(0)
    assert w.sample(drawn, 1000, 10)["full"].mean() == pytest.approx(10 / (w.rows - w.oldest(10)), abs=0.06)
    assert 0 < w.mean_age(10) < w.mean_age(10**9)


@pytest.mark.parametrize("capacity, per_full", [(60, 5), (200, 1)])  # the full searches run out first, or the rows do
def test_a_full_window_forgets_the_oldest_and_stays_correct(monkeypatch, capacity, per_full):
    big = Window(5, 100_000)
    monkeypatch.setattr(window_module, "ROWS_PER_FULL", per_full)
    small = Window(5, capacity)
    for seed in range(100):
        r = random_record(5, seed)
        small.add(r)
        big.add(r)
    first = small.oldest(10**9)
    assert small.rows == big.rows > 3 * small.max_rows / 2 and 50 < small.rows - first <= small.max_rows
    a, b = (w.take(range(first, w.rows)) for w in (small, big))
    assert all((a[k] == b[k]).all() for k in a) and 20 < a["full"].sum() <= capacity


class Fake:
    """Stands in for `network.Evaluator`: an arbitrary but repeatable opinion."""

    def __init__(self, rows, size=5):
        self.planes = np.empty((rows, hexgame.INPUT_PLANES, size, size), np.float32)
        self.mix = np.random.default_rng(0).normal(0, 1, (hexgame.INPUT_PLANES * size * size, size * size + 2)).astype(np.float32)

    def submit(self, n):
        self.out = np.sin(self.planes[:n].reshape(n, -1) @ self.mix)

    def wait(self):
        return np.ascontiguousarray(2 * self.out[:, :-1]), np.ascontiguousarray(self.out[:, -1])


def play(count, name="g", saved=None, reserved=frozenset(), **changes):
    c = Config(**TINY | changes)
    group = Group(c, Fake(c.games, c.size), hexgame.Pool(2), name, [1, 2], reserved, saved)
    records = []
    while len(records) < count:
        group.begin()
        group.end()
        records += group.finished
        group.finished = []
    return group, records


def test_records_are_complete():
    group, records = play(300)
    w = Window(5, 10_000)
    for r in records:
        json.dumps(r)
        game = replayed(5, r["moves"], r["swap_rule"])
        assert game.winner == r["winner"]
        assert len(r["value"]) == len(r["moves"]) - r["first"] and max(map(abs, r["value"])) <= 100
        assert min(r["full"], default=99) >= r["first"]  # random stones are nobody's decision
        for turn, visits in zip(r["full"], r["visits"]):
            legal = set(replayed(5, r["moves"][:turn], r["swap_rule"]).actions())
            assert sum(visits) >= 11 and {a for a, v in enumerate(visits) if v} <= legal and visits[r["moves"][turn]] > 0
        assert w.add(r) == len(r["value"])
    assert w.full / w.rows == pytest.approx(0.25, abs=0.04)
    assert len({r["id"] for r in records}) == 300 and len({tuple(r["moves"]) for r in records}) > 290
    assert any(map(swapped, records))
    for r in records:
        red, _ = replayed(5, r["moves"], r["swap_rule"]).bits
        # Red wins exactly if the last stone is a red one.
        assert red_won(r) == bool(red >> r["moves"][-1] & 1)
    values = summary([group], records)
    metrics.check(values)
    assert all(np.isfinite(v) for v in values.values()) and len(values) > 20
    assert 4 < values["search/simulations"] < 12


def test_starts():
    rng, kinds = np.random.default_rng(0), {0: [], 1: [], 2: []}
    reserved = {replayed(5, [a, b], False).key for a in range(25) for b in range(25) if a != b and (a + b) % 2}
    for _ in range(4000):
        kind, moves, swap_rule = random_start(rng, 5, 0.25, 0.25, reserved)
        assert swap_rule == (kind != 2) and len(set(moves)) == len(moves)
        assert replayed(5, moves, swap_rule).key not in reserved
        kinds[kind].append(moves)
    assert kinds[0] and not any(kinds[0]) and {len(m) for m in kinds[1]} == {1} and {len(m) for m in kinds[2]} == {2, 3, 4}
    assert [len(kinds[k]) / 4000 for k in range(3)] == pytest.approx([0.5, 0.25, 0.25], abs=0.03)
    assert np.bincount([m[0] for m in kinds[1]], minlength=25).min() > 15  # every first stone comes up


def test_no_game_starts_from_a_reserved_opening():
    """Not even one that is only equal after turning or mirroring. Without the check, the same test finds some."""
    allowed = {replayed(3, m, False).key for m in ([0, 1], [4, 0, 1], [0, 1, 2, 3])}
    everything = {replayed(3, m, False).key for a in range(9) for b in range(9) for c in range(9) for d in range(9)
                  if len({a, b, c, d}) == 4 for m in ([a, b], [a, b, c], [a, b, c, d])}
    for reserved in (everything - allowed, frozenset()):
        _, records = play(60, reserved=reserved, size=3, stones_share=0.75)
        starts = {replayed(3, r["moves"][:r["first"]], False).key for r in records if r["start"] == "stones"}
        assert len(starts) > 1 and (starts <= allowed) == bool(reserved)


def test_the_development_openings_are_recognised():
    key = openings.start(7, openings.load(7)[0]["moves"]).key
    rng = np.random.default_rng(0)
    book = {openings.start(7, o["moves"]).key for o in openings.load(7)}
    assert key in book
    assert all(replayed(7, m, False).key not in book for k, m, _ in (random_start(rng, 7, 0, 1, book) for _ in range(2000)))


def test_temperature_by_turn():
    """Written out by hand: 1 at the start, and half as far from 0.25 every 4 turns."""
    table = {0: 1.0, 4: 0.625, 8: 0.4375, 12: 0.34375, 40: 0.25073}
    visits = np.array([30, 10, 0])
    for turn, t in table.items():
        drawn = choose(np.random.default_rng(turn), np.tile(visits, (40_000, 1)), np.full(40_000, turn), 0.25, 4)
        expected = 3 ** (1 / t) / (3 ** (1 / t) + 1)
        assert (drawn == 0).mean() == pytest.approx(expected, abs=0.01) and (drawn != 2).all()


def test_unfinished_games_go_on_after_a_restart():
    before, _ = play(30)
    state = before.state()
    after, records = play(60, name="h", saved=state)
    for i in range(24):
        r = next(r for r in records if r["id"] == f"h-{i}")
        n = state["turns"][i]
        assert r["moves"][:n] == state["moves"][i, :n].tolist() and r["first"] == state["first"][i]
        assert [t for t in r["full"] if t < n] == np.flatnonzero(state["full"][i, :n]).tolist()
        Window(5, 100).add(r)
    assert any(state["turns"] > 4)


def test_calibration():
    won = np.array([1, 1, 1, 0] * 100)
    assert calibration(np.full(400, 0.75), won) == pytest.approx(0)
    assert calibration(np.full(400, 0.95), won) == pytest.approx(0.2)
    assert calibration(np.array([0.05, 1.0]), np.array([0, 1])) == pytest.approx(0.025)
    assert mover_won(5).tolist() == [True, False, True, False, True]
