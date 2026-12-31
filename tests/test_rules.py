"""The Python side of the engine. The rules themselves are tested in crates/hex-core and against the reference."""
import random

import hexgame
import numpy as np
import pytest


def play(size, swap, actions):
    g = hexgame.Game(size, swap)
    for a in actions:
        g.play(a)
    return g


def random_positions(seed, count=20):
    """Unfinished positions from random games of every size."""
    rng = random.Random(seed)
    for size in range(3, 12):
        for _ in range(count):
            g = hexgame.Game(size)
            while g.status == "playing":
                yield g
                g = g.copy()
                g.play(rng.choice(g.actions()))


def transpose(bits, size):
    return sum(1 << (i % size * size + i // size) for i in range(size * size) if bits >> i & 1)


def test_winners_checked_by_hand():
    """Cells of 3 x 3: 0 1 2 / 3 4 5 / 6 7 8, and 9 is swap. Red goes down 1, 4, 7; Blue goes across 3, 4, 5."""
    for actions, winner, status in [
        ([1, 0, 4, 3, 7], 0, "player 0 wins"),  # player 0 is Red and connects
        ([0, 3, 1, 4, 8, 5], 1, "player 1 wins"),  # player 1 is Blue and connects
        ([1, 9, 0, 4, 3, 7], 1, "player 1 wins"),  # player 1 took over Red and connects
        ([0, 9, 3, 1, 4, 8, 5], 0, "player 0 wins"),  # player 0 became Blue and connects
    ]:
        before, g = play(3, True, actions[:-1]), play(3, True, actions)
        assert (before.winner, before.status) == (None, "playing")
        assert (g.winner, g.status, g.actions(), g.history) == (winner, status, [], actions)


def test_swap_on_the_second_action_only():
    g = hexgame.Game(4)
    assert not g.swap_legal and 16 not in g.actions()
    g.play(5)
    assert g.swap_legal and g.actions()[-1] == 16
    g.play(16)
    # The stone stays Red, Blue moves next, and that is player 0 now.
    assert (g.bits, g.red_to_move, g.to_act) == ((1 << 5, 0), False, 0)
    assert not g.swap_legal and 16 not in g.actions()
    assert not play(4, True, [5, 6]).swap_legal
    assert not play(4, False, [5]).swap_legal
    assert not hexgame.Game.from_bits(4, 1, 0, False).swap_legal


def test_illegal_moves_are_refused():
    g = play(3, True, [4])
    for bad in (4, -1, 10, 266, 10**6):  # 266 would be cell 10 if it were cut to 8 bits
        with pytest.raises(ValueError):
            g.play(bad)
    with pytest.raises(ValueError):
        play(3, False, [4, 9])
    with pytest.raises(ValueError):
        play(3, True, [4, 0, 9])
    with pytest.raises(ValueError):
        play(3, True, [1, 0, 4, 3, 7, 8])  # the game is over
    assert g.history == [4]


def test_impossible_boards_are_refused():
    for args in [(3, 1, 1), (3, 1 << 9, 0), (3, 0b001001001, 0), (2, 0, 0), (12, 0, 0)]:
        with pytest.raises(ValueError):
            hexgame.Game.from_bits(*args)
    with pytest.raises(ValueError):
        hexgame.Game(12)


def test_planes_match_a_plain_numpy_version():
    for g in random_positions(1, 5):
        n = g.size
        red, blue = (np.array([bits >> i & 1 for i in range(n * n)]).reshape(n, n) for bits in g.bits)
        mine, theirs = (red, blue) if g.red_to_move else (blue.T, red.T)
        rows = np.zeros((n, n))
        rows[[0, -1]] = 1
        expected = np.stack([mine, theirs, rows, rows.T, np.full((n, n), g.swap_legal)])
        planes = hexgame.encode([g])
        assert planes.dtype == np.float32 and planes.shape == (1, hexgame.INPUT_PLANES, n, n)
        np.testing.assert_array_equal(planes[0], expected)
        # The view of an action points at the same cell as the planes.
        for a in g.actions()[:-1]:
            assert g.view(g.view(a)) == a and mine.ravel()[g.view(a)] == theirs.ravel()[g.view(a)] == 0
            assert g.view(a) == (a if g.red_to_move else a % n * n + a // n)
        assert g.view(n * n) == n * n


def test_colour_mirror_gives_the_same_input_and_key():
    for g in random_positions(2, 5):
        n, (red, blue) = g.size, g.bits
        if g.swap_legal or not g.history:
            continue  # from_bits has no swap
        same = hexgame.Game.from_bits(n, red, blue, g.red_to_move)
        mirror = hexgame.Game.from_bits(n, transpose(blue, n), transpose(red, n), not g.red_to_move)
        np.testing.assert_array_equal(hexgame.encode([same]), hexgame.encode([mirror]))
        assert {same.view(a) for a in same.actions()} == {mirror.view(a) for a in mirror.actions()}
        assert same.key == mirror.key


def test_rotation():
    for g in random_positions(3, 3):
        n = g.size
        planes = hexgame.encode([g, g])
        policy = np.random.default_rng(n).random((2, n * n + 1), dtype=np.float32)
        turned, turned_policy = planes.copy(), policy.copy()
        hexgame.rotate(turned, turned_policy)
        np.testing.assert_array_equal(turned, planes[:, :, ::-1, ::-1])
        for a in range(n * n + 1):
            assert (turned_policy[:, hexgame.rotate_action(n, a)] == policy[:, a]).all()
        assert hexgame.rotate_action(n, n * n) == n * n
        if g.history and not g.swap_legal:
            red, blue = (sum(1 << (n * n - 1 - i) for i in range(n * n) if b >> i & 1) for b in g.bits)
            other = hexgame.Game.from_bits(n, red, blue, g.red_to_move)
            np.testing.assert_array_equal(hexgame.encode([other])[0], turned[0])
            assert other.key == g.key


def test_batches_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        hexgame.encode([])
    with pytest.raises(ValueError):
        hexgame.encode([hexgame.Game(3), hexgame.Game(4)])
    with pytest.raises(ValueError):
        hexgame.rotate(np.zeros((1, 5, 7, 7), np.float32), np.zeros((1, 49), np.float32))
