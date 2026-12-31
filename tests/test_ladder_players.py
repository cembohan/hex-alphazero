"""The players of the ladder: G8 and AlphaBeta."""
import random
import threading
import time

import pytest

import hexgame


def test_g8_repeats_itself_with_the_same_seed():
    game = hexgame.Game(7, False)
    game.play(24)
    action, value, visits = hexgame.G8(1000, 3).search(game)
    assert (action, value, visits) == hexgame.G8(1000, 3).search(game)
    assert sum(visits) == 1000 and visits[24] == 0 and visits[action] == max(visits) and 0 <= value <= 1
    assert visits != hexgame.G8(1000, 4).search(game)[2]


@pytest.mark.parametrize("bot", [hexgame.G8(200, 1), hexgame.AlphaBeta(1), hexgame.AlphaBeta(2), hexgame.AlphaBeta(4)])
def test_players_win_and_block_and_finish_games(bot):
    # Red's column lacks only its last cell, 45, since Blue has 42 to 44.
    red, blue = sum(1 << (7 * r + 3) for r in range(6)), 0b111 << 42
    assert bot.search(hexgame.Game.from_bits(7, red, blue))[0] == 45
    if not isinstance(bot, hexgame.AlphaBeta) or bot.depth > 1:  # depth 1 doesn't see the reply
        assert bot.search(hexgame.Game.from_bits(7, red, blue, red_to_move=False))[0] == 45
    for size in (3, 7, 11):
        game, rng = hexgame.Game(size), random.Random(size)
        while game.status == "playing":
            fast = size < 11 or not isinstance(bot, hexgame.AlphaBeta) or bot.depth <= 2
            game.play(bot.search(game)[0] if fast and game.to_act == 0 else rng.choice(game.actions()))
        with pytest.raises(ValueError, match="over"):
            bot.search(game)


def test_alphabeta_scores():
    column = sum(1 << (7 * r + 3) for r in range(6))
    game = hexgame.Game.from_bits(7, column, 0)  # Red to move wins at once
    assert hexgame.AlphaBeta(1).search(game)[1] == hexgame.WIN
    assert hexgame.AlphaBeta(3).search(game)[1] == hexgame.WIN + 2  # a sooner win leaves more of the depth
    two_ways = hexgame.Game.from_bits(7, column, 0, red_to_move=False)
    assert hexgame.AlphaBeta(1).search(two_ways)[1] > -hexgame.WIN  # too shallow to see it
    assert hexgame.AlphaBeta(2).search(two_ways)[1] == -hexgame.WIN
    # After the first stone Red needs 6 more and Blue 7. The tie-break adds less than a second stone.
    _, score, positions = hexgame.AlphaBeta(1).search(hexgame.Game(7, False))
    assert 0 < score < 2 * 128 and positions == 50


def test_alphabeta_can_swap():
    game = hexgame.Game(5, True)
    game.play(12)
    assert hexgame.AlphaBeta(4).search(game)[0] == 25


def test_bad_settings():
    for make in (lambda: hexgame.G8(0, 1), lambda: hexgame.AlphaBeta(0)):
        with pytest.raises(ValueError):
            make()


def test_searches_let_other_threads_run():
    ticks, done = [], threading.Event()
    bot = hexgame.G8(300_000, 1)

    def search():
        bot.search(hexgame.Game(7, False))
        done.set()

    worker = threading.Thread(target=search)
    worker.start()
    while not done.is_set():
        ticks.append(time.perf_counter())
        time.sleep(0.005)
    worker.join()
    assert len(ticks) > 5
