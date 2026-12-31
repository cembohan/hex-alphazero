import random
import threading
import zlib

import hexgame
import numpy as np
import pytest

from hex_lab.search import Player, buffer, finish, search_positions


def network(planes, salt=0):
    """A stand-in for the network: arbitrary numbers, but the same position always gets the same ones."""
    policy, values = [], []
    for row in planes:
        rng = np.random.default_rng([zlib.crc32(row.tobytes()), salt])
        policy.append(rng.random(row[0].size + 1, dtype=np.float32) * 3)
        values.append(rng.random(dtype=np.float32) * 2 - 1)
    return np.stack(policy), np.array(values, np.float32)


def opening(i, size=5):
    """Game number i after 0 to 7 random actions, with or without the swap rule."""
    rng, game = random.Random(i), hexgame.Game(size, i % 3 > 0)
    while len(game.history) < i % 8:
        game.play(rng.choice(game.actions()))
        if game.winner is not None:
            game = hexgame.Game(size, i % 3 > 0)
    return game


def play_out(numbers, pool=None, leaves=1, size=5):
    """Play these games to the end together, each with its own budgets and noise. Returns every search result of
    each game, and the batch sizes."""
    s = hexgame.Search([opening(i, size) for i in numbers], list(numbers), pool=pool, leaves=leaves)
    planes, log, sizes = buffer(s, size), {i: [] for i in numbers}, []

    def start(slots):
        ids = [numbers[k] for k in slots]
        turns = [len(log[i]) for i in ids]
        s.start(slots, [12 + i % 5 + 9 * (t % 2) for i, t in zip(ids, turns)], noise=[(i + t) % 2 == 0 for i, t in zip(ids, turns)])

    start(s.ready())
    while True:
        if n := s.collect(planes):
            sizes.append(n)
            s.deliver(*network(planes[:n]))
        slots = s.ready()
        if not n and not len(slots):
            break
        if len(slots):
            found = s.results(slots)
            for row, k in enumerate(slots):
                log[numbers[k]].append((found.visits[row].tolist(), float(found.value[row]), float(found.network_value[row])))
            s.play(slots, found.visits.argmax(1))
            start(s.ready())
    assert all(s.game(k).winner is not None for k in range(len(numbers)))
    return log, sizes


@pytest.mark.parametrize("leaves", [1, 4])
def test_a_game_searched_alone_or_in_a_batch_is_the_same(leaves):
    numbers = list(range(40))
    together, sizes = play_out(numbers, leaves=leaves)
    # The batch must really have shrunk as games finished at different times.
    assert max(sizes) >= 40 and min(sizes) < 5 and len(set(sizes)) > 20
    assert len({len(moves) for moves in together.values()}) > 5
    shuffled = numbers[:]
    random.Random(1).shuffle(shuffled)
    assert play_out(shuffled, leaves=leaves)[0] == together
    for i in numbers[::4]:
        assert play_out([i], leaves=leaves)[0][i] == together[i]


def test_the_number_of_threads_changes_nothing():
    expected = play_out(range(60), hexgame.Pool(1), size=7)
    for threads in (3, 8):
        pool = hexgame.Pool(threads)
        assert pool.threads == threads
        for _ in range(2):  # the same pool again
            assert play_out(range(60), pool, size=7) == expected


def test_finished_games_ask_for_nothing():
    # Red to move wins with 7, and the network wants nothing else, so only the root needs it.
    sure = hexgame.Game.from_bits(3, 1 << 1 | 1 << 4, 1 << 0 | 1 << 3)
    s = hexgame.Search([sure, hexgame.Game(3)], [1, 2])
    s.start([0, 1], [50, 9], noise=False)
    planes, sizes = buffer(s, 3), []
    while n := s.collect(planes):
        sizes.append(n)
        policy = np.zeros((n, 10), np.float32)
        if len(sizes) == 1:
            policy[0, 7] = 50
        s.deliver(policy, np.zeros(n, np.float32))
    found = s.results([0, 1])
    assert sizes == [2] + [1] * 8
    assert found.simulations.tolist() == [50, 9] and found.finished.tolist() == [49, 0]
    assert found.visits[0, 7] == 49 and found.value[0] == pytest.approx(0.98) and found.action_values[0, 7] == 1
    assert found.depth[0] == pytest.approx(0.98) and np.isnan(found.action_values[0, [0, 1, 9]]).all()


def rival(salt):
    return lambda planes: network(planes, salt)


def test_a_players_visits_do_not_depend_on_the_opponent():
    """Several opponents watch the same games. What the player finds must be the same every time."""
    lines = [[opening(i)] for i in range(12)]
    for i, line in enumerate(lines):  # the games, decided beforehand so that only the trees can differ
        rng = random.Random(100 + i)
        while line[-1].winner is None and len(line) < 9:
            line.append(line[-1].copy())
            line[-1].play(rng.choice(line[-1].actions()))

    def match(opponent):
        starts = [line[0] for line in lines]
        me, other = Player(starts, rival(0), 40), Player(starts, opponent, 40)
        mine = []
        for turn in range(9):
            slots = [i for i, line in enumerate(lines) if turn < len(line) and line[turn].winner is None]
            _, found = (me, other)[turn % 2].move([lines[i][turn] for i in slots], slots)
            if turn % 2 == 0:
                mine.append(found.visits.tolist())
        return mine

    assert match(rival(1)) == match(rival(2)) == match(rival(0))


def test_evaluation_repeats_itself_and_noise_does_not():
    games = [opening(i) for i in range(10)]
    actions, found = search_positions(games, network, 100)
    again = search_positions(games, network, 100)[1]
    assert (found.visits == again.visits).all() and (found.value == again.value).all()
    assert (actions == found.visits.argmax(1)).all()

    def visits(seed, noise):
        s = hexgame.Search(games, [seed] * 10)
        s.start(range(10), 100, noise=noise)
        finish(s, network, buffer(s, 5))
        return s.results(range(10)).visits

    assert (visits(1, False) == found.visits).all() and (visits(2, False) == found.visits).all()
    assert (visits(1, True) == visits(1, True)).all()
    assert (visits(1, True) != visits(2, True)).any(axis=1).all()
    # Noise is chosen per game.
    mixed = visits(1, [i % 2 == 0 for i in range(10)])
    assert (mixed[1::2] == found.visits[1::2]).all() and (mixed[::2] != found.visits[::2]).any(axis=1).all()


def test_results_say_what_the_network_said():
    games = [opening(i) for i in range(20)]
    found = search_positions(games, network, 30)[1]
    policy, values = network(hexgame.encode(games))
    for row, g in enumerate(games):
        legal = g.actions()
        expected = np.exp(policy[row, [g.view(a) for a in legal]])
        np.testing.assert_allclose(found.priors[row, legal], expected / expected.sum(), rtol=1e-4)
        assert found.visits[row].sum() == 29 and set(found.visits[row].nonzero()[0]) <= set(legal)
        # The root is the average of its own value and the values of the actions.
        tried = found.visits[row] > 0
        total = values[row] + (found.visits[row, tried] * found.action_values[row, tried]).sum()
        assert found.value[row] == pytest.approx(total / 30, abs=1e-5)
    np.testing.assert_array_equal(found.network_value, values)


def test_budgets_are_new_simulations_on_top_of_kept_ones():
    s = hexgame.Search([hexgame.Game(5)], [1])
    planes = buffer(s, 5)
    s.start(0 * s.ready(), 50, noise=False)
    finish(s, network, planes)
    before = s.results([0]).visits[0]
    s.play([0], [before.argmax()])
    s.start([0], 50, noise=False)
    finish(s, network, planes)
    found = s.results([0])
    assert found.simulations[0] == 50 and found.visits.sum() == before.max() + 50 - 1


def test_replacing_a_game_does_not_disturb_the_others():
    def run(replace):
        s = hexgame.Search([opening(i) for i in range(6)], range(6))
        planes = buffer(s, 5)
        s.start(range(6), [20, 60, 60, 60, 60, 60], noise=True)
        while n := s.collect(planes):
            s.deliver(*network(planes[:n]))
            if replace and 0 in s.ready():
                s.replace([0], [opening(50)], [50])
                s.start([0], 60, noise=True)
                replace = False
        return s.results(range(6)).visits

    new, old = run(True), run(False)
    assert (new[1:] == old[1:]).all() and (new[0] != old[0]).any()
    fresh = hexgame.Search([opening(50)], [50])
    fresh.start([0], 60, noise=True)
    finish(fresh, network, buffer(fresh, 5))
    assert (fresh.results([0]).visits[0] == new[0]).all(), "exactly like a new search"


def test_two_groups_share_a_pool():
    """One group walks while the other waits for its results, and also from two threads at once."""
    expected = play_out(range(30))[0]
    pool = hexgame.Pool(4)
    groups = [hexgame.Search([opening(i) for i in range(30)], range(30), pool=pool) for _ in range(2)]
    planes = [buffer(s, 5) for s in groups]
    rows = []
    for s, p in zip(groups, planes):
        s.start(range(30), [12 + i % 5 for i in range(30)], noise=[i % 2 == 0 for i in range(30)])
        rows.append(s.collect(p))
    while any(rows):
        for k, s in enumerate(groups):
            if rows[k]:
                s.deliver(*network(planes[k][:rows[k]]))
                rows[k] = s.collect(planes[k])
    for s in groups:
        assert s.results(range(30)).visits.tolist() == [expected[i][0][0] for i in range(30)]

    seen = [None] * 4
    threads = [threading.Thread(target=lambda k=k: seen.__setitem__(k, play_out(range(30), pool)[0])) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(x == expected for x in seen)


def test_the_largest_board():
    games = [hexgame.Game(11), opening(9, 11)]
    for leaves in (1, 8):
        _, found = search_positions(games, network, 300, leaves=leaves)
        assert found.visits.shape == (2, 122) and (found.visits.sum(1) == 299).all()


def test_follow_accepts_only_continuations():
    start, other = hexgame.Game.from_bits(5, 1, 2), hexgame.Game.from_bits(5, 1, 4)
    player = Player([start], network, 30)
    first, _ = player.move([start])
    later = start.copy()
    later.play(first[0])
    later.play(later.actions()[0])
    player.move([later])
    assert player.search.game(0).history == later.history
    with pytest.raises(ValueError, match="continuation"):
        player.move([start])  # going back
    player = Player([start], network, 30)
    with pytest.raises(ValueError, match="continuation"):
        player.move([other])  # other stones, though the same (empty) list of moves


def test_mistakes_are_refused():
    s = hexgame.Search([hexgame.Game(5)] * 2, [1, 2])
    planes = buffer(s, 5)
    assert s.collect(planes) == 0 and s.ready().tolist() == [0, 1]
    s.start([0], 5, noise=False)
    assert s.collect(planes) == 1 and s.ready().tolist() == [1]
    policy, values = network(planes[:1])
    for call in [lambda: s.collect(planes), lambda: s.play([0], [3]), lambda: s.replace([0], [hexgame.Game(5)], [1]),
                 lambda: s.start([0], 5, noise=False), lambda: s.results([0]), lambda: s.start([2], 5, noise=False),
                 lambda: s.start([-1], 5, noise=False), lambda: s.start([1, 1], 5, noise=False),
                 lambda: s.start([1], 0, noise=False), lambda: s.start([1], [5, 5], noise=False),
                 lambda: s.play([1], [25]), lambda: s.replace([1], [hexgame.Game(7)], [1]),
                 lambda: s.deliver(*network(planes[:2])), lambda: s.deliver(policy * np.float32("nan"), values),
                 lambda: s.deliver(policy, values * 0 + 1.5)]:
        with pytest.raises(ValueError):
            call()
    s.deliver(policy, values)
    for bad in [planes[:1], np.asfortranarray(planes), np.zeros((2, 5, 7, 7), np.float32)]:
        with pytest.raises(ValueError):
            s.collect(bad)
    with pytest.raises(TypeError):
        s.start([1], 5)  # noise must be chosen
    with pytest.raises(ValueError):
        hexgame.Search([hexgame.Game(5), hexgame.Game(7)], [1, 2])


def test_memory_is_reused_over_many_games():
    s = hexgame.Search([hexgame.Game(5)] * 8, range(8), pool=hexgame.Pool(2))
    planes, rng, held, seed = buffer(s, 5), np.random.default_rng(0), [], 8
    zeros = np.zeros((8, 26), np.float32), np.zeros(8, np.float32)
    while seed < 400:
        slots = s.ready()
        if len(slots):
            visits = s.results(slots).visits
            if visits.any():
                over = slots[s.play(slots, [rng.choice(26, p=v / v.sum()) for v in visits])]
                if len(over):
                    s.replace(over, [hexgame.Game(5)] * len(over), range(seed, seed + len(over)))
                    seed += len(over)
                    held.append(s.memory)
            s.start(s.ready(), 60, noise=True)
        n = s.collect(planes)
        s.deliver(zeros[0][:n], zeros[1][:n])
    assert held[-1] <= 2 * held[len(held) // 4]
