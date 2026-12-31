import copy
import random
import zlib

import hexgame
import numpy as np
import pytest
import torch
from torch import nn

from hex_lab import network
from hex_lab.network import Evaluator, Network, Shape, file_hash, legal_actions, load, losses, optimiser, parameters, save
from hex_lab.search import finish, search_positions

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = Shape(2, 32, 32)


def positions(count, size=7, seed=0):
    """Different unfinished positions from random games of every length, the first few with swap legal."""
    rng, games, seen = random.Random(seed), [], set()
    while len(games) < count:
        game = hexgame.Game(size)
        for _ in range(1 if len(games) < min(8, size) else rng.randrange(size * size)):
            if game.winner is None:
                game.play(rng.choice(game.actions()))
        if game.winner is None and (key := (game.bits, game.red_to_move, game.swap_legal)) not in seen:
            seen.add(key)
            games.append(game)
    return games


def scrambled(shape=SMALL, seed=0):
    """A network where every part matters. A new one has blocks that do nothing yet."""
    torch.manual_seed(seed)
    net = Network(shape)
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            nn.init.uniform_(m.weight, 0.5, 1.5)
            nn.init.uniform_(m.bias, -0.5, 0.5)
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)
    return net


def targets(games, seed=1):
    """(planes, visit shares, legal, won): an arbitrary legal action and result for each position."""
    rng, planes = random.Random(seed), torch.from_numpy(hexgame.encode(games))
    target = torch.zeros(len(games), games[0].size ** 2 + 1)
    for row, game in zip(target, games):
        row[game.view(rng.choice(game.actions()))] = 1
    return planes, target, legal_actions(planes), torch.tensor([rng.randrange(2) for _ in games])


def mirrored(game):
    """The same position with the board mirrored along the diagonal and the colours exchanged."""
    n = game.size
    red, blue = (sum(1 << (c % n * n + c // n) for c in range(n * n) if stones >> c & 1) for stones in game.bits)
    return hexgame.Game.from_bits(n, blue, red, not game.red_to_move)


def test_it_can_memorise_64_positions():
    x, target, legal, won = (t.to(DEVICE) for t in targets(positions(64)))
    torch.manual_seed(0)
    net = Network(Shape() if DEVICE == "cuda" else SMALL).to(DEVICE)
    adam = optimiser(net, 2e-3)
    first = None
    for _ in range(200):
        policy, value = losses(*net(x), target, legal, won)
        first = first or (policy.item(), value.item())
        adam.zero_grad()
        (policy + value).backward()
        adam.step()
    net.eval()  # with the stored averages, as in play
    with torch.no_grad():
        p, w = net(x)
        policy, value = losses(p, w, target, legal, won)
    print(f"policy loss {first[0]:.3f} -> {policy:.4f}, value loss {first[1]:.3f} -> {value:.4f}")
    assert first[0] > 1 and first[1] > 0.5
    assert policy < 0.05 and value < 0.05
    assert (p.masked_fill(~legal, -1e9).argmax(1) == target.argmax(1)).all() and ((w > 0) == won).all()


@pytest.mark.parametrize("size", range(3, 12))
def test_the_same_weights_work_on_every_size(size):
    evaluate, games = Evaluator(scrambled(), device="cpu"), positions(12, size)
    policy, values = evaluate(hexgame.encode(games))
    assert policy.shape == (12, size * size + 1) and values.shape == (12,)
    assert policy[:, :-1].std(1).min() > 0.001 and policy[:, -1].std() > 0.001 and values.std() > 0.001
    _, found = search_positions(games, evaluate, 20)
    assert (found.simulations == 20).all()


def test_far_corners_can_influence_each_other():
    # With the board summaries switched off, only the convolutions carry information.
    net = scrambled(Shape()).eval()
    for b in net.blocks:
        nn.init.zeros_(b.summary.weight)
    x = torch.from_numpy(hexgame.encode(positions(1, 11))).requires_grad_()
    net(x)[0][0, 0].backward()
    assert x.grad[0, :, 10, 10].abs().sum() > 0


def test_legal_actions_are_those_of_the_engine():
    for size in (3, 7, 11):
        games = positions(100, size)
        assert {g.swap_legal for g in games} == {g.red_to_move for g in games} == {True, False}
        for row, game in zip(legal_actions(torch.from_numpy(hexgame.encode(games))), games):
            assert sorted(game.view(a) for a in row.nonzero()[:, 0].tolist()) == game.actions()


def test_illegal_actions_take_no_part_in_the_loss():
    _, target, legal, won = targets(positions(32))
    policy, win = torch.randn(target.shape), torch.randn(32)
    changed = torch.where(legal, policy, torch.randn(target.shape) * 1000).requires_grad_()
    expected, loss = losses(policy, win, target, legal, won), losses(changed, win, target, legal, won)
    assert loss == expected
    loss[0].backward()
    assert (changed.grad[~legal] == 0).all() and (changed.grad[legal] != 0).any() and changed.grad.isfinite().all()
    # The same by hand for one position.
    a = target[0].argmax()
    assert losses(policy[:1], win[:1], target[:1], legal[:1], won[:1])[0].item() == pytest.approx(
        -np.log(policy[0, a].exp().item() / policy[0][legal[0]].exp().sum().item()), abs=1e-4)


def test_quick_searches_teach_only_the_value():
    x, target, legal, won = targets(positions(32))
    weight = (torch.arange(32) % 4 == 0).float()
    policy, win = torch.randn(target.shape, requires_grad=True), torch.randn(32, requires_grad=True)
    full = weight == 1
    some = losses(policy, win, target, legal, won, weight)
    assert some[0].item() == pytest.approx(losses(policy[full], win[full], target[full], legal[full], won[full])[0].item(), abs=1e-5)
    assert some[1] == losses(policy, win, target, legal, won)[1]
    sum(some).backward()
    assert (policy.grad[~full] == 0).all() and (policy.grad[full] != 0).any(1).all() and (win.grad != 0).all()
    # A batch of nothing but quick searches leaves the policy outputs exactly as they are.
    net = scrambled()
    before, adam = copy.deepcopy(net), optimiser(net, weight_decay=0)
    loss = losses(*net(x), torch.zeros_like(target), legal, won, torch.zeros(32))
    assert loss[0] == 0
    sum(loss).backward()
    adam.step()
    for name in ("cells", "swap"):
        assert all(map(torch.equal, getattr(net, name).parameters(), getattr(before, name).parameters()))
    assert not torch.equal(net.win.weight, before.win.weight)


def test_only_weights_decay():
    net = scrambled()
    groups = optimiser(net, weight_decay=0.5).param_groups
    assert [g["weight_decay"] for g in groups] == [0.5, 0]
    assert sum(len(g["params"]) for g in groups) == len(list(net.parameters()))
    assert {id(m.weight) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))} == {id(p) for p in groups[0]["params"]}


@pytest.mark.parametrize("device", DEVICES)
def test_a_position_and_its_colour_mirror_get_the_same_answers(device):
    games = [g for g in positions(40) if g.history and not g.swap_legal]  # `from_bits` has no swap
    others, evaluate = [mirrored(g) for g in games], Evaluator(scrambled(), device=device)
    assert all(g.bits != h.bits for g, h in zip(games, others))
    a, b = evaluate(hexgame.encode(games)), evaluate(hexgame.encode(others))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    a, b = (search_positions(g, evaluate, 50)[1] for g in (games, others))
    # The search adds up the actions in another order for the mirror, so rounding may change a rare simulation.
    assert np.array_equal(a.network_value, b.network_value) and np.abs(a.value - b.value).max() < 0.01
    for row, (g, h) in enumerate(zip(games, others)):
        same = [h.view(g.view(action)) for action in g.actions()]
        assert np.abs(a.priors[row, g.actions()] - b.priors[row, same]).max() < 1e-6
        assert np.abs(a.visits[row, g.actions()].astype(int) - b.visits[row, same]).max() <= 2


def test_a_position_is_judged_by_itself():
    x = torch.from_numpy(hexgame.encode(positions(64)))
    net = scrambled(Shape()).double().eval()
    with torch.no_grad():
        policy, win = net(x.double())
        p, w = net(x[5:6].double())
        # In double precision, rounding is far below any real influence.
        assert (p - policy[5]).abs().max() < 1e-10 and (w - win[5]).abs().max() < 1e-10
        net.train()  # the test can see an influence
        assert (net(x.double())[0][5] - net(x[:32].double())[0][5]).abs().max() > 1e-3
    evaluate = Evaluator(scrambled(Shape()))
    (policy, values), (p, v) = evaluate(x.numpy()), evaluate(x[:7].numpy())
    assert np.abs(policy[:7] - p).max() < 0.02 and np.abs(values[:7] - v).max() < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_the_evaluator_returns_what_the_network_says(device):
    x, net = hexgame.encode(positions(50)), scrambled(Shape())
    with torch.no_grad():
        policy, win = net.eval()(torch.from_numpy(x))
    evaluate = Evaluator(copy.deepcopy(net), 64, device=device)
    evaluate.planes[:50], evaluate.planes[50:] = x, np.nan  # rows that were not asked for must not matter
    evaluate.submit(50)
    p, v = evaluate.wait()
    assert p.dtype == v.dtype == np.float32
    assert np.abs(p - policy.numpy()).max() < 0.02
    assert np.abs(v - (2 * torch.sigmoid(win) - 1).numpy()).max() < 0.01
    evaluate.net.train()
    with pytest.raises(RuntimeError, match="training"):
        evaluate.submit(50)


def test_save_and_load(tmp_path):
    net, path, x = scrambled(Shape(3, 24, 40)), tmp_path / "a.pt", hexgame.encode(positions(20))
    save(path, net, evaluations=12345)
    again, saved = load(path)
    assert again.shape == net.shape and saved["evaluations"] == 12345 and not again.training
    a, b = (Evaluator(n, device="cpu")(x) for n in (net, again))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    save(tmp_path / "b.pt", scrambled(Shape(3, 24, 40), seed=1))
    assert file_hash(path) == file_hash(path) != file_hash(tmp_path / "b.pt") and len(file_hash(path)) == 64
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pt", "b.pt"]


def test_weights_for_another_input_layout_are_refused(tmp_path, monkeypatch):
    save(tmp_path / "a.pt", scrambled())
    monkeypatch.setattr(network, "INPUT_VERSION", network.INPUT_VERSION + 1)
    with pytest.raises(ValueError, match="input layout"):
        load(tmp_path / "a.pt")


def test_the_input_layout_has_not_changed():
    # If this fails, planes.rs changed: raise INPUT_VERSION, then write the new number here.
    assert (network.INPUT_VERSION, zlib.crc32(hexgame.encode(positions(50)).tobytes())) == (1, 660399694)


@pytest.mark.parametrize("device", DEVICES)
def test_two_overlapping_groups_play_whole_games(device):
    net, count = scrambled(), 24
    searches = [hexgame.Search(positions(count, 5, seed), range(count)) for seed in (0, 1)]
    sides = [(s, Evaluator(net, s.max_batch, 5, device)) for s in searches]
    for s in searches:
        s.start(s.ready(), 20, noise=True)
    waiting = [0, 0]
    for _ in range(5000):
        for k, (s, evaluate) in enumerate(sides):
            if waiting[k]:
                s.deliver(*evaluate.wait())
            if len(slots := s.ready()):
                s.play(slots, s.results(slots).visits.argmax(1))
                s.start(s.ready(), 20, noise=True)
            if n := s.collect(evaluate.planes):
                evaluate.submit(n)
            waiting[k] = n
        if not any(waiting) and not any(len(s.ready()) for s in searches):
            break
    assert all(s.game(i).winner is not None for s in searches for i in range(count))
    # Overlapping must not have mixed up the groups: alone, a search gives the same.
    games = positions(count, 5)
    alone, evaluate = search_positions(games, Evaluator(net, device=device), 30)[1], Evaluator(net, count, 5, device)
    s, other = hexgame.Search(games, [0] * count), Evaluator(net, count, 5, device)
    s.start(s.ready(), 30, noise=False)
    while n := s.collect(evaluate.planes):
        evaluate.submit(n)
        other.planes[:] = 1
        other.submit(count)
        s.deliver(*evaluate.wait())
    assert np.array_equal(s.results(range(count)).visits, alone.visits)


def test_size_is_as_documented():
    assert parameters(Network()) == 1_138_371
