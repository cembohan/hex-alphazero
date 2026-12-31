"""The old network behind our search, against the old project's own code. Needs its checkpoints (HEX_OLD_CHECKPOINTS)."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import hexgame
import numpy as np
import pytest
import torch

from hex_lab import old_network
from hex_lab.network import Evaluator
from hex_lab.old_network import EPOCHS, FOLDER, load_old, old_checkpoint, old_input
from hex_lab.search import search_positions

pytestmark = pytest.mark.skipif(not old_checkpoint(233).exists(), reason="needs the old checkpoints")
COUNT = 1500


def random_games(count, seed=0):
    """Unfinished games of every length: some with swap legal now, and some where it was used."""
    rng, games = random.Random(seed), []
    while len(games) < count:
        game, i = hexgame.Game(7), len(games)
        length = 1 if i % 10 == 0 else rng.randrange(45)
        while game.winner is None and len(game.history) < length:
            swap = game.swap_legal and i % 3 == 0
            game.play(49 if swap else rng.choice(game.actions()))
        if game.winner is None:
            games.append(game)
    return games


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """(games, planes, what the old code says about them)."""
    folder, games = tmp_path_factory.mktemp("old"), random_games(COUNT)
    (folder / "games.json").write_text(json.dumps([g.history for g in games]))
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("old_code.py")), str(FOLDER.parents[2]), str(old_checkpoint(233)),
                    str(folder / "games.json"), str(folder / "out.npz")], check=True, cwd=folder, stdout=subprocess.DEVNULL,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    return games, hexgame.encode(games), dict(np.load(folder / "out.npz"))


def differences(old, evaluate):
    """Largest differences of policy logits and values, after bringing the old policy into our view action by action."""
    games, planes, said = old
    policy, values = evaluate(planes)
    ours = np.stack([row[[g.view(a) for a in range(50)]] for row, g in zip(policy, games)])
    return np.abs(ours - said["policy"]).max(), np.abs(values - said["value"]).max()


def test_the_positions_cover_everything(old):
    games, _, said = old
    assert said["red"].tolist() == [g.red_to_move for g in games]
    assert 0.3 < said["red"].mean() < 0.7
    assert sum(g.swap_legal for g in games) > 100 and sum(49 in g.history for g in games) > 100
    assert sum(g.history[1:] == [49] for g in games) > 0  # right after a swap: one red stone, BLUE to move
    assert len({len(g.history) for g in games}) > 30
    assert said["value"].std() > 0.3 and said["policy"].std() > 1


def test_the_input_is_the_old_encoders(old):
    _, planes, said = old
    x, blue = old_input(torch.from_numpy(planes))
    assert np.array_equal(x.numpy(), said["inputs"]) and np.array_equal(blue.numpy(), ~said["red"])
    assert set(np.unique(said["inputs"][:, 2])) == {-1, 0, 1}


@pytest.mark.parametrize("device, policy, value", [
    ("cpu", 2e-4, 2e-5), pytest.param("cuda", 0.15, 0.03, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_the_answers_are_the_old_networks(old, device, policy, value):
    p, v = differences(old, Evaluator(load_old(), device=device))
    print(f"{device}: largest difference in {COUNT} positions: policy logits {p:.2g}, value {v:.2g}")
    assert p < policy and v < value


@pytest.mark.parametrize("mistake", ["nothing mirrored", "only the policy not mirrored", "value for the opponent", "swap plane 0"])
def test_a_mistake_would_be_noticed(old, mistake, monkeypatch):
    net = load_old()
    if mistake == "value for the opponent":
        play = net.play
        net.play = lambda planes: (play(planes)[0], -play(planes)[1])
    elif mistake == "swap plane 0":
        convert = old_network.old_input
        monkeypatch.setattr(old_network, "old_input", lambda x: (lambda y, blue: (y.clamp(min=0), blue))(*convert(x)))
    else:
        mirror, stones = old_network._mirror, iter([True, True] if "only" in mistake else [])
        monkeypatch.setattr(old_network, "_mirror", lambda boards, blue: mirror(boards, blue) if next(stones, False) else boards)
    p, v = differences(old, Evaluator(net))
    print(f"{mistake}: policy logits {p:.2g}, value {v:.2g}")
    assert v > 0.5 if "value" in mistake else p > 1


def test_impossible_positions_are_refused():
    for red, blue, red_to_move in [(0b11, 0, False), (0b11, 0, True), (0b1, 0, True)]:
        planes = hexgame.encode([hexgame.Game.from_bits(7, red, blue, red_to_move)])
        with pytest.raises(ValueError, match="alternate"):
            Evaluator(load_old(10), device="cpu")(planes)
    with pytest.raises(ValueError, match="7x7"):
        Evaluator(load_old(10), device="cpu")(hexgame.encode([hexgame.Game(5)]))


def test_if_blue_began_it_plays_the_colour_mirror():
    # Our planes can't tell these apart, and they are the same game.
    planes = [hexgame.encode([hexgame.Game.from_bits(7, *stones)]) for stones in [(1 << 1, 0, False), (0, 1 << 7, True)]]
    assert np.array_equal(*planes)


def test_every_checkpoint_says_its_own_epoch():
    weights = {load_old(e).model.startBlock[0].weight.detach().numpy().tobytes() for e in EPOCHS}  # checks epoch and board size
    assert len(weights) == len(EPOCHS) == 24


def test_it_wins_against_random_play_with_the_search():
    evaluate, rng, pool = Evaluator(load_old()), random.Random(0), hexgame.Pool(4)
    games, ours = [hexgame.Game(7) for _ in range(40)], [i % 2 for i in range(40)]
    while playing := [i for i, g in enumerate(games) if g.winner is None]:
        mine = [i for i in playing if games[i].to_act == ours[i]]
        if mine:
            for i, action in zip(mine, search_positions([games[i] for i in mine], evaluate, 25, pool=pool)[0]):
                games[i].play(action)
        for i in set(playing) - set(mine):
            games[i].play(rng.choice(games[i].actions()))
    assert sum(g.winner == o for g, o in zip(games, ours)) == 40
