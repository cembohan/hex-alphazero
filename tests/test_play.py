import time

import hexgame
import pytest

from hex_lab import network, old_network, play
from hex_lab.network import Network, Shape


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(old_network, "FOLDER", tmp_path / "none")
    folder = tmp_path / "runs" / "a" / "checkpoints"
    folder.mkdir(parents=True)
    for steps in (5000, 10000):
        network.save(folder / f"step-{steps:07}-s1.pt", Network(Shape(1, 8, 8)), size=7)
    client = play.create_app(tmp_path / "runs", tmp_path / "matches").test_client()
    yield client
    start(client, "human", "human")  # stops what the test left running
    client.post("/match/stop")


def start(client, red, blue, **more):
    return client.post("/start", json={"players": [red, blue], "simulations": [8, 8], "temperature": 0, **more})


def wait(client, until, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        state = client.get("/state").get_json()
        assert state["error"] is None
        if until(state):
            return state
        time.sleep(0.01)
    raise TimeoutError(state)


def over(state):
    return state["winner"] is not None


def test_lists_the_checkpoints_newest_first(client):
    players = client.get("/players").get_json()
    assert [p["label"] for p in players if p["network"]] == ["a: 10,000 steps", "a: 5,000 steps"]
    assert players[0]["key"] == "human" and "g8-10000" in [p["key"] for p in players]


@pytest.mark.parametrize("blue", ["runs/a/step-0010000-s1.pt", "g8-100", "ab-d2", "random"])
@pytest.mark.parametrize("more", [{}, {"start": "opening"}, {"temperature": 1}])
def test_two_bots_finish_a_legal_game(client, blue, more):
    assert start(client, "runs/a/step-0005000-s1.pt", blue, **more).status_code == 200
    state = wait(client, over)
    game = hexgame.Game(7, "start" not in more)
    for action in state["moves"]:
        game.play(action)
    assert game.winner == state["winner"] and len(state["chances"]) == len(state["moves"])
    for i, chance in enumerate(state["chances"]):
        is_network = i >= state["opening"] and (i % 2 == 0 or blue.startswith("runs"))
        assert (0 <= chance <= 1) if is_network else chance is None


def test_a_human_can_swap_and_only_make_legal_moves(client):
    number = start(client, "human", "human").get_json()["number"]
    move = lambda action, number=number: client.post("/move", json={"number": number, "action": action}).status_code
    turn = lambda n: wait(client, lambda s: s["waiting"] and len(s["moves"]) == n)
    turn(0)
    assert move(49) == move(-1) == move(None) == move("3") == move(0, number - 1) == 400
    assert move(24) == 200
    assert turn(1)["swap_legal"]
    assert move(24) == 400 and move(49) == 200
    assert not turn(2)["swap_legal"]
    # Player 0 is blue now, and player 1 finishes the red column 3.
    for n, action in enumerate([0, 3, 1, 10, 2, 17, 7, 31, 8, 38, 9, 45], 2):
        turn(n)
        assert move(action) == 200
    assert wait(client, over)["winner"] == 1
    assert move(20) == 400


def test_a_new_game_replaces_the_old_one(client):
    first = start(client, "human", "random").get_json()["number"]
    assert start(client, "random", "human").get_json()["number"] == first + 1
    assert len(wait(client, lambda s: s["waiting"])["moves"]) == 1


def test_refuses_nonsense(client):
    assert start(client, "human", "runs/../secret.pt").status_code == 400
    assert start(client, "human", "random", simulations=[0, 8]).status_code == 400
    assert start(client, "human", "random", temperature=5).status_code == 400
    assert client.get("/state").get_json() is None


def start_match(client, a, b, simulations=(4, 4)):
    return client.post("/match", json={"players": [a, b], "simulations": simulations})


def wait_match(client, until, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        state = client.get("/match").get_json()
        assert state["error"] is None
        if until(state):
            return state
        time.sleep(0.01)
    raise TimeoutError(state)


NETWORK = "runs/a/step-0005000-s1.pt"


@pytest.mark.parametrize("a, b", [(NETWORK, "runs/a/step-0010000-s1.pt"), (NETWORK, "random"), ("ab-d1", "random")])
def test_a_match_counts_every_game(client, a, b):
    assert start_match(client, a, b).status_code == 200
    state = wait_match(client, lambda s: s["finished"])
    assert sum(state["wins"]) == state["games"] == 100
    if a == "ab-d1":
        assert state["wins"][0] > 90  # the wins go to the right player


def test_a_match_can_be_stopped_and_replaced(client):
    first = start_match(client, "g8-100000", "ab-d8").get_json()["number"]
    client.post("/match/stop")
    state = wait_match(client, lambda s: s["finished"])
    assert state["stopped"] and sum(state["wins"]) < 100
    assert start_match(client, "ab-d1", "random").get_json()["number"] == first + 1


def test_a_match_needs_two_different_computers(client):
    assert start_match(client, "human", "random").status_code == 400
    assert start_match(client, NETWORK, NETWORK).status_code == 400
    assert start_match(client, NETWORK, NETWORK, (4, 5)).status_code == 200
