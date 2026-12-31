"""The harness for the course agents, tried with small agents that break the rules."""
import shutil
from collections import Counter

import numpy as np
import pytest

from hex_lab import tournament

AGENTS = {
    "Good": "return next(Move(x, y) for x in range(7) for y in range(7) if board.tiles[x][y].colour is None)",
    "Taken": "return next(Move(x, y) for x in range(7) for y in range(7) if board.tiles[x][y].colour is not None)",
    "Outside": "return Move(7, 0)",
    "Nothing": "return None",
    "Late_swap": "return Move(-1, -1)",
    "Raises": "raise ValueError",
    "Dies": "import os; os._exit(1)",
    "Slow": "import time; time.sleep(1); return next(Move(x, y) for x in range(7) for y in range(7) if board.tiles[x][y].colour is None)",
}


def uniform(planes):
    return np.zeros((len(planes), 50), np.float32), np.zeros(len(planes), np.float32)


@pytest.fixture
def project(tmp_path, monkeypatch):
    if not tournament.PROJECT.exists():
        pytest.skip("needs the old project")
    shutil.copytree(tournament.PROJECT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name, body in AGENTS.items():
        folder = tmp_path / "agents" / name
        folder.mkdir(parents=True)
        (folder / "cmd.txt").write_text(f"agents.{name}.Agent Agent")
        (folder / "Agent.py").write_text("from src.Move import Move\nclass Agent:\n    def __init__(self, colour): self.colour = colour\n"
                                         f"    def make_move(self, turn, board, last):\n        {body}\n")
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(tournament, "PROJECT", tmp_path)
    monkeypatch.setattr(tournament, "SIMULATIONS", 20)
    return tmp_path


OPENING = {"id": "test", "moves": [0, 48]}


@pytest.mark.parametrize("name, end", [("Taken", "illegal"), ("Outside", "illegal"), ("Nothing", "illegal"), ("Late_swap", "illegal"),
                                       ("Raises", "crash"), ("Dies", "crash")])
@pytest.mark.parametrize("first", [True, False])
def test_breaking_a_rule_loses(project, name, end, first):
    r = tournament.play((f"{name}|{first}", name, OPENING, first), uniform, project, tournament.Load())
    assert (r["end"], r["won"], r["ours_red"]) == (end, True, first)


def test_running_out_of_time_loses(project, monkeypatch):
    monkeypatch.setattr(tournament, "LIMIT", 0.5)
    r = tournament.play(("slow", "Slow", OPENING, False), uniform, project, tournament.Load())
    assert (r["end"], r["won"]) == ("timeout", True)


def test_a_legal_game_ends_with_a_connection(project):
    r = tournament.play(("good", "Good", None, True), uniform, project, tournament.Load())
    assert r["end"] == "connection" and r["illegal"] is None and r["turns"] == len(r["moves"])


def test_an_opponent_that_wins_gets_another_block():
    plan = lambda played: [g for g in tournament.schedule("final", played) if g[1] == "Group101" and g[2]]
    record = lambda games, lost=(): [{"id": g[0], "won": g[0] not in lost} for g in games]
    first = plan([])
    assert len(first) == 20
    assert len(plan(record(first))) == 20  # nothing lost, nothing more
    assert len(plan(record(first[:19], {first[0][0]}))) == 20  # only decided once the block is complete
    second = plan(record(first, {first[3][0]}))
    assert len(second) == 40 and second[:20] == first and second[20][2]["id"] == "7x7-final-0130"
    assert len(plan(record(second, {g[0] for g in second}))) == 40  # two blocks are the most
    used = Counter(g[2]["id"] for g in tournament.schedule("final", [{"id": g[0], "won": False} for g in tournament.schedule("final")]) if g[2])
    assert set(used.values()) == {2}


def test_the_plan():
    games = tournament.schedule("final")
    assert len({g[0] for g in games}) == len(games) == 380
    used = Counter(g[2]["id"] for g in games if g[2])
    assert len(used) == 150 and set(used.values()) == {2}  # no opening for two opponents, each from both sides
    first = {name: next(g[2]["id"] for g in games if g[1] == name) for name in ("Group12", "Group101", "Group123", "mirror")}
    assert first == {"Group12": "7x7-final-0110", "Group101": "7x7-final-0120", "Group123": "7x7-final-0170", "mirror": "7x7-final-0220"}
