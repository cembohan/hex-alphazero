import hashlib

import pytest

import hexgame
from hex_lab import openings

# The opening files are frozen: every rating depends on them. If this fails, restore them from git. The one exception:
# when 7x7-final.jsonl has just been made, add its hash here.
FROZEN = {
    "7x7-dev.jsonl": "5b87ebc2004472aab2823275dfeb12255b4d23d318c7e2876d9d3d35a98442d6",
    "7x7-final.jsonl": "de6fa6e69de78fd819db2fb1b3fca34d5b220fb4a2da8c12e8fa9aa809cea67a",
    "9x9-dev.jsonl": "dfe82acb3d51749688ca946f5317803263638ae3e951daccad26886a93bb28ee",
    "9x9-final.jsonl": "fc17b7e487e7fc36090e60721b934ce67a8be964e26959fbba6381508f3fbba6",
}


needs_final = pytest.mark.skipif(not openings.path(7, "final").exists(), reason="the final openings are not made yet")


def test_files_are_unchanged():
    assert {p.name for p in openings.FOLDER.iterdir()} == set(FROZEN)
    for name, expected in FROZEN.items():
        assert hashlib.sha256((openings.FOLDER / name).read_bytes()).hexdigest() == expected, name


@pytest.mark.parametrize("sets", [["dev"], pytest.param(["dev", "final"], marks=needs_final)])
def test_openings_are_legal_unfinished_and_all_different(sets):
    keys, ids, movers = set(), set(), set()
    for which in sets:
        count = openings.SIZES[which]
        book = openings.load(7, which, allow_final=True)
        assert len(book) == count
        for o in book:
            game = openings.start(7, o["moves"])
            assert game.winner is None and len(o["moves"]) in openings.STONES
            assert o["to_move"] == ("red" if game.red_to_move else "blue")
            for player, games in (("g8-1000", 40), ("g8-10000", 32)):
                stats = o["side_to_move"][player]
                assert stats["games"] == games and 0.35 <= stats["wins"] / games <= 0.65
            keys.add(game.key)
            ids.add(o["id"])
            movers.add(o["to_move"])
    # No repeats, turned boards or colour mirrors, within a set or between dev and final.
    assert len(keys) == len(ids) == sum(openings.SIZES[s] for s in sets) and movers == {"red", "blue"}


@needs_final
def test_reserved_holds_both_sets():
    books = [openings.load(7, which, allow_final=True) for which in openings.SIZES]
    assert openings.reserved(7) == {openings.start(7, o["moves"]).key for book in books for o in book}


def test_reserved_refuses_while_a_set_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(openings, "FOLDER", tmp_path)
    (tmp_path / "7x7-dev.jsonl").write_text("")
    with pytest.raises(FileNotFoundError, match="7x7-final"):
        openings.reserved(7)


def test_making_the_sets_in_steps_or_at_once_gives_the_same(tmp_path, monkeypatch):
    def judge(job):  # a quick stand-in for the filter
        size, number, moves = job
        return {"number": number, "moves": moves, "to_move": "red", "value": 0.5, "weak": [20, 40], "strong": [16, 32],
                "stopped": "kept" if number % 3 else "value"}

    class Pool:
        map = map
        __init__ = __exit__ = lambda self, *args: None
        __enter__ = lambda self: self

    monkeypatch.setattr(openings, "judge", judge)
    monkeypatch.setattr(openings, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(openings, "SIZES", {"dev": 50, "final": 100})
    files = {}
    for name, steps in (("once", [["dev", "final"]]), ("steps", [["dev"], ["dev", "final"]])):
        monkeypatch.setattr(openings, "FOLDER", tmp_path / name / "openings")
        for sets in steps:
            openings.make(7, 1, sets)
        files[name] = [openings.path(7, which).read_bytes() for which in openings.SIZES]
    assert files["once"] == files["steps"] and [f.count(b"\n") for f in files["once"]] == [50, 100]


def test_final_openings_need_permission():
    with pytest.raises(PermissionError):
        openings.load(7, "final")


def test_keys_catch_a_self_play_position():
    """Also when it is turned or mirrored, and in a game that is played with the swap rule."""
    keys = {openings.start(7, o["moves"]).key for o in openings.load(7)}
    moves = openings.load(7)[0]["moves"]
    turned, mirrored = [48 - m for m in moves], [m % 7 * 7 + m // 7 for m in moves]
    for same in (moves, turned):
        game = hexgame.Game(7, True)
        for m in same:
            game.play(m)
        assert game.key in keys
    red, blue = (sum(1 << m for m in mirrored[i::2]) for i in (0, 1))
    assert hexgame.Game.from_bits(7, blue, red, len(moves) % 2 == 1).key in keys


def test_wins_are_counted_for_the_side_to_move():
    # Red needs only cell 45 to connect, and Blue has no threat. g8 always takes a win.
    red, blue = [7 * r + 3 for r in range(6)], [0, 6, 14, 20, 28, 34]
    moves = [m for pair in zip(red, blue) for m in pair]
    assert openings.wins(7, moves, 10, range(3)) == 3
    # Blue to move, with red threats on two cells: it can block only one.
    moves = [3, 0, 10, 6, 17, 13, 24, 20, 31, 27, 38]
    assert openings.start(7, moves).red_to_move is False
    assert openings.wins(7, moves, 10, range(3)) == 0
