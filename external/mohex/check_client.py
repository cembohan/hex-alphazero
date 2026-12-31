"""Checks mohex_client.py against rules written independently here.

python check_client.py            coordinates, wins, solver vs brute force
python check_client.py openings   49 first stones, writes first_stones_7x7.json
python check_client.py speed      seconds per solved position
"""

import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mohex_client import BLUE, EMPTY, RED, MoHex, from_mohex, other, to_mohex

N = 7
WORKERS = 7  # MoHex processes at once, one thread each, for "openings"
NEIGHBOURS = [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1)]
CELLS = [(r, c) for r in range(N) for c in range(N)]

# Hayward et al. 2003, Figure 10. Rows are the paper's numbers 1-7, columns its
# letters A-G. W: the player who placed the first stone (joining the number-1
# side to the number-7 side) wins; o: the opponent wins.
PAPER = ["ooooooW", "ooWoWWW", "oWWWWWo", "WWWWWWW", "oWWWWWo", "WWWoWoo", "Woooooo"]


def near(cell):
    for dr, dc in NEIGHBOURS:
        r, c = cell[0] + dr, cell[1] + dc
        if 0 <= r < N and 0 <= c < N:
            yield r, c


def wins(grid, colour):
    axis = 0 if colour == RED else 1
    todo = [x for x in CELLS if x[axis] == 0 and grid[x[0]][x[1]] == colour]
    seen = set(todo)
    while todo:
        x = todo.pop()
        if x[axis] == N - 1:
            return True
        for y in near(x):
            if y not in seen and grid[y[0]][y[1]] == colour:
                seen.add(y)
                todo.append(y)
    return False


def winner(grid):
    return RED if wins(grid, RED) else BLUE if wins(grid, BLUE) else None


def empty():
    return [[EMPTY] * N for _ in range(N)]


def random_position(rng, red, blue):
    """Random unfinished position with these stone counts."""
    while True:
        grid = empty()
        for i, (r, c) in enumerate(rng.sample(CELLS, red + blue)):
            grid[r][c] = RED if i < red else BLUE
        if winner(grid) is None:
            return grid


def random_chain(rng, colour):
    """Random winning chain in which every stone is needed."""
    axis = 0 if colour == RED else 1
    while True:
        path = [(0, rng.randrange(N)) if axis == 0 else (rng.randrange(N), 0)]
        while path[-1][axis] != N - 1:
            steps = [y for y in near(path[-1]) if y[axis] > 0
                     and not any(y == p or y in near(p) for p in path[:-1])
                     and y != path[-1]]
            if not steps:
                break
            path.append(rng.choice(steps))
        else:
            return path


BIT = {x: 1 << i for i, x in enumerate(CELLS)}
NEAR = {BIT[x]: sum(BIT[y] for y in near(x)) for x in CELLS}
START = {RED: sum(BIT[0, i] for i in range(N)), BLUE: sum(BIT[i, 0] for i in range(N))}
END = {RED: sum(BIT[N - 1, i] for i in range(N)), BLUE: sum(BIT[i, N - 1] for i in range(N))}


def joined(stones, colour):
    todo = stones & START[colour]
    seen = todo
    while todo:
        x = todo & -todo
        if x & END[colour]:
            return True
        new = NEAR[x] & stones & ~seen
        seen |= new
        todo = (todo ^ x) | new
    return False


def brute_force(grid, to_move):
    """Plain full search with a table: only for few empty cells."""
    memo = {}

    def mover_wins(mine, theirs, colour):
        """The side to move has not lost yet when this is called."""
        key = mine, theirs
        if key not in memo:
            memo[key] = False
            empties = FULL & ~(mine | theirs)
            while empties:
                x = empties & -empties
                empties ^= x
                if joined(mine | x, colour) or not mover_wins(theirs, mine | x, other(colour)):
                    memo[key] = True
                    break
        return memo[key]

    FULL = (1 << N * N) - 1
    stones = {k: sum(BIT[r, c] for r, c in CELLS if grid[r][c] == k) for k in (RED, BLUE)}
    done = winner(grid)
    if done:
        return done
    won = mover_wins(stones[to_move], stones[other(to_move)], to_move)
    return to_move if won else other(to_move)


def check():
    rng = random.Random(1)
    with MoHex() as m, MoHex(solver="dfs") as dfs:
        assert all(from_mohex(to_mohex(x)) == x for x in CELLS)

        # Straight lines: which colour joins which sides, letter against number.
        for i in range(N):
            for colour in (RED, BLUE):
                for down in (True, False):
                    grid = empty()
                    for j in range(N):
                        r, c = (j, i) if down else (i, j)
                        grid[r][c] = colour
                    m.set_position(grid)
                    assert m.winner() == (colour if down == (colour == RED) else None)
        print("28 straight lines: ok")

        # Chains where every stone matters: neighbours and non-neighbours.
        steps = set()
        broken = 0
        for i in range(400):
            colour = RED if i % 2 else BLUE
            path = random_chain(rng, colour)
            steps |= {frozenset(p) for p in zip(path, path[1:])}
            grid = empty()
            for r, c in path:
                grid[r][c] = colour
            m.set_position(grid)
            assert m.winner() == colour
            r, c = rng.choice(path)
            grid[r][c] = EMPTY
            assert winner(grid) is None
            m.set_position(grid)
            assert m.winner() is None
            broken += 1
        total = sum(len(list(near(x))) for x in CELLS) // 2
        print(f"400 winning chains, {broken} with a stone removed: ok; "
              f"used {len(steps)} of {total} neighbour pairs")

        for i in range(300):
            stones = [RED] * 25 + [BLUE] * 24
            rng.shuffle(stones)
            grid = [stones[r * N:r * N + N] for r in range(N)]
            m.set_position(grid)
            assert m.winner() == winner(grid)
        print("300 random full boards: ok")

        # Solver against plain search, including unequal stone counts.
        seen = {RED: 0, BLUE: 0}
        for i in range(60):
            red = rng.randint(16, 21)
            grid = random_position(rng, red, 37 - red)
            for to_move in (RED, BLUE):
                truth = brute_force(grid, to_move)
                seen[truth] += 1
                assert m.solve(grid, to_move) == truth, (grid, to_move)
                assert dfs.solve(grid, to_move) == truth, (grid, to_move)
                if i < 15:
                    expected = []
                    for r, c in CELLS:
                        if grid[r][c] == EMPTY:
                            grid[r][c] = to_move
                            if brute_force(grid, other(to_move)) == to_move:
                                expected.append((r, c))
                            grid[r][c] = EMPTY
                    assert m.winning_moves(grid, to_move) == expected
        print(f"120 solved 37-stone positions, both solvers, against brute force: ok "
              f"(RED wins {seen[RED]}, BLUE {seen[BLUE]}); winning_moves ok on 30")

        # The two solvers against each other on emptier, uneven positions.
        for i in range(30):
            red, blue = rng.randint(4, 10), rng.randint(4, 10)
            grid = random_position(rng, red, blue)
            to_move = rng.choice((RED, BLUE))
            assert m.solve(grid, to_move) == dfs.solve(grid, to_move), (grid, to_move)
        print("30 positions with 8-20 stones, dfpn against dfs: ok")

        # A whole game by genmove; every move must be legal and the game must end.
        grid, colour = empty(), RED
        m.clear()
        while winner(grid) is None:
            r, c = m.genmove(colour)
            assert grid[r][c] == EMPTY
            grid[r][c] = colour
            colour = other(colour)
        assert m.winner() == winner(grid)
        assert m.genmove(colour) is None
        print(f"self-play game by genmove: ok, winner {winner(grid)} "
              f"after {sum(v != EMPTY for row in grid for v in row)} stones")


def openings():
    results, seconds = {}, {}
    for solver in ("dfpn", "dfs"):

        def solve_some(cells):
            with MoHex(solver=solver) as m:
                for r, c in cells:
                    m.clear_solver_memory()
                    grid = empty()
                    grid[r][c] = RED
                    start = time.perf_counter()
                    results[solver][r][c] = m.solve(grid, BLUE)
                    seconds[solver, r, c] = time.perf_counter() - start

        results[solver] = [[0] * N for _ in range(N)]
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(solve_some, [CELLS[i::WORKERS] for i in range(WORKERS)]))
        times = [seconds[solver, r, c] for r, c in CELLS]
        print(f"{solver}: {sum(times):.0f} s of solving for all 49, "
              f"slowest {max(times):.1f} s", flush=True)
    ours = results["dfpn"]
    paper = [[RED if x == "W" else BLUE for x in row] for row in PAPER]
    for row in ours:
        print(" ".join("RED " if v == RED else "BLUE" for v in row))
    same = sum(ours[r][c] == paper[r][c] for r, c in CELLS)
    symmetric = all(ours[r][c] == ours[N - 1 - r][N - 1 - c] for r, c in CELLS)
    print("dfpn equals dfs:", ours == results["dfs"])
    print(f"equal to the paper: {same} of 49")
    print("180-degree symmetric:", symmetric)
    if not (ours == results["dfs"] and same == 49 and symmetric):
        sys.exit("not saved: the checks disagree")
    name = {RED: "RED", BLUE: "BLUE"}
    data = {
        "board": "7x7, no swap; RED joins top and bottom, BLUE joins left and right",
        "meaning": "RED has placed one stone at (row, col), counted from 0; BLUE is to "
                   "move; winner is with perfect play",
        "solver": "MoHex dfpn-solve-state, same answers from dfs-solve-state",
        "compared_with": "Hayward et al. 2003, Solving 7x7 Hex, Figure 10: 49 of 49 equal",
        "red_wins": sum(v == RED for row in ours for v in row),
        "results": [{"row": r, "col": c, "winner": name[ours[r][c]],
                     "dfpn_seconds": round(seconds["dfpn", r, c], 3)} for r, c in CELLS],
    }
    Path(__file__).with_name("first_stones_7x7.json").write_text(
        json.dumps(data, indent=1) + "\n", encoding="utf-8")


def speed():
    rng = random.Random(2)
    for solver in ("dfpn", "dfs"):
        with MoHex(solver=solver) as m:
            for stones in (2, 8, 16):
                times = []
                for _ in range(20):
                    grid = random_position(rng, stones // 2, stones // 2)
                    m.clear_solver_memory()
                    start = time.perf_counter()
                    m.solve(grid, RED)
                    times.append(time.perf_counter() - start)
                print(f"{solver} {stones:2} stones: median {statistics.median(times):.3f} s, "
                      f"mean {statistics.mean(times):.3f}, worst {max(times):.3f}", flush=True)
    for playouts in (100, 1000, 10000):
        with MoHex(playouts=playouts) as m:
            times = []
            for _ in range(10):
                # One stone: with more, MoHex often sees the result without searching.
                m.set_position(random_position(rng, 1, 0))
                start = time.perf_counter()
                m.genmove(BLUE)
                times.append(time.perf_counter() - start)
            print(f"genmove {playouts} playouts, 1 stone: median "
                  f"{statistics.median(times):.3f} s, worst {max(times):.3f}", flush=True)


if __name__ == "__main__":
    {"check": check, "openings": openings, "speed": speed}[
        sys.argv[1] if len(sys.argv) > 1 else "check"]()
