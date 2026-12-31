# MoHex 2.0 and its solver

MoHex is a strong Hex program from the University of Alberta. We use it as an
outside opponent, and its solver to find out who really wins a 7x7 position.
It runs in Docker. The source is the
[benzene CMake repository](https://github.com/cgao3/benzene-vanilla-cmake) at
commit `95614769bafc9850a3cc54974660bb1795db6086`, with no changes.

## Build and run

Start Docker Desktop, then from the project folder:

    docker build -t hex-mohex external/mohex
    docker run --rm -i hex-mohex

The build takes about a minute, plus downloads. The second command starts a
text session: type a command, get an answer starting with `=` (or `?` for an
error). For example:

    boardsize 7
    play black d4
    genmove white
    dfpn-solve-state black
    showboard
    quit

`dfpn-solve-state black` means "black is to move; who wins?". The image also
holds the Wolve player: `docker run --rm -i --entrypoint wolve hex-mohex`. It
was built, but not tested.

From Python 3.13, with no extra packages:

```python
from mohex_client import BLUE, EMPTY, RED, MoHex

grid = [[EMPTY] * 7 for _ in range(7)]
grid[1][1] = RED
with MoHex(playouts=1000) as m:
    print(m.solve(grid, BLUE))          # winner with perfect play: 1 = RED, 2 = BLUE
    print(m.winning_moves(grid, BLUE))  # every winning (row, col)
    m.set_position(grid)
    print(m.genmove(BLUE))              # MoHex's move, also played on its board
```

Any stone counts and either side to move are fine.

## Coordinates

| | Ours | MoHex |
|---|---|---|
| Joins top row and bottom row | RED | black |
| Joins left column and right column | BLUE | white |
| Cell (row, col), from 0 | (2, 0) | `a3`: letter is the column, number is the row from 1 |

The six neighbours of a cell are the same in both. `python check_client.py`
checks this with straight lines, 400 winning chains that use all 120 neighbour
pairs (and break when a stone is removed), and 300 full boards.

## Strength from fixed work, not time

The client sets these; use the same ones in a hand-typed session:

    param_game allow_swap 0
    param_mohex max_games 1000
    param_mohex max_time 1000000
    param_mohex use_time_management 0
    param_mohex ponder 0
    param_mohex reuse_subtree 0
    param_mohex use_parallel_solver 0
    param_mohex extend_unstable_search 0
    param_mohex num_threads 1

`max_games` is the playout limit, and the number to report. MoHex stops earlier
when more playouts cannot change its choice. Things to know:

- **It plays the same game every time.** From two openings, eight different
  seeds gave eight identical games. A match needs many different openings;
  changing the seed gives no new games.
- The playout count is not its only strength. Before searching it looks for
  forced connections, and plays at once if it can prove the result.
- It is not perfect. After a first stone on (1, 1) the only winning reply is
  (2, 4). MoHex missed it with up to 10,000 playouts and found it with 100,000.
- Keep one thread. Results with more threads were not tested.

## Solver

`dfpn` is the default. `MoHex(solver="dfs")` uses a second, slower solver, which
is useful as a cross-check. The client turns off its `shrink_proofs` option:
with it on, the program aborts on some positions, such as a first stone on `g1`.

MoHex's own `dfpn-solver-find-winning` skips moves it knows are no better than
another one, so its list can miss winning moves. `winning_moves` solves the
position after every move instead, and is complete.

`first_stones_7x7.json` has the winner after each of the 49 first stones: RED
wins 27, BLUE 22. All 49 equal Figure 10 of Hayward et al. 2003,
[Solving 7x7 Hex](https://staff.ru.is/yngvi/pdf/HaywardBJKPR03.pdf). Both
solvers agree, and the results are the same when the board is turned 180
degrees. `python check_client.py openings` makes the file again (about 4
minutes, 7 CPU threads).

## Measured speed

One thread, solver memory emptied before each position, 20 random positions
each, RED to move. Run `python check_client.py speed` to repeat.

| Stones | Median | Mean | Worst |
|---:|---:|---:|---:|
| 2 | 0.05 s | 1.3 s | 17 s |
| 8 | 0.008 s | 0.015 s | 0.11 s |
| 16 | 0.007 s | 0.008 s | 0.010 s |

Random positions are often lopsided, so positions from real games may take
longer. The 49 first stones are harder: about 3 s on average, 20 s at worst.

A move by MoHex after one stone took about 0.2 s with 100 or 1,000 playouts,
0.4 s with 10,000 and 2 s with 100,000. Starting the container takes extra time.
