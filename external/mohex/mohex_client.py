"""Client for MoHex 2.0 and its exact solver, running in Docker (see README.md).

Our coordinates: cell (row, col), both from 0. RED joins the top row to the
bottom row, BLUE joins the left column to the right column.
MoHex coordinates: column letter then row number from 1, so (r, c) is
"abcdefg"[c] + str(r + 1). MoHex's black joins top and bottom (our RED) and its
white joins left and right (our BLUE). check_client.py verifies all of this.

    with MoHex(playouts=1000) as m:
        m.set_size(7)
        m.play(RED, (3, 3))
        print(m.genmove(BLUE))          # (row, col)
        print(m.solve(grid, BLUE))      # RED or BLUE

A grid is a list of rows holding EMPTY (0), RED (1) or BLUE (2).
"""

import subprocess
import tempfile

EMPTY, RED, BLUE = 0, 1, 2
COLOUR = {RED: "black", BLUE: "white"}
IMAGE = "hex-mohex"


class MoHexError(RuntimeError):
    pass


def other(colour):
    return RED + BLUE - colour


def to_mohex(cell):
    row, col = cell
    return "abcdefghijklm"[col] + str(row + 1)


def from_mohex(name):
    return int(name[1:]) - 1, "abcdefghijklm".index(name[0].lower())


class MoHex:
    """One long-lived MoHex process. Not safe to share between threads."""

    def __init__(self, size=7, playouts=1000, threads=1, seed=1, solver="dfpn",
                 image=IMAGE):
        if solver not in ("dfpn", "dfs"):
            raise ValueError("solver must be 'dfpn' or 'dfs'")
        self.solver = solver
        # A file, not a pipe: nobody reads it unless MoHex dies, and a full
        # pipe would block.
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            ["docker", "run", "--rm", "-i", "--network", "none",
             "--cpus", str(threads), image, "--quiet", "--use-logfile", "0",
             "--seed", str(seed)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log)
        try:
            self.commands([
                "param_game allow_swap 0",
                # Strength from a fixed playout count, never from the clock.
                f"param_mohex max_games {playouts}",
                "param_mohex max_time 1000000",
                "param_mohex use_time_management 0",
                "param_mohex ponder 0",
                "param_mohex reuse_subtree 0",
                "param_mohex use_parallel_solver 0",
                # Default 1 made the same seed play different games.
                "param_mohex extend_unstable_search 0",
                f"param_mohex num_threads {threads}",
                f"param_dfpn threads {threads}",
                # With this on, dfs aborts on some 7x7 openings, such as g1.
                "param_dfs shrink_proofs 0",
            ])
            self.set_size(size)
        except BaseException:
            self.close()
            raise

    # --- talking to the process ---

    def commands(self, lines):
        """Send several commands at once and return their answers."""
        try:
            self.proc.stdin.write(("\n".join(lines) + "\n").encode("ascii"))
            self.proc.stdin.flush()
        except OSError as e:
            raise MoHexError("MoHex is not running (is Docker up?)") from e
        # Read every answer before raising, so the stream stays in step.
        answers = [self._read_answer() for _ in lines]
        for line, (ok, text) in zip(lines, answers):
            if not ok:
                raise MoHexError(f"{line!r} failed: {text}")
        return [text for _, text in answers]

    def command(self, line):
        return self.commands([line])[0]

    def _read_answer(self):
        lines = []
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                self.proc.wait(10)
                self.log.seek(0)
                raise MoHexError(
                    f"MoHex stopped, exit code {self.proc.returncode} (is Docker up "
                    "and the image built?): "
                    + self.log.read().decode("utf-8", "replace")[-2000:])
            line = raw.decode("ascii", "replace").rstrip("\r\n")
            if line:
                lines.append(line)
            elif lines:
                break
        text = "\n".join(lines)
        if text[0] not in "=?":
            raise MoHexError(f"unexpected output: {text!r}")
        return text[0] == "=", text[1:].strip()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"quit\n")
                self.proc.stdin.close()
                self.proc.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- playing ---

    def set_size(self, size):
        self.commands([f"boardsize {size}", "dfpn-clear-tt", "dfs-clear-tt"])
        self.size = size

    def clear(self):
        self.command("clear_board")

    def play(self, colour, cell):
        self.command(f"play {COLOUR[colour]} {to_mohex(cell)}")

    def set_position(self, grid):
        self._check(grid)
        self.commands(self._setup(grid))

    def genmove(self, colour):
        """MoHex's move as (row, col), also played on its board.

        None if the game was already over.
        """
        answer = self.command(f"genmove {COLOUR[colour]}")
        return None if answer.lower() == "resign" else from_mohex(answer)

    def winner(self):
        """Who has a finished chain on the current board, or None."""
        return self._score(self.command("final_score"))

    # --- solving ---

    def solve(self, grid, to_move):
        """The colour that wins with perfect play. Replaces the current board."""
        self._check(grid)
        lines = self._setup(grid)
        answers = self.commands(lines + ["final_score"])
        done = self._score(answers[-1])
        if done:
            return done
        answer = self.command(f"{self.solver}-solve-state {COLOUR[to_move]}")
        for colour, name in COLOUR.items():
            if answer.lower() == name:
                return colour
        raise MoHexError(f"no result from the solver: {answer!r}")

    def winning_moves(self, grid, to_move):
        """Every winning cell, found by solving the position after each move.

        MoHex's own "...-solver-find-winning" is not used: it skips moves it
        can prove are no better than another one, so its list is incomplete.
        """
        moves = []
        for r in range(self.size):
            for c in range(self.size):
                if grid[r][c] == EMPTY:
                    child = [list(row) for row in grid]
                    child[r][c] = to_move
                    if self.solve(child, other(to_move)) == to_move:
                        moves.append((r, c))
        return moves

    def clear_solver_memory(self):
        """Forget earlier results, for fair timing."""
        self.commands(["dfpn-clear-tt", "dfs-clear-tt"])

    # --- helpers ---

    def _check(self, grid):
        if len(grid) != self.size or any(len(row) != self.size for row in grid):
            raise ValueError(f"grid is not {self.size}x{self.size}")

    def _setup(self, grid):
        return ["clear_board"] + [
            f"play {COLOUR[v]} {to_mohex((r, c))}"
            for r, row in enumerate(grid) for c, v in enumerate(row) if v != EMPTY]

    @staticmethod
    def _score(text):
        return {"B+": RED, "W+": BLUE}.get(text)
