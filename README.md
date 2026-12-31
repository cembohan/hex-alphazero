# hex-alphazero

AlphaZero for the board game [Hex](https://en.wikipedia.org/wiki/Hex_(board_game)), trained from scratch on one home graphics card. It learns only from games against itself: no human games, no Hex strategy, only the rules.

![The web app](docs/images/interface.png)

This is a student project without a budget. It started in a multi-agent systems course. The first version, all in Python, is [hex_game_MCTS](https://github.com/cembohan/hex_game_MCTS); this one is a full rewrite with a Rust engine.

## Results on 7x7
| | |
|---|---|
| Against ten agents by other student teams | **250 of 260 games won (96.2%)** |
| With the swap rule, against four of them | 80 of 80 won |
| Swap decision after each of the 25 different first stones | 25 correct, checked against the exact solution |
| Training | 2.2 hours on an RTX 3060 Ti |
| Speed | about 106,000 positions per second (first version: about 1,600) |

All of this comes from one training run. The opponents are course projects, not top Hex programs, so it says nothing about how close to perfect play the agent is.

![Elo during training](docs/images/elo.png)

*AB is alpha-beta search with its depth. After about 10,000 steps the agent wins nearly every game, so the flat line does not show that it stopped learning.*

## How it works
- **Rules and search in Rust** (`crates/`): bitboards, tree search for 2,048 games at once, and Python bindings. While the graphics card evaluates one half of the games, the processor searches the other half.
- **Network in PyTorch** (`hex_lab/network.py`): 6 residual blocks, 96 channels, 1.14 million parameters. Nothing in it depends on the board size, so the same weights run on 3x3 to 11x11.
- **The swap rule is learned.** Swapping is an ordinary move for the search, without a rule or a threshold.
- **Strength is measured against opponents that never change**, from balanced openings that training never starts from.

More in [docs/TRAINING.md](docs/TRAINING.md) and [docs/MEASUREMENT.md](docs/MEASUREMENT.md).

## Install
Made and tested on Windows 11 with Python 3.13 and an NVIDIA card. Some parts use Windows functions, so it does not run on Linux or macOS as it is. You need [Rust](https://rustup.rs).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
maturin develop --release -m crates/hex-py/Cargo.toml
```

## Play against it
The trained 7x7 network is included.

```powershell
python -m hex_lab.play --runs weights
```

Then open http://localhost:5000.

## Train your own
Training rates itself against fixed opponents, so their games come first (about 30 minutes, once):

```powershell
python -m hex_lab.ladder
python -m hex_lab.train --name run1 --evaluations 1e9 --seed 1
python -m hex_lab.view
```

Ctrl+C saves and stops, and `--resume` goes on. Add `--set rate_every=0` to train without ratings and without the ladder.

## Tests
```powershell
cargo test --release
python -m pytest
```

Tests that need the first version's networks are skipped.

## Credits
- The method is AlphaZero (Silver et al., 2018), with ideas from [KataGo](https://arxiv.org/abs/1902.10565).
- `g8`, one of the fixed opponents, follows the algorithm of an agent by another team of the course.
- [MoHex](https://github.com/cgao3/benzene-vanilla-cmake) (University of Alberta) gave the exact solution of the 7x7 first stones. `external/mohex` only holds our files to run it.

## Licence
[MIT](LICENSE)
