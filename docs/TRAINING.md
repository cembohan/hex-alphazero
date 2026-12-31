# Training

The network learns only from games against itself. Code: `hex_lab/train.py` (the loop), `selfplay.py`, `window.py`, `rate.py`.

## Commands
Start a terminal with `. .\activate.ps1`, then:

| What | Command |
|---|---|
| **Start a run** | `python -m hex_lab.train --name run1 --evaluations 1e9 --seed 1` |
| **Stop** | **Ctrl+C once**, then wait for "Saved." |
| **Go on** | `python -m hex_lab.train --name run1 --resume` |
| Watch | `python -m hex_lab.view`, then open http://localhost:6007 |
| Play against a network, or watch two players meet | `python -m hex_lab.play`, then open http://localhost:5000 |
| Another seed later | `python -m hex_lab.train --name run2 --evaluations 1e9 --seed 2` |
| Short trial that stops by itself | add `--minutes 30` |
| Other settings | add `--set full_share=0.5 games=512` |
| Length in training steps | `--steps 50000` instead of `--evaluations`. The learning rate then drops at 60% and 85% of the steps |
| Pause at a step | add `--stop-steps 20000`. It keeps and rates the network there; `--resume` goes on |
| Start from an earlier network, any board size | `--init-from runs/run1/checkpoints/<file>.pt --set size=9` |
| Several runs, one after another | `python -m hex_lab.sweep my-runs.toml`, with `--show` to see what is done |
| Networks of two runs against each other | `python -m hex_lab.compare runs/p2-9x9/<a> runs/p2-9x9/<b> --at 5000:10000` |
| Runs in a folder of their own | `--runs runs/p2-9x9` for training, rating and `hex_lab.view` (there with its own `--port`) |

`--init-from` takes only the network. Optimiser, games, counters and learning rate start fresh, and `config.json` says where it came from (`started_from`). The first kept checkpoint, at 0 steps, is the network as it was.

Ratings (also possible while nothing trains):

| What | Command |
|---|---|
| Rate every kept checkpoint that has no rating yet | `python -m hex_lab.rate --run run1` |
| Also against other depths | `python -m hex_lab.rate --run run1 --depths 1 2 6` |
| Only every 4th, with 800 simulations | `python -m hex_lab.rate --run run1 --every 4 --simulations 800` |
| One checkpoint, more games | `python -m hex_lab.rate --run run1 --files <file>.pt --games 1000` |
| Only show the table | `python -m hex_lab.rate --run run1 --show` |
| The old project's network | `python -m hex_lab.rate --old 10 100 233` |

**Before the first run:** `openings/7x7-dev.jsonl` and `7x7-final.jsonl` must exist, and `matches/` needs the ladder's games (it is not in git). Training checks both and refuses to start otherwise.

## Where things are
In `runs/<name>/`, which is not in git, so back it up:

| File | Contents |
|---|---|
| `config.json` | every setting, git commit, hashes of the avoided opening files, what each metric means |
| `code-<n>/` | uncommitted changes at start or resume number n, if any |
| `metrics.jsonl` | one line a minute, each with games, positions, steps, evaluations and seconds |
| `games.jsonl` | every self-play game: moves, visit counts of full searches, values |
| `checkpoints/`, `checkpoints.jsonl` | networks kept for good, the untrained one first, with hashes |
| `ratings.jsonl` | Elo of the rated checkpoints |
| `latest.pt`, `latest-previous.pt` | where to resume, with a checksum, and the one before |
| `sessions.jsonl` | every start and resume: settings, code, computer |

Rating games are in `matches/games.jsonl`.

## Stopping and crashes
| How it stops | Lost |
|---|---|
| Ctrl+C once | only the searches in progress |
| Ctrl+C twice, closed window, crash, power cut | work since the last save, about 3 minutes |

- Unfinished games go on where they were. Only the search of the current move is done again.
- The window is filled again from `games.jsonl`, and is then exactly the same.
- After a crash, lines newer than the save are moved to `redone/`. So nothing is counted twice, and nothing is deleted.
- A resumed run doesn't repeat what an uninterrupted one would have done move for move.
- Resuming with other settings is refused, unless you add `--change-settings`. Seed, board, network size, number of games, `window_max` and `heldout_every` can never change within a run.

## How it works
1. **Self-play.** 2 groups of 1,024 games. While the GPU evaluates one, the CPU walks the trees of the other. 25% of moves get a full search with noise, the rest a quick one without.
2. **Results belong to players.** Whoever made the last move won. A row's label is 1 if its player to move won. Colours don't matter, so a swap can't mix anything up.
3. **Learning.** Full searches teach policy and value, quick ones only the value. A batch is drawn evenly from the window, so about a quarter of it teaches the policy. Half of the rows are turned by 180 degrees.
4. **New weights** go to self-play after every training step. It is a plain copy, no average.
5. **Held-out games.** 1 in 50 is never trained on. If `check/value_loss_heldout` rises while `check/value_loss_seen` falls, the network memorises.

**The window** counts full searches: "250,000" reaches back to the 250,000th newest full search and includes all quick searches since then, about 1 million rows. It grows to half of all full searches so far, at most 2 million.

**Reuse 4** means: every row added after learning began, full or quick, pays for 4 rows in training batches. `window/reuse` shows it.

**Starts.** 50% empty board; 25% one random first stone, so that the network learns to answer every opening; 25% 2 to 4 random stones, red first, without the swap rule. Random stones are never learned from. No game starts from a rating opening, or one that is equal after turning or mirroring. A normal game can still reach such a position by its own moves.

## Ratings during training
- Every 5,000 training steps the network is kept, and plays 100 games against alpha-beta depth 4 and 100 against depth 8. 200 simulations per move, no noise.
- If it wins less than 10% of the first 20 games against depth 8, the other 80 are skipped.
- Other depths can be added after training: `python -m hex_lab.rate --run run1 --depths 1 2 6`.
- Self-play and the clock stand still meanwhile. `rating_seconds` in `ratings.jsonl` is the time it took.
- If a rating fails or is interrupted, training goes on, and it is made up for later.
- A network that never won, or never lost, only gets a limit. Then `strength/elo` is missing and only one end of the range is shown.
- In TensorBoard: `strength/`, and with its error band under "Custom Scalars".

## What to watch
| Chart | Good sign |
|---|---|
| `strength/elo` | rises |
| `speed/gpu_waits`, `speed/evaluations_per_s` | near 0, and at least 70,000 |
| `check/*_heldout` against `check/*_seen` | close together |
| `selfplay/first_player_wins_empty` | 50% or below: with the swap rule, starting is no advantage |
| `swap/r4c4` (centre) | towards 100%; it is by far the strongest first stone |
| `selfplay/distinct_openings` | doesn't collapse towards 0 |
| `train/loss_scale` | stays far above 1 |

## Measured
2026-12-30, RTX 3060 Ti and i7-11700F, 6x96, everything recorded, first 8 to 10 minutes of a run:

| | |
|---|---|
| Speed | 102,000 to 115,000 positions/s, about 50 games/s, 9 to 10 training steps/s |
| GPU | idle 0 to 2% of the time. It is the limit; the processor uses about 1.5 cores |
| 1e9 evaluations | about 2.5 hours, plus ratings |
| Disk | `games.jsonl` about 200 MB per hour; each checkpoint 4.6 MB |
| Memory | 3.3 GB after 8 minutes and still rising slowly with the trees; 0.2 GB on the GPU |
| Resuming | 8 seconds, plus about 1 second for every 10,000 games |

Two trials, rated after 25 and 50 million evaluations (about 4 and 7.5 minutes of training). **These are trials, not results:**

| Player, 200 simulations | Elo (95% range) | Against `ab-d6` | Against `ab-d8` |
|---|---|---|---|
| Untrained | never won | 0% | |
| Trial 2, 25 million | 1411 (1344 to 1465) | 69% | 39% |
| Trial 1, 50 million | 1660 (1612 to 1708) | 84% | 78% |
| Trial 2, 50 million | 1682 (1632 to 1729) | 87% | 78% |
| Old project, epoch 233 | 1278 (1225 to 1326) | 43% | 28% |

So the network passes the top of the ladder within minutes. After that Elo rests on `ab-d6` and `ab-d8` alone and gets imprecise.

## Settings
All are starting guesses, in `Config` in `train.py`.

| Setting | Value | Meaning |
|---|---|---|
| `evaluations` | 1e9 | length of the run, in positions evaluated by the network in self-play. No effect if `steps` is set |
| `steps` | 0 | length in training steps; 0 means that `evaluations` counts |
| `seed` | 1 | start weights and all random choices |
| `size`, `blocks`, `channels` | 7, 6, 96 | board and network. Only 7x7 has openings, so only it is rated |
| `games`, `groups`, `threads` | 1024, 2, 8 | games per group, groups, threads for the trees |
| `full_simulations`, `quick_simulations`, `full_share` | 300, 40, 0.25 | the two kinds of search. New simulations: visits kept from the last move come on top |
| `c_puct`, `noise_alpha`, `noise_weight` | 1.25, 0.3, 0.25 | how much the search explores; noise at the root, new for every full search |
| `temperature_half`, `temperature_end` | 4, 0.25 | moves are drawn at temperature 1 at first; every 4 turns halves the distance to 0.25 |
| `stone_share`, `stones_share` | 0.25, 0.25 | games that start with 1 random stone, or with 2 to 4 |
| `batch`, `reuse` | 512, 4 | see above |
| `learning_rate`, `warmup_steps` | 0.001, 200 | AdamW; rises over the first 200 steps |
| `learning_rate_drops` | 60%: x0.3, 85%: x0.1 | fixed in advance, by the share of the run done |
| `weight_decay`, `clip` | 0.0001, 5 | pull of the weights towards 0; largest gradient |
| `window_first` | 10,000 | full searches before learning begins |
| `window_min`, `window_share`, `window_max` | 250k, 0.5, 2M | see above |
| `heldout_every` | 50 | 1 in this many games is never trained on |
| `log_seconds`, `save_seconds` | 60, 180 | |
| `checkpoint_steps` | 5,000 | a network is kept every so many training steps |
| `rate_every`, `rate_games`, `rate_depths` | 1, 100, [4, 8] | rate every checkpoint, 0 turns it off; games against each depth; which depths |
