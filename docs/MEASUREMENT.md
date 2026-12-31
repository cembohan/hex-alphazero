# Measuring strength

Two rules:
1. **Save raw games, compute numbers later.** Every table can be made again from `matches/games.jsonl`.
2. **Opponents and openings never change.** Tests fail if an opening file changes, or if the faster rungs (all but `ab-d8` and `g8-100000`) play other moves.

| Command | What it does |
|---|---|
| `python -m hex_lab.ladder` | Plays the missing ladder games, then prints the tables |
| `python -m hex_lab.ladder --show` | Only prints the tables |
| `python -m hex_lab.openings` | Makes the opening sets, or continues where it stopped |
| `python -m hex_lab.openings --check` | Measures 120 kept openings again with new games |

`matches/` is not in git, so back it up.

## Players
| ID | What it is |
|---|---|
| `random` | Any legal move |
| `ab-d1`, `2`, `4`, `6`, `8` | Alpha-beta, that many actions deep. No randomness |
| `g8-100` to `g8-100000` | The student agent Group8 in Rust, that many playouts per move |

`matches/players.jsonl` says what each ID means. An ID can't be reused for something else.

## Matches
- Each opening is played twice with sides exchanged, without the swap rule.
- The winner is saved as a player, not only as a colour.
- Seeds come from both players, the opening and the side. A game can be repeated exactly and is never played twice.
- A stopped match continues where it was. Only one program at a time can add games.

## Openings, 7x7
- 2 to 4 random stones, red first. Red is to move after 2 or 4 stones, blue after 3. Turned or colour-mirrored openings count as the same.
- 500 development openings (110 with 2 stones, 253 with 3, 137 with 4) and 1,000 final ones. The final ones are for final results only and need an explicit flag (`allow_final=True`, or `--final` for the ladder).
- Self-play must avoid all of them: `openings.reserved()` gives their keys. It refuses to work until both files exist.

Hex has no draws, so every position is won for one side. We keep openings that are hard to win for the ladder's middle rungs. A candidate is dropped at the first test it fails:

| Test | Rule |
|---|---|
| 1. Quick look | `g8-10000`'s own estimate, averaged over 4 searches, is 0.48 to 0.56. Only saves time; the range comes from a trial on 160 other openings |
| 2. `g8-1000` against itself | The side to move wins 35 to 65% of 40 games |
| 3. `g8-10000` against itself | 25 to 75% of 12 games, then 35 to 65% of 32 |

Share of candidates still in after each test, from the 2,840 tested for the development set:

| Stones | Tested | After 1 | After 2 | After 3 |
|---|---|---|---|---|
| 2 | 695 | 42% | 38% | 17% |
| 3 | 1,061 | 53% | 47% | 26% |
| 4 | 1,084 | 32% | 29% | 14% |
| All | 2,840 | 42% | 38% | 19% |

The planned 35 to 65% was enough, so nothing was widened.

**Limits**
- 32 games measure one opening only to about +/-17 points. 120 kept development openings, 40 new games each: the side to move wins 51.8% on average, 78% of the openings are again within 35 to 65%, and 91% within 30 to 70%. Without chance, their real rates spread by about 9.5 points (standard deviation).
- The balance is judged by g8. For other or stronger players an opening can be one-sided.

## Elo
- One scale fitted to all games at once. Anchor: `ab-d4` = 1000. The numbers mean nothing outside this project and board size.
- 95% ranges come from resampling whole openings, because games from one opening are alike.
- Half a win is added to each side of every pairing, so a 100% score gives a large but finite difference. Such a player is shown only with a limit ("below ...").

## The ladder on 7x7, measured 2026-12-30
16,400 games on the development openings, 33 minutes on 8 processes. 1,000 games per pairing, 200 against random.

| Player | Elo | 95% range | Games | Score | Thinking time per game |
|---|---|---|---|---|---|
| `ab-d8` | 1496 | 1472 to 1522 | 2,000 | 77.0% | 3.4 s |
| `ab-d6` | 1304 | 1284 to 1325 | 4,000 | 63.1% | 0.21 s |
| `g8-100000` | 1269 | 1250 to 1288 | 4,000 | 58.5% | 1.9 s |
| `ab-d4` | 1000 | anchor | 4,000 | 44.0% | 0.01 s |
| `g8-10000` | 967 | 950 to 985 | 5,000 | 51.5% | 0.15 s |
| `ab-d2` | 639 | 615 to 663 | 4,000 | 48.0% | under 1 ms |
| `ab-d1` | 381 | 352 to 410 | 3,200 | 59.5% | under 1 ms |
| `g8-1000` | 321 | 290 to 351 | 4,000 | 37.0% | 0.01 s |
| `g8-100` | -72 | -115 to -35 | 2,200 | 16.5% | 1 ms |
| `random` | never won | below -957 | 400 | 0% | |

"Misses" is the score minus what Elo expects, in points. A split pair means that each player won one game, so the same side won both.

| Match | Score | +/- | Elo expects | Misses | Pairs split |
|---|---|---|---|---|---|
| `ab-d8` v `ab-d6` | 75.5% | 2.6 | 75.1% | +0.4 | 38% |
| `ab-d8` v `g8-100000` | 78.4% | 2.5 | 78.7% | -0.3 | 36% |
| `ab-d6` v `g8-100000` | 56.6% | 3.0 | 55.0% | +1.6 | 50% |
| `ab-d6` v `ab-d4` | 86.3% | 2.1 | 85.2% | +1.1 | 24% |
| `ab-d6` v `g8-10000` | 85.2% | 2.2 | 87.4% | -2.2 | 25% |
| `g8-100000` v `ab-d4` | 82.3% | 2.3 | 82.5% | -0.2 | 30% |
| `g8-100000` v `g8-10000` | 86.5% | 2.1 | 85.0% | +1.5 | 24% |
| `ab-d4` v `g8-10000` | 53.6% | 3.0 | 54.7% | -1.1 | 52% |
| `ab-d4` v `ab-d2` | 90.8% | 1.7 | 88.9% | +1.9 | 18% |
| `g8-10000` v `ab-d2` | 86.0% | 2.2 | 86.9% | -0.9 | 23% |
| `g8-10000` v `g8-1000` | 96.7% | 1.1 | 97.6% | -0.9 | 7% |
| `ab-d2` v `ab-d1` | 85.2% | 2.2 | 81.5% | +3.7 | 26% |
| `ab-d2` v `g8-1000` | 83.6% | 2.3 | 86.2% | -2.6 | 28% |
| `ab-d1` v `g8-1000` | 64.1% | 2.9 | 58.6% | **+5.5** | 47% |
| `ab-d1` v `g8-100` | 91.4% | 1.8 | 93.1% | -1.7 | 15% |
| `g8-1000` v `g8-100` | 92.4% | 1.7 | 90.5% | +1.9 | 14% |
| `ab-d1` v `random` | 100% | | 100% | 0 | 0% |
| `g8-100` v `random` | 100% | | 99.5% | +0.5 | 0% |

**What it says**
- From `ab-d4` up, one scale fits both families: every miss is within 2.2 points.
- Lower down it fits less well. `ab-d1` beats `g8-1000` by 5.5 points more than expected, and `ab-d2` beats `ab-d1` by 3.7 more. Both are more than chance. Below about 700, read the raw scores too.
- The steps are large: neighbours score 75 to 97%, above the 65 to 80% the plan hoped for. Together the families have smaller steps, but gaps of 330 to 390 Elo remain between 639 and 967 and below 321.
- `ab-d8` is the top. A player far above 1500 needs stronger rungs, or perfect play.
