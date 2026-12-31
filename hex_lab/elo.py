"""Elo ratings fitted to all games at once.

The model is the usual one: A wins with chance 1 / (1 + 10 ** ((Rb - Ra) / 400)) against B. Hex has no draws.
Error bars come from resampling whole openings: games from the same opening are alike, so counting them as
independent would look too certain.

Ratings only mean something relative to the anchor, and only within one board size.
"""
import dataclasses

import numpy as np

from .players import AlphaBeta

ANCHOR, ANCHOR_RATING = AlphaBeta(4).id, 1000.0
SCALE = 400 / np.log(10)


@dataclasses.dataclass
class Rating:
    id: str
    elo: float
    low: float  # 95% range, relative to the anchor
    high: float
    games: int
    wins: int

    @property
    def span(self):
        """The 95% range as text. Someone who never won, or never lost, has only a limit."""
        if self.wins == 0:
            return f"below {self.high:.0f}"
        if self.wins == self.games:
            return f"above {self.low:.0f}"
        return "anchor" if self.low == self.high else f"{self.low:.0f} to {self.high:.0f}"


@dataclasses.dataclass
class Match:
    """All games between two players, seen from `a`."""

    a: str
    b: str
    games: int
    score: float
    margin: float  # half of the 95% range of `score`
    expected: float  # the score that the ratings predict
    split: float  # share of openings where each player won one game, so the same side won both


def fit(wins, games):
    """Ratings with mean zero for a batch of tournaments.

    `wins[..., i, j]` is how often i beat j, and `games[..., i, j]` how many games they played. Half a win for
    each side is added to every pairing that was played, so that a 100% score gives a large rating difference
    and not an infinite one.
    """
    played = games > 0
    wins, games = wins + 0.5 * played, games + played
    n = wins.shape[-1]
    r = np.zeros(wins.shape[:-1])
    for _ in range(200):
        p = 1 / (1 + np.exp(np.clip(r[..., None, :] - r[..., :, None], -500, 500)))
        slope = (wins - games * p).sum(-1)
        w = games * p * (1 - p)
        # The added constant fixes the free overall level without changing any difference.
        curve = np.einsum("...i,ij->...ij", w.sum(-1), np.eye(n)) - w + 1.0 / n
        step = np.linalg.solve(curve, slope[..., None])[..., 0]
        step *= np.minimum(1, 1 / np.maximum(np.abs(step).max(-1, keepdims=True), 1e-12))
        r += step
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise RuntimeError("the Elo fit did not settle")
    return r * SCALE


def tables(records):
    """Wins and games per opening: arrays of shape (openings, players, players), and the player ids."""
    ids = sorted({r[c] for r in records for c in ("red", "blue")})
    books = sorted({r["opening_id"] for r in records})
    pi, bi = {p: i for i, p in enumerate(ids)}, {b: i for i, b in enumerate(books)}
    wins = np.zeros((len(books), len(ids), len(ids)))
    games = np.zeros_like(wins)
    for r in records:
        b, red, blue = bi[r["opening_id"]], pi[r["red"]], pi[r["blue"]]
        winner = pi[r["winner"]]
        wins[b, winner, blue if winner == red else red] += 1
        games[b, red, blue] += 1
        games[b, blue, red] += 1
    return wins, games, ids


def _check_linked(games, ids, anchor):
    """Ratings only make sense if every player is connected to the anchor through games."""
    if anchor not in ids:
        raise ValueError(f"no games with the anchor {anchor}")
    linked = np.zeros(len(ids), bool)
    linked[ids.index(anchor)] = True
    for _ in ids:
        linked |= (games[:, linked] > 0).any(1)
    if not linked.all():
        raise ValueError(f"not linked to the anchor: {[i for i, ok in zip(ids, linked) if not ok]}")


def rate(records, anchor=ANCHOR, anchor_rating=ANCHOR_RATING, resamples=1000, seed=0):
    """Ratings of everyone in `records`, strongest first."""
    wins, games, ids = tables(records)
    total = games.sum(0)
    _check_linked(total, ids, anchor)
    a = ids.index(anchor)

    def anchored(r):
        return r - r[..., [a]] + anchor_rating

    elo = anchored(fit(wins.sum(0), total))
    b = len(wins)
    weights = np.random.default_rng(seed).multinomial(b, np.full(b, 1 / b), size=resamples).astype(float)
    many = anchored(fit(np.tensordot(weights, wins, 1), np.tensordot(weights, games, 1)))
    low, high = np.percentile(many, [2.5, 97.5], axis=0)
    out = [Rating(p, elo[i], low[i], high[i], int(total[i].sum()), int(wins.sum(0)[i].sum())) for i, p in enumerate(ids)]
    return sorted(out, key=lambda r: -r.elo)


def matches(records, ratings):
    """Every pairing that was played, the stronger player first."""
    wins, games, ids = tables(records)
    out = []
    for x, a in enumerate(ratings):
        for b in ratings[x + 1:]:
            i, j = ids.index(a.id), ids.index(b.id)
            pairs = games[:, i, j] == 2
            if not games[:, i, j].any():
                continue
            n, won = games[:, i, j].sum(), wins[pairs, i, j]
            margin = 1.96 * (won / 2).std(ddof=1) / len(won) ** 0.5 if len(won) > 1 else float("nan")
            split = (won == 1).mean() if len(won) else float("nan")
            expected = 1 / (1 + 10 ** ((b.elo - a.elo) / 400))
            out.append(Match(a.id, b.id, int(n), wins[:, i, j].sum() / n, margin, expected, split))
    return out


def report(records, **options):
    """A text table of ratings, then the raw score of every match."""
    ratings = rate(records, **options)
    lines = [f"{'player':<12}{'Elo':>7}{'95% range':>16}{'games':>8}{'score':>8}"]
    for r in ratings:
        elo = "?" if r.wins in (0, r.games) else f"{r.elo:.0f}"
        lines.append(f"{r.id:<12}{elo:>7}{r.span:>16}{r.games:>8}{r.wins / r.games:>8.1%}")
    # "misses" is the score minus what Elo expects, in points of 100.
    lines += ["", f"{'match':<24}{'games':>6}{'score':>8}{'+/-':>6}{'Elo expects':>13}{'misses':>8}{'pairs split':>13}"]
    for m in matches(records, ratings):
        lines.append(f"{m.a + ' v ' + m.b:<24}{m.games:>6}{m.score:>8.1%}{100 * m.margin:>6.1f}{m.expected:>13.1%}"
                     f"{100 * (m.score - m.expected):>+8.1f}{m.split:>13.0%}")
    return "\n".join(lines)
