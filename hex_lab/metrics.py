"""Every metric we log, with its meaning. `#` stands for any number.

Rules, so that old runs stay comparable with new ones:
* Add freely. Never rename a metric or change what it means.
* If the way something is computed changes, add a new name (for example `..._v2`) and keep the old line.
"""
import re

METRICS = {
    # Training steps since the previous line
    "train/policy_loss": "Cross-entropy of the policy against the visit shares of full searches, mean over the training batches",
    "train/value_loss": "Cross-entropy of the chance to win against the result, mean over the training batches",
    "train/learning_rate": "Learning rate of the last step",
    "train/gradient": "Mean total gradient norm before clipping",
    "train/loss_scale": "Scale of the 16-bit gradients. If it falls to about 1, training is broken",
    # The network as it is now, in evaluation mode, on 2,048 random rows each. A growing gap means memorising
    "check/policy_loss_seen": "Policy loss on the training window",
    "check/value_loss_seen": "Value loss on the training window",
    "check/policy_loss_heldout": "Policy loss on equally old games that are never trained on",
    "check/value_loss_heldout": "Value loss on equally old games that are never trained on",
    "check/value_calibration_heldout": "Mean gap between the expected and the real share of wins on those games, over 10 bins",
    # Games finished since the previous line, by how they began: empty board, one random stone, or 2 to 4 random stones
    "selfplay/game_length": "Mean actions per game, random stones included",
    **{f"selfplay/first_player_wins_{s}": f"Share of games won by the PLAYER who acted first. Start: {s}" for s in ("empty", "stone", "stones")},
    **{f"selfplay/red_wins_{s}": f"Share of games won by the red stones. Start: {s}" for s in ("empty", "stone", "stones")},
    "selfplay/swap_share_empty": "Share of games in which the second player swapped, from the empty board",
    "selfplay/swap_share_stone": "The same after a uniformly random first stone",
    "selfplay/distinct_openings": "Different first 4 actions among the newest 1,000 games from the empty board, as a share",
    "swap/r#c#": "Share of swaps after a first stone on this row and column or the cell opposite, in the newest 5,000 games with the swap rule",
    # Searches since the previous line
    "search/simulations": "Mean simulations per move",
    "search/depth": "Mean depth of a simulation, in actions",
    "search/finished_share": "Share of simulations that reached the end of the game",
    "search/policy_entropy": "Full searches: mean entropy of the network's policy, in nats",
    "search/visit_entropy": "Full searches: mean entropy of the visit shares, in nats",
    "search/policy_kl": "Full searches: mean KL divergence from the network's policy to the visit shares",
    "search/policy_change": "Full searches: mean share of the policy that the search moved to other actions",
    "search/top_move_agreement": "Full searches: how often the network's first choice is also the most visited action",
    "search/value_change": "Full searches: mean size of the difference between the value after the search and the network's own (-1 to 1)",
    # Values against the results of the finished games, for all their searches. Chances to win, from 0 to 1
    "value/search_error": "Mean squared difference between the value after the search and the result. 0.25 is what guessing gives",
    "value/search_calibration": "Mean gap between the expected and the real share of wins, over 10 bins",
    "value/network_error": "value/search_error for the network's own value",
    "value/network_calibration": "value/search_calibration for the network's own value",
    # Window
    "window/full_searches": "Full searches in use",
    "window/rows": "Rows in use, quick searches included",
    "window/mean_age_games": "Mean number of games finished since a row in use was added",
    "window/reuse": "Training rows drawn per row added since learning began",
    # Strength of a kept checkpoint against the frozen ladder, from ratings.jsonl
    "strength/elo": "Elo on the development openings (ab-d4 = 1000)",
    "strength/elo_low": "Lower end of the 95% range of strength/elo",
    "strength/elo_high": "Upper end of the 95% range of strength/elo",
    "strength/score_d#": "Share of games won against alpha-beta of this depth",
    # Speed since the previous line
    "speed/evaluations_per_s": "Positions evaluated by the network in self-play per second",
    "speed/games_per_s": "Self-play games finished per second",
    "speed/moves_per_s": "Moves chosen by a search per second",
    "speed/steps_per_s": "Training steps per second",
    "speed/batch": "Mean positions per network call",
    "speed/gpu_waits": "Share of the time in which the GPU had nothing to do",
    "speed/cpu_cores": "Processor cores this program kept busy",
    **{f"time/{k}": f"Share of the main thread's time: {v}" for k, v in {
        "moves": "choosing and playing moves, starting games and searches", "collect": "walking the trees",
        "submit": "sending batches to the GPU", "wait": "waiting for the GPU", "deliver": "putting results into the trees",
        "record": "saving games and filling the window", "learn": "training"}.items()},
    "memory/program_gb": "Memory of this program",
    "memory/trees_gb": "Memory of the search trees",
    "memory/gpu_gb": "Most GPU memory in use",
}


def check(names):
    """Raise if a name is not defined here."""
    if unknown := sorted(n for n in names if re.sub(r"\d+", "#", n) not in METRICS):
        raise KeyError(f"not in hex_lab/metrics.py: {', '.join(unknown)}")
