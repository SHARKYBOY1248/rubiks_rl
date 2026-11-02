"""Summary statistics over a list of episodes (used for training logs and eval)."""

from __future__ import annotations

import numpy as np

from ..rollout.episodes import Episode


def _mean(xs) -> float | None:
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def undo_rate(episodes: list[Episode]) -> float | None:
    """Share of consecutive applied move pairs where the second undoes the first (e.g. R then R')."""
    pairs = sum(max(0, ep.moves_used - 1) for ep in episodes)
    return sum(ep.undos for ep in episodes) / pairs if pairs else None


def episode_stats(episodes: list[Episode], prefix: str = "") -> dict:
    turns = [t for ep in episodes for t in ep.turns]
    solved = [ep for ep in episodes if ep.solved]
    out = {
        "solve_rate": _mean(ep.solved for ep in episodes),
        "reward_mean": _mean(ep.reward for ep in episodes),
        "format_error_rate": _mean(ep.format_error for ep in episodes),
        "illegal_move_rate": _mean(ep.illegal_move for ep in episodes),
        "moves_used": _mean(ep.moves_used for ep in episodes),
        "moves_used_solved": _mean(ep.moves_used for ep in solved),
        "excess_moves": _mean(ep.excess_moves for ep in solved),
        "turns": _mean(len(ep.turns) for ep in episodes),
        "moves_per_turn": _mean(len(t.moves_sent) for t in turns if t.moves_sent),
        "undo_rate": undo_rate(episodes),
        "response_tokens": _mean(t.end - t.start for t in turns),
        "cut_off_rate": _mean(t.cut_off for t in turns),
    }
    return {prefix + k: v for k, v in out.items() if v is not None}


def per_depth_stats(episodes: list[Episode], keys=("solve_rate", "moves_used", "excess_moves",
                                                   "format_error_rate")) -> dict[int, dict]:
    out = {}
    for d in sorted({ep.start_depth for ep in episodes}):
        stats = episode_stats([ep for ep in episodes if ep.start_depth == d])
        out[d] = {k: stats[k] for k in keys if k in stats}
        out[d]["n"] = sum(ep.start_depth == d for ep in episodes)
    return out
