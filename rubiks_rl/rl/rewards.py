"""Training reward. Depends only on the episode outcome, never on the BFS distance table."""

from __future__ import annotations


def episode_reward(
    solved: bool,
    moves_used: int,
    format_error: bool,
    gamma: float = 0.99,
    format_error_reward: float = 0.0,
) -> float:
    """gamma ** moves_used if solved (discount per move, not per turn); otherwise 0,
    or `format_error_reward` if the episode ended on a missing/invalid <moves> tag."""
    if solved:
        return gamma ** moves_used
    if format_error:
        return format_error_reward
    return 0.0
