"""Training reward. Depends only on the episode outcome, never on the BFS distance table."""

from __future__ import annotations


def episode_reward(
    solved: bool,
    moves_used: int,
    format_error: bool,
    gamma: float = 0.99,
    format_error_reward: float = 0.0,
    undos: int = 0,
    wasted_moves: int = 0,
    undo_penalty: float = 0.0,
    waste_penalty: float = 0.0,
) -> float:
    """gamma ** moves_used if solved (discount per move, not per turn); otherwise 0,
    or `format_error_reward` if the episode ended on a missing/invalid <moves> tag.

    `undo_penalty` is subtracted once per immediate inverse (R then R'). `waste_penalty`
    is subtracted once per move written in a tag but not applied (hit the move budget).
    """
    if format_error:
        return format_error_reward
    reward = (gamma ** moves_used) if solved else 0.0
    return reward - undo_penalty * undos - waste_penalty * wasted_moves
