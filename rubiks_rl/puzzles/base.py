"""What every puzzle provides to the environment, plus the shared move parser."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True, eq=False)
class PuzzleSpec:
    """Operations and prompts supplied by a puzzle implementation.

    Nothing here knows optimal solution lengths. Curriculum/eval scrambles come
    from `random_scramble` (difficulty = scramble length), or optionally from an
    exact solver, which only puzzles small enough to enumerate have (see
    `puzzles.load_scrambler`).
    """

    name: str
    legal_moves: tuple[str, ...]
    system_prompt: str
    solved_state: np.ndarray
    render: Callable[[np.ndarray], str]
    apply_move: Callable[[np.ndarray, str], np.ndarray]
    is_solved: Callable[[np.ndarray], bool]
    inverse_move: Callable[[str], str]
    random_scramble: Callable[[int, np.random.Generator], list[str]]
    one_move_system_prompt: str | None = None


def parse_moves(text: str, legal_moves: Collection[str]) -> list[str] | None:
    """Parse the contents of a <moves> tag.

    A token is valid iff it is one of ``legal_moves`` (after mapping a curly ’
    to '), so any notation works: R/U/F for the 2x2, all 18 face turns for a 3x3,
    wide/slice moves like Rw or 2R' for a 4x4. Returns None if any token is invalid.
    """
    tokens = text.replace(",", " ").split()
    if not tokens:
        return None
    legal = set(legal_moves)
    out = []
    for t in tokens:
        move = t.replace("’", "'")
        if move not in legal:
            return None
        out.append(move)
    return out
