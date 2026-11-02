"""Puzzle-agnostic scrambles: apply `depth` random moves to the solved state.

`depth` is the scramble length, an upper bound on the optimal solution length
(random moves can partly undo each other). That is close enough to rank
difficulty for a curriculum, and it works for any puzzle, including ones too
big for an exact solver.

Same interface as the exact 2x2 table (sample(depth, n, rng), key(state)), so
the curriculum, overfit sampler and test set work with either.
"""

from __future__ import annotations

import numpy as np

from .base import PuzzleSpec


class RandomWalkScrambler:
    def __init__(self, puzzle: PuzzleSpec):
        self.puzzle = puzzle

    def sample(self, depth: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """n states, each `depth` random moves (puzzle.random_scramble) from solved.
        Scrambles that happen to return to solved are redrawn."""
        out = []
        while len(out) < n:
            s = self.puzzle.solved_state
            for m in self.puzzle.random_scramble(depth, rng):
                s = self.puzzle.apply_move(s, m)
            if not self.puzzle.is_solved(s):
                out.append(s)
        return np.stack(out)

    def key(self, state: np.ndarray) -> bytes:
        return np.asarray(state).tobytes()
