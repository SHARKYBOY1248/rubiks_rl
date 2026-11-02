"""Puzzle registry. Each puzzle is one module defining `PUZZLE` (a PuzzleSpec);
puzzles small enough to enumerate also define `load_solver()`, an exact
distance-to-solved table that can optionally pick scrambles by optimal depth
(never used for the training reward).

To add a puzzle: write `puzzles/<name>.py` with a PUZZLE and register it below.
"""

from __future__ import annotations

from types import ModuleType

from . import cube2x2
from .base import PuzzleSpec, parse_moves
from .scramble import RandomWalkScrambler

_MODULES: dict[str, ModuleType] = {
    "2x2": cube2x2,
}


def get_puzzle(name: str) -> PuzzleSpec:
    if name not in _MODULES:
        raise ValueError(f"unknown puzzle {name!r}; known: {sorted(_MODULES)}")
    return _MODULES[name].PUZZLE


def load_solver(name: str, verbose: bool = True):
    """Exact solver with distance(state), sample(depth, n, rng), counts(), key(state)."""
    module = _MODULES[name]
    if not hasattr(module, "load_solver"):
        raise ValueError(f"puzzle {name!r} has no exact solver; use scramble: random_walk")
    return module.load_solver(verbose=verbose)


def load_scrambler(name: str, kind: str = "random_walk", verbose: bool = True):
    """Scramble source for the curriculum and test set, with sample(depth, n, rng) and key(state).

    random_walk: depth = number of random moves applied (any puzzle).
    exact: depth = optimal solution length, from the puzzle's exact solver.
    """
    if kind == "random_walk":
        return RandomWalkScrambler(get_puzzle(name))
    if kind == "exact":
        return load_solver(name, verbose)
    raise ValueError(f"unknown scramble kind {kind!r}; use random_walk or exact")


__all__ = ["PuzzleSpec", "parse_moves", "get_puzzle", "load_solver", "load_scrambler",
           "RandomWalkScrambler"]
