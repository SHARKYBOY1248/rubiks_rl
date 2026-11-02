"""Scramble samplers. "depth" is whatever the scramble source says it is: the
number of random moves applied (RandomWalkScrambler, any puzzle) or the exact
optimal solution length (the 2x2 BFS table). Either way it never touches the
reward. The source needs sample(depth, n, rng) and key(state); see
`puzzles.load_scrambler`.

Curriculum: start at `start_depth`; each batch is ~hard_fraction at the current
max depth and the rest uniform over easier depths. When the rolling solve rate
at the max depth exceeds `threshold`, the next depth unlocks.

FixedScrambles: a handful of fixed scrambles, cycled every batch (overfit test).
"""

from __future__ import annotations

from collections import deque

import numpy as np


class Curriculum:
    def __init__(
        self,
        table,
        rng: np.random.Generator,
        start_depth: int = 1,
        max_depth: int = 11,
        threshold: float = 0.8,
        hard_fraction: float = 0.8,
        window: int = 256,
        min_episodes: int = 64,
        exclude: dict[int, set] | None = None,
    ):
        """exclude: held-out state keys by depth (see evaluation.held_out_keys)."""
        if hasattr(table, "counts") and max_depth not in table.counts():
            raise ValueError(f"max_depth {max_depth} is beyond the deepest state ({max(table.counts())})")
        self.table = table
        self.rng = rng
        self.current = start_depth
        self.start_depth = start_depth
        self.max_depth = max_depth
        self.threshold = threshold
        self.hard_fraction = hard_fraction
        self.min_episodes = min_episodes
        self.history = {d: deque(maxlen=window) for d in range(1, max_depth + 1)}
        self.exclude = _excludable(table, exclude or {}, rng)

    def sample(self, n: int) -> list[tuple[np.ndarray, int]]: #for current, choose hard_fraction of them from the exact depth-current and the 1 - hard_fraction of them from depth less than current 
        easier = list(range(self.start_depth, self.current))
        n_hard = n if not easier else int(round(self.hard_fraction * n))
        depths = [self.current] * n_hard + [int(self.rng.choice(easier)) for _ in range(n - n_hard)]
        return [(self._sample_state(d), d) for d in depths]

    def _sample_state(self, depth: int) -> np.ndarray:
        while True:
            s = self.table.sample(depth, 1, self.rng)[0]
            if self.table.key(s) not in self.exclude:
                return s

    def update(self, depths: list[int], solved: list[bool]) -> bool:
        """Record outcomes; returns True if a new depth was unlocked."""
        for d, s in zip(depths, solved):
            self.history[d].append(float(s))
        h = self.history[self.current]
        if (self.current < self.max_depth and len(h) >= self.min_episodes
                and np.mean(h) > self.threshold):
            self.current += 1
            return True
        return False

    def solve_rates(self) -> dict[int, float]:
        return {d: float(np.mean(h)) for d, h in self.history.items() if h}

    def state_dict(self) -> dict:
        return {"current": self.current, "history": {d: list(h) for d, h in self.history.items()}}

    def load_state_dict(self, sd: dict) -> None:
        self.current = sd["current"]
        for d, h in sd["history"].items():
            self.history[int(d)].extend(h)


class FixedScrambles:
    def __init__(self, table, rng: np.random.Generator, n: int, depth: int = 1):
        self.states = table.sample(depth, n, rng)
        self.depth = depth
        self.current = depth
        self._next = 0
        self.history: deque = deque(maxlen=256)

    def sample(self, n: int) -> list[tuple[np.ndarray, int]]:
        out = []
        for _ in range(n):
            out.append((self.states[self._next % len(self.states)], self.depth))
            self._next += 1
        return out

    def update(self, depths, solved) -> bool:
        self.history.extend(float(s) for s in solved)
        return False

    def solve_rates(self) -> dict[int, float]:
        return {self.depth: float(np.mean(self.history))} if self.history else {}

    def state_dict(self) -> dict:
        return {"current": self.current, "history": list(self.history)}


def _excludable(table, by_depth: dict[int, set], rng: np.random.Generator, n_probe: int = 1000) -> set:
    """Held-out states we can actually keep out of training. At shallow depths
    the test set covers most of what the sampler produces (the 2x2 has only 9
    states one move from solved), so excluding it would leave nothing to train
    on; there we accept the overlap. Coverage is measured by sampling."""
    keep = set()
    for depth, held in by_depth.items():
        probe = table.sample(depth, n_probe, rng)
        if np.mean([table.key(s) in held for s in probe]) <= 0.5:
            keep |= held
    return keep
