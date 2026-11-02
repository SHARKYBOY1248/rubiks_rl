"""Exact distance-to-solved for every 2x2 state (half-turn metric, R/U/F moves).

Built once by breadth-first search from the solved state (~3.7M states,
about a minute) and cached to disk. Used for:
  - sampling scrambles whose optimal solution is exactly d moves
  - measuring how far from optimal the model's solutions are
  - optional dense rewards / exact critic later on
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cube2x2 import MOVE_PERMS, MOVES, SOLVED, apply_move, is_solved

# Stickers that no move ever touches (the fixed down-back-left corner).
_FIXED = np.all(MOVE_PERMS == np.arange(24), axis=0)
_VARYING = np.flatnonzero(~_FIXED)  # 21 stickers
_POW6 = (6 ** np.arange(len(_VARYING), dtype=np.int64))

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "distances_2x2.npz"
N_STATES = 3_674_160
GODS_NUMBER = 11


def encode(states: np.ndarray) -> np.ndarray:
    """(n, 24) uint8 sticker arrays -> (n,) int64 keys. Also accepts a single state."""
    states = np.atleast_2d(states)
    return states[:, _VARYING].astype(np.int64) @ _POW6


def decode(keys: np.ndarray) -> np.ndarray:
    """Inverse of encode."""
    keys = np.atleast_1d(np.asarray(keys, dtype=np.int64))
    out = np.tile(SOLVED, (len(keys), 1))
    digits = (keys[:, None] // _POW6) % 6
    out[:, _VARYING] = digits.astype(np.uint8)
    return out


def build(verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    visited = encode(SOLVED)
    keys_by_depth = [visited]
    frontier = SOLVED[None, :]
    depth = 0
    while len(frontier):
        depth += 1
        nbrs = frontier[:, MOVE_PERMS].reshape(-1, 24)  # (n*9, 24)
        codes, first = np.unique(encode(nbrs), return_index=True)
        new = ~np.isin(codes, visited, assume_unique=True)
        codes, frontier = codes[new], nbrs[first[new]]
        if len(codes) == 0:
            break
        keys_by_depth.append(codes)
        visited = np.union1d(visited, codes)
        if verbose:
            print(f"depth {depth:2d}: {len(codes):>9,d} states")
    keys = np.concatenate(keys_by_depth)
    dists = np.concatenate([np.full(len(k), d, np.int8) for d, k in enumerate(keys_by_depth)])
    order = np.argsort(keys)
    return keys[order], dists[order]


class DistanceTable:
    def __init__(self, keys: np.ndarray, dists: np.ndarray):
        self.keys = keys
        self.dists = dists
        self._by_depth = {d: keys[dists == d] for d in range(int(dists.max()) + 1)}

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH, verbose: bool = True) -> "DistanceTable":
        path = Path(path)
        if not path.exists():
            if verbose:
                print(f"Building distance table (one-time, ~1 min) -> {path}")
            keys, dists = build(verbose)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, keys=keys, dists=dists)
        data = np.load(path)
        return cls(data["keys"], data["dists"])

    def key(self, state: np.ndarray) -> int:
        """Compact integer id of a state (for hashing / held-out sets)."""
        return int(encode(state)[0])

    def distance(self, state: np.ndarray) -> int:
        k = encode(state)[0]
        i = np.searchsorted(self.keys, k)
        if i >= len(self.keys) or self.keys[i] != k:
            raise ValueError("state is not a legal 2x2 position")
        return int(self.dists[i])

    def counts(self) -> dict[int, int]:
        return {d: len(k) for d, k in self._by_depth.items()}

    def sample(self, depth: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """n states drawn uniformly from all states whose optimal solution is exactly `depth`."""
        pool = self._by_depth[depth]
        idx = rng.choice(len(pool), size=n, replace=len(pool) < n)
        return decode(pool[idx])

    def best_moves(self, state: np.ndarray) -> list[str]:
        """All moves that reduce the distance by one (an optimal policy)."""
        d = self.distance(state)
        return [m for m in MOVES if self.distance(apply_move(state, m)) == d - 1]

    def optimal_solution(self, state: np.ndarray) -> list[str]:
        moves = []
        while not is_solved(state):
            m = self.best_moves(state)[0]
            moves.append(m)
            state = apply_move(state, m)
        return moves
