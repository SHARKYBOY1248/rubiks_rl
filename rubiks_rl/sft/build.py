"""Write a teacher-forcing dataset of shortest 2x2 undos.

    python -m rubiks_rl.sft.build --config configs/sft_data.yaml
    python -m rubiks_rl.sft.build --config configs/sft_data.yaml per_depth=1000 seed=1

BFS from the solved cube out to the deepest requested depth. Each state keeps
one parent and one incoming move; the path from solved to that state is the
scramble, and the label is that path undone in a single <moves> tag. Scrambles
come from this search (depth 6 is about 62k states visited), and states that
also appear in the held-out test set are kept.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..env import observation_text
from ..puzzles.cube2x2 import MOVE_PERMS, MOVES, PUZZLE, SOLVED, inverse_sequence

# 6**24 - 1 fits in int64, and sticker colors are 0..5, so this is a bijection
# on sticker arrays. It is only a hash for the BFS; it is not the distance table.
_POW6 = 6 ** np.arange(SOLVED.shape[0], dtype=np.int64)


@dataclass
class BuildConfig:
    out_dir: str = "data/sft/d1-6"
    depths: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    per_depth: int | dict = 8000          # one int for every depth, or {1: 8000, 6: 20000}
    move_budget: int = 20
    seed: int = 0

    def __post_init__(self):
        if not self.depths or any(int(d) < 1 for d in self.depths):
            raise ValueError(f"depths must be positive, got {self.depths}")
        if len(set(self.depths)) != len(self.depths):
            raise ValueError(f"duplicate depths: {self.depths}")
        self.depths = [int(d) for d in self.depths]


def load_build_config(path: str | Path | None = None, overrides: list[str] | None = None) -> BuildConfig:
    values: dict = {}
    if path:
        values = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        values[key.strip()] = yaml.safe_load(raw)
    known = {f.name for f in dataclasses.fields(BuildConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return BuildConfig(**values)


def state_keys(states: np.ndarray) -> np.ndarray:
    """(n, 24) sticker arrays -> (n,) int64 keys. Also accepts one state."""
    return np.atleast_2d(states).astype(np.int64) @ _POW6


def bfs_scrambles(max_depth: int) -> dict[int, list[tuple[np.ndarray, list[str]]]]:
    """One shortest scramble per state at depths 1..max_depth.

    Stores one parent index and one incoming move per state. The scramble is
    the walk from solved down those pointers, reversed.
    """
    solved = np.ascontiguousarray(SOLVED, dtype=np.uint8).reshape(1, -1)
    seen = state_keys(solved)
    frontier = solved
    # Index 0 is solved. parent[i] / move[i] are how state i was first reached.
    parent = np.array([-1], dtype=np.int64)
    move = np.array([-1], dtype=np.int64)
    states: list[np.ndarray] = [solved[0].copy()]
    frontier_index = np.array([0], dtype=np.int64)
    n_moves = len(MOVES)
    depth_of = [0]

    for depth in range(1, max_depth + 1):
        nbrs = frontier[:, MOVE_PERMS].reshape(-1, frontier.shape[1])
        codes, first = np.unique(state_keys(nbrs), return_index=True)
        keep = ~np.isin(codes, seen)
        codes, first = codes[keep], first[keep]
        if len(codes) == 0:
            break
        child = np.ascontiguousarray(nbrs[first], dtype=np.uint8)
        src = frontier_index[first // n_moves]
        mv = (first % n_moves).astype(np.int64)
        base = len(states)
        states.extend(row.copy() for row in child)
        parent = np.concatenate([parent, src])
        move = np.concatenate([move, mv])
        depth_of.extend([depth] * len(child))
        frontier = child
        frontier_index = np.arange(base, base + len(child), dtype=np.int64)
        seen = np.union1d(seen, codes)
        print(f"depth {depth:2d}: {len(child):>7,d} states", flush=True)

    by_depth: dict[int, list[tuple[np.ndarray, list[str]]]] = {d: [] for d in range(1, max_depth + 1)}
    for i in range(1, len(states)):
        path: list[str] = []
        j = i
        while j != 0:
            path.append(MOVES[int(move[j])])
            j = int(parent[j])
        path.reverse()
        by_depth[depth_of[i]].append((states[i], path))
    return by_depth


def requested_counts(per_depth, depths: list[int]) -> dict[int, int]:
    """One integer applies to every depth. A map must give a count for each depth."""
    if isinstance(per_depth, int) and not isinstance(per_depth, bool):
        if per_depth < 1:
            raise ValueError(f"per_depth must be positive, got {per_depth}")
        return {d: per_depth for d in depths}
    if not isinstance(per_depth, dict):
        raise ValueError(f"per_depth must be an int or a map of depth to count, got {per_depth!r}")
    counts: dict[int, int] = {}
    for key, value in per_depth.items():
        if isinstance(key, bool) or isinstance(value, bool):
            raise ValueError(f"per_depth has a non-integer entry {key!r}: {value!r}")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"per_depth[{key}] must be an integer, got {value}")
        counts[int(key)] = int(value)
    missing = [d for d in depths if d not in counts]
    extra = [d for d in counts if d not in depths]
    if missing or extra:
        raise ValueError(f"per_depth must cover depths {list(depths)}, got {counts}")
    if any(counts[d] < 1 for d in depths):
        raise ValueError(f"per_depth counts must be positive, got {counts}")
    return {d: counts[d] for d in depths}


def sample_pool(pool: list, n: int, rng: np.random.Generator) -> list:
    """n items from pool. No repeated state when the pool is large enough;
    otherwise repeat full passes until the count is filled."""
    if len(pool) == 0:
        raise ValueError("empty pool")
    if n <= len(pool):
        idx = rng.choice(len(pool), size=n, replace=False)
        return [pool[int(i)] for i in idx]
    out: list = []
    left = n
    while left:
        k = min(left, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        out.extend(pool[int(i)] for i in idx)
        left -= k
    return out


def make_example(state: np.ndarray, scramble: list[str], depth: int, move_budget: int) -> dict:
    """One Markov turn: system prompt, the state at 0 moves used, the whole undo."""
    undo = inverse_sequence(scramble)
    return {
        "depth": int(depth),
        "messages": [
            {"role": "system", "content": PUZZLE.system_prompt},
            {"role": "user", "content": observation_text(state, 0, move_budget, PUZZLE)},
            {"role": "assistant", "content": "<moves>" + " ".join(undo) + "</moves>"},
        ],
    }


def build_dataset(cfg: BuildConfig) -> None:
    counts = requested_counts(cfg.per_depth, cfg.depths)
    pools = bfs_scrambles(max(cfg.depths))
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    written: dict[int, int] = {}
    total = 0
    with (out / "train.jsonl").open("w") as f:
        for depth in cfg.depths:
            pool = pools[depth]
            if not pool:
                raise RuntimeError(f"no states at depth {depth}")
            picked = sample_pool(pool, counts[depth], rng)
            for state, scramble in picked:
                f.write(json.dumps(make_example(state, scramble, depth, cfg.move_budget)) + "\n")
            written[depth] = len(picked)
            total += len(picked)
    manifest = {
        "seed": cfg.seed,
        "depths": list(cfg.depths),
        "per_depth": {str(d): counts[d] for d in cfg.depths},
        "unique_states": {str(d): len(pools[d]) for d in cfg.depths},
        "examples": {str(d): written[d] for d in cfg.depths},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {total} examples -> {out / 'train.jsonl'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML file; unspecified keys use BuildConfig defaults")
    p.add_argument("overrides", nargs="*", help="key=value overrides, e.g. per_depth=1000 seed=1")
    args = p.parse_args(argv)
    build_dataset(load_build_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
