"""Write a teacher-forcing set of single optimal 2x2 moves, unrolled along the path.

    python -m rubiks_rl.sft.build_one_move --config configs/sft_data_one_move.yaml

Depths and counts choose the starting cubes. `all` means every state at that
depth. Each start then contributes one row per step of one optimal solution:
the cube and a move that cuts its distance by one, the cube that move
produces, and so on until solved. A depth-9 start is nine rows. Held-out test
states are dropped only at depths where they are a minority of the cubes, the
same rule as GRPO sampling, including states visited mid-path. The
full-solution builder in `sft/build.py` is unchanged.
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
from ..puzzles.cube2x2 import ONE_MOVE_SYSTEM_PROMPT, PUZZLE
from .build import sample_pool


@dataclass
class OneMoveConfig:
    out_dir: str = "data/sft/one_move_d1-11"
    depths: list[int] = field(default_factory=lambda: list(range(1, 12)))
    per_depth: dict = field(default_factory=dict)
    move_budget: int = 30
    seed: int = 0
    test_set_path: str = "data/test_set_2x2_exact.json"

    def __post_init__(self):
        if not self.depths or any(int(d) < 1 for d in self.depths):
            raise ValueError(f"depths must be positive, got {self.depths}")
        if len(set(self.depths)) != len(self.depths):
            raise ValueError(f"duplicate depths: {self.depths}")
        self.depths = [int(d) for d in self.depths]
        self.per_depth = requested_counts(self.per_depth, self.depths)


def requested_counts(per_depth, depths: list[int]) -> dict[int, int | str]:
    """A map of depth to a positive count, or the string 'all'."""
    if not isinstance(per_depth, dict):
        raise ValueError(f"per_depth must be a map of depth to count, got {per_depth!r}")
    counts: dict[int, int | str] = {}
    for key, value in per_depth.items():
        if isinstance(key, bool):
            raise ValueError(f"per_depth has a non-integer depth {key!r}")
        depth = int(key)
        if value == "all":
            counts[depth] = "all"
            continue
        if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
            raise ValueError(f"per_depth[{key}] must be an integer or 'all', got {value!r}")
        if not isinstance(value, (int, float)):
            raise ValueError(f"per_depth[{key}] must be an integer or 'all', got {value!r}")
        count = int(value)
        if count < 1:
            raise ValueError(f"per_depth[{key}] must be positive, got {count}")
        counts[depth] = count
    missing = [d for d in depths if d not in counts]
    extra = [d for d in counts if d not in depths]
    if missing or extra:
        raise ValueError(f"per_depth must cover depths {list(depths)}, got {counts}")
    return {d: counts[d] for d in depths}


def load_one_move_config(path: str | Path | None = None, overrides: list[str] | None = None) -> OneMoveConfig:
    values: dict = {}
    if path:
        values = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        values[key.strip()] = yaml.safe_load(raw)
    known = {f.name for f in dataclasses.fields(OneMoveConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return OneMoveConfig(**values)


def make_one_move_example(state: np.ndarray, move: str, depth: int, move_budget: int) -> dict:
    """One Markov turn: system prompt, the cube at 0 moves used, one optimal move."""
    return {
        "depth": int(depth),
        "messages": [
            {"role": "system", "content": ONE_MOVE_SYSTEM_PROMPT},
            {"role": "user", "content": observation_text(state, 0, move_budget, PUZZLE, single_move=True)},
            {"role": "assistant", "content": f"<moves>{move}</moves>"},
        ],
    }


def unroll(table, state: np.ndarray, depth: int, rng: np.random.Generator) -> list[tuple[np.ndarray, str, int]]:
    """One optimal path: (cube, move, depth) at every step from `depth` down to 1.

    Each move is chosen uniformly from the moves that cut the distance by one.
    """
    cube = np.asarray(state, dtype=np.uint8).copy()
    rows: list[tuple[np.ndarray, str, int]] = []
    for d in range(int(depth), 0, -1):
        choices = table.best_moves(cube)
        if not choices:
            raise RuntimeError(f"depth {d} state has no optimal move")
        move = choices[int(rng.integers(len(choices)))]
        rows.append((cube.copy(), move, d))
        cube = PUZZLE.apply_move(cube, move)
    return rows


def draw_states(table, depth: int, n: int | str, rng: np.random.Generator, exclude: set) -> list[np.ndarray]:
    """`n` states at `depth`, or every state when `n` is 'all'.

    Held-out keys in `exclude` are skipped. A requested count larger than the
    remaining states repeats them, the same way the full-solution builder does.
    """
    pool_n = int(table.counts()[depth])
    if pool_n < 1:
        raise RuntimeError(f"no states at depth {depth}")
    want_all = n == "all"
    target = pool_n if want_all else int(n)

    def take(sampled, limit: int | None, seen: set) -> list[np.ndarray]:
        out = []
        for state in sampled:
            key = table.key(state)
            if key in exclude or key in seen:
                continue
            seen.add(key)
            out.append(np.asarray(state, dtype=np.uint8).copy())
            if limit is not None and len(out) == limit:
                break
        return out

    seen: set = set()
    if want_all or target >= pool_n:
        states = take(table.sample(depth, pool_n, rng), None, seen)
    else:
        states = []
        for _ in range(8):
            need = target - len(states)
            draw = min(pool_n, need + len(exclude) + 8)
            states.extend(take(table.sample(depth, draw, rng), need, seen))
            if len(states) == target or len(seen) + len(exclude) >= pool_n:
                break
    if not states:
        raise RuntimeError(f"no training states at depth {depth} after dropping held-out cubes")
    if want_all:
        return states
    return sample_pool(states, target, rng)


def build_dataset(cfg: OneMoveConfig, table=None) -> None:
    from ..training.curriculum import _excludable
    from ..training.evaluation import held_out_keys, load_or_create_test_set

    if table is None:
        from ..puzzles.cube2x2_bfs import DistanceTable
        table = DistanceTable.load()
    test_set = load_or_create_test_set(cfg.test_set_path, table, list(cfg.depths))
    rng = np.random.default_rng(cfg.seed)
    exclude = _excludable(table, held_out_keys(test_set, table), rng)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    starts: dict[int, int] = {}
    written: dict[int, int] = {}
    total = 0
    with (out / "train.jsonl").open("w") as f:
        for depth in cfg.depths:
            picked = draw_states(table, depth, cfg.per_depth[depth], rng, exclude)
            starts[depth] = len(picked)
            n_rows = 0
            for state in picked:
                for cube, move, d in unroll(table, state, depth, rng):
                    if table.key(cube) in exclude:
                        continue
                    f.write(json.dumps(make_one_move_example(cube, move, d, cfg.move_budget)) + "\n")
                    written[d] = written.get(d, 0) + 1
                    n_rows += 1
                    total += 1
            print(f"depth {depth:2d}: {len(picked):>7,d} starts -> {n_rows:>7,d} rows", flush=True)
    manifest = {
        "seed": cfg.seed,
        "label": "one_optimal_path",
        "move_budget": cfg.move_budget,
        "depths": list(cfg.depths),
        "per_depth": {str(d): cfg.per_depth[d] for d in cfg.depths},
        "unique_states": {str(d): int(table.counts()[d]) for d in cfg.depths},
        "starts": {str(d): starts[d] for d in cfg.depths},
        "examples": {str(d): written[d] for d in sorted(written)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {total} examples -> {out / 'train.jsonl'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML file; unspecified keys use OneMoveConfig defaults")
    p.add_argument("overrides", nargs="*", help="key=value overrides, e.g. seed=1")
    args = p.parse_args(argv)
    build_dataset(load_one_move_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
