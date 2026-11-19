"""Fixed held-out test set and evaluation.

The test set is generated once (fixed seed) and saved to disk: up to 50
distinct scrambles per depth, from the same scramble source as training
(random-walk length or exact optimal depth). Training samplers exclude these
states wherever the depth has enough other states to train on (depth 3+ for
the 2x2); the 2x2 only has 9 states one move from solved and 54 at two, so
overlap there is unavoidable.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..env import CubeEnvConfig
from ..rollout.episodes import Episode, run_rollouts
from .logger import RunLogger, save_samples
from .metrics import episode_stats, per_depth_stats

TEST_SET_SEED = 20261028


def load_or_create_test_set(path: str | Path, table, depths: list[int], n_per_depth: int = 50,
                            seed: int = TEST_SET_SEED) -> list[dict]:
    """Fewer than n_per_depth at a depth means the sampler rarely produced anything new there.
    Depths missing from an existing file are generated and appended; each depth has its
    own seed, so a depth's scrambles don't depend on which other depths were requested."""
    path = Path(path)
    items = json.loads(path.read_text()) if path.exists() else []
    missing = [d for d in depths if d not in {t["depth"] for t in items}]
    if not missing:
        return items
    for d in missing:
        rng = np.random.default_rng([seed, d])
        unique = {}
        for s in table.sample(d, 20 * n_per_depth, rng):
            unique.setdefault(table.key(s), s)
            if len(unique) == n_per_depth:
                break
        items += [{"depth": d, "state": s.tolist()} for s in unique.values()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items))
    print(f"Test set: added depths {missing} -> {path} ({len(items)} scrambles)")
    return items


def held_out_keys(test_set: list[dict], table) -> dict[int, set]:
    """Test-set state keys grouped by depth."""
    out: dict[int, set[int]] = {}
    for t in test_set:
        out.setdefault(t["depth"], set()).add(table.key(np.array(t["state"], dtype=np.uint8)))
    return out


def select(test_set: list[dict], depths: list[int], n_per_depth: int) -> list[tuple[np.ndarray, int]]:
    out, count = [], {}
    for t in test_set:
        d = t["depth"]
        if d in depths and count.get(d, 0) < n_per_depth:
            count[d] = count.get(d, 0) + 1
            out.append((np.array(t["state"], dtype=np.uint8), d))
    return out


def evaluate(backend, fmt, starts: list[tuple[np.ndarray, int]], env_cfg: CubeEnvConfig,
             max_new_tokens: int, greedy: bool = True, temperature: float = 1.0,
             gamma: float = 0.99, format_error_reward: float = 0.0,
             undo_penalty: float = 0.0, waste_penalty: float = 0.0) -> tuple[dict, list[Episode]]:
    episodes = run_rollouts(backend, fmt, starts, env_cfg, max_new_tokens, temperature, greedy,
                            gamma, format_error_reward, undo_penalty, waste_penalty)
    return {"overall": episode_stats(episodes), "per_depth": per_depth_stats(episodes)}, episodes


def format_eval_table(result: dict, title: str = "") -> str:
    def f(x, pct=False):
        if x is None:
            return "    -"
        return f"{x * 100:5.1f}%" if pct else f"{x:5.2f}"

    lines = [title, " depth    n   solve   moves  excess  fmt_err"]
    for d, s in result["per_depth"].items():
        lines.append(f"  {d:>3}  {s['n']:>3}  {f(s.get('solve_rate'), True)}  {f(s.get('moves_used'))}  "
                     f"{f(s.get('excess_moves'))}  {f(s.get('format_error_rate'), True)}")
    return "\n".join(lines)


def early_stop_update(best: float | None, streak: int, solve_rate: float, min_delta: float,
                      patience: int) -> tuple[float, int, bool]:
    """Update the best greedy solve rate.

    The first observation sets the baseline and is not a miss. Later evals that
    do not beat that best by `min_delta` add to the streak. `patience` <= 0
    never stops. Returns (best, streak, should_stop).
    """
    if patience <= 0:
        return (solve_rate if best is None else best), 0, False
    if best is None or solve_rate >= best + min_delta:
        return solve_rate, 0, False
    streak += 1
    return best, streak, streak >= patience


def eval_and_log(step: int, backend, fmt, starts, env_cfg: CubeEnvConfig, cfg, out_dir: Path,
                 logger: RunLogger, rng: np.random.Generator) -> float | None:
    """Greedy eval (plus temperature 1.0 if cfg.eval_sampled): print the per-depth table,
    append to eval.txt / eval.jsonl, log metrics, and save a few sample episodes."""
    modes = [("greedy", True)] + ([("sampled", False)] if cfg.eval_sampled else [])
    greedy_solve = None
    for name, greedy in modes:
        t0 = time.time()
        result, eps = evaluate(backend, fmt, starts, env_cfg, cfg.max_new_tokens, greedy=greedy,
                               temperature=1.0, gamma=cfg.gamma,
                               format_error_reward=cfg.format_error_reward,
                               undo_penalty=cfg.undo_penalty, waste_penalty=cfg.waste_penalty)
        table_txt = format_eval_table(result, f"eval ({name}) at step {step}")
        print(table_txt)
        with open(out_dir / "eval.txt", "a") as f:
            f.write(table_txt + "\n\n")
        with open(out_dir / "eval.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "mode": name, **result}) + "\n")
        metrics = {f"eval_{name}/{k}": v for k, v in result["overall"].items()}
        for d, s in result["per_depth"].items():
            metrics.update({f"eval_{name}/{k}_d{d}": v for k, v in s.items() if k != "n"})
        metrics[f"eval_{name}/time_s"] = time.time() - t0
        logger.log(metrics, step)
        save_samples(out_dir / "samples" / f"eval_{name}_step{step:06d}.txt", eps, cfg.num_samples, rng)
        if name == "greedy":
            greedy_solve = result["overall"].get("solve_rate")
    return greedy_solve
