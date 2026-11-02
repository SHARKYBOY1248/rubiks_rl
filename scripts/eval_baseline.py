"""Measure where a model starts before any RL.

For each optimal depth d, sample N scrambles whose shortest solution is
exactly d moves, run G rollouts per scramble, and report:

  solve      fraction of all rollouts that solved the cube
  any@G      fraction of scrambles solved by at least one of the G rollouts
  fmt_err    fraction of rollouts that ended on a missing/invalid <moves> tag
  chunk      average moves per turn the model chose to send

Examples
  # a local model served by vLLM (vllm serve Qwen/Qwen3-1.7B --port 8000)
  python scripts/eval_baseline.py --model Qwen/Qwen3-1.7B \
      --base-url http://localhost:8000/v1 --api-key none

  # a hosted model (reads OPENAI_API_KEY)
  python scripts/eval_baseline.py --model gpt-4.1-mini --depths 1 2 3 --n 10 --g 4

  # sanity checks, no API needed
  python scripts/eval_baseline.py --policy oracle
  python scripts/eval_baseline.py --policy random
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rubiks_rl.env import CubeEnvConfig, run_episode  # noqa: E402
from rubiks_rl.policies import openai_policy, oracle_policy, random_policy  # noqa: E402
from rubiks_rl.puzzles.cube2x2 import render  # noqa: E402
from rubiks_rl.puzzles.cube2x2_bfs import DistanceTable  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["api", "random", "oracle"], default="api")
    p.add_argument("--model", help="model name for --policy api")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=1.0,
                   help="sampling temperature; pass a negative value to omit it (some reasoning models reject it)")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--extra-body", default=None,
                   help="JSON object merged into the chat API request body. "
                        "Thinking is always sent as disabled.")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--n", type=int, default=20, help="scrambles per depth")
    p.add_argument("--g", type=int, default=8, help="rollouts per scramble")
    p.add_argument("--move-budget", type=int, default=20)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--history", choices=["full", "markov"], default="full")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/baseline")
    args = p.parse_args()

    table = DistanceTable.load()
    rng = np.random.default_rng(args.seed)

    if args.policy == "api":
        if not args.model:
            p.error("--model is required for --policy api")
        temp = None if args.temperature < 0 else args.temperature
        extra = json.loads(args.extra_body) if args.extra_body else None
        policy = openai_policy(args.model, args.base_url, args.api_key, temp, args.max_tokens,
                               extra_body=extra)
        label = args.model
    elif args.policy == "random":
        policy = random_policy(np.random.default_rng(args.seed + 1))
        label = "random"
    else:
        policy = oracle_policy(table)
        label = "oracle"

    cfg = CubeEnvConfig(move_budget=args.move_budget, max_turns=args.max_turns, history=args.history)

    # Fixed eval set: same seed -> same scrambles, so runs are comparable.
    jobs = []
    for d in args.depths:
        for s_idx, state in enumerate(table.sample(d, args.n, rng)):
            for g in range(args.g):
                jobs.append((d, s_idx, g, state))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"

    def work(job):
        d, s_idx, g, state = job
        try:
            r = run_episode(policy, state, cfg, optimal_length=d)
            return {
                "depth": d, "scramble": s_idx, "rollout": g,
                "start_state": render(state),
                "solved": r.solved, "reward": r.reward,
                "moves": r.moves, "chunks": r.chunks, "turns": r.turns,
                "format_error": r.format_error, "excess": r.excess_moves,
                "error": None, "messages": r.messages,
            }
        except Exception as e:  # API failure etc.
            return {"depth": d, "scramble": s_idx, "rollout": g, "error": repr(e)}

    print(f"Evaluating {label}: depths {args.depths}, {args.n} scrambles x {args.g} rollouts "
          f"= {len(jobs)} episodes")
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(args.workers) as pool, open(rollouts_path, "w") as f:
        for i, res in enumerate(pool.map(work, jobs), 1):
            results.append(res)
            f.write(json.dumps(res) + "\n")
            if i % max(1, len(jobs) // 20) == 0:
                print(f"  {i}/{len(jobs)} episodes ({time.time() - t0:.0f}s)", flush=True)

    summary = summarize(results, args.depths)
    print_table(label, summary)
    saved_args = {k: v for k, v in vars(args).items() if k != "api_key"}
    (out_dir / "summary.json").write_text(json.dumps(
        {"label": label, "args": saved_args, "per_depth": summary}, indent=2))
    print(f"\nWrote {rollouts_path} and {out_dir / 'summary.json'}")


def summarize(results, depths):
    summary = {}
    for d in depths:
        rs = [r for r in results if r["depth"] == d and r.get("error") is None]
        errors = sum(1 for r in results if r["depth"] == d and r.get("error"))
        groups = {}
        for r in rs:
            groups.setdefault(r["scramble"], []).append(r["solved"])
        chunks = [len(c) for r in rs for c in r["chunks"]]
        summary[d] = {
            "episodes": len(rs),
            "api_errors": errors,
            "solve": _mean([r["solved"] for r in rs]),
            "any_at_g": _mean([any(v) for v in groups.values()]),
            "fmt_err": _mean([r["format_error"] for r in rs]),
            "chunk": _mean(chunks),
            "turns": _mean([r["turns"] for r in rs]),
        }
    return summary


def _mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def print_table(label, summary):
    def f(x, pct=True):
        if x is None:
            return "   -  "
        return f"{x * 100:5.1f}%" if pct else f"{x:6.2f}"

    print(f"\n{label}")
    print(" depth   solve   any@G  fmt_err  chunk  turns")
    for d, s in summary.items():
        print(f"  {d:>3}   {f(s['solve'])}  {f(s['any_at_g'])}  {f(s['fmt_err'])}  "
              f"{f(s['chunk'], False)} {f(s['turns'], False)}"
              + (f"   ({s['api_errors']} api errors)" if s["api_errors"] else ""))


if __name__ == "__main__":
    main()
