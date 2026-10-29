"""Print rollouts from an eval run as readable transcripts.

  python scripts/show_rollout.py runs/baseline/rollouts.jsonl --depth 2 --limit 3
  python scripts/show_rollout.py runs/baseline/rollouts.jsonl --solved      # only successes
  python scripts/show_rollout.py runs/baseline/rollouts.jsonl --failed      # only failures
"""

import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--depth", type=int)
    p.add_argument("--solved", action="store_true")
    p.add_argument("--failed", action="store_true")
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--show-system", action="store_true")
    args = p.parse_args()

    shown = 0
    with open(args.path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("error"):
                continue
            if args.depth is not None and r["depth"] != args.depth:
                continue
            if args.solved and not r["solved"] or args.failed and r["solved"]:
                continue
            print("=" * 72)
            print(f"depth {r['depth']}  scramble {r['scramble']}  rollout {r['rollout']}  "
                  f"solved={r['solved']}  moves={' '.join(r['moves']) or '-'}  "
                  f"format_error={r['format_error']}")
            for m in r["messages"]:
                if m["role"] == "system" and not args.show_system:
                    continue
                print(f"\n[{m['role']}]\n{m['content']}")
            shown += 1
            if shown >= args.limit:
                break


if __name__ == "__main__":
    main()
