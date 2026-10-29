# rubiks_rl

Starter kit for post-training an LLM with RL to solve a 2x2 Rubik's cube,
**closed-loop with variable-length move chunks**: each turn the model sees the
sticker layout, replies with any reasoning plus `<moves>R U' F2</moves>`
(one move or several), the moves are applied, and it sees the new state.

The model only ever writes text. All cube logic lives in this code.

## Setup

```sh
pip install -r requirements.txt
python -m pytest -q tests      # first run builds the distance table (~20 s, cached in data/)
```

## What's here

| File | What it does |
|---|---|
| `rubiks_rl/cube.py` | 2x2 simulator (24-sticker array, R/U/F moves), text rendering, move parsing |
| `rubiks_rl/distances.py` | Exact distance-to-solved for all 3,674,160 states via BFS. Sample scrambles at an exact optimal depth, get optimal moves |
| `rubiks_rl/env.py` | The multi-turn episode: system prompt, `<moves>` parsing, move budget, reward, full transcript |
| `rubiks_rl/policies.py` | Any OpenAI-compatible endpoint as a policy (vLLM, OpenAI, OpenRouter...), plus random and oracle policies for sanity checks |
| `scripts/eval_baseline.py` | Measures a model before training: solve rate per depth, mixed-group rate, moves over optimal, chunk sizes |
| `scripts/show_rollout.py` | Prints transcripts from an eval run |

## Step 1: measure your base model

Serve a small open model with vLLM, then evaluate it:

```sh
vllm serve Qwen/Qwen3-1.7B --port 8000
python scripts/eval_baseline.py --model Qwen/Qwen3-1.7B \
    --base-url http://localhost:8000/v1 --api-key none --depths 1 2 3 4 5 6
python scripts/show_rollout.py runs/baseline/rollouts.jsonl --depth 1 --failed
```

Or try a hosted model (set `OPENAI_API_KEY`, or point `--base-url` at another provider):

```sh
python scripts/eval_baseline.py --model gpt-4.1-mini --depths 1 2 3 --n 10 --g 4 --out runs/gpt
```

Sanity checks that need no model:

```sh
python scripts/eval_baseline.py --policy oracle   # 100% solved, 0 excess moves
python scripts/eval_baseline.py --policy random   # ~16% at depth 1, near 0 by depth 3
```

**Read the `mixed` column.** It's the fraction of scrambles whose G rollouts had
some successes and some failures. Those are the only groups that give GRPO a
nonzero gradient. Start the curriculum at the deepest depth where `mixed` is
still reasonably high.

For reference, a uniformly random policy gets about 16% solve / 66% mixed at depth 1
and falls off fast after that (2.5% at depth 2, under 1% at depth 3).

## Useful knobs

- `--history markov` sends only the current state each turn instead of the whole chat
  (shorter prompts; the cube is fully observed, so nothing is lost).
- `--move-budget`, `--max-turns` cap episode length.
- `--temperature -1` omits temperature for reasoning models that reject it.
- Eval sets are fixed by `--seed`, so runs with the same seed see the same scrambles.

## Next: the GRPO loop

`run_episode(policy, state, config)` returns the full transcript and reward, which is
everything a GRPO step needs: run G episodes per scramble, compute group-relative
advantages, and apply each episode's advantage to every assistant token in its
transcript (prompt and environment tokens masked out).
