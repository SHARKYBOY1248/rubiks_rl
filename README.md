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

```
rubiks_rl/
  puzzles/              WHAT is being solved (one file per puzzle)
    base.py               PuzzleSpec: the interface every puzzle provides; shared <moves> parser
    cube2x2.py            2x2 simulator (24 stickers, R/U/F), rendering, system prompt, PUZZLE spec
    scramble.py           RandomWalkScrambler: depth = number of random moves (works for any puzzle)
    cube2x2_bfs.py        exact distance-to-solved for all 3,674,160 2x2 states (optional extra
                          that only small puzzles get: `scramble: exact`; never the reward)
    __init__.py           registry: get_puzzle("2x2"), load_scrambler("2x2", "random_walk" | "exact")
  env.py                THE RULES of an episode, for any puzzle: observations, move budget, turn limit
  policies.py           API / random / oracle policies for baseline evals
  rollout/              PLAYING episodes with an LLM
    chat.py               token sequence built with the model's chat template
    generation.py         generation backend (HF generate now, vLLM later)
    episodes.py           batched multi-turn rollouts + token-level records (loss mask, per-turn states)
  rl/                   THE ALGORITHM math (shared by GRPO and a future PPO)
    rewards.py            gamma ** moves_used if solved
    advantages.py         GRPOAdvantage, PPOAdvantage stub
    loss.py               clipped policy loss + KL; value-loss slot
    logprobs.py           padding episodes into tensors, per-token logprobs
  training/             RUN INFRASTRUCTURE (shared by every train_*.py)
    config.py             all knobs in one dataclass, YAML + CLI overrides
    model.py              load the model (+LoRA) and the frozen reference
    curriculum.py         scramble sampling by depth (scramble length, or exact optimal depth)
    evaluation.py         held-out test set and per-depth eval
    metrics.py            episode statistics
    logger.py             metrics.jsonl / wandb, sample transcripts, checkpoints
  sft/
    build.py            shortest-undo chat jsonl from a BFS (no full distance table)
  train_grpo.py         entry point: the GRPO update + main loop
  train_sft.py          teacher forcing; one microbatch of sequences is one Adam step
  chat.py               open a browser chat with a finished run (base + LoRA)
  chat_server.py        FastAPI: cube moves, exact observation prompt, generate
  static/chat.html      2x2 net + freeform chat UI
scripts/
  eval_baseline.py      measure a model before training (any OpenAI-compatible endpoint)
  show_rollout.py       print transcripts from an eval run
configs/                tiny / overfit / sanity / full, plus sft and grpo_from_sft
```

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

## Step 2: GRPO training

```sh
python -m rubiks_rl.train_grpo --config configs/<name>.yaml [key=value ...]
```

Any `Config` field (`rubiks_rl/config.py`) can be overridden on the command line,
e.g. `lr=5e-5 group_size=4 out_dir=runs/try2`. Runs write to `out_dir`:
`metrics.jsonl` (plus wandb if installed; `wandb_project=null` disables it),
`eval.txt` / `eval.jsonl`, `samples/*.txt` (full episodes as readable text),
`checkpoints/stepNNNNNN/` (LoRA adapter + tokenizer + curriculum state).

**0. Tiny local test (laptop).** Qwen3-0.6B (thinking off), 4 fixed depth-1
scrambles x 8 rollouts, 20 steps, small learning rate. Only checks that the loop
runs and lets you read what it does in `runs/tiny/samples/`; ~1 min/step on a laptop.

```sh
python -m rubiks_rl.train_grpo --config configs/tiny.yaml
```

**1. Overfit test (run this first on a GPU).** 8 fixed depth-1 scrambles, 8 rollouts each.
Train solve rate should go to ~100% within tens of steps. If it doesn't, the
pipeline is broken; check `samples/` before anything else.

```sh
python -m rubiks_rl.train_grpo --config configs/overfit.yaml
```

**2. Sanity run.** Curriculum limited to depths 1-2, Qwen2.5-0.5B-Instruct,
32 scrambles x 8 rollouts per step. Expect depth 2 to unlock and both depths to
climb; eval covers depths 1-3.

```sh
python -m rubiks_rl.train_grpo --config configs/sanity.yaml
```

**3. Full curriculum.** Depth 1 to 11 with Qwen2.5-1.5B-Instruct, unlocking the
next depth when the rolling solve rate at the current max depth exceeds 80%.
Greedy + temperature-1.0 eval on all depths every 100 steps.

```sh
python -m rubiks_rl.train_grpo --config configs/full.yaml
```

Evaluate a model without training (base model, or a checkpoint via `init_adapter`):

```sh
python -m rubiks_rl.train_grpo --config configs/full.yaml --eval-only
python -m rubiks_rl.train_grpo --config configs/full.yaml --eval-only \
    init_adapter=runs/full/checkpoints/step001000
```

## Supervised fine-tuning, then GRPO

Teacher forcing on shortest undos, then GRPO from that adapter. Each SFT
example is one Markov turn: the system prompt, the cube at 0 moves used, and
a single `<moves>` tag that undoes the scramble. Depths 1-6 come from a BFS
out to the deepest requested depth (about 62k states visited through depth 6;
about 50k of those are at depth 6). States
that also sit in the held-out test set stay in the SFT data. Greedy eval still
reads `data/test_set_2x2_exact.json`.

```sh
python -m rubiks_rl.sft.build --config configs/sft_data.yaml
python -m rubiks_rl.train_sft --config configs/sft.yaml
python -m rubiks_rl.train_grpo --config configs/grpo_from_sft.yaml
```

Same CLI overrides as GRPO (`lr=1e-4`, and so on). `sft.build` writes
`data/sft/d1-6/train.jsonl` and `manifest.json` (seed, requested depths,
per-depth counts, unique states found, examples written). `per_depth` is one
int for every depth, or a map such as `{1: 8000, 6: 20000}`. A depth with
fewer states than requested (depth 1 has 9) is repeated until the count is
filled; a larger depth is sampled without repeating a state.

`train_sft` is teacher forcing. The full reply is already in the row, and one
forward pass scores every assistant token, including the end-of-turn token.
System and user tokens stay in the pass and are masked out of the loss.
`micro_batch_size` sequences are one Adam step here. GRPO still uses that knob
only to slice a minibatch and accumulate gradients. With about 48,000 examples
and `micro_batch_size: 4`, an epoch is about 12,000 Adam steps. `warmup_steps`
is a linear warmup over those steps. `eval_interval` is counted in epochs
(`1` = greedy eval at the end of every epoch) and `eval.txt` has the same
columns as GRPO: depth, n, solve, moves, excess, fmt_err. Depth 1 has 9 states
in the test file, so `n` is 9 there. A good checkpoint solves depth 1 in about
one move (excess near 0) and is around 80% at depth 3.

Checkpoints are the LoRA adapter and tokenizer at
`runs/sft_qwen3/checkpoints/epoch0002/` (no `sampler.json`).

`grpo_from_sft.yaml` keeps training that adapter. `kl_reference: init` loads a
frozen copy of the SFT adapter as the KL target, with `kl_coef: 0.0001`.
`scramble: exact` means depth is the optimal solution length, and
`fixed_scrambles: 0` draws a new scramble every step. The curriculum still
unlocks the next depth when the rolling solve rate at the current max depth
exceeds 80%, from depth 1 up to 6. The run writes to `runs/grpo_from_sft`.
Batch size, group size, learning rate,
step count, move budget, Markov history, and the 50-step greedy eval stay at
their `Config` defaults. The default `kl_reference: base` is unchanged: LoRA
KL still targets the base model with the adapter off.

## Chat with a trained run

After a run has written `checkpoints/stepNNNNNN/` (LoRA adapter) and `config.yaml`:

```sh
python -m rubiks_rl.chat --run runs/overfit
python -m rubiks_rl.chat --run runs/overfit --checkpoint step000100
python -m rubiks_rl.chat --run runs/grpo_from_sft --checkpoint step001000
```

Overfit checkpoints still load from `runs/<run>/checkpoints/step000100/`. The GRPO
adapters are not in the git repo. A checkpoint name that is not on disk loads
from the private model repo `sharkyboy1248/rubiks-grpo-qwen3/<step>`
(`step000200`, `step000400`, `step000600`, `step000800`, `step001000`) via
`PeftModel.from_pretrained(..., subfolder=step)`. Log in with `hf auth login`
using a token that can read that private repo. If `hf auth login` says you are
already logged in and the Hub still returns 404, the saved token has no read
access: run `hf auth login --force`. Weights stay in the Hugging Face cache.
`--base` still loads the base model with no adapter.

This loads the **post-trained** policy (base model + that run's adapter), then opens a local page with:

- a 2D cube you can turn with `R U F R' U' F' R2 U2 F2`
- **Insert observation**, which copies the exact training user prompt for the current cube / moves-left / budget into the chat box (edit before sending)
- **Apply last reply**, which reads the last `<moves>` tag and turns the cube
- a freeform chat whose system prompt is whatever you put in the box
- a large **Markov** vs **Full history** banner; Markov still *shows* the whole thread, but each send only gives the model the system prompt + the latest user message

### How it fits together

| File | Role |
|---|---|
| `rollout/episodes.py` | Batched multi-turn episodes. Per episode: full token ids, loss mask (1 = model token), per-turn token spans + cube state + moves, moves used, solved, format error, reward, start depth. Same rules as `env.run_episode` (a test checks they agree) |
| `rollout/chat.py` | Builds the token sequence incrementally with the model's chat template: env observations are user messages, replies are assistant messages |
| `rollout/generation.py` | `GenerationBackend` protocol + `HFBackend` (batched `model.generate`, raw softmax sampling, returns the exact sampled ids). Swap in vLLM here |
| `rl/rewards.py` | `gamma ** moves_used` if solved (per move), else 0; `format_error_reward` on a bad/missing tag |
| `rl/advantages.py` | `AdvantageEstimator`; `GRPOAdvantage` (`normalize_std=False` = Dr. GRPO); `PPOAdvantage` stub for a per-turn critic |
| `rl/loss.py` | Clipped policy loss + k3 KL to the reference, token mean over model tokens; value-loss slot for PPO |
| `training/curriculum.py` | Samples scrambles by depth from the configured scramble source; unlocks depths on rolling solve rate; `FixedScrambles` for the overfit test |
| `training/evaluation.py` | Held-out test set (`data/test_set_<puzzle>_<scramble>.json`, created once with a fixed seed) and per-depth eval: solve rate, moves, excess over the depth label, format errors |
| `train_grpo.py` | Main loop: rollouts, advantages, skip all-equal groups, logp_old / logp_ref on the training model, K epochs x minibatches with gradient accumulation, logging, eval, checkpoints |

Adding things later:

- **A new puzzle** (e.g. 3x3): write `puzzles/cube3x3.py` with a `PUZZLE = PuzzleSpec(...)`,
  register it in `puzzles/__init__.py`, and set `puzzle: 3x3` in the config. The default
  curriculum (`scramble: random_walk`) only needs the puzzle's `random_scramble`, so no
  solver is required.
- **A new algorithm** (e.g. PPO): add `train_ppo.py` next to `train_grpo.py`, reusing
  `rollout/`, `training/`, and `rl/` (fill in `PPOAdvantage` and the value-loss slot).

Notes:

- `history: markov` (default) gives the model only the system prompt and the current state
  each turn, so every turn is its own short training sequence. `history: full` keeps the
  whole chat as one growing sequence. Either way the reward and the GRPO advantage are per
  episode and apply to every turn's tokens.
- Curriculum depth (`scramble`): `random_walk` (default, any puzzle) labels a scramble by
  how many random moves made it. That is an upper bound on the optimal solution: on the
  2x2 it is exact up to 3 moves, still right ~75% of the time at 7, and saturates past ~10
  (a fully random cube averages ~8.6 optimal moves). So `excess_moves` can be negative and
  depths past ~10 are all "fully scrambled". `exact` (2x2 only) uses the BFS table to pick
  scrambles by optimal depth. Neither ever enters the reward.
- logp_old is recomputed by the training model on the exact sampled tokens, on the
  same micro-batches used for the update, so the ratio is 1 before the first step.
- With LoRA (default) the reference model is the same network with the adapter disabled
  (`kl_reference: base`). `kl_reference: init` freezes a second copy of `init_adapter`
  and uses that policy as the KL target, which is how GRPO continues from an SFT adapter.
- Held-out states are excluded from GRPO sampling wherever they're under half of what the
  sampler produces at that depth (depth 3 and up on the 2x2). Depths 1 and 2 have only
  9 and 54 states, so the test set necessarily overlaps GRPO there. SFT data keeps every
  sampled state, including ones that also appear in the test set.
- Memory: scoring computes a fp32 `[seq_len, vocab]` slice per sequence. Lower
  `micro_batch_size` (and enable `gradient_checkpointing`) if you run out.
- `lr` uses a linear warmup (`warmup_steps`): Adam's first steps move every LoRA weight
  by about `lr`, and without warmup a 1e-4 first step shifted some token logprobs by >10 nats.
