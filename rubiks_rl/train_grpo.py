"""GRPO training loop.

    python -m rubiks_rl.train_grpo --config configs/overfit.yaml
    python -m rubiks_rl.train_grpo --config configs/sanity.yaml lr=5e-5 out_dir=runs/sanity2
    python -m rubiks_rl.train_grpo --config configs/full.yaml --eval-only

Each step:
  1. sample `batch_size` scrambles, run `group_size` rollouts each
  2. rewards -> GRPO advantages; drop groups whose rewards are all equal
  3. logp_old from the training model and logp_ref from the frozen reference,
     both computed on the sampled tokens before any update
  4. `ppo_epochs` x `num_minibatches` optimizer steps (gradient accumulation
     over micro-batches of `micro_batch_size` sequences)
  5. log; periodically dump sample episodes, evaluate, checkpoint
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .env import CubeEnvConfig
from .puzzles import get_puzzle, load_scrambler
from .rl.advantages import GRPOAdvantage, mixed_groups
from .rl.logprobs import collate, first_model_token, sequence_logprobs, training_sequences
from .rl.loss import policy_loss
from .rollout.chat import ChatFormat
from .rollout.episodes import Episode, run_rollouts
from .rollout.generation import HFBackend
from .training.config import Config, load_config
from .training.curriculum import Curriculum, FixedScrambles
from .training.evaluation import early_stop_update, eval_and_log, held_out_keys, load_or_create_test_set, select
from .training.logger import RunLogger, save_checkpoint, save_samples
from .training.metrics import episode_stats, per_depth_stats
from .training.model import load_policy, reference, resolve_device


# --- one GRPO update ---------------------------------------------------------

def grpo_update(model, ref_model, optimizer, episodes: list[Episode], advantages: list[torch.Tensor],
                cfg: Config, rng: np.random.Generator, pad_id: int, scheduler=None) -> dict:
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()

    # Fixed minibatch / micro-batch partition, so logp_old is computed on exactly
    # the same padded batches as logp_new (ratio is exactly 1 before the first step).
    seqs = training_sequences(episodes, advantages)
    order = rng.permutation(len(seqs))
    minibatches = []
    for mb in np.array_split(order, min(cfg.num_minibatches, len(seqs))):
        micros = []
        for j in range(0, len(mb), cfg.micro_batch_size):
            idx = mb[j:j + cfg.micro_batch_size]
            batch = collate([seqs[i] for i in idx], pad_id, device)
            batch["start"] = first_model_token(batch)
            with torch.no_grad():
                batch["logp_old"] = sequence_logprobs(model, batch["input_ids"], batch["attention_mask"],
                                                      cfg.temperature, batch["start"])
                batch["logp_ref"] = None
                if cfg.kl_coef > 0:
                    with reference(model, ref_model) as ref:
                        batch["logp_ref"] = sequence_logprobs(ref, batch["input_ids"], batch["attention_mask"],
                                                              cfg.temperature, batch["start"])
            micros.append(batch)
        minibatches.append(micros)

    sums = {"policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
    ratio_min, ratio_max, n_steps = float("inf"), float("-inf"), 0
    for _ in range(cfg.ppo_epochs):
        for micros in minibatches:
            n_tokens = sum(float(b["loss_mask"].sum()) for b in micros)
            optimizer.zero_grad(set_to_none=True)
            for b in micros:
                logp_new = sequence_logprobs(model, b["input_ids"], b["attention_mask"], cfg.temperature,
                                             b["start"])
                out = policy_loss(logp_new, b["logp_old"], b["advantages"], b["loss_mask"], b["logp_ref"],
                                  clip_eps=cfg.clip_eps, kl_coef=cfg.kl_coef, num_tokens=n_tokens)
                out.loss.backward()
                sums["policy_loss"] += out.policy_loss.item()
                sums["kl"] += out.kl.item()
                sums["clip_frac"] += out.clip_frac.item()
                ratio_min = min(ratio_min, out.ratio_min.item())
                ratio_max = max(ratio_max, out.ratio_max.item())
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            sums["grad_norm"] += float(grad_norm)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            n_steps += 1

    stats = {k: v / n_steps for k, v in sums.items()}
    stats.update(ratio_min=ratio_min, ratio_max=ratio_max, optimizer_steps=n_steps,
                 lr=lr,
                 train_tokens=sum(sum(ep.loss_mask) for ep in episodes))
    return stats


# --- main ----------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML file; unspecified keys use Config defaults")
    p.add_argument("--eval-only", action="store_true", help="evaluate the initial model and exit")
    p.add_argument("overrides", nargs="*", help="key=value overrides, e.g. lr=1e-5 group_size=4")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

    device = resolve_device(cfg.device)
    print(f"Loading {cfg.model_name} on {device}")
    model, ref_model, tokenizer = load_policy(cfg, device)
    fmt = ChatFormat(tokenizer, None if cfg.enable_thinking is None else {"enable_thinking": cfg.enable_thinking})
    backend = HFBackend(model, fmt.pad_id, fmt.stop_ids, cfg.gen_batch_size, tokenizer=tokenizer)
    env_cfg = CubeEnvConfig(move_budget=cfg.move_budget, max_turns=cfg.max_turns, history=cfg.history,
                            strict_format=cfg.strict_format, single_move=cfg.single_move,
                            puzzle=get_puzzle(cfg.puzzle))
    reward_kw = dict(gamma=cfg.gamma, format_error_reward=cfg.format_error_reward,
                     undo_penalty=cfg.undo_penalty, waste_penalty=cfg.waste_penalty)

    scrambler = load_scrambler(cfg.puzzle, cfg.scramble)
    test_set = load_or_create_test_set(cfg.test_set_path, scrambler, cfg.eval_depths)
    eval_starts = select(test_set, cfg.eval_depths, cfg.eval_n_per_depth)
    logger = RunLogger(out_dir, cfg)

    best_solve: float | None = None
    flat_evals = 0

    def run_eval(step: int) -> bool:
        """Greedy eval. Returns True when the solve rate has stayed flat long enough to stop."""
        nonlocal best_solve, flat_evals
        solve_rate = eval_and_log(step, backend, fmt, eval_starts, env_cfg, cfg, out_dir, logger, rng)
        if solve_rate is None:
            return False
        best_solve, flat_evals, stop = early_stop_update(
            best_solve, flat_evals, solve_rate, cfg.early_stop_min_delta, cfg.early_stop_patience)
        if stop:
            print(f"early stop at step {step}: greedy solve {solve_rate:.3f} "
                  f"has missed {best_solve:.3f} by {cfg.early_stop_min_delta} for {flat_evals} evals",
                  flush=True)
        return stop

    if args.eval_only:
        run_eval(0)
        logger.close()
        return

    if cfg.fixed_scrambles:
        sampler = FixedScrambles(scrambler, rng, cfg.fixed_scrambles, cfg.start_depth)
    else:
        sampler = Curriculum(scrambler, rng, cfg.start_depth, cfg.max_depth, cfg.unlock_threshold,
                             cfg.hard_fraction, cfg.curriculum_window, cfg.curriculum_min_episodes,
                             exclude=held_out_keys(test_set, scrambler))
    estimator = GRPOAdvantage(normalize_std=cfg.normalize_std)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1.0, (i + 1) / max(1, cfg.warmup_steps)))

    if cfg.eval_at_start:
        run_eval(0)

    for step in range(1, cfg.num_steps + 1):
        t0 = time.time()
        scrambles = sampler.sample(cfg.batch_size)
        starts = [s for s in scrambles for _ in range(cfg.group_size)]
        groups = [list(range(i * cfg.group_size, (i + 1) * cfg.group_size)) for i in range(len(scrambles))]
        episodes = run_rollouts(backend, fmt, starts, env_cfg, cfg.max_new_tokens,
                                temperature=cfg.temperature, **reward_kw)
        unlocked = sampler.update([ep.start_depth for ep in episodes], [ep.solved for ep in episodes])
        t_rollout = time.time() - t0

        advantages = estimator.compute(episodes, groups)
        mixed = mixed_groups(episodes, groups)
        keep = [i for g, m in zip(groups, mixed) if m for i in g]

        t1 = time.time()
        update_stats = {}
        if keep:
            update_stats = grpo_update(model, ref_model, optimizer, [episodes[i] for i in keep],
                                       [advantages[i] for i in keep], cfg, rng, fmt.pad_id, scheduler)
        t_update = time.time() - t1

        metrics = {f"train/{k}": v for k, v in episode_stats(episodes).items()}
        for d, s in per_depth_stats(episodes).items():
            metrics[f"train/solve_rate_d{d}"] = s["solve_rate"]
        metrics["train/mixed_group_frac"] = float(np.mean(mixed))
        metrics["train/skipped_groups"] = int(len(mixed) - sum(mixed))
        metrics.update({f"loss/{k}": v for k, v in update_stats.items()})
        metrics["curriculum/max_depth"] = sampler.current
        for d, r in sampler.solve_rates().items():
            metrics[f"curriculum/rolling_solve_d{d}"] = r
        metrics["time/rollout_s"] = t_rollout
        metrics["time/update_s"] = t_update
        if step % cfg.log_interval == 0:
            logger.log(metrics, step)
        print(f"step {step:5d} | depth {sampler.current:2d} | solve {metrics['train/solve_rate']:.3f} "
              f"| reward {metrics['train/reward_mean']:.3f} | mixed {metrics['train/mixed_group_frac']:.2f} "
              f"| fmt_err {metrics['train/format_error_rate']:.3f} "
              f"| kl {update_stats.get('kl', 0):.4f} | clip {update_stats.get('clip_frac', 0):.3f} "
              f"| {t_rollout:.0f}s+{t_update:.0f}s" + ("  ** unlocked next depth **" if unlocked else ""),
              flush=True)

        if step % cfg.sample_interval == 0:
            save_samples(out_dir / "samples" / f"train_step{step:06d}.txt", episodes, cfg.num_samples, rng)
        if step % cfg.eval_interval == 0 and run_eval(step):
            save_checkpoint(out_dir / "checkpoints" / f"step{step:06d}", model, tokenizer, sampler)
            break
        if step % cfg.save_interval == 0 or step == cfg.num_steps:
            save_checkpoint(out_dir / "checkpoints" / f"step{step:06d}", model, tokenizer, sampler)

    logger.close()


if __name__ == "__main__":
    main()
