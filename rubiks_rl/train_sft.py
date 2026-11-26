"""Supervised fine-tuning on shortest cube undos.

    python -m rubiks_rl.train_sft --config configs/sft.yaml
    python -m rubiks_rl.train_sft --config configs/sft.yaml lr=1e-4 epochs=1

Each jsonl row is one sequence whose assistant reply is already the label.
One forward pass scores every assistant token under the causal mask. The
example loss is the mean cross-entropy of those tokens, including the
end-of-turn token. System and user tokens stay in the forward pass and are
masked out of the loss. A microbatch of `micro_batch_size` sequences is one
Adam step (GRPO still uses that knob only to slice a minibatch).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .env import CubeEnvConfig
from .puzzles import get_puzzle, load_scrambler
from .rollout.chat import ChatFormat
from .rollout.generation import HFBackend
from .training.evaluation import eval_and_log, load_or_create_test_set, select
from .training.logger import RunLogger
from .training.model import load_policy, resolve_device

# Same modules Config targets. Listed here so this dataclass does not subclass Config.
_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class SftConfig:
    """Knobs for teacher forcing. Fields load_policy and eval_and_log read are included
    so those paths can take this config without the GRPO Config dataclass."""

    model_name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "auto"
    device: str = "auto"
    use_lora: bool = True
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_target_modules: list[str] = field(default_factory=lambda: list(_LORA_TARGETS))
    gradient_checkpointing: bool = False
    init_adapter: str | None = None
    enable_thinking: bool | None = False

    data_dir: str = "data/sft/d1-6"
    out_dir: str = "runs/sft_qwen3"
    epochs: int = 2
    lr: float = 1e-4
    warmup_steps: int = 10             # linear warmup, in Adam steps
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    micro_batch_size: int = 4          # sequences per forward; that forward is one Adam step
    seed: int = 0
    log_interval: int = 50

    max_new_tokens: int = 64
    eval_interval: int = 1             # epochs between greedy evals
    eval_depths: list[int] = field(default_factory=lambda: [1, 2, 3, 6])
    eval_n_per_depth: int = 50
    eval_sampled: bool = False
    num_samples: int = 4
    test_set_path: str = "data/test_set_2x2_exact.json"
    gen_batch_size: int = 32

    move_budget: int = 20
    max_turns: int = 10
    history: str = "markov"
    puzzle: str = "2x2"
    gamma: float = 0.9
    strict_format: bool = False
    single_move: bool = False          # one-move system prompt; the tag must contain exactly one move
    format_error_reward: float = 0.0
    undo_penalty: float = 0.0
    waste_penalty: float = 0.0
    wandb_project: str | None = None

    def __post_init__(self):
        assert self.epochs >= 1 and self.micro_batch_size >= 1 and self.eval_interval >= 1
        assert self.warmup_steps >= 0
        assert self.history in ("full", "markov"), self.history


def load_sft_config(path: str | Path | None = None, overrides: list[str] | None = None) -> SftConfig:
    values: dict = {}
    if path:
        values = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        values[key.strip()] = yaml.safe_load(raw)
    known = {f.name for f in dataclasses.fields(SftConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return SftConfig(**values)


def encode_example(messages: list[dict], fmt: ChatFormat) -> tuple[list[int], int]:
    """Token ids, and how many leading tokens are the prompt (loss mask 0).

    The prompt is ChatFormat.prompt_ids on the system and user messages, which
    ends at the assistant generation header. The reply is ChatFormat.encode of
    the assistant text plus the end-of-turn id — the same tokens a rollout
    trains on. The chat template is not re-applied to the assistant text.
    """
    prompt_msgs = [m for m in messages if m["role"] != "assistant"]
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if len(replies) != 1:
        raise ValueError(f"expected one assistant message, got {len(replies)}")
    prompt = fmt.prompt_ids(prompt_msgs)
    reply = fmt.encode(replies[0]) + [fmt.end_of_turn_id]
    return prompt + reply, len(prompt)


def load_examples(data_dir: str, fmt: ChatFormat) -> list[tuple[list[int], int]]:
    path = Path(data_dir) / "train.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no SFT data at {path}; run python -m rubiks_rl.sft.build")
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"Tokenizing {len(rows)} examples from {path}", flush=True)
    return [encode_example(row["messages"], fmt) for row in rows]


def collate_sft(examples: list[tuple[list[int], int]], pad_id: int, device: torch.device):
    """Right-padded rows. loss_mask is 1 on assistant tokens, including end of turn."""
    width = max(len(ids) for ids, _ in examples)
    b = len(examples)
    input_ids = torch.full((b, width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((b, width), dtype=torch.long)
    loss_mask = torch.zeros((b, width), dtype=torch.float32)
    for i, (ids, n_prompt) in enumerate(examples):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        loss_mask[i, n_prompt:n] = 1
    return input_ids.to(device), attention_mask.to(device), loss_mask.to(device)


def sft_loss(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Mean over the microbatch of each sequence's mean CE on assistant tokens.

    Position t of loss_mask marks token t. The logit that predicts it sits at t-1,
    so the prompt stays in the forward pass and only assistant targets (including
    the end-of-turn token) enter the mean. Logits are cropped to the reply span,
    same as sequence_logprobs, to avoid a full [seq, vocab] fp32 slice.
    """
    width = input_ids.shape[1]
    has = loss_mask.bool().any(dim=0)
    start = int(has.nonzero()[0]) if bool(has.any()) else 1
    start = max(start, 1)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                   logits_to_keep=width - start + 1).logits
    per_seq = []
    for i in range(input_ids.shape[0]):
        row = logits[i, :-1].float()                 # predicts input_ids[i, start:]
        target = input_ids[i, start:]
        mask = loss_mask[i, start:]
        nll = F.cross_entropy(row, target, reduction="none")
        per_seq.append((nll * mask).sum() / mask.sum().clamp(min=1))
    return torch.stack(per_seq).mean()


def load_eval_starts(cfg: SftConfig):
    """Scrambles from the shipped test set. The distance table is loaded only if a depth is missing."""
    path = Path(cfg.test_set_path)
    items = json.loads(path.read_text()) if path.exists() else []
    missing = [d for d in cfg.eval_depths if d not in {t["depth"] for t in items}]
    scrambler = load_scrambler(cfg.puzzle, "exact") if missing else None
    test_set = load_or_create_test_set(path, scrambler, list(cfg.eval_depths))
    return select(test_set, cfg.eval_depths, cfg.eval_n_per_depth)


def save_sft_checkpoint(path: Path, model, tokenizer) -> None:
    """LoRA adapter (or full model) plus the tokenizer. No sampler.json."""
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML file; unspecified keys use SftConfig defaults")
    p.add_argument("overrides", nargs="*", help="key=value overrides, e.g. lr=1e-4 epochs=1")
    args = p.parse_args(argv)
    cfg = load_sft_config(args.config, args.overrides)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

    device = resolve_device(cfg.device)
    print(f"Loading {cfg.model_name} on {device}", flush=True)
    model, _ref, tokenizer = load_policy(cfg, device)
    fmt = ChatFormat(tokenizer, None if cfg.enable_thinking is None else {"enable_thinking": cfg.enable_thinking})
    examples = load_examples(cfg.data_dir, fmt)
    backend = HFBackend(model, fmt.pad_id, fmt.stop_ids, cfg.gen_batch_size, tokenizer=tokenizer)
    env_cfg = CubeEnvConfig(move_budget=cfg.move_budget, max_turns=cfg.max_turns, history=cfg.history,
                            strict_format=cfg.strict_format, single_move=cfg.single_move,
                            puzzle=get_puzzle(cfg.puzzle))
    eval_starts = load_eval_starts(cfg)
    logger = RunLogger(out_dir, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1.0, (i + 1) / max(1, cfg.warmup_steps)))

    def run_eval(step: int):
        eval_and_log(step, backend, fmt, eval_starts, env_cfg, cfg, out_dir, logger, rng)

    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(examples))
        model.train()
        losses = []
        t0 = time.time()
        for start in range(0, len(order), cfg.micro_batch_size):
            batch = [examples[int(i)] for i in order[start:start + cfg.micro_batch_size]]
            input_ids, attention_mask, loss_mask = collate_sft(batch, fmt.pad_id, device)
            optimizer.zero_grad(set_to_none=True)
            loss = sft_loss(model, input_ids, attention_mask, loss_mask)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            global_step += 1
            losses.append(float(loss.item()))
            if global_step % cfg.log_interval == 0 or start + cfg.micro_batch_size >= len(order):
                lr = optimizer.param_groups[0]["lr"]
                logger.log({"train/loss": losses[-1], "train/lr": lr, "train/grad_norm": float(grad_norm),
                            "train/epoch": epoch}, global_step)
                print(f"epoch {epoch} step {global_step:6d} | loss {losses[-1]:.4f} | lr {lr:.2e}", flush=True)
        mean_loss = float(np.mean(losses)) if losses else 0.0
        print(f"epoch {epoch} done | loss {mean_loss:.4f} | {time.time() - t0:.0f}s", flush=True)
        logger.log({"train/epoch_loss": mean_loss, "train/epoch": epoch}, global_step)
        if epoch % cfg.eval_interval == 0:
            run_eval(global_step)
        ckpt = out_dir / "checkpoints" / f"epoch{epoch:04d}"
        save_sft_checkpoint(ckpt, model, tokenizer)
        print(f"saved {ckpt}", flush=True)

    logger.close()


if __name__ == "__main__":
    main()
