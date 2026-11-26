"""All training knobs in one dataclass, loadable from YAML with CLI overrides.

    cfg = load_config("configs/overfit.yaml", ["lr=1e-4", "group_size=4"])
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    puzzle: str = "2x2"                  # a name registered in rubiks_rl/puzzles/__init__.py

    # --- model ---
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "auto"                  # auto (bf16 on CUDA, fp32 otherwise) | bfloat16 | float16 | float32
    device: str = "auto"                 # auto | cuda | mps | cpu
    use_lora: bool = True                # reference model = same weights with the adapter disabled
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    gradient_checkpointing: bool = False
    init_adapter: str | None = None      # start from a saved LoRA checkpoint directory
    enable_thinking: bool | None = None  # Qwen3 chat templates: false = no <think> block; null = template default

    # --- optimization ---
    lr: float = 1e-5
    warmup_steps: int = 10               # linear LR warmup, in optimizer steps (Adam's first steps are ~lr-sized on every weight)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    num_steps: int = 2000
    ppo_epochs: int = 1                  # K passes over each batch
    num_minibatches: int = 1             # optimizer steps per epoch = num_minibatches
    micro_batch_size: int = 4            # sequences per forward/backward (gradient accumulation); a sequence
                                         # is one episode with full history, one turn with markov

    # --- GRPO ---
    batch_size: int = 32                 # scrambles per step
    group_size: int = 8                  # rollouts per scramble (G)
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    kl_reference: str = "base"           # base | init. init = a frozen copy of init_adapter
    normalize_std: bool = True           # False = Dr. GRPO (A = R - mean)

    # --- reward / environment ---
    gamma: float = 0.9                   # reward = gamma ** moves_used when solved
    format_error_reward: float = 0.0     # missing/invalid <moves> tag (0 = same as an unsolved cube)
    undo_penalty: float = 0.0            # subtracted per immediate inverse (R then R')
    waste_penalty: float = 0.0           # subtracted per move written in a tag but not applied (budget)
    move_budget: int = 20
    max_turns: int = 10
    history: str = "markov"              # markov: each turn sees only system prompt + current state; full: whole chat
    strict_format: bool = False         # reply must be exactly one <moves> tag, after stripping whitespace
    single_move: bool = False            # one-move system prompt; the tag must contain exactly one move

    # --- generation ---
    max_new_tokens: int = 256            # per model turn
    temperature: float = 1.0
    gen_batch_size: int = 128            # sequences per generate() call

    # --- curriculum ---
    scramble: str = "random_walk"        # random_walk: depth = number of random scramble moves (any puzzle)
                                         # exact: depth = optimal solution length (needs the puzzle's solver; 2x2 only)
    start_depth: int = 1
    max_depth: int = 11                  # exact 2x2: at most 11 (God's number)
    unlock_threshold: float = 0.8
    hard_fraction: float = 0.8           # share of each batch at the current max depth
    curriculum_window: int = 256         # episodes in the rolling solve rate, per depth
    curriculum_min_episodes: int = 64    # don't unlock before this many episodes at the max depth
    fixed_scrambles: int = 0             # >0: overfit mode, train on this many fixed scrambles at start_depth

    # --- evaluation ---
    eval_interval: int = 50
    eval_at_start: bool = True
    early_stop_patience: int = 0        # stop after this many greedy evals that miss the best solve rate; 0 = off
    early_stop_min_delta: float = 0.01  # a greedy eval must beat the best solve rate by this much to reset patience
    eval_depths: list[int] = field(default_factory=lambda: list(range(1, 12)))
    eval_n_per_depth: int = 50
    eval_sampled: bool = False           # also evaluate at temperature 1.0
    test_set_path: str | None = None     # default: data/test_set_<puzzle>_<scramble>.json

    # --- logging / checkpoints ---
    out_dir: str = "runs/grpo"
    log_interval: int = 1
    sample_interval: int = 25            # write a few full episodes as text
    num_samples: int = 4
    save_interval: int = 200
    wandb_project: str | None = "rubiks_rl"   # used only if wandb is installed; null disables
    seed: int = 0

    def __post_init__(self):
        assert 1 <= self.start_depth <= self.max_depth
        assert self.history in ("full", "markov"), self.history
        assert self.scramble in ("random_walk", "exact"), self.scramble
        if self.test_set_path is None:
            self.test_set_path = f"data/test_set_{self.puzzle}_{self.scramble}.json"
        assert self.ppo_epochs >= 1 and self.num_minibatches >= 1 and self.micro_batch_size >= 1
        assert self.early_stop_patience >= 0
        assert self.early_stop_min_delta >= 0
        assert self.kl_reference in ("base", "init"), self.kl_reference
        if self.kl_reference == "init" and not self.init_adapter:
            raise ValueError("kl_reference 'init' requires init_adapter")


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    values: dict = {}
    if path:
        values = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        values[key.strip()] = yaml.safe_load(raw)
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**values)
