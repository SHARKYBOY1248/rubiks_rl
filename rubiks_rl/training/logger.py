"""Run outputs: metrics (JSONL + optional wandb), readable sample episodes, checkpoints."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from ..rollout.episodes import Episode, format_episode


class RunLogger:
    """Always writes metrics.jsonl; also logs to wandb if it is installed and enabled."""

    def __init__(self, out_dir: Path, cfg):
        self.file = open(out_dir / "metrics.jsonl", "a")
        self.wandb = None
        if cfg.wandb_project:
            try:
                import wandb
                self.wandb = wandb
                wandb.init(project=cfg.wandb_project, name=out_dir.name, dir=str(out_dir),
                           config=dataclasses.asdict(cfg))
            except ImportError:
                pass

    def log(self, metrics: dict, step: int):
        self.file.write(json.dumps({"step": step, **metrics}) + "\n")
        self.file.flush()
        if self.wandb:
            self.wandb.log(metrics, step=step)

    def close(self):
        self.file.close()
        if self.wandb:
            self.wandb.finish()


def save_samples(path: Path, episodes: list[Episode], n: int, rng: np.random.Generator):
    """A few episodes as readable text, solved and unsolved mixed in when possible."""
    solved = [e for e in episodes if e.solved]
    failed = [e for e in episodes if not e.solved]
    picks = []
    for pool, k in ((solved, n // 2), (failed, n - n // 2)):
        picks += [pool[i] for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join("=" * 72 + "\n" + format_episode(e) for e in picks) + "\n")


def save_checkpoint(path: Path, model, tokenizer, sampler):  # tokenizer kept for call-site compatibility
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    (path / "sampler.json").write_text(json.dumps(sampler.state_dict()))
