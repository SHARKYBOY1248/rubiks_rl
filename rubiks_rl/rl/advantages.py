"""Advantage estimators: episodes + groups -> per-token advantages.

Output is one float tensor per episode, the same length as `episode.token_ids`,
nonzero only where `loss_mask` is 1. GRPO gives every model token in an episode
the same value; a PPO critic would give each turn its own value.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from ..rollout.episodes import Episode


class AdvantageEstimator(ABC):
    @abstractmethod
    def compute(self, episodes: list[Episode], groups: list[list[int]]) -> list[torch.Tensor]:
        """groups: lists of indices into `episodes` that share a start state."""


class GRPOAdvantage(AdvantageEstimator):
    """A = (R - mean_group) / (std_group + eps), or R - mean_group with normalize_std=False
    (Dr. GRPO). std is the population std (ddof=0)."""

    def __init__(self, normalize_std: bool = True, eps: float = 1e-6):
        self.normalize_std = normalize_std
        self.eps = eps

    def episode_advantages(self, episodes: list[Episode], groups: list[list[int]]) -> np.ndarray:
        adv = np.zeros(len(episodes))
        for group in groups:
            r = np.array([episodes[i].reward for i in group], dtype=np.float64)
            a = r - r.mean()
            if self.normalize_std:
                a = a / (r.std() + self.eps)
            adv[group] = a
        return adv

    def compute(self, episodes, groups):
        adv = self.episode_advantages(episodes, groups)
        return [torch.tensor(ep.loss_mask, dtype=torch.float32) * float(a)
                for ep, a in zip(episodes, adv)]


class PPOAdvantage(AdvantageEstimator):
    """Per-turn GAE from a critic V(cube state at the start of each turn).

    Planned shape: values V_t for each Turn t (from `turn.state`), terminal
    reward at the last turn, delta_t = r_t + gamma_t * V_{t+1} - V_t, GAE over
    turns, and each turn's advantage broadcast over its token span
    [turn.start, turn.end). The critic itself is not specified yet.
    """

    def __init__(self, critic=None, lam: float = 0.95):
        self.critic = critic
        self.lam = lam

    def compute(self, episodes, groups):
        raise NotImplementedError("PPO critic not specified yet")


def mixed_groups(episodes: list[Episode], groups: list[list[int]], tol: float = 1e-9) -> list[bool]:
    """True for groups whose rewards are not all equal (the only ones with a GRPO signal)."""
    return [float(np.ptp([episodes[i].reward for i in g])) > tol for g in groups]
