"""Clipped policy loss with a k3 KL penalty to a frozen reference.

All per-token tensors are [batch, seq] and aligned on token index: position t
holds the value for token t (its logprob given tokens < t). `mask` is the loss
mask (1 = model-generated token).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LossOutput:
    loss: torch.Tensor          # what to backprop
    policy_loss: torch.Tensor
    kl: torch.Tensor            # mean k3 KL to the reference
    value_loss: torch.Tensor    # zero until a PPO critic is added
    clip_frac: torch.Tensor     # share of tokens where the clipped branch was active
    ratio_min: torch.Tensor
    ratio_max: torch.Tensor


def policy_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    logp_ref: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    kl_coef: float = 0.02,
    num_tokens: float | None = None,
    value_loss: torch.Tensor | None = None,
    vf_coef: float = 0.0,
) -> LossOutput:
    """Token-mean over masked tokens. `num_tokens` is the normalizer; pass the
    masked-token count of the whole minibatch when accumulating gradients over
    micro-batches so the sum equals the full-batch mean."""
    mask = mask.to(logp_new.dtype)
    n = mask.sum() if num_tokens is None else torch.as_tensor(num_tokens, dtype=logp_new.dtype)
    n = n.clamp(min=1.0)

    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    pg = -torch.minimum(unclipped, clipped)
    pg_loss = (pg * mask).sum() / n

    if logp_ref is not None:
        # k3 estimator of KL(new || ref); clamped so exp() cannot overflow.
        log_r = torch.clamp(logp_ref - logp_new, -20.0, 20.0)
        kl_tok = torch.exp(log_r) - log_r - 1
        kl = (kl_tok * mask).sum() / n
    else:
        kl = torch.zeros((), device=logp_new.device)

    if value_loss is None:
        value_loss = torch.zeros((), device=logp_new.device)

    loss = pg_loss + kl_coef * kl + vf_coef * value_loss

    with torch.no_grad():
        is_clipped = ((ratio > 1 + clip_eps) & (advantages > 0)) | ((ratio < 1 - clip_eps) & (advantages < 0))
        clip_frac = (is_clipped.to(mask.dtype) * mask).sum() / n
        valid = mask.bool()
        r = ratio[valid] if valid.any() else torch.ones(1, device=ratio.device)

    return LossOutput(loss=loss, policy_loss=pg_loss.detach(), kl=kl.detach(),
                      value_loss=value_loss.detach(), clip_frac=clip_frac,
                      ratio_min=r.min(), ratio_max=r.max())
