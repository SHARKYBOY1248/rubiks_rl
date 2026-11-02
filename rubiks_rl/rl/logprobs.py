"""Batching episodes into padded tensors and scoring token logprobs with a model."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..rollout.episodes import Episode


@dataclass
class TrainSequence:
    """One row of a training batch: a full episode (full history) or one turn (markov)."""
    token_ids: list[int]
    loss_mask: list[int]
    advantages: torch.Tensor


def training_sequences(episodes: list[Episode], advantages: list[torch.Tensor]) -> list[TrainSequence]:
    """Split each episode (and its per-token advantages) into its independent sequences."""
    out = []
    for ep, adv in zip(episodes, advantages):
        for start, end in ep.sequences():
            out.append(TrainSequence(ep.token_ids[start:end], ep.loss_mask[start:end], adv[start:end]))
    return out


def collate(seqs: list[TrainSequence], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Right-padded [B, T] tensors aligned on token index."""
    width = max(len(s.token_ids) for s in seqs)
    b = len(seqs)
    input_ids = torch.full((b, width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((b, width), dtype=torch.long)
    loss_mask = torch.zeros((b, width), dtype=torch.float32)
    adv = torch.zeros((b, width), dtype=torch.float32)
    for i, s in enumerate(seqs):
        n = len(s.token_ids)
        input_ids[i, :n] = torch.tensor(s.token_ids)
        attention_mask[i, :n] = 1
        loss_mask[i, :n] = torch.tensor(s.loss_mask, dtype=torch.float32)
        adv[i, :n] = s.advantages
    return {k: v.to(device) for k, v in dict(input_ids=input_ids, attention_mask=attention_mask,
                                               loss_mask=loss_mask, advantages=adv).items()}


def sequence_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      temperature: float = 1.0, start: int = 1) -> torch.Tensor:
    """[B, T]; position t = log p(token t | tokens < t) at the sampling temperature, for t >= start
    (earlier positions are 0). Pass start = first model token to skip vocab logits over the prompt."""
    start = max(1, start)
    width = input_ids.shape[1]
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                   logits_to_keep=width - start + 1).logits   # positions start-1 .. T-1
    out = torch.zeros(input_ids.shape, dtype=torch.float32, device=input_ids.device)
    # One row at a time to bound the fp32 [T, vocab] working memory.
    for i in range(input_ids.shape[0]):
        row = logits[i, :-1].float()
        if temperature != 1.0:
            row = row / temperature
        target = input_ids[i, start:]
        out[i, start:] = row.gather(-1, target[:, None]).squeeze(-1) - torch.logsumexp(row, dim=-1)
    return out


def first_model_token(batch: dict[str, torch.Tensor]) -> int:
    has = batch["loss_mask"].bool().any(dim=0)
    return int(has.nonzero()[0]) if has.any() else 1
