"""Generation backends: token ids in, sampled token ids out.

The rollout code only depends on the `GenerationBackend` protocol, so a vLLM
backend can be dropped in later (it would also need a `sync_weights(model)`
call after each optimizer step). Backends must return exactly the tokens that
were sampled, so training scores the same tokens the policy produced.
"""

from __future__ import annotations

from typing import Callable, Protocol

import torch


def trim_to_stop_string(token_ids: list[int], decode: Callable[[list[int]], str], stop: str) -> list[int]:
    """Shortest prefix of `token_ids` whose decode contains `stop`.

    The prefix is the tokens the model actually sampled, so logprobs still
    match. Tokens after the stop string are dropped. If `stop` never appears,
    the ids are returned unchanged.
    """
    if not stop or not token_ids:
        return list(token_ids)
    for end in range(1, len(token_ids) + 1):
        if stop in decode(token_ids[:end]):
            return list(token_ids[:end])
    return list(token_ids)


class GenerationBackend(Protocol):
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> list[list[int]]:
        """Sampled continuation per prompt. Ends with the stop token if one was
        sampled; otherwise it is `max_new_tokens` long (cut off)."""
        ...


class HFBackend:
    """Batched `model.generate` with left padding. Samples from the raw softmax
    (no top-k / top-p / repetition penalty), matching how logprobs are scored."""

    def __init__(self, model, pad_id: int, stop_ids: set[int], batch_size: int = 64,
                 tokenizer=None, stop_string: str = "</moves>"):
        self.model = model
        self.pad_id = pad_id
        self.stop_ids = set(stop_ids)
        self.batch_size = batch_size
        # Without a tokenizer the string stop is off, so callers that only
        # pass eos ids keep the previous behavior.
        self.tokenizer = tokenizer
        self.stop_string = stop_string if tokenizer is not None else ""

    def generation_config(self, max_new_tokens: int, temperature: float, greedy: bool):
        from transformers import GenerationConfig

        # Every sampling field is set explicitly: unset ones are filled from the
        # checkpoint's defaults (e.g. Qwen ships top_k=20, top_p=0.8,
        # repetition_penalty=1.05), which would make the sampling distribution
        # differ from the one we compute logprobs under.
        sampling = dict(do_sample=False) if greedy else dict(
            do_sample=True, temperature=temperature, top_k=0, top_p=1.0, min_p=0.0, typical_p=1.0)
        return GenerationConfig(
            max_new_tokens=max_new_tokens, repetition_penalty=1.0, no_repeat_ngram_size=0,
            eos_token_id=sorted(self.stop_ids), pad_token_id=self.pad_id, **sampling,
        )

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, temperature=1.0, greedy=False):
        was_training = self.model.training
        self.model.eval()
        out = []
        for i in range(0, len(prompts), self.batch_size):
            out += self._generate_batch(prompts[i:i + self.batch_size], max_new_tokens, temperature, greedy)
        self.model.train(was_training)
        return out

    def _generate_batch(self, prompts, max_new_tokens, temperature, greedy):
        device = next(self.model.parameters()).device
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for row, p in enumerate(prompts):
            input_ids[row, width - len(p):] = torch.tensor(p)
            attention_mask[row, width - len(p):] = 1

        config = self.generation_config(max_new_tokens, temperature, greedy)
        extra = {}
        if self.stop_string:
            config.stop_strings = [self.stop_string]
            extra["tokenizer"] = self.tokenizer
        seqs = self.model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            generation_config=config,
            **extra,
        )
        results = []
        for row in seqs[:, width:].tolist():
            for j, tok in enumerate(row):
                if tok in self.stop_ids:
                    row = row[:j + 1]
                    break
            if self.stop_string:
                row = trim_to_stop_string(
                    row, lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True), self.stop_string)
            results.append(row)
        return results
