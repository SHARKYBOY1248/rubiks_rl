"""Token-level view of the env's chat, built incrementally with the model's chat template.

A conversation is one growing token sequence:

    [system + first observation + assistant header]   prompt_ids()        (masked)
    [reply tokens, ending with the end-of-turn token]  sampled by the model (trained on)
    [end of reply + user observation + assistant header] observation_ids() (masked)
    [reply tokens ...]
    ...

The model always sees exactly the tokens we built, so generation and training
contexts match token for token. (Re-rendering the whole transcript with the
template can differ, e.g. templates that strip earlier reasoning.)
"""

from __future__ import annotations

_REPLY = "@@REPLY@@"
_OBSERVATION = "@@OBSERVATION@@"


class ChatFormat:
    def __init__(self, tokenizer, template_kwargs: dict | None = None):
        """template_kwargs go to every apply_chat_template call, e.g. {"enable_thinking": False} for Qwen3."""
        self.tokenizer = tokenizer
        self.template_kwargs = template_kwargs or {}
        self.stop_ids = _stop_ids(tokenizer)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(self.stop_ids)

        # Render a dummy exchange to find the text the template puts between the
        # end of an assistant reply and the start of the next one.
        msgs = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": _REPLY},
            {"role": "user", "content": _OBSERVATION},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             **self.template_kwargs)
        before, after = text.split(_OBSERVATION)
        reply_end = before.rfind(_REPLY) + len(_REPLY)
        found = []
        for i in self.stop_ids:
            s = tokenizer.decode([i])
            if s and before.find(s, reply_end) >= 0:
                found.append((before.find(s, reply_end), i, s))
        if not found:
            raise ValueError("could not find the assistant end-of-turn token in the chat template")
        pos, self.end_of_turn_id, eot_text = min(found)
        self._obs_prefix = before[pos + len(eot_text):]
        self._obs_suffix = after

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """System + first user message, ending with the assistant generation header."""
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  **self.template_kwargs)
        return self.encode(text)

    def observation_ids(self, content: str) -> list[int]:
        """Tokens following a reply's end-of-turn token: the next user message and assistant header."""
        return self.encode(self._obs_prefix + content + self._obs_suffix)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def _stop_ids(tokenizer) -> set[int]:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    try:
        from transformers import GenerationConfig
        gen_eos = GenerationConfig.from_pretrained(tokenizer.name_or_path).eos_token_id
        ids.update([gen_eos] if isinstance(gen_eos, int) else gen_eos or [])
    except Exception:
        pass
    return ids
