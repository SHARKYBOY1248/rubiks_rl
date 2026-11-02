"""Policies: anything that maps chat messages to a reply string.

- openai_policy: any OpenAI-compatible chat endpoint (OpenAI, a local vLLM
  server, OpenRouter, Together, ...). This is how you evaluate a base model.
- random_policy / oracle_policy: sanity checks with known behavior (2x2 only).
"""

from __future__ import annotations

import re
import time

import numpy as np

from .puzzles.cube2x2 import COLORS, FACES, MOVES, apply_move, is_solved
from .puzzles.cube2x2_bfs import DistanceTable

_FACE_LINE = re.compile(r"^([UFRBLD]): (\w) (\w) / (\w) (\w)$", re.MULTILINE)


def parse_state_from_prompt(text: str) -> np.ndarray:
    """Recover the sticker array from the most recent rendered state in a message."""
    found = {m.group(1): m.groups()[1:] for m in _FACE_LINE.finditer(text)}
    return np.array([COLORS.index(c) for f in FACES for c in found[f]], dtype=np.uint8)


def random_policy(rng: np.random.Generator, max_chunk: int = 3):
    def policy(messages):
        k = int(rng.integers(1, max_chunk + 1))
        moves = [MOVES[i] for i in rng.integers(len(MOVES), size=k)]
        return f"<moves>{' '.join(moves)}</moves>"
    return policy


def oracle_policy(table: DistanceTable, chunk: int = 2):
    """Plays optimal moves from the exact distance table, `chunk` moves per turn."""
    def policy(messages):
        state = parse_state_from_prompt(messages[-1]["content"])
        moves = []
        for _ in range(chunk):
            if is_solved(state):
                break
            m = table.best_moves(state)[0]
            moves.append(m)
            state = apply_move(state, m)
        return "Thinking about it...\n<moves>" + " ".join(moves) + "</moves>"
    return policy


def openai_policy(
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = 1.0,
    max_tokens: int | None = 2048,
    retries: int = 4,
    extra_body: dict | None = None,
):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    # Thinking models (e.g. Haiku 5.5) spend max_tokens on hidden reasoning
    # and this client only reads message.content, which then comes back empty.
    body = {**(extra_body or {}), "thinking": {"type": "disabled"}}

    def policy(messages):
        kwargs = {"model": model, "messages": messages, "extra_body": body}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        for attempt in range(retries):
            try:
                resp = client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                if content.strip():
                    return content
                if attempt == retries - 1:
                    return content
            except Exception:
                if attempt == retries - 1:
                    raise
            time.sleep(2 ** attempt)
    return policy
