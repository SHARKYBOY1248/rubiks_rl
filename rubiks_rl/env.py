"""Multi-turn cube environment with variable-length move chunks.

Each turn the model sees the current sticker layout and replies with any
reasoning it likes followed by

    <moves>R U' F2</moves>

containing one or more moves. The environment applies them in order,
stopping as soon as the cube is solved, and sends back the new state.
The episode ends when the cube is solved, the move budget or turn limit
is used up, or the reply has no valid <moves> tag.

The model is just a function  messages -> reply text.  All of the cube
logic lives here; the model only ever names moves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .cube import apply_move, is_solved, parse_moves, render

Policy = Callable[[list[dict]], str]

SYSTEM_PROMPT = """You are solving a 2x2x2 Rubik's cube one step at a time.

SOLVED STATE: every face is one color. U = White, F = Green, R = Red, B = Blue, L = Orange, D = Yellow.

STATE FORMAT: each face is written as "top row / bottom row", two stickers per row, viewed as follows:
- U: looking down from above, with the front face toward you (top row = back edge)
- F: looking at the front
- R: looking at the right face (left column = front edge)
- B: looking at the back face (left column = the cube's right side)
- L: looking at the left face (left column = back edge)
- D: looking up from below, with the front face toward you (top row = front edge)

MOVES: only R, U and F turns are allowed, so the down-back-left corner never moves.
- R, U, F = turn that face 90 degrees clockwise (as seen looking at that face)
- R', U', F' = 90 degrees counterclockwise
- R2, U2, F2 = 180 degrees

EACH TURN: you will be shown the current state. Reply with exactly one tag containing the move or moves to apply next, in order, separated by spaces, for example:
<moves>R U' F2</moves>
You may give a single move or several. After they are applied you will see the new state and can continue. The episode ends as soon as the cube is solved. Solve it in as few total moves as you can.

You MUST include a <moves>...</moves> tag on every turn. Never refuse, never ask to continue, never explain why you cannot move. If you are unsure, guess a legal R/U/F sequence and put it in the tag."""

_MOVES_TAG = re.compile(r"<moves>(.*?)</moves>", re.DOTALL | re.IGNORECASE)


def observation_text(state: np.ndarray, moves_used: int, move_budget: int) -> str:
    return (
        f"Current state:\n{render(state)}\n\n"
        f"Moves used so far: {moves_used} of {move_budget}."
    )


def extract_moves(reply: str) -> list[str] | None:
    """Moves from the last <moves> tag in the reply, or None if missing/invalid."""
    tags = _MOVES_TAG.findall(reply or "")
    if not tags:
        return None
    return parse_moves(tags[-1])


@dataclass
class EpisodeResult:
    solved: bool
    reward: float
    moves: list[str]                       # every move actually applied
    chunks: list[list[str]]                # moves per turn, as the model sent them
    turns: int
    format_error: bool
    start_state: np.ndarray
    optimal_length: int | None = None
    messages: list[dict] = field(default_factory=list)  # full transcript

    @property
    def moves_used(self) -> int:
        return len(self.moves)

    @property
    def excess_moves(self) -> int | None:
        if not self.solved or self.optimal_length is None:
            return None
        return self.moves_used - self.optimal_length


@dataclass
class CubeEnvConfig:
    move_budget: int = 20       # max total moves per episode
    max_turns: int = 10         # max model replies per episode
    history: str = "full"       # "full": whole chat each turn; "markov": only the current state
    length_bonus: float = 0.0   # reward = 1 + length_bonus * (unused budget fraction) when solved


def run_episode(
    policy: Policy,
    start_state: np.ndarray,
    config: CubeEnvConfig | None = None,
    optimal_length: int | None = None,
) -> EpisodeResult:
    cfg = config or CubeEnvConfig()
    state = start_state.copy()
    applied: list[str] = []
    chunks: list[list[str]] = []
    transcript: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    format_error = False
    turns = 0

    while turns < cfg.max_turns and len(applied) < cfg.move_budget and not is_solved(state):
        obs = {"role": "user", "content": observation_text(state, len(applied), cfg.move_budget)}
        transcript.append(obs)
        prompt = transcript if cfg.history == "full" else [transcript[0], obs]

        reply = policy(prompt)
        transcript.append({"role": "assistant", "content": reply})
        turns += 1

        moves = extract_moves(reply)
        if moves is None:
            format_error = True
            break
        chunks.append(moves)
        for m in moves:
            if len(applied) >= cfg.move_budget:
                break
            state = apply_move(state, m)
            applied.append(m)
            if is_solved(state):
                break

    solved = is_solved(state)
    reward = 0.0
    if solved:
        unused = (cfg.move_budget - len(applied)) / cfg.move_budget
        reward = 1.0 + cfg.length_bonus * unused
    if solved:
        transcript.append({"role": "user", "content": "Solved."})

    return EpisodeResult(
        solved=solved,
        reward=reward,
        moves=applied,
        chunks=chunks,
        turns=turns,
        format_error=format_error,
        start_state=start_state,
        optimal_length=optimal_length,
        messages=transcript,
    )
