"""Multi-turn cube environment with variable-length move chunks.

Each turn the model sees the current sticker layout and replies with any
reasoning it likes followed by

    <moves>R U' F2</moves>

containing one or more moves. The environment applies the whole tag (up to
the move budget), then checks whether the cube is solved. The episode ends
when the cube is solved after a tag, the move budget or turn limit is used
up, or the reply has no valid <moves> tag.

The model is just a function  messages -> reply text.  The rules of a turn
live here and work for any puzzle (`CubeEnvConfig.puzzle`, default 2x2);
the puzzle itself (moves, rendering, prompt) lives in `puzzles/`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .puzzles import PuzzleSpec, parse_moves
from .puzzles.cube2x2 import PUZZLE as TWO_BY_TWO

Policy = Callable[[list[dict]], str]

_MOVES_TAG = re.compile(r"<moves>(.*?)</moves>", re.DOTALL | re.IGNORECASE)


def format_instruction(legal_moves: tuple[str, ...], single_move: bool = False) -> str:
    # No literal example move: small models copy it instead of reading the state.
    if single_move:
        ask = "Respond now with exactly one <moves>...</moves> tag containing one move, and nothing else."
    else:
        ask = "Respond now with exactly one <moves>...</moves> tag and nothing else."
    return f"{ask}\nAllowed moves: {' '.join(legal_moves)}"


def system_prompt_for(puzzle: PuzzleSpec, single_move: bool = False) -> str:
    """The system prompt for this episode. One-move runs use the puzzle's alternate prompt."""
    if not single_move:
        return puzzle.system_prompt
    if not puzzle.one_move_system_prompt:
        raise ValueError(f"puzzle {puzzle.name!r} has no one-move system prompt")
    return puzzle.one_move_system_prompt


def observation_text(
    state: np.ndarray,
    moves_used: int,
    move_budget: int,
    puzzle: PuzzleSpec = TWO_BY_TWO,
    single_move: bool = False,
) -> str:
    return (
        f"Current state:\n{puzzle.render(state)}\n\n"
        f"Moves used so far: {moves_used} of {move_budget}.\n\n"
        f"{format_instruction(puzzle.legal_moves, single_move)}"
    )


def extract_moves(reply: str, legal_moves: tuple[str, ...] = TWO_BY_TWO.legal_moves) -> list[str] | None:
    """Moves from the last <moves> tag in the reply, or None if missing/invalid."""
    tags = _MOVES_TAG.findall(reply or "")
    if not tags:
        return None
    return parse_moves(tags[-1], legal_moves)


def moves_from_reply(
    reply: str,
    legal_moves: tuple[str, ...] = TWO_BY_TWO.legal_moves,
    strict: bool = False,
    single_move: bool = False,
) -> list[str] | None:
    """Moves to apply from one reply.

    The lenient parse reads the last tag wherever it sits. The strict parse
    accepts the reply only when stripping it leaves exactly one tag. With
    single_move, that tag must contain exactly one legal move.
    """
    if not strict:
        moves = extract_moves(reply, legal_moves)
    else:
        match = _MOVES_TAG.fullmatch((reply or "").strip())
        moves = None if match is None else parse_moves(match.group(1), legal_moves)
    if single_move and (moves is None or len(moves) != 1):
        return None
    return moves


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
    strict_format: bool = False # reply must be exactly one <moves> tag, after stripping whitespace
    single_move: bool = False   # one-move prompt, and the tag must contain exactly one move
    puzzle: PuzzleSpec = TWO_BY_TWO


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
    puzzle = cfg.puzzle
    transcript: list[dict] = [{"role": "system", "content": system_prompt_for(puzzle, cfg.single_move)}]
    format_error = False
    turns = 0

    while turns < cfg.max_turns and len(applied) < cfg.move_budget and not puzzle.is_solved(state):
        obs = {
            "role": "user",
            "content": observation_text(state, len(applied), cfg.move_budget, puzzle, cfg.single_move),
        }
        transcript.append(obs)
        prompt = transcript if cfg.history == "full" else [transcript[0], obs]

        reply = policy(prompt)
        transcript.append({"role": "assistant", "content": reply})
        turns += 1

        moves = moves_from_reply(reply, puzzle.legal_moves, cfg.strict_format, cfg.single_move)
        if moves is None:
            format_error = True
            break
        chunks.append(moves)
        for m in moves:
            if len(applied) >= cfg.move_budget:
                break
            state = puzzle.apply_move(state, m)
            applied.append(m)

    solved = puzzle.is_solved(state)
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
