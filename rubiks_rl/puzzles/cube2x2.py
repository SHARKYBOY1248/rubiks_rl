"""2x2x2 Rubik's cube as a sticker array.

State: numpy uint8 array of 24 stickers (color ids 0-5).
Faces are stored in the order U, F, R, B, L, D, four stickers each, row-major
in the same viewing convention used for the text rendering:

  U: looking down, front edge toward you      (top row = back edge)
  F: looking at the front
  R: looking at the right face                (left column = front edge)
  B: looking at the back                      (left column = cube's right side)
  L: looking at the left face                 (left column = back edge)
  D: looking up from below, front toward you  (top row = front edge)

Only R, U, F turns (plus ' and 2) are used. They never move the
down-back-left corner, so the cube's orientation is fixed and there is
exactly one solved state. Every 2x2 position is reachable this way.

`PUZZLE` at the bottom packages all of this for the environment.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from .base import PuzzleSpec
from .base import parse_moves as _parse_moves

FACES = "UFRBLD"
COLORS = "WGRBOY"  # solved color of each face, same order as FACES
N_STICKERS = 24

FACE_MOVES = "RUF"
MOVES = [f + s for f in FACE_MOVES for s in ("", "'", "2")]
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}

# --- geometry: each sticker is (cubie position, outward normal) --------------

_NORMALS = {
    "U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1),
    "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0),
}

_FACE_CELLS = {
    "U": [(x, 1, z) for z in (-1, 1) for x in (-1, 1)],
    "F": [(x, y, 1) for y in (1, -1) for x in (-1, 1)],
    "R": [(1, y, z) for y in (1, -1) for z in (1, -1)],
    "B": [(x, y, -1) for y in (1, -1) for x in (1, -1)],
    "L": [(-1, y, z) for y in (1, -1) for z in (-1, 1)],
    "D": [(x, -1, z) for z in (1, -1) for x in (-1, 1)],
}

FACELETS = [(cell, _NORMALS[f]) for f in FACES for cell in _FACE_CELLS[f]]
_FACELET_INDEX = {fl: i for i, fl in enumerate(FACELETS)}

# Clockwise quarter turns, as seen looking at that face.
_ROT = {
    "R": (lambda p: p[0] > 0, lambda v: (v[0], v[2], -v[1])),
    "U": (lambda p: p[1] > 0, lambda v: (-v[2], v[1], v[0])),
    "F": (lambda p: p[2] > 0, lambda v: (v[1], -v[0], v[2])),
}


def _quarter_perm(face: str) -> np.ndarray:
    """perm such that new_state = old_state[perm]."""
    selected, rotate = _ROT[face]
    perm = np.arange(N_STICKERS)
    for i, (pos, normal) in enumerate(FACELETS):
        if selected(pos):
            j = _FACELET_INDEX[(rotate(pos), rotate(normal))]
            perm[j] = i
    return perm


def _build_move_perms() -> np.ndarray:
    perms = []
    for face in FACE_MOVES:
        q = _quarter_perm(face)
        q2 = q[q]
        q3 = q2[q]
        perms += [q, q3, q2]  # X, X', X2
    return np.stack(perms)


MOVE_PERMS = _build_move_perms()  # shape (9, 24)

SOLVED = np.repeat(np.arange(6, dtype=np.uint8), 4)


# --- operations ---------------------------------------------------------------

def apply_move(state: np.ndarray, move: str) -> np.ndarray:
    return state[MOVE_PERMS[MOVE_INDEX[move]]]


def apply_moves(state: np.ndarray, moves: list[str]) -> np.ndarray:
    for m in moves:
        state = apply_move(state, m)
    return state


def is_solved(state: np.ndarray) -> bool:
    return bool(np.array_equal(state, SOLVED))


def inverse_move(move: str) -> str:
    return move[0] + {"": "'", "'": "", "2": "2"}[move[1:]]


def inverse_sequence(moves: list[str]) -> list[str]:
    return [inverse_move(m) for m in reversed(moves)]


def random_scramble(length: int, rng: np.random.Generator) -> list[str]:
    """Random move sequence that never turns the same face twice in a row."""
    seq: list[str] = []
    while len(seq) < length:
        m = MOVES[rng.integers(len(MOVES))]
        if seq and seq[-1][0] == m[0]:
            continue
        seq.append(m)
    return seq


# --- text I/O -----------------------------------------------------------------

def render(state: np.ndarray) -> str:
    """Sticker layout as text, e.g. 'U: W G / W G' per face."""
    lines = []
    for f_idx, face in enumerate(FACES):
        s = [COLORS[c] for c in state[f_idx * 4:(f_idx + 1) * 4]]
        lines.append(f"{face}: {s[0]} {s[1]} / {s[2]} {s[3]}")
    return "\n".join(lines)


def parse_moves(text: str, legal_moves: Collection[str] = MOVES) -> list[str] | None:
    """Parse the contents of a <moves> tag; only 2x2 moves are legal by default."""
    return _parse_moves(text, legal_moves)


# --- puzzle definition for the environment ---------------------------------------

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

EACH TURN: you will be shown the current state. Reply with exactly one <moves>...</moves> tag containing the move or moves to apply next, in order, separated by spaces. You may give a single move or several. Every move in the tag is applied, then you see the new state and can continue, so do not add moves after the cube would be solved. Solve it in as few total moves as you can.

You MUST include a <moves>...</moves> tag on every turn. Never refuse, never ask to continue, never explain why you cannot move. If you are unsure, guess a legal R/U/F sequence and put it in the tag."""

# Same cube briefing as SYSTEM_PROMPT. The action is one legal move per turn.
ONE_MOVE_SYSTEM_PROMPT = """You are solving a 2x2x2 Rubik's cube one step at a time.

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

EACH TURN: you will be shown the current state. Reply with exactly one <moves>...</moves> tag containing exactly one legal move, and nothing else. That move is applied, then you see the new state and can continue. Solve it in as few moves as you can.

You MUST include a <moves>...</moves> tag on every turn. Never refuse, never ask to continue, never explain why you cannot move. If you are unsure, guess one legal move and put it in the tag."""

PUZZLE = PuzzleSpec(
    name="2x2",
    legal_moves=tuple(MOVES),
    system_prompt=SYSTEM_PROMPT,
    one_move_system_prompt=ONE_MOVE_SYSTEM_PROMPT,
    solved_state=SOLVED,
    render=render,
    apply_move=apply_move,
    is_solved=is_solved,
    inverse_move=inverse_move,
    random_scramble=random_scramble,
)


def load_solver(verbose: bool = True):
    """Exact BFS distance table over all 3.67M positions (see cube2x2_bfs.py)."""
    from .cube2x2_bfs import DistanceTable
    return DistanceTable.load(verbose=verbose)
