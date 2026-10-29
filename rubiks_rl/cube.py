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
"""

from __future__ import annotations

import re

import numpy as np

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


_MOVE_TOKEN = re.compile(r"^[RUF](?:2|'|’)?$")


def parse_moves(text: str) -> list[str] | None:
    """Parse the contents of a <moves> tag. Returns None if any token is invalid."""
    tokens = text.replace(",", " ").split()
    if not tokens:
        return None
    out = []
    for t in tokens:
        if not _MOVE_TOKEN.match(t):
            return None
        out.append(t.replace("’", "'"))
    return out
