"""Local playground: load a finished run's LoRA and chat with the post-trained policy.

The cube board and observation helper are independent of generation; the chat
path uses ChatFormat + HFBackend so prompts match training.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .env import extract_moves, observation_text
from .puzzles import get_puzzle
from .puzzles.cube2x2 import COLORS, FACES
from .training.config import load_config
from .training.model import resolve_device, resolve_dtype

STICKER_HEX = {
    "W": "#f4f4f0",
    "G": "#2ecc71",
    "R": "#e74c3c",
    "B": "#3498db",
    "O": "#e67e22",
    "Y": "#f1c40f",
}


def resolve_checkpoint(run_dir: Path, checkpoint: str | None = None) -> Path:
    """Latest `checkpoints/stepNNNNNN`, or a named/absolute checkpoint directory."""
    root = run_dir / "checkpoints"
    if checkpoint:
        p = Path(checkpoint)
        candidates = [p, root / checkpoint, run_dir / checkpoint]
        for c in candidates:
            if c.is_dir():
                return c.resolve()
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not root.is_dir():
        raise FileNotFoundError(f"no checkpoints directory in {run_dir}")
    steps = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("step"))
    if not steps:
        raise FileNotFoundError(f"no step* checkpoints in {root}")
    return steps[-1]


def parse_state(raw: list[int], n: int = 24) -> np.ndarray:
    if len(raw) != n:
        raise ValueError(f"state must have {n} stickers, got {len(raw)}")
    return np.asarray(raw, dtype=np.uint8)


def observation_from_fields(state: np.ndarray, moves_left: int, move_budget: int, puzzle) -> str:
    """Exact training observation. UI 'moves left' = budget - moves used so far."""
    if move_budget < 0 or moves_left < 0:
        raise ValueError("moves_left and move_budget must be >= 0")
    if moves_left > move_budget:
        raise ValueError("moves_left cannot exceed total moves allowed")
    return observation_text(state, move_budget - moves_left, move_budget, puzzle)


def apply_named_moves(state: np.ndarray, moves: list[str], puzzle) -> np.ndarray:
    legal = set(puzzle.legal_moves)
    out = state
    for m in moves:
        if m not in legal:
            raise ValueError(f"illegal move {m!r}; allowed: {' '.join(puzzle.legal_moves)}")
        out = puzzle.apply_move(out, m)
    return out


def apply_reply_to_state(
    state: np.ndarray, reply: str, puzzle, moves_left: int | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Apply the last <moves> tag in `reply`, stopping once `moves_left` is used up.

    Returns (new_state, applied, skipped). Skipped moves were in the tag but past the budget.
    """
    moves = extract_moves(reply, puzzle.legal_moves)
    if moves is None:
        raise ValueError("no valid <moves> tag in the reply")
    skipped: list[str] = []
    if moves_left is not None:
        if moves_left < 0:
            raise ValueError("moves_left must be >= 0")
        skipped = moves[moves_left:]
        moves = moves[:moves_left]
        if not moves:
            raise ValueError("no moves left in the budget")
    return apply_named_moves(state, moves, puzzle), moves, skipped


def chat_messages_for_prompt(system: str, messages: list[dict], history: str) -> list[dict]:
    """What the model actually conditions on. Markov: system + latest user message only."""
    if history not in ("full", "markov"):
        raise ValueError(f"unknown history mode {history!r}")
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("last message must be from the user")
    system_msg = {"role": "system", "content": system}
    if history == "markov":
        last_user = next(m for m in reversed(messages) if m.get("role") == "user")
        return [system_msg, {"role": "user", "content": last_user["content"]}]
    cleaned = [{"role": m["role"], "content": m["content"]} for m in messages
               if m.get("role") in ("user", "assistant")]
    return [system_msg] + cleaned


def pack_cube(state: np.ndarray, puzzle) -> dict:
    return {
        "state": [int(x) for x in state],
        "faces": {face: [int(x) for x in state[i * 4:(i + 1) * 4]]
                  for i, face in enumerate(FACES)},
        "solved": bool(puzzle.is_solved(state)),
        "render": puzzle.render(state),
    }


class ChatSession:
    def __init__(self, run_dir: Path, checkpoint: Path | None, cfg, puzzle, model, tokenizer, fmt, backend):
        self.run_dir = run_dir
        self.checkpoint = checkpoint
        self.cfg = cfg
        self.puzzle = puzzle
        self.model = model
        self.tokenizer = tokenizer
        self.fmt = fmt
        self.backend = backend
        self.lock = threading.Lock()
        self.has_adapter = checkpoint is not None and (checkpoint / "adapter_config.json").exists()

    @classmethod
    def load(cls, run_dir: str | Path, checkpoint: str | None = None, base: bool = False) -> ChatSession:
        """base=True ignores checkpoints and serves cfg.model_name as-is."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .rollout.chat import ChatFormat
        from .rollout.generation import HFBackend

        run_dir = Path(run_dir).resolve()
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"no config.yaml in {run_dir}")
        cfg = load_config(cfg_path)
        ckpt = None if base else resolve_checkpoint(run_dir, checkpoint)
        puzzle = get_puzzle(cfg.puzzle)
        device = resolve_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype, device)
        print(f"Loading {cfg.model_name} on {device}  adapter={ckpt or 'none (base)'}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
        if ckpt is not None and (ckpt / "adapter_config.json").exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(ckpt), is_trainable=False)
        elif ckpt is not None and (ckpt / "config.json").exists():
            model = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=dtype).to(device)
        model.eval()
        fmt = ChatFormat(tokenizer, None if cfg.enable_thinking is None else {"enable_thinking": cfg.enable_thinking})
        backend = HFBackend(model, fmt.pad_id, fmt.stop_ids, batch_size=1)
        return cls(run_dir, ckpt, cfg, puzzle, model, tokenizer, fmt, backend)

    def generate(self, system: str, messages: list[dict], history: str,
                 temperature: float, max_new_tokens: int, greedy: bool) -> str:
        prompt_msgs = chat_messages_for_prompt(system, messages, history)
        ids = self.fmt.prompt_ids(prompt_msgs)
        with self.lock:
            sampled = self.backend.generate([ids], max_new_tokens, temperature, greedy)[0]
        return self.fmt.decode(sampled)

    def info(self) -> dict:
        cfg = self.cfg
        return {
            "run": self.run_dir.name,
            "run_dir": str(self.run_dir),
            "checkpoint": self.checkpoint.name if self.checkpoint else "base",
            "checkpoint_dir": str(self.checkpoint) if self.checkpoint else None,
            "model_name": cfg.model_name,
            "has_adapter": self.has_adapter,
            "history": cfg.history,
            "puzzle": cfg.puzzle,
            "system_prompt": self.puzzle.system_prompt,
            "legal_moves": list(self.puzzle.legal_moves),
            "move_budget": cfg.move_budget,
            "max_new_tokens": cfg.max_new_tokens,
            "temperature": cfg.temperature,
            "faces": list(FACES),
            "color_letters": COLORS,
            "sticker_hex": [STICKER_HEX[c] for c in COLORS],
            "solved": pack_cube(self.puzzle.solved_state.copy(), self.puzzle),
        }


class MoveBody(BaseModel):
    state: list[int]
    move: str | None = None
    moves: list[str] | None = None


class ObservationBody(BaseModel):
    state: list[int]
    moves_left: int
    move_budget: int


class GenerateBody(BaseModel):
    system: str
    messages: list[dict] = Field(default_factory=list)
    history: str | None = None
    temperature: float | None = None
    max_new_tokens: int | None = None
    greedy: bool = False


class ApplyReplyBody(BaseModel):
    state: list[int]
    reply: str
    moves_left: int | None = None


class ScrambleBody(BaseModel):
    depth: int = 1


def create_app(session: ChatSession):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    static = Path(__file__).parent / "static"
    app = FastAPI(title="rubiks_rl chat")
    rng = np.random.default_rng()

    def cube_or_400(fn):
        try:
            return fn()
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/")
    def index():
        return FileResponse(static / "chat.html")

    @app.get("/api/session")
    def api_session():
        return session.info()

    @app.post("/api/move")
    def api_move(body: MoveBody):
        def go():
            state = parse_state(body.state)
            moves = body.moves or ([body.move] if body.move else [])
            if not moves:
                raise ValueError("provide move or moves")
            return pack_cube(apply_named_moves(state, moves, session.puzzle), session.puzzle)
        return cube_or_400(go)

    @app.post("/api/reset")
    def api_reset():
        return pack_cube(session.puzzle.solved_state.copy(), session.puzzle)

    @app.post("/api/scramble")
    def api_scramble(body: ScrambleBody):
        def go():
            if body.depth < 0:
                raise ValueError("depth must be >= 0")
            seq = session.puzzle.random_scramble(body.depth, rng) if body.depth else []
            state = apply_named_moves(session.puzzle.solved_state.copy(), seq, session.puzzle)
            out = pack_cube(state, session.puzzle)
            out["scramble"] = seq
            return out
        return cube_or_400(go)

    @app.post("/api/observation")
    def api_observation(body: ObservationBody):
        def go():
            state = parse_state(body.state)
            return {"text": observation_from_fields(state, body.moves_left, body.move_budget, session.puzzle)}
        return cube_or_400(go)

    @app.post("/api/apply-reply")
    def api_apply_reply(body: ApplyReplyBody):
        def go():
            state = parse_state(body.state)
            new_state, moves, skipped = apply_reply_to_state(
                state, body.reply, session.puzzle, body.moves_left)
            out = pack_cube(new_state, session.puzzle)
            out["applied"] = moves
            out["skipped"] = skipped
            return out
        return cube_or_400(go)

    @app.post("/api/generate")
    def api_generate(body: GenerateBody):
        history = body.history or session.cfg.history
        temperature = session.cfg.temperature if body.temperature is None else body.temperature
        max_new = session.cfg.max_new_tokens if body.max_new_tokens is None else body.max_new_tokens
        try:
            prompt_msgs = chat_messages_for_prompt(body.system, body.messages, history)
            reply = session.generate(body.system, body.messages, history, temperature, max_new, body.greedy)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {
            "reply": reply,
            "history": history,
            "prompt_preview": [{"role": m["role"], "content": m["content"]} for m in prompt_msgs],
        }

    return app
