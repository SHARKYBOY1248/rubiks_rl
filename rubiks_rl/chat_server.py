"""Local playground: load a finished run's LoRA and chat with the post-trained policy.

The cube board and observation helper are independent of generation; the chat
path uses ChatFormat + HFBackend so prompts match training.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .env import moves_from_reply, observation_text, system_prompt_for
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

# GRPO adapters from runs/grpo_from_sft. Weights stay in the Hub cache, not the git repo.
GRPO_ADAPTER_REPO = "sharkyboy1248/rubiks-grpo-qwen3"


@dataclass(frozen=True)
class CheckpointSpec:
    """A checkpoint directory on disk, or a LoRA subfolder in the private GRPO repo."""

    name: str
    path: Path | None = None
    hub_repo: str | None = None
    subfolder: str | None = None

    def __post_init__(self) -> None:
        local = self.path is not None
        remote = self.hub_repo is not None
        if local == remote:
            raise ValueError("checkpoint must be either a local directory or a Hub subfolder")
        if remote and not self.subfolder:
            raise ValueError("Hub checkpoint needs a subfolder")

    def __str__(self) -> str:
        if self.hub_repo:
            return f"{self.hub_repo}/{self.subfolder}"
        return str(self.path)

    def is_lora(self) -> bool:
        if self.hub_repo:
            return True
        return self.path is not None and (self.path / "adapter_config.json").exists()


def _hf_token() -> str | None:
    from huggingface_hub import get_token
    return get_token()


def _private_repo_error(step: str, *, logged_in: bool) -> RuntimeError:
    where = (
        f"Checkpoint {step} is not on disk. "
        f"GRPO adapters that are not in the run directory load from the private Hugging Face repo "
        f"{GRPO_ADAPTER_REPO} (subfolder {step}). "
    )
    if logged_in:
        why = (
            "A Hugging Face token is already saved, but it cannot read that private repo. "
            "The Hub returns 404 in that case. "
            "`hf auth login` leaves the current token in place. "
            "Run `hf auth login --force` and approve access to your private repos."
        )
    else:
        why = (
            "You are not logged in to Hugging Face. "
            "Run `hf auth login` with a token that has read access to that repo."
        )
    return RuntimeError(where + why)


def _require_hub_login(step: str) -> None:
    if _hf_token():
        return
    raise _private_repo_error(step, logged_in=False)


def _is_transport_error(exc: BaseException) -> bool:
    return exc.__class__.__module__.startswith("httpx") and exc.__class__.__name__ in {
        "ConnectError", "ConnectTimeout", "ReadTimeout", "ProxyError", "NetworkError", "TimeoutException",
    }


def _caused_by_private_repo(exc: BaseException) -> bool:
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (RepositoryNotFoundError, GatedRepoError)):
            return True
        status = getattr(getattr(current, "response", None), "status_code", None)
        if status in (401, 403):
            return True
        current = current.__cause__
    return False


def ensure_hub_access(spec: CheckpointSpec) -> None:
    """Confirm the private repo is readable. This does not download adapter weights."""
    if spec.hub_repo is None:
        return
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    try:
        info = HfApi(token=_hf_token()).model_info(spec.hub_repo)
    except (RepositoryNotFoundError, GatedRepoError) as exc:
        raise _private_repo_error(spec.subfolder or spec.name, logged_in=True) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403, 404):
            raise _private_repo_error(spec.subfolder or spec.name, logged_in=True) from exc
        raise
    except Exception as exc:
        if _is_transport_error(exc):
            return
        raise
    names = {getattr(sibling, "rfilename", None) for sibling in (getattr(info, "siblings", None) or [])}
    needed = f"{spec.subfolder}/adapter_config.json"
    if names and needed not in names:
        raise FileNotFoundError(f"No {needed} in {spec.hub_repo}.")


def resolve_checkpoint(run_dir: Path, checkpoint: str | None = None) -> CheckpointSpec:
    """Latest local `checkpoints/step*`, a named directory, or a private Hub subfolder.

    A name that is not a directory on disk resolves to
    ``sharkyboy1248/rubiks-grpo-qwen3/<step>``. Loading uses
    ``PeftModel.from_pretrained(model, repo, subfolder=step)``. The repo is
    private, so a missing local folder raises when Hugging Face has no token.
    """
    root = run_dir / "checkpoints"
    if checkpoint:
        p = Path(checkpoint)
        for c in (p, root / checkpoint, run_dir / checkpoint):
            if c.is_dir():
                return CheckpointSpec(name=c.name, path=c.resolve())
        step = p.name
        if not step or step in (".", ".."):
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        _require_hub_login(step)
        return CheckpointSpec(name=step, hub_repo=GRPO_ADAPTER_REPO, subfolder=step)
    if not root.is_dir():
        raise FileNotFoundError(
            f"no checkpoints directory in {run_dir}. "
            f"Pass --checkpoint stepNNNNNN to load an adapter from {GRPO_ADAPTER_REPO}/<step>."
        )
    steps = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("step"))
    if not steps:
        raise FileNotFoundError(f"no step* checkpoints in {root}")
    latest = steps[-1]
    return CheckpointSpec(name=latest.name, path=latest.resolve())


def load_lora(model, spec: CheckpointSpec):
    """Attach a finished adapter. Hub checkpoints pass ``subfolder`` to PEFT."""
    from peft import PeftModel

    try:
        if spec.hub_repo:
            return PeftModel.from_pretrained(
                model, spec.hub_repo, subfolder=spec.subfolder, is_trainable=False,
            )
        return PeftModel.from_pretrained(model, str(spec.path), is_trainable=False)
    except Exception as exc:
        if spec.hub_repo and _caused_by_private_repo(exc):
            raise _private_repo_error(spec.subfolder or spec.name, logged_in=True) from exc
        raise


def parse_state(raw: list[int], n: int = 24) -> np.ndarray:
    if len(raw) != n:
        raise ValueError(f"state must have {n} stickers, got {len(raw)}")
    return np.asarray(raw, dtype=np.uint8)


def observation_from_fields(state: np.ndarray, moves_left: int, move_budget: int, puzzle,
                            single_move: bool = False) -> str:
    """Exact training observation. UI 'moves left' = budget - moves used so far."""
    if move_budget < 0 or moves_left < 0:
        raise ValueError("moves_left and move_budget must be >= 0")
    if moves_left > move_budget:
        raise ValueError("moves_left cannot exceed total moves allowed")
    return observation_text(state, move_budget - moves_left, move_budget, puzzle, single_move)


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
    strict: bool = False, single_move: bool = False,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Apply the <moves> tag in `reply`, stopping once `moves_left` is used up.

    Returns (new_state, applied, skipped). Skipped moves were in the tag but past the budget.
    strict and single_move match the training parser for that run.
    """
    moves = moves_from_reply(reply, puzzle.legal_moves, strict, single_move)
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
    def __init__(self, run_dir: Path, checkpoint: CheckpointSpec | None, cfg, puzzle, model, tokenizer, fmt, backend):
        self.run_dir = run_dir
        self.checkpoint = checkpoint
        self.cfg = cfg
        self.puzzle = puzzle
        self.model = model
        self.tokenizer = tokenizer
        self.fmt = fmt
        self.backend = backend
        self.lock = threading.Lock()
        self.has_adapter = checkpoint.is_lora() if checkpoint is not None else False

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
        if ckpt is not None and ckpt.hub_repo:
            ensure_hub_access(ckpt)
        puzzle = get_puzzle(cfg.puzzle)
        device = resolve_device(cfg.device)
        dtype = resolve_dtype(cfg.dtype, device)
        print(f"Loading {cfg.model_name} on {device}  adapter={ckpt or 'none (base)'}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
        if ckpt is not None and ckpt.is_lora():
            model = load_lora(model, ckpt)
        elif ckpt is not None and ckpt.path is not None and (ckpt.path / "config.json").exists():
            model = AutoModelForCausalLM.from_pretrained(str(ckpt.path), dtype=dtype).to(device)
        model.eval()
        fmt = ChatFormat(tokenizer, None if cfg.enable_thinking is None else {"enable_thinking": cfg.enable_thinking})
        backend = HFBackend(model, fmt.pad_id, fmt.stop_ids, batch_size=1, tokenizer=tokenizer)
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
            "system_prompt": system_prompt_for(self.puzzle, self.cfg.single_move),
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
            return {"text": observation_from_fields(
                state, body.moves_left, body.move_budget, session.puzzle, session.cfg.single_move)}
        return cube_or_400(go)

    @app.post("/api/apply-reply")
    def api_apply_reply(body: ApplyReplyBody):
        def go():
            state = parse_state(body.state)
            new_state, moves, skipped = apply_reply_to_state(
                state, body.reply, session.puzzle, body.moves_left,
                session.cfg.strict_format, session.cfg.single_move)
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
